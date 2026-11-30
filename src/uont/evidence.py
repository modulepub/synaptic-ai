"""证据分层控制器（原文第一节；实现分析 §2「全局配套」）。

秩序：**T1 可以否定 T2，T2 不能否定 T1。**

* T1 直接例证：可复现的第一人称对照或主体间证据；
* T2 反推：由显现物反推其条件，无可直接观测；
* T3 猜想：启发性建构，不承担断言责任。

本模块把这条纪律变成可执行的守卫：任何声明为 T3 的模块被强制放入沙箱，
一旦试图主导主系统输出即抛 TierViolation。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterator

from .errors import TierViolation


class Tier(str, Enum):
    T1 = "T1"
    T2 = "T2"
    T3 = "T3"

    @property
    def label(self) -> str:
        return {"T1": "直接例证", "T2": "反推", "T3": "猜想"}[self.value]


@dataclass(frozen=True)
class ModuleSpec:
    name: str
    tier: Tier
    sandbox: bool
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "module": self.name,
            "tier": self.tier.value,
            "tier_label": self.tier.label,
            "sandbox": self.sandbox,
            "note": self.note,
        }


class EvidenceGate:
    """模块注册表 + 输出准入判定 + T3 沙箱。"""

    def __init__(self) -> None:
        self._modules: dict[str, ModuleSpec] = {}
        self._sandbox_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------ 注册
    def register(
        self,
        name: str,
        tier: Tier | str,
        note: str = "",
        sandbox: bool | None = None,
        force_sandbox: bool = False,
    ) -> ModuleSpec:
        t = Tier(tier) if not isinstance(tier, Tier) else tier
        if sandbox is None:
            sandbox = t is Tier.T3
        if force_sandbox:
            sandbox = True
        if t is Tier.T3 and not sandbox:
            raise TierViolation(
                f"{name}: T3 模块必须位于沙箱内（原文第一节：T3 只承担启发，不承担断言）"
            )
        spec = ModuleSpec(name=name, tier=t, sandbox=sandbox, note=note)
        self._modules[name] = spec
        return spec

    def spec(self, name: str) -> ModuleSpec:
        try:
            return self._modules[name]
        except KeyError as exc:  # pragma: no cover - 编程错误
            raise TierViolation(f"模块 {name!r} 未在证据分层中注册") from exc

    def tier_of(self, name: str) -> Tier:
        return self.spec(name).tier

    # ------------------------------------------------------------ 准入
    def can_drive_output(self, name: str) -> bool:
        spec = self.spec(name)
        return (not spec.sandbox) and spec.tier in (Tier.T1, Tier.T2)

    def require_output(self, name: str) -> None:
        if not self.can_drive_output(name):
            self.record_sandbox(
                module=name,
                payload={"blocked": "试图主导主系统输出"},
                reason="tier-gate",
            )
            raise TierViolation(
                f"{name}: 该模块为 {self.spec(name).tier.value} 或处于沙箱，不得主导主系统输出"
            )

    # ------------------------------------------------------------ 沙箱
    def record_sandbox(self, module: str, payload: dict[str, Any], reason: str = "") -> None:
        self._sandbox_log.append(
            {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "module": module,
                "reason": reason,
                "payload": payload,
            }
        )

    @property
    def sandbox_log(self) -> list[dict[str, Any]]:
        return list(self._sandbox_log)

    def dump_sandbox(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for item in self._sandbox_log:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------ 视图
    def snapshot(self) -> list[dict[str, Any]]:
        return [m.as_dict() for m in self._modules.values()]

    def __iter__(self) -> Iterator[ModuleSpec]:
        return iter(self._modules.values())


@dataclass
class SandboxSession:
    """with 语法：T3 模块运行的隔离上下文，产出只落到 logs/ 而不进主输出。"""

    gate: EvidenceGate
    module: str
    reason: str = ""
    results: list[dict[str, Any]] = field(default_factory=list)

    def __enter__(self) -> "SandboxSession":
        if not self.gate.spec(self.module).sandbox:
            raise TierViolation(f"{self.module}: 非沙箱模块不得使用 SandboxSession")
        return self

    def emit(self, payload: dict[str, Any], reason: str = "") -> None:
        self.results.append(payload)
        self.gate.record_sandbox(self.module, payload, reason or self.reason)

    def __exit__(self, *exc: Any) -> bool:
        return False
