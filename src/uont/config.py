"""配置加载。

配置文件使用 TOML（Python 3.11+ 标准库 tomllib），不引入额外依赖。
配置中的相对路径一律相对 **项目根目录** 解析，避免受调用时工作目录影响。
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.toml"


class Config:
    """只读配置视图，支持点号路径访问。"""

    def __init__(self, data: dict[str, Any], source: Path | None = None) -> None:
        self._data = data
        self.source = source
        self.project_root = PROJECT_ROOT

    # ---------------------------------------------------------------- 构造
    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        p = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        with p.open("rb") as fh:
            data = tomllib.load(fh)
        return cls(data, source=p)

    # ---------------------------------------------------------------- 访问
    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self._data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def section(self, name: str) -> dict[str, Any]:
        sec = self._data.get(name, {})
        if not isinstance(sec, dict):
            raise KeyError(f"配置节 {name!r} 不是表")
        return sec

    def path(self, dotted: str, default: str | None = None) -> Path:
        raw = self.get(dotted, default)
        if raw is None:
            raise KeyError(f"配置项 {dotted!r} 缺失")
        p = Path(str(raw))
        return p if p.is_absolute() else PROJECT_ROOT / p

    # ---------------------------------------------------------------- 目录
    def ensure_dirs(self) -> dict[str, Path]:
        dirs = {
            "artifacts": self.path("project.artifacts_dir"),
            "logs": self.path("project.logs_dir"),
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        return dirs

    def as_dict(self) -> dict[str, Any]:
        return self._data

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"Config(source={self.source})"
