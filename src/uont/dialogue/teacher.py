"""教师路由：不懂就问「别的 AI」。

三条通道，按配置顺序回退：

1. **OpenAI 兼容接口**（DeepSeek / OpenAI / 本地 vLLM 均可）：真实外部 AI。
   环境变量：UONT_TEACHER_API_KEY / UONT_TEACHER_BASE_URL / UONT_TEACHER_MODEL；
2. **离线知识库**：BM25 式检索 data/knowledge 下的条目，无需联网，
   用于可复现实验与无密钥环境；
3. **MockTeacher**：测试用，返回预置答案。

所有教师答案进入系统时一律标记为 T2（反推/未经本系统核验），
只有经过重复确认才可能被自我建模抬升到 T1——这条纪律由 SelfModel.learn 执行。
"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

from ..errors import TeacherError
from ..nn.tokenizer import tokenize


@dataclass
class TeacherAnswer:
    text: str
    provider: str
    tier: str = "T2"
    confidence: float = 0.5
    latency_ms: float = 0.0
    raw: dict = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "provider": self.provider,
            "tier": self.tier,
            "confidence": round(self.confidence, 4),
            "latency_ms": round(self.latency_ms, 2),
            "chars": len(self.text),
        }


class Teacher(Protocol):
    name: str

    def available(self) -> bool: ...

    def ask(self, question: str) -> TeacherAnswer: ...


# ------------------------------------------------------------------ 离线知识库
class LocalKnowledgeTeacher:
    """在本地知识库里检索最相关条目。

    用 IDF 加权覆盖率而不是向量检索：零依赖、可复现、可在报告里逐条核对。
    """

    name = "local_kb"

    def __init__(self, kb_dir: Path | None = None, files: Sequence[Path] | None = None,
                 min_score: float = 0.05) -> None:
        self.min_score = min_score
        self.entries: list[tuple[str, str]] = []
        paths: list[Path] = list(files or [])
        if kb_dir is not None and kb_dir.exists():
            paths.extend(sorted(kb_dir.glob("*.md")))
            paths.extend(sorted(kb_dir.glob("*.txt")))
        for p in paths:
            self.entries.extend(self._parse(p))
        self._idf = self._build_idf()

    # ------------------------------------------------------------ 解析
    @staticmethod
    def _parse(path: Path) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        q: str | None = None
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line.startswith("问：") or line.startswith("Q:"):
                q = line.split("：", 1)[-1].split(":", 1)[-1].strip()
            elif (line.startswith("答：") or line.startswith("A:")) and q is not None:
                a = line.split("：", 1)[-1].split(":", 1)[-1].strip()
                if a:
                    out.append((q, a))
                q = None
        return out

    def _build_idf(self) -> dict[str, float]:
        df: dict[str, int] = {}
        for q, _ in self.entries:
            for t in set(tokenize(q)):
                df[t] = df.get(t, 0) + 1
        n = max(len(self.entries), 1)
        return {t: math.log(1.0 + n / (1.0 + c)) for t, c in df.items()}

    # ------------------------------------------------------------ 检索
    def score(self, question: str, entry_question: str) -> float:
        q = set(tokenize(question))
        e = set(tokenize(entry_question))
        if not q:
            return 0.0
        inter = q & e
        num = sum(self._idf.get(t, 1.0) for t in inter)
        den = sum(self._idf.get(t, 1.0) for t in q)
        return num / den if den > 0 else 0.0

    def available(self) -> bool:
        return bool(self.entries)

    def ask(self, question: str) -> TeacherAnswer:
        t0 = time.perf_counter()
        best, best_score = None, 0.0
        for q, a in self.entries:
            s = self.score(question, q)
            if s > best_score:
                best, best_score = (q, a), s
        if best is None or best_score < self.min_score:
            raise TeacherError(f"本地知识库无相关条目（最高分 {best_score:.3f}）")
        return TeacherAnswer(
            text=best[1],
            provider=f"{self.name}:{best[0][:20]}",
            tier="T2",
            confidence=float(min(1.0, best_score)),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            raw={"matched_question": best[0], "score": round(best_score, 4)},
        )


# ------------------------------------------------------------------ 外部 AI
class OpenAICompatTeacher:
    """OpenAI 兼容的 chat/completions 接口（DeepSeek、OpenAI、vLLM 通用）。"""

    name = "openai"

    SYSTEM_PROMPT = (
        "你是一个知识教师。请用一句简短的中文陈述回答问题，"
        "不超过四十个字，不要重复问题，不要解释推理过程。"
    )

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str,
        timeout: float = 20.0,
        max_tokens: int = 128,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or ""
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens

    def available(self) -> bool:
        return bool(self.api_key and self.base_url)

    def ask(self, question: str) -> TeacherAnswer:
        if not self.available():
            raise TeacherError("未配置外部 AI 凭据（UONT_TEACHER_API_KEY）")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            "temperature": 0.2,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                text = data["choices"][0]["message"]["content"]
                return TeacherAnswer(
                    text=str(text).strip(),
                    provider=f"{self.name}:{self.model}",
                    tier="T2",
                    confidence=0.6,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    raw={"usage": data.get("usage", {})},
                )
            except (urllib.error.URLError, KeyError, IndexError, TimeoutError, OSError) as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(0.5)
        raise TeacherError(f"外部 AI 调用失败：{last_error}")


# ------------------------------------------------------------------ Mock
class MockTeacher:
    name = "mock"

    def __init__(self, answers: dict[str, str] | None = None, default: str = "未知。") -> None:
        self.answers = answers or {}
        self.default = default
        self.calls: list[str] = []

    def available(self) -> bool:
        return True

    def ask(self, question: str) -> TeacherAnswer:
        self.calls.append(question)
        for k, v in self.answers.items():
            if k in question:
                return TeacherAnswer(text=v, provider="mock", tier="T2", confidence=0.9)
        return TeacherAnswer(text=self.default, provider="mock", tier="T2", confidence=0.2)


# ------------------------------------------------------------------ 路由
class TeacherRouter:
    """按顺序尝试教师；失败则回退，并记录日志。"""

    def __init__(self, providers: Sequence[Teacher], log_path: Path | None = None) -> None:
        self.providers = list(providers)
        self.log_path = log_path
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
        self.history: list[dict[str, object]] = []

    def available(self) -> bool:
        return any(p.available() for p in self.providers)

    def ask(self, question: str) -> TeacherAnswer:
        errors: list[str] = []
        for p in self.providers:
            if not p.available():
                errors.append(f"{p.name}: 不可用")
                continue
            try:
                ans = p.ask(question)
            except TeacherError as exc:
                errors.append(f"{p.name}: {exc}")
                continue
            self._log(question, ans, errors)
            return ans
        self._log(question, None, errors)
        raise TeacherError("全部教师不可用：" + "；".join(errors))

    def _log(self, question: str, ans: TeacherAnswer | None, errors: list[str]) -> None:
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "question": question,
            "ok": ans is not None,
            "answer": (ans.text if ans else ""),
            "provider": (ans.provider if ans else ""),
            "errors": errors,
        }
        self.history.append(rec)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_teacher_router(cfg, log_path: Path | None = None) -> TeacherRouter:
    """按配置构造教师链，密钥从环境变量读取（不写进仓库）。"""
    order = list(cfg.get("teacher.order", ["openai", "local_kb"]))
    providers: list[Teacher] = []
    for name in order:
        if name == "openai":
            api_key = os.environ.get("UONT_TEACHER_API_KEY", "")
            base_url = os.environ.get("UONT_TEACHER_BASE_URL", str(cfg.get("teacher.base_url", "")))
            model = os.environ.get("UONT_TEACHER_MODEL", str(cfg.get("teacher.model", "deepseek-chat")))
            providers.append(
                OpenAICompatTeacher(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    timeout=float(cfg.get("teacher.timeout", 20)),
                    max_tokens=int(cfg.get("teacher.max_tokens", 128)),
                )
            )
        elif name == "local_kb":
            providers.append(
                LocalKnowledgeTeacher(
                    kb_dir=cfg.path("teacher.local_kb_dir", "data/knowledge"),
                    min_score=float(cfg.get("teacher.min_score", 0.05)),
                )
            )
    return TeacherRouter(providers, log_path=log_path)
