"""对话文本格式。

训练与推理必须共用同一格式，否则模型学到的条件分布与推理时的前缀不匹配。
"""

from __future__ import annotations

PROMPT_PREFIX = "问："
ANSWER_PREFIX = "答："

MAX_ANSWER_CHARS = 120


def render_prompt(question: str) -> str:
    q = question.strip()
    q = q.rstrip("？?。.！!") + "？"
    return f"{PROMPT_PREFIX}{q}\n{ANSWER_PREFIX}"


def render_example(question: str, answer: str) -> str:
    return f"{render_prompt(question)}{normalize_answer(answer)}"


def normalize_answer(answer: str, max_chars: int = MAX_ANSWER_CHARS) -> str:
    """清洗教师答案：去换行、去重复提问、限长。

    目的是让外部 AI 的长篇回答变成一层「短陈述」，否则字符级小模型
    在 20 token 的生成预算内只能输出碎片。
    """
    text = answer.strip()
    for marker in ("\n", "\r"):
        text = text.replace(marker, " ")
    # 去掉「答：」前缀与二次提问
    if text.startswith(ANSWER_PREFIX):
        text = text[len(ANSWER_PREFIX) :]
    for cut in ("问：", "问题：", "Q:"):
        if cut in text:
            text = text.split(cut)[0]
    text = " ".join(text.split())
    text = text.strip(" 「」\"'")
    if len(text) > max_chars:
        # 优先在句号处截断
        head = text[:max_chars]
        for stop in ("。", "；", "！", "？", ".", ";"):
            idx = head.rfind(stop)
            if idx >= max_chars // 3:
                return head[: idx + 1]
        return head
    return text


def strip_prompt(text: str, prompt: str) -> str:
    return text[len(prompt) :] if text.startswith(prompt) else text


_FILLERS = (
    "请问", "请解释", "请说明", "请介绍", "告诉我", "你知道", "什么是", "什么叫做",
)

_PARAPHRASE_TEMPLATES = (
    "请解释{}。",
    "{}是什么？",
    "关于{}，你知道什么？",
)


def topic_of(question: str) -> str:
    """抽取问题的话题核心，用于换问法与自我增广。"""
    q = question.strip().rstrip("？?。.！!")
    for filler in _FILLERS:
        q = q.replace(filler, "")
    return q.strip("，, 。.「」")[:16]


def paraphrases(question: str, n: int = 3) -> list[str]:
    """同一问题的不同问法。复述一致性探测与自我增广共用。"""
    topic = topic_of(question)
    if not topic:
        return []
    return [_PARAPHRASE_TEMPLATES[i].format(topic) for i in range(min(n, len(_PARAPHRASE_TEMPLATES)))]


def char_overlap(a: str, b: str) -> float:
    """两段文本的字符集合 Jaccard 重叠（复述一致性的极简估计量）。"""
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
