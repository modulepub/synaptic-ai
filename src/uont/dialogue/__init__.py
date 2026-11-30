"""对话：格式、记忆、教师（外部 AI）与后训练会话。"""

from .format import normalize_answer, render_example, render_prompt
from .memory import Episode, Memory

__all__ = ["render_prompt", "render_example", "normalize_answer", "Episode", "Memory"]
