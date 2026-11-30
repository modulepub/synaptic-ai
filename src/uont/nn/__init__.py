"""数值后端：tokenizer 与神经语言模型。

只依赖 numpy，不引入深度学习框架——本工程验证的是**架构与训练闭环**，
不是算力规模。真实规模下可将层 0 的候选生成器替换为任意 Transformer
（见 docs/ARCHITECTURE.md「扩展点」）。
"""

from .nplm import NPLM, NPLMConfig, build_supervised_arrays
from .tokenizer import EOS, PAD, UNK, Tokenizer, tokenize

__all__ = ["NPLM", "NPLMConfig", "build_supervised_arrays", "Tokenizer", "tokenize", "PAD", "EOS", "UNK"]
