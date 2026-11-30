"""跨模块异常类型。"""

from __future__ import annotations


class UontError(RuntimeError):
    """所有 uont 异常的基类。"""


class DomainMutationError(PermissionError, UontError):
    """试图在域内改写显现域 Ω（违反实现清单第 1 条）。"""


class CausalLeakError(UontError):
    """试图在本体层使用因果关系（违反定义 1 的层级声明与 7.1）。"""


class TierViolation(UontError):
    """T3 模块试图主导主系统输出（违反第一节证据分层秩序）。"""


class BackendError(UontError):
    """数值/模型后端错误。"""


class ModelNotReadyError(BackendError):
    """模型或词表尚未训练/加载。"""


class TeacherError(UontError):
    """外部教师（其他 AI）不可用或返回失败。"""


class TokenizerError(UontError):
    """词表相关错误。"""
