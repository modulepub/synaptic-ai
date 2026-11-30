"""训练：预训练（基本学习能力）、对话后训练（SFT）、自我训练闭环。"""

from .corpus import QAPair, build_corpus, load_pairs, parse_qa, synthetic_variants
from .pretrain import Bundle, ensure_bundle, pretrain, save_bundle, load_bundle
from .sft import DialogueFineTuner, SFTResult
from .selftrain import SelfTrainer, SelfTrainReport

__all__ = [
    "QAPair",
    "build_corpus",
    "load_pairs",
    "parse_qa",
    "synthetic_variants",
    "Bundle",
    "pretrain",
    "ensure_bundle",
    "save_bundle",
    "load_bundle",
    "DialogueFineTuner",
    "SFTResult",
    "SelfTrainer",
    "SelfTrainReport",
]
