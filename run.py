#!/usr/bin/env python
"""不安装包时的启动入口：

    python run.py pretrain
    python run.py demo
    python run.py chat

等价于安装后执行 uont <命令>。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from uont.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
