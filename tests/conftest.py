"""测试用的临时目录。

不用 pytest 自带的 tmp_path：它走 tempfile.mkdtemp，在本机 DSH 沙箱下会创建
0o700 的目录，随后连自己都进不去（WinError 5）。这里改成在仓库内建 .tmp/，
用默认权限创建，测试结束删掉。
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

TMP_ROOT = Path(__file__).parent / ".tmp"


@pytest.fixture
def workdir(request) -> Path:
    base = TMP_ROOT / request.node.name
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)
