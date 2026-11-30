import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
os.environ.setdefault("MPLBACKEND", "Agg")

import attfusion as af  # noqa: E402


@pytest.fixture(scope="session")
def lib():
    """Build the C shared library once per session and load it.

    ATT_SRC_ROOT / ATT_BUILD_DIR let tools/mutation_check.py point the
    suite at a mutated copy of the sources."""
    src = Path(os.environ.get("ATT_SRC_ROOT", ROOT))
    out = Path(os.environ.get("ATT_BUILD_DIR", ROOT / "build" / "pytest"))
    return af.AttLib(af.build(src, out))
