"""Compile-only check of the filter core for a Cortex-M0+ (no FPU, soft float).

Fails (does not skip) if arm-none-eabi-gcc is missing, so a broken toolchain
setup is noticed. Deselect with `-m "not arm"` if needed.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CORE = ["src/quat.c", "src/attitude.c"]
FLAGS = ["-mcpu=cortex-m0plus", "-mthumb", "-std=c11", "-Os", "-ffreestanding",
         "-ffunction-sections", "-fdata-sections",
         "-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Wdouble-promotion",
         "-Wfloat-conversion", "-Wshadow", "-Wstrict-prototypes",
         "-Wmissing-prototypes", "-Werror"]


@pytest.mark.arm
def test_core_compiles_for_cortex_m0plus():
    cc = shutil.which("arm-none-eabi-gcc")
    if cc is None:
        pytest.fail("arm-none-eabi-gcc not found on PATH")
    out_dir = ROOT / "build" / "arm"
    out_dir.mkdir(parents=True, exist_ok=True)
    objs = []
    for src in CORE:
        obj = out_dir / (Path(src).stem + ".o")
        proc = subprocess.run([cc, *FLAGS, "-I", str(ROOT / "include"), "-c",
                               str(ROOT / src), "-o", str(obj)],
                              capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        objs.append(str(obj))
    size = shutil.which("arm-none-eabi-size")
    if size:
        print(subprocess.run([size, *objs], capture_output=True, text=True).stdout)
