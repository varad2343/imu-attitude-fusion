#!/usr/bin/env python3
"""Deliberately inject known bugs and confirm the test suite catches each one.

Each mutant is a copy of include/ and src/ under build/mutants/<name>/ with
one exact text replacement (the tracked sources are never modified). The
pytest suite is then run against a shared library built from the mutant
(via ATT_SRC_ROOT / ATT_BUILD_DIR). A mutant counts as caught only if the
library builds and at least one test FAILS (an import/build error does not
count).

    python tools/mutation_check.py
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MUTANTS = [
    ("madgwick_jacobian",
     "src/attitude.c",
     "float s1 = 2.0f * q.z * f1 + 2.0f * q.w * f2 - 4.0f * q.x * f3;",
     "float s1 = 2.0f * q.z * f1 + 2.0f * q.w * f2 + 4.0f * q.x * f3;",
     "sign error in one Madgwick Jacobian term"),
    ("quat_mul_sign",
     "src/quat.c",
     "r.y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;",
     "r.y = a.w * b.y + a.x * b.z + a.y * b.w + a.z * b.x;",
     "sign error in the quaternion product (y component)"),
    ("integrate_half_angle",
     "src/quat.c",
     "float half = 0.5f * wn * dt;",
     "float half = wn * dt;",
     "gyro integration uses the full angle instead of the half angle"),
    ("mahony_feedback_sign",
     "src/attitude.c",
     "vec3_t e = vec3_cross(an, v);",
     "vec3_t e = vec3_cross(v, an);",
     "Mahony error vector reversed (positive feedback)"),
    ("mahony_integral_sign",
     "src/attitude.c",
     "    w.x += f->integral.x;",
     "    w.x -= f->integral.x;",
     "Mahony integral term applied with wrong sign on x"),
    ("accel_pitch_sign",
     "src/attitude.c",
     "pitch = atan2f(-a.x, sqrtf(a.y * a.y + a.z * a.z));",
     "pitch = atan2f(a.x, sqrtf(a.y * a.y + a.z * a.z));",
     "accel-only pitch has the wrong sign"),
    ("madgwick_nan_guard_removed",
     "src/attitude.c",
     "    if (!vec3_finite(g) || !isfinite(dt)) {\n        return;\n    }\n    qdot",
     "    qdot",
     "Madgwick no longer skips non-finite gyro samples"),
]


def make_copy(dst):
    if dst.exists():
        shutil.rmtree(dst)
    for d in ("include", "src"):
        shutil.copytree(ROOT / d, dst / d)


def run_suite(src_root):
    env = dict(os.environ)
    env["ATT_SRC_ROOT"] = str(src_root)
    env["ATT_BUILD_DIR"] = str(src_root / "out")
    env["MPLBACKEND"] = "Agg"
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-m", "not arm",
                           "-p", "no:cacheprovider", "-rfE"],
                          cwd=ROOT, env=env, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    failed = sorted({m.group(1) for m in re.finditer(r"^FAILED \S+::(\S+)", out, re.M)})
    errors = re.findall(r"^ERROR ", out, re.M)
    return proc.returncode, failed, errors, out


def main():
    base = ROOT / "build" / "mutants"
    print("baseline (no mutation) ...", flush=True)
    bdir = base / "_baseline"
    make_copy(bdir)
    rc, failed, errors, out = run_suite(bdir)
    if rc != 0:
        print(out[-3000:])
        print("ERROR: unmutated sources do not pass; aborting")
        return 1

    results = []
    ok = True
    for name, rel, old, new, desc in MUTANTS:
        print(f"mutant {name} ...", flush=True)
        mdir = base / name
        make_copy(mdir)
        path = mdir / rel
        text = path.read_text()
        n = text.count(old)
        if n != 1:
            results.append((name, desc, f"PATTERN x{n}", ""))
            ok = False
            continue
        path.write_text(text.replace(old, new))
        rc, failed, errors, out = run_suite(mdir)
        if errors and not failed:
            res = "NO-BUILD"
        elif rc != 0 and failed:
            res = "CAUGHT"
        else:
            res = "SURVIVED"
        ok = ok and res == "CAUGHT"
        results.append((name, desc, res, f"{len(failed)} failing: " + ", ".join(failed[:4])
                        + (" ..." if len(failed) > 4 else "")))

    print(f"\n{'mutant':28s} {'result':9s} caught by")
    print("-" * 90)
    for name, desc, res, by in results:
        print(f"{name:28s} {res:9s} {by}")
        print(f"{'':28s} ({desc})")
    n_caught = sum(1 for r in results if r[2] == "CAUGHT")
    print(f"\n{n_caught}/{len(results)} injected bugs caught")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
