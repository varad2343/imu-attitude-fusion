"""ctypes wrapper around the C attitude library, plus the build helper.

Quaternions are numpy arrays [w, x, y, z] (scalar first).
"""
import ctypes as C
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ["src/quat.c", "src/attitude.c", "src/att_capi.c"]
WARNINGS = ["-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Wdouble-promotion",
            "-Wfloat-conversion", "-Wshadow", "-Wstrict-prototypes",
            "-Wmissing-prototypes", "-Werror"]

GYRO_ONLY, ACCEL_ONLY, MADGWICK, MAHONY = 0, 1, 2, 3
ALGO_NAMES = {GYRO_ONLY: "gyro-only", ACCEL_ONLY: "accel-only",
              MADGWICK: "Madgwick", MAHONY: "Mahony"}


def lib_name():
    if sys.platform == "win32":
        return "attfusion.dll"
    if sys.platform == "darwin":
        return "libattfusion.dylib"
    return "libattfusion.so"


def build(src_root=ROOT, out_dir=None, verbose=False):
    """Compile the shared library. Compiler: $CC, else gcc on PATH."""
    src_root = Path(src_root)
    out_dir = Path(out_dir) if out_dir else src_root / "build"
    out_dir.mkdir(parents=True, exist_ok=True)
    cc = os.environ.get("CC") or "gcc"
    if shutil.which(cc) is None and not Path(cc).exists():
        raise RuntimeError(f"C compiler '{cc}' not found (set CC or put gcc on PATH)")
    out = out_dir / lib_name()
    cmd = [cc, "-std=c11", "-O2", "-shared", "-fPIC", *WARNINGS,
           "-I", str(src_root / "include"), "-DATT_BUILD_DLL",
           *[str(src_root / s) for s in SOURCES], "-o", str(out)]
    if sys.platform == "win32":
        cmd.append("-static-libgcc")
    else:
        cmd.append("-lm")
    if verbose:
        print("$ " + " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("shared library build failed:\n" + proc.stdout + proc.stderr)
    return out


class Params(C.Structure):
    _fields_ = [("beta", C.c_float), ("kp", C.c_float), ("ki", C.c_float),
                ("acc_gate", C.c_float), ("g_ref", C.c_float)]


_F4 = C.c_float * 4
_F3 = C.c_float * 3


def _arr(values, ctype):
    return ctype(*[float(v) for v in values])


class AttLib:
    def __init__(self, path):
        self.path = str(path)
        self._lib = C.CDLL(self.path)
        L = self._lib
        fp = C.POINTER(C.c_float)
        L.att_api_version.restype = C.c_int
        L.att_run_batch.argtypes = [C.c_int, C.POINTER(Params), fp, fp, fp, C.c_int,
                                    C.c_float, fp, fp]
        L.att_run_batch.restype = C.c_int
        for name in ("att_quat_mul", "att_quat_rotate"):
            getattr(L, name).argtypes = [fp, fp, fp]
            getattr(L, name).restype = None
        L.att_quat_integrate.argtypes = [fp, fp, C.c_float, fp]
        L.att_quat_normalize.argtypes = [fp, fp]
        L.att_quat_tilt_error.argtypes = [fp, fp]
        L.att_quat_tilt_error.restype = C.c_float
        L.att_quat_angle_between.argtypes = [fp, fp]
        L.att_quat_angle_between.restype = C.c_float
        L.att_from_accel_arr.argtypes = [fp, fp]
        L.att_madgwick_step.argtypes = [fp, fp, fp, C.c_float, C.c_float, fp]
        assert L.att_api_version() == 1

    # ---- batch estimator ----
    def run(self, algo, gyro, acc, dt, q0=(1, 0, 0, 0), beta=0.1, kp=1.0, ki=0.0,
            acc_gate=0.0, g_ref=9.81, return_bias=False):
        gyro = np.ascontiguousarray(gyro, dtype=np.float32)
        acc = np.ascontiguousarray(acc, dtype=np.float32)
        n = gyro.shape[0]
        assert gyro.shape == (n, 3) and acc.shape == (n, 3)
        q_out = np.zeros((n, 4), dtype=np.float32)
        b_out = np.zeros((n, 3), dtype=np.float32)
        q0a = np.ascontiguousarray(q0, dtype=np.float32)
        p = Params(beta, kp, ki, acc_gate, g_ref)
        fp = C.POINTER(C.c_float)
        rc = self._lib.att_run_batch(
            algo, C.byref(p), q0a.ctypes.data_as(fp), gyro.ctypes.data_as(fp),
            acc.ctypes.data_as(fp), n, dt, q_out.ctypes.data_as(fp),
            b_out.ctypes.data_as(fp))
        if rc != 0:
            raise ValueError(f"att_run_batch returned {rc}")
        return (q_out, b_out) if return_bias else q_out

    # ---- single-call helpers ----
    def quat_mul(self, a, b):
        out = _F4()
        self._lib.att_quat_mul(_arr(a, _F4), _arr(b, _F4), out)
        return np.array(out[:], dtype=np.float64)

    def quat_rotate(self, q, v):
        out = _F3()
        self._lib.att_quat_rotate(_arr(q, _F4), _arr(v, _F3), out)
        return np.array(out[:], dtype=np.float64)

    def quat_integrate(self, q, w, dt):
        out = _F4()
        self._lib.att_quat_integrate(_arr(q, _F4), _arr(w, _F3), dt, out)
        return np.array(out[:], dtype=np.float64)

    def quat_normalize(self, q):
        out = _F4()
        self._lib.att_quat_normalize(_arr(q, _F4), out)
        return np.array(out[:], dtype=np.float64)

    def tilt_error(self, a, b):
        return float(self._lib.att_quat_tilt_error(_arr(a, _F4), _arr(b, _F4)))

    def angle_between(self, a, b):
        return float(self._lib.att_quat_angle_between(_arr(a, _F4), _arr(b, _F4)))

    def from_accel(self, acc):
        out = _F4()
        self._lib.att_from_accel_arr(_arr(acc, _F3), out)
        return np.array(out[:], dtype=np.float64)

    def madgwick_step(self, q, gyro, acc, beta, dt):
        out = _F4()
        self._lib.att_madgwick_step(_arr(q, _F4), _arr(gyro, _F3), _arr(acc, _F3),
                                    beta, dt, out)
        return np.array(out[:], dtype=np.float64)
