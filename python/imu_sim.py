"""Synthetic 6-axis IMU data with exact ground truth.

Ground truth is generated with scipy.spatial.transform.Rotation (independent
of the C quaternion code). The body angular rate is held constant over each
sample interval, so

    R_k = R_{k-1} * exp(w_k * dt)          (body-frame increment)

is exact, and a noise-free gyro sample w_k fully describes the motion.

Conventions: quaternions returned as [w, x, y, z]; R maps body -> world;
world z is up; the accelerometer measures specific force
    f_b = R^T (a_world + g * z_hat)
so a level sensor at rest reads (0, 0, +g).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

G = 9.81


def wxyz_from_rot(r):
    q = r.as_quat()  # scipy: scalar LAST
    return np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)


def rot_from_wxyz(q):
    q = np.asarray(q, dtype=np.float64)
    return Rotation.from_quat(np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1))


@dataclass
class ImuData:
    dt: float
    t: np.ndarray
    q_true: np.ndarray        # (n, 4) wxyz, attitude AFTER sample k
    q_init: np.ndarray        # (4,) attitude before the first sample
    gyro: np.ndarray          # (n, 3) measured, rad/s
    acc: np.ndarray           # (n, 3) measured, m/s^2
    gyro_true: np.ndarray     # (n, 3)
    lin_acc_world: np.ndarray  # (n, 3)
    bias: np.ndarray          # (3,)
    meta: dict = field(default_factory=dict)


def _rate_profile(t, rng, scale):
    """Smooth multi-sine body rate, rad/s."""
    w = np.zeros((t.size, 3))
    for axis in range(3):
        for _ in range(3):
            amp = scale * rng.uniform(0.2, 0.6)
            freq = rng.uniform(0.05, 0.6)
            phase = rng.uniform(0, 2 * np.pi)
            w[:, axis] += amp * np.sin(2 * np.pi * freq * t + phase)
    return w


def _lin_acc_bursts(t, rng, amp, every=8.0, length=(1.0, 3.0)):
    """Bursts of oscillating linear acceleration (world frame), m/s^2."""
    a = np.zeros((t.size, 3))
    start = rng.uniform(2.0, every)
    while start < t[-1]:
        dur = rng.uniform(*length)
        d = rng.normal(size=3)
        d[2] *= 0.5               # mostly horizontal, like a vehicle or hand
        d /= np.linalg.norm(d)
        f = rng.uniform(0.5, 2.0)
        m = (t >= start) & (t < start + dur)
        a[m] += amp * np.sin(2 * np.pi * f * (t[m] - start))[:, None] * d
        start += dur + rng.uniform(0.5 * every, 1.5 * every)
    return a


def simulate(duration=120.0, fs=200.0, seed=0, motion="dynamic", rate_scale=1.0,
             gyro_noise=0.005, gyro_bias=(0.02, -0.015, 0.01), acc_noise=0.05,
             lin_acc=3.0, q_init=None):
    """Generate an IMU record.

    motion: "dynamic" (multi-sine rotation) or "static" (no rotation).
    gyro_noise / acc_noise: white-noise std per sample.
    lin_acc: amplitude (m/s^2) of linear-acceleration bursts, 0 for none.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / fs
    n = int(round(duration * fs))
    t = (np.arange(n) + 1) * dt

    if motion == "dynamic":
        w_true = _rate_profile(t, rng, rate_scale)
    elif motion == "static":
        w_true = np.zeros((n, 3))
    else:
        raise ValueError(motion)

    if q_init is None:
        r0 = Rotation.from_euler("ZYX", rng.uniform(-0.5, 0.5, size=3))
    else:
        r0 = rot_from_wxyz(q_init)

    # exact propagation: compose body-frame increments on the right
    incr = Rotation.from_rotvec(w_true * dt)
    quats = np.empty((n, 4))
    r = r0
    for k in range(n):
        r = r * incr[k]
        quats[k] = r.as_quat()
    r_all = Rotation.from_quat(quats)

    a_world = _lin_acc_bursts(t, rng, lin_acc) if lin_acc > 0 else np.zeros((n, 3))
    f_world = a_world + np.array([0.0, 0.0, G])
    acc_true = r_all.inv().apply(f_world)

    bias = np.asarray(gyro_bias, dtype=np.float64)
    gyro = w_true + bias + rng.normal(scale=gyro_noise, size=(n, 3))
    acc = acc_true + rng.normal(scale=acc_noise, size=(n, 3))

    return ImuData(dt=dt, t=t, q_true=wxyz_from_rot(r_all), q_init=wxyz_from_rot(r0),
                   gyro=gyro, acc=acc, gyro_true=w_true, lin_acc_world=a_world,
                   bias=bias,
                   meta=dict(seed=seed, motion=motion, gyro_noise=gyro_noise,
                             acc_noise=acc_noise, lin_acc=lin_acc, fs=fs))


# ---------------------------------------------------------------- metrics

def tilt_error_deg(q_est, q_true):
    """Angle between the true and estimated gravity direction in the body
    frame (independent of heading), degrees. Computed with scipy."""
    up = np.array([0.0, 0.0, 1.0])
    ve = rot_from_wxyz(q_est).inv().apply(up)
    vt = rot_from_wxyz(q_true).inv().apply(up)
    c = np.clip(np.sum(ve * vt, axis=-1), -1.0, 1.0)
    s = np.linalg.norm(np.cross(ve, vt), axis=-1)
    return np.degrees(np.arctan2(s, c))


def heading_error_deg(q_est, q_true):
    """Yaw difference (ZYX Euler) wrapped to [-180, 180), degrees."""
    ye = rot_from_wxyz(q_est).as_euler("ZYX")[..., 0]
    yt = rot_from_wxyz(q_true).as_euler("ZYX")[..., 0]
    return np.degrees((ye - yt + np.pi) % (2 * np.pi) - np.pi)


def summarize(err, skip=0):
    e = np.abs(np.asarray(err)[skip:])
    return dict(rms=float(np.sqrt(np.mean(e ** 2))), mean=float(np.mean(e)),
                p95=float(np.percentile(e, 95)), max=float(np.max(e)))
