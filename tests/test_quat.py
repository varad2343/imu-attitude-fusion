"""Quaternion primitives in C, checked against scipy's Rotation."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from imu_sim import rot_from_wxyz, wxyz_from_rot

RNG = np.random.default_rng(42)
RANDOM_ROTS = Rotation.random(200, random_state=7)


def same_rotation(q_wxyz, r, tol):
    """Quaternions q and -q are the same rotation."""
    ref = wxyz_from_rot(r)
    return min(np.max(np.abs(q_wxyz - ref)), np.max(np.abs(q_wxyz + ref))) < tol


def test_mul_matches_scipy_composition(lib):
    for i in range(0, 200, 2):
        a, b = RANDOM_ROTS[i], RANDOM_ROTS[i + 1]
        q = lib.quat_mul(wxyz_from_rot(a), wxyz_from_rot(b))
        assert same_rotation(q, a * b, 2e-6)


def test_mul_identity_and_conjugate(lib):
    q = wxyz_from_rot(RANDOM_ROTS[3])
    assert np.allclose(lib.quat_mul(q, [1, 0, 0, 0]), q, atol=1e-7)
    qc = q * np.array([1, -1, -1, -1])
    assert np.allclose(lib.quat_mul(q, qc), [1, 0, 0, 0], atol=2e-7)


def test_rotate_matches_scipy(lib):
    for r in RANDOM_ROTS[:100]:
        v = RNG.normal(size=3)
        out = lib.quat_rotate(wxyz_from_rot(r), v)
        assert np.allclose(out, r.apply(v), atol=5e-6 * (1 + np.linalg.norm(v)))


@pytest.mark.parametrize("rate", [0.0, 1e-9, 1e-5, 0.01, 1.0, 10.0, 40.0])
def test_integrate_matches_rotvec(lib, rate):
    dt = 0.01
    for r in RANDOM_ROTS[:30]:
        axis = RNG.normal(size=3)
        w = rate * axis / np.linalg.norm(axis)
        q = lib.quat_integrate(wxyz_from_rot(r), w, dt)
        ref = r * Rotation.from_rotvec(w * dt)   # body-frame increment on the right
        assert same_rotation(q, ref, 3e-6)
        assert abs(np.linalg.norm(q) - 1) < 1e-6


def test_integrate_zero_dt_is_identity(lib):
    q = wxyz_from_rot(RANDOM_ROTS[5])
    assert np.allclose(lib.quat_integrate(q, [3, -2, 1], 0.0), q, atol=1e-7)


def test_normalize_degenerate_inputs(lib):
    assert np.allclose(lib.quat_normalize([0, 0, 0, 0]), [1, 0, 0, 0])
    assert np.allclose(lib.quat_normalize([np.nan, 0, 0, 0]), [1, 0, 0, 0])
    assert np.allclose(lib.quat_normalize([np.inf, 1, 0, 0]), [1, 0, 0, 0])
    assert np.allclose(lib.quat_normalize([0, 0, 2, 0]), [0, 0, 1, 0])


def test_angle_and_tilt_error(lib):
    for i in range(0, 100, 2):
        a, b = RANDOM_ROTS[i], RANDOM_ROTS[i + 1]
        qa, qb = wxyz_from_rot(a), wxyz_from_rot(b)
        ang = (a.inv() * b).magnitude()
        assert lib.angle_between(qa, qb) == pytest.approx(ang, abs=2e-5)
        up = np.array([0, 0, 1.0])
        ga, gb = a.inv().apply(up), b.inv().apply(up)
        tilt = np.arctan2(np.linalg.norm(np.cross(ga, gb)), ga @ gb)
        assert lib.tilt_error(qa, qb) == pytest.approx(tilt, abs=2e-5)
    # pure yaw difference has zero tilt error
    qy = wxyz_from_rot(Rotation.from_euler("z", 1.0))
    assert lib.tilt_error([1, 0, 0, 0], qy) == pytest.approx(0, abs=1e-6)


def test_from_accel_recovers_tilt(lib):
    """For attitudes away from pitch = +-90 deg, the accel-only attitude has the
    same gravity direction as the truth, and zero yaw."""
    eul = np.column_stack([RNG.uniform(-np.pi, np.pi, 200),
                           RNG.uniform(-1.4, 1.4, 200),
                           RNG.uniform(-np.pi, np.pi, 200)])
    for e in eul:
        r = Rotation.from_euler("ZYX", e)
        acc = r.inv().apply([0, 0, 9.81])
        q = lib.from_accel(acc)
        assert lib.tilt_error(q, wxyz_from_rot(r)) < 1e-5
        assert abs(rot_from_wxyz(q).as_euler("ZYX")[0]) < 1e-5


def test_from_accel_zero_vector_falls_back(lib):
    assert np.allclose(lib.from_accel([0, 0, 0]), [1, 0, 0, 0])
    assert np.allclose(lib.from_accel([np.nan, 0, 1]), [1, 0, 0, 0])
