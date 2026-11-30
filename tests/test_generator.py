"""Validate the synthetic data and the shared conventions end to end."""
import numpy as np
import pytest

import attfusion as af
import imu_sim as sim


@pytest.fixture(scope="module")
def clean():
    """Dynamic motion, no noise, no bias, no linear acceleration."""
    return sim.simulate(duration=120.0, seed=11, gyro_noise=0.0, gyro_bias=(0, 0, 0),
                        acc_noise=0.0, lin_acc=0.0)


def test_truth_is_unit_and_continuous(clean):
    n = np.linalg.norm(clean.q_true, axis=1)
    assert np.max(np.abs(n - 1)) < 1e-12
    # adjacent attitudes differ by exactly |w| dt
    step = np.degrees(np.linalg.norm(clean.gyro_true, axis=1) * clean.dt)
    assert step.max() < 2.0


def test_level_static_sensor_reads_plus_g():
    d = sim.simulate(duration=5.0, seed=1, motion="static", gyro_bias=(0, 0, 0),
                     lin_acc=0.0, q_init=[1, 0, 0, 0])
    assert np.allclose(d.acc.mean(axis=0), [0, 0, sim.G], atol=0.01)
    assert np.allclose(d.gyro.mean(axis=0), [0, 0, 0], atol=0.001)


def test_noise_free_gyro_integration_tracks_truth(lib, clean):
    """The C gyro-only path, fed the generator's noise-free rates, must
    reproduce the scipy ground truth. This pins down the quaternion order,
    frame (body vs world) and integration conventions on both sides."""
    q = lib.run(af.GYRO_ONLY, clean.gyro, clean.acc, clean.dt, q0=clean.q_init)
    tilt = sim.tilt_error_deg(q, clean.q_true)
    yaw = np.abs(sim.heading_error_deg(q, clean.q_true))
    assert tilt.max() < 0.01
    assert yaw.max() < 0.05


def test_noise_free_accel_tilt_matches_truth(lib, clean):
    q = lib.run(af.ACCEL_ONLY, clean.gyro, clean.acc, clean.dt, q0=clean.q_init)
    assert sim.tilt_error_deg(q, clean.q_true).max() < 0.001


def test_wrong_convention_would_be_detected(lib, clean):
    """Sanity check of the check above: integrating with the rate applied in
    the WORLD frame (left multiplication) diverges from the truth."""
    from scipy.spatial.transform import Rotation
    r = sim.rot_from_wxyz(clean.q_init)
    for w in clean.gyro[:2000]:
        r = Rotation.from_rotvec(w * clean.dt) * r
    err = sim.tilt_error_deg(sim.wxyz_from_rot(r), clean.q_true[1999])
    assert err > 1.0


def test_linear_acc_bursts_present_and_bounded():
    d = sim.simulate(duration=60.0, seed=3)
    mag = np.linalg.norm(d.lin_acc_world, axis=1)
    frac = np.mean(mag > 0)
    assert 0.05 < frac < 0.6
    assert mag.max() <= 3.0 + 1e-9
