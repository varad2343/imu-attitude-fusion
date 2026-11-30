"""Attitude filters vs. ground truth and vs. the two baselines."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import attfusion as af
import imu_sim as sim

BETA = 0.05            # gains tuned on seed 0 (see tools/evaluate.py)
KP, KI = 0.5, 0.05
SKIP = 1000            # first 5 s at 200 Hz


# ------------------------------------------------------------ reference step

def np_qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def gravity_poly(q):
    """R(q)^T [0,0,1] as the homogeneous quadratic used by the filter."""
    w, x, y, z = q
    return np.array([2 * (x * z - w * y), 2 * (w * x + y * z), 1 - 2 * (x * x + y * y)])


def ref_madgwick_step(q, gyro, acc, beta, dt):
    """float64 reference: numerical Jacobian, no shared code with C."""
    a = np.asarray(acc, float) / np.linalg.norm(acc)
    f = gravity_poly(q) - a
    J = np.zeros((3, 4))
    h = 1e-7
    for i in range(4):
        dq = np.zeros(4)
        dq[i] = h
        J[:, i] = (gravity_poly(q + dq) - gravity_poly(q - dq)) / (2 * h)
    grad = J.T @ f
    qdot = 0.5 * np_qmul(q, np.concatenate([[0.0], gyro]))
    if np.linalg.norm(grad) > 0:
        qdot = qdot - beta * grad / np.linalg.norm(grad)
    qn = q + qdot * dt
    return qn / np.linalg.norm(qn)


def test_gravity_poly_matches_scipy():
    for r in Rotation.random(50, random_state=3):
        q = sim.wxyz_from_rot(r)
        assert np.allclose(gravity_poly(q), r.inv().apply([0, 0, 1]), atol=1e-12)


def test_madgwick_step_matches_reference(lib):
    rng = np.random.default_rng(5)
    for r in Rotation.random(200, random_state=9):
        q = sim.wxyz_from_rot(r)
        g = rng.normal(scale=1.0, size=3)
        a = rng.normal(size=3) + [0, 0, 9.81]
        beta = rng.uniform(0.01, 1.0)
        out = lib.madgwick_step(q, g, a, beta, 0.01)
        ref = ref_madgwick_step(q, g, a, beta, 0.01)
        assert np.max(np.abs(out - ref)) < 2e-6


def test_madgwick_step_descends(lib):
    """With zero rate, one step must reduce the tilt error."""
    rng = np.random.default_rng(6)
    for r in Rotation.random(100, random_state=2):
        q = sim.wxyz_from_rot(r)
        true = sim.wxyz_from_rot(r * Rotation.from_rotvec(rng.normal(scale=0.3, size=3)))
        acc = sim.rot_from_wxyz(true).inv().apply([0, 0, 9.81])
        before = lib.tilt_error(q, true)
        after = lib.tilt_error(lib.madgwick_step(q, [0, 0, 0], acc, 0.5, 0.01), true)
        assert after < before


# ------------------------------------------------------------ helpers

def run_all(lib, d, **gate):
    return {
        "gyro": lib.run(af.GYRO_ONLY, d.gyro, d.acc, d.dt, q0=d.q_init),
        "accel": lib.run(af.ACCEL_ONLY, d.gyro, d.acc, d.dt, q0=d.q_init),
        "madgwick": lib.run(af.MADGWICK, d.gyro, d.acc, d.dt, q0=d.q_init, beta=BETA, **gate),
        "mahony": lib.run(af.MAHONY, d.gyro, d.acc, d.dt, q0=d.q_init, kp=KP, ki=KI, **gate),
    }


def tilt_rms(q, d):
    return sim.summarize(sim.tilt_error_deg(q, d.q_true), SKIP)["rms"]


@pytest.fixture(scope="module", params=[1, 2])
def dynamic(request):
    return sim.simulate(duration=60.0, seed=request.param)


# ------------------------------------------------------------ comparisons

def test_fusion_beats_both_baselines_on_tilt(lib, dynamic):
    res = {k: tilt_rms(q, dynamic) for k, q in run_all(lib, dynamic).items()}
    print(res)
    for f in ("madgwick", "mahony"):
        assert res[f] < 0.4 * res["accel"], res
        assert res[f] < 0.1 * res["gyro"], res
        assert res[f] < 2.0, res


def test_fusion_max_tilt_error_bounded(lib, dynamic):
    out = run_all(lib, dynamic)
    for f in ("madgwick", "mahony"):
        mx = sim.summarize(sim.tilt_error_deg(out[f], dynamic.q_true), SKIP)["max"]
        acc_mx = sim.summarize(sim.tilt_error_deg(out["accel"], dynamic.q_true), SKIP)["max"]
        assert mx < 8.0
        assert mx < 0.6 * acc_mx


def test_madgwick_beats_accel_only_without_linear_acc(lib):
    d = sim.simulate(duration=60.0, seed=4, lin_acc=0.0)
    out = run_all(lib, d)
    assert tilt_rms(out["madgwick"], d) < tilt_rms(out["accel"], d)


def test_heading_is_not_corrected_by_madgwick(lib, dynamic):
    """6-axis fusion cannot observe yaw: Madgwick's heading drifts like the
    gyro's (documented limitation, kept as a test so it is not forgotten)."""
    out = run_all(lib, dynamic)
    yaw_m = np.abs(sim.heading_error_deg(out["madgwick"], dynamic.q_true))[-1]
    assert yaw_m > 10.0


def test_mahony_bias_estimate_static_level(lib):
    """Static and level: the x/y gyro bias is observable through tilt and the
    integral term converges to it. z (yaw) bias is not observable here."""
    bias = np.array([0.02, -0.015, 0.01])
    d = sim.simulate(duration=120.0, seed=8, motion="static", lin_acc=0.0,
                     gyro_bias=bias, q_init=[1, 0, 0, 0])
    q, b = lib.run(af.MAHONY, d.gyro, d.acc, d.dt, q0=d.q_init, kp=KP, ki=KI,
                   return_bias=True)
    est = b[-2000:].mean(axis=0)
    assert abs(est[0] - bias[0]) < 0.002
    assert abs(est[1] - bias[1]) < 0.002
    assert sim.tilt_error_deg(q[-1:], d.q_true[-1:])[0] < 0.5


@pytest.mark.parametrize("algo,kw", [(af.MADGWICK, {"beta": BETA}),
                                     (af.MAHONY, {"kp": KP, "ki": KI})])
def test_converges_from_wrong_initial_attitude(lib, algo, kw):
    q_true0 = sim.wxyz_from_rot(Rotation.from_euler("ZYX", [0.3, 0.5, -0.5]))
    d = sim.simulate(duration=40.0, seed=21, motion="static", lin_acc=0.0, q_init=q_true0)
    q = lib.run(algo, d.gyro, d.acc, d.dt, q0=[1, 0, 0, 0], **kw)
    e = sim.tilt_error_deg(q, d.q_true)
    assert e[0] > 30.0
    assert e[-1000:].max() < 1.0        # last 5 s


# ------------------------------------------------------------ robustness

@pytest.mark.parametrize("algo", [af.MADGWICK, af.MAHONY])
def test_quaternion_stays_unit(lib, algo, dynamic):
    q = lib.run(algo, dynamic.gyro, dynamic.acc, dynamic.dt, q0=dynamic.q_init,
                beta=BETA, kp=KP, ki=KI)
    assert np.max(np.abs(np.linalg.norm(q.astype(np.float64), axis=1) - 1)) < 1e-5


@pytest.mark.parametrize("algo", [af.MADGWICK, af.MAHONY])
def test_bad_samples_do_not_produce_nan(lib, algo):
    d = sim.simulate(duration=10.0, seed=5)
    gyro, acc = d.gyro.copy(), d.acc.copy()
    acc[100:200] = 0.0            # free fall / sensor dropout
    acc[300] = np.nan
    acc[301] = np.inf
    acc[400] = 1e30
    gyro[500] = np.nan
    q = lib.run(algo, gyro, acc, d.dt, q0=d.q_init, beta=BETA, kp=KP, ki=KI)
    assert np.all(np.isfinite(q))
    # a NaN gyro sample is skipped entirely
    assert np.array_equal(q[500], q[499])
    if algo == af.MADGWICK:
        # zero accel: the step is the uncorrected (beta = 0) gyro step
        qg = lib.run(af.MADGWICK, gyro[150:151], acc[150:151], d.dt, q0=q[149], beta=0.0)
        assert np.allclose(q[150], qg[0], atol=1e-6)


@pytest.mark.parametrize("algo", [af.MADGWICK, af.MAHONY])
def test_zero_dt_leaves_attitude_unchanged(lib, algo):
    d = sim.simulate(duration=1.0, seed=6)
    q = lib.run(algo, d.gyro, d.acc, 0.0, q0=d.q_init, beta=BETA, kp=KP, ki=KI)
    q0 = d.q_init / np.linalg.norm(d.q_init)
    assert np.allclose(q[-1], q0, atol=1e-6)


def test_accel_gate_rejects_inconsistent_magnitude(lib):
    d = sim.simulate(duration=5.0, seed=7, lin_acc=0.0)
    acc = d.acc.copy()
    acc[200:400] *= 1.5          # 50% magnitude error: gated out at 10%
    q_gate = lib.run(af.MADGWICK, d.gyro, acc, d.dt, q0=d.q_init, beta=BETA,
                     acc_gate=0.1, g_ref=9.81)
    q_ref = lib.run(af.MADGWICK, d.gyro[200:400], acc[200:400], d.dt, q0=q_gate[199],
                    beta=0.0)
    assert np.allclose(q_gate[399], q_ref[-1], atol=1e-5)


def test_batch_rejects_bad_algo(lib):
    d = sim.simulate(duration=0.1, seed=1)
    with pytest.raises(ValueError):
        lib.run(99, d.gyro, d.acc, d.dt)
