#!/usr/bin/env python3
"""Compare the fusion filters with the gyro-only and accel-only baselines on
synthetic data with known ground truth. Prints a Markdown table and writes
build/results.md and build/tilt_error.png.

Filter gains were chosen on seed 0 only; the numbers reported here use
seeds 1..5, which were not used for tuning.

    python tools/evaluate.py
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402

import attfusion as af  # noqa: E402
import imu_sim as sim  # noqa: E402

GAINS = dict(beta=0.05, kp=0.5, ki=0.05)   # tuned on seed 0
EVAL_SEEDS = [1, 2, 3, 4, 5]
SKIP_S = 5.0                                 # settling time excluded from stats

ESTIMATORS = [
    ("gyro-only", af.GYRO_ONLY, {}),
    ("accel-only", af.ACCEL_ONLY, {}),
    ("Madgwick", af.MADGWICK, {"beta": GAINS["beta"]}),
    ("Mahony (PI)", af.MAHONY, {"kp": GAINS["kp"], "ki": GAINS["ki"]}),
    ("Madgwick + gate", af.MADGWICK, {"beta": GAINS["beta"], "acc_gate": 0.1}),
    ("Mahony (PI) + gate", af.MAHONY, {"kp": GAINS["kp"], "ki": GAINS["ki"], "acc_gate": 0.1}),
]

SCENARIOS = [
    ("dynamic, linear-acc bursts", dict(motion="dynamic", lin_acc=3.0)),
    ("dynamic, no linear acc", dict(motion="dynamic", lin_acc=0.0)),
]


def evaluate(lib, data, algo, kw):
    q = lib.run(algo, data.gyro, data.acc, data.dt, q0=data.q_init, **kw)
    skip = int(SKIP_S / data.dt)
    tilt = sim.tilt_error_deg(q, data.q_true)
    yaw = sim.heading_error_deg(q, data.q_true)
    return q, sim.summarize(tilt, skip), sim.summarize(yaw, skip), tilt


def convergence_time(lib, algo, kw, seed):
    """Static sensor tilted ~40 deg, filter starts at identity: time until
    the tilt error stays below 2 deg."""
    q_true0 = sim.wxyz_from_rot(sim.Rotation.from_euler("ZYX", [0.3, 0.5, -0.5]))
    d = sim.simulate(duration=60.0, seed=seed, motion="static", lin_acc=0.0,
                     q_init=q_true0)
    q = lib.run(algo, d.gyro, d.acc, d.dt, q0=(1, 0, 0, 0), **kw)
    e = sim.tilt_error_deg(q, d.q_true)
    above = np.nonzero(e >= 2.0)[0]
    if above.size == 0:
        return 0.0, float(e[0])
    if above[-1] == e.size - 1:
        return float("inf"), float(e[0])
    return float(d.t[above[-1] + 1]), float(e[0])


def main():
    lib = af.AttLib(af.build())
    lines = []
    out = lines.append
    out(f"Gains (tuned on seed 0): Madgwick beta={GAINS['beta']}, "
        f"Mahony kp={GAINS['kp']} ki={GAINS['ki']}; gate = 10% of |g|.")
    out(f"Evaluation seeds {EVAL_SEEDS}, 120 s at 200 Hz each, first {SKIP_S:.0f} s excluded.")
    out("Gyro: bias (0.02, -0.015, 0.01) rad/s, noise 0.005 rad/s; "
        "accel noise 0.05 m/s^2.\n")
    plot_data = None
    for sname, skw in SCENARIOS:
        out(f"### {sname}\n")
        out("| estimator | tilt RMS (deg) | tilt p95 (deg) | tilt max (deg) | yaw RMS (deg) |")
        out("|---|---|---|---|---|")
        for ename, algo, kw in ESTIMATORS:
            rms, p95, mx, yaw = [], [], [], []
            for seed in EVAL_SEEDS:
                d = sim.simulate(seed=seed, **skw)
                _, ts, ys, tilt = evaluate(lib, d, algo, kw)
                rms.append(ts["rms"])
                p95.append(ts["p95"])
                mx.append(ts["max"])
                yaw.append(ys["rms"])
                if plot_data is None and seed == EVAL_SEEDS[0]:
                    plot_data = {"t": d.t, "lin": np.linalg.norm(d.lin_acc_world, axis=1)}
                if seed == EVAL_SEEDS[0] and skw["lin_acc"] > 0 and "gate" not in ename:
                    plot_data[ename] = tilt
            yaw_s = "n/a (unobservable)" if algo == af.ACCEL_ONLY else f"{np.mean(yaw):.2f}"
            out(f"| {ename} | {np.mean(rms):.3f} | {np.mean(p95):.3f} | "
                f"{np.max(mx):.2f} | {yaw_s} |")
        out("")
        out("Tilt RMS and p95 are averaged over seeds; max is the worst seed.\n")

    out("### Convergence from a wrong initial attitude (static, ~40 deg tilt, start at identity)\n")
    out("| estimator | initial tilt error (deg) | time to stay < 2 deg (s) |")
    out("|---|---|---|")
    for ename, algo, kw in ESTIMATORS[2:4]:
        times = []
        e0 = 0.0
        for seed in EVAL_SEEDS:
            tc, e0 = convergence_time(lib, algo, kw, seed)
            times.append(tc)
        out(f"| {ename} | {e0:.1f} | {np.mean(times):.2f} (range {min(times):.2f}-{max(times):.2f}) |")
    out("")

    # host timing (informational only: x86-64 PC, not the target MCU)
    d = sim.simulate(seed=1)
    out("### Host execution time (x86-64 PC via ctypes batch call, informational)\n")
    out("| estimator | ns per sample |")
    out("|---|---|")
    for ename, algo, kw in ESTIMATORS[:4]:
        best = float("inf")
        for _ in range(5):
            t0 = time.perf_counter()
            lib.run(algo, d.gyro, d.acc, d.dt, q0=d.q_init, **kw)
            best = min(best, time.perf_counter() - t0)
        out(f"| {ename} | {best / d.t.size * 1e9:.0f} |")
    out("")

    text = "\n".join(lines)
    print(text)
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    (build / "results.md").write_text(text + "\n")

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                               gridspec_kw={"height_ratios": [3, 1]})
        for name in ("gyro-only", "accel-only", "Madgwick", "Mahony (PI)"):
            ax[0].plot(plot_data["t"], plot_data[name], label=name, lw=0.8)
        ax[0].set_ylabel("tilt error (deg)")
        ax[0].set_ylim(0, 30)
        ax[0].legend(loc="upper left")
        ax[0].grid(alpha=0.3)
        ax[1].plot(plot_data["t"], plot_data["lin"], color="k", lw=0.8)
        ax[1].set_ylabel("|lin. acc| (m/s^2)")
        ax[1].set_xlabel("time (s)")
        ax[1].grid(alpha=0.3)
        fig.suptitle(f"Synthetic IMU, seed {EVAL_SEEDS[0]}")
        fig.tight_layout()
        fig.savefig(build / "tilt_error.png", dpi=110)
        print(f"\nwrote {build / 'results.md'} and {build / 'tilt_error.png'}")
    except Exception as exc:  # plotting is optional
        print(f"plot skipped: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
