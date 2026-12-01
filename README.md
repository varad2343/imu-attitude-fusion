# imu-attitude-fusion

![imu-attitude-fusion technical overview](docs/figure.jpg)

Quaternion attitude estimation from a 6-axis IMU (gyroscope and accelerometer), written in C11 using only `float`. The C code is built as a shared library and tested from Python against synthetic IMU data whose true attitude is known exactly. Each fusion filter is compared with two baselines: gyro-only integration and accelerometer-only tilt.

## Features

- **Quaternion core (`src/quat.c`)**
  - product, conjugate, normalisation (which falls back safely on zero or NaN input)
  - vector rotation in both directions
  - integration of the exact exponential map, with a Taylor branch for tiny rates
  - angle error and tilt error
- **Estimators (`src/attitude.c`)**
  - **Madgwick** gradient-descent filter in IMU form. The Jacobian is derived and written out explicitly.
  - **Mahony** nonlinear complementary filter with PI feedback. Its integral term estimates the gyro bias.
  - **Baselines:** gyro-only integration, and accel-only tilt (roll and pitch from gravity, with yaw set to 0).
  - **Optional accelerometer gating:** the accelerometer correction is skipped when `|a|` differs from g by more than a set fraction.
  - **Robustness:** a non-finite gyro sample or `dt` is skipped. A zero or non-finite accelerometer sample falls back to gyro-only integration for that step.
- **Strict float build.** The code compiles with `-Wdouble-promotion -Wfloat-conversion -Wconversion -Werror` and contains no `double` anywhere.
- **Flat C API (`src/att_capi.c`)** for ctypes. It runs a whole batch of samples in a single call.
- **Synthetic IMU generator (`python/imu_sim.py`)** with ground truth from `scipy.spatial.transform.Rotation`, which is independent of the C code.
  - multi-sine 3-D rotation
  - gyro bias and white noise
  - accelerometer noise
  - bursts of linear acceleration that corrupt the gravity reference

Conventions:
- Quaternions are scalar-first, `[w, x, y, z]`.
- `q` rotates body vectors into the world frame.
- The world z-axis points up.
- A level accelerometer at rest reads `(0, 0, +g)`.
- Note that scipy stores quaternions scalar-last. The generator converts explicitly.

```
include/  quat.h  attitude.h  att_capi.h
src/      quat.c  attitude.c  att_capi.c
python/   attfusion.py (build + ctypes wrapper)   imu_sim.py (generator + metrics)
tests/    pytest suite
tools/    evaluate.py (comparison report + plot)   mutation_check.py (injected bugs)
docs/     tilt_error.png
```

## How to run

You need Python 3 with numpy, scipy, matplotlib and pytest. You also need a C compiler: `$CC` if it is set, otherwise `gcc` on PATH. `arm-none-eabi-gcc` must be on PATH for the Cortex-M0+ compile check.

```sh
python -m pytest                  # builds the shared library, runs every test (one command)
python tools/evaluate.py          # comparison tables -> build/results.md, plot -> build/tilt_error.png
python tools/mutation_check.py    # inject known bugs, confirm the tests catch each one
```

`python -m pytest` fails if any of these fail:
- the library build (`-Werror`)
- any test
- the ARM compile check, including when `arm-none-eabi-gcc` is missing (this fails rather than skips)

## Tests

| File | What it checks |
|---|---|
| `test_quat.py` | C quaternion product, rotation, integration (rates 0 to 40 rad/s, including 1e-9), angle and tilt error checked against scipy. Degenerate normalisation. Accel-only tilt recovery on 200 random attitudes. |
| `test_generator.py` | Ground truth is unit-norm. A level sensor at rest reads +g. **The C gyro-only path fed noise-free rates reproduces the scipy truth** (tilt < 0.01°, heading < 0.05° over 120 s), which fixes the quaternion order and frame conventions on both sides. A wrong (world-frame) integration convention does diverge. The linear-acceleration bursts are present. |
| `test_filters.py` | One Madgwick step matches a float64 reference that uses a numerical Jacobian (200 random cases, < 2e-6), and is a descent step. Fusion beats both baselines on tilt for 2 seeds. Max tilt error is bounded. Madgwick beats accel-only even without linear acceleration. Heading is *not* corrected (a limitation, documented by a test). Mahony's x/y bias estimate converges. Both filters converge from a 40° initial error. Quaternions stay unit. NaN, Inf, zero, huge or gated accelerometer samples. `dt = 0`. Bad algorithm id. |
| `test_arm_build.py` | `quat.c` and `attitude.c` compile for `-mcpu=cortex-m0plus -mthumb -ffreestanding` with all warnings as errors. |

## Measured results

All numbers below were measured on the development machine: Windows 11, GCC 16.2.0 (MinGW-w64), Python 3.12.10, numpy 2.5.3, Arm GNU Toolchain 12.2.1.

**Test suite.** `python -m pytest` reports **45 passed**. The same result was obtained with `CC` set to the full compiler path.

**Injected bugs.** `python tools/mutation_check.py` reports **7 of 7 caught**:

| Injected bug | Failing tests |
|---|---|
| Sign error in one Madgwick Jacobian term | `test_madgwick_step_matches_reference`, `test_madgwick_step_descends`, … (3) |
| Sign error in the quaternion product | 14 tests, e.g. `test_angle_and_tilt_error`, `test_fusion_beats_both_baselines_on_tilt` |
| Gyro integration with the full angle instead of half | 9 tests, e.g. `test_fusion_max_tilt_error_bounded` |
| Mahony error vector reversed | 6 tests, e.g. `test_converges_from_wrong_initial_attitude` |
| Mahony integral applied with the wrong sign (x) | 6 tests |
| Accel-only pitch with the wrong sign | `test_from_accel_recovers_tilt`, `test_noise_free_accel_tilt_matches_truth` |
| NaN guard on the gyro input removed (Madgwick) | `test_bad_samples_do_not_produce_nan` |

**Filter comparison.** These are the results of `python tools/evaluate.py`.
- Gains were tuned on seed 0 only: Madgwick β = 0.05, Mahony kp = 0.5, ki = 0.05.
- Results are reported on seeds 1–5, which were not used for tuning. Each run is 120 s at 200 Hz, and the first 5 s are excluded from the statistics.
- Gyro bias was (0.02, −0.015, 0.01) rad/s, gyro noise 0.005 rad/s, and accelerometer noise 0.05 m/s².
- *Tilt* means the angle between the true and the estimated gravity direction.

*Dynamic motion with linear-acceleration bursts (amplitude 3 m/s², active 18–21 % of samples depending on seed):*

| estimator | tilt RMS (°) | tilt p95 (°) | tilt max (°) | yaw RMS (°) |
|---|---|---|---|---|
| gyro-only | 52.751 | 79.814 | 132.68 | 59.15 |
| accel-only | 5.075 | 14.580 | 18.57 | n/a |
| **Madgwick** | **0.777** | 1.878 | 4.81 | 53.17 |
| **Mahony (PI)** | **0.881** | 1.850 | 4.35 | 32.15 |
| Madgwick + 10 % gate | 0.844 | 1.963 | 5.23 | 53.12 |
| Mahony (PI) + 10 % gate | 1.108 | 2.452 | 4.42 | 31.36 |

*Dynamic motion, no linear acceleration:*

| estimator | tilt RMS (°) | tilt p95 (°) | tilt max (°) | yaw RMS (°) |
|---|---|---|---|---|
| gyro-only | 52.654 | 79.669 | 132.40 | 59.07 |
| accel-only | 0.413 | 0.715 | 1.50 | n/a |
| **Madgwick** | **0.240** | 0.402 | 0.74 | 53.18 |
| Mahony (PI) | 0.561 | 1.312 | 2.31 | 31.77 |

Tilt RMS and p95 are averaged over the 5 seeds. Max is the worst seed.

**Convergence from a wrong initial attitude.** The sensor is static, the true tilt is about 40°, and the filter starts at identity. The table shows the time until the tilt error stays below 2°, averaged over seeds 1–5:

| estimator | time (s) |
|---|---|
| Madgwick | 9.51 |
| Mahony (PI) | 15.42 |

![tilt error, seed 1](docs/tilt_error.png)

What the numbers show:
- With linear acceleration, both fusion filters cut tilt RMS by about 6× compared with accel-only, and by 60–68× compared with gyro-only. Their worst-case tilt error is about 4–5°, against 18.6° for accel-only.
- Without linear acceleration, accel-only is already a good tilt sensor (0.41°). Madgwick is still better (0.24°), but **Mahony with these gains is worse than accel-only (0.56°)**.
- **The 10 % accelerometer gate did not help** in these scenarios. It was slightly worse for both filters. The reason has not been investigated.
- Yaw is not observable from gyro and accelerometer alone. Madgwick's heading drifts like gyro-only. Mahony's yaw RMS was lower on these five 120 s runs, because during 3-D motion part of the z-bias couples into tilt. However, the same effect did **not** hold on a 60 s run with seed 2, so it is not claimed as a reliable property. Heading error for gyro-only is also distorted by its large tilt error.

**Cortex-M0+ object sizes.** These come from `arm-none-eabi-size` with `-mcpu=cortex-m0plus -mthumb -Os -ffreestanding`:

| object | text | data | bss |
|---|---|---|---|
| `quat.o` | 1964 | 0 | 0 |
| `attitude.o` | 2062 | 0 | 0 |

These sizes exclude the soft-float runtime (`__aeabi_f*`) and libm (`sinf`, `cosf`, `atan2f`, `sqrtf`). The M0+ has no FPU, so a linked image would be considerably larger. That size was not measured.

**Host speed (informational).** On the x86-64 development PC, in a batch call through ctypes, one update took the following per sample. Each figure is the best of 5 runs; the range covers two separate invocations.

| estimator | ns per sample |
|---|---|
| gyro-only | 41–65 |
| accel-only | 61–87 |
| Madgwick | 56–75 |
| Mahony | 93–113 |

These numbers do not say anything about MCU timing.

## Limitations

- **Never run on hardware and never fed real sensor data.** All results come from a synthetic model: white noise, a constant bias, and sinusoidal linear acceleration. Real IMUs also have bias drift, temperature effects, scale-factor errors, misalignment, vibration, clipping and timestamp jitter. None of these are modelled.
- The Cortex-M0+ build is compile-only. The code has not been linked, flashed or timed on an MCU, and the soft-float cost on an M0+ is unknown.
- The CI workflow (Ubuntu) is written but has not been executed. The Linux shared-library build path (`.so`, `-fPIC`, `-lm`) has not been tested.
- 6-axis only. There is no magnetometer, so heading (yaw) is unobservable and drifts.
- Gains were tuned by hand on one seed of one synthetic scenario. They are not tuned for any particular sensor. An EKF with a proper noise model was not implemented.
- Madgwick uses first-order (Euler) integration of q̇. Mahony uses the exact exponential map. Both assume a fixed `dt` per call.
- The Madgwick reference in the tests uses the same gravity-direction objective as the C code, with an independently computed (numerical) Jacobian. It checks the implementation, not the choice of objective.
- Accel-only yaw is fixed at 0, and its roll/pitch are singular near ±90° pitch.
