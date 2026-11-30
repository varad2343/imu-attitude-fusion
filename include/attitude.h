/*
 * attitude.h - 6-axis (gyro + accelerometer) attitude estimators, float only.
 *
 * Sensor conventions:
 *   gyro  : body angular rate in rad/s
 *   accel : specific force in any consistent unit (m/s^2 or g); at rest
 *           and level it reads (0, 0, +g), i.e. it points "up".
 *
 * Estimators:
 *   - gyro-only     : pure integration (baseline, drifts with gyro bias)
 *   - accel-only    : tilt from the gravity direction (baseline, no yaw,
 *                     corrupted by linear acceleration)
 *   - Madgwick      : gradient-descent orientation filter (IMU form)
 *   - Mahony        : nonlinear complementary filter with PI feedback;
 *                     the integral term estimates the gyro bias
 *
 * With only gyro + accelerometer, heading (yaw) is unobservable: the
 * filters can only correct roll/pitch ("tilt"). Yaw drifts like the gyro.
 */
#ifndef ATTITUDE_H
#define ATTITUDE_H

#include "quat.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Correction gating: if | |a| - g_ref | > gate * g_ref, the accelerometer
 * is not trusted for this sample (gyro integration only). gate <= 0
 * disables gating. g_ref is in the same unit as the accelerometer. */
typedef struct {
    float gate;
    float g_ref;
} att_accel_gate_t;

typedef struct {
    quat_t q;
    float beta;               /* gradient step gain, rad/s */
    att_accel_gate_t gate;
} madgwick_t;

typedef struct {
    quat_t q;
    float kp;                 /* proportional gain, rad/s per unit error */
    float ki;                 /* integral gain */
    vec3_t integral;          /* integral feedback (rad/s) = -bias estimate */
    att_accel_gate_t gate;
} mahony_t;

void madgwick_init(madgwick_t *f, quat_t q0, float beta);
void madgwick_update(madgwick_t *f, vec3_t gyro, vec3_t accel, float dt);

void mahony_init(mahony_t *f, quat_t q0, float kp, float ki);
void mahony_update(mahony_t *f, vec3_t gyro, vec3_t accel, float dt);
/* Current gyro bias estimate (rad/s). */
vec3_t mahony_bias(const mahony_t *f);

/* Attitude (yaw = 0) whose body z-axis is aligned with `accel`.
 * Returns `fallback` if accel has zero length or is not finite. */
quat_t att_from_accel(vec3_t accel, quat_t fallback);

/* true if the accelerometer sample may be used for correction */
int att_accel_usable(vec3_t accel, const att_accel_gate_t *gate);

#ifdef __cplusplus
}
#endif

#endif /* ATTITUDE_H */
