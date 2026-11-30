/* attitude.c - Madgwick and Mahony 6-axis attitude filters (float only). */
#include "attitude.h"

#include <math.h>

static int vec3_finite(vec3_t v)
{
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
}

int att_accel_usable(vec3_t a, const att_accel_gate_t *gate)
{
    float n;
    if (!vec3_finite(a)) {
        return 0;
    }
    n = vec3_norm(a);
    if (!(n > 0.0f)) {
        return 0;
    }
    if (gate != 0 && gate->gate > 0.0f && gate->g_ref > 0.0f) {
        if (fabsf(n - gate->g_ref) > gate->gate * gate->g_ref) {
            return 0;
        }
    }
    return 1;
}

quat_t att_from_accel(vec3_t a, quat_t fallback)
{
    /* Body z of a level, stationary sensor reads +g. With yaw = 0 and
     * q = qy(pitch) * qx(roll):  a_hat = (-sin p, cos p sin r, cos p cos r) */
    const vec3_t ex = {1.0f, 0.0f, 0.0f};
    const vec3_t ey = {0.0f, 1.0f, 0.0f};
    float roll;
    float pitch;
    if (!att_accel_usable(a, 0)) {
        return fallback;
    }
    roll = atan2f(a.y, a.z);
    pitch = atan2f(-a.x, sqrtf(a.y * a.y + a.z * a.z));
    return quat_mul(quat_from_axis_angle(ey, pitch), quat_from_axis_angle(ex, roll));
}

/* ------------------------------------------------------------------ */
/* Madgwick (IMU form)                                                 */
/* ------------------------------------------------------------------ */

void madgwick_init(madgwick_t *f, quat_t q0, float beta)
{
    f->q = quat_normalize(q0);
    f->beta = beta;
    f->gate.gate = 0.0f;
    f->gate.g_ref = 0.0f;
}

/*
 * Objective: f(q) = R(q)^T * [0 0 1]^T - a_hat  (estimated minus measured
 * gravity direction in the body frame). With q = (w, x, y, z):
 *   f1 = 2(xz - wy)       - ax
 *   f2 = 2(wx + yz)       - ay
 *   f3 = 2(1/2 - x^2 - y^2) - az
 * Jacobian rows (d/dw, d/dx, d/dy, d/dz):
 *   J1 = [-2y,  2z, -2w, 2x]
 *   J2 = [ 2x,  2w,  2z, 2y]
 *   J3 = [  0, -4x, -4y,  0]
 * Step direction: grad = J^T f, normalised.
 */
void madgwick_update(madgwick_t *f, vec3_t g, vec3_t a, float dt)
{
    quat_t q = f->q;
    quat_t qdot;
    if (!vec3_finite(g) || !isfinite(dt)) {
        return;
    }
    qdot = quat_mul(q, (quat_t){0.0f, g.x, g.y, g.z});
    qdot.w *= 0.5f;
    qdot.x *= 0.5f;
    qdot.y *= 0.5f;
    qdot.z *= 0.5f;

    if (att_accel_usable(a, &f->gate)) {
        float inv = 1.0f / vec3_norm(a);
        float ax = a.x * inv;
        float ay = a.y * inv;
        float az = a.z * inv;
        float f1 = 2.0f * (q.x * q.z - q.w * q.y) - ax;
        float f2 = 2.0f * (q.w * q.x + q.y * q.z) - ay;
        float f3 = 2.0f * (0.5f - q.x * q.x - q.y * q.y) - az;
        float s0 = -2.0f * q.y * f1 + 2.0f * q.x * f2;
        float s1 = 2.0f * q.z * f1 + 2.0f * q.w * f2 - 4.0f * q.x * f3;
        float s2 = -2.0f * q.w * f1 + 2.0f * q.z * f2 - 4.0f * q.y * f3;
        float s3 = 2.0f * q.x * f1 + 2.0f * q.y * f2;
        float sn = sqrtf(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3);
        if (sn > 0.0f) {
            sn = 1.0f / sn;
            qdot.w -= f->beta * s0 * sn;
            qdot.x -= f->beta * s1 * sn;
            qdot.y -= f->beta * s2 * sn;
            qdot.z -= f->beta * s3 * sn;
        }
    }

    q.w += qdot.w * dt;
    q.x += qdot.x * dt;
    q.y += qdot.y * dt;
    q.z += qdot.z * dt;
    f->q = quat_normalize(q);
}

/* ------------------------------------------------------------------ */
/* Mahony nonlinear complementary filter                               */
/* ------------------------------------------------------------------ */

void mahony_init(mahony_t *f, quat_t q0, float kp, float ki)
{
    f->q = quat_normalize(q0);
    f->kp = kp;
    f->ki = ki;
    f->integral.x = 0.0f;
    f->integral.y = 0.0f;
    f->integral.z = 0.0f;
    f->gate.gate = 0.0f;
    f->gate.g_ref = 0.0f;
}

void mahony_update(mahony_t *f, vec3_t g, vec3_t a, float dt)
{
    vec3_t w = g;
    if (!vec3_finite(g) || !isfinite(dt)) {
        return;
    }
    if (att_accel_usable(a, &f->gate)) {
        const vec3_t up = {0.0f, 0.0f, 1.0f};
        float inv = 1.0f / vec3_norm(a);
        vec3_t an = {a.x * inv, a.y * inv, a.z * inv};
        vec3_t v = quat_rotate_inv(f->q, up);   /* estimated "up" in body */
        vec3_t e = vec3_cross(an, v);           /* rotation error */
        if (f->ki > 0.0f) {
            f->integral.x += f->ki * e.x * dt;
            f->integral.y += f->ki * e.y * dt;
            f->integral.z += f->ki * e.z * dt;
        }
        w.x += f->kp * e.x;
        w.y += f->kp * e.y;
        w.z += f->kp * e.z;
    }
    w.x += f->integral.x;
    w.y += f->integral.y;
    w.z += f->integral.z;
    f->q = quat_integrate(f->q, w, dt);
}

vec3_t mahony_bias(const mahony_t *f)
{
    vec3_t b = {-f->integral.x, -f->integral.y, -f->integral.z};
    return b;
}
