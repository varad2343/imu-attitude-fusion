/*
 * quat.h - single-precision quaternion and 3-vector helpers.
 *
 * Conventions (used everywhere in this project):
 *   - quaternions are scalar-first: q = w + xi + yj + zk
 *   - a unit quaternion q rotates BODY-frame vectors into the WORLD frame:
 *         v_world = q * v_body * conj(q)
 *   - world frame is z-up; body angular rate w_b integrates as
 *         dq/dt = 0.5 * q * (0, w_b)
 */
#ifndef QUAT_H
#define QUAT_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float w, x, y, z;
} quat_t;

typedef struct {
    float x, y, z;
} vec3_t;

static inline quat_t quat_identity(void)
{
    quat_t q = {1.0f, 0.0f, 0.0f, 0.0f};
    return q;
}

quat_t quat_mul(quat_t a, quat_t b);
quat_t quat_conj(quat_t q);
float  quat_norm(quat_t q);
/* Returns identity if the norm is zero or not finite. */
quat_t quat_normalize(quat_t q);
/* Rotate a body vector into the world frame. */
vec3_t quat_rotate(quat_t q, vec3_t v);
/* Rotate a world vector into the body frame (inverse rotation). */
vec3_t quat_rotate_inv(quat_t q, vec3_t v);
quat_t quat_from_axis_angle(vec3_t axis, float angle_rad);
/* Exact integration of a constant body rate over dt:
 * q * exp(0.5 * w * dt). Result is normalised. */
quat_t quat_integrate(quat_t q, vec3_t w_body, float dt);
/* Smallest rotation angle between two attitudes, in [0, pi]. */
float  quat_angle_between(quat_t a, quat_t b);
/* Angle (rad) between the world z-axis as seen in the body frame by
 * a and by b: the "tilt" difference, independent of heading. */
float  quat_tilt_error(quat_t a, quat_t b);

float  vec3_norm(vec3_t v);
vec3_t vec3_cross(vec3_t a, vec3_t b);
float  vec3_dot(vec3_t a, vec3_t b);

#ifdef __cplusplus
}
#endif

#endif /* QUAT_H */
