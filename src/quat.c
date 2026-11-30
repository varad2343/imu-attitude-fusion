/* quat.c - single-precision quaternion helpers (see quat.h for conventions). */
#include "quat.h"

#include <math.h>

quat_t quat_mul(quat_t a, quat_t b)
{
    quat_t r;
    r.w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
    r.x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
    r.y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
    r.z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
    return r;
}

quat_t quat_conj(quat_t q)
{
    quat_t r = {q.w, -q.x, -q.y, -q.z};
    return r;
}

float quat_norm(quat_t q)
{
    return sqrtf(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
}

quat_t quat_normalize(quat_t q)
{
    float n = quat_norm(q);
    quat_t r;
    if (!(n > 0.0f) || !isfinite(n)) {
        return quat_identity();
    }
    n = 1.0f / n;
    r.w = q.w * n;
    r.x = q.x * n;
    r.y = q.y * n;
    r.z = q.z * n;
    return r;
}

/* v' = v + 2w (u x v) + 2 u x (u x v), with u = (x, y, z) */
vec3_t quat_rotate(quat_t q, vec3_t v)
{
    vec3_t u = {q.x, q.y, q.z};
    vec3_t t = vec3_cross(u, v);
    vec3_t r;
    t.x *= 2.0f;
    t.y *= 2.0f;
    t.z *= 2.0f;
    {
        vec3_t ut = vec3_cross(u, t);
        r.x = v.x + q.w * t.x + ut.x;
        r.y = v.y + q.w * t.y + ut.y;
        r.z = v.z + q.w * t.z + ut.z;
    }
    return r;
}

vec3_t quat_rotate_inv(quat_t q, vec3_t v)
{
    return quat_rotate(quat_conj(q), v);
}

quat_t quat_from_axis_angle(vec3_t axis, float angle_rad)
{
    float n = vec3_norm(axis);
    float s;
    quat_t r;
    if (!(n > 0.0f)) {
        return quat_identity();
    }
    s = sinf(0.5f * angle_rad) / n;
    r.w = cosf(0.5f * angle_rad);
    r.x = axis.x * s;
    r.y = axis.y * s;
    r.z = axis.z * s;
    return r;
}

quat_t quat_integrate(quat_t q, vec3_t w, float dt)
{
    float wn = vec3_norm(w);
    float half = 0.5f * wn * dt;
    float c;
    float s; /* sin(half) / |w| */
    quat_t dq;
    if (half < 1e-4f) {
        /* Taylor: sin(h)/|w| = 0.5 dt (1 - h^2/6), cos(h) = 1 - h^2/2 */
        c = 1.0f - 0.5f * half * half;
        s = 0.5f * dt * (1.0f - half * half / 6.0f);
    } else {
        c = cosf(half);
        s = sinf(half) / wn;
    }
    dq.w = c;
    dq.x = w.x * s;
    dq.y = w.y * s;
    dq.z = w.z * s;
    return quat_normalize(quat_mul(q, dq));
}

float quat_angle_between(quat_t a, quat_t b)
{
    /* |dot| = cos(theta/2), robust form via atan2 of the vector part */
    quat_t d = quat_mul(quat_conj(a), b);
    float vn = sqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
    return 2.0f * atan2f(vn, fabsf(d.w));
}

float quat_tilt_error(quat_t a, quat_t b)
{
    const vec3_t up = {0.0f, 0.0f, 1.0f};
    vec3_t ga = quat_rotate_inv(a, up);
    vec3_t gb = quat_rotate_inv(b, up);
    return atan2f(vec3_norm(vec3_cross(ga, gb)), vec3_dot(ga, gb));
}

float vec3_norm(vec3_t v)
{
    return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
}

vec3_t vec3_cross(vec3_t a, vec3_t b)
{
    vec3_t r;
    r.x = a.y * b.z - a.z * b.y;
    r.y = a.z * b.x - a.x * b.z;
    r.z = a.x * b.y - a.y * b.x;
    return r;
}

float vec3_dot(vec3_t a, vec3_t b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
