/* att_capi.c - array-based wrapper used by the Python tests (ctypes). */
#include "att_capi.h"

#include <stddef.h>

#include "attitude.h"
#include "quat.h"

static quat_t q_in(const float *p)
{
    quat_t q = {p[0], p[1], p[2], p[3]};
    return q;
}

static vec3_t v_in(const float *p)
{
    vec3_t v = {p[0], p[1], p[2]};
    return v;
}

static void q_out(quat_t q, float *p)
{
    p[0] = q.w;
    p[1] = q.x;
    p[2] = q.y;
    p[3] = q.z;
}

static void v_out(vec3_t v, float *p)
{
    p[0] = v.x;
    p[1] = v.y;
    p[2] = v.z;
}

ATT_API int att_api_version(void)
{
    return 1;
}

ATT_API int att_run_batch(int algo, const att_params_t *p, const float *q0,
                          const float *gyro, const float *acc, int n, float dt,
                          float *qo, float *bias_out)
{
    int i;
    quat_t q;
    madgwick_t mg;
    mahony_t mh;
    const vec3_t zero = {0.0f, 0.0f, 0.0f};

    if (p == NULL || q0 == NULL || gyro == NULL || acc == NULL || qo == NULL || n < 0) {
        return -1;
    }
    q = quat_normalize(q_in(q0));
    madgwick_init(&mg, q, p->beta);
    mg.gate.gate = p->acc_gate;
    mg.gate.g_ref = p->g_ref;
    mahony_init(&mh, q, p->kp, p->ki);
    mh.gate.gate = p->acc_gate;
    mh.gate.g_ref = p->g_ref;

    for (i = 0; i < n; i++) {
        vec3_t g = v_in(&gyro[3 * i]);
        vec3_t a = v_in(&acc[3 * i]);
        vec3_t b = zero;
        switch (algo) {
        case ATT_ALGO_GYRO_ONLY:
            q = quat_integrate(q, g, dt);
            break;
        case ATT_ALGO_ACCEL_ONLY:
            q = att_from_accel(a, q);
            break;
        case ATT_ALGO_MADGWICK:
            madgwick_update(&mg, g, a, dt);
            q = mg.q;
            break;
        case ATT_ALGO_MAHONY:
            mahony_update(&mh, g, a, dt);
            q = mh.q;
            b = mahony_bias(&mh);
            break;
        default:
            return -1;
        }
        q_out(q, &qo[4 * i]);
        if (bias_out != NULL) {
            v_out(b, &bias_out[3 * i]);
        }
    }
    return 0;
}

ATT_API void att_quat_mul(const float *a, const float *b, float *out)
{
    q_out(quat_mul(q_in(a), q_in(b)), out);
}

ATT_API void att_quat_rotate(const float *q, const float *v, float *out)
{
    v_out(quat_rotate(q_in(q), v_in(v)), out);
}

ATT_API void att_quat_integrate(const float *q, const float *w, float dt, float *out)
{
    q_out(quat_integrate(q_in(q), v_in(w), dt), out);
}

ATT_API void att_quat_normalize(const float *q, float *out)
{
    q_out(quat_normalize(q_in(q)), out);
}

ATT_API float att_quat_tilt_error(const float *a, const float *b)
{
    return quat_tilt_error(q_in(a), q_in(b));
}

ATT_API float att_quat_angle_between(const float *a, const float *b)
{
    return quat_angle_between(q_in(a), q_in(b));
}

ATT_API void att_from_accel_arr(const float *acc, float *out)
{
    q_out(att_from_accel(v_in(acc), quat_identity()), out);
}

ATT_API void att_madgwick_step(const float *q, const float *gyro, const float *acc,
                               float beta, float dt, float *out)
{
    madgwick_t f;
    madgwick_init(&f, q_in(q), beta);
    madgwick_update(&f, v_in(gyro), v_in(acc), dt);
    q_out(f.q, out);
}
