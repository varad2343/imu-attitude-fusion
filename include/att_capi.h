/*
 * att_capi.h - flat, array-based API for calling the estimators from other
 * languages (Python ctypes). Quaternions are float[4] = {w, x, y, z},
 * vectors float[3]. Sample arrays are row-major n x 3 / n x 4.
 */
#ifndef ATT_CAPI_H
#define ATT_CAPI_H

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(ATT_BUILD_DLL)
#define ATT_API __declspec(dllexport)
#else
#define ATT_API
#endif

enum {
    ATT_ALGO_GYRO_ONLY = 0,
    ATT_ALGO_ACCEL_ONLY = 1,
    ATT_ALGO_MADGWICK = 2,
    ATT_ALGO_MAHONY = 3
};

typedef struct {
    float beta;       /* Madgwick */
    float kp;         /* Mahony */
    float ki;         /* Mahony */
    float acc_gate;   /* 0 = off, else relative tolerance on |a| */
    float g_ref;      /* reference |a| for gating */
} att_params_t;

ATT_API int att_api_version(void);

/* Run one estimator over n samples. q_out receives the estimate after each
 * sample (n x 4). bias_out (n x 3, may be NULL) receives the Mahony bias
 * estimate after each sample (zeros for other algorithms).
 * Returns 0 on success, -1 on bad arguments. */
ATT_API int att_run_batch(int algo, const att_params_t *p, const float *q0,
                          const float *gyro, const float *acc, int n, float dt,
                          float *q_out, float *bias_out);

/* Thin wrappers over quat.h / attitude.h for unit testing. */
ATT_API void att_quat_mul(const float *a, const float *b, float *out);
ATT_API void att_quat_rotate(const float *q, const float *v, float *out);
ATT_API void att_quat_integrate(const float *q, const float *w, float dt, float *out);
ATT_API void att_quat_normalize(const float *q, float *out);
ATT_API float att_quat_tilt_error(const float *a, const float *b);
ATT_API float att_quat_angle_between(const float *a, const float *b);
ATT_API void att_from_accel_arr(const float *acc, float *out);
ATT_API void att_madgwick_step(const float *q, const float *gyro, const float *acc,
                               float beta, float dt, float *out);

#ifdef __cplusplus
}
#endif

#endif /* ATT_CAPI_H */
