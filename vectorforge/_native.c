/* Optional native hot-path helpers for VectorForge.
 *
 * Built as a plain C shared library and loaded with ctypes; no Python or NumPy
 * C API dependency.  The pure NumPy/Python code paths stay the reference:
 * when this library is missing or disabled, nothing here is called.
 *
 * Functions:
 *   vf_scan_l2           - one-query squared-difference Euclidean scan over
 *                          float32 rows (returns double distances).  Only
 *                          Euclidean is native: NumPy's BLAS matvec is faster
 *                          than a scalar C cosine/dot scan.
 *   vf_gather_sum_f64_*  - PQ/SQ asymmetric-distance table gathers.
 *
 * This file is compiled without -ffast-math so IEEE semantics are preserved.
 */

#include <stdint.h>
#include <math.h>

void vf_scan_l2(const float *vectors, const float *query,
                int64_t n, int64_t dim, double *out)
{
    for (int64_t i = 0; i < n; i++) {
        const float *row = vectors + i * dim;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int64_t d = 0;
        for (; d + 3 < dim; d += 4) {
            float x0 = row[d] - query[d];
            float x1 = row[d + 1] - query[d + 1];
            float x2 = row[d + 2] - query[d + 2];
            float x3 = row[d + 3] - query[d + 3];
            a0 += x0 * x0;
            a1 += x1 * x1;
            a2 += x2 * x2;
            a3 += x3 * x3;
        }
        for (; d < dim; d++) {
            float x0 = row[d] - query[d];
            a0 += x0 * x0;
        }
        double sum = (double)a0 + (double)a1 + (double)a2 + (double)a3;
        out[i] = sqrt(sum > 0.0 ? sum : 0.0);
    }
}

/* Sum tables[m * levels + code[m]] for each row of uint8 codes. */
void vf_gather_sum_f64_u8(const double *tables, const uint8_t *codes,
                          int64_t n, int64_t fields, int64_t levels, double *out)
{
    for (int64_t i = 0; i < n; i++) {
        const uint8_t *row = codes + i * fields;
        double acc = 0.0;
        for (int64_t m = 0; m < fields; m++) {
            acc += tables[m * levels + (int64_t)row[m]];
        }
        out[i] = acc;
    }
}

/* Same for uint16 codes (PQ with more than 256 centroids). */
void vf_gather_sum_f64_u16(const double *tables, const uint16_t *codes,
                           int64_t n, int64_t fields, int64_t levels, double *out)
{
    for (int64_t i = 0; i < n; i++) {
        const uint16_t *row = codes + i * fields;
        double acc = 0.0;
        for (int64_t m = 0; m < fields; m++) {
            acc += tables[m * levels + (int64_t)row[m]];
        }
        out[i] = acc;
    }
}

/* Scalar-quantizer 4-bit packed codes: even dims in the low nibble, odd dims
 * in the high nibble of each byte (matches ScalarQuantizer.pack_codes). */
void vf_gather_sum_f64_packed4(const double *tables, const uint8_t *packed,
                               int64_t n, int64_t dim, int64_t levels, double *out)
{
    int64_t width = (dim + 1) / 2;
    for (int64_t i = 0; i < n; i++) {
        const uint8_t *row = packed + i * width;
        double acc = 0.0;
        int64_t d = 0;
        for (; d + 1 < dim; d += 2) {
            uint8_t byte = row[d >> 1];
            acc += tables[d * levels + (int64_t)(byte & 0x0F)];
            acc += tables[(d + 1) * levels + (int64_t)(byte >> 4)];
        }
        if (d < dim) {
            uint8_t byte = row[d >> 1];
            acc += tables[d * levels + (int64_t)(byte & 0x0F)];
        }
        out[i] = acc;
    }
}
