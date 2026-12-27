/*
 * tensor_view_interop_test.cpp — Zero-copy Fortran/APL strided tensor_view_t
 * tests (C-order, Fortran column-major, O(1) transpose/reverse/slice/broadcast/
 * diagonal, strided DAXPY/dot/matmul, readonly write-refusal negative control).
 */
#include <eshkol/core/tensor_view.h>

#include <cmath>
#include <cstdio>

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        std::printf("PASS: %s\n", name);
        ++g_passed;
    } else {
        std::printf("FAIL: %s\n", name);
        ++g_failed;
    }
}

}  // namespace

int main() {
    /* 1. C row-major vs Fortran column-major zero-copy view parity */
    double buf[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    int64_t shape23[2] = {2, 3};
    eshkol_tensor_view_t vc{}, vf{}, vt{};
    check(eshkol_view_init_c_order(&vc, buf, ESHKOL_VIEW_F64, 2, shape23, ESHKOL_VIEW_FLAG_NOALIAS),
          "view-init-c-order");
    check(eshkol_view_is_c_contiguous(&vc) && !eshkol_view_is_fortran_contiguous(&vc),
          "view-c-contiguous");

    check(eshkol_view_init_fortran_order(&vf, buf, ESHKOL_VIEW_F64, 2, shape23, ESHKOL_VIEW_FLAG_NOALIAS),
          "view-init-fortran-order");
    check(eshkol_view_is_fortran_contiguous(&vf) && !eshkol_view_is_c_contiguous(&vf),
          "view-fortran-contiguous");

    /* Transpose of C-order (2x3) is Fortran-order (3x2) over the EXACT same pointer! */
    check(eshkol_view_transpose(&vc, nullptr, &vt) && vt.data == vc.data &&
          vt.shape[0] == 3 && vt.shape[1] == 2 && eshkol_view_is_fortran_contiguous(&vt),
          "view-zero-copy-transpose-is-fortran-contiguous");

    int64_t idx12[2] = {1, 2};
    int64_t idx21[2] = {2, 1};
    check(std::fabs(eshkol_view_get_f64(&vc, idx12) - 6.0) < 1e-12 &&
          std::fabs(eshkol_view_get_f64(&vt, idx21) - 6.0) < 1e-12,
          "view-transpose-element-agreement");

    /* 2. O(1) negative-stride reverse & stepped slice */
    double arr[6] = {10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
    int64_t s6[1] = {6};
    eshkol_tensor_view_t v1{}, vrev{}, vsl{};
    eshkol_view_init_c_order(&v1, arr, ESHKOL_VIEW_F64, 1, s6, 0);
    check(eshkol_view_reverse_axis(&v1, 0, &vrev) && vrev.strides[0] == -1,
          "view-zero-copy-reverse-negative-stride");
    int64_t i0[1] = {0}, i5[1] = {5};
    check(std::fabs(eshkol_view_get_f64(&vrev, i0) - 60.0) < 1e-12 &&
          std::fabs(eshkol_view_get_f64(&vrev, i5) - 10.0) < 1e-12,
          "view-reverse-values");

    check(eshkol_view_slice_axis(&v1, 0, 1, 6, 2, &vsl) && vsl.shape[0] == 3 && vsl.strides[0] == 2,
          "view-zero-copy-slice-step-2");
    check(std::fabs(eshkol_view_sum_f64(&vsl) - 120.0) < 1e-12, "view-slice-sum-is-120");

    /* 3. O(1) zero-stride broadcast + fail-closed readonly protection */
    double row[3] = {1.0, 2.0, 3.0};
    int64_t s13[2] = {1, 3}, s43[2] = {4, 3};
    eshkol_tensor_view_t vrow{}, vbcast{};
    eshkol_view_init_c_order(&vrow, row, ESHKOL_VIEW_F64, 2, s13, 0);
    check(eshkol_view_broadcast(&vrow, 2, s43, &vbcast) &&
          vbcast.strides[0] == 0 && vbcast.strides[1] == 1 &&
          std::fabs(eshkol_view_sum_f64(&vbcast) - 24.0) < 1e-12,
          "view-zero-copy-broadcast-sum-is-24");
    int64_t i00[2] = {0, 0};
    check(!eshkol_view_set_f64(&vbcast, i00, 99.0),
          "neg-broadcast-view-refuses-mutation");

    /* 4. O(1) diagonal view & strided matmul (A @ A^T) */
    double m_data[4] = {1.0, 2.0, 3.0, 4.0};
    double c_data[4] = {0.0, 0.0, 0.0, 0.0};
    int64_t s22[2] = {2, 2};
    eshkol_tensor_view_t mA{}, mAT{}, mC{}, diag{};
    eshkol_view_init_c_order(&mA, m_data, ESHKOL_VIEW_F64, 2, s22, ESHKOL_VIEW_FLAG_READONLY);
    eshkol_view_transpose(&mA, nullptr, &mAT);
    eshkol_view_init_c_order(&mC, c_data, ESHKOL_VIEW_F64, 2, s22, ESHKOL_VIEW_FLAG_NOALIAS);
    check(eshkol_view_matmul_f64(&mA, &mAT, &mC), "view-strided-matmul-A-AT");
    check(eshkol_view_diagonal_2d(&mC, &diag) && diag.shape[0] == 2 && diag.strides[0] == 3,
          "view-zero-copy-diagonal-2d");
    /* A @ A^T = [[5, 11], [11, 25]], trace = 30 */
    check(std::fabs(eshkol_view_sum_f64(&diag) - 30.0) < 1e-12, "view-matmul-trace-is-30");

    /* 5. Strided DAXPY & Dot Product over reversed view */
    double y_data[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    eshkol_tensor_view_t vy{};
    eshkol_view_init_c_order(&vy, y_data, ESHKOL_VIEW_F64, 1, s6, ESHKOL_VIEW_FLAG_NOALIAS);
    check(eshkol_view_daxpy_1d(2.0, &vrev, &vy), "view-strided-daxpy-reversed");
    /* y = 1 + 2*[60,50,40,30,20,10] = [121,101,81,61,41,21], sum = 426 */
    check(std::fabs(eshkol_view_sum_f64(&vy) - 426.0) < 1e-12, "view-daxpy-sum-is-426");
    check(std::fabs(eshkol_view_dot_1d(&v1, &vrev) - 5600.0) < 1e-12, "view-dot-reversed-is-5600");

    std::printf("Results: %d passed, %d failed\n", g_passed, g_failed);
    if (g_failed == 0) {
        std::printf("RESULT: PASS\n");
        return 0;
    }
    std::printf("RESULT: FAIL\n");
    return 1;
}
