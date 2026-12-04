#ifndef ESHKOL_CORE_SCALAR_ADJOINT_H
#define ESHKOL_CORE_SCALAR_ADJOINT_H

#include <math.h>

/* Contribution to a denominator's adjoint for upstream * (numerator / denominator). */
static inline double eshkol_ad_divisor_contribution(double upstream, double numerator,
                                                     double denominator) {
    const double a = fabs(upstream), b = fabs(numerator), d = fabs(denominator);
    /* In this range both products remain normal finite doubles. Keep the
     * multiplication and division order identical in the two backends. */
    if (a >= 1e-150 && a <= 1e150 && b >= 1e-150 && b <= 1e150 &&
        d >= 1e-150 && d <= 1e150)
        return -((upstream * numerator) / (denominator * denominator));
    if (!isfinite(upstream) || !isfinite(numerator) || !isfinite(denominator) || denominator == 0.0)
        return -(upstream * (numerator / denominator)) / denominator;
    if (upstream == 0.0 || numerator == 0.0) return -(upstream * numerator);

    /* Calculate on significands when a product would overflow or underflow
     * before the quotient brings the result back into range. */
    int up_exp, num_exp, den_exp;
    const double up = frexp(upstream, &up_exp);
    const double num = frexp(numerator, &num_exp);
    const double den = frexp(denominator, &den_exp);
    return -scalbn((up * num) / (den * den), up_exp + num_exp - 2 * den_exp);
}

#ifdef __cplusplus
extern "C" {
#endif
double eshkol_ad_divisor_pullback(double upstream, double numerator, double denominator);
#ifdef __cplusplus
}
#endif
#endif
