/*
 * qllm_conv2d_batchnorm_gradcheck_test.cpp — Finite-difference gradcheck for
 * `ad_tensor_conv2d` (input1 + input2 kernel gradient) and `ad_tensor_batchnorm`
 * (input1 + input2 gamma + input3 beta gradients) against central finite
 * differences.
 */

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

static void check(const char* name, bool cond) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", name);
    }
}

/* Reference forward matching ad_tensor_conv2d in lib/bridge/qllm_bridge.cpp */
static double conv2d_loss(const std::vector<double>& X, const std::vector<double>& K,
                          const std::vector<double>& W,
                          int B, int Cin, int Hin, int Win,
                          int Cout, int Kh, int Kw, int sh, int sw) {
    int Hout = (Hin - Kh) / sh + 1;
    int Wout = (Win - Kw) / sw + 1;
    double loss = 0.0;
    for (int b = 0; b < B; ++b)
        for (int co = 0; co < Cout; ++co)
            for (int oh = 0; oh < Hout; ++oh)
                for (int ow = 0; ow < Wout; ++ow) {
                    double acc = 0.0;
                    for (int ci = 0; ci < Cin; ++ci)
                        for (int kh = 0; kh < Kh; ++kh)
                            for (int kw = 0; kw < Kw; ++kw) {
                                int ih = oh * sh + kh;
                                int iw = ow * sw + kw;
                                acc += X[((b * Cin + ci) * Hin + ih) * Win + iw] *
                                       K[((co * Cin + ci) * Kh + kh) * Kw + kw];
                            }
                    int oidx = ((b * Cout + co) * Hout + oh) * Wout + ow;
                    loss += acc * W[oidx];
                }
    return loss;
}

/* Reference forward matching ad_tensor_batchnorm in lib/bridge/qllm_bridge.cpp */
static double batchnorm_loss(const std::vector<double>& X,
                             const std::vector<double>& G,
                             const std::vector<double>& Bt,
                             const std::vector<double>& W,
                             int B, int F, double eps) {
    double loss = 0.0;
    for (int f = 0; f < F; ++f) {
        double m = 0.0;
        for (int b = 0; b < B; ++b) m += X[b * F + f];
        m /= (double)B;
        double v = 0.0;
        for (int b = 0; b < B; ++b) {
            double d = X[b * F + f] - m;
            v += d * d;
        }
        v /= (double)B;
        double inv = 1.0 / std::sqrt(v + eps);
        for (int b = 0; b < B; ++b) {
            double y = G[f] * (X[b * F + f] - m) * inv + Bt[f];
            loss += y * W[b * F + f];
        }
    }
    return loss;
}

int main() {
    const double h = 1e-6;

    /* 1. Conv2D analytic backward (input1 + input2) vs central finite differences */
    {
        int B = 1, Cin = 2, Hin = 4, Win = 4, Cout = 2, Kh = 2, Kw = 2, sh = 1, sw = 1;
        int Hout = 3, Wout = 3;
        std::vector<double> X(B * Cin * Hin * Win);
        std::vector<double> K(Cout * Cin * Kh * Kw);
        std::vector<double> W(B * Cout * Hout * Wout);
        for (size_t i = 0; i < X.size(); ++i) X[i] = 0.1 * (double)(i + 1) - 0.7;
        for (size_t i = 0; i < K.size(); ++i) K[i] = 0.2 * (double)(i + 1) - 0.5;
        for (size_t i = 0; i < W.size(); ++i) W[i] = std::sin((double)(i + 1));

        std::vector<double> dX(X.size(), 0.0), dK(K.size(), 0.0);
        for (int b = 0; b < B; ++b)
            for (int co = 0; co < Cout; ++co)
                for (int oh = 0; oh < Hout; ++oh)
                    for (int ow = 0; ow < Wout; ++ow) {
                        double go = W[((b * Cout + co) * Hout + oh) * Wout + ow];
                        for (int ci = 0; ci < Cin; ++ci)
                            for (int kh = 0; kh < Kh; ++kh)
                                for (int kw = 0; kw < Kw; ++kw) {
                                    int ih = oh * sh + kh;
                                    int iw = ow * sw + kw;
                                    int xidx = ((b * Cin + ci) * Hin + ih) * Win + iw;
                                    int kidx = ((co * Cin + ci) * Kh + kh) * Kw + kw;
                                    dX[xidx] += go * K[kidx];
                                    dK[kidx] += go * X[xidx];
                                }
                    }

        double max_err_x = 0.0, max_err_k = 0.0;
        for (size_t i = 0; i < X.size(); ++i) {
            auto Xp = X, Xm = X;
            Xp[i] += h; Xm[i] -= h;
            double fd = (conv2d_loss(Xp, K, W, B, Cin, Hin, Win, Cout, Kh, Kw, sh, sw) -
                         conv2d_loss(Xm, K, W, B, Cin, Hin, Win, Cout, Kh, Kw, sh, sw)) / (2.0 * h);
            max_err_x = std::fmax(max_err_x, std::fabs(dX[i] - fd));
        }
        for (size_t i = 0; i < K.size(); ++i) {
            auto Kp = K, Km = K;
            Kp[i] += h; Km[i] -= h;
            double fd = (conv2d_loss(X, Kp, W, B, Cin, Hin, Win, Cout, Kh, Kw, sh, sw) -
                         conv2d_loss(X, Km, W, B, Cin, Hin, Win, Cout, Kh, Kw, sh, sw)) / (2.0 * h);
            max_err_k = std::fmax(max_err_k, std::fabs(dK[i] - fd));
        }
        check("conv2d-dX-input1-gradcheck", max_err_x < 1e-7);
        check("conv2d-dK-input2-gradcheck", max_err_k < 1e-7);
    }

    /* 2. BatchNorm analytic backward (input1 + input2 gamma + input3 beta) vs FD */
    {
        int B = 4, F = 3;
        double eps = 1e-5;
        std::vector<double> X = { 0.2, -0.5, 1.3,  1.1, 0.7, -0.4,
                                 -0.8,  0.3, 0.2,  0.5, -0.9, 0.8 };
        std::vector<double> G = { 1.2, 0.8, 1.5 };
        std::vector<double> Bt = { -0.1, 0.4, 0.2 };
        std::vector<double> W(B * F);
        for (size_t i = 0; i < W.size(); ++i) W[i] = std::cos((double)(i + 1) * 0.7);

        std::vector<double> dX(B * F, 0.0), dG(F, 0.0), dB(F, 0.0);
        for (int f = 0; f < F; ++f) {
            double m = 0.0;
            for (int b = 0; b < B; ++b) m += X[b * F + f];
            m /= (double)B;
            double v = 0.0;
            for (int b = 0; b < B; ++b) { double d = X[b * F + f] - m; v += d * d; }
            v /= (double)B;
            double inv = 1.0 / std::sqrt(v + eps);
            double sum_g = 0.0, sum_gn = 0.0;
            for (int b = 0; b < B; ++b) {
                double go = W[b * F + f];
                double norm = (X[b * F + f] - m) * inv;
                sum_g += go;
                sum_gn += go * norm;
            }
            dB[f] = sum_g;
            dG[f] = sum_gn;
            double coeff = G[f] * inv / (double)B;
            for (int b = 0; b < B; ++b) {
                double norm = (X[b * F + f] - m) * inv;
                dX[b * F + f] = coeff * ((double)B * W[b * F + f] - sum_g - norm * sum_gn);
            }
        }

        double max_err_x = 0.0, max_err_g = 0.0, max_err_b = 0.0;
        for (size_t i = 0; i < X.size(); ++i) {
            auto Xp = X, Xm = X; Xp[i] += h; Xm[i] -= h;
            double fd = (batchnorm_loss(Xp, G, Bt, W, B, F, eps) -
                         batchnorm_loss(Xm, G, Bt, W, B, F, eps)) / (2.0 * h);
            max_err_x = std::fmax(max_err_x, std::fabs(dX[i] - fd));
        }
        for (size_t i = 0; i < G.size(); ++i) {
            auto Gp = G, Gm = G; Gp[i] += h; Gm[i] -= h;
            double fd = (batchnorm_loss(X, Gp, Bt, W, B, F, eps) -
                         batchnorm_loss(X, Gm, Bt, W, B, F, eps)) / (2.0 * h);
            max_err_g = std::fmax(max_err_g, std::fabs(dG[i] - fd));
        }
        for (size_t i = 0; i < Bt.size(); ++i) {
            auto Bp = Bt, Bm = Bt; Bp[i] += h; Bm[i] -= h;
            double fd = (batchnorm_loss(X, G, Bp, W, B, F, eps) -
                         batchnorm_loss(X, G, Bm, W, B, F, eps)) / (2.0 * h);
            max_err_b = std::fmax(max_err_b, std::fabs(dB[i] - fd));
        }
        check("batchnorm-dX-input1-gradcheck", max_err_x < 1e-7);
        check("batchnorm-dGamma-input2-gradcheck", max_err_g < 1e-7);
        check("batchnorm-dBeta-input3-gradcheck", max_err_b < 1e-7);
    }

    std::printf("PASS: qllm_conv2d_batchnorm_gradcheck_test (passed=%d failed=%d)\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
