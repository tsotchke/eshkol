// Exercise the production Metal backend's binary64 addition and high-precision matmul.
#include <eshkol/backend/gpu/gpu_memory.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

using eshkol::gpu::Buffer;

static double from_bits(std::uint64_t bits) {
    double value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

static bool check_subnormal_addition() {
    constexpr std::size_t count = 4096;
    constexpr std::uint64_t fraction = (UINT64_C(1) << 52) - 1;
    Buffer a(count * sizeof(double)), b(count * sizeof(double)), out(count * sizeof(double));
    if (!a.host_ptr() || !b.host_ptr() || !out.host_ptr()) return false;
    auto* lhs = static_cast<double*>(a.host_ptr());
    auto* rhs = static_cast<double*>(b.host_ptr());
    std::uint64_t expected[count];
    std::mt19937_64 random(968);
    for (std::size_t i = 0; i < count; ++i) {
        // Smallest + smallest, largest + smallest, and largest + largest, in both signs.
        const auto x = i < 6 ? (i / 2 == 0 ? UINT64_C(1) : fraction) : random() & fraction;
        const auto y = i < 6 ? (i / 2 == 2 ? fraction : UINT64_C(1)) : random() & fraction;
        const auto sign = (std::uint64_t(i) & 1) << 63;
        lhs[i] = from_bits(sign | x);
        rhs[i] = from_bits(sign | y);
        expected[i] = sign | (x + y);
    }
    if (eshkol_gpu_elementwise_f64(a.raw(), b.raw(), out.raw(), count, ESHKOL_ELEMWISE_ADD)) return false;
    const auto* got = static_cast<const double*>(out.host_ptr());
    for (std::size_t i = 0; i < count; ++i) {
        if (std::memcmp(&expected[i], &got[i], sizeof(double)) != 0) {
            std::fprintf(stderr, "wrong same-sign subnormal sum at case %zu\n", i);
            return false;
        }
    }
    std::printf("%zu subnormal sums agree bit for bit\n", count);
    return true;
}

static bool check_matmul(int depth) {
    constexpr int rows = 16, cols = 16;
    Buffer a(rows * depth * sizeof(double)), b(depth * cols * sizeof(double)), out(rows * cols * sizeof(double));
    if (!a.host_ptr() || !b.host_ptr() || !out.host_ptr()) return false;
    auto* lhs = static_cast<double*>(a.host_ptr());
    auto* rhs = static_cast<double*>(b.host_ptr());
    std::mt19937_64 random(969);
    auto operand = [&random]() {
        // Vary all 52 fraction bits and the sign inside the high tier's permitted range.
        constexpr auto fields = (UINT64_C(1) << 63) | ((UINT64_C(1) << 52) - 1);
        return from_bits((random() & fields) | (UINT64_C(1022) << 52));
    };
    std::generate_n(lhs, rows * depth, operand);
    std::generate_n(rhs, depth * cols, operand);
    if (eshkol_gpu_matmul_f64(a.raw(), b.raw(), out.raw(), rows, depth, cols)) return false;
    const auto* got = static_cast<const double*>(out.host_ptr());
    double worst = 0;
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            // Compensate both product and sum rounding. Apple arm64 long double is binary64.
            double sum = 0, residual = 0, scale = 0;
            for (int j = 0; j < depth; ++j) {
                const double x = lhs[row * depth + j], y = rhs[j * cols + col];
                const double product = x * y, next = sum + product;
                const double rounding = std::abs(sum) >= std::abs(product)
                    ? (sum - next) + product : (product - next) + sum;
                residual += rounding + std::fma(x, y, -product);
                sum = next;
                scale += std::abs(product);
            }
            const double value = got[row * cols + col];
            if (!std::isfinite(value)) return false;
            worst = std::max(worst, std::abs((sum - value) + residual) / scale);
        }
    }
    std::printf("K=%d worst correct bits %.2f\n", depth, -std::log2(worst));
    return worst <= std::ldexp(1.0, -40);
}

int main() {
    if (eshkol_gpu_init() != 1 || eshkol_gpu_get_backend() != ESHKOL_GPU_METAL) {
        std::fprintf(stderr, "This measurement requires an active Metal GPU.\n");
        return 1;
    }
    bool ok = check_subnormal_addition();
    for (int k : {1, 256, 4096}) ok = check_matmul(k) && ok;
    eshkol_gpu_shutdown();
    return ok ? 0 : 1;
}

