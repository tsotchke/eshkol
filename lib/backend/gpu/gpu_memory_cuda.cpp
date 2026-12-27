/*
 * CUDA GPU Memory Implementation for Eshkol
 *
 * Provides GPU acceleration via NVIDIA CUDA + cuBLAS on Linux/Windows.
 * This file is a CUDA-only extraction of the unified gpu_memory.mm,
 * compiled as standard C++ (not Objective-C++) for non-Apple platforms.
 *
 * With ESHKOL_GPU_VULKAN_ENABLED the Vulkan compute backend (gpu_vulkan.c) is
 * the second device backend of this file: it becomes active when no CUDA
 * device initialises, or when ESHKOL_GPU_BACKEND=vulkan asks for it. Every
 * CUDA path below is gated on g_active_backend == ESHKOL_GPU_CUDA, so Vulkan
 * buffers only ever reach the eshkol_vk_* calls or the CPU code on host_ptr.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include "eshkol/backend/gpu/gpu_memory.h"
#include "eshkol/backend/gpu/matmul_range_guard.h"
#include "eshkol/backend/gpu/ozaki_scheme.h"
#include <eshkol/logger.h>
#include "cublas_loader.h"
#include "cuda_matmul_budget.h"
#include "gpu_backend_request.h"
#if defined(ESHKOL_GPU_VULKAN_ENABLED)
#include "gpu_vulkan.h"
#endif
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <climits>
#include <cstdint>
#include <atomic>
#include <mutex>
#include <chrono>

// ----------------------------------------------------------------------------
// Verbose diagnostics (defined before all GPU_LOG uses in this TU)
// ----------------------------------------------------------------------------
static bool g_gpu_verbose = false;
static bool g_gpu_verbose_checked = false;

/** @brief True if `ESHKOL_GPU_VERBOSE` is set in the environment (checked
 *         once and cached), enabling GPU_LOG diagnostic output. */
static bool gpu_verbose(void) {
    if (!g_gpu_verbose_checked) {
        g_gpu_verbose = (getenv("ESHKOL_GPU_VERBOSE") != nullptr);
        g_gpu_verbose_checked = true;
    }
    return g_gpu_verbose;
}

#define GPU_LOG(fmt, ...) do { if (gpu_verbose()) fprintf(stderr, "[GPU] " fmt "\n", ##__VA_ARGS__); } while(0)

// ============================================================================
// Platform Detection
// ============================================================================

#if defined(ESHKOL_GPU_CUDA_ENABLED)
#define ESHKOL_GPU_CUDA_AVAILABLE 1
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
#include <cuda_bf16.h>
#endif
#include <vector>
#include <cstdint>
#include <utility>

// Forward declarations for real CUDA kernel launchers (in gpu_cuda_kernels.cu)
/** Launch the elementwise unary/binary op kernel (add/sub/mul/.../sigmoid,
 *  selected by `op`) over `n` device-resident doubles; returns 0 on success. */
extern "C" int cuda_launch_elementwise_f64(const double* a, const double* b, double* out,
                                            int64_t n, int op, void* stream);
/** Launch the full-array reduction kernel (sum/mean/prod/min/max, selected by
 *  `op`) over `n` device-resident doubles, writing the scalar result to `out`. */
extern "C" int cuda_launch_reduce_f64(const double* in, double* out, int64_t n, int op,
                                       void* stream);
/** Launch the axis-reduction kernel, reducing the `rank`-dimensional tensor
 *  `in` (shape `dims`) along `axis` with reduction op `op` into `out`. */
extern "C" int cuda_launch_reduce_axis_f64(const double* in, double* out,
                                            uint64_t rank, const uint64_t* dims,
                                            uint64_t axis, int op, uint64_t out_size,
                                            void* stream);
/** Launch the 2D matrix transpose kernel: `in` (rows x cols) -> `out` (cols x rows). */
extern "C" int cuda_launch_transpose_f64(const double* in, double* out,
                                          uint64_t rows, uint64_t cols, void* stream);
/** Launch the softmax kernel, normalizing each of `num_slices` contiguous
 *  runs of `slice_len` doubles independently. */
extern "C" int cuda_launch_softmax_f64(const double* in, double* out,
                                        uint64_t num_slices, uint64_t slice_len,
                                        void* stream);
/** Launch the normalization kernel (batch/layer-norm forward), applying
 *  scale `gamma`/shift `beta` with variance floor `epsilon` per slice. */
extern "C" int cuda_launch_normalize_f64(const double* in, double* out,
                                          uint64_t num_slices, uint64_t slice_len,
                                          double gamma, double beta, double epsilon,
                                          void* stream);

// INT8-Ozaki f64 GEMM device kernels (gpu_cuda_kernels.cu). Split the f64
// operands into per-row/col-scaled int8 slices, then reconstruct the f64 result
// from the diagonal-fused int32 tensor-core GEMM outputs. See
// cuda_matmul_ozaki_int8_f64 below for the cuBLAS orchestration.
/** Per-row max of A (row-major MxK), then split A into `s` int8 slices (natural
 *  layout == col-major KxM A^T). Writes rmax[M] and slices[s*M*K]. */
extern "C" int cuda_ozaki_split_a_f64(const double* A, uint64_t M, uint64_t K, int s,
                                      double* rmax, int8_t* slices, void* stream);
/** Per-col max of B (row-major KxN), then split B into `s` int8 slices stored
 *  transposed to col-major KxN. Writes cmax[N] and slices[s*K*N]. */
extern "C" int cuda_ozaki_split_b_f64(const double* B, uint64_t K, uint64_t N, int s,
                                      double* cmax, int8_t* slices, void* stream);
/** Reconstruct C (row-major MxN) from `nbuf` int32 diagonal buffers with
 *  host-supplied per-buffer weights, scaling each entry by rmax[i]*cmax[j]. */
extern "C" int cuda_ozaki_reconstruct_f64(double* C, const int32_t* Gall,
                                          const double* h_weights, int nbuf,
                                          const double* rmax, const double* cmax,
                                          uint64_t M, uint64_t N, void* stream);
/* Generalized Ozaki-II CRT kernels (arXiv:2609.37693) */
extern "C" int cuda_ozaki2_reduce_a_int8(const double* A, uint64_t M, uint64_t K,
                                         const int* d_moduli, int n_mod,
                                         int* d_row_exp, int8_t* d_planes, void* stream);
extern "C" int cuda_ozaki2_reduce_b_int8(const double* B, uint64_t K, uint64_t N,
                                         const int* d_moduli, int n_mod,
                                         int* d_col_exp, int8_t* d_planes, void* stream);
extern "C" int cuda_ozaki2_toom_epilogue(const float* W0, const float* W1, const float* W2,
                                         int32_t* out_res, uint64_t count, int m, int b,
                                         void* stream);
extern "C" int cuda_ozaki2_reconstruct_crt_f64(double* C, const int32_t* d_residues,
                                               const int* d_moduli,
                                               const double* d_sl1, const double* d_sl2,
                                               double P1, double P2, double Pinv, int n_mod,
                                               const int* d_row_exp, const int* d_col_exp,
                                               uint64_t M, uint64_t N,
                                               uint64_t row_off, uint64_t col_off, uint64_t ldc,
                                               void* stream);
#endif

// ============================================================================
// Global State
// ============================================================================

size_t g_gpu_threshold = 100000;

static EshkolGPUBackend g_active_backend = ESHKOL_GPU_NONE;
static std::atomic<bool> g_gpu_initialized{false};
static std::mutex g_gpu_init_mutex;

#if defined(ESHKOL_GPU_VULKAN_ENABLED)
static inline bool is_vk(const EshkolGPUBuffer* b) {
    return b && b->backend == ESHKOL_GPU_VULKAN;
}
#endif

// ============================================================================
// CUDA Backend
// ============================================================================

#if ESHKOL_GPU_CUDA_AVAILABLE

static cudaStream_t g_cuda_stream = nullptr;
static eshkol::cuda::CublasLoader g_cublas_loader;

// Callers hold g_gpu_init_mutex across admission and the GEMM sequence,
// matching shutdown's lock and protecting the shared handle from destruction.
static const eshkol::cuda::CublasApi* cuda_prepare_cublas_locked(void) {
    if (g_active_backend != ESHKOL_GPU_CUDA || !g_cuda_stream) return nullptr;
    std::string diagnostic;
    if (!g_cublas_loader.ensure_handle(g_cuda_stream, &diagnostic)) {
        GPU_LOG("cuBLAS GEMM unavailable: %s", diagnostic.c_str());
        return nullptr;
    }
    return g_cublas_loader.api();
}

static constexpr uint32_t CUDA_FLAG_WRAPPED_HOST = 1u << 0;
static constexpr uint32_t CUDA_FLAG_COPY_BACK = 1u << 1;
static constexpr uint32_t CUDA_FLAG_HOST_REGISTERED = 1u << 2;
// Host memory the device reads and writes in place through the host page
// tables (coherent CPU-GPU systems such as Grace Hopper / GB10): no pinning,
// no copies; freeing it only waits for the stream.
static constexpr uint32_t CUDA_FLAG_HOST_DIRECT = 1u << 3;

/** @brief Initialize CUDA: verify at least one device is present, select
 *         device 0, and create the shared stream. cuBLAS remains unloaded
 *         until the first GEMM. Returns 0 on success, -1 on any
 *         failure (cleaning up any partially-created resources). */
static int cuda_init(void) {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) return -1;

    err = cudaSetDevice(0);
    if (err != cudaSuccess) return -1;

    err = cudaStreamCreate(&g_cuda_stream);
    if (err != cudaSuccess) return -1;

    return 0;
}

/** @brief Destroy the shared cuBLAS handle and CUDA stream, if created. */
static void cuda_shutdown(void) {
    g_cublas_loader.destroy_handle();
    if (g_cuda_stream) {
        cudaStreamDestroy(g_cuda_stream);
        g_cuda_stream = nullptr;
    }
}

/** @brief Allocate a CUDA buffer of `size_bytes` per `mem_type`: unified
 *         (cudaMallocManaged, host_ptr==device_ptr), device-only
 *         (cudaMalloc, no host_ptr), or host-pinned (cudaMallocHost, no
 *         device_ptr); any other type defaults to unified memory. */
static int cuda_alloc(size_t size_bytes, EshkolMemoryType mem_type, EshkolGPUBuffer* out) {
    cudaError_t err;
    void* ptr = nullptr;

    switch (mem_type) {
        case ESHKOL_MEM_UNIFIED:
            err = cudaMallocManaged(&ptr, size_bytes);
            if (err != cudaSuccess) return -1;
            out->host_ptr = ptr;
            out->device_ptr = ptr;
            break;

        case ESHKOL_MEM_DEVICE:
            err = cudaMalloc(&ptr, size_bytes);
            if (err != cudaSuccess) return -1;
            out->host_ptr = nullptr;
            out->device_ptr = ptr;
            break;

        case ESHKOL_MEM_HOST_PINNED:
            err = cudaMallocHost(&ptr, size_bytes);
            if (err != cudaSuccess) return -1;
            out->host_ptr = ptr;
            out->device_ptr = nullptr;
            break;

        default:
            err = cudaMallocManaged(&ptr, size_bytes);
            if (err != cudaSuccess) return -1;
            out->host_ptr = ptr;
            out->device_ptr = ptr;
            break;
    }

    out->size_bytes = size_bytes;
    out->mem_type = mem_type;
    out->backend = ESHKOL_GPU_CUDA;
    out->backend_data = nullptr;
    out->flags = 0;

    return 0;
}

/** @brief Free a CUDA buffer, first flushing a pending copy-back to the
 *         original host pointer (CUDA_FLAG_COPY_BACK case from
 *         cuda_wrap_host's fallback path) if one is pending, then releasing
 *         the underlying CUDA allocation appropriate to its memory type
 *         (unregistering a wrapped-pinned host pointer rather than freeing it). */
static void cuda_free(EshkolGPUBuffer* buffer) {
    if (buffer->flags & CUDA_FLAG_HOST_DIRECT) {
        cudaStreamSynchronize(g_cuda_stream);
        return;
    }
    if ((buffer->flags & CUDA_FLAG_COPY_BACK) && buffer->backend_data &&
        buffer->host_ptr && buffer->host_ptr != buffer->backend_data) {
        cudaStreamSynchronize(g_cuda_stream);
        memcpy(buffer->backend_data, buffer->host_ptr, buffer->size_bytes);
    }

    switch (buffer->mem_type) {
        case ESHKOL_MEM_HOST_PINNED:
            if ((buffer->flags & CUDA_FLAG_HOST_REGISTERED) && buffer->host_ptr) {
                cudaHostUnregister(buffer->host_ptr);
            } else {
                if (buffer->host_ptr) cudaFreeHost(buffer->host_ptr);
                if (buffer->device_ptr && buffer->device_ptr != buffer->host_ptr) {
                    cudaFree(buffer->device_ptr);
                }
            }
            break;
        default:
            if (buffer->device_ptr) cudaFree(buffer->device_ptr);
            break;
    }
}

/** @brief Synchronize a CUDA buffer per `direction`: for unified memory,
 *         waits on the stream and, if wrapping an external host pointer
 *         with pending copy-back, mirrors data to/from that pointer; for a
 *         registered-pinned wrap, just waits on the stream; for
 *         host-pinned buffers with a separate device pointer, issues an
 *         async memcpy in the requested direction and waits. */
static int cuda_sync(EshkolGPUBuffer* buffer, EshkolSyncDirection direction) {
    if (buffer->flags & CUDA_FLAG_HOST_DIRECT) {
        return (cudaStreamSynchronize(g_cuda_stream) == cudaSuccess) ? 0 : -1;
    }
    if (buffer->mem_type == ESHKOL_MEM_UNIFIED) {
        if (cudaStreamSynchronize(g_cuda_stream) != cudaSuccess) return -1;
        if ((buffer->flags & CUDA_FLAG_COPY_BACK) && buffer->backend_data &&
            buffer->host_ptr && buffer->host_ptr != buffer->backend_data &&
            (direction == ESHKOL_SYNC_DEVICE_TO_HOST ||
             direction == ESHKOL_SYNC_BIDIRECTIONAL)) {
            memcpy(buffer->backend_data, buffer->host_ptr, buffer->size_bytes);
        }
        if ((buffer->flags & CUDA_FLAG_COPY_BACK) && buffer->backend_data &&
            buffer->host_ptr && buffer->host_ptr != buffer->backend_data &&
            (direction == ESHKOL_SYNC_HOST_TO_DEVICE ||
             direction == ESHKOL_SYNC_BIDIRECTIONAL)) {
            memcpy(buffer->host_ptr, buffer->backend_data, buffer->size_bytes);
        }
        return 0;
    }

    if ((buffer->flags & CUDA_FLAG_HOST_REGISTERED) && buffer->mem_type == ESHKOL_MEM_HOST_PINNED) {
        return (cudaStreamSynchronize(g_cuda_stream) == cudaSuccess) ? 0 : -1;
    }

    if (buffer->mem_type == ESHKOL_MEM_HOST_PINNED && buffer->device_ptr) {
        cudaError_t err;
        if (direction == ESHKOL_SYNC_HOST_TO_DEVICE || direction == ESHKOL_SYNC_BIDIRECTIONAL) {
            err = cudaMemcpyAsync(buffer->device_ptr, buffer->host_ptr, buffer->size_bytes,
                                   cudaMemcpyHostToDevice, g_cuda_stream);
            if (err != cudaSuccess) return -1;
        }
        if (direction == ESHKOL_SYNC_DEVICE_TO_HOST || direction == ESHKOL_SYNC_BIDIRECTIONAL) {
            err = cudaMemcpyAsync(buffer->host_ptr, buffer->device_ptr, buffer->size_bytes,
                                   cudaMemcpyDeviceToHost, g_cuda_stream);
            if (err != cudaSuccess) return -1;
        }
        if (cudaStreamSynchronize(g_cuda_stream) != cudaSuccess) return -1;
    }

    return 0;
}

// ============================================================================
// INT8 tensor-core Ozaki f64 GEMM (opt-in) — ESHKOL_CUDA_F64_KERNEL=ozaki-int8
// ============================================================================
// Recover FP64-accurate C = A*B from the INT8 (IMMA) tensor cores, which run
// ~500x faster than the crippled native FP64 pipeline on consumer/prosumer
// NVIDIA GPUs. Measured on an RTX 3090 (sm_86): 4.74 TFLOP/s-eq at full f64
// accuracy (normwise err 2.7e-15) = 8.8x native cublasDgemm; up to 16.6x at
// ~1e-11. On an RTX PRO 6000 Blackwell: ~30 TFLOP/s (20x native f64).
//
// Default OFF: the f64 GPU matmul path stays cublasDgemm unless
// ESHKOL_CUDA_F64_KERNEL=ozaki-int8 is set. The accuracy/throughput knob is
// ESHKOL_OZAKI_CUDA_T (default 6 = full f64; T=4 ~1e-11 and ~2x faster). This
// mirrors the Metal Ozaki-II env handling (ESHKOL_SF64_KERNEL / ESHKOL_OZAKI_*)
// in gpu_memory.mm. See docs/breakdown/GPU_ACCELERATION.md and gpu_cuda_kernels.cu.

static bool g_cuda_ozaki_enabled = false;
static bool g_cuda_ozaki2_enabled = false;
static bool g_cuda_ozaki_checked = false;
static int  g_cuda_ozaki_T = 6;

static EshkolOzakiArch cuda_detect_ozaki_arch(void) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return ESHKOL_OZAKI_ARCH_AMPERE;
    }
    int sm = prop.major * 10 + prop.minor;
    if (sm == 103) return ESHKOL_OZAKI_ARCH_B300;
    if (sm >= 100) return ESHKOL_OZAKI_ARCH_BLACKWELL;
    if (sm >= 90)  return ESHKOL_OZAKI_ARCH_HOPPER;
    if (sm == 89)  return ESHKOL_OZAKI_ARCH_ADA;
    return ESHKOL_OZAKI_ARCH_AMPERE;
}

/** @brief Parse (once, cached) the Ozaki env selection:
 *         - ESHKOL_CUDA_F64_KERNEL=ozaki-int8 : Ozaki-I int8 slicing (legacy)
 *         - ESHKOL_CUDA_F64_KERNEL=ozaki2 | ozaki2-int8 | ozaki2-auto :
 *           Generalized Ozaki-II CRT with 256-bit constants & slab tiling
 *           (arXiv:2609.37693). */
static void cuda_ozaki_check_env(void) {
    if (g_cuda_ozaki_checked) return;
    const char* k = std::getenv("ESHKOL_CUDA_F64_KERNEL");
    g_cuda_ozaki_enabled = (k && strcmp(k, "ozaki-int8") == 0);
    g_cuda_ozaki2_enabled = (k && (strcmp(k, "ozaki2") == 0 ||
                                   strcmp(k, "ozaki2-int8") == 0 ||
                                   strcmp(k, "ozaki2-auto") == 0));
    int T = 6;
    if (const char* t = std::getenv("ESHKOL_OZAKI_CUDA_T")) {
        int v = atoi(t);
        if (v >= 1 && v <= 8) T = v;
        else fprintf(stderr,
            "[GPU] ESHKOL_OZAKI_CUDA_T=%d out of range [1,8] (T=6 is full f64, "
            "T=4 ~1e-11); using default 6\n", v);
    }
    g_cuda_ozaki_T = T;
    g_cuda_ozaki_checked = true;
    if (g_cuda_ozaki2_enabled)
        eshkol_info("CUDA: Generalized Ozaki-II CRT f64 GEMM enabled (arXiv:2609.37693)");
    else if (g_cuda_ozaki_enabled)
        eshkol_info("CUDA: INT8-Ozaki f64 GEMM enabled (T=%d)", g_cuda_ozaki_T);
}

/** @brief Generalized Ozaki-II CRT f64 GEMM on CUDA (arXiv:2609.37693):
 *         Selects minimum-Q K-adaptive coprime moduli via eshkol_ozaki_select_scheme,
 *         precomputes exact 256-bit CRT constants, tiles output into bounded slabs
 *         (Section V-B), executes N INT8->INT32 cuBLAS GEMMs per slab, and
 *         reconstructs FP64 in double-double precision. */
static inline bool cuda_mul_size_overflow(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > SIZE_MAX / a) return true;
    *out = a * b;
    return false;
}

static int cuda_matmul_ozaki2_f64(const double* dA, const double* dB, double* dC,
                                  uint64_t M, uint64_t K, uint64_t N) {
    if (!dA || !dB || !dC) return -1;
    if (M == 0 || K == 0 || N == 0 || K > (1ULL << 18)) return -1;
    if (M > (uint64_t)INT_MAX || K > (uint64_t)INT_MAX || N > (uint64_t)INT_MAX) return -1;
    if ((M & 3ULL) != 0 || (K & 3ULL) != 0 || (N & 3ULL) != 0) return -1;
    const auto* cublas = cuda_prepare_cublas_locked();
    if (!cublas || !cublas->gemm_ex) return -1;

    EshkolOzakiScheme scheme;
    if (eshkol_ozaki_select_scheme(ESHKOL_OZAKI_FMT_INT8, K, &scheme) != 0)
        return -1;
    int h_mod[ESHKOL_OZAKI_MAX_CHANNELS];
    for (int l = 0; l < scheme.num_channels; ++l) h_mod[l] = scheme.channels[l].modulus;
    EshkolOzakiCRT256 crt;
    if (eshkol_ozaki_precompute_crt_moduli(h_mod, scheme.num_channels, &crt) != 0)
        return -1;

    uint64_t slab_m = M, slab_n = N;
    eshkol_ozaki_choose_slab_dims(M, N, scheme.num_channels, sizeof(int32_t),
                                  (size_t)256ULL * 1024ULL * 1024ULL,
                                  &slab_m, &slab_n);
    slab_m = ((slab_m + 3ULL) / 4ULL) * 4ULL;
    slab_n = ((slab_n + 3ULL) / 4ULL) * 4ULL;
    if (slab_m > M) slab_m = M;
    if (slab_n > N) slab_n = N;

    int n_mod = scheme.num_channels;
    size_t row_exp_bytes = 0, col_exp_bytes = 0;
    size_t mk = 0, kn = 0, ap_bytes = 0, bp_bytes = 0;
    size_t slab_mn = 0, slab_bytes = 0, res_bytes = 0;
    if (cuda_mul_size_overflow((size_t)M, sizeof(int), &row_exp_bytes) ||
        cuda_mul_size_overflow((size_t)N, sizeof(int), &col_exp_bytes) ||
        cuda_mul_size_overflow((size_t)M, (size_t)K, &mk) ||
        cuda_mul_size_overflow((size_t)K, (size_t)N, &kn) ||
        cuda_mul_size_overflow((size_t)n_mod, mk, &ap_bytes) ||
        cuda_mul_size_overflow((size_t)n_mod, kn, &bp_bytes) ||
        cuda_mul_size_overflow((size_t)slab_m, (size_t)slab_n, &slab_mn) ||
        cuda_mul_size_overflow(slab_mn, sizeof(int32_t), &slab_bytes) ||
        cuda_mul_size_overflow((size_t)n_mod, slab_bytes, &res_bytes)) {
        return -1;
    }

    int *d_row_exp = nullptr, *d_col_exp = nullptr, *d_mod = nullptr;
    double *d_sl1 = nullptr, *d_sl2 = nullptr;
    int8_t *d_Ap = nullptr, *d_Bp = nullptr;
    int32_t *d_Res = nullptr;
    int rc = -1;

    do {
        if (cudaMalloc(&d_row_exp, row_exp_bytes) != cudaSuccess) break;
        if (cudaMalloc(&d_col_exp, col_exp_bytes) != cudaSuccess) break;
        if (cudaMalloc(&d_mod, (size_t)n_mod * sizeof(int)) != cudaSuccess) break;
        if (cudaMalloc(&d_sl1, (size_t)n_mod * sizeof(double)) != cudaSuccess) break;
        if (cudaMalloc(&d_sl2, (size_t)n_mod * sizeof(double)) != cudaSuccess) break;
        if (cudaMalloc(&d_Ap, ap_bytes) != cudaSuccess) break;
        if (cudaMalloc(&d_Bp, bp_bytes) != cudaSuccess) break;
        if (cudaMalloc(&d_Res, res_bytes) != cudaSuccess) break;

        if (cudaMemcpyAsync(d_mod, h_mod, (size_t)n_mod * sizeof(int), cudaMemcpyHostToDevice, g_cuda_stream) != cudaSuccess) break;
        if (cudaMemcpyAsync(d_sl1, crt.sl1, (size_t)n_mod * sizeof(double), cudaMemcpyHostToDevice, g_cuda_stream) != cudaSuccess) break;
        if (cudaMemcpyAsync(d_sl2, crt.sl2, (size_t)n_mod * sizeof(double), cudaMemcpyHostToDevice, g_cuda_stream) != cudaSuccess) break;

        if (cuda_ozaki2_reduce_a_int8(dA, M, K, d_mod, n_mod, d_row_exp, d_Ap, g_cuda_stream) != 0) break;
        if (cuda_ozaki2_reduce_b_int8(dB, K, N, d_mod, n_mod, d_col_exp, d_Bp, g_cuda_stream) != 0) break;

        const int32_t alpha = 1, beta = 0;
        bool gemm_ok = true;
        for (uint64_t r0 = 0; r0 < M && gemm_ok; r0 += slab_m) {
            uint64_t bm = (M - r0 < slab_m) ? (M - r0) : slab_m;
            for (uint64_t c0 = 0; c0 < N && gemm_ok; c0 += slab_n) {
                uint64_t bn = (N - c0 < slab_n) ? (N - c0) : slab_n;
                for (int l = 0; l < n_mod; ++l) {
                    const int8_t* Al = d_Ap + (uint64_t)l * M * K + r0 * K;
                    const int8_t* Bl = d_Bp + (uint64_t)l * K * N + c0 * K;
                    int32_t* Cl = d_Res + (uint64_t)l * bm * bn;
                    /* Column-major C^T (bn x bm) = B^T (bn x K) * A (K x bm) -> row-major C (bm x bn). */
                    cublasStatus_t st = cublas->gemm_ex(
                        g_cublas_loader.handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                        (int)bn, (int)bm, (int)K,
                        &alpha, Bl, CUDA_R_8I, (int)K,
                                Al, CUDA_R_8I, (int)K,
                        &beta,  Cl, CUDA_R_32I, (int)bn,
                        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) { gemm_ok = false; break; }
                }
                if (gemm_ok && cuda_ozaki2_reconstruct_crt_f64(
                        dC, d_Res, d_mod, d_sl1, d_sl2,
                        crt.P1, crt.P2, crt.Pinv, n_mod,
                        d_row_exp, d_col_exp, bm, bn, r0, c0, N, g_cuda_stream) != 0) {
                    gemm_ok = false;
                }
            }
        }
        if (gemm_ok && cudaStreamSynchronize(g_cuda_stream) == cudaSuccess) rc = 0;
    } while (0);

    cudaFree(d_Res); cudaFree(d_Bp); cudaFree(d_Ap);
    cudaFree(d_sl2); cudaFree(d_sl1); cudaFree(d_mod);
    cudaFree(d_col_exp); cudaFree(d_row_exp);
    return rc;
}

/** @brief INT8 tensor-core Ozaki f64 GEMM: C = A*B (row-major MxK, KxN, MxN) via
 *         per-row/col-scaled 7-bit integer slicing, INT8->INT32 cublasGemmEx on
 *         the fast TN/IMMA path, and diagonal-fused FP64 reconstruction. All
 *         operands are device pointers (A,B read; C written). T is the accuracy
 *         knob (kept slice-pair diagonal); s=T+1 slices/operand participate.
 *
 *         Returns 0 on success. Returns -1 (caller falls back to cublasDgemm) on
 *         any allocation/cuBLAS failure, or when K exceeds the int32-exact bound
 *         (~133,000) — the latter emits a one-time loud stderr note, since K-panel
 *         splitting is not implemented. The INT32 accumulation is exact; the only
 *         error source is dropping slice-pairs with p+q>T. */
static int cuda_matmul_ozaki_int8_f64(const double* dA, const double* dB, double* dC,
                                      uint64_t M, uint64_t K, uint64_t N, int T) {
    if (!g_cublas_loader.handle() || !dA || !dB || !dC) return -1;
    if (M == 0 || K == 0 || N == 0) return -1;
    // cuBLAS int GEMM dims/leading dims are int; reject sizes that would truncate.
    if (M > (uint64_t)0x7fffffff || K > (uint64_t)0x7fffffff || N > (uint64_t)0x7fffffff)
        return -1;

    // INT32-exactness guard: one INT8 GEMM accumulates |G| <= K*127^2 = K*16129,
    // exact in int32 only while K*16129 < 2^31 -> K < 133,151. Beyond that a
    // single pair already overflows and K-panel splitting is not implemented, so
    // fall back LOUDLY to cublasDgemm (mirrors #307's loud-clamp philosophy).
    static std::atomic<bool> warned_k{false};
    const uint64_t K_MAX_INT32_EXACT = 133000;  // conservative; K*16129 < 2^31
    if (K > K_MAX_INT32_EXACT) {
        if (!warned_k.exchange(true))
            fprintf(stderr,
                "[GPU] INT8-Ozaki: K=%llu exceeds the int32-exact bound %llu; "
                "falling back to cublasDgemm for this and future GEMMs at this K "
                "(unset ESHKOL_CUDA_F64_KERNEL or reduce K)\n",
                (unsigned long long)K, (unsigned long long)K_MAX_INT32_EXACT);
        return -1;
    }

    const int s = T + 1;  // slice indices 0..T participate (pairs with p+q<=T)

    // int32-exact cap: max same-weight pairs per diagonal buffer so that the
    // beta=1 accumulation count*K*16129 stays < 2^31.
    long long cap = (long long)(2147483647.0 / ((double)K * 16129.0));
    if (cap < 1) return -1;  // defensive; already covered by the K guard above

    // Plan the diagonal-fused buffers: pairs (p,q) with p+q=d share the weight
    // 128^-(d+2). A diagonal with more than `cap` pairs is split across multiple
    // same-weight int32 buffers (provably int32-exact at any N). Mirrors the
    // measured Blackwell fused reconstruction (ozaki_fused2.cu).
    struct Buf { double w; std::vector<std::pair<int,int>> pairs; };
    std::vector<Buf> bufs;
    try {
        for (int d = 0; d <= T; d++) {
            std::vector<std::pair<int,int>> ps;
            for (int p = 0; p < s; p++) { int q = d - p; if (q >= 0 && q < s) ps.emplace_back(p, q); }
            double w = pow(2.0, -7.0 * (d + 2));
            for (size_t off = 0; off < ps.size(); off += (size_t)cap) {
                Buf b; b.w = w;
                for (size_t t2 = off; t2 < ps.size() && t2 < off + (size_t)cap; t2++)
                    b.pairs.push_back(ps[t2]);
                bufs.push_back(std::move(b));
            }
        }
    } catch (...) { return -1; }
    const int nbuf = (int)bufs.size();

    size_t totA = 0, totB = 0, totC = 0;
    size_t as_bytes = 0, bs_bytes = 0, gall_elems = 0, gall_bytes = 0;
    size_t dr_bytes = 0, dc_bytes = 0;
    if (cuda_mul_size_overflow((size_t)M, (size_t)K, &totA) ||
        cuda_mul_size_overflow((size_t)K, (size_t)N, &totB) ||
        cuda_mul_size_overflow((size_t)M, (size_t)N, &totC) ||
        cuda_mul_size_overflow((size_t)s, totA, &as_bytes) ||
        cuda_mul_size_overflow((size_t)s, totB, &bs_bytes) ||
        cuda_mul_size_overflow((size_t)nbuf, totC, &gall_elems) ||
        cuda_mul_size_overflow(gall_elems, sizeof(int32_t), &gall_bytes) ||
        cuda_mul_size_overflow((size_t)M, sizeof(double), &dr_bytes) ||
        cuda_mul_size_overflow((size_t)N, sizeof(double), &dc_bytes)) {
        return -1;
    }

    int8_t*  dAs   = nullptr;
    int8_t*  dBs   = nullptr;
    int32_t* dGall = nullptr;
    double*  dr    = nullptr;
    double*  dc    = nullptr;
    int rc = -1;
    do {
        if (cudaMalloc(&dAs,   as_bytes)   != cudaSuccess) break;
        if (cudaMalloc(&dBs,   bs_bytes)   != cudaSuccess) break;
        if (cudaMalloc(&dGall, gall_bytes) != cudaSuccess) break;
        if (cudaMalloc(&dr,    dr_bytes)   != cudaSuccess) break;
        if (cudaMalloc(&dc,    dc_bytes)   != cudaSuccess) break;

        if (cuda_ozaki_split_a_f64(dA, M, K, s, dr, dAs, g_cuda_stream) != 0) break;
        if (cuda_ozaki_split_b_f64(dB, K, N, s, dc, dBs, g_cuda_stream) != 0) break;

        // Per-pair INT8->INT32 GEMMs. TN layout (OP_T on the B-slice, OP_N on the
        // A-slice) is MANDATORY for the fast IMMA path on sm_86. Diagonal fusion:
        // all pairs of one buffer accumulate in int32 via beta=1 (stays on the
        // tensor path, exact). alpha/beta are int32 for CUBLAS_COMPUTE_32I.
        const int ialpha = 1;
        bool gemm_ok = true;
        for (int b = 0; b < nbuf && gemm_ok; b++) {
            int32_t* Gd = dGall + (size_t)b * totC;
            bool first = true;
            for (const auto& pq : bufs[b].pairs) {
                const int ibeta = first ? 0 : 1;
                first = false;
                const int8_t* Ap = dAs + (size_t)pq.first  * totA;  // col-major KxM (A_p^T bytes)
                const int8_t* Bq = dBs + (size_t)pq.second * totB;  // col-major KxN (transposed)
                cublasStatus_t st = g_cublas_loader.api()->gemm_ex(
                    g_cublas_loader.handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                    (int)N, (int)M, (int)K,
                    &ialpha,
                    Bq, CUDA_R_8I, (int)K,
                    Ap, CUDA_R_8I, (int)K,
                    &ibeta,
                    Gd, CUDA_R_32I, (int)N,
                    CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) { gemm_ok = false; break; }
            }
        }
        if (!gemm_ok) break;

        std::vector<double> hw;
        try { hw.resize((size_t)nbuf); } catch (...) { break; }
        for (int b = 0; b < nbuf; b++) hw[b] = bufs[b].w;
        if (cuda_ozaki_reconstruct_f64(dC, dGall, hw.data(), nbuf, dr, dc, M, N,
                                       g_cuda_stream) != 0) break;

        rc = 0;
    } while (0);

    if (dAs)   cudaFree(dAs);
    if (dBs)   cudaFree(dBs);
    if (dGall) cudaFree(dGall);
    if (dr)    cudaFree(dr);
    if (dc)    cudaFree(dc);
    return rc;
}

/** @brief Predict whether the INT8-Ozaki path beats cublasDgemm at this shape.
 *         Ozaki amortizes its split/reconstruct overhead only on large GEMMs.
 *         Measured on GB10 (Grace Blackwell): it wins for M,N,K >= ~1024 (1.2x
 *         at 1024^3 rising to ~4.9x at 8192^3, up to ~17x at reduced T) but
 *         LOSES for small or small-K shapes (0.6-0.9x, e.g. 512^3, or 4096x512
 *         x4096). Used only by the legacy fixed-T override path
 *         (ESHKOL_CUDA_F64_KERNEL=ozaki-int8); the accuracy-budget selector
 *         below supersedes it with a self-calibrated cost model. */
static inline bool cuda_ozaki_worthwhile(uint64_t M, uint64_t K, uint64_t N) {
    return M >= 1024 && N >= 1024 && K >= 1024;
}

// ============================================================================
// Accuracy-budget-driven f64 matmul selector (stage 2 of #311)
// ============================================================================
// The caller states an accuracy budget via ESHKOL_MATMUL_ACCURACY; the selector
// picks the CHEAPEST kernel — cublasDgemm (native f64) or INT8-Ozaki at slice-
// count T — that MEETS the budget, consulting a self-calibrated cost model. It
// never silently degrades below the budget (guardrail #1). Default (env unset)
// keeps today's behaviour exactly: the selector is OFF unless opted into. The
// selection is observable under ESHKOL_GPU_VERBOSE (guardrail: chosen kernel +
// why). Decision logic is the validated ozaki_dispatch.cu::choose(), ported.

// Per-T guaranteed relative error — CONSERVATIVE tiers (guaranteed >= the error
// measured on well-conditioned GB10 inputs: T1~5e-5 T2~4e-7 T3~3e-9 T4~3e-11
// T5~2e-13 T6~2e-15 T7~1e-15, each rounded up for a conditioning margin). The
// selector picks the smallest T whose guaranteed tol <= budget, so it never
// silently degrades below the contract. No INT8-Ozaki tier is bit-exact (the
// path drops slice-pairs p+q>T), so a strict "full f64"/1e-15 budget falls to
// native cublasDgemm; T7 (~1e-14) is the tightest Ozaki tier offered. Deeply
// ill-conditioned callers should still pin an exact tier explicitly.
static const double OZAKI_TOL[9] = {
    /*0*/ 1.0e0, /*T1*/ 1e-3, /*T2*/ 1e-5, /*T3*/ 1e-7,
    /*T4*/ 1e-9, /*T5*/ 1e-11, /*T6*/ 1e-13, /*T7*/ 1e-14, /*T8*/ 1e-14 };

// Self-calibrated time model per kernel: t_ns = overhead_ns + work / peak_gflops,
// with work = 2*M*K*N FLOP and peak in GFLOP/s (== FLOP/ns). Seeds are a
// two-probe (N=1024/4096) fit of the ACTUAL in-tree eshkol kernels timed on GB10
// (per-call device allocation included, not the standalone referee kernel), so
// they reflect production cost. `peak_gflops` then self-calibrates at runtime to
// a high-water of achieved throughput on the kernel that actually ran — the #306
// mechanism, per kernel, on the GPU ("the hardcoded gpu_peak_gflops=200 dies
// with it"). The safety margin in cuda_select_f64 biases crossover ties to exact
// DGEMM. A downward, probe-based per-GPU recalibration is the generalising
// follow-up for non-GB10 silicon. Index 0 = DGEMM, 1..8 = Ozaki-T.
struct CudaGemmModel { double overhead_ns; double peak_gflops; };
static CudaGemmModel g_gemm_model[9] = {
    /* DGEMM  */ {   83360.0,  416.0 },   // GB10 cuBLAS DGEMM (FP64 roofline)
    /* Ozaki1 */ { 1203520.0, 7488.1 },   // effective f64-eq GFLOP/s
    /* Ozaki2 */ { 1500030.0, 4854.6 },
    /* Ozaki3 */ { 1827770.0, 3471.3 },
    /* Ozaki4 */ { 2252420.0, 2633.4 },
    /* Ozaki5 */ { 2735870.0, 2093.4 },
    /* Ozaki6 */ { 3163750.0, 1721.4 },
    /* Ozaki7 */ { 3606020.0, 1421.7 },   // tightest tier offered (~1e-14)
    /* Ozaki8 */ { 4000000.0, 1250.0 } };  // extrapolated; not selected (loop caps at T7)

static inline double cuda_gemm_predict_ns(int idx, double work) {
    const CudaGemmModel& m = g_gemm_model[idx];
    return m.overhead_ns + work / m.peak_gflops;   // FLOP / (GFLOP/s) = ns
}
// #306-style high-water self-calibration from a real GEMM's measured wall time.
static inline void cuda_gemm_calibrate(int idx, double work, double measured_ns) {
    double compute_ns = measured_ns - g_gemm_model[idx].overhead_ns;
    if (compute_ns <= 0.0) return;                 // overhead-dominated: no throughput signal
    double achieved = work / compute_ns;           // GFLOP/s
    if (achieved > g_gemm_model[idx].peak_gflops)   // achieved is a valid estimate; keep the max
        g_gemm_model[idx].peak_gflops = achieved;
}

/** @brief Parse ESHKOL_MATMUL_ACCURACY once. Returns the relative-error budget,
 *         or <0 when unset (selector disabled → legacy behaviour). "fast" =>
 *         loosest tier; "exact"/"full" (and any unparseable value) => 1e-15. */
static double cuda_matmul_budget(void) {
    static const double budget = [] {
        const double value = eshkol_cuda_resolve_matmul_budget(
            std::getenv("ESHKOL_MATMUL_ACCURACY"),
            std::getenv("ESHKOL_GPU_PRECISION"));
        if (value >= 0.0) {
            eshkol_info("CUDA: accuracy-budget matmul selector engaged (budget=%.0e)", value);
        }
        return value;
    }();
    return budget;
}

// Require Ozaki to be predicted at least this much faster than DGEMM before we
// leave the exact native path — absorbs the model's crossover optimism so a near
// tie resolves to DGEMM (safe: exact, and never meaningfully slower).
static const double CUDA_OZAKI_SAFETY = 1.15;

/** @brief The #311 routing decision (ozaki_dispatch.cu::choose, ported): the
 *         smallest T whose guaranteed accuracy meets the budget, then the
 *         cheaper of {DGEMM, Ozaki-T} per the cost model (subject to the safety
 *         margin). Ozaki is only a candidate when K is within the int32-exact
 *         bound (else it would just fall back). Sets *out_T and *out_speedup;
 *         returns true for Ozaki. */
static bool cuda_select_f64(uint64_t M, uint64_t K, uint64_t N, double budget,
                            int* out_T, double* out_speedup) {
    double work = 2.0 * (double)M * (double)K * (double)N;
    double t_dg = cuda_gemm_predict_ns(0, work);
    *out_T = 0; *out_speedup = 1.0;
    if (K > 133000) return false;                           // Ozaki int32-exact bound (see K guard)
    int Treq = -1;
    for (int T = 1; T <= 7; T++) if (OZAKI_TOL[T] <= budget) { Treq = T; break; }
    if (Treq < 0) return false;                             // budget tighter than any Ozaki tier (exact -> DGEMM)
    double t_oz = cuda_gemm_predict_ns(Treq, work);
    if (t_oz * CUDA_OZAKI_SAFETY < t_dg) {                  // clear win required
        *out_T = Treq; *out_speedup = t_dg / t_oz; return true;
    }
    return false;
}

/** @brief Double-precision matmul via cuBLAS DGEMM, exploiting the
 *         column-major/row-major duality (computing C^T = B*A in cuBLAS
 *         terms yields row-major C = A*B without an explicit transpose).
 *
 *         f64 kernel selection, in priority order: (1) the legacy explicit
 *         override ESHKOL_CUDA_F64_KERNEL=ozaki-int8 (fixed T, gated by
 *         cuda_ozaki_worthwhile); (2) the accuracy-budget selector when
 *         ESHKOL_MATMUL_ACCURACY is set; (3) plain cublasDgemm. Every real GEMM
 *         is timed to self-calibrate its cost model. */
static int cuda_matmul_f64(EshkolGPUBuffer* A, EshkolGPUBuffer* B, EshkolGPUBuffer* C,
                            uint64_t M, uint64_t K, uint64_t N) {
    std::lock_guard<std::mutex> gemm_lock(g_gpu_init_mutex);
    const auto* cublas = cuda_prepare_cublas_locked();
    if (!cublas) return -1;
    cuda_ozaki_check_env();
    const double budget = cuda_matmul_budget();

    bool use_ozaki = false;
    int  ozT = g_cuda_ozaki_T;
    double pred_speedup = 1.0;
    const char* why = "cublasDgemm (default)";

    if (g_cuda_ozaki2_enabled) {
        EshkolOzakiDispatchPlan plan;
        eshkol_ozaki_select_backend_plan(
            cuda_detect_ozaki_arch(), M, K, N, budget,
            (size_t)256ULL * 1024ULL * 1024ULL, &plan);
        /* Require host-readable operands so we never silently skip NaN/Inf and
         * dynamic-range skew checking on device-only buffers; device-only
         * buffers fall back to native cuBLAS FP64 (which handles NaN/Inf). */
        bool skew_ok = (A->host_ptr && B->host_ptr) &&
            eshkol_ozaki_check_operand_skew(
                static_cast<const double*>(A->host_ptr),
                static_cast<const double*>(B->host_ptr), M, K, N, 44);
        if (plan.use_ozaki2 && skew_ok) {
            GPU_LOG("matmul %llux%llu @ %llux%llu -> Ozaki-II Q=%d (%s)",
                    (unsigned long long)M, (unsigned long long)K,
                    (unsigned long long)K, (unsigned long long)N,
                    plan.total_gemms, plan.reason);
            if (cuda_matmul_ozaki2_f64(
                    (const double*)A->device_ptr, (const double*)B->device_ptr,
                    (double*)C->device_ptr, M, K, N) == 0) {
                return 0;
            }
            GPU_LOG("Ozaki-II CUDA path fell back to cublasDgemm");
        }
    }

    if (g_cuda_ozaki_enabled) {
        // Legacy explicit path (back-compat): fixed T when the crude guard says so.
        if (cuda_ozaki_worthwhile(M, K, N)) {
            use_ozaki = true; ozT = g_cuda_ozaki_T;
            why = "ESHKOL_CUDA_F64_KERNEL override";
            // The override bypasses cuda_select_f64, so ask the same cost model
            // for its prediction; otherwise the log line reports the unset 1.0.
            const double w = 2.0 * (double)M * (double)K * (double)N;
            pred_speedup = cuda_gemm_predict_ns(0, w) / cuda_gemm_predict_ns(ozT, w);
        }
    } else if (budget >= 0.0) {
        // Accuracy-budget selector (stage 2 of #311).
        use_ozaki = cuda_select_f64(M, K, N, budget, &ozT, &pred_speedup);
        if (use_ozaki && A->host_ptr && B->host_ptr &&
            !eshkol_f64_matmul_operands_safe_for_f32(
                static_cast<const double*>(A->host_ptr),
                static_cast<const double*>(B->host_ptr), M, K, N, 0)) {
            use_ozaki = false;
            why = "operands outside reduced-precision range; using cublasDgemm";
        } else {
            why = use_ozaki ? "accuracy-budget selector"
                            : "budget met cheapest by cublasDgemm";
        }
    }

    const double work = 2.0 * (double)M * (double)K * (double)N;

    if (use_ozaki) {
        GPU_LOG("matmul %llux%llu @ %llux%llu -> INT8-Ozaki T=%d (%s, ~%.2fx vs DGEMM)",
                (unsigned long long)M, (unsigned long long)K,
                (unsigned long long)K, (unsigned long long)N, ozT, why, pred_speedup);
        auto t0 = std::chrono::steady_clock::now();
        int rc = cuda_matmul_ozaki_int8_f64(
            (const double*)A->device_ptr, (const double*)B->device_ptr,
            (double*)C->device_ptr, M, K, N, ozT);
        if (rc == 0) {
            cudaStreamSynchronize(g_cuda_stream);
            double ns = std::chrono::duration<double, std::nano>(
                            std::chrono::steady_clock::now() - t0).count();
            cuda_gemm_calibrate(ozT, work, ns);       // self-calibrate this Ozaki-T
            return 0;
        }
        // Any failure / K-guard -> fall through to cublasDgemm below.
        GPU_LOG("matmul %llux%llu @ %llux%llu -> INT8-Ozaki fell back to cublasDgemm",
                (unsigned long long)M, (unsigned long long)K,
                (unsigned long long)K, (unsigned long long)N);
    } else {
        GPU_LOG("matmul %llux%llu @ %llux%llu -> cublasDgemm (%s)",
                (unsigned long long)M, (unsigned long long)K,
                (unsigned long long)K, (unsigned long long)N, why);
    }

    const double alpha = 1.0;
    const double beta = 0.0;

    // cuBLAS uses column-major, so we compute C^T = B * A (in cuBLAS terms)
    // which gives us row-major C = A * B
    auto t0 = std::chrono::steady_clock::now();
    cublasStatus_t status = cublas->dgemm(g_cublas_loader.handle(),
        CUBLAS_OP_N, CUBLAS_OP_N,
        (int)N, (int)M, (int)K,
        &alpha,
        (const double*)B->device_ptr, (int)N,
        (const double*)A->device_ptr, (int)K,
        &beta,
        (double*)C->device_ptr, (int)N);

    cudaError_t sync_err = cudaStreamSynchronize(g_cuda_stream);
    if (status == CUBLAS_STATUS_SUCCESS && sync_err == cudaSuccess) {
        double ns = std::chrono::duration<double, std::nano>(
                        std::chrono::steady_clock::now() - t0).count();
        cuda_gemm_calibrate(0, work, ns);             // self-calibrate DGEMM
        return 0;
    }
    return -1;
}

/** @brief Single-precision matmul via cuBLAS SGEMM, same column/row-major trick as cuda_matmul_f64. */
static int cuda_matmul_f32(EshkolGPUBuffer* A, EshkolGPUBuffer* B, EshkolGPUBuffer* C,
                            uint64_t M, uint64_t K, uint64_t N) {
    std::lock_guard<std::mutex> gemm_lock(g_gpu_init_mutex);
    const auto* cublas = cuda_prepare_cublas_locked();
    if (!cublas) return -1;
    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasStatus_t status = cublas->sgemm(g_cublas_loader.handle(),
        CUBLAS_OP_N, CUBLAS_OP_N,
        (int)N, (int)M, (int)K,
        &alpha,
        (const float*)B->device_ptr, (int)N,
        (const float*)A->device_ptr, (int)K,
        &beta,
        (float*)C->device_ptr, (int)N);

    cudaError_t sync_err = cudaStreamSynchronize(g_cuda_stream);
    return (status == CUBLAS_STATUS_SUCCESS && sync_err == cudaSuccess) ? 0 : -1;
}

// 16-bit cuBLAS GemmEx (tensor cores) — the GPU-LLM fast path.
// Tensor storage is f64 bit patterns even for f16/bf16-dtype tensors, so the
// operands are converted f64 -> 16-bit on the host, GemmEx runs with 16-bit
// operands and 32F accumulate (the standard LLM combo), and the 16-bit result is
// converted back to f64. Each logical dtype runs in its own binary format:
// binary16 and bfloat16 have different exponent ranges (binary16 overflows above
// 65504, bfloat16 shares f32's 8-bit exponent), so a bf16 tensor is never
// computed through the binary16 converter. Mirrors cuda_matmul_f32's
// column-major swap: row-major C = A·B is computed as cuBLAS column-major
// C^T(N×M) = B^T·A^T.
enum class Cuda16Format { Half, BFloat16 };

/** @brief The cuBLAS data type for a 16-bit storage format, or false when this
 *         CUDA toolkit predates it (bfloat16 needs CUDA 11). */
static bool cuda16_data_type(Cuda16Format format, cudaDataType_t* out) {
    if (format == Cuda16Format::Half) { *out = CUDA_R_16F; return true; }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    *out = CUDA_R_16BF;
    return true;
#else
    return false;
#endif
}

/** @brief Round an f64 value to the 16-bit format's bit pattern
 *         (round-to-nearest-even, via the CUDA host conversions). */
static uint16_t cuda16_encode(Cuda16Format format, double value) {
    uint16_t bits = 0;
    if (format == Cuda16Format::Half) {
        const __half h = __float2half(static_cast<float>(value));
        static_assert(sizeof(h) == sizeof(bits), "binary16 is 16 bits");
        std::memcpy(&bits, &h, sizeof(bits));
    } else {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
        const __nv_bfloat16 b = __float2bfloat16(static_cast<float>(value));
        static_assert(sizeof(b) == sizeof(bits), "bfloat16 is 16 bits");
        std::memcpy(&bits, &b, sizeof(bits));
#endif
    }
    return bits;
}

/** @brief Widen a 16-bit bit pattern of the given format to f64 (exact). */
static double cuda16_decode(Cuda16Format format, uint16_t bits) {
    if (format == Cuda16Format::Half) {
        __half h;
        std::memcpy(&h, &bits, sizeof(bits));
        return static_cast<double>(__half2float(h));
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    __nv_bfloat16 b;
    std::memcpy(&b, &bits, sizeof(bits));
    return static_cast<double>(__bfloat162float(b));
#else
    return std::nan("");
#endif
}

// A device whose cuBLAS rejects a 16-bit format (for example bfloat16 GemmEx
// before compute capability 8.0) answers NOT_SUPPORTED or ARCH_MISMATCH. That
// answer is a property of the device, so it is recorded once and later calls go
// straight to the f64 route instead of re-converting operands to be refused.
static std::atomic<bool> g_cuda16_rejected[2] = {{false}, {false}};

static bool cuda16_rejected(Cuda16Format format) {
    return g_cuda16_rejected[format == Cuda16Format::Half ? 0 : 1].load(
        std::memory_order_acquire);
}

static void cuda16_note_status(Cuda16Format format, cublasStatus_t status) {
    if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH) {
        g_cuda16_rejected[format == Cuda16Format::Half ? 0 : 1].store(
            true, std::memory_order_release);
        GPU_LOG("cuBLAS rejected %s GemmEx on this device (status %d); "
                "matmul of that dtype uses the f64 route",
                format == Cuda16Format::Half ? "binary16" : "bfloat16", (int)status);
    }
}

/** @brief Run `batch` independent row-major GEMMs C[b] = A[b]·B[b] with 16-bit
 *         operands and 32F accumulation. batch == 1 uses GemmEx; batch > 1 uses
 *         one GemmStridedBatchedEx launch for all of them (the MoE multi-expert
 *         case). Returns 0 on success; any failure returns -1 so the
 *         caller falls back to the f64 route. */
static int cuda_matmul_16bit_from_f64(const double* a, const double* b, double* c,
                                      int64_t batch, int64_t M, int64_t K, int64_t N,
                                      Cuda16Format format) {
    cudaDataType_t data_type;
    if (!cuda16_data_type(format, &data_type) || cuda16_rejected(format)) return -1;
    std::lock_guard<std::mutex> gemm_lock(g_gpu_init_mutex);
    const auto* cublas = cuda_prepare_cublas_locked();
    if (!cublas) return -1;
    if (!a || !b || !c || batch <= 0 || M <= 0 || K <= 0 || N <= 0) return -1;
    // P1: cuBLAS takes the dims and leading dimensions as int; reject sizes that
    // would truncate on the (int) casts below and change the GEMM shape.
    if (M > 0x7fffffff || K > 0x7fffffff || N > 0x7fffffff || batch > 0x7fffffff) return -1;
    const size_t aN = (size_t)batch * M * K;
    const size_t bN = (size_t)batch * K * N;
    const size_t cN = (size_t)batch * M * N;

    // P1: these host-side buffers can throw std::bad_alloc for large GEMMs.
    // This function is reached across an extern "C" boundary, where an uncaught
    // C++ exception is undefined behavior (std::terminate) instead of the
    // documented "-1 → CPU f64 fallback". Catch and return -1.
    std::vector<uint16_t> hA, hB, hC;
    try {
        hA.resize(aN); hB.resize(bN); hC.resize(cN);
    } catch (...) { return -1; }
    for (size_t i = 0; i < aN; i++) hA[i] = cuda16_encode(format, a[i]);
    for (size_t i = 0; i < bN; i++) hB[i] = cuda16_encode(format, b[i]);

    uint16_t *dA = nullptr, *dB = nullptr, *dC = nullptr;
    int rc = -1;
    do {
        if (cudaMalloc(&dA, aN * sizeof(uint16_t)) != cudaSuccess) break;
        if (cudaMalloc(&dB, bN * sizeof(uint16_t)) != cudaSuccess) break;
        if (cudaMalloc(&dC, cN * sizeof(uint16_t)) != cudaSuccess) break;
        if (cudaMemcpy(dA, hA.data(), aN * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) break;
        if (cudaMemcpy(dB, hB.data(), bN * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) break;

        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st;
        if (batch == 1) {
            st = cublas->gemm_ex(
                g_cublas_loader.handle(), CUBLAS_OP_N, CUBLAS_OP_N,
                (int)N, (int)M, (int)K,
                &alpha,
                dB, data_type, (int)N,
                dA, data_type, (int)K,
                &beta,
                dC, data_type, (int)N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            st = cublas->gemm_strided_batched_ex(
                g_cublas_loader.handle(), CUBLAS_OP_N, CUBLAS_OP_N,
                (int)N, (int)M, (int)K,
                &alpha,
                dB, data_type, (int)N, (long long)(K * N),
                dA, data_type, (int)K, (long long)(M * K),
                &beta,
                dC, data_type, (int)N, (long long)(M * N),
                (int)batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        if (st != CUBLAS_STATUS_SUCCESS) { cuda16_note_status(format, st); break; }
        if (cudaStreamSynchronize(g_cuda_stream) != cudaSuccess) break;
        if (cudaMemcpy(hC.data(), dC, cN * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) break;

        for (size_t i = 0; i < cN; i++) c[i] = cuda16_decode(format, hC[i]);
        rc = 0;
    } while (0);

    if (dA) cudaFree(dA);
    if (dB) cudaFree(dB);
    if (dC) cudaFree(dC);
    return rc;
}

/** @brief The 16-bit storage format a logical tensor dtype computes in on the
 *         tensor-core path, or false for dtypes that take the f64 route.
 *         dtype codes: 2=f16, 3=bf16 (see eshkol_tensor_dtype_t). */
static bool cuda16_format_for_dtype(int32_t dtype, Cuda16Format* out) {
    if (dtype == 2) { *out = Cuda16Format::Half; return true; }
    if (dtype == 3) { *out = Cuda16Format::BFloat16; return true; }
    return false;
}

/** @brief Wrap an existing host pointer for zero-copy GPU access: tries
 *         `cudaHostRegister` (page-locking it in place and mapping a device
 *         pointer to it); if that fails (e.g. the memory isn't
 *         page-alignable, such as stack or arbitrary heap allocations),
 *         falls back to allocating separate unified memory, copying the
 *         data in, and marking it for copy-back to the original pointer on
 *         sync/free. */
static int cuda_wrap_host(void* host_ptr, size_t size_bytes, EshkolGPUBuffer* out) {
    // On devices that access pageable host memory through the host page
    // tables, hand the kernel the host pointer itself: registering (pinning)
    // every operand per call costs far more than the kernel.
    static std::once_flag direct_once;
    static bool direct = false;
    std::call_once(direct_once, [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        direct = cudaDeviceGetAttribute(&v, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) == cudaSuccess && v;
        if (getenv("ESHKOL_CUDA_NO_DIRECT_HOST")) direct = false;
        GPU_LOG("host operands: %s", direct ? "direct (pageable access via host page tables)" : "registered/pinned");
    });
    if (direct) {
        out->host_ptr = host_ptr;
        out->device_ptr = host_ptr;
        out->size_bytes = size_bytes;
        out->mem_type = ESHKOL_MEM_HOST;
        out->backend = ESHKOL_GPU_CUDA;
        out->flags = CUDA_FLAG_WRAPPED_HOST | CUDA_FLAG_HOST_DIRECT;
        out->backend_data = nullptr;
        return 0;
    }
    cudaError_t err = cudaHostRegister(host_ptr, size_bytes, cudaHostRegisterMapped);
    if (err == cudaSuccess) {
        void* device_ptr = nullptr;
        err = cudaHostGetDevicePointer(&device_ptr, host_ptr, 0);
        if (err == cudaSuccess && device_ptr) {
            out->host_ptr = host_ptr;
            out->device_ptr = device_ptr;
            out->size_bytes = size_bytes;
            out->mem_type = ESHKOL_MEM_HOST_PINNED;
            out->backend = ESHKOL_GPU_CUDA;
            out->flags = CUDA_FLAG_WRAPPED_HOST | CUDA_FLAG_HOST_REGISTERED;
            out->backend_data = nullptr;
            return 0;
        }
        cudaHostUnregister(host_ptr);
    }

    // Fallback: allocate managed memory and keep the caller's host pointer
    // for synchronization/copy-back. This path covers stack/unaligned memory
    // and hosts where mapped pinned registration is not available.
    int result = cuda_alloc(size_bytes, ESHKOL_MEM_UNIFIED, out);
    if (result != 0) return result;
    memcpy(out->host_ptr, host_ptr, size_bytes);
    out->flags = CUDA_FLAG_WRAPPED_HOST | CUDA_FLAG_COPY_BACK;
    out->backend_data = host_ptr;

    return 0;
}

#endif // ESHKOL_GPU_CUDA_AVAILABLE

// ============================================================================
// GPU Dispatch Logging
// ============================================================================

// ============================================================================
// Public API Implementation
// ============================================================================

extern "C" {

/** @brief Thread-safe, idempotent GPU init (double-checked locking):
 *         applies an optional `ESHKOL_GPU_THRESHOLD` env override, then
 *         attempts CUDA initialization. Returns 1 if a GPU backend is
 *         active, 0 if only CPU is available (still a "successful" init). */
int eshkol_gpu_init(void) {
    if (g_gpu_initialized.load(std::memory_order_acquire)) {
        return (g_active_backend != ESHKOL_GPU_NONE) ? 1 : 0;
    }

    std::lock_guard<std::mutex> lock(g_gpu_init_mutex);
    // Double-check after acquiring the lock
    if (g_gpu_initialized.load(std::memory_order_relaxed)) {
        return (g_active_backend != ESHKOL_GPU_NONE) ? 1 : 0;
    }

    // Allow override of GPU dispatch threshold via environment variable
    if (const char* env = std::getenv("ESHKOL_GPU_THRESHOLD")) {
        size_t val = static_cast<size_t>(std::atol(env));
        if (val > 0) g_gpu_threshold = val;
    }

    // ESHKOL_GPU_BACKEND=cpu|cuda|vulkan narrows the choice; default is CUDA,
    // then Vulkan (GPU-type devices only) when no CUDA device initialises.
    const EshkolGPURequest req = eshkol_gpu_backend_request();
    (void)req;

#if ESHKOL_GPU_CUDA_AVAILABLE
    const bool try_cuda = req == ESHKOL_GPU_REQUEST_AUTO || req == ESHKOL_GPU_REQUEST_CUDA;
    if (try_cuda && cuda_init() == 0) {
        g_active_backend = ESHKOL_GPU_CUDA;
        g_gpu_initialized.store(true, std::memory_order_release);
        eshkol_info("GPU initialized: NVIDIA CUDA");
        return 1;
    }
#endif

#if defined(ESHKOL_GPU_VULKAN_ENABLED)
    if (req == ESHKOL_GPU_REQUEST_AUTO || req == ESHKOL_GPU_REQUEST_VULKAN) {
        const unsigned flags = (req == ESHKOL_GPU_REQUEST_VULKAN) ? ESHKOL_VK_ALLOW_CPU_DEVICE : 0u;
        if (eshkol_vk_init(flags)) {
            g_active_backend = ESHKOL_GPU_VULKAN;
            g_gpu_initialized.store(true, std::memory_order_release);
            eshkol_info("GPU initialized: Vulkan compute (%s)", eshkol_vk_device_name());
            return 1;
        }
        if (req == ESHKOL_GPU_REQUEST_VULKAN) {
            eshkol_warn("ESHKOL_GPU_BACKEND=vulkan: no usable Vulkan device (%s); using CPU",
                        eshkol_vk_status());
        }
    }
#endif

    g_active_backend = ESHKOL_GPU_NONE;
    g_gpu_initialized.store(true, std::memory_order_release);
    return 0;
}

/** @brief Thread-safe GPU shutdown: tears down the active backend (if CUDA)
 *         and resets init state so a later eshkol_gpu_init() can re-run. */
void eshkol_gpu_shutdown(void) {
    std::lock_guard<std::mutex> lock(g_gpu_init_mutex);

#if ESHKOL_GPU_CUDA_AVAILABLE
    if (g_active_backend == ESHKOL_GPU_CUDA) {
        cuda_shutdown();
    }
#endif
#if defined(ESHKOL_GPU_VULKAN_ENABLED)
    if (g_active_backend == ESHKOL_GPU_VULKAN) {
        eshkol_vk_shutdown();
    }
#endif

    g_active_backend = ESHKOL_GPU_NONE;
    g_gpu_initialized.store(false, std::memory_order_release);
}

/** @brief The currently active GPU backend (ESHKOL_GPU_NONE if not initialized or no GPU found). */
EshkolGPUBackend eshkol_gpu_get_backend(void) {
    return g_active_backend;
}

/** @brief Human-readable name for a GPU backend enum value. */
const char* eshkol_gpu_backend_name(EshkolGPUBackend backend) {
    switch (backend) {
        case ESHKOL_GPU_NONE: return "CPU (no GPU)";
        case ESHKOL_GPU_METAL: return "Apple Metal (not available on Linux)";
        case ESHKOL_GPU_CUDA: return "NVIDIA CUDA";
        case ESHKOL_GPU_WEBGPU: return "WebGPU (not available on CUDA host)";
        case ESHKOL_GPU_VULKAN: return "Vulkan";
    }
    return "Unknown";
}

/** @brief True if `backend` is the currently active backend (this build
 *         supports only a single active backend at a time, so this is
 *         equivalent to `backend == eshkol_gpu_get_backend()`). */
int eshkol_gpu_backend_available(EshkolGPUBackend backend) {
    return (g_active_backend == backend) ? 1 : 0;
}

/** @brief True if the active backend is CUDA (which supports f64 on all modern GPUs). */
int eshkol_gpu_supports_f64(void) {
    // CUDA supports f64 on all modern GPUs; a Vulkan device is only selected
    // when it has shaderFloat64.
    return (g_active_backend == ESHKOL_GPU_CUDA ||
            g_active_backend == ESHKOL_GPU_VULKAN) ? 1 : 0;
}

/** @brief Alias for eshkol_gpu_supports_f64(). */
int eshkol_gpu_has_fp64(void) {
    return eshkol_gpu_supports_f64();
}

/** @brief Allocate a GPU (or, absent a GPU, plain host) buffer of
 *         `size_bytes`, dispatching to cuda_alloc() when CUDA is active or
 *         falling back to malloc() otherwise. */
int eshkol_gpu_alloc(size_t size_bytes, EshkolMemoryType mem_type, EshkolGPUBuffer* out_buffer) {
    if (!out_buffer || size_bytes == 0) return -1;

    memset(out_buffer, 0, sizeof(EshkolGPUBuffer));

#if ESHKOL_GPU_CUDA_AVAILABLE
    if (g_active_backend == ESHKOL_GPU_CUDA) {
        return cuda_alloc(size_bytes, mem_type, out_buffer);
    }
#endif
#if defined(ESHKOL_GPU_VULKAN_ENABLED)
    if (g_active_backend == ESHKOL_GPU_VULKAN) {
        return eshkol_vk_alloc(size_bytes, out_buffer) == ESHKOL_VK_OK ? 0 : -1;
    }
#endif

    // CPU fallback
    out_buffer->host_ptr = malloc(size_bytes);
    if (!out_buffer->host_ptr) return -1;
    out_buffer->device_ptr = out_buffer->host_ptr;
    out_buffer->size_bytes = size_bytes;
    out_buffer->mem_type = ESHKOL_MEM_HOST;
    out_buffer->backend = ESHKOL_GPU_NONE;
    return 0;
}

/** @brief Allocate a GPU buffer with `size_bytes` rounded up to a multiple
 *         of `alignment` (must be a power of two), then delegates to
 *         eshkol_gpu_alloc(). */
int eshkol_gpu_alloc_aligned(size_t size_bytes, size_t alignment,
                              EshkolMemoryType mem_type, EshkolGPUBuffer* out_buffer) {
    size_t aligned_size = (size_bytes + alignment - 1) & ~(alignment - 1);
    return eshkol_gpu_alloc(aligned_size, mem_type, out_buffer);
}

/** @brief Free a GPU (or host) buffer: dispatches to cuda_free() for CUDA
 *         buffers, otherwise frees the host pointer directly unless it was
 *         a non-owning wrap (flag bit 1). Zeroes the descriptor either way. */
void eshkol_gpu_free(EshkolGPUBuffer* buffer) {
    if (!buffer) return;

#if ESHKOL_GPU_CUDA_AVAILABLE
    if (buffer->backend == ESHKOL_GPU_CUDA) {
        cuda_free(buffer);
        memset(buffer, 0, sizeof(EshkolGPUBuffer));
        return;
    }
#endif
#if defined(ESHKOL_GPU_VULKAN_ENABLED)
    if (is_vk(buffer)) {
        eshkol_vk_free(buffer);
        return;
    }
#endif

    if (buffer->host_ptr && !(buffer->flags & 1)) {
        free(buffer->host_ptr);
    }
    memset(buffer, 0, sizeof(EshkolGPUBuffer));
}

/** @brief Wrap an existing host pointer as a GPU-accessible buffer:
 *         dispatches to cuda_wrap_host() for CUDA, or on CPU just wraps the
 *         pointer directly with device_ptr aliasing host_ptr. */
int eshkol_gpu_wrap_host(void* host_ptr, size_t size_bytes, EshkolGPUBuffer* out_buffer) {
    if (!host_ptr || !out_buffer || size_bytes == 0) return -1;

    memset(out_buffer, 0, sizeof(EshkolGPUBuffer));

#if ESHKOL_GPU_CUDA_AVAILABLE
    if (g_active_backend == ESHKOL_GPU_CUDA) {
        return cuda_wrap_host(host_ptr, size_bytes, out_buffer);
    }
#endif
#if defined(ESHKOL_GPU_VULKAN_ENABLED)
    if (g_active_backend == ESHKOL_GPU_VULKAN) {
        return eshkol_vk_wrap_host(host_ptr, size_bytes, out_buffer) == ESHKOL_VK_OK ? 0 : -1;
    }
#endif

    // CPU: just use the pointer directly
    out_buffer->host_ptr = host_ptr;
    out_buffer->device_ptr = host_ptr;
    out_buffer->size_bytes = size_bytes;
    out_buffer->mem_type = ESHKOL_MEM_HOST;
    out_buffer->backend = ESHKOL_GPU_NONE;
    out_buffer->flags = 1;
    return 0;
}

/** @brief Synchronize a buffer's host/device data per `direction`;
 *         dispatches to cuda_sync() for CUDA buffers, no-op otherwise. */
int eshkol_gpu_sync(EshkolGPUBuffer* buffer, EshkolSyncDirection direction) {
    if (!buffer) return -1;

#if ESHKOL_GPU_CUDA_AVAILABLE
    if (buffer->backend == ESHKOL_GPU_CUDA) {
        return cuda_sync(buffer, direction);
    }
#endif
#if defined(ESHKOL_GPU_VULKAN_ENABLED)
    if (is_vk(buffer)) {
        return eshkol_vk_sync(buffer, direction) == ESHKOL_VK_OK ? 0 : -1;
    }
#endif

    return 0;
}

/** @brief Async sync variant: `stream` is currently unused (all ops share
 *         the global CUDA stream), so this just delegates to eshkol_gpu_sync(). */
int eshkol_gpu_sync_async(EshkolGPUBuffer* buffer, EshkolSyncDirection direction, void* stream) {
    (void)stream;
    return eshkol_gpu_sync(buffer, direction);
}

/** @brief Block until all outstanding work on the shared CUDA stream
 *         completes (no-op if CUDA isn't the active backend). `buffer` is
 *         unused — this waits on the global stream, not per-buffer. */
void eshkol_gpu_wait(EshkolGPUBuffer* buffer) {
    (void)buffer;
#if ESHKOL_GPU_CUDA_AVAILABLE
    if (g_active_backend == ESHKOL_GPU_CUDA && g_cuda_stream) {
        cudaStreamSynchronize(g_cuda_stream);
    }
#endif
}

/** @brief Double-precision matmul: dispatches to cuda_matmul_f64() on CUDA
 *         (cuBLAS DGEMM), else falls back to the CPU BLAS/SIMD
 *         eshkol_matmul_f64(). Logs the chosen path when GPU_LOG is verbose. */
int eshkol_gpu_matmul_f64(EshkolGPUBuffer* A, EshkolGPUBuffer* B, EshkolGPUBuffer* C,
                           uint64_t M, uint64_t K, uint64_t N) {
    if (!A || !B || !C) return -1;

#if ESHKOL_GPU_CUDA_AVAILABLE
    if (g_active_backend == ESHKOL_GPU_CUDA) {
        // cuda_matmul_f64 logs the concrete kernel it selects (DGEMM / Ozaki-T).
        return cuda_matmul_f64(A, B, C, M, K, N);
    }
#endif
#if defined(ESHKOL_GPU_VULKAN_ENABLED)
    if (is_vk(A) && is_vk(B) && is_vk(C) &&
        eshkol_vk_matmul_f64(A, B, C, M, K, N) == ESHKOL_VK_OK) {
        GPU_LOG("matmul %llux%llu @ %llux%llu -> Vulkan",
                (unsigned long long)M, (unsigned long long)K,
                (unsigned long long)K, (unsigned long long)N);
        return 0;
    }
#endif

    GPU_LOG("matmul %llux%llu @ %llux%llu -> CPU",
            (unsigned long long)M, (unsigned long long)K,
            (unsigned long long)K, (unsigned long long)N);
    // CPU fallback
    extern void eshkol_matmul_f64(const double*, const double*, double*, uint64_t, uint64_t, uint64_t);
    eshkol_matmul_f64((const double*)A->host_ptr, (const double*)B->host_ptr,
                      (double*)C->host_ptr, M, K, N);
    return 0;
}

/** @brief Single-precision matmul: dispatches to cuda_matmul_f32() on CUDA
 *         (cuBLAS SGEMM), else falls back to a naive CPU scalar triple loop. */
int eshkol_gpu_matmul_f32(EshkolGPUBuffer* A, EshkolGPUBuffer* B, EshkolGPUBuffer* C,
                           uint64_t M, uint64_t K, uint64_t N) {
    if (!A || !B || !C) return -1;

#if ESHKOL_GPU_CUDA_AVAILABLE
    if (g_active_backend == ESHKOL_GPU_CUDA) {
        return cuda_matmul_f32(A, B, C, M, K, N);
    }
#endif
#if defined(ESHKOL_GPU_VULKAN_ENABLED)
    if (is_vk(A) && is_vk(B) && is_vk(C) &&
        eshkol_vk_matmul_f32(A, B, C, M, K, N) == ESHKOL_VK_OK) {
        return 0;
    }
#endif

    // CPU fallback: f32 scalar matmul
    {
        const float* a = (const float*)A->host_ptr;
        const float* b = (const float*)B->host_ptr;
        float* c = (float*)C->host_ptr;
        if (!a || !b || !c) return -1;

        for (uint64_t i = 0; i < M; i++) {
            for (uint64_t j = 0; j < N; j++) {
                float sum = 0.0f;
                for (uint64_t k = 0; k < K; k++) {
                    sum += a[i * K + k] * b[k * N + j];
                }
                c[i * N + j] = sum;
            }
        }
        return 0;
    }
}

/** @brief Set the minimum-element GPU dispatch threshold. */
void eshkol_gpu_set_threshold(size_t threshold) {
    g_gpu_threshold = threshold;
}

/** @brief Get the current GPU dispatch element-count threshold. */
size_t eshkol_gpu_get_threshold(void) {
    return g_gpu_threshold;
}

/** @brief True if a GPU backend is active and `num_elements` meets the dispatch threshold. */
int eshkol_gpu_should_use(size_t num_elements) {
    return (g_active_backend != ESHKOL_GPU_NONE && num_elements >= g_gpu_threshold) ? 1 : 0;
}

/** @brief Runtime matmul entry point used by generated code: lazily
 *         initializes the GPU on first call, routes f16/bf16-dtype operands
 *         through the tensor-core GemmEx fast path regardless of size
 *         (bypassing the element threshold), and otherwise wraps the host
 *         buffers and dispatches through eshkol_gpu_matmul_f64() when the
 *         threshold is met, falling back to CPU BLAS/SIMD f64 matmul on any
 *         failure or when GPU isn't warranted. */
void eshkol_matmul_dispatch(const double* A, const double* B, double* C,
                             uint64_t M, uint64_t K, uint64_t N, int32_t dtype) {
    size_t num_elements = M * N;

    // Lazy GPU init: the (matmul ...) codegen path reaches this dispatcher
    // directly, but unlike the BLAS dispatcher (eshkol_matmul_f64) it never
    // primed the backend. Without this, g_active_backend stays ESHKOL_GPU_NONE
    // forever and both the f16/bf16 tensor-core fast path and the f64 GPU path
    // are unreachable from the language. eshkol_gpu_init() is idempotent
    // (double-checked lock), so this is a one-time cost on the first matmul.
    if (g_active_backend == ESHKOL_GPU_NONE) {
        eshkol_gpu_init();
    }

    // GPU-LLM fast path (ESH-0021): f16/bf16-dtype operands go through cuBLAS
    // GemmEx in their own 16-bit format (32F accumulate, tensor cores).
    // Tensor-core GEMM wins even at modest sizes, so this bypasses the f64
    // element threshold.
    Cuda16Format format;
    if (g_active_backend == ESHKOL_GPU_CUDA && cuda16_format_for_dtype(dtype, &format)) {
        if (cuda_matmul_16bit_from_f64(A, B, C, 1, (int64_t)M, (int64_t)K, (int64_t)N,
                                       format) == 0) {
            return;
        }
        // GemmEx failed or the device rejects the format — fall through to the
        // f64 path below.
    }

    if (eshkol_gpu_should_use(num_elements)) {
        EshkolGPUBuffer buf_a{};
        EshkolGPUBuffer buf_b{};
        EshkolGPUBuffer buf_c{};
        const int wrapped_a = (eshkol_gpu_wrap_host((void*)A, M * K * sizeof(double), &buf_a) == 0);
        const int wrapped_b = (eshkol_gpu_wrap_host((void*)B, K * N * sizeof(double), &buf_b) == 0);
        const int wrapped_c = (eshkol_gpu_wrap_host((void*)C, M * N * sizeof(double), &buf_c) == 0);

        if (wrapped_a) buf_a.flags &= ~CUDA_FLAG_COPY_BACK;
        if (wrapped_b) buf_b.flags &= ~CUDA_FLAG_COPY_BACK;

        if (wrapped_a && wrapped_b && wrapped_c) {
            if (eshkol_gpu_matmul_f64(&buf_a, &buf_b, &buf_c, M, K, N) == 0 &&
                eshkol_gpu_sync(&buf_c, ESHKOL_SYNC_DEVICE_TO_HOST) == 0) {
                eshkol_gpu_free(&buf_a);
                eshkol_gpu_free(&buf_b);
                eshkol_gpu_free(&buf_c);
                return;
            }
        }

        if (wrapped_a) eshkol_gpu_free(&buf_a);
        if (wrapped_b) eshkol_gpu_free(&buf_b);
        if (wrapped_c) eshkol_gpu_free(&buf_c);
    }

    extern void eshkol_matmul_f64(const double*, const double*, double*, uint64_t, uint64_t, uint64_t);
    eshkol_matmul_f64(A, B, C, M, K, N);
}

extern "C" void eshkol_batch_matmul_f64(const double*, const double*, double*,
                                        int64_t, int64_t, int64_t, int64_t);

// Batched matmul dispatch (ESH-0024). f16/bf16 + CUDA → strided GemmEx (one
// launch for all `batch` GEMMs); else the CPU batched f64 path. dtype codes:
// 2=f16, 3=bf16.
void eshkol_batch_matmul_dispatch(const double* a, const double* b, double* c,
                                  int64_t batch, int64_t M, int64_t K, int64_t N,
                                  int32_t dtype) {
    Cuda16Format format;
    if (g_active_backend == ESHKOL_GPU_CUDA && cuda16_format_for_dtype(dtype, &format)) {
        if (cuda_matmul_16bit_from_f64(a, b, c, batch, M, K, N, format) == 0) {
            return;
        }
        // GemmStridedBatched failed or the device rejects the format — fall
        // through to the f64 path.
    }
    eshkol_batch_matmul_f64(a, b, c, batch, M, K, N);
}

/** @brief Elementwise unary/binary op: launches the CUDA elementwise kernel
 *         when both operand buffers have device pointers, falling back to a
 *         CPU scalar loop over `n` elements if the kernel launch fails or
 *         no GPU is active. */
int eshkol_gpu_elementwise_f64(EshkolGPUBuffer* a, EshkolGPUBuffer* b,
                                EshkolGPUBuffer* out, uint64_t n,
                                EshkolElementwiseOp op) {
    if (!a || !out || n == 0) return -1;

#if ESHKOL_GPU_CUDA_AVAILABLE
    if (g_active_backend == ESHKOL_GPU_CUDA && a->device_ptr && out->device_ptr) {
        const double* dp_b = (b && b->device_ptr) ? static_cast<const double*>(b->device_ptr) : nullptr;
        GPU_LOG("elementwise op=%d n=%llu → CUDA kernel", (int)op, (unsigned long long)n);
        int result = cuda_launch_elementwise_f64(
            static_cast<const double*>(a->device_ptr), dp_b,
            static_cast<double*>(out->device_ptr), static_cast<int64_t>(n),
            static_cast<int>(op), static_cast<void*>(g_cuda_stream));
        if (result == 0) return 0;
    }
#endif
#if defined(ESHKOL_GPU_VULKAN_ENABLED)
    if (is_vk(a) && is_vk(out) && (!b || is_vk(b)) &&
        eshkol_vk_elementwise_f64(a, b, out, n, op) == ESHKOL_VK_OK) {
        GPU_LOG("elementwise op=%d n=%llu → Vulkan", (int)op, (unsigned long long)n);
        return 0;
    }
#endif

    GPU_LOG("elementwise op=%d n=%llu → CPU", (int)op, (unsigned long long)n);
    // CPU fallback
    const double* ap = static_cast<const double*>(a->host_ptr);
    const double* bp = (b && b->host_ptr) ? static_cast<const double*>(b->host_ptr) : nullptr;
    double* cp = static_cast<double*>(out->host_ptr);
    if (!ap || !cp) return -1;
    for (uint64_t i = 0; i < n; i++) {
        switch (op) {
            case ESHKOL_ELEMWISE_ADD: cp[i] = ap[i] + (bp ? bp[i] : 0); break;
            case ESHKOL_ELEMWISE_SUB: cp[i] = ap[i] - (bp ? bp[i] : 0); break;
            case ESHKOL_ELEMWISE_MUL: cp[i] = ap[i] * (bp ? bp[i] : 1); break;
            case ESHKOL_ELEMWISE_DIV: cp[i] = ap[i] / (bp ? bp[i] : 1); break;
            case ESHKOL_ELEMWISE_NEG: cp[i] = -ap[i]; break;
            case ESHKOL_ELEMWISE_ABS: cp[i] = ap[i] < 0 ? -ap[i] : ap[i]; break;
            case ESHKOL_ELEMWISE_EXP: cp[i] = exp(ap[i]); break;
            case ESHKOL_ELEMWISE_LOG: cp[i] = log(ap[i]); break;
            case ESHKOL_ELEMWISE_SIN: cp[i] = sin(ap[i]); break;
            case ESHKOL_ELEMWISE_COS: cp[i] = cos(ap[i]); break;
            case ESHKOL_ELEMWISE_TANH: cp[i] = tanh(ap[i]); break;
            case ESHKOL_ELEMWISE_RELU: cp[i] = ap[i] > 0 ? ap[i] : 0; break;
            case ESHKOL_ELEMWISE_SIGMOID: cp[i] = 1.0 / (1.0 + exp(-ap[i])); break;
            case ESHKOL_ELEMWISE_SQRT: cp[i] = sqrt(ap[i]); break;
            case ESHKOL_ELEMWISE_RECIPROCAL: cp[i] = 1.0 / ap[i]; break;
        }
    }
    return 0;
}

/** @brief Full reduction to a scalar: launches the CUDA reduce kernel when
 *         device pointers are available, falling back to a CPU scalar loop
 *         (sum/mean/prod/min/max) if the kernel launch fails or no GPU is active. */
int eshkol_gpu_reduce_f64(EshkolGPUBuffer* in, EshkolGPUBuffer* out,
                           uint64_t n, EshkolReduceOp op) {
    if (!in || !out || n == 0) return -1;

#if ESHKOL_GPU_CUDA_AVAILABLE
    if (g_active_backend == ESHKOL_GPU_CUDA && in->device_ptr && out->device_ptr) {
        int result = cuda_launch_reduce_f64(
            static_cast<const double*>(in->device_ptr),
            static_cast<double*>(out->device_ptr),
            static_cast<int64_t>(n), static_cast<int>(op),
            static_cast<void*>(g_cuda_stream));
        if (result == 0) {
            GPU_LOG("reduce op=%d n=%llu → CUDA kernel", (int)op, (unsigned long long)n);
            return 0;
        }
    }
#endif
#if defined(ESHKOL_GPU_VULKAN_ENABLED)
    if (is_vk(in) && is_vk(out) && eshkol_vk_reduce_f64(in, out, n, op) == ESHKOL_VK_OK) {
        GPU_LOG("reduce op=%d n=%llu → Vulkan", (int)op, (unsigned long long)n);
        return 0;
    }
#endif

    GPU_LOG("reduce op=%d n=%llu → CPU", (int)op, (unsigned long long)n);
    // CPU fallback
    const double* inp = static_cast<const double*>(in->host_ptr);
    double* outp = static_cast<double*>(out->host_ptr);
    if (!inp || !outp) return -1;
    double result;
    switch (op) {
        case ESHKOL_REDUCE_SUM: case ESHKOL_REDUCE_MEAN: result = 0.0; break;
        case ESHKOL_REDUCE_PROD: result = 1.0; break;
        case ESHKOL_REDUCE_MIN: result = INFINITY; break;
        case ESHKOL_REDUCE_MAX: result = -INFINITY; break;
    }
    for (uint64_t i = 0; i < n; i++) {
        switch (op) {
            case ESHKOL_REDUCE_SUM: case ESHKOL_REDUCE_MEAN: result += inp[i]; break;
            case ESHKOL_REDUCE_PROD: result *= inp[i]; break;
            case ESHKOL_REDUCE_MIN: result = (inp[i] < result) ? inp[i] : result; break;
            case ESHKOL_REDUCE_MAX: result = (inp[i] > result) ? inp[i] : result; break;
        }
    }
    if (op == ESHKOL_REDUCE_MEAN) result /= (double)n;
    outp[0] = result;
    return 0;
}

/** @brief Axis reduction: launches the CUDA axis-reduce kernel when device
 *         pointers are available, falling back to a CPU implementation
 *         (computing inner/outer strides around `axis`) if the kernel
 *         launch fails or no GPU is active. */
int eshkol_gpu_reduce_axis_f64(EshkolGPUBuffer* in, EshkolGPUBuffer* out,
                                uint64_t rank, const uint64_t* shape,
                                uint64_t axis, EshkolReduceOp op) {
    if (!in || !out || !shape || rank == 0 || axis >= rank) return -1;

    uint64_t axis_len = shape[axis];
    uint64_t total_in = 1;
    for (uint64_t i = 0; i < rank; i++) total_in *= shape[i];
    uint64_t out_total = total_in / axis_len;

#if ESHKOL_GPU_CUDA_AVAILABLE
    if (g_active_backend == ESHKOL_GPU_CUDA && in->device_ptr && out->device_ptr) {
        int result = cuda_launch_reduce_axis_f64(
            static_cast<const double*>(in->device_ptr),
            static_cast<double*>(out->device_ptr),
            rank, shape, axis, static_cast<int>(op), out_total,
            static_cast<void*>(g_cuda_stream));
        if (result == 0) {
            GPU_LOG("reduce_axis op=%d axis=%llu rank=%llu → CUDA kernel", (int)op, (unsigned long long)axis, (unsigned long long)rank);
            return 0;
        }
    }
#endif

    GPU_LOG("reduce_axis op=%d axis=%llu rank=%llu → CPU", (int)op, (unsigned long long)axis, (unsigned long long)rank);
    // CPU fallback
    const double* inp = static_cast<const double*>(in->host_ptr);
    double* outp = static_cast<double*>(out->host_ptr);
    if (!inp || !outp) return -1;

    uint64_t inner_stride = 1;
    for (uint64_t i = axis + 1; i < rank; i++) inner_stride *= shape[i];
    uint64_t outer_stride = axis_len * inner_stride;

    for (uint64_t out_idx = 0; out_idx < out_total; out_idx++) {
        uint64_t outer = out_idx / inner_stride;
        uint64_t inner = out_idx % inner_stride;
        double acc;
        switch (op) {
            case ESHKOL_REDUCE_SUM: case ESHKOL_REDUCE_MEAN: acc = 0.0; break;
            case ESHKOL_REDUCE_PROD: acc = 1.0; break;
            case ESHKOL_REDUCE_MIN: acc = INFINITY; break;
            case ESHKOL_REDUCE_MAX: acc = -INFINITY; break;
        }
        for (uint64_t k = 0; k < axis_len; k++) {
            uint64_t src_idx = outer * outer_stride + k * inner_stride + inner;
            double val = inp[src_idx];
            switch (op) {
                case ESHKOL_REDUCE_SUM: case ESHKOL_REDUCE_MEAN: acc += val; break;
                case ESHKOL_REDUCE_PROD: acc *= val; break;
                case ESHKOL_REDUCE_MIN: acc = (val < acc) ? val : acc; break;
                case ESHKOL_REDUCE_MAX: acc = (val > acc) ? val : acc; break;
            }
        }
        if (op == ESHKOL_REDUCE_MEAN) acc /= (double)axis_len;
        outp[out_idx] = acc;
    }
    return 0;
}

/** @brief 2-D transpose: launches the CUDA transpose kernel when device
 *         pointers are available, falling back to a CPU nested loop if the
 *         kernel launch fails or no GPU is active. */
int eshkol_gpu_transpose_f64(EshkolGPUBuffer* in, EshkolGPUBuffer* out,
                              uint64_t rows, uint64_t cols) {
    if (!in || !out || rows == 0 || cols == 0) return -1;

#if ESHKOL_GPU_CUDA_AVAILABLE
    if (g_active_backend == ESHKOL_GPU_CUDA && in->device_ptr && out->device_ptr) {
        int result = cuda_launch_transpose_f64(
            static_cast<const double*>(in->device_ptr),
            static_cast<double*>(out->device_ptr),
            rows, cols, static_cast<void*>(g_cuda_stream));
        if (result == 0) {
            GPU_LOG("transpose %llux%llu → CUDA kernel", (unsigned long long)rows, (unsigned long long)cols);
            return 0;
        }
    }
#endif

    GPU_LOG("transpose %llux%llu → CPU", (unsigned long long)rows, (unsigned long long)cols);
    // CPU fallback
    const double* inp = static_cast<const double*>(in->host_ptr);
    double* outp = static_cast<double*>(out->host_ptr);
    if (!inp || !outp) return -1;
    for (uint64_t i = 0; i < rows; i++) {
        for (uint64_t j = 0; j < cols; j++) {
            outp[j * rows + i] = inp[i * cols + j];
        }
    }
    return 0;
}

/** @brief Numerically-stable softmax over `num_slices` slices of length
 *         `slice_len`: launches the CUDA softmax kernel when device
 *         pointers are available, falling back to a CPU implementation
 *         (max-subtraction then normalized exp) if the kernel launch fails
 *         or no GPU is active. */
int eshkol_gpu_softmax_f64(EshkolGPUBuffer* in, EshkolGPUBuffer* out,
                            uint64_t num_slices, uint64_t slice_len) {
    if (!in || !out || num_slices == 0 || slice_len == 0) return -1;

#if ESHKOL_GPU_CUDA_AVAILABLE
    if (g_active_backend == ESHKOL_GPU_CUDA && in->device_ptr && out->device_ptr) {
        int result = cuda_launch_softmax_f64(
            static_cast<const double*>(in->device_ptr),
            static_cast<double*>(out->device_ptr),
            num_slices, slice_len, static_cast<void*>(g_cuda_stream));
        if (result == 0) return 0;
    }
#endif

    // CPU fallback
    const double* inp = static_cast<const double*>(in->host_ptr);
    double* outp = static_cast<double*>(out->host_ptr);
    if (!inp || !outp) return -1;
    for (uint64_t s = 0; s < num_slices; s++) {
        uint64_t base = s * slice_len;
        double max_val = inp[base];
        for (uint64_t k = 1; k < slice_len; k++)
            if (inp[base + k] > max_val) max_val = inp[base + k];
        double sum_exp = 0.0;
        for (uint64_t k = 0; k < slice_len; k++) {
            outp[base + k] = std::exp(inp[base + k] - max_val);
            sum_exp += outp[base + k];
        }
        if (sum_exp == 0.0) sum_exp = 1.0;
        for (uint64_t k = 0; k < slice_len; k++)
            outp[base + k] /= sum_exp;
    }
    return 0;
}

/** @brief Layer-normalize over `num_slices` slices of length `slice_len`:
 *         launches the CUDA normalize kernel when device pointers are
 *         available, falling back to a CPU implementation (mean/variance
 *         then scale+shift) if the kernel launch fails or no GPU is active. */
int eshkol_gpu_normalize_f64(EshkolGPUBuffer* in, EshkolGPUBuffer* out,
                              uint64_t num_slices, uint64_t slice_len,
                              double gamma, double beta, double epsilon) {
    if (!in || !out || num_slices == 0 || slice_len == 0) return -1;

#if ESHKOL_GPU_CUDA_AVAILABLE
    if (g_active_backend == ESHKOL_GPU_CUDA && in->device_ptr && out->device_ptr) {
        int result = cuda_launch_normalize_f64(
            static_cast<const double*>(in->device_ptr),
            static_cast<double*>(out->device_ptr),
            num_slices, slice_len, gamma, beta, epsilon,
            static_cast<void*>(g_cuda_stream));
        if (result == 0) return 0;
    }
#endif

    // CPU fallback
    const double* inp = static_cast<const double*>(in->host_ptr);
    double* outp = static_cast<double*>(out->host_ptr);
    if (!inp || !outp) return -1;
    for (uint64_t s = 0; s < num_slices; s++) {
        uint64_t base = s * slice_len;
        double sum = 0.0;
        for (uint64_t k = 0; k < slice_len; k++) sum += inp[base + k];
        double mean = sum / static_cast<double>(slice_len);
        double var_sum = 0.0;
        for (uint64_t k = 0; k < slice_len; k++) {
            double diff = inp[base + k] - mean;
            var_sum += diff * diff;
        }
        double inv_std = 1.0 / std::sqrt(var_sum / static_cast<double>(slice_len) + epsilon);
        for (uint64_t k = 0; k < slice_len; k++)
            outp[base + k] = gamma * (inp[base + k] - mean) * inv_std + beta;
    }
    return 0;
}

// ===== Backward Pass GPU — CUDA kernel dispatch =====

// Forward declarations of CUDA kernel launchers (in gpu_cuda_kernels.cu)
/** Launch the CUDA conv2D input-gradient kernel; computes grad_input from
 *  grad_out and the kernel weights. */
extern int cuda_conv2d_backward_input_f64(
    const double*, const double*, double*,
    int, int, int, int, int, int, int, int, int, int, int, cudaStream_t);
/** Launch the CUDA conv2D kernel-gradient kernel; computes grad_kernel from
 *  grad_out and the saved input. */
extern int cuda_conv2d_backward_kernel_f64(
    const double*, const double*, double*,
    int, int, int, int, int, int, int, int, int, int, int, cudaStream_t);
/** Launch the CUDA batch-normalization backward kernel; computes
 *  grad_input/grad_gamma/grad_beta from the saved forward statistics. */
extern int cuda_batchnorm_backward_f64(
    const double*, const double*, const double*, const double*, const double*,
    double*, double*, double*, int, int, cudaStream_t);
/** Launch the CUDA layer-normalization backward kernel; computes grad_input
 *  from the saved forward statistics. */
extern int cuda_layernorm_backward_f64(
    const double*, const double*, const double*, const double*, const double*,
    double*, int, int, cudaStream_t);

/** @brief Conv2D input-gradient backward pass on CUDA (dispatches to
 *         cuda_conv2d_backward_input_f64() in gpu_cuda_kernels.cu). Requires
 *         CUDA to be the active backend and all buffers to have device
 *         pointers; returns -1 otherwise (no CPU fallback here). */
int eshkol_gpu_conv2d_backward_input_f64(
    EshkolGPUBuffer* grad_out, EshkolGPUBuffer* kernel_weights,
    EshkolGPUBuffer* grad_input,
    uint64_t in_h, uint64_t in_w, uint64_t k_h, uint64_t k_w,
    uint64_t out_h, uint64_t out_w,
    uint64_t stride_h, uint64_t stride_w,
    uint64_t channels_in, uint64_t channels_out, uint64_t batch_size) {
    if (g_active_backend != ESHKOL_GPU_CUDA) return -1;
    if (!grad_out || !kernel_weights || !grad_input ||  // P1: guard null buffers/device ptrs
        !grad_out->device_ptr || !kernel_weights->device_ptr || !grad_input->device_ptr) return -1;
    return cuda_conv2d_backward_input_f64(
        (const double*)grad_out->device_ptr,
        (const double*)kernel_weights->device_ptr,
        (double*)grad_input->device_ptr,
        (int)in_h, (int)in_w, (int)k_h, (int)k_w,
        (int)out_h, (int)out_w, (int)stride_h, (int)stride_w,
        (int)channels_in, (int)channels_out, (int)batch_size,
        g_cuda_stream);
}

/** @brief Conv2D kernel-gradient backward pass on CUDA (dispatches to
 *         cuda_conv2d_backward_kernel_f64()). Requires CUDA active and all
 *         buffers device-resident; returns -1 otherwise. */
int eshkol_gpu_conv2d_backward_kernel_f64(
    EshkolGPUBuffer* grad_out, EshkolGPUBuffer* saved_input,
    EshkolGPUBuffer* grad_kernel,
    uint64_t in_h, uint64_t in_w, uint64_t k_h, uint64_t k_w,
    uint64_t out_h, uint64_t out_w,
    uint64_t stride_h, uint64_t stride_w,
    uint64_t channels_in, uint64_t channels_out, uint64_t batch_size) {
    if (g_active_backend != ESHKOL_GPU_CUDA) return -1;
    if (!grad_out || !saved_input || !grad_kernel ||  // P1: guard null buffers/device ptrs
        !grad_out->device_ptr || !saved_input->device_ptr || !grad_kernel->device_ptr) return -1;
    return cuda_conv2d_backward_kernel_f64(
        (const double*)grad_out->device_ptr,
        (const double*)saved_input->device_ptr,
        (double*)grad_kernel->device_ptr,
        (int)in_h, (int)in_w, (int)k_h, (int)k_w,
        (int)out_h, (int)out_w, (int)stride_h, (int)stride_w,
        (int)channels_in, (int)channels_out, (int)batch_size,
        g_cuda_stream);
}

/** @brief Batch-normalization backward pass on CUDA (dispatches to
 *         cuda_batchnorm_backward_f64()), producing grad_input, grad_gamma,
 *         and grad_beta. Requires CUDA active and all buffers
 *         device-resident; returns -1 otherwise. */
int eshkol_gpu_batchnorm_backward_f64(
    EshkolGPUBuffer* grad_out,
    EshkolGPUBuffer* saved_input, EshkolGPUBuffer* saved_mean,
    EshkolGPUBuffer* saved_inv_std, EshkolGPUBuffer* saved_gamma,
    EshkolGPUBuffer* grad_input, EshkolGPUBuffer* grad_gamma,
    EshkolGPUBuffer* grad_beta,
    uint64_t batch_size, uint64_t feature_size) {
    if (g_active_backend != ESHKOL_GPU_CUDA) return -1;
    if (!grad_out || !saved_input || !saved_mean || !saved_inv_std || !saved_gamma ||
        !grad_input || !grad_gamma || !grad_beta ||  // P1: guard null buffers/device ptrs
        !grad_out->device_ptr || !saved_input->device_ptr || !saved_mean->device_ptr ||
        !saved_inv_std->device_ptr || !saved_gamma->device_ptr || !grad_input->device_ptr ||
        !grad_gamma->device_ptr || !grad_beta->device_ptr) return -1;
    return cuda_batchnorm_backward_f64(
        (const double*)grad_out->device_ptr,
        (const double*)saved_input->device_ptr,
        (const double*)saved_mean->device_ptr,
        (const double*)saved_inv_std->device_ptr,
        (const double*)saved_gamma->device_ptr,
        (double*)grad_input->device_ptr,
        (double*)grad_gamma->device_ptr,
        (double*)grad_beta->device_ptr,
        (int)batch_size, (int)feature_size,
        g_cuda_stream);
}

/** @brief Layer-normalization backward pass on CUDA (dispatches to
 *         cuda_layernorm_backward_f64()), producing grad_input. Requires
 *         CUDA active and all buffers device-resident; returns -1 otherwise. */
int eshkol_gpu_layernorm_backward_f64(
    EshkolGPUBuffer* grad_out,
    EshkolGPUBuffer* saved_input, EshkolGPUBuffer* saved_mean,
    EshkolGPUBuffer* saved_inv_std, EshkolGPUBuffer* saved_gamma,
    EshkolGPUBuffer* grad_input,
    uint64_t num_samples, uint64_t feature_size) {
    if (g_active_backend != ESHKOL_GPU_CUDA) return -1;
    if (!grad_out || !saved_input || !saved_mean || !saved_inv_std || !saved_gamma ||
        !grad_input ||  // P1: guard null buffers/device ptrs
        !grad_out->device_ptr || !saved_input->device_ptr || !saved_mean->device_ptr ||
        !saved_inv_std->device_ptr || !saved_gamma->device_ptr || !grad_input->device_ptr) return -1;
    return cuda_layernorm_backward_f64(
        (const double*)grad_out->device_ptr,
        (const double*)saved_input->device_ptr,
        (const double*)saved_mean->device_ptr,
        (const double*)saved_inv_std->device_ptr,
        (const double*)saved_gamma->device_ptr,
        (double*)grad_input->device_ptr,
        (int)num_samples, (int)feature_size,
        g_cuda_stream);
}

} // extern "C"
