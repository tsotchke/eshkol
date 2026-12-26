#include <eshkol/ml/sharded_checkpoint.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static void sgd_step(double* w, size_t n, double lr) {
    /* Deterministic quadratic objective L(w) = 0.5 * sum_i (w_i - target_i)^2 */
    for (size_t i = 0; i < n; ++i) {
        double target = 0.25 * static_cast<double>(i + 1);
        double grad = w[i] - target;
        w[i] -= lr * grad;
    }
}

int main() {
    const char* ckpt_path = "/tmp/eshkol_s9_sharded_ckpt.esck";
    const char* manifest_path = "/tmp/eshkol_s9_sharded_ckpt.esck.manifest";
    std::remove(ckpt_path);
    std::remove(manifest_path);

    constexpr size_t N = 16;
    constexpr double LR = 0.1;

    /* 1. Uninterrupted 10-step reference run */
    std::vector<double> ref(N);
    for (size_t i = 0; i < N; ++i) ref[i] = static_cast<double>(i) * 0.5 - 1.0;
    for (int step = 0; step < 10; ++step) sgd_step(ref.data(), N, LR);

    /* 2. Multi-device sharded (2 shards of 8) 5-step run -> save -> wipe -> restore -> 5-step resume */
    std::vector<double> w(N);
    for (size_t i = 0; i < N; ++i) w[i] = static_cast<double>(i) * 0.5 - 1.0;
    for (int step = 0; step < 5; ++step) sgd_step(w.data(), N, LR);

    eshkol_shard_view_t save_shards[2] = {
        {w.data(), 8},
        {w.data() + 8, 8},
    };
    if (!eshkol_sharded_checkpoint_save(ckpt_path, 5, ESHKOL_SHARD_CONTIGUOUS, save_shards, 2)) {
        std::fprintf(stderr, "FAIL: contiguous 2-shard save failed\n");
        return 1;
    }

    /* Simulate preemption wipe + resharding restore onto 4 devices (4 shards of 4) */
    std::vector<double> resumed(N, -999.0);
    eshkol_shard_mut_view_t load_shards[4] = {
        {resumed.data(), 4},
        {resumed.data() + 4, 4},
        {resumed.data() + 8, 4},
        {resumed.data() + 12, 4},
    };
    eshkol_sharded_ckpt_meta_t meta{};
    if (!eshkol_sharded_checkpoint_load(ckpt_path, ESHKOL_SHARD_CONTIGUOUS, load_shards, 4, &meta)) {
        std::fprintf(stderr, "FAIL: 4-shard resharding restore failed\n");
        return 1;
    }
    if (meta.step != 5 || meta.num_shards_saved != 2 || meta.total_elements != N) {
        std::fprintf(stderr, "FAIL: restored metadata mismatch\n");
        return 1;
    }
    for (int step = 5; step < 10; ++step) sgd_step(resumed.data(), N, LR);

    /* Assert exact bit-identical parity between uninterrupted 10-step and 5+5 resumed run */
    if (std::memcmp(ref.data(), resumed.data(), N * sizeof(double)) != 0) {
        std::fprintf(stderr, "FAIL: resumed 5+5 run diverged from uninterrupted 10-step run\n");
        return 1;
    }

    /* 3. Replicated save/load + negative control for divergent replicas */
    std::vector<double> rep_a = ref;
    std::vector<double> rep_b = ref;
    eshkol_shard_view_t rep_ok[2] = {{rep_a.data(), N}, {rep_b.data(), N}};
    if (!eshkol_sharded_checkpoint_save(ckpt_path, 10, ESHKOL_SHARD_REPLICATED, rep_ok, 2)) {
        std::fprintf(stderr, "FAIL: replicated save failed\n");
        return 1;
    }
    rep_b[3] += 1e-6; /* Introduce silent replica drift */
    eshkol_shard_view_t rep_bad[2] = {{rep_a.data(), N}, {rep_b.data(), N}};
    if (eshkol_sharded_checkpoint_save(ckpt_path, 10, ESHKOL_SHARD_REPLICATED, rep_bad, 2)) {
        std::fprintf(stderr, "FAIL: divergent replicas were not refused\n");
        return 1;
    }

    /* 4. Negative control: torn manifest (deleted) must fail restore closed */
    std::remove(manifest_path);
    std::vector<double> out_a(N, 0.0), out_b(N, 0.0);
    eshkol_shard_mut_view_t rep_load[2] = {{out_a.data(), N}, {out_b.data(), N}};
    if (eshkol_sharded_checkpoint_load(ckpt_path, ESHKOL_SHARD_REPLICATED, rep_load, 2, nullptr)) {
        std::fprintf(stderr, "FAIL: torn manifest was not refused on restore\n");
        return 1;
    }

    std::remove(ckpt_path);
    std::remove(manifest_path);
    std::printf("PASS: sharded_checkpoint_test (rows_passed=4 rows_failed=0)\n");
    return 0;
}
