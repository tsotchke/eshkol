/**
 * @file training_checkpoint_test.cpp
 * @brief S9: checkpoint authority, preemption survival, and corrupt-checkpoint
 *         refusal for the mixed-curvature training step.
 *
 * Four rows, each FAIL-then-PASS where the brief asks for it:
 *
 *   1. round_trip_parity   -- save a mid-training state, load it into a FRESH
 *      process-local struct, and require every parameter/moment/step/seed
 *      byte-identical (memcmp, not a tolerance).
 *   2. trajectory_parity   -- K steps, checkpoint, K more steps vs. an
 *      uninterrupted 2K-step run from the same seed: the two loss sequences
 *      from the checkpoint onward must be bit-identical.
 *   3. kill_and_resume     -- fork/exec the REAL training_checkpoint_driver
 *      binary, SIGKILL it mid-run (a real OS process kill, not a simulated
 *      one), relaunch it against the same checkpoint directory, and diff its
 *      continuation against an uninterrupted reference run of the driver.
 *   4. corrupt_refusal     -- flip a byte in the newest checkpoint's payload
 *      and require both eshkol_training_checkpoint_is_valid() and a driver
 *      relaunch to refuse it and fall back to the previous checkpoint.
 *
 * Prints one `SUMMARY: rows_passed=N rows_failed=M` line the gate script
 * (scripts/run_xla_gate.sh stage_production) parses, matching the pattern
 * every other XLA-program stage test already uses.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include "eshkol/ml/training_checkpoint.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sstream>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>
#include <signal.h>

namespace {

int g_rows_passed = 0;
int g_rows_failed = 0;

void report(const char* name, bool ok, const std::string& detail) {
    std::printf("%-24s %-4s  %s\n", name, ok ? "PASS" : "FAIL", detail.c_str());
    if (ok) g_rows_passed++; else g_rows_failed++;
}

struct Model {
    EshkolMixedCurvatureShape shape{};
    std::vector<double> w, p_hyp, p_sph, p_euc;
    std::vector<double> m_w, v_w, m_hyp, v_hyp, m_sph, v_sph, m_euc, v_euc;
    std::vector<double> scratch;
    EshkolMixedCurvatureParams params{};
    EshkolMixedCurvatureMoments moments{};

    void allocate(EshkolMixedCurvatureShape s) {
        shape = s;
        size_t we = static_cast<size_t>(eshkol_mixed_curvature_w_elements(s));
        size_t pe = static_cast<size_t>(eshkol_mixed_curvature_p_elements(s));
        w.assign(we, 0.0); m_w.assign(we, 0.0); v_w.assign(we, 0.0);
        p_hyp.assign(pe, 0.0); p_sph.assign(pe, 0.0); p_euc.assign(pe, 0.0);
        m_hyp.assign(pe, 0.0); v_hyp.assign(pe, 0.0);
        m_sph.assign(pe, 0.0); v_sph.assign(pe, 0.0);
        m_euc.assign(pe, 0.0); v_euc.assign(pe, 0.0);
        scratch.assign(static_cast<size_t>(eshkol_mixed_curvature_scratch_elements(s)), 0.0);
        rebind();
    }
    void rebind() {
        params.w = w.data(); params.p_hyp = p_hyp.data();
        params.p_sph = p_sph.data(); params.p_euc = p_euc.data();
        moments.m_w = m_w.data(); moments.v_w = v_w.data();
        moments.m_hyp = m_hyp.data(); moments.v_hyp = v_hyp.data();
        moments.m_sph = m_sph.data(); moments.v_sph = v_sph.data();
        moments.m_euc = m_euc.data(); moments.v_euc = v_euc.data();
    }
    bool bit_equal(const Model& other) const {
        return w == other.w && p_hyp == other.p_hyp && p_sph == other.p_sph && p_euc == other.p_euc &&
              m_w == other.m_w && v_w == other.v_w && m_hyp == other.m_hyp && v_hyp == other.v_hyp &&
              m_sph == other.m_sph && v_sph == other.v_sph && m_euc == other.m_euc && v_euc == other.v_euc &&
              moments.step == other.moments.step;
    }
};

const EshkolMixedCurvatureShape kShape{8, 4, 3};

void run_steps(Model& m, const EshkolMixedCurvatureHyper& hyper, const double* batch,
              const double* targets, int64_t count, std::vector<double>* losses) {
    for (int64_t i = 0; i < count; ++i) {
        double loss = 0.0;
        bool ok = eshkol_mixed_curvature_train_step(m.shape, &hyper, &m.params, &m.moments, batch, targets,
                                                     m.scratch.data(), &loss, nullptr);
        if (!ok) { losses->push_back(-1.0); return; }
        if (losses) losses->push_back(loss);
    }
}

/** Test 1 + 2: round-trip byte parity and trajectory parity. */
void test_round_trip_and_trajectory(const std::string& dir) {
    EshkolMixedCurvatureHyper hyper;
    eshkol_mixed_curvature_default_hyper(&hyper);
    // Non-default values expose loaders that silently restore defaults.
    hyper.alpha = 0.3; hyper.lr = 0.017; hyper.beta1 = 0.8; hyper.beta2 = 0.97;
    hyper.adam_eps = 2e-7; hyper.guard_eps = 3e-5;
    hyper.w_hyp = 0.7; hyper.w_sph = 1.3; hyper.w_euc = 0.4;
    const uint64_t seed = 0xC0FFEEu;

    Model a;
    a.allocate(kShape);
    std::vector<double> batch(static_cast<size_t>(eshkol_mixed_curvature_x_elements(kShape)));
    std::vector<double> targets(static_cast<size_t>(eshkol_mixed_curvature_t_elements(kShape)));
    eshkol_mixed_curvature_init(kShape, &hyper, seed, &a.params, &a.moments, batch.data(), targets.data());

    std::vector<double> losses_first_5;
    run_steps(a, hyper, batch.data(), targets.data(), 5, &losses_first_5);

    std::string ckpt_path = dir + "/round_trip.eskm";
    EshkolTrainingCheckpointMeta meta{kShape, hyper, seed, ESHKOL_TRAINING_DTYPE_F32};
    bool saved = eshkol_training_checkpoint_save(ckpt_path.c_str(), &meta, &a.params, &a.moments);

    Model loaded;
    loaded.allocate(kShape);
    EshkolTrainingCheckpointMeta loaded_meta{};
    bool restored = saved && eshkol_training_checkpoint_load(ckpt_path.c_str(), &kShape, &loaded_meta,
                                                              &loaded.params, &loaded.moments);
    bool byte_exact = restored && a.bit_equal(loaded) && loaded_meta.seed == seed &&
                      loaded_meta.hyper.curvature == hyper.curvature;
    report("round_trip_parity", byte_exact,
          saved ? (restored ? "checkpoint restored byte-identical (params, moments, step, seed, curvature)"
                             : "load failed or content differed after save")
                : "save failed");

    // Trajectory: continue `a` (post-checkpoint, in-process) for 5 more steps,
    // and separately continue `loaded` (post-restore) for 5 more steps; then
    // compare BOTH against a fresh uninterrupted 10-step run from the same seed.
    std::vector<double> losses_continued_inplace, losses_continued_restored;
    run_steps(a, hyper, batch.data(), targets.data(), 5, &losses_continued_inplace);
    run_steps(loaded, loaded_meta.hyper, batch.data(), targets.data(), 5, &losses_continued_restored);

    Model uninterrupted;
    uninterrupted.allocate(kShape);
    std::vector<double> batch2(batch.size()), targets2(targets.size());
    eshkol_mixed_curvature_init(kShape, &hyper, seed, &uninterrupted.params, &uninterrupted.moments,
                                batch2.data(), targets2.data());
    std::vector<double> losses_uninterrupted;
    run_steps(uninterrupted, hyper, batch2.data(), targets2.data(), 10, &losses_uninterrupted);

    bool traj_ok = (losses_uninterrupted.size() == 10) && (losses_continued_restored.size() == 5);
    for (size_t i = 0; i < 5 && traj_ok; ++i) {
        if (losses_continued_restored[i] != losses_uninterrupted[5 + i]) traj_ok = false;
        if (losses_continued_inplace[i] != losses_uninterrupted[5 + i]) traj_ok = false;
    }
    std::ostringstream detail;
    detail << "K=5 pre + K=5 post-restore vs K=10 uninterrupted, bit-identical from the restore point ("
          << (traj_ok ? "matched" : "DIVERGED") << ")";
    report("trajectory_parity", traj_ok, detail.str());
}

/** Runs the training_checkpoint_driver binary and returns its pid (does not wait). */
pid_t spawn_driver(const std::string& driver_path, const std::string& ckpt_dir, int64_t total_steps,
                   int64_t checkpoint_every, uint64_t seed, const std::string& out_path, bool pause_after_checkpoint = false) {
    pid_t pid = fork();
    if (pid == 0) {
        FILE* out = std::freopen(out_path.c_str(), "w", stdout);
        (void)out;
        std::freopen((out_path + ".err").c_str(), "w", stderr);
        execl(driver_path.c_str(), driver_path.c_str(), ckpt_dir.c_str(),
              std::to_string(total_steps).c_str(), std::to_string(checkpoint_every).c_str(),
              std::to_string(seed).c_str(), pause_after_checkpoint ? "--pause-after-checkpoint" : nullptr, (char*)nullptr);
        _exit(127);
    }
    return pid;
}

std::string read_file(const std::string& path) {
    std::ifstream f(path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/** Test 3: real SIGKILL mid-run, then relaunch and diff against a reference. */
void test_kill_and_resume(const std::string& driver_path, const std::string& scratch_dir) {
    if (driver_path.empty()) {
        report("kill_and_resume", false, "training_checkpoint_driver binary not found next to this test");
        return;
    }
    const uint64_t seed = 13579u;
    const int64_t total = 20;
    const int64_t checkpoint_step = 5;

    // Per-run directories prevent stale checkpoints from satisfying the barrier.
    const std::string suffix = std::to_string(getpid());
    std::string ref_dir = scratch_dir + "/kr_ref_" + suffix;
    std::string kill_dir = scratch_dir + "/kr_kill_" + suffix;
    (void)!system(("mkdir -p '" + ref_dir + "' '" + kill_dir + "'").c_str());

    pid_t ref_pid = spawn_driver(driver_path, ref_dir, total, 1, seed, scratch_dir + "/kr_ref.out");
    int ref_status = 0;
    waitpid(ref_pid, &ref_status, 0);
    bool reference_ok = WIFEXITED(ref_status) && WEXITSTATUS(ref_status) == 0;

    pid_t kill_pid = spawn_driver(driver_path, kill_dir, total, checkpoint_step, seed,
                                  scratch_dir + "/kr_kill1.out", true);
    // Bound synchronization to ten seconds, rather than racing a long training
    // loop against an arbitrary wall-clock sleep. SIGSTOP is after save returns.
    int barrier_status = 0;
    bool stopped = false;
    for (int attempt = 0; attempt < 1000; ++attempt) {
        pid_t result = waitpid(kill_pid, &barrier_status, WNOHANG | WUNTRACED);
        if (result == kill_pid) { stopped = WIFSTOPPED(barrier_status); break; }
        if (result < 0) break;
        usleep(10000);
    }
    const std::string saved_path = kill_dir + "/ckpt.5.eskm";
    bool published = stopped && eshkol_training_checkpoint_is_valid(saved_path.c_str(), &kShape);
    int killed = kill_pid > 0 && kill(kill_pid, SIGKILL) == 0;
    int kill_status = 0;
    if (kill_pid > 0) waitpid(kill_pid, &kill_status, 0);
    bool was_killed = killed && WIFSIGNALED(kill_status) && WTERMSIG(kill_status) == SIGKILL;

    pid_t resume_pid = spawn_driver(driver_path, kill_dir, total, 1, seed, scratch_dir + "/kr_kill2.out");
    int resume_status = 0;
    waitpid(resume_pid, &resume_status, 0);
    bool resume_ok = WIFEXITED(resume_status) && WEXITSTATUS(resume_status) == 0;
    const auto resume_log = read_file(scratch_dir + "/kr_kill2.out.err");
    bool identified = resume_log.find("RESUMED from " + saved_path + " at step 5\n") != std::string::npos;

    std::istringstream reference(read_file(scratch_dir + "/kr_ref.out"));
    std::string line, expected_tail;
    int reference_rows = 0;
    while (std::getline(reference, line)) {
        if (++reference_rows > checkpoint_step) expected_tail += line + "\n";
    }
    bool trajectory_equal = reference_rows == total && !expected_tail.empty() &&
                           read_file(scratch_dir + "/kr_kill2.out") == expected_tail;
    // Every resumed step's complete parameter/moment/metadata payload must
    // equal the uninterrupted run, not only a converged endpoint loss.
    bool states_equal = true;
    for (int64_t step = checkpoint_step + 1; step <= total; ++step) {
        const std::string name = "/ckpt." + std::to_string(step) + ".eskm";
        const auto expected = read_file(ref_dir + name);
        if (expected.empty() || expected != read_file(kill_dir + name)) states_equal = false;
    }
    bool ok = reference_ok && published && was_killed && resume_ok && identified &&
              trajectory_equal && states_equal;
    std::ostringstream detail;
    detail << "published=" << published << " SIGKILL=" << was_killed << " identified_resume=" << identified
           << " losses_equal=" << trajectory_equal << " all_15_states_equal=" << states_equal;
    report("kill_and_resume", ok, detail.str());
}

/** Test 4: corrupt the newest checkpoint and require refusal + fallback. */
void test_corrupt_refusal(const std::string& driver_path, const std::string& scratch_dir) {
    if (driver_path.empty()) {
        report("corrupt_refusal", false, "training_checkpoint_driver binary not found next to this test");
        return;
    }
    std::string dir = scratch_dir + "/corrupt";
    (void)!system(("mkdir -p '" + dir + "'").c_str());

    pid_t p1 = spawn_driver(driver_path, dir, 10, 5, 24601u, scratch_dir + "/corrupt1.out");
    int s1 = 0;
    waitpid(p1, &s1, 0);

    std::string newest = dir + "/ckpt.10.eskm";
    bool valid_before = eshkol_training_checkpoint_is_valid(newest.c_str(), &kShape);

    {
        std::fstream f(newest, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(40);
        char byte = 0;
        f.read(&byte, 1);
        f.seekp(40);
        byte ^= static_cast<char>(0xFF);
        f.write(&byte, 1);
    }
    bool valid_after = eshkol_training_checkpoint_is_valid(newest.c_str(), &kShape);

    // Relaunch: the driver must REFUSE ckpt.10 and fall back to ckpt.5, then
    // continue and finish -- proven by stderr naming the refusal and exit 0.
    std::string err_path = scratch_dir + "/corrupt2.err";
    pid_t p2 = fork();
    if (p2 == 0) {
        std::freopen((scratch_dir + "/corrupt2.out").c_str(), "w", stdout);
        std::freopen(err_path.c_str(), "w", stderr);
        execl(driver_path.c_str(), driver_path.c_str(), dir.c_str(), "10", "5", "24601", (char*)nullptr);
        _exit(127);
    }
    int s2 = 0;
    waitpid(p2, &s2, 0);
    bool relaunch_ok = WIFEXITED(s2) && WEXITSTATUS(s2) == 0;
    std::string err_text = read_file(err_path);
    bool named_refusal = err_text.find("REFUSED corrupt/invalid checkpoint") != std::string::npos &&
                         err_text.find("ckpt.10.eskm") != std::string::npos;
    bool fell_back_to_5 = err_text.find("RESUMED from") != std::string::npos &&
                          err_text.find("ckpt.5.eskm") != std::string::npos;

    bool ok = valid_before && !valid_after && relaunch_ok && named_refusal && fell_back_to_5;
    std::ostringstream detail;
    detail << "valid_before=" << valid_before << " valid_after_corruption=" << valid_after
          << " relaunch_exit_0=" << relaunch_ok << " named_the_refused_file=" << named_refusal
          << " fell_back_to_previous=" << fell_back_to_5;
    report("corrupt_refusal", ok, detail.str());
}

void test_manifest_authority(const std::string& dir) {
    const std::string path = dir + "/round_trip.eskm";
    const std::string original = read_file(path + ".manifest");
    auto replace = [&](const std::string& from, const std::string& to) {
        auto changed = original;
        const auto at = changed.find(from);
        if (at != std::string::npos) changed.replace(at, from.size(), to);
        return changed;
    };
    const std::vector<std::string> invalid = {
        replace("manifest v2", "manifest v99"),
        replace("manifest v2", "manifest v1"),
        replace("shape_n=8", "shape_n=8junk"),
        replace("shape_n=8", "shape_n=9223372036854775808"),
        replace("dtype_policy=f32", "dtype_policy=unknown"),
        replace("dtype_policy=f32", "dtype_policy=bf16-mixed"),
        replace("shape_c=3", "shape_n=8"),
        replace("seed=", "unknown="),
        original + "step=5\n",
        original + "unknown=1\n",
        replace("curvature=1", "curvature=1junk")
    };
    int refused = 0;
    for (const auto& text : invalid) {
        { std::ofstream f(path + ".manifest", std::ios::binary); f << text; }
        Model dest; dest.allocate(kShape);
        dest.w[0] = 42; dest.moments.step = 123;
        Model before = dest;
        EshkolTrainingCheckpointMeta meta{}; meta.seed = 987;
        if (!eshkol_training_checkpoint_is_valid(path.c_str(), &kShape) &&
            !eshkol_training_checkpoint_load(path.c_str(), &kShape, &meta, &dest.params, &dest.moments) &&
            dest.bit_equal(before) && meta.seed == 987) ++refused;
    }
    { std::ofstream f(path + ".manifest", std::ios::binary); f << original; }
    report("manifest_authority", refused == static_cast<int>(invalid.size()) &&
           eshkol_training_checkpoint_is_valid(path.c_str(), &kShape),
           std::to_string(refused) + "/" + std::to_string(invalid.size()) +
           " malformed or mismatched manifests refused without output mutation; original accepted");
}

} // namespace

int main(int argc, char** argv) {
    // Line-buffer stdout regardless of whether it is a tty: this binary
    // fork()s (spawn_driver) with buffered output already pending, and an
    // fdopen'd child that later closes/reopens its own stdout would
    // otherwise flush THIS process's still-buffered lines a second time
    // into the shared inherited descriptor.
    std::setvbuf(stdout, nullptr, _IOLBF, 0);

    std::string scratch_dir = (argc > 1) ? argv[1] : ".";
    std::string driver_path = (argc > 2) ? argv[2] : "";

    (void)!system(("mkdir -p '" + scratch_dir + "'").c_str());

    test_round_trip_and_trajectory(scratch_dir);
    test_manifest_authority(scratch_dir);
    if (driver_path != "--authority-only") {
        test_kill_and_resume(driver_path, scratch_dir);
        test_corrupt_refusal(driver_path, scratch_dir);
    }

    std::printf("SUMMARY: rows_passed=%d rows_failed=%d\n", g_rows_passed, g_rows_failed);
    std::printf("TRAINING CHECKPOINT: %s\n", g_rows_failed == 0 ? "PASS" : "FAIL");
    return g_rows_failed == 0 ? 0 : 1;
}
