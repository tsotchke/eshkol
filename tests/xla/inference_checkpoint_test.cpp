// Checkpoint-derived forward inference. Device rows require actual PJRT.
// Copyright (C) tsotchke
// SPDX-License-Identifier: MIT
#include "eshkol/backend/xla/training_step_lowering.h"
#include "eshkol/ml/training_checkpoint.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
using namespace eshkol::xla;

struct Model {
    std::vector<double> state, scratch;
    EshkolMixedCurvatureParams p{};
    EshkolMixedCurvatureMoments m{};
    explicit Model(EshkolMixedCurvatureShape s) {
        const size_t w = s.d * s.d, psize = s.c * s.d;
        state.resize(3*w + 9*psize);
        double* at = state.data();
        auto take = [&](size_t n) { auto* begin = at; at += n; return begin; };
        p = {take(w), take(psize), take(psize), take(psize)};
        m = {take(w), take(w), take(psize), take(psize), take(psize), take(psize), take(psize), take(psize), 0};
        scratch.resize(eshkol_mixed_curvature_scratch_elements(s));
    }
};

bool close_logits(const std::vector<double>& actual, const std::vector<double>& expected, double tol) {
    if (actual.size() != expected.size()) return false;
    for (size_t i = 0; i < actual.size(); ++i)
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
            std::abs(actual[i]-expected[i]) > tol*std::max(1.0, std::abs(expected[i]))) return false;
    return true;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".scratch/inference-checkpoint";
    const bool host_only = argc > 2 && std::strcmp(argv[2], "--host-only") == 0;
    std::filesystem::create_directories(dir);
    DeviceExecutor* exec = nullptr;
    std::string error;
#ifndef ESHKOL_INFERENCE_HOST_ONLY
    if (!host_only) {
        exec = registerStableHLODeviceExecutor();
        if (!exec || !exec->available(&error)) {
            std::printf("INFERENCE DEVICE: UNMEASURED (%s)\n", error.c_str()); return 77;
        }
    }
#else
    if (!host_only) { std::puts("INFERENCE DEVICE: UNMEASURED (host-only build)"); return 77; }
#endif
    int host_rows = 0, device_rows = 0, structural_rows = 0;
    for (const auto s : {EshkolMixedCurvatureShape{8,4,3}, EshkolMixedCurvatureShape{12,8,4}}) {
        for (double curvature : {0.5, 1.5}) {
            EshkolMixedCurvatureHyper h; eshkol_mixed_curvature_default_hyper(&h);
            h.curvature = curvature; h.alpha = 0.3; h.lr = 0.017; h.w_hyp = 0.7; h.w_euc = 0.4;
            Model original(s), restored(s);
            std::vector<double> batch(s.n*s.d), targets(s.n*s.c), reference(s.n*s.c), loaded(reference.size());
            eshkol_mixed_curvature_init(s, &h, 456, &original.p, &original.m, batch.data(), targets.data());
            for (int step = 0; step < 3; ++step) {
                double loss;
                if (!eshkol_mixed_curvature_train_step(s, &h, &original.p, &original.m, batch.data(),
                    targets.data(), original.scratch.data(), &loss, nullptr)) return 1;
            }
            const auto path = dir + "/model.eskm";
            EshkolTrainingCheckpointMeta meta{s,h,456,ESHKOL_TRAINING_DTYPE_F32}, restored_meta{};
            if (!eshkol_training_checkpoint_save(path.c_str(), &meta, &original.p, &original.m) ||
                !eshkol_training_checkpoint_load(path.c_str(), &s, &restored_meta, &restored.p, &restored.m)) return 1;
            const auto before = restored.state;
            if (!eshkol_mixed_curvature_logits(s, &h, &original.p, batch.data(), original.scratch.data(), reference.data()) ||
                !eshkol_mixed_curvature_logits(s, &restored_meta.hyper, &restored.p, batch.data(), restored.scratch.data(), loaded.data()) ||
                !close_logits(loaded, reference, 0) || restored.state != before || restored.m.step != 3) return 1;
            // Independent reduction checks logits against the existing host loss path.
            double actual_loss = 0, expected_loss = 0;
            if (!eshkol_mixed_curvature_loss(s, &h, &restored.p, batch.data(), targets.data(), restored.scratch.data(), &expected_loss)) return 1;
            for (int64_t row = 0; row < s.n; ++row) {
                double mx = *std::max_element(loaded.begin()+row*s.c, loaded.begin()+(row+1)*s.c);
                double sum = 0, dot = 0;
                for (int64_t c = 0; c < s.c; ++c) { sum += std::exp(loaded[row*s.c+c]-mx); dot += loaded[row*s.c+c]*targets[row*s.c+c]; }
                actual_loss += (mx+std::log(sum)-dot)/s.n;
            }
            if (std::abs(actual_loss-expected_loss) > 1e-12) return 1;
            loaded[0] += 1;
            if (close_logits(loaded, reference, 1e-4)) return 1;
            ++host_rows;
            if (inferenceInputShapes(s).size() != 11 || inferenceCacheKey(s,ElementType::F32) == trainingStepCacheKey(s,ElementType::F32)) return 1;
            std::string module;
            const auto elem = exec && exec->dtypeName() == "f64" ? ElementType::F64 : ElementType::F32;
            if (buildInferenceModule(s, elem, &module, &error)) {
                // A single projection is the forward matmul; backward would add more.
                const auto dot = module.find("stablehlo.dot_general");
                if (dot == std::string::npos || module.find("stablehlo.dot_general", dot+1) != std::string::npos ||
                    module.find("stablehlo.power") != std::string::npos || module.find("%arg11") != std::string::npos) return 1;
                ++structural_rows;
            } else if (exec) { std::fprintf(stderr,"%s\n",error.c_str()); return 1; }
            if (!exec) continue;
            const double tol = elem == ElementType::F64 ? 1e-10 : 1e-4;
            if (!runInference(exec,s,restored_meta.hyper,&restored.p,batch.data(),loaded.data(),&error) || !close_logits(loaded,reference,tol)) return 1;
            auto first = exec->stats();
            // Change a runtime operand on the cache-hit call: detects frozen weights.
            restored_meta.hyper.w_euc += 0.5;
            eshkol_mixed_curvature_logits(s,&restored_meta.hyper,&restored.p,batch.data(),restored.scratch.data(),reference.data());
            if (!runInference(exec,s,restored_meta.hyper,&restored.p,batch.data(),loaded.data(),&error) || !close_logits(loaded,reference,tol)) return 1;
            auto second = exec->stats();
            if (second.compiled != first.compiled || second.cache_hits != first.cache_hits+1 ||
                second.executed != first.executed+1 || restored.state != before || restored.m.step != 3) return 1;
            loaded[0] += 1;
            if (close_logits(loaded,reference,tol)) return 1;
            ++device_rows;
        }
    }
    std::printf("INFERENCE: host_rows=%d structural_rows=%d device_rows=%d\n",host_rows,structural_rows,device_rows);
    if (host_only) { std::puts("HOST CHECKS: PASS; device parity UNMEASURED"); return host_rows == 4 ? 0 : 1; }
    return host_rows == 4 && structural_rows == 4 && device_rows == 4 ? 0 : 1;
}
