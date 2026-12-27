#include "eshkol/ml/training_checkpoint.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
constexpr EshkolMixedCurvatureShape kShape{8, 4, 3};
struct Model {
    std::array<std::vector<double>, 12> buffers;
    EshkolMixedCurvatureParams params{};
    EshkolMixedCurvatureMoments moments{};
    void allocate(EshkolMixedCurvatureShape shape) {
        for (size_t i = 0; i < buffers.size(); ++i)
            buffers[i].assign(i == 0 || i == 4 || i == 5 ? shape.d * shape.d : shape.c * shape.d, 0);
        rebind();
    }
    void rebind() {
        params = {buffers[0].data(), buffers[1].data(), buffers[2].data(), buffers[3].data()};
        moments.m_w = buffers[4].data(); moments.v_w = buffers[5].data();
        moments.m_hyp = buffers[6].data(); moments.v_hyp = buffers[7].data();
        moments.m_sph = buffers[8].data(); moments.v_sph = buffers[9].data();
        moments.m_euc = buffers[10].data(); moments.v_euc = buffers[11].data();
    }
    bool bit_equal(const Model& other) const {
        for (size_t i = 0; i < buffers.size(); ++i)
            if (std::memcmp(buffers[i].data(), other.buffers[i].data(), buffers[i].size() * sizeof(double))) return false;
        return moments.step == other.moments.step;
    }
};
std::string read_file(const std::string& path) {
    std::ifstream in(path);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string path = std::string(argv[1]) + "/refusal.eskm";
    Model source;
    source.allocate(kShape);
    source.buffers[0].assign(source.buffers[0].size(), 7.0);
    source.rebind();
    source.moments.step = 5;
    EshkolMixedCurvatureHyper hyper;
    eshkol_mixed_curvature_default_hyper(&hyper);
    EshkolTrainingCheckpointMeta meta{kShape, hyper, 42, ESHKOL_TRAINING_DTYPE_F32};
    if (!eshkol_training_checkpoint_save(path.c_str(), &meta, &source.params, &source.moments)) return 2;
    const std::string original = read_file(path + ".manifest");
    bool passed = true;
    for (const std::string key : {"step=5", "seed=42", "curvature=1"}) {
        std::string text = original;
        const auto pos = text.find(key + "\n");
        if (pos == std::string::npos) return 2;
        text.replace(pos, key.size(), key.substr(0, key.find('=') + 1) + "999");
        { std::ofstream out(path + ".manifest"); out << text; }
        Model target;
        target.allocate(kShape);
        Model before = target;
        before.rebind();
        EshkolTrainingCheckpointMeta result = meta;
        const bool valid = eshkol_training_checkpoint_is_valid(path.c_str(), &kShape);
        const bool loaded = eshkol_training_checkpoint_load(path.c_str(), &kShape, &result,
                                                           &target.params, &target.moments);
        const bool ok = !valid && !loaded && target.bit_equal(before) &&
                        std::memcmp(&result, &meta, sizeof(meta)) == 0;
        std::printf("%s: %s\n", key.c_str(), ok ? "PASS" : "FAIL");
        passed = passed && ok;
    }
    { std::ofstream out(path + ".manifest"); out << original; }
    Model target;
    target.allocate(kShape);
    Model before = target;
    before.rebind();
    target.moments.v_euc = nullptr;
    const bool refused = !eshkol_training_checkpoint_load(path.c_str(), &kShape, nullptr,
                                                          &target.params, &target.moments) &&
                         target.bit_equal(before);
    std::printf("null destination: %s\n", refused ? "PASS" : "FAIL");
    target.rebind();
    const bool restored = eshkol_training_checkpoint_is_valid(path.c_str(), &kShape) &&
                          eshkol_training_checkpoint_load(path.c_str(), &kShape, nullptr,
                                                          &target.params, &target.moments) &&
                          target.bit_equal(source);
    std::printf("valid restore: %s\n", restored ? "PASS" : "FAIL");
    passed = passed && refused && restored;
    return passed ? 0 : 1;
}
