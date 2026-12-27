#include <eshkol/backend/xla/shape_specialization_cache.h>

#include <cstdio>

using namespace eshkol::xla;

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

static ShapeSpecializationKey make_key(const char* region,
                                       DeviceDType dt,
                                       std::vector<int64_t> dims) {
    ShapeSpecializationKey k;
    k.region_id = region;
    k.inputs.push_back(TensorShapeSig{dt, std::move(dims)});
    return k;
}

int main() {
    ShapeSpecializationCache cache(/*max_entries=*/2, /*max_pad_overhead_ratio=*/0.25);

    auto k1 = make_key("r0", DeviceDType::F32, {16, 64});
    auto k2 = make_key("r0", DeviceDType::BF16, {16, 64});
    auto k3 = make_key("r0", DeviceDType::F32, {32, 64});

    check("miss-initial", cache.lookup(k1) == nullptr);
    cache.insert(k1, CompiledRegionEntry{101, "fp1", 120});
    cache.insert(k2, CompiledRegionEntry{102, "fp2", 140});

    /* Touch k1 so k2 becomes LRU */
    const auto* hit1 = cache.lookup(k1);
    check("hit-k1", hit1 != nullptr && hit1->executable_id == 101);

    /* Insert k3 -> evicts k2 (LRU), preserves k1 */
    cache.insert(k3, CompiledRegionEntry{103, "fp3", 160});
    check("k2-evicted", cache.lookup(k2) == nullptr);
    check("k1-retained", cache.lookup(k1) != nullptr);
    check("k3-present", cache.lookup(k3) != nullptr);

    auto st = cache.stats();
    check("stats-bounded", st.size == 2 && st.capacity == 2 && st.evictions == 1 && st.hits == 3);

    /* Bounded dynamism: batch=14 -> bucket=16 (overhead 14.3% <= 25%) pads */
    auto k_pad = make_key("r1", DeviceDType::F32, {14, 64});
    auto dec_pad = cache.decide_policy(k_pad);
    check("pad-when-cheap", dec_pad.kind == ShapePolicyKind::PadToBucket &&
                            dec_pad.effective_key.inputs[0].dims[0] == 16);

    /* batch=9 -> bucket=16 (overhead 77.8% > 25%) refuses padding, specializes exact */
    auto k_exact = make_key("r1", DeviceDType::F32, {9, 64});
    auto dec_exact = cache.decide_policy(k_exact);
    check("exact-when-padding-expensive",
          dec_exact.kind == ShapePolicyKind::ExactSpecialize &&
          dec_exact.effective_key.inputs[0].dims[0] == 9);

    std::printf("PASS: shape_specialization_cache_test (passed=%d failed=%d)\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
