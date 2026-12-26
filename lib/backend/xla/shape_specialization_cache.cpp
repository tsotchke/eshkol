#include <eshkol/backend/xla/shape_specialization_cache.h>

#include <algorithm>
#include <functional>

namespace eshkol::xla {

namespace {

void hash_combine(size_t& seed, size_t val) noexcept {
    seed ^= val + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

int64_t next_power_of_two_bucket(int64_t dim) noexcept {
    if (dim <= 1) return dim;
    int64_t b = 1;
    while (b < dim && b < (1LL << 30)) {
        b <<= 1;
    }
    return b;
}

} // namespace

int64_t TensorShapeSig::num_elements() const noexcept {
    int64_t n = 1;
    for (int64_t d : dims) {
        if (d <= 0) return 0;
        n *= d;
    }
    return n;
}

size_t ShapeSpecializationKeyHash::operator()(const ShapeSpecializationKey& k) const noexcept {
    size_t h = std::hash<std::string>{}(k.region_id);
    hash_combine(h, k.inputs.size());
    for (const auto& t : k.inputs) {
        hash_combine(h, static_cast<size_t>(t.dtype));
        hash_combine(h, t.dims.size());
        for (int64_t d : t.dims) {
            hash_combine(h, std::hash<int64_t>{}(d));
        }
    }
    return h;
}

ShapeSpecializationCache::ShapeSpecializationCache(size_t max_entries,
                                                   double max_pad_overhead_ratio)
    : max_entries_(std::max<size_t>(1, max_entries)),
      max_pad_overhead_ratio_(std::clamp(max_pad_overhead_ratio, 0.0, 1.0)) {}

const CompiledRegionEntry* ShapeSpecializationCache::lookup(
    const ShapeSpecializationKey& key) {
    auto it = index_.find(key);
    if (it == index_.end()) {
        ++misses_;
        return nullptr;
    }
    ++hits_;
    lru_.splice(lru_.begin(), lru_, it->second);
    return &it->second->entry;
}

void ShapeSpecializationCache::insert(const ShapeSpecializationKey& key,
                                      CompiledRegionEntry entry) {
    auto it = index_.find(key);
    if (it != index_.end()) {
        it->second->entry = std::move(entry);
        lru_.splice(lru_.begin(), lru_, it->second);
        return;
    }
    if (lru_.size() >= max_entries_) {
        const auto& victim = lru_.back();
        index_.erase(victim.key);
        lru_.pop_back();
        ++evictions_;
    }
    lru_.push_front(Node{key, std::move(entry)});
    index_[lru_.front().key] = lru_.begin();
}

ShapePolicyDecision ShapeSpecializationCache::decide_policy(
    const ShapeSpecializationKey& key) const {
    ShapePolicyDecision out;
    out.effective_key = key;
    if (key.inputs.empty() || max_pad_overhead_ratio_ <= 0.0) {
        return out;
    }

    ShapeSpecializationKey bucketed = key;
    int64_t orig_total = 0;
    int64_t padded_total = 0;
    bool any_changed = false;

    for (size_t i = 0; i < key.inputs.size(); ++i) {
        const auto& orig = key.inputs[i];
        auto& pad = bucketed.inputs[i];
        if (!pad.dims.empty()) {
            /* Pad only the leading batch/sequence dimension when close to a
             * power-of-two bucket so inner matmul/attention dimensions stay exact. */
            int64_t d0 = pad.dims[0];
            int64_t b0 = next_power_of_two_bucket(d0);
            if (b0 > d0) {
                pad.dims[0] = b0;
                any_changed = true;
            }
        }
        orig_total += orig.num_elements();
        padded_total += pad.num_elements();
    }

    if (!any_changed || orig_total <= 0) {
        return out;
    }
    double overhead = static_cast<double>(padded_total - orig_total) /
                      static_cast<double>(orig_total);
    if (overhead <= max_pad_overhead_ratio_) {
        out.kind = ShapePolicyKind::PadToBucket;
        out.effective_key = std::move(bucketed);
        out.padding_overhead_ratio = overhead;
    }
    return out;
}

ShapeCacheStats ShapeSpecializationCache::stats() const noexcept {
    return ShapeCacheStats{
        lru_.size(),
        max_entries_,
        hits_,
        misses_,
        evictions_,
        padded_specializations_
    };
}

void ShapeSpecializationCache::clear() noexcept {
    index_.clear();
    lru_.clear();
    hits_ = 0;
    misses_ = 0;
    evictions_ = 0;
    padded_specializations_ = 0;
}

} // namespace eshkol::xla
