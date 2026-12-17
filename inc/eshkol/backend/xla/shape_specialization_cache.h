/**
 * @file shape_specialization_cache.h
 * @brief Bounded LRU shape-specialisation cache for XLA dynamic shapes
 *        (ROADMAP.md v1.4.5).
 *
 * Compiles device regions per concrete (region_id, shapes, dtypes) key under a
 * bounded LRU eviction policy, and applies bounded-dynamism padding only when
 * padding overhead is strictly below the configured threshold.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_BACKEND_XLA_SHAPE_SPECIALIZATION_CACHE_H
#define ESHKOL_BACKEND_XLA_SHAPE_SPECIALIZATION_CACHE_H

#include <cstddef>
#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

namespace eshkol::xla {

enum class DeviceDType : uint8_t {
    F64 = 0,
    F32 = 1,
    BF16 = 2,
    F16 = 3,
    I64 = 4,
    I32 = 5,
    PRED = 6
};

struct TensorShapeSig {
    DeviceDType dtype{DeviceDType::F64};
    std::vector<int64_t> dims;

    bool operator==(const TensorShapeSig& other) const noexcept = default;
    int64_t num_elements() const noexcept;
};

struct ShapeSpecializationKey {
    std::string region_id;
    std::vector<TensorShapeSig> inputs;

    bool operator==(const ShapeSpecializationKey& other) const noexcept = default;
};

struct ShapeSpecializationKeyHash {
    size_t operator()(const ShapeSpecializationKey& k) const noexcept;
};

enum class ShapePolicyKind : uint8_t {
    ExactSpecialize = 0,
    PadToBucket = 1
};

struct ShapePolicyDecision {
    ShapePolicyKind kind{ShapePolicyKind::ExactSpecialize};
    ShapeSpecializationKey effective_key;
    double padding_overhead_ratio{0.0};
};

struct CompiledRegionEntry {
    uint64_t executable_id{0};
    std::string stablehlo_fingerprint;
    uint64_t compile_time_us{0};
};

struct ShapeCacheStats {
    size_t size{0};
    size_t capacity{0};
    uint64_t hits{0};
    uint64_t misses{0};
    uint64_t evictions{0};
    uint64_t padded_specializations{0};
};

class ShapeSpecializationCache {
public:
    explicit ShapeSpecializationCache(size_t max_entries = 64,
                                      double max_pad_overhead_ratio = 0.25);

    const CompiledRegionEntry* lookup(const ShapeSpecializationKey& key);
    void insert(const ShapeSpecializationKey& key, CompiledRegionEntry entry);

    ShapePolicyDecision decide_policy(const ShapeSpecializationKey& key) const;
    ShapeCacheStats stats() const noexcept;
    void clear() noexcept;

private:
    struct Node {
        ShapeSpecializationKey key;
        CompiledRegionEntry entry;
    };

    size_t max_entries_;
    double max_pad_overhead_ratio_;
    std::list<Node> lru_;
    std::unordered_map<ShapeSpecializationKey,
                       std::list<Node>::iterator,
                       ShapeSpecializationKeyHash> index_;
    uint64_t hits_{0};
    uint64_t misses_{0};
    uint64_t evictions_{0};
    uint64_t padded_specializations_{0};
};

} // namespace eshkol::xla

#endif /* ESHKOL_BACKEND_XLA_SHAPE_SPECIALIZATION_CACHE_H */
