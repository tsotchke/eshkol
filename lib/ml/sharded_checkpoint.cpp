/*
 * sharded_checkpoint.cpp — Multi-device sharded checkpoint reassembly,
 * fail-closed atomic pair publication, and host-to-shard restore (XLA S9).
 *
 * Built directly over lib/core/model_io_atomic.c's CRC-32 paired publication.
 * Zero LLVM/PJRT compile dependency so it links into both the core ML runtime
 * and the XLA/PJRT device harness.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/ml/sharded_checkpoint.h>
#include "../core/model_io_atomic.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr uint8_t kMagic[4] = {'E', 'S', 'C', 'K'};
constexpr uint32_t kFormatVersion = 1u;

struct ShardedPayloadHeader {
    uint8_t  magic[4];
    uint32_t version;
    uint64_t step;
    uint32_t shard_mode;
    uint32_t num_shards_saved;
    uint64_t total_elements;
};

static_assert(sizeof(ShardedPayloadHeader) == 32,
              "ShardedPayloadHeader must remain 32 bytes");

}  // namespace

extern "C" int eshkol_sharded_checkpoint_save(const char* path,
                                              uint64_t step,
                                              eshkol_shard_mode_t mode,
                                              const eshkol_shard_view_t* shards,
                                              uint32_t num_shards) {
    if (!path || !*path || !shards || num_shards == 0u) return 0;

    std::vector<double> assembled;
    if (mode == ESHKOL_SHARD_REPLICATED) {
        const size_t n = shards[0].count;
        if (n == 0u || !shards[0].data) return 0;
        for (uint32_t s = 1u; s < num_shards; ++s) {
            if (shards[s].count != n || !shards[s].data) return 0;
            if (std::memcmp(shards[0].data, shards[s].data, n * sizeof(double)) != 0) {
                /* Fail closed on divergent replicas instead of silently picking rank 0. */
                return 0;
            }
        }
        assembled.assign(shards[0].data, shards[0].data + n);
    } else if (mode == ESHKOL_SHARD_CONTIGUOUS) {
        size_t total = 0u;
        for (uint32_t s = 0u; s < num_shards; ++s) {
            if (shards[s].count == 0u || !shards[s].data) return 0;
            total += shards[s].count;
        }
        assembled.reserve(total);
        for (uint32_t s = 0u; s < num_shards; ++s) {
            assembled.insert(assembled.end(), shards[s].data, shards[s].data + shards[s].count);
        }
    } else {
        return 0;
    }

    ShardedPayloadHeader hdr{};
    std::memcpy(hdr.magic, kMagic, 4);
    hdr.version = kFormatVersion;
    hdr.step = step;
    hdr.shard_mode = static_cast<uint32_t>(mode);
    hdr.num_shards_saved = num_shards;
    hdr.total_elements = static_cast<uint64_t>(assembled.size());

    const size_t payload_bytes = sizeof(hdr) + assembled.size() * sizeof(double);
    std::vector<uint8_t> buf(payload_bytes);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    std::memcpy(buf.data() + sizeof(hdr), assembled.data(), assembled.size() * sizeof(double));

    char meta_buf[160];
    std::snprintf(meta_buf, sizeof(meta_buf),
                  "step=%llu\nshard_mode=%u\nnum_shards_saved=%u\ntotal_elements=%llu\n",
                  static_cast<unsigned long long>(step),
                  static_cast<unsigned>(mode),
                  static_cast<unsigned>(num_shards),
                  static_cast<unsigned long long>(assembled.size()));

    return eshkol_atomic_checkpoint_pair_publish(path, buf.data(), buf.size(), meta_buf);
}

extern "C" int eshkol_sharded_checkpoint_load(const char* path,
                                              eshkol_shard_mode_t target_mode,
                                              eshkol_shard_mut_view_t* target_shards,
                                              uint32_t num_shards,
                                              eshkol_sharded_ckpt_meta_t* out_meta) {
    if (!path || !*path || !target_shards || num_shards == 0u) return 0;

    /* Step 1: Fail-closed atomic pair verification (refuses torn/corrupt/orphan). */
    size_t verified_bytes = 0u;
    uint32_t verified_crc = 0u;
    if (!eshkol_atomic_checkpoint_pair_verify(path, &verified_bytes, &verified_crc)) {
        return 0;
    }
    if (verified_bytes < sizeof(ShardedPayloadHeader)) return 0;

    FILE* f = std::fopen(path, "rb");
    if (!f) return 0;
    std::vector<uint8_t> buf(verified_bytes);
    const size_t nread = std::fread(buf.data(), 1, verified_bytes, f);
    std::fclose(f);
    if (nread != verified_bytes) return 0;

    ShardedPayloadHeader hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, kMagic, 4) != 0 || hdr.version != kFormatVersion) {
        return 0;
    }
    const size_t expected_bytes =
        sizeof(ShardedPayloadHeader) + static_cast<size_t>(hdr.total_elements) * sizeof(double);
    if (expected_bytes != verified_bytes) return 0;

    const double* elems = reinterpret_cast<const double*>(buf.data() + sizeof(hdr));
    const size_t total = static_cast<size_t>(hdr.total_elements);

    if (target_mode == ESHKOL_SHARD_REPLICATED) {
        for (uint32_t s = 0u; s < num_shards; ++s) {
            if (!target_shards[s].data || target_shards[s].count != total) return 0;
        }
        for (uint32_t s = 0u; s < num_shards; ++s) {
            std::memcpy(target_shards[s].data, elems, total * sizeof(double));
        }
    } else if (target_mode == ESHKOL_SHARD_CONTIGUOUS) {
        size_t target_total = 0u;
        for (uint32_t s = 0u; s < num_shards; ++s) {
            if (!target_shards[s].data || target_shards[s].count == 0u) return 0;
            target_total += target_shards[s].count;
        }
        if (target_total != total) return 0;
        size_t offset = 0u;
        for (uint32_t s = 0u; s < num_shards; ++s) {
            std::memcpy(target_shards[s].data, elems + offset,
                        target_shards[s].count * sizeof(double));
            offset += target_shards[s].count;
        }
    } else {
        return 0;
    }

    if (out_meta) {
        out_meta->step = hdr.step;
        out_meta->num_shards_saved = hdr.num_shards_saved;
        out_meta->shard_mode = hdr.shard_mode;
        out_meta->total_elements = hdr.total_elements;
        out_meta->payload_crc32 = verified_crc;
    }
    return 1;
}
