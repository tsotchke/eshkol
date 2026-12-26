#ifndef ESHKOL_ML_SHARDED_CHECKPOINT_H
#define ESHKOL_ML_SHARDED_CHECKPOINT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Sharding strategy for multi-device checkpoint save/restore (XLA S8/S9). */
typedef enum {
    ESHKOL_SHARD_REPLICATED  = 0u, /**< Identical full tensor on every device (verified bit-equal). */
    ESHKOL_SHARD_CONTIGUOUS  = 1u  /**< Equal contiguous slices along leading axis concatenated on save. */
} eshkol_shard_mode_t;

typedef struct {
    const double* data;
    size_t        count;
} eshkol_shard_view_t;

typedef struct {
    double* data;
    size_t  count;
} eshkol_shard_mut_view_t;

typedef struct {
    uint64_t step;
    uint32_t num_shards_saved;
    uint32_t shard_mode;
    uint64_t total_elements;
    uint32_t payload_crc32;
} eshkol_sharded_ckpt_meta_t;

/**
 * Reassemble `num_shards` device buffers into a canonical host buffer and
 * atomically publish `<path>` + `<path>.manifest` (CRC-32 verified).
 *
 * - For ESHKOL_SHARD_REPLICATED: verifies all shards are bit-identical before
 *   publishing (refuses silent replica divergence).
 * - For ESHKOL_SHARD_CONTIGUOUS: concatenates shards in rank order.
 *
 * @return 1 on success, 0 on validation/divergence/IO error.
 */
int eshkol_sharded_checkpoint_save(const char* path,
                                   uint64_t step,
                                   eshkol_shard_mode_t mode,
                                   const eshkol_shard_view_t* shards,
                                   uint32_t num_shards);

/**
 * Verify `<path>` + `<path>.manifest` fail-closed (refusing torn/corrupt/orphan
 * pairs) and restore into `num_shards` target device buffers (supports both
 * same-topology restore and resharding to a new shard count).
 *
 * @return 1 on success, 0 on verification/shape/IO error.
 */
int eshkol_sharded_checkpoint_load(const char* path,
                                   eshkol_shard_mode_t target_mode,
                                   eshkol_shard_mut_view_t* target_shards,
                                   uint32_t num_shards,
                                   eshkol_sharded_ckpt_meta_t* out_meta);

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_ML_SHARDED_CHECKPOINT_H */
