/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Freestanding-safe header-aware object allocation helpers.
 */

#include "arena_memory.h"
#include "../../inc/eshkol/logger.h"
#include <eshkol/core/resource_limits.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>

// Allocate object with header prepended.
// Returns pointer to data (after header), or nullptr on failure.
#include <atomic>

static std::atomic<uint64_t> g_v2_next_object_id{1};

// Per-thread object-id block reservation (B-2): avoids global atomic
// cacheline ping-pong on every allocation under parallel workloads.
static inline uint64_t next_v2_object_id() {
    static constexpr uint64_t kBlockSize = 1ULL << 20;
    thread_local uint64_t tls_cur = 0;
    thread_local uint64_t tls_end = 0;
    if (__builtin_expect(tls_cur >= tls_end, 0)) {
        tls_cur = g_v2_next_object_id.fetch_add(kBlockSize, std::memory_order_relaxed);
        tls_end = tls_cur + kBlockSize;
    }
    return tls_cur++;
}

extern "C" uint64_t eshkol_alloc_object_id(void) {
    uint64_t id = next_v2_object_id();
    return id ? id : next_v2_object_id();
}

static inline void stamp_active_object_header(void* raw, size_t data_size,
                                              uint8_t subtype, uint8_t flags) {
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
    auto* hdr = reinterpret_cast<eshkol_object_header_v2_t*>(raw);
    hdr->payload_size = static_cast<uint32_t>(data_size);
    hdr->layout_id    = eshkol_layout_id_for_heap_subtype_inline(subtype);
    hdr->subtype      = subtype;
    hdr->flags        = flags;
    hdr->object_id    = next_v2_object_id();
    hdr->home         = nullptr;
    hdr->aux          = 0;
#else
    auto* hdr = reinterpret_cast<eshkol_object_header_t*>(raw);
    hdr->subtype   = subtype;
    hdr->flags     = flags;
    hdr->ref_count = 0;
    hdr->size      = static_cast<uint32_t>(data_size);
#endif
}

void* arena_allocate_with_header(arena_t* arena, size_t data_size, uint8_t subtype, uint8_t flags) {
    if (!arena || data_size == 0) {
        return nullptr;
    }

    constexpr size_t hdr_size = ESHKOL_OBJECT_HEADER_SIZE;
    constexpr size_t align = ESHKOL_OBJECT_PAYLOAD_ALIGN;

    if (data_size > SIZE_MAX - hdr_size - align) {
        eshkol_error("arena_allocate_with_header: data_size=%zu would overflow", data_size);
        return nullptr;
    }

    if (!eshkol_object_payload_fits(data_size)) {
        eshkol_error("arena_allocate_with_header: data_size=%zu exceeds UINT32_MAX", data_size);
        return nullptr;
    }

    size_t total_size = hdr_size + data_size;
    total_size = (total_size + (align - 1)) & ~(align - 1);

    void* raw = arena_allocate_aligned(arena, total_size, align);
    if (!raw) {
        eshkol_error("Failed to allocate object with header (size=%zu)", data_size);
        return nullptr;
    }

    stamp_active_object_header(raw, data_size, subtype, flags);
    return (void*)((uint8_t*)raw + hdr_size);
}

/**
 * @brief Like arena_allocate_with_header, but zero-fills the returned data region.
 *
 * @param arena      Arena to allocate from.
 * @param data_size  Size in bytes of the payload (excluding the header).
 * @param subtype    Heap object subtype to record in the header.
 * @param flags      Object flag bits to record in the header.
 * @return           Pointer to the zeroed data region (after the header), or nullptr on failure.
 */
void* arena_allocate_with_header_zeroed(arena_t* arena, size_t data_size, uint8_t subtype, uint8_t flags) {
    void* ptr = arena_allocate_with_header(arena, data_size, subtype, flags);
    if (ptr) {
        std::memset(ptr, 0, data_size);
    }
    return ptr;
}

/**
 * @brief Allocate a multiple-return-values container (HEAP_SUBTYPE_MULTI_VALUE).
 *
 * Layout is a leading size_t element count followed by `count` tagged
 * values, allocated via arena_allocate_with_header (so it carries an object
 * header with subtype HEAP_SUBTYPE_MULTI_VALUE). The element count is
 * written into the first `sizeof(size_t)` bytes of the returned region;
 * callers are responsible for filling in the tagged values that follow.
 * Guards against integer overflow in the size computation before
 * allocating.
 *
 * @param arena  Arena to allocate from.
 * @param count  Number of values the container will hold.
 * @return       Pointer to the container's data region (count header + values),
 *               or nullptr on overflow/allocation failure.
 */
void* arena_allocate_multi_value(arena_t* arena, size_t count) {
    if (count > (SIZE_MAX - sizeof(size_t)) / sizeof(eshkol_tagged_value_t)) {
        eshkol_error("integer overflow in multi-value allocation size (count=%zu)", count);
        return nullptr;
    }

    size_t data_size = sizeof(size_t) + count * sizeof(eshkol_tagged_value_t);
    void* ptr = arena_allocate_with_header(arena, data_size, HEAP_SUBTYPE_MULTI_VALUE, 0);
    if (ptr) {
        *((size_t*)ptr) = count;
    }
    return ptr;
}

/**
 * @brief Allocate a single cons cell (pair) with a heap object header.
 *
 * Allocates `sizeof(eshkol_object_header_t) + sizeof(arena_tagged_cons_cell_t)`
 * bytes, 16-byte aligned, tags the header with HEAP_SUBTYPE_CONS, and
 * initializes both car and cdr to null tagged values. The cell is
 * arena-owned and lives until the arena is freed/reset.
 *
 * @param arena  Arena to allocate from (must not be null).
 * @return       Newly allocated cons cell, or nullptr on failure.
 */
arena_tagged_cons_cell_t* arena_allocate_cons_with_header(arena_t* arena) {
    if (!arena) {
        eshkol_error("Cannot allocate cons with header: null arena");
        return nullptr;
    }

    size_t total = ESHKOL_OBJECT_HEADER_SIZE + sizeof(arena_tagged_cons_cell_t);
    uint8_t* mem = (uint8_t*)arena_allocate_aligned(arena, total, 16);
    if (!mem) {
        eshkol_error("Failed to allocate cons cell with header");
        return nullptr;
    }

    stamp_active_object_header(mem, sizeof(arena_tagged_cons_cell_t), HEAP_SUBTYPE_CONS, 0);

    arena_tagged_cons_cell_t* cell =
        (arena_tagged_cons_cell_t*)(mem + ESHKOL_OBJECT_HEADER_SIZE);
    cell->car.type = ESHKOL_VALUE_NULL;
    cell->car.flags = 0;
    cell->car.reserved = 0;
    cell->car.data.raw_val = 0;
    cell->cdr.type = ESHKOL_VALUE_NULL;
    cell->cdr.flags = 0;
    cell->cdr.reserved = 0;
    cell->cdr.data.raw_val = 0;

    return cell;
}

/**
 * @brief Allocate a NUL-terminated string buffer with a heap object header.
 *
 * Allocates `length + 1` bytes for the string data (room for the trailing
 * NUL), 8-byte aligned, tagged with header subtype HEAP_SUBTYPE_STRING and
 * header->size set to `length + 1`. The buffer is pre-terminated (byte 0
 * set to '\0') but otherwise left uninitialized for the caller to fill in
 * up to `length` bytes. Guards against overflow of the header+data size
 * computation. The string is arena-owned and lives until the arena is
 * freed/reset.
 *
 * @param arena   Arena to allocate from (must not be null).
 * @param length  Number of characters in the string, excluding the NUL terminator.
 * @return        Pointer to the (empty, NUL-terminated) string data, or nullptr on failure.
 */
char* arena_allocate_string_with_header(arena_t* arena, size_t length) {
    if (!arena) {
        eshkol_error("Cannot allocate string with header: null arena");
        return nullptr;
    }

    constexpr size_t hdr_size = ESHKOL_OBJECT_HEADER_SIZE;
    constexpr size_t align = ESHKOL_OBJECT_PAYLOAD_ALIGN;
    if (length >= SIZE_MAX - hdr_size - align) {
        eshkol_error("String length overflow (length=%zu)", length);
        return nullptr;
    }
    if (length >= ESHKOL_OBJECT_MAX_PAYLOAD_BYTES) {
        eshkol_error("String payload length=%zu exceeds uint32_t header limit", length + 1);
        return nullptr;
    }

    // SW-10: ESHKOL_MAX_STRING_LEN. Every string the runtime builds — literals,
    // make-string, string-append, substring, number->string — reaches the heap
    // through this one function, so one check here covers the whole surface.
    // It also closes a silent truncation: hdr->size below is a uint32_t, so a
    // length past 4GiB used to wrap and produce a string whose header disagreed
    // with its contents.
    if (eshkol_limit_is_active(ESHKOL_LIMIT_ACTIVE_STRING) &&
        !eshkol_check_string_length(length)) {
        char detail[64];
        snprintf(detail, sizeof(detail), "requested %zu bytes", length);
        // Terminates under ESHKOL_ENFORCE_LIMITS=true. If it returns, limits
        // are advisory: the breach is recorded (readable via
        // eshkol_get_last_limit_error()) and warned about, and the allocation
        // proceeds. Deliberately NOT a null return — no caller of this function
        // handles a null string, so failing the allocation here would turn
        // "limits are not enforced" into a segfault, which is strictly worse
        // than both documented behaviours.
        eshkol_limit_enforce(ESHKOL_LIMIT_STRING_LENGTH, detail);
    }

    size_t data_size = length + 1;
    size_t total = hdr_size + data_size;
    total = (total + (align - 1)) & ~(align - 1);

    uint8_t* mem = (uint8_t*)arena_allocate_aligned(arena, total, align);
    if (!mem) {
        eshkol_error("Failed to allocate string with header (length=%zu)", length);
        return nullptr;
    }

    stamp_active_object_header(mem, data_size, HEAP_SUBTYPE_STRING, 0);

    char* str = (char*)(mem + hdr_size);
    str[0] = '\0';

    return str;
}

/**
 * @brief Allocate a heterogeneous vector buffer with a heap object header.
 *
 * Layout is an 8-byte length/metadata slot followed by `capacity` tagged
 * values, allocated 16-byte aligned via a single header+data block tagged
 * with HEAP_SUBTYPE_VECTOR. Guards against overflow of the capacity-to-bytes
 * computation before allocating. Contents beyond the header are left
 * uninitialized — the caller is responsible for filling in the length slot
 * and the tagged-value elements. The buffer is arena-owned and lives until
 * the arena is freed/reset.
 *
 * @param arena     Arena to allocate from (must not be null).
 * @param capacity  Number of tagged-value elements to reserve space for.
 * @return          Pointer to the vector's data region (length slot + elements),
 *                  or nullptr on overflow/allocation failure.
 */
void* arena_allocate_vector_with_header(arena_t* arena, size_t capacity) {
    if (!arena) {
        eshkol_error("Cannot allocate vector with header: null arena");
        return nullptr;
    }

    if (!eshkol_vector_capacity_fits(capacity)) {
        eshkol_error("Vector capacity=%zu exceeds the maximum vector capacity", capacity);
        return nullptr;
    }

    if (capacity > (SIZE_MAX - 8 - ESHKOL_OBJECT_HEADER_SIZE) /
                     sizeof(eshkol_tagged_value_t)) {
        eshkol_error("Vector capacity overflow (capacity=%zu)", capacity);
        return nullptr;
    }

    size_t data_size = 8 + capacity * sizeof(eshkol_tagged_value_t);
    if (data_size > SIZE_MAX - ESHKOL_OBJECT_HEADER_SIZE - 15) {
        eshkol_error("Vector allocation size overflow (capacity=%zu)", capacity);
        return nullptr;
    }
    size_t total = ESHKOL_OBJECT_HEADER_SIZE + data_size;
    total = (total + 15) & ~((size_t)15);

    uint8_t* mem = (uint8_t*)arena_allocate_aligned(arena, total, 16);
    if (!mem) {
        eshkol_error("Failed to allocate vector with header (capacity=%zu)", capacity);
        return nullptr;
    }

    stamp_active_object_header(mem, data_size, HEAP_SUBTYPE_VECTOR, 0);

    return mem + ESHKOL_OBJECT_HEADER_SIZE;
}

/**
 * @brief Allocate an interned-symbol buffer with a heap object header.
 *
 * Layout is an 8-byte metadata slot (e.g. cached hash/length) followed by
 * `length + 1` bytes of NUL-terminated symbol-name storage, allocated
 * 8-byte aligned via a single header+data block tagged with
 * HEAP_SUBTYPE_SYMBOL. Unlike arena_allocate_string_with_header, this does
 * not guard the size computation against overflow before allocating.
 * Contents beyond the header are left uninitialized for the caller to fill
 * in. The buffer is arena-owned and lives until the arena is freed/reset.
 *
 * @param arena   Arena to allocate from (must not be null).
 * @param length  Number of characters in the symbol name, excluding the NUL terminator.
 * @return        Pointer to the symbol's data region (metadata slot + name bytes),
 *                or nullptr on allocation failure.
 */
void* arena_allocate_symbol_with_header(arena_t* arena, size_t length) {
    if (!arena) {
        eshkol_error("Cannot allocate symbol with header: null arena");
        return nullptr;
    }

    if (length > ESHKOL_OBJECT_MAX_PAYLOAD_BYTES - 9) {
        eshkol_error("Symbol payload length=%zu exceeds uint32_t header limit", length);
        return nullptr;
    }
    constexpr size_t hdr_size = ESHKOL_OBJECT_HEADER_SIZE;
    constexpr size_t align = ESHKOL_OBJECT_PAYLOAD_ALIGN;
    size_t data_size = 8 + length + 1;
    if (data_size > SIZE_MAX - hdr_size - (align - 1)) {
        eshkol_error("Symbol allocation size overflow (length=%zu)", length);
        return nullptr;
    }
    size_t total = hdr_size + data_size;
    total = (total + (align - 1)) & ~(align - 1);

    uint8_t* mem = (uint8_t*)arena_allocate_aligned(arena, total, align);
    if (!mem) {
        eshkol_error("Failed to allocate symbol with header (length=%zu)", length);
        return nullptr;
    }

    stamp_active_object_header(mem, data_size, HEAP_SUBTYPE_SYMBOL, 0);

    return mem + hdr_size;
}
