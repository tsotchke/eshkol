/**
 * @file vm_model_io.c
 * @brief Tensor/model checkpoint serialization helpers for the bytecode VM.
 */

#ifndef VM_MODEL_IO_C_INCLUDED
#define VM_MODEL_IO_C_INCLUDED

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../core/model_io_atomic.h"
#include "../core/eskm_v2_experimental.h"

/* Shared capability guard (inc/eshkol/runtime_exports.h), declared here so
 * this C TU stays free of the C++ export header. Checkpoint I/O is gated on
 * the same "file-read"/"file-write" capabilities as the native engine's. */
extern int eshkol_capability_require(const char* capability);

#define VM_MODEL_IO_BASE 800

static const unsigned char VM_MODEL_MAGIC[4] = {'E', 'S', 'K', 'M'};
static const unsigned int VM_MODEL_VERSION = 1u;

/** @brief Standard CRC-32 (IEEE 802.3 polynomial) update: hashes @p len
 *         bytes of @p data starting from running checksum @p crc. */
static unsigned int vm_model_crc32_update(unsigned int crc, const unsigned char* data, size_t len) {
    crc = ~crc;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; bit++) {
            unsigned int mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

typedef struct {
    eshkol_atomic_checkpoint_file_t file;
    unsigned int crc;
    int ok;
} VmModelWriter;

/** @brief Write @p size raw bytes to @p writer's file, optionally folding
 *         them into the running CRC (@p include_crc); marks the writer
 *         failed (writer->ok = 0) on a short write. */
static int vm_model_write_bytes(VmModelWriter* writer, const void* data, size_t size, int include_crc) {
    if (!writer || !writer->file.stream || !writer->ok) return 0;
    if (size > 0 && eshkol_atomic_checkpoint_write(&writer->file, data, size) != size) {
        writer->ok = 0;
        return 0;
    }
    if (include_crc && size > 0) {
        writer->crc = vm_model_crc32_update(writer->crc, (const unsigned char*)data, size);
    }
    return 1;
}

/** @brief Write a single byte via vm_model_write_bytes(). */
static int vm_model_write_u8(VmModelWriter* writer, unsigned char value, int include_crc) {
    return vm_model_write_bytes(writer, &value, 1, include_crc);
}

/** @brief Write a little-endian 32-bit value via vm_model_write_bytes(). */
static int vm_model_write_u32(VmModelWriter* writer, unsigned int value, int include_crc) {
    unsigned char bytes[4];
    bytes[0] = (unsigned char)(value & 0xFFu);
    bytes[1] = (unsigned char)((value >> 8) & 0xFFu);
    bytes[2] = (unsigned char)((value >> 16) & 0xFFu);
    bytes[3] = (unsigned char)((value >> 24) & 0xFFu);
    return vm_model_write_bytes(writer, bytes, sizeof(bytes), include_crc);
}

/** @brief Write a little-endian 64-bit value via vm_model_write_bytes(). */
static int vm_model_write_u64(VmModelWriter* writer, uint64_t value, int include_crc) {
    unsigned char bytes[8];
    bytes[0] = (unsigned char)(value & 0xFFu);
    bytes[1] = (unsigned char)((value >> 8) & 0xFFu);
    bytes[2] = (unsigned char)((value >> 16) & 0xFFu);
    bytes[3] = (unsigned char)((value >> 24) & 0xFFu);
    bytes[4] = (unsigned char)((value >> 32) & 0xFFu);
    bytes[5] = (unsigned char)((value >> 40) & 0xFFu);
    bytes[6] = (unsigned char)((value >> 48) & 0xFFu);
    bytes[7] = (unsigned char)((value >> 56) & 0xFFu);
    return vm_model_write_bytes(writer, bytes, sizeof(bytes), include_crc);
}

/** @brief Read a little-endian 32-bit value from @p data at *@p offset
 *         (bounds-checked against @p size), advancing *@p offset by 4. */
static int vm_model_read_u32(const unsigned char* data, size_t size, size_t* offset, unsigned int* out) {
    if (!offset || !out || *offset > size || size - *offset < 4) return 0;
    *out = (unsigned int)data[*offset] |
           ((unsigned int)data[*offset + 1] << 8) |
           ((unsigned int)data[*offset + 2] << 16) |
           ((unsigned int)data[*offset + 3] << 24);
    *offset += 4;
    return 1;
}

/** @brief Read a little-endian 64-bit value from @p data at *@p offset
 *         (bounds-checked against @p size), advancing *@p offset by 8. */
static int vm_model_read_u64(const unsigned char* data, size_t size, size_t* offset, uint64_t* out) {
    if (!offset || !out || *offset > size || size - *offset < 8) return 0;
    *out = (uint64_t)data[*offset] |
           ((uint64_t)data[*offset + 1] << 8) |
           ((uint64_t)data[*offset + 2] << 16) |
           ((uint64_t)data[*offset + 3] << 24) |
           ((uint64_t)data[*offset + 4] << 32) |
           ((uint64_t)data[*offset + 5] << 40) |
           ((uint64_t)data[*offset + 6] << 48) |
           ((uint64_t)data[*offset + 7] << 56);
    *offset += 8;
    return 1;
}

/** @brief Read a single byte from @p data at *@p offset (bounds-checked
 *         against @p size), advancing *@p offset by 1. */
static int vm_model_read_u8(const unsigned char* data, size_t size, size_t* offset, unsigned char* out) {
    if (!offset || !out || *offset >= size) return 0;
    *out = data[*offset];
    *offset += 1;
    return 1;
}

/** @brief Compute the overflow-checked product of @p dims[0..ndims), i.e.
 *         the tensor's total element count; fails if any partial product
 *         would overflow uint64_t or the final total exceeds INT64_MAX. */
static int vm_model_compute_total(const uint64_t* dims, unsigned int ndims, int64_t* total) {
    if (!dims || !total) return 0;
    uint64_t value = 1;
    for (unsigned int i = 0; i < ndims; i++) {
        /* VmTensor stores dimensions as signed int64_t.  Reject a wire shape
         * that cannot be represented before the cast in the materializer. */
        if (dims[i] > (uint64_t)INT64_MAX) return 0;
        if (dims[i] == 0) {
            value = 0;
            continue;
        }
        if (value > (uint64_t)INT64_MAX / dims[i]) return 0;
        value *= dims[i];
    }
    *total = (int64_t)value;
    return 1;
}

/** @brief Check row-major strides, including suffixes of empty shapes.
 *         Optionally store them in @p strides; rank 0 has no entries. */
static int vm_model_compute_strides(const uint64_t* dims, unsigned int ndims,
                                    int64_t* strides) {
    uint64_t stride = 1;
    for (unsigned int i = ndims; i > 0; i--) {
        if (strides) strides[i - 1] = (int64_t)stride;
        if (i > 1) {
            if (dims[i - 1] > (uint64_t)INT64_MAX ||
                (dims[i - 1] != 0 &&
                 stride > (uint64_t)INT64_MAX / dims[i - 1])) return 0;
            stride *= dims[i - 1];
        }
    }
    return 1;
}

/** A bounds-checked view of one ESKM record. It owns no checkpoint data. */
typedef struct {
    const unsigned char* name;
    unsigned int name_len;
    unsigned int ndims;
    uint64_t dims[VM_TENSOR_MAX_DIMS];
    size_t elements_offset;
} VmModelRecord;

/**
 * @brief Parse and validate one complete ESKM tensor record without allocating
 *        VM objects. On success, advances @p offset past the element payload.
 */
static int vm_model_parse_record(const unsigned char* data,
                                 size_t size,
                                 size_t* offset,
                                 VmModelRecord* record) {
    if (!data || !offset || !record) return 0;
    if (!vm_model_read_u32(data, size, offset, &record->name_len) ||
        *offset > size || record->name_len > size - *offset ||
        record->name_len > (unsigned int)INT_MAX) {
        return 0;
    }
    record->name = data + *offset;
    *offset += record->name_len;

    if (!vm_model_read_u32(data, size, offset, &record->ndims) ||
         record->ndims > VM_TENSOR_MAX_DIMS) {
        return 0;
    }
    for (unsigned int i = 0; i < record->ndims; i++) {
        if (!vm_model_read_u64(data, size, offset, &record->dims[i])) return 0;
    }

    unsigned char dtype = 0;
    if (!vm_model_read_u8(data, size, offset, &dtype) || dtype != 0) return 0;

    int64_t total = 0;
    if (!vm_model_compute_total(record->dims, record->ndims, &total) ||
        !vm_model_compute_strides(record->dims, record->ndims, NULL) ||
        *offset > size || (uint64_t)total > (uint64_t)(size - *offset) / 8u) {
        return 0;
    }
    record->elements_offset = *offset;
    *offset += (size_t)total * 8u;
    return 1;
}

/** @brief Unwrap a Scheme string Value to its raw char* data, writing the
 *         byte length to @p len if non-null; NULL if @p value isn't a
 *         string. */
static const char* vm_model_string_ptr(VM* vm, Value value, int* len) {
    if (!vm || value.type != VAL_STRING || value.as.ptr < 0) return NULL;
    VmString* str = (VmString*)vm->heap.objects[value.as.ptr]->opaque.ptr;
    if (!str) return NULL;
    if (len) *len = str->byte_len;
    return str->data;
}

/** @brief Unwrap a tensor Value to its VmTensor*, or NULL if @p value
 *         isn't a tensor. */
static VmTensor* vm_model_value_tensor(VM* vm, Value value) {
    if (!vm || value.type != VAL_TENSOR || value.as.ptr < 0) return NULL;
    return (VmTensor*)vm->heap.objects[value.as.ptr]->opaque.ptr;
}

/** @brief Allocate a heap-boxed VM string Value copying @p len bytes from
 *         @p data, writing the resulting tagged Value to *@p out. */
static int vm_model_make_string_value(VM* vm, const char* data, int len, Value* out) {
    if (!vm || !out || len < 0) return 0;
    char* buf = (char*)vm_alloc(&vm->heap.regions, (size_t)len + 1);
    if (!buf) return 0;
    if (len > 0) memcpy(buf, data, (size_t)len);
    buf[len] = '\0';
    VmString* str = vm_string_new(&vm->heap.regions, buf, len);
    if (!str) return 0;
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) return 0;
    vm->heap.objects[ptr]->type = HEAP_STRING;
    vm->heap.objects[ptr]->opaque.ptr = str;
    *out = (Value){.type = VAL_STRING, .as.ptr = ptr};
    return 1;
}

/** @brief Materialize preflighted scalar/empty ESKM records locally to I/O.
 *         General tensor constructors and their shape rules stay unchanged. */
static VmTensor* vm_model_make_special_tensor(VmRegionStack* rs,
                                              unsigned int ndims,
                                              const int64_t* shape,
                                              const int64_t* strides,
                                              int64_t total,
                                              const double* elements) {
    if (g_eshkol_vm_tensor_limit_active &&
        (uint64_t)total > g_eshkol_vm_max_tensor_elements) return NULL;
    VmTensor* tensor = (VmTensor*)vm_alloc_object(rs, VM_SUBTYPE_TENSOR, sizeof(VmTensor));
    if (!tensor) return NULL;
    memset(tensor, 0, sizeof(*tensor));
    if (ndims == 0) {
        tensor->storage_id = vm_tensor_new_storage_id();
        tensor->shape = tensor->inline_shape;
        tensor->strides = tensor->inline_strides;
    } else {
        if (!vm_tensor_bind_dims(rs, tensor, (int)ndims)) return NULL;
        memcpy(tensor->shape, shape, (size_t)ndims * sizeof(int64_t));
        memcpy(tensor->strides, strides, (size_t)ndims * sizeof(int64_t));
    }
    tensor->data = (double*)vm_alloc(rs, sizeof(double));
    if (!tensor->data) return NULL;
    /* Empty storage is owned, initialized, and non-null, but is no element. */
    memset(tensor->data, 0, sizeof(double));
    if (total == 1) memcpy(tensor->data, elements, sizeof(double));
    tensor->total = total;
    tensor->owns_data = 1;
    tensor->dtype = VM_TENSOR_DTYPE_F64;
    return tensor;
}

/**
 * @brief Deserialize a tensor from the ESKM binary format: reads @p total
 *        (= product of @p dims) little-endian 64-bit doubles starting at
 *        *@p offset (advancing it), builds a VmTensor from them, wraps it
 *        as a heap-boxed Value in *@p out. Bounds-checks the read against
 *        @p size and rejects @p ndims exceeding VM_TENSOR_MAX_DIMS.
 */
static int vm_model_make_tensor_value(VM* vm,
                                      unsigned int ndims,
                                      const uint64_t* dims,
                                      const unsigned char* data,
                                      size_t size,
                                      size_t* offset,
                                      Value* out) {
    if (!vm || !offset || !out) return 0;

    int64_t shape[VM_TENSOR_MAX_DIMS];
    int64_t strides[VM_TENSOR_MAX_DIMS];
    if (ndims > VM_TENSOR_MAX_DIMS) return 0;

    int64_t total = 1;
    if (!vm_model_compute_total(dims, ndims, &total) ||
        !vm_model_compute_strides(dims, ndims, strides)) return 0;
    for (unsigned int i = 0; i < ndims; i++) shape[i] = (int64_t)dims[i];
    if (*offset > size || (uint64_t)total > (uint64_t)(size - *offset) / 8u) return 0;

    double* elements = NULL;
    if (total > 0) {
        elements = (double*)malloc((size_t)total * sizeof(double));
        if (!elements) return 0;
    }

    for (int64_t i = 0; i < total; i++) {
        uint64_t bits = 0;
        if (!vm_model_read_u64(data, size, offset, &bits)) {
            free(elements);
            return 0;
        }
        union { uint64_t u; double d; } conv;
        conv.u = bits;
        if (elements) elements[i] = conv.d;
    }

    VmTensor* tensor = ndims == 0 || total == 0
        ? vm_model_make_special_tensor(&vm->heap.regions, ndims, shape, strides, total, elements)
        : vm_tensor_from_data(&vm->heap.regions, elements, shape, (int)ndims);
    free(elements);
    if (!tensor) return 0;

    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) return 0;
    vm->heap.objects[ptr]->type = HEAP_TENSOR;
    vm->heap.objects[ptr]->opaque.ptr = tensor;
    *out = (Value){.type = VAL_TENSOR, .as.ptr = ptr};
    return 1;
}

/**
 * @brief Serialize one named tensor record to @p writer in the ESKM
 *        format: name length + bytes, dim count + shape, a dtype byte
 *        (always 0 = f64), then every element as its little-endian 64-bit
 *        bit pattern.
 */
static int vm_model_write_tensor_record(VmModelWriter* writer,
                                        const char* name,
                                        int name_len,
                                        const VmTensor* tensor) {
    if (!writer || !tensor || name_len < 0) return 0;
    if (!vm_model_write_u32(writer, (unsigned int)name_len, 1)) return 0;
    if (name_len > 0 && !vm_model_write_bytes(writer, name, (size_t)name_len, 1)) return 0;
    if (!vm_model_write_u32(writer, (unsigned int)tensor->n_dims, 1)) return 0;
    for (int i = 0; i < tensor->n_dims; i++) {
        if (!vm_model_write_u64(writer, (uint64_t)tensor->shape[i], 1)) return 0;
    }
    if (!vm_model_write_u8(writer, 0, 1)) return 0;
    for (int64_t i = 0; i < tensor->total; i++) {
        union { uint64_t u; double d; } conv;
        conv.d = tensor->data[i];
        if (!vm_model_write_u64(writer, conv.u, 1)) return 0;
    }
    return 1;
}

/** @brief Length of a proper Scheme list, or -1 if @p list is improper
 *         (doesn't end in nil). */
static int vm_model_list_length(Value list, VM* vm) {
    const int mode = eskm_v2_mode();
    if (mode < 0) return -1;
    int count = 0;
    while (list.type == VAL_PAIR) {
        if (mode == 2 && (uint64_t)count >= ESKM_V2_BACKEND_RECORDS) return -1;
        count++;
        list = vm->heap.objects[list.as.ptr]->cons.cdr;
    }
    return (list.type == VAL_NIL) ? count : -1;
}

/** @brief Reverse a proper Scheme list, allocating new cons cells. */
static Value vm_model_reverse_list(VM* vm, Value list) {
    Value reversed = NIL_VAL;
    while (list.type == VAL_PAIR) {
        int32_t node = heap_alloc(&vm->heap);
        if (node < 0) return NIL_VAL;
        vm->heap.objects[node]->type = HEAP_CONS;
        vm->heap.objects[node]->cons.car = vm->heap.objects[list.as.ptr]->cons.car;
        vm->heap.objects[node]->cons.cdr = reversed;
        reversed = PAIR_VAL(node);
        list = vm->heap.objects[list.as.ptr]->cons.cdr;
    }
    return reversed;
}

/* No callbacks/user code run during materialization. Restore both the active
 * bump arena and every object-table slot on failure, including recycled slots.
 * Table/bookkeeping capacity may stay grown; no partial object remains live. */
typedef struct {
    int active, ready;
    VmArena arena;
    int32_t next_free, n_free_slots;
    uint32_t alloc_tick;
    int budget_reported;
    VmHeapRegionSlots region;
} VmModelTransaction;

static VmModelTransaction vm_model_transaction_begin(VM* vm, const unsigned char* data,
                                                       unsigned int count, uint64_t charged) {
    VmModelTransaction tx = {0};
    tx.active = eskm_v2_uint(data + 4, 4) == 2;
    tx.ready = !tx.active;
    if (!tx.active) return tx;
    Heap* heap = &vm->heap;
    /* The abort path restores free indices by position in `free_slots`, so
     * the bulk-returned runs are folded into that one array first. */
    if (!heap_flatten_free_chunks(heap)) return tx;
    uint64_t slots = (uint64_t)count * 5; /* string, tensor, pair, node, reversal */
    uint64_t need = (uint64_t)heap->next_free + (slots > (uint64_t)heap->n_free_slots
                    ? slots - (uint64_t)heap->n_free_slots : 0);
    if (need > ESHKOL_VM_HEAP_MAX_SIZE) return tx;
    /* Reserve exact capacity. Account the complete replacement arrays before
     * realloc, independent of pre-existing heap size or geometric growth. */
    uint64_t table_bytes = need > (uint64_t)heap->capacity ? need * sizeof(HeapObject*) : 0;
    VmHeapRegionSlots* region = heap->regions.depth ? &heap->region_slots[heap->regions.depth - 1] : NULL;
    uint64_t region_need = region ? (uint64_t)region->n_slots + slots : 0;
    uint64_t region_bytes = region && region_need > (uint64_t)region->cap_slots ? region_need * sizeof(int32_t) : 0;
    if (region_need > INT32_MAX || table_bytes + region_bytes > ESKM_V2_BACKEND_MEMORY - charged) return tx;
    if (table_bytes && !heap_grow_table(heap, (int32_t)need)) return tx;
    if (region_bytes) {
        int32_t* indices = (int32_t*)realloc(region->slots, (size_t)region_bytes);
        if (!indices) return tx;
        region->slots = indices;
        region->cap_slots = (int32_t)region_need;
    }
    VmArena staging;
    vm_arena_init(&staging, VM_ARENA_DEFAULT_BLOCK_SIZE);
    if (!staging.current) return tx;
    tx.arena = *vm_active_arena(&heap->regions);
    tx.next_free = heap->next_free;
    tx.n_free_slots = heap->n_free_slots;
    tx.alloc_tick = heap->alloc_tick;
    tx.budget_reported = heap->budget_reported;
    if (region) tx.region = *region;
    *vm_active_arena(&heap->regions) = staging;
    tx.ready = 1;
    return tx;
}

static void vm_model_transaction_commit(VM* vm, const VmModelTransaction* tx) {
    if (!tx->active) return;
    VmArena* arena = vm_active_arena(&vm->heap.regions);
    VmArenaBlock* tail = arena->current;
    while (tail->next) tail = tail->next;
    tail->next = tx->arena.current;
    arena->total_allocated += tx->arena.total_allocated;
    arena->total_used += tx->arena.total_used;
    arena->n_blocks += tx->arena.n_blocks;
    arena->default_block_size = tx->arena.default_block_size;
    arena->pool = tx->arena.pool;
    vm->heap.alloc_tick = 4095;
    heap_check_budget(&vm->heap);
}

static void vm_model_transaction_abort(VM* vm, const VmModelTransaction* tx) {
    if (!tx->active) return;
    Heap* heap = &vm->heap;
    for (int32_t i = tx->next_free; i < heap->next_free; ++i) heap->objects[i] = NULL;
    for (int32_t i = heap->n_free_slots; i < tx->n_free_slots; ++i)
        heap->objects[heap->free_slots[i]] = NULL;
    heap->next_free = tx->next_free;
    heap->n_free_slots = tx->n_free_slots;
    heap->alloc_tick = tx->alloc_tick;
    heap->budget_reported = tx->budget_reported;
    if (heap->regions.depth) {
        VmHeapRegionSlots* region = &heap->region_slots[heap->regions.depth - 1];
        region->n_slots = tx->region.n_slots;
        region->n_roots = tx->region.n_roots;
        region->pinned = tx->region.pinned;
        region->pin_reason = tx->region.pin_reason;
    }
    VmArena* arena = vm_active_arena(&heap->regions);
    vm_arena_destroy(arena);
    *arena = tx->arena;
}

static int vm_model_v2_account(eskm_v2_budget* budget, const char* name,
                               int name_len, const VmTensor* tensor) {
    if (!tensor || name_len < 0 || tensor->n_dims < 0 ||
        tensor->n_dims > (int)ESKM_V2_BACKEND_RANK ||
        (name_len && memchr(name, 0, (size_t)name_len))) return 0;
    uint64_t dims[8], count;
    for (int i = 0; i < tensor->n_dims; ++i) dims[i] = (uint64_t)tensor->shape[i];
    eskm_v2_backend_limits limits = ESKM_V2_BACKEND_DEFAULT;
    if (g_eshkol_vm_tensor_limit_active && g_eshkol_vm_max_tensor_elements < limits.elements)
        limits.elements = g_eshkol_vm_max_tensor_elements;
    return eskm_v2_account(budget, &limits, (uint64_t)name_len, (uint64_t)tensor->n_dims, dims, &count) &&
           count == (uint64_t)tensor->total && (!count || tensor->data);
}

/** @brief Save a single tensor to @p path in the ESKM format (magic,
 *         version, a fixed count of 1, flags, one unnamed tensor record,
 *         then the CRC-32 footer). */
static int vm_model_save_tensor_file(VM* vm, Value path_value, Value tensor_value) {
    if (!eshkol_capability_require("file-write")) return 0;
    const char* path = vm_model_string_ptr(vm, path_value, NULL);
    VmTensor* tensor = vm_model_value_tensor(vm, tensor_value);
    if (!path || !tensor) return 0;
    int mode = eskm_v2_mode();
    eskm_v2_budget budget = {0};
    budget.wire_bytes = 28;
    if (mode < 0 || (mode == 2 && !vm_model_v2_account(&budget, "", 0, tensor))) return 0;

    VmModelWriter writer = {0};
    writer.ok = eshkol_atomic_checkpoint_begin(&writer.file, path);
    if (!writer.ok) return 0;

    int ok = vm_model_write_bytes(&writer, VM_MODEL_MAGIC, sizeof(VM_MODEL_MAGIC), 1) &&
             vm_model_write_u32(&writer, mode == 2 ? 2u : VM_MODEL_VERSION, 1) &&
             vm_model_write_u32(&writer, 1u, 1) &&
             vm_model_write_u32(&writer, 0u, 1) &&
             (mode != 2 || vm_model_write_u64(&writer, 0, 1)) &&
             vm_model_write_tensor_record(&writer, "", 0, tensor) &&
             vm_model_write_u32(&writer, writer.crc, 0);

    if (ok && writer.ok) return eshkol_atomic_checkpoint_commit(&writer.file);
    eshkol_atomic_checkpoint_abort(&writer.file);
    return 0;
}

/** @brief Save a checkpoint containing multiple named tensors to @p path
 *         in the ESKM format. @p entries_value must be a proper list of
 *         (name . tensor) pairs; writes one tensor record per entry, then
 *         the CRC-32 footer. */
static int vm_model_save_model_file(VM* vm, Value path_value, Value entries_value) {
    if (!eshkol_capability_require("file-write")) return 0;
    const char* path = vm_model_string_ptr(vm, path_value, NULL);
    if (!path) return 0;

    int count = vm_model_list_length(entries_value, vm);
    if (count < 0) return 0;
    int mode = eskm_v2_mode();
    if (mode < 0 || (mode == 2 && (uint64_t)count > ESKM_V2_BACKEND_RECORDS)) return 0;
    eskm_v2_budget budget = {0};
    budget.wire_bytes = 28;

    VmModelWriter writer = {0};
    writer.ok = eshkol_atomic_checkpoint_begin(&writer.file, path);
    if (!writer.ok) return 0;

    int ok = vm_model_write_bytes(&writer, VM_MODEL_MAGIC, sizeof(VM_MODEL_MAGIC), 1) &&
             vm_model_write_u32(&writer, mode == 2 ? 2u : VM_MODEL_VERSION, 1) &&
             vm_model_write_u32(&writer, (unsigned int)count, 1) &&
             vm_model_write_u32(&writer, 0u, 1) &&
             (mode != 2 || vm_model_write_u64(&writer, 0, 1));

    Value current = entries_value;
    while (ok && current.type == VAL_PAIR) {
        Value entry = vm->heap.objects[current.as.ptr]->cons.car;
        if (entry.type != VAL_PAIR) { ok = 0; break; }
        Value name_value = vm->heap.objects[entry.as.ptr]->cons.car;
        Value tensor_value = vm->heap.objects[entry.as.ptr]->cons.cdr;
        int name_len = 0;
        const char* name = vm_model_string_ptr(vm, name_value, &name_len);
        VmTensor* tensor = vm_model_value_tensor(vm, tensor_value);
        if (!name || !tensor ||
            (mode == 2 && !vm_model_v2_account(&budget, name, name_len, tensor))) { ok = 0; break; }
        ok = vm_model_write_tensor_record(&writer, name, name_len, tensor);
        current = vm->heap.objects[current.as.ptr]->cons.cdr;
    }

    ok = ok && vm_model_write_u32(&writer, writer.crc, 0);
    if (ok && writer.ok) return eshkol_atomic_checkpoint_commit(&writer.file);
    eshkol_atomic_checkpoint_abort(&writer.file);
    return 0;
}

/** @brief Read the entire contents of @p path into a freshly-malloc'd
 *         buffer, writing the pointer and size to @p data/@p size. */
static int vm_model_load_bytes(const char* path, unsigned char** data, size_t* size) {
    /* Same "file-read" gate the native checkpoint reader applies: the sandbox
     * policy must not depend on which engine is executing the program. */
    if (!eshkol_capability_require("file-read")) return 0;
    FILE* file = fopen(path, "rb");
    if (!file) return 0;
    if (fseek(file, 0, SEEK_END) != 0) { fclose(file); return 0; }
    long file_size = ftell(file);
    if (file_size < 0 || fseek(file, 0, SEEK_SET) != 0) { fclose(file); return 0; }
    if (!eskm_v2_file_admit(file, (uint64_t)file_size)) { fclose(file); return 0; }
    *size = (size_t)file_size;
    *data = (unsigned char*)malloc(*size > 0 ? *size : 1);
    if (!*data) { fclose(file); return 0; }
    if (*size > 0 && fread(*data, 1, *size, file) != *size) {
        free(*data);
        *data = NULL;
        fclose(file);
        return 0;
    }
    int complete = fgetc(file) == EOF && !ferror(file);
    fclose(file);
    if (!complete) { free(*data); *data = NULL; }
    return complete;
}

/**
 * @brief Validate and parse an ESKM file's header: verifies the trailing
 *        CRC-32 footer against the payload, checks the magic bytes and
 *        format version, and reads the tensor count. On success,
 *        @p payload_size is set to the file size minus the 4-byte CRC
 *        footer and @p offset points just past the header (magic +
 *        version + count + flags) ready for per-tensor record parsing.
 * @return 1 if the file is well-formed and at the expected version, 0
 *         otherwise (too short, bad CRC, bad magic, or wrong version).
 */
static int vm_model_parse_header(const unsigned char* data,
                                 size_t size,
                                 unsigned int* tensor_count,
                                 size_t* payload_size,
                                 size_t* offset,
                                 uint64_t* charged) {
    *charged = 0;
    if (!data || size < 16 || !tensor_count || !payload_size || !offset) return 0;
    *payload_size = size - 4;
    unsigned int stored_crc = 0;
    size_t footer_offset = *payload_size;
    if (!vm_model_read_u32(data, size, &footer_offset, &stored_crc)) return 0;
    if (stored_crc != vm_model_crc32_update(0u, data, *payload_size)) return 0;
    if (memcmp(data, VM_MODEL_MAGIC, sizeof(VM_MODEL_MAGIC)) != 0) return 0;

    *offset = sizeof(VM_MODEL_MAGIC);
    unsigned int version = 0;
    unsigned int flags = 0;
    if (!vm_model_read_u32(data, *payload_size, offset, &version) ||
        !vm_model_read_u32(data, *payload_size, offset, tensor_count) ||
        !vm_model_read_u32(data, *payload_size, offset, &flags)) {
        return 0;
    }
    if (version == 2) {
#ifdef ESHKOL_ENABLE_EXPERIMENTAL_ESKM_V2
        eskm_v2_backend_limits limits = ESKM_V2_BACKEND_DEFAULT;
        eskm_v2_result parsed;
        eskm_v2_budget budget;
        if (g_eshkol_vm_tensor_limit_active && g_eshkol_vm_max_tensor_elements < limits.elements)
            limits.elements = g_eshkol_vm_max_tensor_elements;
        if (eskm_v2_mode() <= 0 || !eskm_v2_backend_admit(data, size, &limits, &parsed, &budget)) return 0;
        *offset = (size_t)parsed.records_offset;
        *charged = budget.charged_bytes;
#else
        return 0;
#endif
    } else if (flags != 0 || version != VM_MODEL_VERSION) return 0;
    /* Every record has at least name_len, ndims, and dtype (4+4+1 bytes).
     * This prevents a corrupt count from driving an unbounded parse loop. */
    if (*offset > *payload_size ||
        (uint64_t)*tensor_count > (uint64_t)(*payload_size - *offset) / 9u) return 0;
    return 1;
}

/** Report a rejected checkpoint and push the documented null result. */
static void vm_model_load_failure(VM* vm, const char* operation) {
    fprintf(stderr, "ERROR: %s: invalid or unreadable ESKM checkpoint\n",
            operation ? operation : "checkpoint-load");
    vm_push(vm, NIL_VAL);
}

/**
 * @brief VM opcode handler (native call VM_MODEL_IO_BASE-relative):
 *        `(tensor-load path)` — pop the path, load and parse an ESKM file
 *        expected to contain exactly one (unnamed) tensor, and push the
 *        reconstructed tensor Value (or NIL on any parse/format error).
 */
static void vm_model_tensor_load(VM* vm) {
    Value path_value = vm_pop(vm);
    const char* path = vm_model_string_ptr(vm, path_value, NULL);
    if (!path) { vm_model_load_failure(vm, "tensor-load"); return; }

    unsigned char* data = NULL;
    size_t size = 0;
    unsigned int tensor_count = 0;
    size_t payload_size = 0;
    size_t offset = 0;
    uint64_t charged = 0;
    if (!vm_model_load_bytes(path, &data, &size) ||
        !vm_model_parse_header(data, size, &tensor_count, &payload_size, &offset, &charged) ||
        tensor_count != 1) {
        free(data);
        vm_model_load_failure(vm, "tensor-load");
        return;
    }

    VmModelRecord record;
    if (!vm_model_parse_record(data, payload_size, &offset, &record) ||
        offset != payload_size) {
        free(data);
        vm_model_load_failure(vm, "tensor-load");
        return;
    }

    VmModelTransaction transaction = vm_model_transaction_begin(vm, data, tensor_count, charged);
    if (!transaction.ready) {
        free(data);
        vm_model_load_failure(vm, "checkpoint-load");
        return;
    }
    size_t elements_offset = record.elements_offset;
    Value tensor_value;
    if (!vm_model_make_tensor_value(vm, record.ndims, record.dims, data,
                                    payload_size, &elements_offset, &tensor_value) ||
        elements_offset != payload_size) {
        vm_model_transaction_abort(vm, &transaction);
        free(data);
        vm_model_load_failure(vm, "tensor-load");
        return;
    }

    free(data);
    vm_model_transaction_commit(vm, &transaction);
    vm_push(vm, tensor_value);
}

/**
 * @brief VM opcode handler: `(model-load path)` — pop the path, load and
 *        parse an ESKM checkpoint file containing any number of named
 *        tensors, and push a list of (name . tensor) pairs in original
 *        order (or NIL on any parse/format error).
 */
static void vm_model_model_load(VM* vm) {
    Value path_value = vm_pop(vm);
    const char* path = vm_model_string_ptr(vm, path_value, NULL);
    if (!path) { vm_model_load_failure(vm, "model-load"); return; }

    unsigned char* data = NULL;
    size_t size = 0;
    unsigned int tensor_count = 0;
    size_t payload_size = 0;
    size_t offset = 0;
    uint64_t charged = 0;
    if (!vm_model_load_bytes(path, &data, &size) ||
        !vm_model_parse_header(data, size, &tensor_count, &payload_size, &offset, &charged)) {
        free(data);
        vm_model_load_failure(vm, "model-load");
        return;
    }

    const size_t records_offset = offset;
    VmModelRecord record;
    for (unsigned int t = 0; t < tensor_count; t++) {
        if (!vm_model_parse_record(data, payload_size, &offset, &record)) {
            free(data);
            vm_model_load_failure(vm, "model-load");
            return;
        }
    }
    if (offset != payload_size) {
        free(data);
        vm_model_load_failure(vm, "model-load");
        return;
    }

    /* Materialize only after every declared record and the exact payload
     * boundary have passed validation. A malformed suffix must not consume
     * persistent VM heap before the loader returns NIL. */
    VmModelTransaction transaction = vm_model_transaction_begin(vm, data, tensor_count, charged);
    if (!transaction.ready) {
        free(data);
        vm_model_load_failure(vm, "checkpoint-load");
        return;
    }
    Value list = NIL_VAL;
    offset = records_offset;
    for (unsigned int t = 0; t < tensor_count; t++) {
        if (!vm_model_parse_record(data, payload_size, &offset, &record)) {
            vm_model_transaction_abort(vm, &transaction);
            free(data);
            vm_model_load_failure(vm, "model-load");
            return;
        }
        size_t elements_offset = record.elements_offset;
        Value name_value;
        Value tensor_value;
        if (!vm_model_make_string_value(vm, (const char*)record.name,
                                        (int)record.name_len, &name_value) ||
            !vm_model_make_tensor_value(vm, record.ndims, record.dims, data,
                                        payload_size, &elements_offset, &tensor_value) ||
            elements_offset != offset) {
            vm_model_transaction_abort(vm, &transaction);
            free(data);
            vm_model_load_failure(vm, "model-load");
            return;
        }

        int32_t pair_ptr = heap_alloc(&vm->heap);
        int32_t node_ptr = heap_alloc(&vm->heap);
        if (pair_ptr < 0 || node_ptr < 0) {
            vm_model_transaction_abort(vm, &transaction);
            free(data);
            vm_model_load_failure(vm, "model-load");
            return;
        }
        vm->heap.objects[pair_ptr]->type = HEAP_CONS;
        vm->heap.objects[pair_ptr]->cons.car = name_value;
        vm->heap.objects[pair_ptr]->cons.cdr = tensor_value;
        vm->heap.objects[node_ptr]->type = HEAP_CONS;
        vm->heap.objects[node_ptr]->cons.car = PAIR_VAL(pair_ptr);
        vm->heap.objects[node_ptr]->cons.cdr = list;
        list = PAIR_VAL(node_ptr);
    }

    free(data);
    Value result = vm_model_reverse_list(vm, list);
    if (tensor_count > 0 && result.type == VAL_NIL) {
        vm_model_transaction_abort(vm, &transaction);
        vm_model_load_failure(vm, "model-load");
        return;
    }
    vm_model_transaction_commit(vm, &transaction);
    vm_push(vm, result);
}

#endif
