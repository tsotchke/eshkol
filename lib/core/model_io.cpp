#include <eshkol/model_io.h>
#include <eshkol/core/resource_limits.h>
#include <eshkol/tensor_validation.h>

#include "arena_memory.h"
#include "model_io_atomic.h"
#include "eskm_v2_experimental.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

extern "C" void eshkol_runtime_fatal(eshkol_exception_type_t type,
                                      const char* fmt, ...);
/* The shared capability guard (inc/eshkol/runtime_exports.h). Checkpoint I/O
 * is filesystem I/O, so tensor-save/model-save answer to "file-write" and
 * tensor-load/model-load to "file-read", exactly like every other file
 * builtin. Declared here to keep this TU off the C++ export header. */
extern "C" int eshkol_capability_require(const char* capability);

namespace {

constexpr std::array<std::uint8_t, 4> kMagic{{'E', 'S', 'K', 'M'}};
constexpr std::uint32_t kFormatVersion = 1;
constexpr std::uint8_t kDTypeFloat64 = 0;
/* ADR-0012 Stage 5: ESKM checkpoints serialize portable tensor metadata and
 * raw IEEE-754 element bits, independent of in-memory object header size
 * (8B ABI v1 vs 16B ABI v2). All in-memory allocations use arena_allocate_tensor
 * and tagged_c_string uses ESHKOL_GET_SUBTYPE() (no raw ptr-8 arithmetic). */
constexpr std::uint32_t kEskmObjectAbiIndependent = 1;
static_assert(kEskmObjectAbiIndependent == 1, "ESKM wire format must remain object-ABI independent");

struct TensorRecordView {
    std::string name;
    const eshkol_tensor_t* tensor;
};

struct ParsedTensorRecord {
    std::string name;
    std::uint32_t ndims;
    std::vector<std::uint64_t> dims;
    std::vector<std::uint64_t> element_bits;
};

/** Construct a NULL-tagged Eshkol value. */
eshkol_tagged_value_t make_null() {
    eshkol_tagged_value_t result{};
    result.type = ESHKOL_VALUE_NULL;
    return result;
}

/** Construct a boolean-tagged Eshkol value. */
eshkol_tagged_value_t make_bool(bool value) {
    eshkol_tagged_value_t result{};
    result.type = ESHKOL_VALUE_BOOL;
    result.data.int_val = value ? 1 : 0;
    return result;
}

/** Construct a heap-pointer-tagged Eshkol value wrapping @p ptr. */
eshkol_tagged_value_t make_heap_ptr(void* ptr) {
    eshkol_tagged_value_t result{};
    result.type = ESHKOL_VALUE_HEAP_PTR;
    result.data.ptr_val = reinterpret_cast<std::uint64_t>(ptr);
    return result;
}

/** Check whether a tagged value is a cons pair. */
bool is_pair(const eshkol_tagged_value_t& value) {
    return ESHKOL_IS_CONS_COMPAT(value);
}

/** Reinterpret a pair-tagged value as a cons cell pointer, or NULL if it is not a pair. */
const arena_tagged_cons_cell_t* as_pair(const eshkol_tagged_value_t& value) {
    if (!is_pair(value)) return nullptr;
    return reinterpret_cast<const arena_tagged_cons_cell_t*>(value.data.ptr_val);
}

/** Return the car of a pair, or a NULL tagged value if @p value is not a pair. */
eshkol_tagged_value_t pair_car(const eshkol_tagged_value_t& value) {
    const arena_tagged_cons_cell_t* pair = as_pair(value);
    return pair ? pair->car : make_null();
}

/** Return the cdr of a pair, or a NULL tagged value if @p value is not a pair. */
eshkol_tagged_value_t pair_cdr(const eshkol_tagged_value_t& value) {
    const arena_tagged_cons_cell_t* pair = as_pair(value);
    return pair ? pair->cdr : make_null();
}

/** Return the C string backing a tagged string/symbol value, or NULL if @p value is neither. */
const char* tagged_c_string(const eshkol_tagged_value_t* value) {
    if (!value || value->type != ESHKOL_VALUE_HEAP_PTR || value->data.ptr_val == 0) return nullptr;
    const auto* ptr = reinterpret_cast<const void*>(value->data.ptr_val);
    const auto subtype = ESHKOL_GET_SUBTYPE(ptr);
    if (subtype != HEAP_SUBTYPE_STRING && subtype != HEAP_SUBTYPE_SYMBOL) return nullptr;
    return reinterpret_cast<const char*>(ptr);
}

/** Check whether a tagged value holds a tensor. */
bool tagged_is_tensor(const eshkol_tagged_value_t* value) {
    return value && ESHKOL_IS_TENSOR_COMPAT(*value);
}

/** @brief Incrementally fold @p len bytes into a running CRC-32 (IEEE 802.3 polynomial) checksum.
 *  @param crc Running CRC value (0 to start a new checksum).
 *  @param data Bytes to fold into the checksum.
 *  @param len Number of bytes in @p data.
 *  @return Updated CRC-32 value. */
std::uint32_t crc32_update(std::uint32_t crc, const std::uint8_t* data, std::size_t len) {
    crc = ~crc;
    for (std::size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) {
            const std::uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

/** @brief Buffered binary file writer used for checkpoint serialization.
 *  Tracks a running CRC-32 of everything written (unless explicitly excluded)
 *  so callers can append a trailing checksum footer. */
class FileWriter {
public:
    /** Open @p path for binary writing; callers must check good() before use. */
    explicit FileWriter(const char* path) {
        ok_ = eshkol_atomic_checkpoint_begin(&file_, path) != 0;
    }
    /** Abort an unpublished write and remove its temporary file. */
    ~FileWriter() {
        eshkol_atomic_checkpoint_abort(&file_);
    }

    /** True if the file opened successfully and no write has failed yet. */
    bool good() const { return file_.stream != nullptr && ok_; }
    /** Running CRC-32 of all bytes written with include_in_crc left at its default. */
    std::uint32_t crc() const { return crc_; }

    /** Write raw bytes, optionally folding them into the running CRC. */
    bool write_bytes(const void* data, std::size_t size, bool include_in_crc = true) {
        if (!good()) return false;
        if (size != 0 && eshkol_atomic_checkpoint_write(&file_, data, size) != size) {
            ok_ = false;
            return false;
        }
        if (include_in_crc && size != 0) {
            crc_ = crc32_update(crc_, static_cast<const std::uint8_t*>(data), size);
        }
        return true;
    }

    /** Flush, close and atomically publish the completed checkpoint. */
    bool commit() {
        if (!good()) return false;
        ok_ = eshkol_atomic_checkpoint_commit(&file_) != 0;
        return ok_;
    }

    /** Write a single byte. */
    bool write_u8(std::uint8_t value, bool include_in_crc = true) {
        return write_bytes(&value, sizeof(value), include_in_crc);
    }

    /** Write a 32-bit value in little-endian byte order. */
    bool write_u32(std::uint32_t value, bool include_in_crc = true) {
        std::array<std::uint8_t, 4> bytes{{
            static_cast<std::uint8_t>(value & 0xFFu),
            static_cast<std::uint8_t>((value >> 8) & 0xFFu),
            static_cast<std::uint8_t>((value >> 16) & 0xFFu),
            static_cast<std::uint8_t>((value >> 24) & 0xFFu),
        }};
        return write_bytes(bytes.data(), bytes.size(), include_in_crc);
    }

    /** Write a 64-bit value in little-endian byte order. */
    bool write_u64(std::uint64_t value, bool include_in_crc = true) {
        std::array<std::uint8_t, 8> bytes{{
            static_cast<std::uint8_t>(value & 0xFFu),
            static_cast<std::uint8_t>((value >> 8) & 0xFFu),
            static_cast<std::uint8_t>((value >> 16) & 0xFFu),
            static_cast<std::uint8_t>((value >> 24) & 0xFFu),
            static_cast<std::uint8_t>((value >> 32) & 0xFFu),
            static_cast<std::uint8_t>((value >> 40) & 0xFFu),
            static_cast<std::uint8_t>((value >> 48) & 0xFFu),
            static_cast<std::uint8_t>((value >> 56) & 0xFFu),
        }};
        return write_bytes(bytes.data(), bytes.size(), include_in_crc);
    }

private:
    eshkol_atomic_checkpoint_file_t file_{};
    bool ok_ = false;
    std::uint32_t crc_ = 0;
};

/** @brief Read an entire file into a byte vector.
 *  @param path File path to read.
 *  @param bytes Output vector, resized to the file's contents.
 *  @return True on success; false on any I/O error or null argument. */
bool read_file(const char* path, std::vector<std::uint8_t>* bytes) {
    if (!path || !bytes) return false;
    /* Every ESKM read — tensor-load and model-load alike — passes here. */
    if (!eshkol_capability_require("file-read")) return false;
    FILE* file = std::fopen(path, "rb");
    if (!file) return false;

    if (std::fseek(file, 0, SEEK_END) != 0) {
        std::fclose(file);
        return false;
    }
    long size = std::ftell(file);
    if (size < 0 || std::fseek(file, 0, SEEK_SET) != 0) {
        std::fclose(file);
        return false;
    }

    if (!eskm_v2_file_admit(file, static_cast<std::uint64_t>(size))) {
        std::fclose(file);
        return false;
    }
    try { bytes->assign(static_cast<std::size_t>(size), 0); }
    catch (...) { std::fclose(file); throw; }
    if (size > 0 && std::fread(bytes->data(), 1, bytes->size(), file) != bytes->size()) {
        std::fclose(file);
        return false;
    }
    const bool complete = std::fgetc(file) == EOF && !std::ferror(file);
    std::fclose(file);
    return complete;
}

/** @brief Bounds-checked cursor over an in-memory byte buffer.
 *  Reads little-endian scalars and length-prefixed strings, advancing @c offset
 *  and refusing to read past @c size. */
struct BufferReader {
    const std::uint8_t* data = nullptr;
    std::size_t size = 0;
    std::size_t offset = 0;

    /** Read one byte; false if out of bounds. */
    bool read_u8(std::uint8_t* out) {
        if (!out || offset >= size) return false;
        *out = data[offset++];
        return true;
    }

    /** Read a little-endian 32-bit value; false if out of bounds. */
    bool read_u32(std::uint32_t* out) {
        if (!out || offset > size || size - offset < 4) return false;
        *out = static_cast<std::uint32_t>(data[offset]) |
               (static_cast<std::uint32_t>(data[offset + 1]) << 8) |
               (static_cast<std::uint32_t>(data[offset + 2]) << 16) |
               (static_cast<std::uint32_t>(data[offset + 3]) << 24);
        offset += 4;
        return true;
    }

    /** Read a little-endian 64-bit value; false if out of bounds. */
    bool read_u64(std::uint64_t* out) {
        if (!out || offset > size || size - offset < 8) return false;
        *out = static_cast<std::uint64_t>(data[offset]) |
               (static_cast<std::uint64_t>(data[offset + 1]) << 8) |
               (static_cast<std::uint64_t>(data[offset + 2]) << 16) |
               (static_cast<std::uint64_t>(data[offset + 3]) << 24) |
               (static_cast<std::uint64_t>(data[offset + 4]) << 32) |
               (static_cast<std::uint64_t>(data[offset + 5]) << 40) |
               (static_cast<std::uint64_t>(data[offset + 6]) << 48) |
               (static_cast<std::uint64_t>(data[offset + 7]) << 56);
        offset += 8;
        return true;
    }

    /** Read exactly @p len raw bytes into @p out as a string; false if out of bounds. */
    bool read_string(std::uint32_t len, std::string* out) {
        if (!out || offset > size || len > size - offset) return false;
        out->assign(reinterpret_cast<const char*>(data + offset), len);
        offset += len;
        return true;
    }
};

/** @brief Compute the product of tensor dimensions with overflow protection.
 *  @param dims Dimension sizes; a zero dimension yields a total of 0.
 *  @param total Output element count.
 *  @return False on multiplication overflow or null @p total, true otherwise. */
bool compute_total_elements(const std::vector<std::uint64_t>& dims, std::uint64_t* total) {
    if (!total) return false;
    std::uint64_t value = 1;
    for (std::uint64_t dim : dims) {
        if (dim == 0) {
            value = 0;
            break;
        }
        if (value > UINT64_MAX / dim) return false;
        value *= dim;
    }
    *total = value;
    return true;
}

/** @brief Serialize a set of named tensors to a checkpoint file.
 *  Writes the ESKM magic, format version, record count, then each tensor's
 *  name, dimensions, dtype and float64 element bits, ending with a trailing
 *  CRC-32 of the payload.
 *  @param path Destination file path.
 *  @param records Named tensor views to serialize.
 *  @return True if the file was written completely, false on any error. */
bool write_checkpoint(const char* path, const std::vector<TensorRecordView>& records) {
    if (!path) return false;
    /* Every ESKM write — tensor-save and model-save alike — passes here, so
     * this is where the "file-write" capability is required. */
    if (!eshkol_capability_require("file-write")) return false;

    const int mode = eskm_v2_mode();
    if (mode < 0) return false;
    if (mode == 2) {
        eskm_v2_backend_limits limits = ESKM_V2_BACKEND_DEFAULT;
        if (eshkol_get_limits()->max_tensor_elements < limits.elements)
            limits.elements = eshkol_get_limits()->max_tensor_elements;
        eskm_v2_budget budget{};
        budget.wire_bytes = 28;
        for (const auto& record : records) {
            std::uint64_t total;
            if (!record.tensor ||
                (record.tensor->num_dimensions && !record.tensor->dimensions) ||
                !eskm_v2_account(&budget, &limits, record.name.size(), record.tensor->num_dimensions,
                                 record.tensor->dimensions, &total) ||
                total != record.tensor->total_elements || (total && !record.tensor->elements)) return false;
        }
    }
    FileWriter writer(path);
    if (!writer.good()) return false;

    if (!writer.write_bytes(kMagic.data(), kMagic.size())) return false;
    if (!writer.write_u32(mode == 2 ? 2 : kFormatVersion)) return false;
    if (!writer.write_u32(static_cast<std::uint32_t>(records.size()))) return false;
    if (!writer.write_u32(0)) return false;
    if (mode == 2 && !writer.write_u64(0)) return false; // Canonical absent annotations.

    for (const TensorRecordView& record : records) {
        if (!record.tensor) return false;
        if (record.name.size() > UINT32_MAX) return false;

        if (!writer.write_u32(static_cast<std::uint32_t>(record.name.size()))) return false;
        if (!writer.write_bytes(record.name.data(), record.name.size())) return false;
        if (record.tensor->num_dimensions > UINT32_MAX) return false;
        if (!writer.write_u32(static_cast<std::uint32_t>(record.tensor->num_dimensions))) return false;
        for (std::uint64_t i = 0; i < record.tensor->num_dimensions; ++i) {
            if (!writer.write_u64(record.tensor->dimensions ? record.tensor->dimensions[i] : 0)) return false;
        }
        if (!writer.write_u8(kDTypeFloat64)) return false;
        for (std::uint64_t i = 0; i < record.tensor->total_elements; ++i) {
            const std::uint64_t bits = std::bit_cast<std::uint64_t>(record.tensor->elements[i]);
            if (!writer.write_u64(bits)) return false;
        }
    }

    return writer.write_u32(writer.crc(), false) && writer.commit();
}

/** @brief Read and validate a checkpoint file into parsed tensor records.
 *  Verifies the trailing CRC-32, magic bytes, format version, and structural
 *  bounds before populating @p records.
 *  @param path Source file path.
 *  @param records Output vector of parsed records.
 *  @return True on a fully consumed, valid file; false on any corruption or mismatch. */
bool parse_checkpoint(const char* path, std::vector<ParsedTensorRecord>* records,
                      std::size_t* staging_bytes = nullptr) {
    if (staging_bytes) *staging_bytes = 0;
    if (!path || !records) return false;

    /* A malformed header can advertise billions of records/dimensions. Keep
     * allocations derived from those fields bounded by bytes that are
     * actually present, and turn allocation failures into the documented
     * load failure rather than letting malformed input escape as a crash. */
    try {

    std::vector<std::uint8_t> bytes;
    if (!read_file(path, &bytes) || bytes.size() < 16) return false;

    const std::size_t payload_size = bytes.size() - 4;
    BufferReader footer{bytes.data() + payload_size, 4, 0};
    std::uint32_t stored_crc = 0;
    if (!footer.read_u32(&stored_crc)) return false;

    const std::uint32_t computed_crc = crc32_update(0, bytes.data(), payload_size);
    if (stored_crc != computed_crc) return false;

    BufferReader reader{bytes.data(), payload_size, 0};
    std::array<std::uint8_t, 4> magic{};
    for (std::uint8_t& byte : magic) {
        if (!reader.read_u8(&byte)) return false;
    }
    if (magic != kMagic) return false;

    std::uint32_t version = 0;
    std::uint32_t tensor_count = 0;
    std::uint32_t flags = 0;
    if (!reader.read_u32(&version) || !reader.read_u32(&tensor_count) || !reader.read_u32(&flags)) {
        return false;
    }
    if (version == 2) {
#ifdef ESHKOL_ENABLE_EXPERIMENTAL_ESKM_V2
        eskm_v2_backend_limits limits = ESKM_V2_BACKEND_DEFAULT;
        if (eshkol_get_limits()->max_tensor_elements < limits.elements)
            limits.elements = eshkol_get_limits()->max_tensor_elements;
        eskm_v2_result parsed;
        eskm_v2_budget budget;
        if (eskm_v2_mode() <= 0 ||
            !eskm_v2_backend_admit(bytes.data(), bytes.size(), &limits, &parsed, &budget)) return false;
        reader.offset = static_cast<std::size_t>(parsed.records_offset);
        if (staging_bytes) *staging_bytes = static_cast<std::size_t>(budget.materialized_bytes + 64);
#else
        return false;
#endif
    } else if (flags != 0 || version != kFormatVersion) return false;

    records->clear();
    if (reader.offset > reader.size ||
        tensor_count > (reader.size - reader.offset) / 9) return false;
    records->reserve(tensor_count);
    for (std::uint32_t i = 0; i < tensor_count; ++i) {
        ParsedTensorRecord record;
        std::uint32_t name_len = 0;
        if (!reader.read_u32(&name_len) || !reader.read_string(name_len, &record.name)) return false;
        if (!reader.read_u32(&record.ndims)) return false;

        if (reader.offset > reader.size || reader.size - reader.offset < 1 ||
            record.ndims > (reader.size - reader.offset - 1) / sizeof(std::uint64_t)) {
            return false;
        }
        record.dims.resize(record.ndims);
        for (std::uint32_t dim = 0; dim < record.ndims; ++dim) {
            if (!reader.read_u64(&record.dims[dim])) return false;
        }

        std::uint8_t dtype = 0;
        if (!reader.read_u8(&dtype) || dtype != kDTypeFloat64) return false;

        std::uint64_t total_elements = 0;
        if (!compute_total_elements(record.dims, &total_elements)) return false;
        if (total_elements > SIZE_MAX / sizeof(std::uint64_t)) return false;
        if (reader.offset > reader.size ||
            total_elements > (reader.size - reader.offset) / sizeof(std::uint64_t)) {
            return false;
        }
        record.element_bits.resize(static_cast<std::size_t>(total_elements));
        for (std::uint64_t elem = 0; elem < total_elements; ++elem) {
            if (!reader.read_u64(&record.element_bits[static_cast<std::size_t>(elem)])) return false;
        }

        records->push_back(std::move(record));
    }

    const bool valid = reader.offset == reader.size;
    return valid;
    } catch (const std::exception&) {
        return false;
    } catch (...) {
        return false;
    }
}

/** Report a rejected checkpoint without exposing parser internals to callers. */
void report_checkpoint_failure(const char* operation, const char* path) {
    std::fprintf(stderr,
                 "ERROR: %s: invalid or unreadable ESKM checkpoint '%s'\n",
                 operation ? operation : "checkpoint-load", path ? path : "<null>");
}

/** @brief Materialize an arena-allocated tensor from a parsed checkpoint record.
 *  Allocates the tensor header, dimension array and element storage, then copies
 *  dimensions and reinterprets the stored bit patterns as elements.
 *  @param arena Arena to allocate from.
 *  @param record Parsed record describing dimensions and element bits.
 *  @param out Receives the newly allocated tensor.
 *  @return True on success; false on null args or allocation/overflow failure. */
bool tensor_from_record(arena_t* arena, const ParsedTensorRecord& record, eshkol_tensor_t** out) {
    if (!arena || !out) return false;
    std::uint64_t total_elements = 0;
    if (!compute_total_elements(record.dims, &total_elements)) return false;

    eshkol_tensor_t* tensor = arena_allocate_tensor_with_header(arena);
    if (!tensor) return false;
    tensor->num_dimensions = record.ndims;
    tensor->total_elements = total_elements;
    if (record.ndims > 0) {
        tensor->dimensions = static_cast<std::uint64_t*>(
            arena_allocate_aligned(arena, static_cast<std::size_t>(record.ndims) * sizeof(std::uint64_t), 64));
        if (!tensor->dimensions) return false;
    }
    if (total_elements > 0) {
        if (total_elements > SIZE_MAX / sizeof(std::int64_t)) return false;
        tensor->elements = static_cast<std::int64_t*>(
            arena_allocate_aligned(arena, total_elements * sizeof(std::int64_t), 64));
        if (!tensor->elements) return false;
    }
    for (std::uint32_t i = 0; i < record.ndims; ++i) {
        tensor->dimensions[i] = record.dims[i];
    }
    for (std::size_t i = 0; i < record.element_bits.size(); ++i) {
        tensor->elements[i] = std::bit_cast<std::int64_t>(record.element_bits[i]);
    }
    *out = tensor;
    return true;
}

/* A failed experimental materialization frees its private bounded arena.
 * Splicing into the ordinary block chain preserves scope/region ownership.
 * Bounded destinations cannot adopt extra capacity and deliberately refuse v2. */
class CheckpointArena {
public:
    CheckpointArena(arena_t* destination, std::size_t bytes) : destination_(destination) {
        arena_ = bytes ? (destination && !destination->bounded ? arena_create_bounded(bytes) : nullptr)
                       : destination;
    }
    ~CheckpointArena() { if (arena_ && arena_ != destination_) arena_destroy(arena_); }
    arena_t* get() const { return arena_; }
    void commit() {
        if (!arena_ || arena_ == destination_) return;
        arena_lock(destination_);
        arena_block_t* tail = arena_->current_block;
        while (tail->next) tail = tail->next;
        tail->next = destination_->current_block;
        destination_->current_block = arena_->current_block;
        destination_->total_allocated += arena_->total_allocated;
        arena_->current_block = nullptr;
        arena_->total_allocated = 0;
        arena_chain_changed(destination_);
        arena_chain_changed(arena_);
        arena_unlock(destination_);
    }
private:
    arena_t* destination_;
    arena_t* arena_;
};

/** @brief Extract named-tensor records from an Eshkol association list.
 *  Walks a proper list of (name . tensor) pairs, validating that each name is a
 *  string/symbol and each value is a tensor.
 *  @param list_value Tagged value expected to be a list of (name . tensor) pairs.
 *  @param out Receives one TensorRecordView per entry.
 *  @return True only if the whole list is well-formed and NULL-terminated. */
bool extract_model_entries(const eshkol_tagged_value_t* list_value, std::vector<TensorRecordView>* out) {
    if (!list_value || !out) return false;
    out->clear();
    const int mode = eskm_v2_mode();
    if (mode < 0) return false;

    eshkol_tagged_value_t current = *list_value;
    while (is_pair(current)) {
        if (mode == 2 && out->size() >= ESKM_V2_BACKEND_RECORDS) return false;
        const eshkol_tagged_value_t entry_value = pair_car(current);
        if (!is_pair(entry_value)) return false;

        const eshkol_tagged_value_t name_value = pair_car(entry_value);
        const eshkol_tagged_value_t tensor_value = pair_cdr(entry_value);
        const char* name = tagged_c_string(&name_value);
        if (!name || !tagged_is_tensor(&tensor_value)) return false;
        if (mode == 2) {
            const auto bytes = ESHKOL_GET_HEADER(name)->size;
            if (!bytes || bytes > ESKM_V2_BACKEND_NAME + 1 ||
                std::memchr(name, 0, bytes) != name + bytes - 1) return false;
        }

        out->push_back(TensorRecordView{
            .name = name,
            .tensor = reinterpret_cast<const eshkol_tensor_t*>(tensor_value.data.ptr_val),
        });
        current = pair_cdr(current);
    }

    return current.type == ESHKOL_VALUE_NULL;
}

/** @brief Allocate an Eshkol string in @p arena and wrap it as a heap-pointer tagged value.
 *  @return True on success; false on null args or allocation failure. */
bool make_string_value(arena_t* arena, std::string_view text, eshkol_tagged_value_t* out) {
    if (!arena || !out) return false;
    char* buffer = arena_allocate_string_with_header(arena, text.size());
    if (!buffer) return false;
    if (!text.empty()) std::memcpy(buffer, text.data(), text.size());
    buffer[text.size()] = '\0';
    *out = make_heap_ptr(buffer);
    return true;
}

/** @brief Allocate a cons cell (@p car . @p cdr) in @p arena and return it as a tagged value.
 *  @return True on success; false on null args or allocation failure. */
bool prepend_list_node(arena_t* arena,
                       const eshkol_tagged_value_t& car,
                       const eshkol_tagged_value_t& cdr,
                       eshkol_tagged_value_t* out) {
    if (!arena || !out) return false;
    arena_tagged_cons_cell_t* cell = arena_allocate_cons_with_header(arena);
    if (!cell) return false;
    arena_tagged_cons_set_tagged_value(cell, false, &car);
    arena_tagged_cons_set_tagged_value(cell, true, &cdr);
    *out = make_heap_ptr(cell);
    return true;
}

/** @brief Build an Eshkol association list of (name . tensor) pairs from parsed records.
 *  Iterates records in reverse so the resulting list preserves original order.
 *  @param arena Arena to allocate tensors, strings and cons cells from.
 *  @param records Parsed records to convert.
 *  @param result Receives the head of the constructed list.
 *  @return True on success; false on null args or any allocation failure. */
bool build_model_list(arena_t* arena,
                      const std::vector<ParsedTensorRecord>& records,
                      eshkol_tagged_value_t* result) {
    if (!arena || !result) return false;

    eshkol_tagged_value_t list = make_null();
    for (auto it = records.rbegin(); it != records.rend(); ++it) {
        eshkol_tensor_t* tensor = nullptr;
        if (!tensor_from_record(arena, *it, &tensor)) return false;

        eshkol_tagged_value_t name_value;
        if (!make_string_value(arena, it->name, &name_value)) return false;
        const eshkol_tagged_value_t tensor_value = make_heap_ptr(tensor);

        eshkol_tagged_value_t pair_value;
        if (!prepend_list_node(arena, name_value, tensor_value, &pair_value)) return false;
        if (!prepend_list_node(arena, pair_value, list, &list)) return false;
    }

    *result = list;
    return true;
}

} // namespace

/** @brief Save a single tensor to a checkpoint file (Scheme `tensor-save`).
 *  @param arena Unused (kept for ABI uniformity).
 *  @param path_tv Tagged string/symbol destination path.
 *  @param tensor_tv Tagged tensor to persist.
 *  @param result Receives a boolean tagged value: true on success, false otherwise. */
extern "C" void eshkol_tensor_save_tagged(arena_t* arena,
                                           const eshkol_tagged_value_t* path_tv,
                                           const eshkol_tagged_value_t* tensor_tv,
                                           eshkol_tagged_value_t* result) {
    (void)arena;
    if (!result) return;
    *result = make_bool(false);

    const char* path = tagged_c_string(path_tv);
    if (!path || !tagged_is_tensor(tensor_tv)) return;

    const auto* tensor = reinterpret_cast<const eshkol_tensor_t*>(tensor_tv->data.ptr_val);
    *result = make_bool(write_checkpoint(path, {{"", tensor}}));
}

/** @brief Load a single-tensor checkpoint (Scheme `tensor-load`).
 *  @param arena Arena to allocate the reconstructed tensor in.
 *  @param path_tv Tagged string/symbol source path.
 *  @param result Receives a heap-pointer tagged tensor, or NULL on any failure. */
extern "C" void eshkol_tensor_load_tagged(arena_t* arena,
                                           const eshkol_tagged_value_t* path_tv,
                                           eshkol_tagged_value_t* result) {
    if (!result) return;
    *result = make_null();

    const char* path = tagged_c_string(path_tv);
    if (!arena || !path) return;

    std::vector<ParsedTensorRecord> records;
    std::size_t staging_bytes = 0;
    if (!parse_checkpoint(path, &records, &staging_bytes)) {
        report_checkpoint_failure("tensor-load", path);
        return;
    }
    if (records.size() != 1) {
        std::fprintf(stderr,
                     "ERROR: tensor-load: ESKM checkpoint must contain exactly one tensor\n");
        return;
    }

    eshkol_tensor_t* tensor = nullptr;
    CheckpointArena transaction(arena, staging_bytes);
    if (!tensor_from_record(transaction.get(), records.front(), &tensor)) return;
    transaction.commit();
    *result = make_heap_ptr(tensor);
}

/* ═══════════════════════════════════════════════════════════════════
 * Normalization (batch-norm / layer-norm) — numeric path
 *
 * Single robust implementation shared by both norms. It decodes gamma and
 * beta from tagged values so it transparently handles BOTH a scalar
 * (broadcast to every feature) and a per-feature tensor. The previous
 * codegen extracted gamma/beta with unpackDouble() which reinterpreted a
 * TENSOR pointer's bits as a scalar double (→ garbage denormals), and the
 * 5-arg axis path passed those scalars to eshkol_xla_normalize which expected
 * `const double*` pointers (→ SIGSEGV on wild dereference). Centralizing the
 * decode here fixes both.
 *
 * Grouping mirrors emitTensorADNormalizeDispatch exactly so the numeric and
 * autodiff paths agree:
 *   group_count = total / group_len
 *   for each group g: inner = g % inner_stride, outer = g / inner_stride,
 *   base = outer*group_len*inner_stride + inner; element k of the group is at
 *   base + k*inner_stride. gamma/beta are indexed by k (the feature position).
 * ═══════════════════════════════════════════════════════════════════ */
namespace {

/* Decode a tagged value used as gamma/beta into either a scalar broadcast
 * value or a pointer to a tensor's element array. */
struct NormParam {
    const int64_t* elems = nullptr;  /* non-null => per-feature tensor bits */
    int64_t        len   = 0;        /* number of tensor elements */
    int64_t        rank  = 0;        /* tensor rank, when elems is non-null */
    double         scalar = 0.0;     /* used when elems == nullptr */
};

/** @brief Decode a gamma/beta tagged value into a NormParam.
 *  A tensor becomes a per-feature element pointer; a scalar double/int becomes a
 *  broadcast scalar; anything else falls back to @p dflt. */
NormParam decode_norm_param(const eshkol_tagged_value_t* tv, double dflt) {
    NormParam p;
    p.scalar = dflt;
    if (!tv) return p;
    if (tagged_is_tensor(tv)) {
        const auto* t = reinterpret_cast<const eshkol_tensor_t*>(tv->data.ptr_val);
        if (t && t->elements && t->total_elements > 0) {
            p.elems = t->elements;
            p.len = static_cast<int64_t>(t->total_elements);
            p.rank = static_cast<int64_t>(t->num_dimensions);
        }
        return p;
    }
    const uint8_t base = tv->type & 0x3F;
    if (base == ESHKOL_VALUE_DOUBLE) {
        p.scalar = tv->data.double_val;
    } else if (base == ESHKOL_VALUE_INT64) {
        p.scalar = static_cast<double>(tv->data.int_val);
    }
    return p;
}

/** Fetch the gamma/beta value for feature index @p k: per-feature element
 *  (broadcasting a single element) or the scalar fallback. */
inline double norm_param_at(const NormParam& p, int64_t k) {
    if (p.elems) {
        int64_t idx = (p.len == 1) ? 0 : k;
        return std::bit_cast<double>(p.elems[idx]);
    }
    return p.scalar;
}

} // namespace

/** @brief Apply grouped batch-/layer-normalization to a tensor (numeric path).
 *  For each group defined by @p group_len and @p inner_stride, normalizes to zero
 *  mean and unit variance (stabilized by @p epsilon), then scales/shifts by gamma
 *  and beta (each either a broadcast scalar or a per-feature tensor). See the
 *  block comment above for the grouping/indexing convention shared with the AD path.
 *  @return A newly arena-allocated result tensor, or NULL on invalid input/allocation. */
extern "C" void* eshkol_tensor_normalize_apply(
    arena_t* arena,
    const eshkol_tagged_value_t* input_tv,
    int64_t group_len,
    int64_t inner_stride,
    const eshkol_tagged_value_t* gamma_tv,
    const eshkol_tagged_value_t* beta_tv,
    double epsilon) {
    if (!arena || !input_tv || !tagged_is_tensor(input_tv)) return nullptr;
    const auto* in = reinterpret_cast<const eshkol_tensor_t*>(input_tv->data.ptr_val);
    if (!in || !eshkol_tensor_metadata_valid(
                   reinterpret_cast<const int64_t*>(in->dimensions),
                   static_cast<int64_t>(in->num_dimensions), in->elements,
                   static_cast<int64_t>(in->total_elements))) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "layer/batch-norm: invalid input tensor metadata");
        return nullptr;
    }

    const int64_t total = static_cast<int64_t>(in->total_elements);
    const int64_t rank = static_cast<int64_t>(in->num_dimensions);
    if (total <= 0) return nullptr;
    if (group_len <= 0) group_len = total;
    if (inner_stride <= 0) inner_stride = 1;
    if (group_len > total) group_len = total;
    if (total % group_len != 0) return nullptr;  /* malformed grouping */

    eshkol_tensor_t* out = arena_allocate_tensor_full(
        arena, static_cast<uint64_t>(rank), static_cast<uint64_t>(total));
    if (!out || !out->elements) return nullptr;
    for (int64_t i = 0; i < rank; i++) out->dimensions[i] = in->dimensions[i];

    NormParam gamma = decode_norm_param(gamma_tv, 1.0);
    NormParam beta  = decode_norm_param(beta_tv, 0.0);
    for (const NormParam* param : {&gamma, &beta}) {
        if (param->elems && param->rank != 1) {
            eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                                 "layer/batch-norm: parameter must be scalar or rank-1");
            return nullptr;
        }
        if (param->elems && param->len != 1 && param->len != group_len) {
            eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                                 "layer/batch-norm: parameter length must be 1 or the feature length");
            return nullptr;
        }
    }

    const int64_t* src = in->elements;
    int64_t* dst = out->elements;
    const int64_t group_count = total / group_len;
    const double count = static_cast<double>(group_len);

    for (int64_t g = 0; g < group_count; g++) {
        const int64_t inner = group_len == 0 ? 0 : (g % inner_stride);
        const int64_t outer = g / inner_stride;
        const int64_t base = outer * group_len * inner_stride + inner;

        double mean = 0.0;
        for (int64_t k = 0; k < group_len; k++) {
            mean += std::bit_cast<double>(src[base + k * inner_stride]);
        }
        mean /= count;
        double var = 0.0;
        for (int64_t k = 0; k < group_len; k++) {
            double d = std::bit_cast<double>(src[base + k * inner_stride]) - mean;
            var += d * d;
        }
        var /= count;
        const double inv_std = 1.0 / std::sqrt(var + epsilon);
        for (int64_t k = 0; k < group_len; k++) {
            const int64_t idx = base + k * inner_stride;
            double norm = (std::bit_cast<double>(src[idx]) - mean) * inv_std;
            double val = norm_param_at(gamma, k) * norm + norm_param_at(beta, k);
            dst[idx] = std::bit_cast<int64_t>(val);
        }
    }
    return out;
}

/* Elementwise application of a scalar libm unary function across a tensor.
 * Backs the tensor-operand path of the scalar math builtins (sin/cos/tanh/…):
 * previously those reinterpreted a tensor pointer as a scalar double and
 * returned a silently-wrong scalar. op codes mirror codegenMathFunction. */
extern "C" void* eshkol_tensor_map_libm(arena_t* arena,
                                        const eshkol_tagged_value_t* in_tv,
                                        int32_t op) {
    if (!arena || !in_tv || !tagged_is_tensor(in_tv)) return nullptr;
    const auto* in = reinterpret_cast<const eshkol_tensor_t*>(in_tv->data.ptr_val);
    if (!in || !in->elements) return nullptr;

    const int64_t total = static_cast<int64_t>(in->total_elements);
    const int64_t rank = static_cast<int64_t>(in->num_dimensions);
    if (total <= 0) return nullptr;

    eshkol_tensor_t* out = arena_allocate_tensor_full(
        arena, static_cast<uint64_t>(rank), static_cast<uint64_t>(total));
    if (!out || !out->elements) return nullptr;
    for (int64_t i = 0; i < rank; i++) out->dimensions[i] = in->dimensions[i];

    for (int64_t i = 0; i < total; i++) {
        double x = std::bit_cast<double>(in->elements[i]);
        double y;
        switch (op) {
            case 0:  y = std::sin(x);   break;
            case 1:  y = std::cos(x);   break;
            case 2:  y = std::tan(x);   break;
            case 3:  y = std::asin(x);  break;
            case 4:  y = std::acos(x);  break;
            case 5:  y = std::atan(x);  break;
            case 6:  y = std::sinh(x);  break;
            case 7:  y = std::cosh(x);  break;
            case 8:  y = std::tanh(x);  break;
            case 9:  y = std::asinh(x); break;
            case 10: y = std::acosh(x); break;
            case 11: y = std::atanh(x); break;
            case 12: y = std::exp(x);   break;
            case 13: y = std::exp2(x);  break;
            case 14: y = std::log(x);   break;
            case 15: y = std::log2(x);  break;
            case 16: y = std::log10(x); break;
            case 17: y = std::sqrt(x);  break;
            case 18: y = std::cbrt(x);  break;
            case 19: y = std::fabs(x);  break;
            case 20: y = std::floor(x); break;
            case 21: y = std::ceil(x);  break;
            case 22: y = std::trunc(x); break;
            case 23: y = std::rint(x);  break;  /* round half to even */
            default: y = x;             break;
        }
        out->elements[i] = std::bit_cast<int64_t>(y);
    }
    return out;
}

/* Elementwise tensor ^ scalar. tensor-pow's SIMD path requires a tensor
 * exponent; this backs the scalar-exponent broadcast so `(tensor-pow t 2.0)`
 * works instead of raising a spurious "expected tensor" type error. */
extern "C" void* eshkol_tensor_pow_scalar(arena_t* arena,
                                          const eshkol_tagged_value_t* base_tv,
                                          double exponent) {
    if (!arena || !base_tv || !tagged_is_tensor(base_tv)) return nullptr;
    const auto* in = reinterpret_cast<const eshkol_tensor_t*>(base_tv->data.ptr_val);
    if (!in || !in->elements) return nullptr;

    const int64_t total = static_cast<int64_t>(in->total_elements);
    const int64_t rank = static_cast<int64_t>(in->num_dimensions);
    if (total <= 0) return nullptr;

    eshkol_tensor_t* out = arena_allocate_tensor_full(
        arena, static_cast<uint64_t>(rank), static_cast<uint64_t>(total));
    if (!out || !out->elements) return nullptr;
    for (int64_t i = 0; i < rank; i++) out->dimensions[i] = in->dimensions[i];
    for (int64_t i = 0; i < total; i++) {
        double x = std::bit_cast<double>(in->elements[i]);
        out->elements[i] = std::bit_cast<int64_t>(std::pow(x, exponent));
    }
    return out;
}

/** @brief Save a whole model (Scheme `model-save`) to a checkpoint file.
 *  @param arena Unused (kept for ABI uniformity).
 *  @param path_tv Tagged string/symbol destination path.
 *  @param entries_tv Tagged association list of (name . tensor) pairs.
 *  @param result Receives a boolean tagged value: true on success, false otherwise. */
extern "C" void eshkol_model_save_tagged(arena_t* arena,
                                          const eshkol_tagged_value_t* path_tv,
                                          const eshkol_tagged_value_t* entries_tv,
                                          eshkol_tagged_value_t* result) {
    (void)arena;
    if (!result) return;
    *result = make_bool(false);

    const char* path = tagged_c_string(path_tv);
    if (!path) return;

    try {
        std::vector<TensorRecordView> entries;
        if (!extract_model_entries(entries_tv, &entries)) return;
        *result = make_bool(write_checkpoint(path, entries));
    } catch (const std::exception&) {
        *result = make_bool(false);
    }
}

/** @brief Load a whole model (Scheme `model-load`) from a checkpoint file.
 *  @param arena Arena to allocate the reconstructed tensors and list in.
 *  @param path_tv Tagged string/symbol source path.
 *  @param result Receives an association list of (name . tensor) pairs, or NULL on failure. */
extern "C" void eshkol_model_load_tagged(arena_t* arena,
                                          const eshkol_tagged_value_t* path_tv,
                                          eshkol_tagged_value_t* result) {
    if (!result) return;
    *result = make_null();

    const char* path = tagged_c_string(path_tv);
    if (!arena || !path) return;

    std::vector<ParsedTensorRecord> records;
    std::size_t staging_bytes = 0;
    if (!parse_checkpoint(path, &records, &staging_bytes)) {
        report_checkpoint_failure("model-load", path);
        return;
    }
    CheckpointArena transaction(arena, staging_bytes);
    if (!build_model_list(transaction.get(), records, result)) {
        *result = make_null();
        return;
    }
    transaction.commit();
}
