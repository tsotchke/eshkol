/**
 * @file training_checkpoint.cpp
 * @brief Implementation of the S9 training checkpoint: an ESKM tensor-list
 *        payload plus a text manifest sidecar, both published atomically.
 *
 * See inc/eshkol/ml/training_checkpoint.h for the format rationale.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include "eshkol/ml/training_checkpoint.h"

#include "../core/model_io_atomic.h"

#include <cinttypes>
#include <charconv>
#include <cerrno>
#include <map>
#include <sstream>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr char kMagic[4] = {'E', 'S', 'K', 'M'};
constexpr uint32_t kFormatVersion = 1;
constexpr uint8_t kDTypeFloat64 = 0;

/** One named tensor view into a caller-owned buffer -- no copy. */
struct NamedTensor {
    const char* name;
    const double* data;
    int64_t elements;
};

/** CRC-32 (IEEE 802.3), matching lib/core/model_io.cpp's checksum exactly so
 *  a training checkpoint is byte-for-byte the same container a model-load
 *  reader already validates. */
uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

/** Thin atomic-write wrapper over model_io_atomic.h, tracking a running CRC
 *  exactly like model_io.cpp's FileWriter (duplicated rather than shared
 *  because that class is private to model_io.cpp's anonymous namespace; both
 *  copies write the identical wire format). */
class Writer {
public:
    explicit Writer(const char* path) { ok_ = eshkol_atomic_checkpoint_begin(&file_, path) != 0; }
    ~Writer() { eshkol_atomic_checkpoint_abort(&file_); }

    bool good() const { return file_.stream != nullptr && ok_; }
    uint32_t crc() const { return crc_; }

    bool bytes(const void* data, size_t size, bool in_crc = true) {
        if (!good()) return false;
        if (size != 0 && eshkol_atomic_checkpoint_write(&file_, data, size) != size) {
            ok_ = false;
            return false;
        }
        if (in_crc && size != 0) crc_ = crc32_update(crc_, static_cast<const uint8_t*>(data), size);
        return true;
    }
    bool u8(uint8_t v, bool in_crc = true) { return bytes(&v, 1, in_crc); }
    bool u32(uint32_t v, bool in_crc = true) {
        uint8_t b[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
        return bytes(b, 4, in_crc);
    }
    bool u64(uint64_t v, bool in_crc = true) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = uint8_t(v >> (8 * i));
        return bytes(b, 8, in_crc);
    }
    bool commit() {
        if (!good()) return false;
        ok_ = eshkol_atomic_checkpoint_commit(&file_) != 0;
        return ok_;
    }

private:
    eshkol_atomic_checkpoint_file_t file_{};
    bool ok_ = false;
    uint32_t crc_ = 0;
};

bool read_file(const char* path, std::vector<uint8_t>* out) {
    if (!path || !out) return false;
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return false; }
    long size = std::ftell(f);
    if (size < 0 || std::fseek(f, 0, SEEK_SET) != 0) { std::fclose(f); return false; }
    out->assign(static_cast<size_t>(size), 0);
    if (size > 0 && std::fread(out->data(), 1, out->size(), f) != out->size()) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    return true;
}

/** The eight named tensors that make up the training state, in a fixed
 *  order both save and load agree on. Names match the shapes documented in
 *  mixed_curvature_step.h so the payload reads sensibly through the generic
 *  `(model-load path)` builtin too. */
std::vector<NamedTensor> build_records(const EshkolMixedCurvatureShape& s,
                                       const EshkolMixedCurvatureParams* p,
                                       const EshkolMixedCurvatureMoments* m,
                                       const double* step_slot,
                                       const double* curvature_slot,
                                       const double* seed_slot,
                                       const double* hyper_slots, const double* dtype_slot) {
    int64_t w_n = eshkol_mixed_curvature_w_elements(s);
    int64_t p_n = eshkol_mixed_curvature_p_elements(s);
    return {
        {"w", p->w, w_n},
        {"p_hyp", p->p_hyp, p_n},
        {"p_sph", p->p_sph, p_n},
        {"p_euc", p->p_euc, p_n},
        {"m_w", m->m_w, w_n},     {"v_w", m->v_w, w_n},
        {"m_hyp", m->m_hyp, p_n}, {"v_hyp", m->v_hyp, p_n},
        {"m_sph", m->m_sph, p_n}, {"v_sph", m->v_sph, p_n},
        {"m_euc", m->m_euc, p_n}, {"v_euc", m->v_euc, p_n},
        {"step", step_slot, 1},
        {"curvature", curvature_slot, 1},
        {"seed", seed_slot, 1},
        {"hyperparameters", hyper_slots, 10},
        {"dtype_policy", dtype_slot, 1},
    };
}

/** Writes the ESKM payload; returns the payload's own trailing CRC-32 (0 on
 *  any failure, which the caller distinguishes from an actual all-zero CRC
 *  by checking the writer's success separately). */
bool write_payload(const char* path, const std::vector<NamedTensor>& records, uint32_t* out_crc) {
    Writer w(path);
    if (!w.good()) return false;
    if (!w.bytes(kMagic, 4)) return false;
    if (!w.u32(kFormatVersion)) return false;
    if (!w.u32(static_cast<uint32_t>(records.size()))) return false;
    if (!w.u32(0)) return false; /* flags, reserved -- unused, matches model_io.cpp */

    for (const NamedTensor& r : records) {
        if (!r.data && r.elements != 0) return false;
        size_t name_len = std::strlen(r.name);
        if (!w.u32(static_cast<uint32_t>(name_len))) return false;
        if (!w.bytes(r.name, name_len)) return false;
        if (!w.u32(1)) return false; /* ndims: every record here is a flat 1-D vector */
        if (!w.u64(static_cast<uint64_t>(r.elements))) return false;
        if (!w.u8(kDTypeFloat64)) return false;
        for (int64_t i = 0; i < r.elements; ++i) {
            uint64_t bits;
            std::memcpy(&bits, &r.data[i], sizeof(bits));
            if (!w.u64(bits)) return false;
        }
    }

    if (!w.u32(w.crc(), false)) return false;
    if (out_crc) *out_crc = w.crc();
    return w.commit();
}

struct ParsedRecord {
    std::string name;
    std::vector<double> values;
};

/** Parses (and CRC-validates) an ESKM payload written by write_payload().
 *  Accepts any record shape (not just the 1-D vectors this module writes) so
 *  it stays compatible with anything model_io.cpp itself produced. */
bool parse_payload(const char* path, std::vector<ParsedRecord>* out, uint32_t* out_stored_crc) {
    std::vector<uint8_t> bytes;
    if (!read_file(path, &bytes) || bytes.size() < 16) return false;

    size_t payload_size = bytes.size() - 4;
    uint32_t stored_crc = uint32_t(bytes[payload_size]) | (uint32_t(bytes[payload_size + 1]) << 8) |
                          (uint32_t(bytes[payload_size + 2]) << 16) | (uint32_t(bytes[payload_size + 3]) << 24);
    uint32_t computed_crc = crc32_update(0, bytes.data(), payload_size);
    if (stored_crc != computed_crc) return false;
    if (out_stored_crc) *out_stored_crc = stored_crc;

    size_t off = 0;
    auto need = [&](size_t n) { return off <= payload_size && n <= payload_size - off; };
    if (!need(4) || std::memcmp(bytes.data(), kMagic, 4) != 0) return false;
    off += 4;
    auto rd_u32 = [&]() -> uint32_t {
        uint32_t v = uint32_t(bytes[off]) | (uint32_t(bytes[off + 1]) << 8) |
                    (uint32_t(bytes[off + 2]) << 16) | (uint32_t(bytes[off + 3]) << 24);
        off += 4;
        return v;
    };
    auto rd_u64 = [&]() -> uint64_t {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= uint64_t(bytes[off + i]) << (8 * i);
        off += 8;
        return v;
    };

    if (!need(12)) return false;
    uint32_t version = rd_u32();
    uint32_t count = rd_u32();
    (void)rd_u32(); /* flags */
    if (version != kFormatVersion) return false;

    out->clear();
    if (count > payload_size / 17) return false;
    out->reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        if (!need(4)) return false;
        uint32_t name_len = rd_u32();
        if (!need(name_len)) return false;
        ParsedRecord rec;
        rec.name.assign(reinterpret_cast<const char*>(bytes.data() + off), name_len);
        off += name_len;
        if (!need(4)) return false;
        uint32_t ndims = rd_u32();
        if (!need(static_cast<size_t>(ndims) * 8)) return false;
        std::vector<uint64_t> dims(ndims);
        uint64_t total = 1;
        for (uint32_t d = 0; d < ndims; ++d) {
            dims[d] = rd_u64();
            if (dims[d] == 0) { total = 0; }
            else if (total != 0) {
                if (dims[d] > UINT64_MAX / total) return false;
                total *= dims[d];
            }
        }
        if (!need(1)) return false;
        uint8_t dtype = bytes[off++];
        if (dtype != kDTypeFloat64) return false;
        if (total > (payload_size - off) / 8) return false;
        rec.values.resize(static_cast<size_t>(total));
        for (uint64_t e = 0; e < total; ++e) {
            uint64_t bits = rd_u64();
            std::memcpy(&rec.values[static_cast<size_t>(e)], &bits, sizeof(double));
        }
        out->push_back(std::move(rec));
    }
    return off == payload_size;
}

const ParsedRecord* find_record(const std::vector<ParsedRecord>& records, const char* name) {
    for (const auto& r : records) {
        if (r.name == name) return &r;
    }
    return nullptr;
}

bool copy_record(const std::vector<ParsedRecord>& records, const char* name, int64_t expected, double* dst) {
    const ParsedRecord* r = find_record(records, name);
    if (!r || static_cast<int64_t>(r->values.size()) != expected) return false;
    if (expected > 0) std::memcpy(dst, r->values.data(), static_cast<size_t>(expected) * sizeof(double));
    return true;
}

/** Manifest text: one `key=value` per line, `#`-prefixed header line. Kept as
 *  plain text (not JSON) so writing it needs no dependency beyond snprintf --
 *  the same reason model_io.cpp's own container is a fixed binary layout
 *  rather than a generic serialization format. */
std::string build_manifest(const EshkolTrainingCheckpointMeta& meta, uint32_t content_crc32, int64_t step_value) {
    char buf[768];
    std::snprintf(buf, sizeof(buf),
                  "eshkol-training-checkpoint-manifest v2\n"
                  "shape_n=%" PRId64 "\n"
                  "shape_d=%" PRId64 "\n"
                  "shape_c=%" PRId64 "\n"
                  "dtype_policy=%s\n"
                  "curvature=%.17g\n"
                  "step=%" PRId64 "\n"
                  "seed=%" PRIu64 "\n"
                  "content_crc32=%08x\n",
                  meta.shape.n, meta.shape.d, meta.shape.c,
                  meta.dtype_policy == ESHKOL_TRAINING_DTYPE_BF16_MIXED ? "bf16-mixed" : "f32",
                  meta.hyper.curvature, step_value, meta.seed, content_crc32);
    return std::string(buf);
}

struct ParsedManifest {
    int64_t n = 0, d = 0, c = 0;
    EshkolTrainingDtypePolicy dtype_policy = ESHKOL_TRAINING_DTYPE_F32;
    double curvature = 0;
    int64_t step = 0;
    uint64_t seed = 0;
    uint32_t content_crc32 = 0;
    bool valid = false;
};

template <typename T>
bool parse_integer(const std::string& text, T* out, int base = 10) {
    if (text.empty()) return false;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), *out, base);
    return result.ec == std::errc{} && result.ptr == text.data() + text.size();
}

ParsedManifest parse_manifest(const char* path) {
    ParsedManifest m;
    std::vector<uint8_t> bytes;
    if (!read_file(path, &bytes) || bytes.empty() || bytes.size() > 4096) return m;
    std::istringstream input(std::string(bytes.begin(), bytes.end()));
    std::string line;
    if (!std::getline(input, line) || line != "eshkol-training-checkpoint-manifest v2") return m;
    std::map<std::string, std::string> fields;
    while (std::getline(input, line)) {
        const auto equal = line.find('=');
        if (equal == std::string::npos || equal == 0 || equal + 1 == line.size()) return m;
        if (!fields.emplace(line.substr(0, equal), line.substr(equal + 1)).second) return m;
    }
    const char* required[] = {"shape_n", "shape_d", "shape_c", "dtype_policy",
                             "curvature", "step", "seed", "content_crc32"};
    if (fields.size() != 8) return m;
    for (const auto* key : required) if (!fields.count(key)) return m;
    if (!parse_integer(fields["shape_n"], &m.n) || !parse_integer(fields["shape_d"], &m.d) ||
        !parse_integer(fields["shape_c"], &m.c) || !parse_integer(fields["step"], &m.step) ||
        !parse_integer(fields["seed"], &m.seed) || fields["content_crc32"].size() != 8 ||
        !parse_integer(fields["content_crc32"], &m.content_crc32, 16)) return m;
    const auto& dtype = fields["dtype_policy"];
    if (dtype == "f32") m.dtype_policy = ESHKOL_TRAINING_DTYPE_F32;
    else if (dtype == "bf16-mixed") m.dtype_policy = ESHKOL_TRAINING_DTYPE_BF16_MIXED;
    else return m;
    const auto& curvature = fields["curvature"];
    if (curvature.find_first_of(" \t\r\n") != std::string::npos) return m;
    char* end = nullptr;
    errno = 0;
    m.curvature = std::strtod(curvature.c_str(), &end);
    if (errno || end != curvature.c_str() + curvature.size() || !std::isfinite(m.curvature)) return m;
    m.valid = true;
    return m;
}

// Explicit field order is the v2 training-state schema, independent of C++ padding.
std::vector<double> hyper_values(const EshkolMixedCurvatureHyper& h) {
    return {h.curvature, h.alpha, h.lr, h.beta1, h.beta2, h.adam_eps,
            h.guard_eps, h.w_hyp, h.w_sph, h.w_euc};
}

bool valid_hyper(const std::vector<double>& h) {
    if (h.size() != 10) return false;
    for (double value : h) if (!std::isfinite(value)) return false;
    return h[0] > 0 && h[2] >= 0 && h[3] >= 0 && h[3] < 1 && h[4] >= 0 &&
           h[4] < 1 && h[5] > 0 && h[6] > 0;
}

std::string manifest_path(const char* path) { return std::string(path) + ".manifest"; }

} // namespace

bool eshkol_training_checkpoint_save(const char* path,
                                     const EshkolTrainingCheckpointMeta* meta,
                                     const EshkolMixedCurvatureParams* params,
                                     const EshkolMixedCurvatureMoments* moments) {
    if (!path || !meta || !params || !moments) return false;
    if (!params->w || !params->p_hyp || !params->p_sph || !params->p_euc) return false;
    if (!moments->m_w || !moments->v_w || !moments->m_hyp || !moments->v_hyp ||
        !moments->m_sph || !moments->v_sph || !moments->m_euc || !moments->v_euc) return false;
    const auto hyper = hyper_values(meta->hyper);
    if (!valid_hyper(hyper) || meta->shape.n <= 0 || meta->shape.d <= 0 || meta->shape.c <= 0 ||
        meta->shape.d > INT64_MAX / meta->shape.d || meta->shape.c > INT64_MAX / meta->shape.d ||
        moments->step < 0 || moments->step > INT64_C(9007199254740992) ||
        (meta->dtype_policy != ESHKOL_TRAINING_DTYPE_F32 &&
         meta->dtype_policy != ESHKOL_TRAINING_DTYPE_BF16_MIXED)) return false;
    const double dtype_slot = static_cast<double>(meta->dtype_policy);

    double step_slot = static_cast<double>(moments->step);
    double curvature_slot = meta->hyper.curvature;
    double seed_slot;
    std::memcpy(&seed_slot, &meta->seed, sizeof(seed_slot)); /* bit pattern, not a numeric cast */

    std::vector<NamedTensor> records =
        build_records(meta->shape, params, moments, &step_slot, &curvature_slot, &seed_slot, hyper.data(), &dtype_slot);

    uint32_t content_crc32 = 0;
    if (!write_payload(path, records, &content_crc32)) return false;

    std::string manifest_text = build_manifest(*meta, content_crc32, moments->step);
    std::string mpath = manifest_path(path);
    Writer mw(mpath.c_str());
    if (!mw.good()) return false;
    if (!mw.bytes(manifest_text.data(), manifest_text.size(), false)) return false;
    return mw.commit();
}

namespace {

bool validate_and_parse(const char* path, const EshkolMixedCurvatureShape* expected_shape,
                        ParsedManifest* out_manifest, std::vector<ParsedRecord>* out_records) {
    if (!path) return false;
    ParsedManifest manifest = parse_manifest(manifest_path(path).c_str());
    if (!manifest.valid) return false;
    if (expected_shape &&
        (manifest.n != expected_shape->n || manifest.d != expected_shape->d || manifest.c != expected_shape->c)) {
        return false;
    }

    uint32_t stored_crc = 0;
    std::vector<ParsedRecord> records;
    if (!parse_payload(path, &records, &stored_crc)) return false;
    if (stored_crc != manifest.content_crc32) return false; /* manifest and payload disagree: refuse */

    // Validate the complete state before either advertising it as resumable
    // or writing any caller-owned output. A valid CRC alone is insufficient.
    if (manifest.n <= 0 || manifest.d <= 0 || manifest.c <= 0 ||
        manifest.d > std::numeric_limits<int64_t>::max() / manifest.d ||
        manifest.c > std::numeric_limits<int64_t>::max() / manifest.d) return false;
    const int64_t wn = manifest.d * manifest.d;
    const int64_t pn = manifest.c * manifest.d;
    const char* names[] = {"w", "p_hyp", "p_sph", "p_euc", "m_w", "v_w",
                           "m_hyp", "v_hyp", "m_sph", "v_sph", "m_euc", "v_euc",
                           "step", "curvature", "seed", "hyperparameters", "dtype_policy"};
    if (records.size() != 17) return false;
    for (size_t i = 0; i < 17; ++i) {
        const auto* record = find_record(records, names[i]);
        const int64_t count = i == 15 ? 10 : i >= 12 ? 1 : (i == 0 || i == 4 || i == 5 ? wn : pn);
        if (!record || record->values.size() != static_cast<uint64_t>(count)) return false;
    }
    const double step = find_record(records, "step")->values[0];
    if (!std::isfinite(step) || step < 0 || step >= 0x1p63 ||
        std::trunc(step) != step || static_cast<int64_t>(step) != manifest.step) return false;
    const double curvature = find_record(records, "curvature")->values[0];
    if (!std::isfinite(curvature) || curvature <= 0 || curvature != manifest.curvature) return false;
    uint64_t seed;
    std::memcpy(&seed, find_record(records, "seed")->values.data(), sizeof(seed));
    if (seed != manifest.seed) return false;
    const auto& hyper = find_record(records, "hyperparameters")->values;
    if (!valid_hyper(hyper) || hyper[0] != curvature ||
        find_record(records, "dtype_policy")->values[0] != static_cast<double>(manifest.dtype_policy)) return false;

    if (out_manifest) *out_manifest = manifest;
    if (out_records) *out_records = std::move(records);
    return true;
}

} // namespace

bool eshkol_training_checkpoint_is_valid(const char* path, const EshkolMixedCurvatureShape* expected_shape) {
    return validate_and_parse(path, expected_shape, nullptr, nullptr);
}

bool eshkol_training_checkpoint_load(const char* path,
                                     const EshkolMixedCurvatureShape* expected_shape,
                                     EshkolTrainingCheckpointMeta* out_meta,
                                     EshkolMixedCurvatureParams* params,
                                     EshkolMixedCurvatureMoments* moments) {
    if (!path || !params || !moments) return false;
    if (!params->w || !params->p_hyp || !params->p_sph || !params->p_euc ||
        !moments->m_w || !moments->v_w || !moments->m_hyp || !moments->v_hyp ||
        !moments->m_sph || !moments->v_sph || !moments->m_euc || !moments->v_euc) return false;

    ParsedManifest manifest;
    std::vector<ParsedRecord> records;
    if (!validate_and_parse(path, expected_shape, &manifest, &records)) return false;

    EshkolMixedCurvatureShape shape{manifest.n, manifest.d, manifest.c};
    int64_t w_n = eshkol_mixed_curvature_w_elements(shape);
    int64_t p_n = eshkol_mixed_curvature_p_elements(shape);

    bool ok = copy_record(records, "w", w_n, params->w) &&
             copy_record(records, "p_hyp", p_n, params->p_hyp) &&
             copy_record(records, "p_sph", p_n, params->p_sph) &&
             copy_record(records, "p_euc", p_n, params->p_euc) &&
             copy_record(records, "m_w", w_n, moments->m_w) &&
             copy_record(records, "v_w", w_n, moments->v_w) &&
             copy_record(records, "m_hyp", p_n, moments->m_hyp) &&
             copy_record(records, "v_hyp", p_n, moments->v_hyp) &&
             copy_record(records, "m_sph", p_n, moments->m_sph) &&
             copy_record(records, "v_sph", p_n, moments->v_sph) &&
             copy_record(records, "m_euc", p_n, moments->m_euc) &&
             copy_record(records, "v_euc", p_n, moments->v_euc);
    if (!ok) return false;

    const ParsedRecord* step_rec = find_record(records, "step");
    const ParsedRecord* curvature_rec = find_record(records, "curvature");
    const ParsedRecord* seed_rec = find_record(records, "seed");
    if (!step_rec || step_rec->values.size() != 1) return false;
    if (!curvature_rec || curvature_rec->values.size() != 1) return false;
    if (!seed_rec || seed_rec->values.size() != 1) return false;

    moments->step = static_cast<int64_t>(step_rec->values[0]);
    if (moments->step != manifest.step) return false; /* payload/manifest step disagree: refuse */

    uint64_t seed_bits;
    std::memcpy(&seed_bits, &seed_rec->values[0], sizeof(seed_bits));
    if (seed_bits != manifest.seed) return false;

    if (out_meta) {
        out_meta->shape = shape;
        const auto& h = find_record(records, "hyperparameters")->values;
        out_meta->hyper = {h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8], h[9]};
        out_meta->seed = seed_bits;
        out_meta->dtype_policy = manifest.dtype_policy;
    }
    return true;
}

namespace {

std::vector<double> pack_training_state_shard(const EshkolMixedCurvatureShape& s,
                                              const EshkolMixedCurvatureParams& p,
                                              const EshkolMixedCurvatureMoments& m) {
    const int64_t w_n = eshkol_mixed_curvature_w_elements(s);
    const int64_t p_n = eshkol_mixed_curvature_p_elements(s);
    const size_t total = static_cast<size_t>(3 * w_n + 9 * p_n);
    std::vector<double> flat;
    flat.reserve(total);
    auto append = [&](const double* ptr, int64_t n) {
        flat.insert(flat.end(), ptr, ptr + n);
    };
    append(p.w, w_n);
    append(p.p_hyp, p_n);
    append(p.p_sph, p_n);
    append(p.p_euc, p_n);
    append(m.m_w, w_n);
    append(m.v_w, w_n);
    append(m.m_hyp, p_n);
    append(m.v_hyp, p_n);
    append(m.m_sph, p_n);
    append(m.v_sph, p_n);
    append(m.m_euc, p_n);
    append(m.v_euc, p_n);
    return flat;
}

bool unpack_training_state_shard(const EshkolMixedCurvatureShape& s,
                                 const std::vector<double>& flat,
                                 EshkolMixedCurvatureParams* p,
                                 EshkolMixedCurvatureMoments* m) {
    const int64_t w_n = eshkol_mixed_curvature_w_elements(s);
    const int64_t p_n = eshkol_mixed_curvature_p_elements(s);
    const size_t expected = static_cast<size_t>(3 * w_n + 9 * p_n);
    if (flat.size() != expected) return false;
    size_t off = 0;
    auto take = [&](double* dst, int64_t n) {
        std::memcpy(dst, flat.data() + off, static_cast<size_t>(n) * sizeof(double));
        off += static_cast<size_t>(n);
    };
    take(p->w, w_n);
    take(p->p_hyp, p_n);
    take(p->p_sph, p_n);
    take(p->p_euc, p_n);
    take(m->m_w, w_n);
    take(m->v_w, w_n);
    take(m->m_hyp, p_n);
    take(m->v_hyp, p_n);
    take(m->m_sph, p_n);
    take(m->v_sph, p_n);
    take(m->m_euc, p_n);
    take(m->v_euc, p_n);
    return true;
}

}  // namespace

bool eshkol_training_checkpoint_save_sharded(const char* path,
                                             const EshkolTrainingCheckpointMeta* meta,
                                             eshkol_shard_mode_t mode,
                                             const EshkolMixedCurvatureParams* shard_params,
                                             const EshkolMixedCurvatureMoments* shard_moments,
                                             uint32_t num_shards) {
    if (!path || !*path || !meta || !shard_params || !shard_moments || num_shards == 0u) {
        return false;
    }
    const int64_t w_n = eshkol_mixed_curvature_w_elements(meta->shape);
    const int64_t p_n = eshkol_mixed_curvature_p_elements(meta->shape);
    if (w_n <= 0 || p_n <= 0) return false;

    std::vector<std::vector<double>> packed(num_shards);
    std::vector<eshkol_shard_view_t> views(num_shards);
    const int64_t step = shard_moments[0].step;
    for (uint32_t i = 0; i < num_shards; ++i) {
        if (shard_moments[i].step != step) return false;
        if (!shard_params[i].w || !shard_params[i].p_hyp || !shard_params[i].p_sph || !shard_params[i].p_euc ||
            !shard_moments[i].m_w || !shard_moments[i].v_w || !shard_moments[i].m_hyp || !shard_moments[i].v_hyp ||
            !shard_moments[i].m_sph || !shard_moments[i].v_sph || !shard_moments[i].m_euc || !shard_moments[i].v_euc) {
            return false;
        }
        packed[i] = pack_training_state_shard(meta->shape, shard_params[i], shard_moments[i]);
        views[i].data = packed[i].data();
        views[i].count = packed[i].size();
    }

    const std::string shard_path = std::string(path) + ".shards";
    if (!eshkol_sharded_checkpoint_save(shard_path.c_str(),
                                        static_cast<uint64_t>(step >= 0 ? step : 0),
                                        mode, views.data(), num_shards)) {
        return false;
    }

    /* Also publish the canonical single-host ESKM checkpoint from rank 0 so
     * standard `(model-load path)` and `eshkol_training_checkpoint_is_valid`
     * work seamlessly on the same checkpoint generation. */
    return eshkol_training_checkpoint_save(path, meta, &shard_params[0], &shard_moments[0]);
}

bool eshkol_training_checkpoint_load_sharded(const char* path,
                                             const EshkolMixedCurvatureShape* expected_shape,
                                             eshkol_shard_mode_t target_mode,
                                             EshkolTrainingCheckpointMeta* out_meta,
                                             EshkolMixedCurvatureParams* target_params,
                                             EshkolMixedCurvatureMoments* target_moments,
                                             uint32_t num_shards) {
    if (!path || !*path || !target_params || !target_moments || num_shards == 0u) {
        return false;
    }
    ParsedManifest manifest;
    if (!validate_and_parse(path, expected_shape, &manifest, nullptr)) return false;

    const EshkolMixedCurvatureShape shape{manifest.n, manifest.d, manifest.c};
    const int64_t w_n = eshkol_mixed_curvature_w_elements(shape);
    const int64_t p_n = eshkol_mixed_curvature_p_elements(shape);
    const size_t per_shard = static_cast<size_t>(3 * w_n + 9 * p_n);

    std::vector<std::vector<double>> buffers(num_shards, std::vector<double>(per_shard, 0.0));
    std::vector<eshkol_shard_mut_view_t> views(num_shards);
    for (uint32_t i = 0; i < num_shards; ++i) {
        views[i].data = buffers[i].data();
        views[i].count = buffers[i].size();
    }

    eshkol_sharded_ckpt_meta_t smeta{};
    const std::string shard_path = std::string(path) + ".shards";
    if (!eshkol_sharded_checkpoint_load(shard_path.c_str(), target_mode,
                                        views.data(), num_shards, &smeta)) {
        return false;
    }
    if (static_cast<int64_t>(smeta.step) != manifest.step) return false;

    for (uint32_t i = 0; i < num_shards; ++i) {
        if (!unpack_training_state_shard(shape, buffers[i], &target_params[i], &target_moments[i])) {
            return false;
        }
        target_moments[i].step = manifest.step;
    }

    if (out_meta) {
        EshkolTrainingCheckpointMeta tmp{};
        if (!eshkol_training_checkpoint_load(path, expected_shape, &tmp,
                                             &target_params[0], &target_moments[0])) {
            return false;
        }
        /* Re-apply rank 0 shard unpacked values after metadata extraction */
        if (!unpack_training_state_shard(shape, buffers[0], &target_params[0], &target_moments[0])) {
            return false;
        }
        target_moments[0].step = manifest.step;
        *out_meta = tmp;
    }
    return true;
}
