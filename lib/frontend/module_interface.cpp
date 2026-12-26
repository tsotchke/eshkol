/*
 * module_interface.cpp — Versioned binary module interface (.eski) codec and
 * fail-closed ABI/freshness validator (ADR-0066 Phase 1 / ADR-0012).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#include <eshkol/frontend/module_interface.h>
#include <eshkol/abi_fingerprint.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace eshkol::frontend {

namespace {

constexpr uint8_t kMagic[4] = {'E', 'S', 'K', 'I'};
constexpr uint32_t kMaxListEntries = 1U << 20;
constexpr uint32_t kMaxStringBytes = 1U << 24;

void appendU8(std::vector<uint8_t>& out, uint8_t v) {
    out.push_back(v);
}

void appendU32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFU));
}

void appendI32(std::vector<uint8_t>& out, int32_t v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    appendU32(out, u);
}

void appendStr(std::vector<uint8_t>& out, const std::string& s) {
    appendU32(out, static_cast<uint32_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
}

struct Reader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    bool readU8(uint8_t& v) {
        if (pos + 1 > size) return false;
        v = data[pos++];
        return true;
    }

    bool readU32(uint32_t& v) {
        if (pos + 4 > size) return false;
        v = static_cast<uint32_t>(data[pos]) |
            (static_cast<uint32_t>(data[pos + 1]) << 8) |
            (static_cast<uint32_t>(data[pos + 2]) << 16) |
            (static_cast<uint32_t>(data[pos + 3]) << 24);
        pos += 4;
        return true;
    }

    bool readI32(int32_t& v) {
        uint32_t u = 0;
        if (!readU32(u)) return false;
        std::memcpy(&v, &u, sizeof(v));
        return true;
    }

    bool readStr(std::string& s) {
        uint32_t len = 0;
        if (!readU32(len) || len > kMaxStringBytes || pos + len > size) {
            return false;
        }
        s.assign(reinterpret_cast<const char*>(data + pos), len);
        pos += len;
        return true;
    }
};

uint64_t fnv1a64(const uint8_t* data, size_t size) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < size; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

void appendU64(std::vector<uint8_t>& out, uint64_t v) {
    appendU32(out, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    appendU32(out, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFULL));
}

bool readU64(Reader& r, uint64_t& v) {
    uint32_t lo = 0, hi = 0;
    if (!r.readU32(lo) || !r.readU32(hi)) return false;
    v = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    return true;
}

} // namespace

EskiAbiTag EskiAbiTag::current() {
    EskiAbiTag tag;
    tag.abi_version = ESHKOL_OBJECT_ABI_VERSION;
    tag.header_size = ESHKOL_OBJECT_ABI_HEADER_SIZE;
    tag.subtype_offset = ESHKOL_OBJECT_ABI_SUBTYPE_OFF;
    tag.payload_align = ESHKOL_OBJECT_ABI_PAYLOAD_ALIGN;
    return tag;
}

std::string EskiAbiTag::cacheTag() const {
    std::ostringstream os;
    os << "abi" << abi_version
       << "h" << header_size
       << "s" << subtype_offset
       << "a" << payload_align;
    return os.str();
}

std::vector<uint8_t> serializeModuleInterface(const ModuleInterface& iface) {
    std::vector<uint8_t> out;
    out.reserve(512);

    out.insert(out.end(), std::begin(kMagic), std::end(kMagic));
    appendU32(out, iface.format_version);
    appendU32(out, iface.abi.abi_version);
    appendU32(out, iface.abi.header_size);
    appendU32(out, iface.abi.subtype_offset);
    appendU32(out, iface.abi.payload_align);

    appendStr(out, iface.module_name);
    appendStr(out, iface.source_path);
    appendStr(out, iface.source_sha256);
    appendStr(out, iface.deps_sha256);

    appendU32(out, static_cast<uint32_t>(iface.dependencies.size()));
    for (const auto& dep : iface.dependencies) {
        appendStr(out, dep.module_name);
        appendStr(out, dep.source_sha256);
    }

    appendU32(out, static_cast<uint32_t>(iface.exports.size()));
    for (const auto& sym : iface.exports) {
        appendStr(out, sym.name);
        appendStr(out, sym.physical_name);
        appendStr(out, sym.worker_name);
        appendI32(out, sym.arity);
        appendU8(out, sym.is_variadic);
        appendU8(out, sym.usage_mode);
        appendU32(out, sym.effect_mask);
        appendStr(out, sym.type_signature);
    }

    appendU32(out, static_cast<uint32_t>(iface.resource_contracts.size()));
    for (const auto& rc : iface.resource_contracts) {
        appendStr(out, rc.symbol_name);
        appendU8(out, rc.acquires_resource);
        appendU8(out, rc.releases_resource);
        appendU8(out, rc.borrows_only);
        appendStr(out, rc.handle_kind);
    }

    // Trailing 64-bit integrity checksum over the entire payload before it.
    const uint64_t checksum = fnv1a64(out.data(), out.size());
    appendU64(out, checksum);
    return out;
}

EskiResult deserializeModuleInterface(const uint8_t* data,
                                      size_t size,
                                      bool require_current_abi) {
    EskiResult res;
    if (!data || size < 4 + 5 * 4 + 8) {
        res.error = "eski: truncated header";
        return res;
    }
    if (std::memcmp(data, kMagic, 4) != 0) {
        res.error = "eski: invalid magic bytes";
        return res;
    }

    // Verify trailing integrity checksum before parsing fields.
    const size_t payload_size = size - 8;
    Reader crc_reader{data + payload_size, 8, 0};
    uint64_t stored_checksum = 0;
    if (!readU64(crc_reader, stored_checksum)) {
        res.error = "eski: missing checksum";
        return res;
    }
    const uint64_t expected_checksum = fnv1a64(data, payload_size);
    if (stored_checksum != expected_checksum) {
        res.error = "eski: integrity checksum mismatch (corrupted interface)";
        return res;
    }

    Reader r{data, payload_size, 4};
    ModuleInterface iface;
    if (!r.readU32(iface.format_version) ||
        !r.readU32(iface.abi.abi_version) ||
        !r.readU32(iface.abi.header_size) ||
        !r.readU32(iface.abi.subtype_offset) ||
        !r.readU32(iface.abi.payload_align)) {
        res.error = "eski: truncated version/ABI fields";
        return res;
    }

    if (iface.format_version != ESKI_FORMAT_VERSION) {
        res.error = "eski: unsupported format version " + std::to_string(iface.format_version);
        return res;
    }

    if (require_current_abi && !(iface.abi == EskiAbiTag::current())) {
        res.error = "eski: ABI mismatch (file=" + iface.abi.cacheTag() +
                    ", toolchain=" + EskiAbiTag::current().cacheTag() + ")";
        return res;
    }

    if (!r.readStr(iface.module_name) ||
        !r.readStr(iface.source_path) ||
        !r.readStr(iface.source_sha256) ||
        !r.readStr(iface.deps_sha256)) {
        res.error = "eski: truncated module metadata";
        return res;
    }

    uint32_t dep_count = 0;
    if (!r.readU32(dep_count) || dep_count > kMaxListEntries) {
        res.error = "eski: invalid dependency count";
        return res;
    }
    iface.dependencies.reserve(dep_count);
    for (uint32_t i = 0; i < dep_count; ++i) {
        EskiDependency dep;
        if (!r.readStr(dep.module_name) || !r.readStr(dep.source_sha256)) {
            res.error = "eski: truncated dependency entry";
            return res;
        }
        iface.dependencies.push_back(std::move(dep));
    }

    uint32_t exp_count = 0;
    if (!r.readU32(exp_count) || exp_count > kMaxListEntries) {
        res.error = "eski: invalid export count";
        return res;
    }
    iface.exports.reserve(exp_count);
    for (uint32_t i = 0; i < exp_count; ++i) {
        EskiExportSymbol sym;
        if (!r.readStr(sym.name) ||
            !r.readStr(sym.physical_name) ||
            !r.readStr(sym.worker_name) ||
            !r.readI32(sym.arity) ||
            !r.readU8(sym.is_variadic) ||
            !r.readU8(sym.usage_mode) ||
            !r.readU32(sym.effect_mask) ||
            !r.readStr(sym.type_signature)) {
            res.error = "eski: truncated export entry";
            return res;
        }
        iface.exports.push_back(std::move(sym));
    }

    uint32_t rc_count = 0;
    if (!r.readU32(rc_count) || rc_count > kMaxListEntries) {
        res.error = "eski: invalid resource contract count";
        return res;
    }
    iface.resource_contracts.reserve(rc_count);
    for (uint32_t i = 0; i < rc_count; ++i) {
        EskiResourceContract rc;
        if (!r.readStr(rc.symbol_name) ||
            !r.readU8(rc.acquires_resource) ||
            !r.readU8(rc.releases_resource) ||
            !r.readU8(rc.borrows_only) ||
            !r.readStr(rc.handle_kind)) {
            res.error = "eski: truncated resource contract entry";
            return res;
        }
        iface.resource_contracts.push_back(std::move(rc));
    }

    if (r.pos != payload_size) {
        res.error = "eski: unexpected trailing bytes before checksum";
        return res;
    }

    res.ok = true;
    res.iface = std::move(iface);
    return res;
}

bool writeModuleInterfaceFile(const std::filesystem::path& path,
                              const ModuleInterface& iface,
                              std::string* error_out) {
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            if (error_out) *error_out = "eski: failed to create parent directory: " + ec.message();
            return false;
        }
    }

    const auto bytes = serializeModuleInterface(iface);
#ifdef _WIN32
    const auto pid = static_cast<unsigned long>(_getpid());
#else
    const auto pid = static_cast<unsigned long>(getpid());
#endif
    std::filesystem::path tmp = path;
    tmp += ".tmp." + std::to_string(pid);

    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            if (error_out) *error_out = "eski: failed to open temp file for write";
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        ofs.flush();
        if (!ofs.good()) {
            if (error_out) *error_out = "eski: failed writing interface bytes";
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }

    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        if (error_out) *error_out = "eski: atomic rename failed: " + ec.message();
        return false;
    }
    return true;
}

EskiResult readModuleInterfaceFile(const std::filesystem::path& path,
                                   bool require_current_abi) {
    EskiResult res;
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        res.error = "eski: failed to open file: " + path.string();
        return res;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        res.error = "eski: empty file: " + path.string();
        return res;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        res.error = "eski: failed to read file: " + path.string();
        return res;
    }
    return deserializeModuleInterface(buf.data(), buf.size(), require_current_abi);
}

std::string moduleCacheStem(const std::string& module_name,
                            const EskiAbiTag& abi,
                            const std::string& combined_sha256) {
    std::string safe;
    safe.reserve(module_name.size());
    for (char c : module_name) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-') {
            safe.push_back(c);
        } else {
            safe.push_back('_');
        }
    }
    if (safe.empty()) safe = "module";
    const std::string prefix = combined_sha256.size() >= 16
        ? combined_sha256.substr(0, 16)
        : combined_sha256;
    return safe + "-" + abi.cacheTag() + "-" + prefix;
}

bool isModuleInterfaceFresh(const ModuleInterface& iface,
                            const std::string& expected_source_sha256,
                            const std::string& expected_deps_sha256,
                            std::string* reason_out) {
    if (!(iface.abi == EskiAbiTag::current())) {
        if (reason_out) {
            *reason_out = "ABI mismatch: " + iface.abi.cacheTag() +
                          " vs " + EskiAbiTag::current().cacheTag();
        }
        return false;
    }
    if (iface.source_sha256 != expected_source_sha256) {
        if (reason_out) *reason_out = "source digest changed";
        return false;
    }
    if (iface.deps_sha256 != expected_deps_sha256) {
        if (reason_out) *reason_out = "dependency digest changed";
        return false;
    }
    return true;
}

} // namespace eshkol::frontend
