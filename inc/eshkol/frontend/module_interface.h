/*
 * module_interface.h — Versioned binary module interface (.eski) for
 * Eshkol-Core separate compilation (ADR-0066 Phase 1 / ADR-0012 ABI guard).
 *
 * Each compiled module produces a deterministic, ABI-fingerprinted `.eski`
 * interface alongside its cached `.o` / `.eskb` artifact. Reading a `.eski`
 * fails closed on magic mismatch, version mismatch, ABI v1/v2 layout mismatch,
 * truncation, trailing bytes, or source/dependency digest drift.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#ifndef ESHKOL_FRONTEND_MODULE_INTERFACE_H
#define ESHKOL_FRONTEND_MODULE_INTERFACE_H

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace eshkol::frontend {

constexpr uint32_t ESKI_FORMAT_VERSION = 1;

struct EskiAbiTag {
    uint32_t abi_version = 0;
    uint32_t header_size = 0;
    uint32_t subtype_offset = 0;
    uint32_t payload_align = 0;

    static EskiAbiTag current();

    bool operator==(const EskiAbiTag& o) const = default;
    std::string cacheTag() const;
};

struct EskiDependency {
    std::string module_name;
    std::string source_sha256; // 64-char lowercase hex
};

struct EskiExportSymbol {
    std::string name;              // Source-level exported identifier
    std::string physical_name;     // Linker symbol name (ADR-0060)
    std::string worker_name;       // Optional unboxed worker entrypoint (empty if none)
    int32_t arity = -1;            // -1 = value/unknown, >= 0 = fixed/min arity
    uint8_t is_variadic = 0;
    uint8_t usage_mode = 0;        // Mirrors hir::UsageMode (0=Unrestricted..5=Erased)
    uint32_t effect_mask = 0;      // Mirrors hir::EffectMask
    std::string type_signature;    // Canonical serialized HIR/HoTT type string
};

struct EskiResourceContract {
    std::string symbol_name;
    uint8_t acquires_resource = 0;
    uint8_t releases_resource = 0;
    uint8_t borrows_only = 0;
    std::string handle_kind;       // e.g. "socket", "tls", "file", "qubit", ""
};

struct ModuleInterface {
    uint32_t format_version = ESKI_FORMAT_VERSION;
    EskiAbiTag abi = EskiAbiTag::current();
    std::string module_name;
    std::string source_path;
    std::string source_sha256;     // 64-char hex digest of canonical source
    std::string deps_sha256;       // 64-char hex digest over sorted dependencies
    std::vector<EskiDependency> dependencies;
    std::vector<EskiExportSymbol> exports;
    std::vector<EskiResourceContract> resource_contracts;
};

struct EskiResult {
    bool ok = false;
    std::string error;
    ModuleInterface iface;
};

/// Serialize a ModuleInterface into canonical little-endian binary bytes.
std::vector<uint8_t> serializeModuleInterface(const ModuleInterface& iface);

/// Deserialize and validate a ModuleInterface from raw bytes.
/// If `require_current_abi` is true, rejects any `.eski` whose ABI tag differs
/// from `EskiAbiTag::current()` (preventing silent ABI v1 <-> v2 mixing).
EskiResult deserializeModuleInterface(const uint8_t* data,
                                      size_t size,
                                      bool require_current_abi = true);

/// Atomically write a `.eski` file via a sibling temporary file + rename.
bool writeModuleInterfaceFile(const std::filesystem::path& path,
                              const ModuleInterface& iface,
                              std::string* error_out = nullptr);

/// Read and validate a `.eski` file from disk.
EskiResult readModuleInterfaceFile(const std::filesystem::path& path,
                                   bool require_current_abi = true);

/// Compute deterministic cache stem: `<sanitized_module>-<abi_tag>-<sha256_prefix>`.
std::string moduleCacheStem(const std::string& module_name,
                            const EskiAbiTag& abi,
                            const std::string& combined_sha256);

/// Check whether a loaded `.eski` is fresh for the given source + dependency digests.
bool isModuleInterfaceFresh(const ModuleInterface& iface,
                            const std::string& expected_source_sha256,
                            const std::string& expected_deps_sha256,
                            std::string* reason_out = nullptr);

} // namespace eshkol::frontend

#endif // ESHKOL_FRONTEND_MODULE_INTERFACE_H
