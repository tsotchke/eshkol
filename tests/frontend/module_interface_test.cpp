/*
 * module_interface_test.cpp — Unit & fail-closed negative-control tests for
 * `.eski` separate-compilation module interfaces (ADR-0066 Phase 1 / ADR-0012).
 */
#include <eshkol/frontend/module_interface.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace eshkol::frontend;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        std::printf("PASS: %s\n", name);
        ++g_passed;
    } else {
        std::printf("FAIL: %s\n", name);
        ++g_failed;
    }
}

ModuleInterface makeSampleInterface() {
    ModuleInterface m;
    m.module_name = "core.zariski_scheme";
    m.source_path = "lib/core/zariski_scheme.esk";
    m.source_sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    m.deps_sha256   = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
    m.dependencies.push_back({"core.groebner", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"});
    m.dependencies.push_back({"core.ring",     "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"});

    EskiExportSymbol s1;
    s1.name = "affine-scheme-cover?";
    s1.physical_name = "eshkol_core_zariski_scheme__affine_scheme_cover_p";
    s1.worker_name = "eshkol_core_zariski_scheme__affine_scheme_cover_p$worker";
    s1.arity = 2;
    s1.is_variadic = 0;
    s1.usage_mode = 0; // Unrestricted
    s1.effect_mask = 0; // Pure
    s1.type_signature = "(-> (Flat Ring) (List Poly) Bool)";
    m.exports.push_back(s1);

    EskiResourceContract rc;
    rc.symbol_name = "tcp-connect";
    rc.acquires_resource = 1;
    rc.releases_resource = 0;
    rc.borrows_only = 0;
    rc.handle_kind = "socket";
    m.resource_contracts.push_back(rc);

    return m;
}

} // namespace

int main() {
    const auto sample = makeSampleInterface();
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "eshkol_module_interface_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    const auto eski_path = tmp_dir / "core_zariski_scheme.eski";

    // 1. Atomic write & round-trip read
    std::string err;
    check(writeModuleInterfaceFile(eski_path, sample, &err), "eski-atomic-write");
    const auto loaded = readModuleInterfaceFile(eski_path, /*require_current_abi=*/true);
    check(loaded.ok, "eski-roundtrip-ok");
    check(loaded.iface.module_name == sample.module_name, "eski-roundtrip-module-name");
    check(loaded.iface.abi == EskiAbiTag::current(), "eski-roundtrip-abi-current");
    check(loaded.iface.dependencies.size() == 2, "eski-roundtrip-deps-count");
    check(loaded.iface.exports.size() == 1 &&
          loaded.iface.exports[0].worker_name == sample.exports[0].worker_name &&
          loaded.iface.exports[0].type_signature == sample.exports[0].type_signature,
          "eski-roundtrip-export-fields");
    check(loaded.iface.resource_contracts.size() == 1 &&
          loaded.iface.resource_contracts[0].handle_kind == "socket",
          "eski-roundtrip-resource-contract");

    // 2. Freshness check & edit invalidation
    std::string stale_reason;
    check(isModuleInterfaceFresh(loaded.iface, sample.source_sha256, sample.deps_sha256, &stale_reason),
          "eski-fresh-when-digests-match");
    check(!isModuleInterfaceFresh(loaded.iface, "deadbeef", sample.deps_sha256, &stale_reason),
          "eski-invalidated-on-source-edit");
    check(!isModuleInterfaceFresh(loaded.iface, sample.source_sha256, "deadbeef", &stale_reason),
          "eski-invalidated-on-dep-edit");

    // 3. Fail-closed negative control: ABI v1 <-> ABI v2 mismatch
    ModuleInterface other_abi = sample;
    other_abi.abi.abi_version = (EskiAbiTag::current().abi_version == 1) ? 2 : 1;
    other_abi.abi.header_size = (EskiAbiTag::current().abi_version == 1) ? 32 : 8;
    const auto other_bytes = serializeModuleInterface(other_abi);
    const auto abi_reject = deserializeModuleInterface(other_bytes.data(), other_bytes.size(), true);
    check(!abi_reject.ok && abi_reject.error.find("ABI mismatch") != std::string::npos,
          "eski-rejects-cross-abi-interface");
    // Inspection mode (require_current_abi=false) still decodes the foreign ABI tag cleanly.
    const auto abi_inspect = deserializeModuleInterface(other_bytes.data(), other_bytes.size(), false);
    check(abi_inspect.ok && abi_inspect.iface.abi == other_abi.abi,
          "eski-inspect-foreign-abi-ok");

    // 4. Cache stem isolation between ABI v1 and ABI v2
    const auto stem_cur = moduleCacheStem(sample.module_name, sample.abi, sample.source_sha256);
    const auto stem_alt = moduleCacheStem(sample.module_name, other_abi.abi, sample.source_sha256);
    check(stem_cur != stem_alt && stem_cur.find("core_zariski_scheme-") == 0,
          "eski-cache-stem-isolates-abi");

    // 5. Fail-closed negative controls: corruption, truncation, bad magic
    auto corrupted = serializeModuleInterface(sample);
    corrupted[corrupted.size() / 2] ^= 0xFF;
    check(!deserializeModuleInterface(corrupted.data(), corrupted.size(), true).ok,
          "eski-rejects-bitflip-corruption");

    auto truncated = serializeModuleInterface(sample);
    truncated.resize(truncated.size() - 5);
    check(!deserializeModuleInterface(truncated.data(), truncated.size(), true).ok,
          "eski-rejects-truncated-buffer");

    auto bad_magic = serializeModuleInterface(sample);
    bad_magic[0] = 'X';
    check(!deserializeModuleInterface(bad_magic.data(), bad_magic.size(), true).ok,
          "eski-rejects-bad-magic");

    std::filesystem::remove_all(tmp_dir, ec);

    std::printf("Results: %d passed, %d failed\n", g_passed, g_failed);
    if (g_failed == 0) {
        std::printf("RESULT: PASS\n");
        return 0;
    }
    std::printf("RESULT: FAIL\n");
    return 1;
}
