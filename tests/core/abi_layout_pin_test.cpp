/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Pins the heap object ABI: the header's size, every field's offset and width,
 * the payload's position and alignment, and the link-time guard that keeps two
 * halves of a toolchain from disagreeing about any of it.
 *
 * Why a test and not only static assertions: the assertions in
 * inc/eshkol/abi_fingerprint.h check what the *compiler* was told. This checks
 * what the *runtime archive* actually does — that a real allocation puts the
 * subtype byte where the compiler will emit code to read it, and that the guard
 * symbol the runtime defines is the one the caller requires. Those are the two
 * things that can be true separately and still not be true together, which is
 * the entire failure mode this suite exists for.
 *
 * The object model gives a wrong layout no way to announce itself. A payload
 * pointer carries no discriminator: `subtype` is inside the header, so reading
 * it already assumes the answer. A migration that misses a site does not crash
 * — it returns wrong data. Every assertion below is therefore a tripwire for a
 * silent failure, and each is written to name what would have gone wrong.
 */

#include <eshkol/eshkol.h>
#include <eshkol/abi_fingerprint.h>
#include <eshkol/core/logic.h>

#include "../../lib/core/arena_memory.h"
#include "../../lib/backend/vm_arena.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>

extern "C" void eshkol_kb_save_tagged(arena_t* arena,
                                      const eshkol_tagged_value_t* path_tv,
                                      const eshkol_tagged_value_t* kb_tv,
                                      eshkol_tagged_value_t* result);
extern "C" void eshkol_kb_load_tagged(arena_t* arena,
                                      const eshkol_tagged_value_t* path_tv,
                                      eshkol_tagged_value_t* result);

namespace {

int failures = 0;

void check(bool ok, const std::string& what, const std::string& consequence) {
    if (ok) {
        std::cout << "  ok    " << what << '\n';
        return;
    }
    std::cout << "  FAIL  " << what << '\n';
    std::cout << "        if this is deliberate: " << consequence << '\n';
    ++failures;
}

template <typename T>
void check_eq(T actual, T expected, const std::string& what,
              const std::string& consequence) {
    if (actual == expected) {
        std::cout << "  ok    " << what << " = " << +expected << '\n';
        return;
    }
    std::cout << "  FAIL  " << what << ": expected " << +expected
              << ", got " << +actual << '\n';
    std::cout << "        if this is deliberate: " << consequence << '\n';
    ++failures;
}

const char* const kBumpAbi =
    "bump ESHKOL_OBJECT_ABI_VERSION in inc/eshkol/abi_fingerprint.h so every "
    "artifact built against the old layout fails to link, then re-run "
    "scripts/abi_header_inventory.py baseline";

}  // namespace

extern "C" int eshkol_evac_verify_layout_leaf_agreement(void);

int main() {
    std::cout << "object header layout pin\n";

    // ── 1. The header's shape ────────────────────────────────────────────────
    // Size first: it is the quantity ESHKOL_GET_HEADER subtracts, and the one
    // the code generator bakes into every emitted GEP as a literal.
    check_eq(sizeof(eshkol_object_header_t), static_cast<size_t>(8),
             "sizeof(eshkol_object_header_t)", kBumpAbi);
    check_eq(alignof(eshkol_object_header_t), static_cast<size_t>(4),
             "alignof(eshkol_object_header_t)", kBumpAbi);

    // Field offsets. These are not redundant with the size: the code generator
    // emits -8 for subtype, -7 for flags, -6 for ref_count and -4 for size as
    // separate literals, so a field that moves within a header of unchanged
    // size breaks generated code while every size assertion still passes.
    check_eq(offsetof(eshkol_object_header_t, subtype), static_cast<size_t>(0),
             "offsetof(header, subtype)", kBumpAbi);
    check_eq(offsetof(eshkol_object_header_t, flags), static_cast<size_t>(1),
             "offsetof(header, flags)", kBumpAbi);
    check_eq(offsetof(eshkol_object_header_t, ref_count), static_cast<size_t>(2),
             "offsetof(header, ref_count)", kBumpAbi);
    check_eq(offsetof(eshkol_object_header_t, size), static_cast<size_t>(4),
             "offsetof(header, size)", kBumpAbi);

    // Field widths. A subtype widened from 8 to 16 bits keeps its offset and
    // changes the meaning of every emitted i8 load.
    check_eq(sizeof(eshkol_object_header_t::subtype), static_cast<size_t>(1),
             "sizeof(header.subtype)", kBumpAbi);
    check_eq(sizeof(eshkol_object_header_t::flags), static_cast<size_t>(1),
             "sizeof(header.flags)", kBumpAbi);
    check_eq(sizeof(eshkol_object_header_t::ref_count), static_cast<size_t>(2),
             "sizeof(header.ref_count)", kBumpAbi);
    check_eq(sizeof(eshkol_object_header_t::size), static_cast<size_t>(4),
             "sizeof(header.size)", kBumpAbi);

    // ── 2. The fingerprint describes the layout it claims to ─────────────────
    // Against the ACTIVE header, so these follow ESHKOL_MEMORY_ABI_V2 rather
    // than needing to be edited when it flips. Under v1 the active header is
    // the struct above; under v2 it is the 32-byte successor, and the guard
    // symbol renames itself accordingly.
    check_eq(static_cast<size_t>(ESHKOL_OBJECT_ABI_HEADER_SIZE),
             ESHKOL_OBJECT_HEADER_SIZE,
             "ESHKOL_OBJECT_ABI_HEADER_SIZE matches the active header",
             "the fingerprint is stale and would let an incompatible link succeed");
    check_eq(static_cast<size_t>(ESHKOL_OBJECT_ABI_SUBTYPE_OFF),
             offsetof(eshkol_object_header_active_t, subtype),
             "ESHKOL_OBJECT_ABI_SUBTYPE_OFF matches the active header",
             "the fingerprint is stale and would let an incompatible link succeed");
    check_eq(static_cast<uint32_t>(ESHKOL_OBJECT_ABI_VERSION),
             eshkol_memory_abi_active(),
             "fingerprint ABI version matches the runtime's reported ABI",
             "the runtime and this test were built against different layouts");

    // ── 3. The runtime agrees with this caller ───────────────────────────────
    // These two are compiled separately. Equality here is what a static link
    // guarantees and what a dlopen() does not — which is why the accessors
    // exist at all.
    check_eq(eshkol_abi_runtime_header_size(), ESHKOL_OBJECT_HEADER_SIZE,
             "runtime archive's header size matches this translation unit's",
             "the runtime and this test were built against different layouts");
    check(std::strcmp(eshkol_abi_fingerprint_name(), ESHKOL_ABI_FINGERPRINT_NAME) == 0,
          std::string("guard symbol name agrees: ") + ESHKOL_ABI_FINGERPRINT_NAME,
          "the runtime and this test were built against different layouts");
    check_eq(ESHKOL_ABI_FINGERPRINT_SYMBOL,
             static_cast<size_t>(ESHKOL_OBJECT_ABI_HEADER_SIZE),
             "guard symbol resolves and carries the header size",
             "the guard symbol was not linked in");

    // ── 4. A real allocation is laid out where the compiler will look ────────
    // The assertions above are about types. This is about the arena: it is the
    // runtime, not the header, that decides where a payload actually starts.
    arena_t* arena = arena_create(4096);
    if (!arena) {
        std::cout << "  FAIL  arena_create returned null\n";
        return 1;
    }

    const uint32_t payload_size = 24;
    void* data = arena_allocate_with_header(arena, payload_size,
                                            HEAP_SUBTYPE_BYTEVECTOR,
                                            ESHKOL_OBJ_FLAG_PINNED);
    if (!data) {
        std::cout << "  FAIL  arena_allocate_with_header returned null\n";
        arena_destroy(arena);
        return 1;
    }

    // The relationship the entire ABI rests on: the header is exactly
    // sizeof(header) bytes below the pointer everyone passes around.
    auto* via_macro = ESHKOL_GET_HEADER(data);
    auto* via_arithmetic = reinterpret_cast<eshkol_object_header_active_t*>(
        static_cast<uint8_t*>(data) - sizeof(eshkol_object_header_active_t));
    check(via_macro == via_arithmetic,
          "ESHKOL_GET_HEADER(data) == data - sizeof(header)",
          "the accessor and the raw arithmetic sites in the tree disagree");
    check(ESHKOL_GET_DATA_PTR(via_macro) == data,
          "ESHKOL_GET_DATA_PTR round-trips back to the payload",
          kBumpAbi);

    // Read the fields the way generated code does: as raw bytes at a negative
    // offset from the payload. If this and the struct ever disagree, generated
    // code and the runtime are reading different objects.
    const auto* bytes = static_cast<const uint8_t*>(data);
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
    const auto hdr_sz = static_cast<ptrdiff_t>(sizeof(eshkol_object_header_v2_t));
    check_eq(static_cast<uint32_t>(*(bytes - hdr_sz + offsetof(eshkol_object_header_v2_t, subtype))),
             static_cast<uint32_t>(HEAP_SUBTYPE_BYTEVECTOR),
             "v2 subtype byte read raw at payload-hdr+offsetof(subtype)", kBumpAbi);
    check_eq(static_cast<uint32_t>(*(bytes - hdr_sz + offsetof(eshkol_object_header_v2_t, flags))),
             static_cast<uint32_t>(ESHKOL_OBJ_FLAG_PINNED),
             "v2 flags byte read raw at payload-hdr+offsetof(flags)", kBumpAbi);
    uint32_t raw_size = 0;
    std::memcpy(&raw_size, bytes - hdr_sz + offsetof(eshkol_object_header_v2_t, payload_size), sizeof(raw_size));
    check_eq(raw_size, payload_size, "v2 payload_size read raw at payload-hdr", kBumpAbi);
    uint64_t raw_aux = 0;
    std::memcpy(&raw_aux, bytes - hdr_sz + offsetof(eshkol_object_header_v2_t, aux), sizeof(raw_aux));
    check_eq(raw_aux, static_cast<uint64_t>(0), "v2 aux read raw at payload-8", kBumpAbi);
#else
    check_eq(static_cast<uint32_t>(*(bytes - 8)),
             static_cast<uint32_t>(HEAP_SUBTYPE_BYTEVECTOR),
             "subtype byte read raw at payload-8", kBumpAbi);
    check_eq(static_cast<uint32_t>(*(bytes - 7)),
             static_cast<uint32_t>(ESHKOL_OBJ_FLAG_PINNED),
             "flags byte read raw at payload-7", kBumpAbi);
    uint16_t raw_refcount = 0;
    std::memcpy(&raw_refcount, bytes - 6, sizeof(raw_refcount));
    check_eq(raw_refcount, static_cast<uint16_t>(0),
             "ref_count read raw at payload-6", kBumpAbi);
    uint32_t raw_size = 0;
    std::memcpy(&raw_size, bytes - 4, sizeof(raw_size));
    check_eq(raw_size, payload_size, "size read raw at payload-4", kBumpAbi);
#endif

    // And the same values through the accessor, so a divergence between the two
    // routes is caught rather than averaged.
    check_eq(static_cast<uint32_t>(ESHKOL_GET_SUBTYPE(data)),
             static_cast<uint32_t>(HEAP_SUBTYPE_BYTEVECTOR),
             "ESHKOL_GET_SUBTYPE agrees with the raw read", kBumpAbi);
    check_eq(static_cast<uint32_t>(ESHKOL_GET_FLAGS(data)),
             static_cast<uint32_t>(ESHKOL_OBJ_FLAG_PINNED),
             "ESHKOL_GET_FLAGS agrees with the raw read", kBumpAbi);

    // Payload alignment. The GPU zero-copy paths and every aligned load in
    // generated code depend on this, and it is a function of the header size —
    // change the header and the payload's alignment class moves with it.
    //
    // Checked against the allocator's own guarantee of 8 rather than against
    // ESHKOL_OBJECT_ABI_PAYLOAD_ALIGN, because those are two different claims
    // and only one of them is about this code path. Selecting ABI v2 today
    // changes what the *types* say; the arena has not been migrated (ADR-0012
    check_eq(reinterpret_cast<uintptr_t>(data) % 8,
             static_cast<uintptr_t>(0),
             "payload is 8-byte aligned (the arena's guarantee)", kBumpAbi);
    check_eq(reinterpret_cast<uintptr_t>(data) % ESHKOL_OBJECT_ABI_PAYLOAD_ALIGN,
             static_cast<uintptr_t>(0),
             "payload satisfies the declared ABI's payload alignment", kBumpAbi);

    // ── 4. ADR-0012 Stage 4: VmObjectHeader independence & mapping table ────
    check_eq(sizeof(VmObjectHeader), static_cast<size_t>(8),
             "ADR-0012 Stage 4: VmObjectHeader stays 8 bytes (VM-private)",
             "update vm_arena.h and VM arena tests together");
    check(VM_SUBTYPE_STRING != HEAP_SUBTYPE_STRING,
          "ADR-0012 Stage 4: VM_SUBTYPE_STRING (2) != HEAP_SUBTYPE_STRING (1) is explicit",
          "if reconciled, update vm_subtype_to_heap_subtype mapping table");
    check_eq(vm_subtype_to_heap_subtype(VM_SUBTYPE_CONS),
             static_cast<uint8_t>(HEAP_SUBTYPE_CONS),
             "vm_subtype_to_heap_subtype(VM_SUBTYPE_CONS)", "fix vm_arena.h mapping");
    check_eq(vm_subtype_to_heap_subtype(VM_SUBTYPE_STRING),
             static_cast<uint8_t>(HEAP_SUBTYPE_STRING),
             "vm_subtype_to_heap_subtype(VM_SUBTYPE_STRING)", "fix vm_arena.h mapping");
    check_eq(vm_subtype_to_heap_subtype(VM_SUBTYPE_VECTOR),
             static_cast<uint8_t>(HEAP_SUBTYPE_VECTOR),
             "vm_subtype_to_heap_subtype(VM_SUBTYPE_VECTOR)", "fix vm_arena.h mapping");
    check_eq(heap_subtype_to_vm_subtype(HEAP_SUBTYPE_STRING),
             static_cast<uint8_t>(VM_SUBTYPE_STRING),
             "heap_subtype_to_vm_subtype(HEAP_SUBTYPE_STRING)", "fix vm_arena.h mapping");
    check_eq(vm_subtype_to_heap_subtype(VM_SUBTYPE_CLOSURE),
             static_cast<uint8_t>(0xFFu),
             "vm_subtype_to_heap_subtype(VM_SUBTYPE_CLOSURE) fails closed (0xFF)",
             "closures use CALLABLE_SUBTYPE_CLOSURE, not HEAP_SUBTYPE_*");

    // ── 5. ADR-0012 Stage 5: Persisted ESKB declares & enforces object ABI ──
    {
        std::string tmp_path = "/tmp/eshkol_abi_stage5_pin_v" +
                               std::to_string(ESHKOL_OBJECT_ABI_VERSION) + ".eskb";
        char* path_str = arena_allocate_string_with_header(arena, tmp_path.size());
        if (path_str) {
            std::memcpy(path_str, tmp_path.c_str(), tmp_path.size() + 1);
        }
        eshkol_knowledge_base_t* kb = eshkol_make_kb(arena);
        eshkol_tagged_value_t path_tv{};
        path_tv.type = ESHKOL_VALUE_HEAP_PTR;
        path_tv.data.ptr_val = reinterpret_cast<uint64_t>(path_str);
        eshkol_tagged_value_t kb_tv{};
        kb_tv.type = ESHKOL_VALUE_HEAP_PTR;
        kb_tv.data.ptr_val = reinterpret_cast<uint64_t>(kb);
        eshkol_tagged_value_t save_res{};
        eshkol_kb_save_tagged(arena, &path_tv, &kb_tv, &save_res);
        check(save_res.type == ESHKOL_VALUE_BOOL && save_res.data.raw_val == 1,
              "ADR-0012 Stage 5: kb-save writes ESKB with active object ABI",
              "check lib/core/kb_persistence.cpp header write");

        eshkol_tagged_value_t load_ok{};
        eshkol_kb_load_tagged(arena, &path_tv, &load_ok);
        check(load_ok.type == ESHKOL_VALUE_HEAP_PTR && load_ok.data.ptr_val != 0,
              "ADR-0012 Stage 5: kb-load accepts ESKB matching active ABI",
              "check lib/core/kb_persistence.cpp header read");

        // Falsifier: mutate header word 3 (declared object ABI) to the opposite
        // ABI version and verify kb-load fails closed (returns NULL, not data).
        FILE* f = std::fopen(tmp_path.c_str(), "r+b");
        if (f) {
            uint32_t opposite_abi = (ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2)
                                        ? static_cast<uint32_t>(ESHKOL_MEMORY_ABI_V1)
                                        : static_cast<uint32_t>(ESHKOL_MEMORY_ABI_V2);
            std::fseek(f, 12, SEEK_SET);
            std::fwrite(&opposite_abi, sizeof(opposite_abi), 1, f);
            std::fclose(f);
        }
        eshkol_tagged_value_t load_mismatch{};
        eshkol_kb_load_tagged(arena, &path_tv, &load_mismatch);
        check(load_mismatch.type == ESHKOL_VALUE_NULL,
              "ADR-0012 Stage 5 falsifier: cross-ABI ESKB file rejected fail-closed",
              "kb-load must reject files declaring a different object ABI");
        std::remove(tmp_path.c_str());
    }

    // ── 6. ABI v2 layout descriptor registry check ──────────────────────────
    check_eq(eshkol_layout_verify_startup(), 0,
             "ADR-0001 §3: eshkol_layout_verify_startup() registers all builtin descriptors",
             "check lib/core/layout_registry.c");
    if (ESHKOL_OBJECT_ABI_VERSION == 2) {
        // Exhaustive check: EVERY declared heap_subtype_t must map to a valid
        // registered layout descriptor (catching PRNG, DNC, SDNC, PARAMETER, I128).
        size_t declared_count = 0;
        for (uint16_t st = 0; st <= 255; ++st) {
            if (eshkol_heap_subtype_is_declared(static_cast<uint8_t>(st))) {
                ++declared_count;
                uint16_t lid = eshkol_layout_id_for_heap_subtype(static_cast<uint8_t>(st));
                check(lid != ESHKOL_LAYOUT_ID_INVALID && eshkol_layout_lookup(lid) != nullptr,
                      "ABI v2 layout registry has descriptor for declared subtype " + std::to_string(st),
                      "register descriptor in lib/core/layout_registry.c");
            }
        }
        check(declared_count >= 26,
              "Exhaustive heap_subtype_t layout sweep checked all >=26 declared subtypes",
              "eshkol_heap_subtype_is_declared table mismatch");

        check_eq(eshkol_evac_verify_layout_leaf_agreement(), 0,
                 "layout_registry.c LEAF flags agree 100% with runtime_regions_evacuation.cpp evac_kind_for",
                 "reconcile ESHKOL_LAYOUT_FLAG_LEAF with evac_kind_for switch");

        const eshkol_layout_desc_t* rat_desc = eshkol_layout_lookup(ESHKOL_LAYOUT_RATIONAL);
        check(rat_desc != nullptr && (rat_desc->flags & ESHKOL_LAYOUT_FLAG_LEAF) == 0u && rat_desc->trace != nullptr,
              "ABI v2 layout registry marks RATIONAL non-leaf (big_num/big_den require EVAC_RATIONAL)",
              "never set ESHKOL_LAYOUT_FLAG_LEAF on ESHKOL_LAYOUT_RATIONAL");

        const eshkol_layout_desc_t* param_desc = eshkol_layout_lookup(ESHKOL_LAYOUT_PARAMETER);
        check(eshkol_layout_id_for_heap_subtype(HEAP_SUBTYPE_PARAMETER) == ESHKOL_LAYOUT_PARAMETER &&
              param_desc != nullptr && (param_desc->flags & ESHKOL_LAYOUT_FLAG_LEAF) == 0u,
              "ABI v2 layout registry maps HEAP_SUBTYPE_PARAMETER to non-leaf ESHKOL_LAYOUT_PARAMETER",
              "map HEAP_SUBTYPE_PARAMETER in eshkol_layout_id_for_heap_subtype");

#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
        // Bounded tracer OOB falsifier: a vector claiming count=999999 inside a
        // 24-byte payload must be rejected by trace_vector_like with rc != 0.
        {
            void* vec_payload = arena_allocate_with_header(arena, 24, HEAP_SUBTYPE_VECTOR, 0);
            check(vec_payload != nullptr, "Allocated test vector for bounded tracer check", "arena alloc failed");
            if (vec_payload) {
                *static_cast<uint64_t*>(vec_payload) = 999999ULL;
                const eshkol_layout_desc_t* vec_desc = eshkol_layout_lookup(ESHKOL_LAYOUT_VECTOR);
                auto noop_visit = [](eshkol_tagged_value_t*, void*) {};
                int trc = (vec_desc && vec_desc->trace) ? vec_desc->trace(vec_payload, noop_visit, nullptr) : 0;
                check(trc != 0,
                      "ABI v2 trace_vector_like rejects out-of-bounds count > payload_size",
                      "enforce payload_size bound in lib/core/layout_registry.c::trace_vector_like");
            }
        }
#endif
    }

    arena_destroy(arena);

    std::cout << '\n';
    if (failures != 0) {
        std::cout << "abi_layout_pin_test: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "abi_layout_pin_test: PASS\n";
    return 0;
}
