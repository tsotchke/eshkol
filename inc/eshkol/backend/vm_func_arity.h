/**
 * @file vm_func_arity.h
 * @brief Arity metadata carried in a bytecode function's func-PC constant.
 *
 * The low 32 bits of a func-PC constant are the function's code offset; the
 * high bits describe its declared arity, so the metadata survives ESKB
 * serialization and code relocation. Two encodings exist:
 *
 *   compact  bit 40 set, bits 32..39 hold the arity, 255 means variadic.
 *            Written for every variadic function and for fixed arities
 *            0..254, so such constants are unchanged from earlier releases.
 *   wide     bit 41 set, bits 42..61 hold the fixed arity. Written for fixed
 *            arities of 255 and above.
 *
 * A constant with neither bit carries no arity (an anonymous or synthesized
 * closure); it decodes to VM_FUNC_ARITY_UNKNOWN.
 */
#ifndef ESHKOL_BACKEND_VM_FUNC_ARITY_H
#define ESHKOL_BACKEND_VM_FUNC_ARITY_H

#include <stdint.h>

#define VM_FUNC_ARITY_UNKNOWN  (-1)
#define VM_FUNC_ARITY_VARIADIC (-2)
/* Largest fixed arity the wide encoding represents. */
#define VM_FUNC_ARITY_MAX      ((1 << 20) - 1)

#define VM_FUNC_ARITY_COMPACT_FLAG  (INT64_C(1) << 40)
#define VM_FUNC_ARITY_WIDE_FLAG     (INT64_C(1) << 41)
#define VM_FUNC_ARITY_COMPACT_VARIADIC 255

/** Pack @p pc with @p arity (a fixed count, or VM_FUNC_ARITY_VARIADIC). */
static inline int64_t vm_func_arity_pack(int32_t pc, int32_t arity) {
    int64_t packed = (int64_t)(uint32_t)pc;
    if (arity == VM_FUNC_ARITY_VARIADIC)
        return packed | VM_FUNC_ARITY_COMPACT_FLAG |
               ((int64_t)VM_FUNC_ARITY_COMPACT_VARIADIC << 32);
    if (arity >= 0 && arity < VM_FUNC_ARITY_COMPACT_VARIADIC)
        return packed | VM_FUNC_ARITY_COMPACT_FLAG | ((int64_t)arity << 32);
    if (arity >= 0 && arity <= VM_FUNC_ARITY_MAX)
        return packed | VM_FUNC_ARITY_WIDE_FLAG | ((int64_t)arity << 42);
    return packed;
}

/** The arity a func-PC constant declares: a fixed count,
 *  VM_FUNC_ARITY_VARIADIC, or VM_FUNC_ARITY_UNKNOWN. */
static inline int32_t vm_func_arity_unpack(int64_t constant) {
    if (constant & VM_FUNC_ARITY_WIDE_FLAG)
        return (int32_t)((constant >> 42) & VM_FUNC_ARITY_MAX);
    if (constant & VM_FUNC_ARITY_COMPACT_FLAG) {
        int32_t arity = (int32_t)((constant >> 32) & 0xFF);
        return arity == VM_FUNC_ARITY_COMPACT_VARIADIC ? VM_FUNC_ARITY_VARIADIC
                                                       : arity;
    }
    return VM_FUNC_ARITY_UNKNOWN;
}

#endif /* ESHKOL_BACKEND_VM_FUNC_ARITY_H */
