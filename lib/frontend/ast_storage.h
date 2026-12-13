/* Copyright (C) tsotchke. SPDX-License-Identifier: MIT */
// AST nodes can have shallow aliases after macro expansion. Each producer
// transfers a single allocation to the compilation owner, which releases it
// exactly once when the AST strings are retired.
#ifndef ESHKOL_FRONTEND_AST_STORAGE_H
#define ESHKOL_FRONTEND_AST_STORAGE_H

#include <cstddef>
#include <memory>

namespace eshkol::frontend {

void ast_storage_adopt(void* ptr, std::size_t count,
                       void (*destroy)(void*, std::size_t));
void ast_storage_release(void* ptr);
void ast_storage_teardown();

template <typename T>
T* ast_storage_new_array(std::size_t count) {
    if (!count) return nullptr;
    std::unique_ptr<T[]> values(new T[count]{});
    ast_storage_adopt(values.get(), count, [](void* p, std::size_t) {
        delete[] static_cast<T*>(p);
    });
    return values.release();
}

template <typename T>
T* ast_storage_new() { return ast_storage_new_array<T>(1); }

template <typename T>
T* ast_storage_new(const T& value) {
    T* slot = ast_storage_new_array<T>(1);
    *slot = value;
    return slot;
}

} // namespace eshkol::frontend

#endif
