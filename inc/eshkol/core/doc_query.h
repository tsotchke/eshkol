// Copyright (C) tsotchke
// SPDX-License-Identifier: MIT
#ifndef ESHKOL_CORE_DOC_QUERY_H
#define ESHKOL_CORE_DOC_QUERY_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Return the deterministic SHA-256 hash of the embedded language doc pack. */
const char* eshkol_cli_doc_pack_hash(void);

/** @brief Print a compact TOC of the embedded language surface (categories, counts, spec topics, byte budgets). */
int eshkol_cli_doc_describe(bool json_mode);

/** @brief Print full documentation for symbol @p name (returns 0 on hit, 1 on miss with did-you-mean suggestions). */
int eshkol_cli_doc_lookup(const char* name, bool json_mode);

/** @brief Search embedded language documentation by substring @p query and optional @p category filter. */
int eshkol_cli_doc_search(const char* query, const char* category, bool json_mode);

/** @brief Print a curated language specification chapter @p topic (or list topics when @p topic is NULL/"list"). */
int eshkol_cli_doc_spec(const char* topic, bool json_mode);

#ifdef __cplusplus
}
#endif

#endif // ESHKOL_CORE_DOC_QUERY_H
