// Copyright (C) tsotchke
// SPDX-License-Identifier: MIT
#include <eshkol/core/doc_query.h>
#include <eshkol/core/embedded_doc_pack.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

std::string to_lower_copy(const char* s) {
    if (!s) return "";
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

void print_json_string(const char* s) {
    std::putchar('"');
    if (s) {
        for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
            switch (*p) {
                case '"':  std::fputs("\\\"", stdout); break;
                case '\\': std::fputs("\\\\", stdout); break;
                case '\n': std::fputs("\\n", stdout); break;
                case '\r': std::fputs("\\r", stdout); break;
                case '\t': std::fputs("\\t", stdout); break;
                default:
                    if (*p < 0x20) {
                        std::printf("\\u%04x", static_cast<unsigned>(*p));
                    } else {
                        std::putchar(*p);
                    }
            }
        }
    }
    std::putchar('"');
}

const eshkol_doc_entry_t* find_exact_entry(const char* name) {
    if (!name || !*name) return nullptr;
    size_t lo = 0, hi = kEshkolEmbeddedDocsCount;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int cmp = std::strcmp(kEshkolEmbeddedDocs[mid].name, name);
        if (cmp == 0) return &kEshkolEmbeddedDocs[mid];
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return nullptr;
}

size_t edit_distance(const std::string& a, const std::string& b) {
    const size_t n = a.size(), m = b.size();
    std::vector<size_t> prev(m + 1), cur(m + 1);
    for (size_t j = 0; j <= m; ++j) prev[j] = j;
    for (size_t i = 1; i <= n; ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= m; ++j) {
            size_t cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
        }
        std::swap(prev, cur);
    }
    return prev[m];
}

std::vector<const eshkol_doc_entry_t*> suggest_similar(const char* query, size_t max_results = 6) {
    std::string q = to_lower_copy(query);
    std::vector<std::pair<size_t, const eshkol_doc_entry_t*>> scored;
    scored.reserve(kEshkolEmbeddedDocsCount);
    for (size_t i = 0; i < kEshkolEmbeddedDocsCount; ++i) {
        std::string cand = to_lower_copy(kEshkolEmbeddedDocs[i].name);
        size_t score = edit_distance(q, cand);
        if (cand.find(q) != std::string::npos) {
            score = (score > 2) ? 2 : score;
        }
        if (score <= std::max<size_t>(3, q.size() / 2 + 1)) {
            scored.push_back({score, &kEshkolEmbeddedDocs[i]});
        }
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        return std::strcmp(a.second->name, b.second->name) < 0;
    });
    std::vector<const eshkol_doc_entry_t*> out;
    for (size_t i = 0; i < scored.size() && out.size() < max_results; ++i) {
        out.push_back(scored[i].second);
    }
    return out;
}

void print_entry_json(const eshkol_doc_entry_t& e) {
    std::fputs("{\"name\":", stdout);
    print_json_string(e.name);
    std::fputs(",\"kinds\":", stdout);
    print_json_string(e.kinds);
    std::fputs(",\"category\":", stdout);
    print_json_string(e.category);
    if (e.arity != -999) {
        std::printf(",\"arity\":%d", static_cast<int>(e.arity));
    } else {
        std::fputs(",\"arity\":null", stdout);
    }
    if (e.min_arity != -999) {
        std::printf(",\"min_arity\":%d", static_cast<int>(e.min_arity));
    } else {
        std::fputs(",\"min_arity\":null", stdout);
    }
    std::fputs(",\"backends\":", stdout);
    print_json_string(e.backends);
    if (e.ast_op && *e.ast_op) {
        std::fputs(",\"ast_op\":", stdout);
        print_json_string(e.ast_op);
    }
    if (e.module && *e.module) {
        std::fputs(",\"module\":", stdout);
        print_json_string(e.module);
    }
    std::fputs(",\"signature\":", stdout);
    print_json_string(e.signature);
    std::fputs(",\"description\":", stdout);
    print_json_string(e.description);
    if (e.example && *e.example) {
        std::fputs(",\"example\":", stdout);
        print_json_string(e.example);
    }
    std::fputs("}", stdout);
}

void print_entry_human(const eshkol_doc_entry_t& e) {
    std::printf("%s  [%s | category: %s]\n", e.name, e.kinds, e.category);
    std::printf("  Signature: %s\n", e.signature);
    if (e.arity == -1) {
        if (e.min_arity >= 0) {
            std::printf("  Arity:     variadic (min %d)\n", static_cast<int>(e.min_arity));
        } else {
            std::fputs("  Arity:     variadic\n", stdout);
        }
    } else if (e.arity >= 0) {
        std::printf("  Arity:     %d\n", static_cast<int>(e.arity));
    }
    if (e.backends && *e.backends) {
        std::printf("  Backends:  %s\n", e.backends);
    }
    if (e.ast_op && *e.ast_op) {
        std::printf("  AST Op:    %s\n", e.ast_op);
    }
    if (e.module && *e.module) {
        std::printf("  Module:    %s\n", e.module);
    }
    if (e.description && *e.description) {
        std::printf("  Summary:   %s\n", e.description);
    }
    if (e.example && *e.example) {
        std::printf("  Example:   %s\n", e.example);
    }
}

} // namespace

extern "C" {

const char* eshkol_cli_doc_pack_hash(void) {
    return ESHKOL_DOC_PACK_HASH;
}

int eshkol_cli_doc_describe(bool json_mode) {
    std::map<std::string, size_t> by_category;
    for (size_t i = 0; i < kEshkolEmbeddedDocsCount; ++i) {
        by_category[kEshkolEmbeddedDocs[i].category]++;
    }

    if (json_mode) {
        std::printf("{\"doc_pack_hash\":\"%s\",\"total_symbols\":%zu,"
                    "\"builtins\":%u,\"special_forms\":%u,\"prelude\":%u,"
                    "\"curated_overlays\":%u,\"spec_topics\":[",
                    ESHKOL_DOC_PACK_HASH,
                    kEshkolEmbeddedDocsCount,
                    ESHKOL_DOC_PACK_BUILTIN_COUNT,
                    ESHKOL_DOC_PACK_SPECIAL_FORM_COUNT,
                    ESHKOL_DOC_PACK_PRELUDE_COUNT,
                    ESHKOL_DOC_PACK_CURATED_COUNT);
        for (size_t i = 0; i < kEshkolEmbeddedSpecTopicsCount; ++i) {
            if (i) std::putchar(',');
            std::fputs("{\"id\":", stdout);
            print_json_string(kEshkolEmbeddedSpecTopics[i].id);
            std::fputs(",\"title\":", stdout);
            print_json_string(kEshkolEmbeddedSpecTopics[i].title);
            std::printf(",\"bytes\":%zu}", std::strlen(kEshkolEmbeddedSpecTopics[i].body));
        }
        std::fputs("],\"categories\":{", stdout);
        bool first = true;
        for (const auto& [cat, count] : by_category) {
            if (!first) std::putchar(',');
            first = false;
            print_json_string(cat.c_str());
            std::printf(":%zu", count);
        }
        std::fputs("}}\n", stdout);
        return 0;
    }

    std::printf("Eshkol Embedded Language Specification (pack %.*s)\n", 12, ESHKOL_DOC_PACK_HASH);
    std::printf("  Symbols: %zu total (%u builtins, %u special forms, %u prelude, %u curated)\n",
                kEshkolEmbeddedDocsCount,
                ESHKOL_DOC_PACK_BUILTIN_COUNT,
                ESHKOL_DOC_PACK_SPECIAL_FORM_COUNT,
                ESHKOL_DOC_PACK_PRELUDE_COUNT,
                ESHKOL_DOC_PACK_CURATED_COUNT);
    std::fputs("\nSpec topics (eshkol-run --spec <topic> [--json]):\n", stdout);
    for (size_t i = 0; i < kEshkolEmbeddedSpecTopicsCount; ++i) {
        std::printf("  %-12s  %s (%zu bytes)\n",
                    kEshkolEmbeddedSpecTopics[i].id,
                    kEshkolEmbeddedSpecTopics[i].title,
                    std::strlen(kEshkolEmbeddedSpecTopics[i].body));
    }
    std::fputs("\nSymbol categories (eshkol-run --doc-search <query> [--json]):\n", stdout);
    for (const auto& [cat, count] : by_category) {
        std::printf("  %-22s  %zu\n", cat.c_str(), count);
    }
    std::fputs("\nUsage:\n"
               "  eshkol-run --doc <name> [--json]\n"
               "  eshkol-run --doc-search <query> [--json]\n"
               "  eshkol-run --spec <topic|list> [--json]\n"
               "  eshkol-run --describe [--json]\n"
               "  eshkol-run --doc-pack-hash\n",
               stdout);
    return 0;
}

int eshkol_cli_doc_lookup(const char* name, bool json_mode) {
    const eshkol_doc_entry_t* hit = find_exact_entry(name);
    if (hit) {
        if (json_mode) {
            print_entry_json(*hit);
            std::putchar('\n');
        } else {
            print_entry_human(*hit);
        }
        return 0;
    }

    auto suggestions = suggest_similar(name ? name : "");
    if (json_mode) {
        std::fputs("{\"error\":\"not_found\",\"query\":", stdout);
        print_json_string(name ? name : "");
        std::fputs(",\"suggestions\":[", stdout);
        for (size_t i = 0; i < suggestions.size(); ++i) {
            if (i) std::putchar(',');
            print_json_string(suggestions[i]->name);
        }
        std::fputs("]}\n", stdout);
    } else {
        std::printf("No embedded documentation entry for '%s'.\n", name ? name : "");
        if (!suggestions.empty()) {
            std::fputs("Did you mean:\n", stdout);
            for (const auto* s : suggestions) {
                std::printf("  %-24s  %s\n", s->name, s->signature);
            }
        }
    }
    return 1;
}

int eshkol_cli_doc_search(const char* query, const char* category, bool json_mode) {
    std::string q = to_lower_copy(query ? query : "");
    std::string cat_filter = to_lower_copy(category ? category : "");
    std::vector<const eshkol_doc_entry_t*> matches;
    for (size_t i = 0; i < kEshkolEmbeddedDocsCount; ++i) {
        const auto& e = kEshkolEmbeddedDocs[i];
        if (!cat_filter.empty() && to_lower_copy(e.category) != cat_filter) continue;
        if (q.empty() ||
            to_lower_copy(e.name).find(q) != std::string::npos ||
            to_lower_copy(e.description).find(q) != std::string::npos ||
            to_lower_copy(e.category).find(q) != std::string::npos) {
            matches.push_back(&e);
        }
    }

    constexpr size_t kLimit = 40;
    const size_t shown = std::min(matches.size(), kLimit);
    if (json_mode) {
        std::fputs("{\"query\":", stdout);
        print_json_string(query ? query : "");
        std::printf(",\"total\":%zu,\"shown\":%zu,\"matches\":[", matches.size(), shown);
        for (size_t i = 0; i < shown; ++i) {
            if (i) std::putchar(',');
            print_entry_json(*matches[i]);
        }
        std::fputs("]}\n", stdout);
        return 0;
    }

    std::printf("Matches for '%s' (%zu total, showing %zu):\n",
                query ? query : "", matches.size(), shown);
    for (size_t i = 0; i < shown; ++i) {
        const auto* e = matches[i];
        std::printf("  %-28s  %-14s  %s\n", e->name, e->category, e->signature);
    }
    if (matches.size() > shown) {
        std::printf("  ... (%zu more; refine query or use --doc <name>)\n",
                    matches.size() - shown);
    }
    return 0;
}

int eshkol_cli_doc_spec(const char* topic, bool json_mode) {
    if (!topic || !*topic || std::strcmp(topic, "list") == 0) {
        if (json_mode) {
            std::fputs("{\"topics\":[", stdout);
            for (size_t i = 0; i < kEshkolEmbeddedSpecTopicsCount; ++i) {
                if (i) std::putchar(',');
                std::fputs("{\"id\":", stdout);
                print_json_string(kEshkolEmbeddedSpecTopics[i].id);
                std::fputs(",\"title\":", stdout);
                print_json_string(kEshkolEmbeddedSpecTopics[i].title);
                std::printf(",\"bytes\":%zu}", std::strlen(kEshkolEmbeddedSpecTopics[i].body));
            }
            std::fputs("]}\n", stdout);
            return 0;
        }
        std::fputs("Available language spec topics:\n", stdout);
        for (size_t i = 0; i < kEshkolEmbeddedSpecTopicsCount; ++i) {
            std::printf("  %-12s  %s\n",
                        kEshkolEmbeddedSpecTopics[i].id,
                        kEshkolEmbeddedSpecTopics[i].title);
        }
        return 0;
    }

    std::string needle = to_lower_copy(topic);
    for (size_t i = 0; i < kEshkolEmbeddedSpecTopicsCount; ++i) {
        if (needle == kEshkolEmbeddedSpecTopics[i].id) {
            const auto& t = kEshkolEmbeddedSpecTopics[i];
            if (json_mode) {
                std::fputs("{\"id\":", stdout);
                print_json_string(t.id);
                std::fputs(",\"title\":", stdout);
                print_json_string(t.title);
                std::fputs(",\"body\":", stdout);
                print_json_string(t.body);
                std::fputs("}\n", stdout);
            } else {
                std::printf("# %s (%s)\n\n%s\n", t.title, t.id, t.body);
            }
            return 0;
        }
    }

    if (json_mode) {
        std::fputs("{\"error\":\"unknown_topic\",\"topic\":", stdout);
        print_json_string(topic);
        std::fputs("}\n", stdout);
    } else {
        std::printf("Unknown spec topic '%s'. Run `eshkol-run --spec list` to see available topics.\n",
                    topic);
    }
    return 1;
}

} // extern "C"
