/*
 * module_graph.h — Module dependency resolver (cycle detection & topological
 * sort) and module symbol table extracted from exe/eshkol-run.cpp.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#ifndef ESHKOL_FRONTEND_MODULE_GRAPH_H
#define ESHKOL_FRONTEND_MODULE_GRAPH_H

#include <eshkol/logger.h>
#include <map>
#include <set>
#include <string>
#include <vector>

class ModuleDependencyResolver {
public:
    // Module states for cycle detection (DFS coloring)
    enum class ModuleState { UNVISITED, VISITING, VISITED };

    // Add a module and its dependencies
    void addModule(const std::string& module_name, const std::vector<std::string>& dependencies) {
        if (dependency_graph.find(module_name) == dependency_graph.end()) {
            dependency_graph[module_name] = dependencies;
            module_states[module_name] = ModuleState::UNVISITED;
        }
    }

    // Check for cycles and return topologically sorted module order
    // Returns empty vector if cycle detected
    std::vector<std::string> resolve() {
        std::vector<std::string> sorted_modules;
        std::vector<std::string> cycle_path;

        for (const auto& [module_name, _] : dependency_graph) {
            if (module_states[module_name] == ModuleState::UNVISITED) {
                if (!dfs(module_name, sorted_modules, cycle_path)) {
                    // Cycle detected
                    std::string cycle_str = formatCycle(cycle_path);
                    eshkol_error("Circular dependency detected: %s", cycle_str.c_str());
                    return {};
                }
            }
        }

        // Reverse for topological order (dependencies first)
        std::reverse(sorted_modules.begin(), sorted_modules.end());
        return sorted_modules;
    }

    // Clear the resolver state
    void clear() {
        dependency_graph.clear();
        module_states.clear();
    }

private:
    std::map<std::string, std::vector<std::string>> dependency_graph;
    std::map<std::string, ModuleState> module_states;

    // DFS with cycle detection
    bool dfs(const std::string& module, std::vector<std::string>& sorted,
             std::vector<std::string>& path) {
        module_states[module] = ModuleState::VISITING;
        path.push_back(module);

        auto it = dependency_graph.find(module);
        if (it != dependency_graph.end()) {
            for (const auto& dep : it->second) {
                // Ensure dependency is in the graph
                if (dependency_graph.find(dep) == dependency_graph.end()) {
                    dependency_graph[dep] = {};
                    module_states[dep] = ModuleState::UNVISITED;
                }

                if (module_states[dep] == ModuleState::VISITING) {
                    // Cycle detected - add the closing node
                    path.push_back(dep);
                    return false;
                }

                if (module_states[dep] == ModuleState::UNVISITED) {
                    if (!dfs(dep, sorted, path)) {
                        return false;
                    }
                }
            }
        }

        module_states[module] = ModuleState::VISITED;
        sorted.push_back(module);
        path.pop_back();
        return true;
    }

    std::string formatCycle(const std::vector<std::string>& path) {
        if (path.empty()) return "(empty)";

        std::string result;
        // Find where cycle starts (last element appears earlier)
        size_t cycle_start = 0;
        for (size_t i = 0; i < path.size() - 1; i++) {
            if (path[i] == path.back()) {
                cycle_start = i;
                break;
            }
        }

        for (size_t i = cycle_start; i < path.size(); i++) {
            if (i > cycle_start) result += " -> ";
            result += path[i];
        }
        return result;
    }
};

// Global module resolver instance

class ModuleSymbolTable {
public:
    // Register a module's exported symbols
    void registerModuleExports(const std::string& module_name, const std::set<std::string>& exports) {
        module_exports[module_name] = exports;
    }

    std::set<std::string> exportsFor(const std::string& module_name) const {
        auto it = module_exports.find(module_name);
        if (it == module_exports.end()) {
            return {};
        }
        return it->second;
    }

    // Get the private (mangled) name for a symbol
    static std::string getPrivateName(const std::string& module_name, const std::string& symbol) {
        // Convert module name to safe identifier: test.modules.mod_a -> __test_modules_mod_a__
        std::string mangled = "__";
        for (char c : module_name) {
            mangled += (c == '.') ? '_' : c;
        }
        mangled += "__";
        mangled += symbol;
        return mangled;
    }

    // Clear all tracked modules
    void clear() {
        module_exports.clear();
    }

    // Debug: print all registered exports
    void dump() const {
        for (const auto& [module, exports] : module_exports) {
            std::string exp_str;
            for (const auto& e : exports) {
                if (!exp_str.empty()) exp_str += ", ";
                exp_str += e;
            }
            eshkol_debug("Module '%s' exports: [%s]", module.c_str(), exp_str.c_str());
        }
    }

private:
    std::map<std::string, std::set<std::string>> module_exports;
};

// Global symbol table instance

#endif /* ESHKOL_FRONTEND_MODULE_GRAPH_H */
