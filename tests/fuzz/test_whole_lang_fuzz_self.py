#!/usr/bin/env python3
"""test_whole_lang_fuzz_self.py — fast self-tests for the whole-language
differential suite.

These tests exercise the suite's own machinery, not the compiler: generation
determinism, the family tagging the adaptive controller depends on, AST
mutation staying inside the value space, the delta-shrinker actually shrinking,
the adaptive controller's weight arithmetic, oracle-result comparison and its
numeric-tolerance classification, the malformed-input resilience verdicts, the
WebAssembly oracle's record schema, and the ICC trace schema.

Most tests need no built engine, so the suite stays fast on a checkout with no
build tree. The handful that would need one -- the Eshkol controller executing
under the engine, the bytecode resilience probe, the WebAssembly oracle
executing a program -- detect their inputs and skip cleanly when absent, which
is also how they auto-enable the moment a build is present.

Intermediates go under the repository's ignored scratch root and are LEFT IN
PLACE: this host wipes the system temporary directory on every boot, and the
project's standing rule is to archive rather than delete, so the evidence a
failing run leaves behind survives for inspection.

Run:  python3 -m unittest tests/fuzz/test_whole_lang_fuzz_self.py -v
      BUILD_DIR=/path/to/build python3 -m unittest ... -v   (engine tests too)

Copyright (C) Tsotchke Corporation. MIT License.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "lib"))

import gen_whole_lang_fuzz as gen           # noqa: E402
import run_whole_lang_fuzz as run           # noqa: E402

GUIDE = os.path.join(REPO_ROOT, "tests", "fuzz", "sdnc_fuzz_guide.esk")
WASM_ORACLE = os.path.join(REPO_ROOT, "tests", "fuzz", "browser_wasm_oracle.mjs")
WASM_MODULE = os.path.join(REPO_ROOT, "site", "static", "eshkol-vm.js")
BUILD_DIR = os.environ.get("BUILD_DIR", os.path.join(REPO_ROOT, "build"))
ESHKOL = os.path.join(BUILD_DIR, "eshkol-run")
VM = os.path.join(BUILD_DIR, "eshkol-vm-standalone-test")

SCRATCH = os.path.join(REPO_ROOT, ".scratch", "whole-lang-fuzz-selftest")


def workspace(name):
    """A durable, caller-named working directory for one test.

    Deliberately NOT the system temporary directory, and deliberately never
    cleaned up: on this host the system temporary directory does not survive a
    reboot, and the project rule is to archive rather than delete.
    """
    path = os.path.join(SCRATCH, name)
    os.makedirs(path, exist_ok=True)
    return path


# ───────────────────────────── generation ─────────────────────────────

class TestGeneration(unittest.TestCase):
    def test_generation_is_deterministic_in_the_seed(self):
        a = gen.generate(4242, 25)
        b = gen.generate(4242, 25)
        self.assertEqual([p.name for p in a], [p.name for p in b])
        self.assertEqual([p.source for p in a], [p.source for p in b])

    def test_a_different_seed_gives_a_different_corpus(self):
        a = gen.generate(1, 25)
        b = gen.generate(2, 25)
        self.assertNotEqual([p.source for p in a], [p.source for p in b])

    def test_every_program_is_tagged_with_exactly_one_known_family(self):
        for program in gen.generate(7, 60):
            self.assertIn(program.family, gen.FAMILIES)
            self.assertTrue(program.template, program.name)
            self.assertIn(program.family, program.name)

    def test_gated_families_stay_out_unless_asked_for(self):
        families = {p.family for p in gen.generate(9, 120)}
        for gated in gen.GATED_FAMILIES:
            self.assertNotIn(gated, families)
        enabled = {p.family for p in
                   gen.generate(9, 120, include_gated=("cognitive_hott",))}
        self.assertIn("cognitive_hott", enabled)

    def test_weights_steer_the_family_mix(self):
        weights = {"tensors_curvature": 50.0}
        families = [p.family for p in gen.generate(11, 120, weights=weights)]
        share = families.count("tensors_curvature") / float(len(families))
        self.assertGreater(share, 0.5)

    def test_every_family_is_reachable(self):
        seen = set()
        for seed in range(12):
            seen |= {p.family for p in
                     gen.generate(seed, 80, include_gated=gen.GATED_FAMILIES)}
        for family in gen.FAMILIES:
            self.assertIn(family, seen)

    def test_programs_are_closed(self):
        """No generated program may read the outside world.

        The check is textual and deliberately conservative: a single
        unexpected opener here is a generator defect, because every template is
        written to compute from its own literals only.
        """
        forbidden = ("open-input-file", "open-output-file", "read-line",
                     "current-time", "random", "getenv", "system",
                     "current-second", "current-jiffy")
        for program in gen.generate(13, 120, include_gated=gen.GATED_FAMILIES):
            for token in forbidden:
                self.assertNotIn(token, program.source,
                                 "%s is not closed" % program.name)
            # Every loop in the templates is a bounded counter or a structural
            # recursion over a literal list; a zero-argument self-call is the
            # shape that would break that guarantee.
            self.assertNotIn("(loop)", program.source)

    def test_surface_heads_are_tagged_from_the_declared_surface(self):
        if not os.path.exists(gen.DEFAULT_SURFACE):
            self.skipTest("the declared language surface is not present")
        surface = gen.Surface.load(gen.DEFAULT_SURFACE)
        programs = gen.generate(17, 60, surface=surface)
        union = set()
        for program in programs:
            self.assertTrue(program.surface_heads, program.name)
            self.assertTrue(program.surface_heads <= surface.all_names)
            union |= program.surface_heads
        self.assertGreater(len(union), 80)

    def test_rendering_round_trips_through_the_printer(self):
        self.assertEqual(gen.render(gen.sym("abc")), "abc")
        self.assertEqual(gen.render(True), "#t")
        self.assertEqual(gen.render(False), "#f")
        self.assertEqual(gen.render(3), "3")
        self.assertEqual(gen.render(2.0), "2.0")
        self.assertEqual(gen.render("a\"b"), '"a\\"b"')
        self.assertEqual(gen.render(gen.Char("a")), "#\\a")
        self.assertEqual(gen.render(gen.Char(" ")), "#\\space")
        self.assertEqual(gen.render([gen.sym("+"), 1, 2]), "(+ 1 2)")
        self.assertEqual(gen.render(gen.Raw("(* x x)")), "(* x x)")

    def test_parentheses_balance_in_every_generated_program(self):
        for program in gen.generate(19, 120, include_gated=gen.GATED_FAMILIES):
            depth = 0
            in_string = False
            previous = ""
            for ch in program.source:
                if in_string:
                    if ch == '"' and previous != "\\":
                        in_string = False
                elif ch == '"':
                    in_string = True
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    self.assertGreaterEqual(depth, 0, program.name)
                previous = ch
            self.assertEqual(depth, 0, program.name)

    def test_metamorphic_templates_state_at_least_one_law(self):
        for program in gen.generate(23, 80, include_gated=gen.GATED_FAMILIES):
            if not program.metamorphic:
                continue
            self.assertIn("law-", program.source, program.name)


# ───────────────────────────── mutation ─────────────────────────────

class TestMutation(unittest.TestCase):
    def test_mutation_changes_the_program_and_keeps_the_family(self):
        import random
        rng = random.Random(5)
        changed = 0
        for program in gen.generate(21, 40):
            mutant = gen.mutate(program, rng, steps=3)
            self.assertEqual(mutant.family, program.family)
            self.assertEqual(mutant.origin, program.origin)
            if mutant.source != program.source:
                changed += 1
        self.assertGreater(changed, 20)

    def test_mutation_leaves_the_original_untouched(self):
        import random
        rng = random.Random(6)
        program = gen.generate(23, 1)[0]
        before = program.source
        gen.mutate(program, rng, steps=5)
        self.assertEqual(program.source, before)

    def test_mutation_never_rewrites_a_head_symbol(self):
        import random
        rng = random.Random(7)
        for program in gen.generate(25, 30):
            mutant = gen.mutate(program, rng, steps=4)
            original = _head_multiset(program.forms)
            mutated = _head_multiset(mutant.forms)
            # A mutation may DROP a trailing argument (and with it a nested
            # call), but it must never introduce a head the original did not
            # have: that would turn the variant into a different program and
            # break the family tagging the controller relies on.
            self.assertTrue(set(mutated) <= set(original), program.name)
            self.assertLessEqual(len(mutated), len(original), program.name)

    def test_mutation_is_deterministic_in_its_generator(self):
        import random
        program = gen.generate(27, 1)[0]
        a = gen.mutate(program, random.Random(99), steps=4).source
        b = gen.mutate(program, random.Random(99), steps=4).source
        self.assertEqual(a, b)

    def test_mutated_programs_still_balance(self):
        import random
        rng = random.Random(11)
        for program in gen.generate(29, 40):
            mutant = gen.mutate(program, rng, steps=3)
            self.assertEqual(mutant.source.count("("),
                             mutant.source.count(")"), mutant.name)


def _head_multiset(forms):
    heads = []

    def visit(node):
        if isinstance(node, list) and node:
            if isinstance(node[0], gen.Sym):
                heads.append(node[0].name)
            for child in node:
                visit(child)

    for form in forms:
        visit(form)
    return sorted(heads)


# ───────────────────────────── shrinking ─────────────────────────────

class TestShrinking(unittest.TestCase):
    def test_every_candidate_is_smaller_or_simpler(self):
        program = gen.generate(29, 1)[0]
        candidates = list(gen.shrink_candidates(program))
        self.assertTrue(candidates)
        for candidate in candidates:
            self.assertLessEqual(len(candidate.source), len(program.source))
            self.assertEqual(candidate.family, program.family)

    def test_shrinking_drops_a_whole_top_level_form_first(self):
        program = gen.generate(31, 1)[0]
        if len(program.forms) < 2:
            self.skipTest("this program has a single top-level form")
        first = next(iter(gen.shrink_candidates(program)))
        self.assertEqual(len(first.forms), len(program.forms) - 1)

    def test_a_delta_loop_reaches_a_fixed_point(self):
        """Drive the shrinker with a predicate that keeps every candidate: it
        must terminate and must land on something materially smaller."""
        program = gen.generate(33, 1)[0]
        current = program
        for _ in range(200):
            try:
                candidate = next(iter(gen.shrink_candidates(current)))
            except StopIteration:
                break
            if candidate.source == current.source:
                break
            current = candidate
        self.assertLess(len(current.source), len(program.source))

    def test_shrinking_preserves_balanced_parentheses(self):
        for program in gen.generate(35, 8):
            for candidate in list(gen.shrink_candidates(program))[:40]:
                self.assertEqual(candidate.source.count("("),
                                 candidate.source.count(")"),
                                 candidate.name)

    def test_literal_simplification_moves_toward_the_simplest_value(self):
        self.assertEqual(gen._simplify_literal(1024), 512)
        self.assertEqual(gen._simplify_literal(1), 0)
        self.assertEqual(gen._simplify_literal(-1), 0)
        self.assertEqual(gen._simplify_literal(2.5), 0.0)
        self.assertEqual(gen._simplify_literal("abc"), "")
        self.assertIs(gen._simplify_literal(0), gen._NO_CHANGE)
        self.assertIs(gen._simplify_literal(""), gen._NO_CHANGE)

    def test_a_subexpression_collapses_to_a_same_shaped_literal(self):
        self.assertIs(gen._literal_for("string-length"), 0)
        self.assertEqual(gen._literal_for("chart-distance"), 0.0)
        self.assertIs(gen._literal_for("close?"), True)
        self.assertEqual(gen._literal_for("string-append"), "")
        self.assertIs(gen._literal_for("not-a-known-head"), gen._NO_CHANGE)


# ───────────────────────── adaptive controller ─────────────────────────

class TestAdaptiveController(unittest.TestCase):
    metrics = {
        "numeric_tower": {"programs": 10, "novelty": 4, "new_surface": 2,
                          "divergences": 1, "timeouts": 0, "icc_weakness": 0.4},
        "tensors_curvature": {"programs": 10, "novelty": 7, "new_surface": 5,
                              "divergences": 0, "timeouts": 0, "icc_weakness": 0.9},
        "macros_hygiene": {"programs": 10, "novelty": 1, "new_surface": 0,
                           "divergences": 0, "timeouts": 0, "icc_weakness": 0.1},
    }
    weights = {"numeric_tower": 0.33, "tensors_curvature": 0.33,
               "macros_hygiene": 0.34}

    def test_the_controller_program_is_a_closed_single_file_program(self):
        source = run.build_guide_program(2, self.metrics, self.weights,
                                         0.7, 0.02, 0.15)
        self.assertIn("(define fuzz-round-input", source)
        self.assertIn("run-controller", source)
        top_level = [line for line in source.split("\n")
                     if line.startswith("(define fuzz-round-input")]
        self.assertEqual(len(top_level), 1)
        self.assertNotIn("open-input-file", source)
        self.assertEqual(source.count("("), source.count(")"))

    def test_the_controller_program_is_deterministic(self):
        a = run.build_guide_program(3, self.metrics, self.weights, 0.7, 0.02, 0.15)
        b = run.build_guide_program(3, self.metrics, self.weights, 0.7, 0.02, 0.15)
        self.assertEqual(a, b)

    def test_every_family_reaches_the_controller_input(self):
        source = run.build_guide_program(1, self.metrics, self.weights,
                                         0.7, 0.02, 0.15)
        for family in self.metrics:
            self.assertIn('"%s"' % family, source)

    def test_the_cognitive_backend_region_is_swappable(self):
        pure = run.guide_source(False)
        cognitive = run.guide_source(True)
        self.assertIn('"pure-associative"', pure)
        self.assertNotIn("make-dnc-memory", pure)
        self.assertIn("make-dnc-memory", cognitive)
        self.assertNotIn('"pure-associative"', cognitive)
        # The swap must be a region substitution, not a rewrite of the policy.
        self.assertIn("run-controller", cognitive)
        self.assertIn("family-reward", cognitive)
        self.assertEqual(cognitive.count("("), cognitive.count(")"))

    def test_output_parsing_recovers_the_distribution(self):
        text = ("SDNC-ROUND 2 backend pure-associative families 2\n"
                "SDNC-FAMILY a reward 1.000000 trace 0.300000 weight 0.600000\n"
                "SDNC-FAMILY b reward 0.100000 trace 0.200000 weight 0.400000\n"
                'SDNC-WEIGHTS-JSON {"a": 0.600000, "b": 0.400000}\n'
                "SDNC-SUM 1.000000\n")
        weights, total, rows = run.parse_guide_output(text)
        self.assertEqual(weights, {"a": 0.6, "b": 0.4})
        self.assertAlmostEqual(total, 1.0)
        self.assertEqual(len(rows), 2)

    def test_output_parsing_refuses_a_malformed_distribution(self):
        weights, total, rows = run.parse_guide_output("nothing useful here\n")
        self.assertIsNone(weights)
        self.assertIsNone(total)
        self.assertEqual(rows, [])
        weights, _total, _rows = run.parse_guide_output(
            "SDNC-WEIGHTS-JSON {not json}\n")
        self.assertIsNone(weights)

    def test_weight_normalization_never_starves_a_family(self):
        families = gen.enabled_families()
        probs = gen.normalize_weights({"numeric_tower": 1000.0}, families)
        self.assertAlmostEqual(sum(probs.values()), 1.0)
        for family in families:
            self.assertGreater(probs[family], 0.0)

    def test_weight_normalization_survives_hostile_input(self):
        families = ("a", "b")
        for hostile in ({}, {"a": None}, {"a": "x"}, {"a": -5.0, "b": -1.0},
                        {"c": 1.0}):
            probs = gen.normalize_weights(hostile, families)
            self.assertAlmostEqual(sum(probs.values()), 1.0)
            self.assertEqual(set(probs), set(families))

    def test_priority_map_loading_accepts_both_shapes(self):
        workdir = workspace("priority-maps")
        flat = os.path.join(workdir, "flat.json")
        with open(flat, "w", encoding="utf-8") as handle:
            json.dump({"numeric_tower": 0.5}, handle)
        nested = os.path.join(workdir, "nested.json")
        with open(nested, "w", encoding="utf-8") as handle:
            json.dump({"weights": {"numeric_tower": 0.5}}, handle)
        self.assertEqual(gen.load_weights(flat), {"numeric_tower": 0.5})
        self.assertEqual(gen.load_weights(nested), {"numeric_tower": 0.5})
        self.assertEqual(gen.load_weights(None), {})

    @unittest.skipUnless(os.path.exists(ESHKOL),
                         "no built engine; set BUILD_DIR to enable")
    def test_the_controller_runs_under_the_engine_and_sums_to_one(self):
        source = run.build_guide_program(2, self.metrics, self.weights,
                                         0.7, 0.02, 0.15)
        workdir = workspace("controller-native")
        path = os.path.join(workdir, "guide.esk")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(source)
        proc = subprocess.run([ESHKOL, "-r", path], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=300)
        text = proc.stdout.decode("utf-8", "replace")
        self.assertEqual(proc.returncode, 0,
                         proc.stderr.decode("utf-8", "replace")[-400:])
        weights, total, rows = run.parse_guide_output(text)
        self.assertIsNotNone(weights, text)
        self.assertAlmostEqual(total, 1.0, places=5)
        self.assertEqual(set(weights), set(self.metrics))
        self.assertEqual(len(rows), len(self.metrics))
        # The family that produced a divergence and the family that reached the
        # most new surface must both outrank the quiet family.
        self.assertGreater(weights["tensors_curvature"], weights["macros_hygiene"])
        self.assertGreater(weights["numeric_tower"], weights["macros_hygiene"])

    @unittest.skipUnless(os.path.exists(ESHKOL) and os.path.exists(VM),
                         "no built engine; set BUILD_DIR to enable")
    def test_the_controller_agrees_between_the_native_and_bytecode_engines(self):
        source = run.build_guide_program(2, self.metrics, self.weights,
                                         0.7, 0.02, 0.15)
        workdir = workspace("controller-cross-engine")
        path = os.path.join(workdir, "guide.esk")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(source)
        native = subprocess.run([ESHKOL, "-r", path], stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, timeout=300)
        env = dict(os.environ, ESHKOL_VM_NO_DISASM="1")
        vm = subprocess.run([VM, path], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=300, env=env)
        a, _total_a, _rows_a = run.parse_guide_output(
            native.stdout.decode("utf-8", "replace"))
        b, _total_b, _rows_b = run.parse_guide_output(
            run.strip_banner(vm.stdout.decode("utf-8", "replace")))
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        self.assertEqual(a, b)


# ───────────────────────── oracle comparison ─────────────────────────

class FakeResult(run.Result):
    def __init__(self, oracle, out="", rc=0, err="", timed_out=False,
                 compile_failed=False, available=True):
        run.Result.__init__(self, oracle)
        self.out = out
        self.rc = rc
        self.err = err
        self.timed_out = timed_out
        self.compile_failed = compile_failed
        self.available = available


class FakeArgs:
    float_tolerance = 1e-9
    strict_floats = False
    strict_timeouts = False
    shrink_limit = 10
    seed = 1
    per_round = 1
    rounds = 1


class BareHarness(run.Harness):
    """A harness with its process plumbing left out: the comparison logic under
    test is pure, so it needs no build tree and no evidence directory."""

    def __init__(self, oracles):
        self.args = FakeArgs()
        self.oracles = list(oracles)
        self.requested_oracles = None
        self.explicit_oracle_selection = False
        self.main_comparison_count = 0
        self.main_compared_oracles = set()
        self.events = []
        self.findings = []
        self.finding_index = 0
        self.capabilities = {}
        self.seen_heads = set()

    def emit(self, probe, payload, status="INFO"):
        self.events.append((probe, status, payload))


class _SelectionHarness:
    def __init__(self):
        self.eshkol = "/missing/eshkol-run"
        self.vm_bin = "/missing/eshkol-vm"
        self.requested_oracles = None
        self.events = []

    def emit(self, probe, payload, status="INFO"):
        self.events.append((probe, status, payload))


class TestComparison(unittest.TestCase):
    def setUp(self):
        self.h = BareHarness(["jit-cached", "aot-o2", "vm-src", "wasm-node"])

    def test_identical_output_is_full_agreement(self):
        results = {name: FakeResult(name, out="42\n") for name in self.h.oracles}
        divergences, agreement, usable = self.h.compare(results)
        self.assertEqual(divergences, [])
        self.assertEqual(len(usable), 4)
        self.assertTrue(all(v == "agree" for v in agreement.values()))
        self.assertEqual(len(agreement), 6)

    def test_real_comparison_is_recorded_for_a_valid_deterministic_program(self):
        h = BareHarness(["jit-cached", "vm-src"])
        results = {
            "jit-cached": FakeResult("jit-cached", out="(+ 1 2) => 3\n"),
            "vm-src": FakeResult("vm-src", out="(+ 1 2) => 3\n"),
        }
        divergences, agreement, _usable = h.compare(results)
        h.record_main_comparisons(agreement)
        self.assertEqual(divergences, [])
        self.assertEqual(h.main_comparison_count, 1)
        self.assertEqual(h.main_compared_oracles, {"jit-cached", "vm-src"})

    def test_compare_does_not_count_probe_or_shrink_comparisons(self):
        h = BareHarness(["jit-cached", "vm-src"])
        results = {name: FakeResult(name, out="3\n") for name in h.oracles}
        _divergences, agreement, _usable = h.compare(results)
        self.assertEqual(agreement, {("jit-cached", "vm-src"): "agree"})
        self.assertEqual(h.main_comparison_count, 0)

    def test_chrome_without_explicit_oracles_is_still_requested(self):
        h = _SelectionHarness()
        run.Harness._select_oracles(
            h, SimpleNamespace(oracles=None, chrome=True))
        self.assertEqual(h.requested_oracles, ("wasm-chrome",))

    def test_chrome_is_added_to_explicit_oracles_and_duplicates_are_removed(self):
        h = _SelectionHarness()
        run.Harness._select_oracles(
            h, SimpleNamespace(oracles="jit-cached,jit-cached", chrome=True))
        self.assertEqual(h.requested_oracles,
                         ("jit-cached", "wasm-chrome"))

    def test_comparison_gate_rejects_one_requested_engine(self):
        failures = run.comparison_gate_failures(("jit-cached",),
                                                 ("jit-cached",), (), 0,
                                                 require_two_requested=True)
        self.assertIn("TOO_FEW_REQUESTED_ENGINES",
                      {failure["kind"] for failure in failures})

    def test_default_chrome_request_does_not_trigger_explicit_minimum(self):
        h = _SelectionHarness()
        with patch.object(os.path, "exists", return_value=True):
            discovered = run.Harness._select_oracles(
                h, SimpleNamespace(oracles=None, chrome=True))
        self.assertEqual(discovered,
                         ["jit-cached", "jit-uncached", "aot-o0", "aot-o2",
                          "vm-src", "vm-eskb", "wasm-node", "wasm-chrome"])
        failures = run.comparison_gate_failures(
            h.requested_oracles, discovered, ("jit-cached", "wasm-chrome"), 1,
            require_two_requested=h.explicit_oracle_selection)
        self.assertEqual(failures, [])

    def test_comparison_gate_rejects_zero_comparisons(self):
        failures = run.comparison_gate_failures(None,
                                                 ("jit-cached", "vm-src"),
                                                 (), 0)
        self.assertEqual([failure["kind"] for failure in failures],
                         ["ZERO_COMPARISONS"])

    def test_comparison_gate_rejects_missing_requested_engine(self):
        failures = run.comparison_gate_failures(("jit-cached", "vm-src"),
                                                 ("jit-cached",), (), 0)
        self.assertIn("REQUESTED_ENGINE_MISSING",
                      {failure["kind"] for failure in failures})

    def test_comparison_gate_accepts_two_requested_engines_that_compare(self):
        failures = run.comparison_gate_failures(
            ("jit-cached", "vm-src"),
            ("jit-cached", "vm-src"),
            ("jit-cached", "vm-src"), 1)
        self.assertEqual(failures, [])

    def test_a_value_difference_is_a_gating_divergence(self):
        results = {name: FakeResult(name, out="42\n") for name in self.h.oracles}
        results["aot-o2"] = FakeResult("aot-o2", out="43\n")
        divergences, _agreement, _usable = self.h.compare(results)
        gating = [d for d in divergences if d["gating"]]
        self.assertTrue(gating)
        self.assertTrue(all(d["kind"] == "VALUE_DIVERGENCE" for d in gating))

    def test_the_per_call_newline_framing_is_tolerated(self):
        results = {
            "jit-cached": FakeResult("jit-cached", out="a:1\nb:2\n"),
            "vm-src": FakeResult("vm-src", out="a:\n1\nb:\n2\n"),
        }
        h = BareHarness(["jit-cached", "vm-src"])
        divergences, agreement, _usable = h.compare(results)
        self.assertEqual(divergences, [])
        self.assertEqual(set(agreement.values()), {"agree"})

    def test_a_last_place_numeric_difference_is_an_observation_not_a_gate(self):
        results = {
            "jit-cached": FakeResult("jit-cached", out="0.50157181262595770\n"),
            "wasm-node": FakeResult("wasm-node", out="0.50157181262595761\n"),
        }
        h = BareHarness(["jit-cached", "wasm-node"])
        divergences, agreement, _usable = h.compare(results)
        self.assertEqual(len(divergences), 1)
        self.assertEqual(divergences[0]["kind"], "NUMERIC_PRECISION")
        self.assertFalse(divergences[0]["gating"])
        self.assertEqual(set(agreement.values()), {"numeric"})

    def test_strict_floats_promotes_that_observation_to_a_gate(self):
        h = BareHarness(["jit-cached", "wasm-node"])
        h.args.strict_floats = True
        results = {
            "jit-cached": FakeResult("jit-cached", out="0.50157181262595770\n"),
            "wasm-node": FakeResult("wasm-node", out="0.50157181262595761\n"),
        }
        divergences, _agreement, _usable = h.compare(results)
        self.assertTrue(divergences[0]["gating"])

    def test_a_large_numeric_difference_is_never_a_tolerance_case(self):
        self.assertEqual(run.classify_difference("1.0", "2.0", 1e-9), "value")
        self.assertEqual(run.classify_difference("1.0", "1.0000000000001", 1e-9),
                         "numeric")
        self.assertEqual(run.classify_difference("a 1", "b 1", 1e-9), "value")
        self.assertEqual(run.classify_difference("x", "y", 1e-9), "value")
        self.assertEqual(run.classify_difference("1 2", "1", 1e-9), "value")

    def test_one_engine_refusing_a_closed_program_is_a_divergence(self):
        h = BareHarness(["jit-cached", "vm-src"])
        results = {
            "jit-cached": FakeResult("jit-cached", out="7\n"),
            "vm-src": FakeResult("vm-src", out="", rc=1, compile_failed=True,
                                 err="refused"),
        }
        divergences, _agreement, usable = h.compare(results)
        self.assertEqual(usable, ["jit-cached"])
        self.assertTrue(any("COMPILE_REFUSED" in d["kind"] for d in divergences))

    def test_a_fault_marker_makes_an_oracle_unusable(self):
        r = FakeResult("jit-cached", out="7\n",
                       err="[Eshkol] fatal signal: SIGSEGV")
        self.assertFalse(r.usable())
        self.assertEqual(r.state(), "runtime-error")

    def test_an_image_that_reports_an_error_but_exits_zero_is_still_unusable(self):
        r = FakeResult("wasm-node", out="ERROR: unhandled exception\n", rc=0)
        self.assertFalse(r.usable())

    def test_a_timeout_is_environmental_unless_asked_to_be_strict(self):
        h = BareHarness(["jit-cached", "aot-o2"])
        results = {
            "jit-cached": FakeResult("jit-cached", out="1\n"),
            "aot-o2": FakeResult("aot-o2", timed_out=True),
        }
        divergences, _agreement, _usable = h.compare(results)
        self.assertTrue(divergences)
        self.assertFalse(divergences[0]["gating"])
        h.args.strict_timeouts = True
        divergences, _agreement, _usable = h.compare(results)
        self.assertTrue(divergences[0]["gating"])

    def test_an_unavailable_oracle_is_not_a_divergence(self):
        h = BareHarness(["jit-cached", "wasm-chrome"])
        results = {
            "jit-cached": FakeResult("jit-cached", out="1\n"),
            "wasm-chrome": FakeResult("wasm-chrome", available=False),
        }
        divergences, _agreement, usable = h.compare(results)
        self.assertEqual(divergences, [])
        self.assertEqual(usable, ["jit-cached"])

    def test_a_law_that_does_not_hold_is_detected_per_oracle(self):
        h = BareHarness(["jit-cached", "vm-src"])
        results = {
            "jit-cached": FakeResult("jit-cached", out="law-symmetry:#t\n"),
            "vm-src": FakeResult("vm-src", out="law-symmetry:#f\n"),
        }
        laws = h.failed_laws(results)
        self.assertEqual(len(laws), 1)
        self.assertEqual(laws[0]["oracle"], "vm-src")

    def test_a_holding_law_is_not_reported(self):
        h = BareHarness(["jit-cached"])
        results = {"jit-cached": FakeResult("jit-cached",
                                            out="law-a:#t\nlaw-b:#t\n")}
        self.assertEqual(h.failed_laws(results), [])

    def test_the_shrink_invariant_ignores_the_values(self):
        h = BareHarness(["a", "b"])
        first = [{"kind": "VALUE_DIVERGENCE", "oracles": ["a", "b"],
                  "left": "1", "right": "2", "gating": True}]
        second = [{"kind": "VALUE_DIVERGENCE", "oracles": ["a", "b"],
                   "left": "0", "right": "9", "gating": True}]
        self.assertEqual(h.signature(first), h.signature(second))
        other = [{"kind": "ORACLE_TIMEOUT", "oracles": ["a", "b"], "gating": True}]
        self.assertNotEqual(h.signature(first), h.signature(other))

    def test_the_shrink_invariant_ignores_non_gating_observations(self):
        h = BareHarness(["a", "b"])
        with_noise = [
            {"kind": "VALUE_DIVERGENCE", "oracles": ["a", "b"], "gating": True},
            {"kind": "NUMERIC_PRECISION", "oracles": ["a", "b"], "gating": False},
        ]
        without = [{"kind": "VALUE_DIVERGENCE", "oracles": ["a", "b"],
                    "gating": True}]
        self.assertEqual(h.signature(with_noise), h.signature(without))

    def test_banner_stripping_keeps_only_values(self):
        noisy = ("=== Eshkol VM+Compiler — compiling x.esk ===\n"
                 "WARNING: something\n"
                 "7\n"
                 "=== Execution complete ===\n")
        self.assertEqual(run.strip_banner(noisy).strip(), "7")


# ───────────────────── malformed-input resilience ─────────────────────

def eskb_is_finding(rc, out, err, timed_out=False, label="mutated-0"):
    """Mirror of the bytecode resilience verdict, applied to a synthetic
    response so the judgement itself is testable without an engine."""
    joined = out + "\n" + err
    signalled = rc is not None and rc < 0
    assertion = ("Assertion" in joined or "Segmentation" in joined
                 or "abort" in joined.lower())
    accepted_silently = (rc == 0 and not any(
        m in joined for m in ("ERROR", "error", "refus", "invalid",
                              "malformed", "truncat")))
    return bool(timed_out or signalled or assertion
                or (accepted_silently and label != "truncated-0"))


class TestResilienceVerdicts(unittest.TestCase):
    def test_a_clean_refusal_passes(self):
        self.assertFalse(eskb_is_finding(rc=1, out="", err="ERROR: malformed image"))
        self.assertFalse(eskb_is_finding(rc=2, out="invalid bytecode", err=""))
        self.assertFalse(eskb_is_finding(rc=1, out="", err="truncated image"))

    def test_a_signal_is_a_finding(self):
        self.assertTrue(eskb_is_finding(rc=-11, out="", err=""))
        self.assertTrue(eskb_is_finding(rc=0, out="", err="Segmentation fault"))
        self.assertTrue(eskb_is_finding(rc=134, out="", err="Assertion failed"))

    def test_a_silent_acceptance_is_a_finding(self):
        self.assertTrue(eskb_is_finding(rc=0, out="720\n", err=""))

    def test_an_empty_image_may_be_accepted_silently(self):
        self.assertFalse(eskb_is_finding(rc=0, out="", err="",
                                         label="truncated-0"))

    def test_a_wedge_is_a_finding(self):
        self.assertTrue(eskb_is_finding(rc=None, out="", err="", timed_out=True))

    @unittest.skipUnless(os.path.exists(ESHKOL) and os.path.exists(VM),
                         "no built engine; set BUILD_DIR to enable")
    def test_the_bytecode_probe_runs_end_to_end(self):
        workdir = workspace("eskb-resilience")
        args = run.main.__wrapped__ if hasattr(run.main, "__wrapped__") else None
        self.assertIsNone(args)  # main is a plain function; parse via the CLI
        namespace = _parse_harness_args([
            "--build-dir", BUILD_DIR,
            "--out-dir", os.path.join(workdir, "out"),
            "--trace-file", os.path.join(workdir, "trace.jsonl"),
            "--rounds", "1", "--per-round", "1",
        ])
        harness = run.Harness(namespace)
        try:
            findings = run.Resilience(harness).eskb_resilience(99)
        finally:
            harness.close()
        self.assertIsInstance(findings, list)
        for finding in findings:
            self.assertIn("case", finding)
            self.assertIn("rc", finding)
        # The trace must record the probe either way.
        with open(namespace.trace_file, "r", encoding="utf-8") as handle:
            probes = [json.loads(line)["probe"] for line in handle if line.strip()]
        self.assertIn("eskb_resilience", probes)


def _parse_harness_args(argv):
    """Build a namespace with the harness's OWN parser, so the tests cannot
    drift from the command line the suite actually accepts."""
    import argparse
    holder = {}
    original = argparse.ArgumentParser.parse_args

    def capture(self, *args, **kwargs):
        holder["parser"] = self
        raise _StopParsing()

    argparse.ArgumentParser.parse_args = capture
    try:
        try:
            run.main([])
        except _StopParsing:
            pass
    finally:
        argparse.ArgumentParser.parse_args = original
    return holder["parser"].parse_args(argv)


class _StopParsing(Exception):
    pass


# ───────────────────── the WebAssembly oracle ─────────────────────

class TestWasmOracle(unittest.TestCase):
    def test_the_oracle_helper_is_present_and_executable(self):
        self.assertTrue(os.path.exists(WASM_ORACLE))
        self.assertTrue(os.access(WASM_ORACLE, os.X_OK))

    @unittest.skipUnless(shutil.which("node") is not None, "node is not on PATH")
    def test_the_oracle_parses_without_running(self):
        proc = subprocess.run([shutil.which("node"), "--check", WASM_ORACLE],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=120)
        self.assertEqual(proc.returncode, 0,
                         proc.stderr.decode("utf-8", "replace"))

    @unittest.skipUnless(shutil.which("node") is not None, "node is not on PATH")
    def test_the_oracle_refuses_a_call_with_no_module(self):
        proc = subprocess.run([shutil.which("node"), WASM_ORACLE],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=120)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("usage", proc.stderr.decode("utf-8", "replace"))

    @unittest.skipUnless(shutil.which("node") is not None
                         and os.path.exists(WASM_MODULE),
                         "the WebAssembly image is not present")
    def test_the_oracle_record_schema_is_complete(self):
        workdir = workspace("wasm-schema")
        path = os.path.join(workdir, "prog.esk")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write('(display (+ 20 22))(newline)\n')
        proc = subprocess.run(
            [shutil.which("node"), WASM_ORACLE, "--wasm", WASM_MODULE,
             "--jsonl", path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
        lines = [line for line in proc.stdout.decode("utf-8", "replace").split("\n")
                 if line.strip()]
        self.assertEqual(len(lines), 1, proc.stderr.decode("utf-8", "replace"))
        record = json.loads(lines[0])
        for key in ("file", "mode", "stdout", "stderr", "exit", "trapped",
                    "elapsed_ms"):
            self.assertIn(key, record)
        self.assertEqual(record["mode"], "node")
        self.assertEqual(record["stdout"].strip(), "42")
        self.assertFalse(record["trapped"])
        self.assertEqual(record["exit"], 0)

    @unittest.skipUnless(shutil.which("node") is not None
                         and os.path.exists(WASM_MODULE),
                         "the WebAssembly image is not present")
    def test_the_oracle_survives_malformed_source(self):
        """Source the reader cannot accept must come back as a record with a
        diagnostic, not as a lost oracle process."""
        workdir = workspace("wasm-malformed")
        path = os.path.join(workdir, "unbalanced.esk")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write('(display (+ 1 \n')
        proc = subprocess.run(
            [shutil.which("node"), WASM_ORACLE, "--wasm", WASM_MODULE,
             "--jsonl", path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
        lines = [line for line in proc.stdout.decode("utf-8", "replace").split("\n")
                 if line.strip()]
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertIn("file", record)
        self.assertEqual(proc.returncode, 0)

    @unittest.skipUnless(shutil.which("node") is not None
                         and os.path.exists(WASM_MODULE),
                         "the WebAssembly image is not present")
    def test_a_batch_produces_one_record_per_program(self):
        workdir = workspace("wasm-batch")
        paths = []
        for index in range(3):
            path = os.path.join(workdir, "p%d.esk" % index)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write('(display %d)(newline)\n' % index)
            paths.append(path)
        proc = subprocess.run(
            [shutil.which("node"), WASM_ORACLE, "--wasm", WASM_MODULE] + paths,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
        records = [json.loads(line) for line
                   in proc.stdout.decode("utf-8", "replace").split("\n")
                   if line.strip()]
        self.assertEqual(len(records), 3)
        self.assertEqual([r["stdout"].strip() for r in records], ["0", "1", "2"])


# ───────────────────────── the ICC trace schema ─────────────────────────

class TestTraceSchema(unittest.TestCase):
    def test_every_record_carries_the_ingestion_envelope(self):
        workdir = workspace("trace-envelope")
        trace = os.path.join(workdir, "trace.jsonl")
        harness = BareHarness(["jit-cached"])
        harness.trace_handle = open(trace, "w", encoding="utf-8")
        harness.events = 0
        run.Harness.emit(harness, "suite_start", {"seed": 1}, status="INFO")
        run.Harness.emit(harness, "divergence",
                         {"program": "p", "family": "numeric_tower"},
                         status="FAIL")
        harness.trace_handle.close()
        with open(trace, "r", encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertEqual(record["schema"], "icc.runtime_event.v1")
            self.assertEqual(record["kind"], "runtime_event")
            self.assertEqual(record["producer"], "run_whole_lang_fuzz")
            self.assertIn(record["status"], ("INFO", "PASS", "FAIL", "SKIP"))
            self.assertIn("probe", record)
            self.assertRegex(record["timestamp"],
                             r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        self.assertEqual(records[1]["probe"], "divergence")
        self.assertEqual(records[1]["status"], "FAIL")
        self.assertEqual(records[1]["family"], "numeric_tower")

    def test_every_record_is_json_serialisable_on_one_line(self):
        workdir = workspace("trace-one-line")
        trace = os.path.join(workdir, "trace.jsonl")
        harness = BareHarness(["jit-cached"])
        harness.trace_handle = open(trace, "w", encoding="utf-8")
        harness.events = 0
        run.Harness.emit(harness, "adaptive_round", {
            "round": 1,
            "metrics": {"numeric_tower": {"programs": 3}},
            "weights_out": {"numeric_tower": 0.5},
        })
        harness.trace_handle.close()
        with open(trace, "r", encoding="utf-8") as handle:
            lines = handle.read().strip().split("\n")
        self.assertEqual(len(lines), 1)
        json.loads(lines[0])

    def test_the_gate_event_name_is_stable(self):
        """The gate probe name is what ICC completion oracles key on, so it is
        pinned here rather than left to drift."""
        with open(os.path.join(REPO_ROOT, "scripts",
                               "run_whole_lang_fuzz.py"), "r",
                  encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn('"whole_lang_fuzz_oracle"', text)


# ───────────────────────── suite wiring ─────────────────────────

class TestSuiteWiring(unittest.TestCase):
    def test_the_declared_oracle_set_is_the_documented_one(self):
        self.assertEqual(run.ALL_ORACLES,
                         ("jit-cached", "jit-uncached", "aot-o0", "aot-o2",
                          "vm-src", "vm-eskb", "wasm-node", "wasm-chrome",
                          "wasm-edge", "wasm-firefox", "wasm-webkit", "wasm-safari"))
        self.assertNotIn("wasm-chrome", run.DEFAULT_ORACLES)
        self.assertEqual(len(run.DEFAULT_ORACLES), 7)

    def test_an_unknown_oracle_is_refused(self):
        with self.assertRaises(SystemExit):
            run.main(["--oracles", "not-an-oracle", "--build-dir", BUILD_DIR])

    def test_the_shell_entry_point_is_executable_and_parses(self):
        path = os.path.join(REPO_ROOT, "scripts", "run_whole_lang_fuzz.sh")
        self.assertTrue(os.access(path, os.X_OK))
        proc = subprocess.run(["bash", "-n", path], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=120)
        self.assertEqual(proc.returncode, 0,
                         proc.stderr.decode("utf-8", "replace"))

    def test_no_component_writes_to_volatile_storage(self):
        """This host wipes the system temporary directory on every boot, so no
        part of the suite may put work there."""
        for name in ("scripts/gen_whole_lang_fuzz.py",
                     "scripts/run_whole_lang_fuzz.py",
                     "scripts/run_whole_lang_fuzz.sh",
                     "tests/fuzz/browser_wasm_oracle.mjs",
                     "tests/fuzz/sdnc_fuzz_guide.esk"):
            with open(os.path.join(REPO_ROOT, name), "r",
                      encoding="utf-8") as handle:
                text = handle.read()
            for line in text.split("\n"):
                if line.lstrip().startswith((";;", "#", "//", "*", "/*")):
                    continue
                self.assertNotIn("tempfile.mkdtemp(prefix", line, name)
                self.assertNotIn('"/tmp', line, name)
                self.assertNotIn("'/tmp", line, name)
                self.assertNotIn("os.tmpdir()", line, name)

    def test_the_components_declare_their_licence(self):
        for name in ("scripts/gen_whole_lang_fuzz.py",
                     "scripts/run_whole_lang_fuzz.py",
                     "tests/fuzz/browser_wasm_oracle.mjs",
                     "tests/fuzz/sdnc_fuzz_guide.esk",
                     "tests/fuzz/test_whole_lang_fuzz_self.py"):
            with open(os.path.join(REPO_ROOT, name), "r",
                      encoding="utf-8") as handle:
                head = handle.read(4000)
            self.assertIn("MIT License", head, name)


if __name__ == "__main__":
    unittest.main()
