"""Measure the manual higher-order graph producer on two native Eshkol builds."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import tempfile
import time


def command(args, env=None):
    start = time.perf_counter_ns()
    result = subprocess.run(args, capture_output=True, env=env, timeout=180)
    if result.returncode:
        raise RuntimeError(f"{args} exited {result.returncode}: {result.stderr.decode(errors='replace')[-2000:]}")
    return result.stdout, time.perf_counter_ns() - start


def validate_graph(nodes, n):
    """Decode the graph from its roots. Derive the expected byte at each stream position."""
    if len(nodes) != 87 * n + 6:
        raise ValueError("wrong number of graph cells")
    visited = set()

    def node(i):
        if not 0 <= i < len(nodes):
            raise ValueError("invalid graph edge")
        visited.add(i)
        return nodes[i]

    def tagged(i, expected):
        head, tail = node(i)
        if head != expected:
            raise ValueError(f"expected tag {expected} at {i}")
        return tail

    def single(i):
        head, tail = node(i)
        if tail != -1:
            raise ValueError("unterminated singleton")
        return head

    def app(i):
        fun, tail = node(tagged(i, -6))
        return fun, single(tail)

    def pair(i, ordinal):
        body = single(tagged(i, -5))
        inner, tail = app(body)
        var, head = app(inner)
        arg = tagged(var, -4)
        if ordinal % 3 == 0:
            if arg != -22 - ordinal // 3:
                raise ValueError("wrong imported variable")
        elif node(arg) != (-2, -1):
            raise ValueError("wrong local variable")
        return head, tail

    cycle, rest = node(1)
    first, rest = node(rest)
    second, rest = node(rest)
    if first != second or single(rest) != 0 or node(cycle) != (-3, cycle) or node(first) != (-3, cycle):
        raise ValueError("cycle, sharing or root identity changed")
    cursor = 0
    for i in range(n):
        base = 9 * (n - 1 - i)
        bits, cursor = pair(cursor, base + 8)
        for j in reversed(range(8)):
            atom, bits = pair(bits, base + j)
            if atom != -7 - ((165 * i >> j) & 1):
                raise ValueError("wrong source byte")
        if bits != -8:
            raise ValueError("wrong bit-list terminator")
    if cursor != -9 or len(visited) != len(nodes):
        raise ValueError("lost cells or wrong stream terminator")


def run(exe, n, writer, dump):
    env = dict(os.environ, ESHKOL_GRAPH_BYTES=str(n), ESHKOL_GRAPH_WRITER=writer,
               ESHKOL_GRAPH_DUMP=str(int(dump)))
    output, wall_ns = command([exe], env)
    header, _, edges = output.partition(b"\n")
    root, fixture, count, alternate, elapsed = map(int, header.split())
    expected = 87 * n + 6
    if (root, fixture, count, alternate) != (0, 1, expected, expected if writer == "alternate" else 0):
        raise ValueError(f"unexpected producer result {header!r}")
    if elapsed <= 0 or bool(edges) != dump:
        raise ValueError("invalid timing or incomplete dump")
    if dump:
        nodes = [tuple(map(int, row.split())) for row in edges.splitlines()]
        validate_graph(nodes, n)
        nodes[0] = (-3, 0)
        try:
            validate_graph(nodes, n)
        except ValueError:
            pass
        else:
            raise ValueError("oracle accepted a corrupted stream root")
    return {"wall_ns": wall_ns, "construction_ns": elapsed}, hashlib.sha256(edges).hexdigest()


def executable_text_size(exe):
    size_tool = shutil.which("llvm-size-21") or shutil.which("llvm-size") or shutil.which("size")
    if size_tool is None:
        raise RuntimeError("an LLVM or GNU section-size tool is required")
    report = command([size_tool, "-A", exe])[0].decode()
    for line in report.splitlines():
        columns = line.split()
        if len(columns) >= 2 and columns[0] in (".text", "__text"):
            return int(columns[1], 0)
    raise ValueError(f"{size_tool} did not report the executable text section")


def measure(args, work):
    fixture = Path(__file__).with_name("known_proc_graph.esk")
    arms = {"off": (args.forward, []), "entry": (args.entry, ["--specialize-known-procs"]),
            "forward": (args.forward, ["--specialize-known-procs"])}
    result = {"machine": platform.machine(), "platform": platform.platform(),
              "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
              "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
              "sizes": args.sizes, "blocks": args.blocks, "opt_level": 2,
              "compilers": {}, "stdlib_objects": {}, "build": {}, "graphs": [], "samples": [], "paired_medians": []}
    orders = list(itertools.permutations(arms))
    for label, (compiler, _) in arms.items():
        result["compilers"][label] = hashlib.sha256(compiler.read_bytes()).hexdigest()
        stdlib = compiler.parent / "stdlib.o"
        if not stdlib.is_file():
            raise ValueError(f"build the matching stdlib target for {compiler} before measuring")
        result["stdlib_objects"][label] = hashlib.sha256(stdlib.read_bytes()).hexdigest()
    for trial in range(3):
        for label in tuple(arms)[trial:] + tuple(arms)[:trial]:
            compiler, flags = arms[label]
            exe = work / label
            env = dict(os.environ, ESHKOL_PATH=str(compiler.parent.parent / "lib"))
            _, ns = command([compiler, "-O2", *flags, "-L" + str(compiler.parent), "-o", exe, fixture], env)
            text = executable_text_size(exe)
            result["build"].setdefault(label, []).append({"compile_link_ns": ns, "text_bytes": text})
    for n in args.sizes:
        reference = None
        for writer in ("known", "alternate"):
            for label in arms:
                _, digest = run(work / label, n, writer, True)
                if reference is not None and digest != reference:
                    raise ValueError("graph bytes differ across arms or writer modes")
                reference = digest
                result["graphs"].append({"bytes": n, "writer": writer, "arm": label, "sha256": digest})
            for trial in range(args.blocks):
                row = {"bytes": n, "writer": writer, "block": trial, "arms": {}}
                for label in orders[trial % len(orders)]:
                    row["arms"][label], _ = run(work / label, n, writer, False)
                result["samples"].append(row)
            rows = [r["arms"] for r in result["samples"] if r["bytes"] == n and r["writer"] == writer]
            for ref in ("off", "entry"):
                summary = {"bytes": n, "writer": writer, "reference": ref}
                for metric in ("construction_ns", "wall_ns"):
                    deltas = [r[ref][metric] - r["forward"][metric] for r in rows]
                    summary[metric + "_saved"] = statistics.median(deltas)
                    summary[metric + "_wins"] = sum(d > 0 for d in deltas)
                result["paired_medians"].append(summary)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", type=Path, required=True, help="PR 1 native eshkol-run")
    parser.add_argument("--forward", type=Path, required=True, help="PR 2 native eshkol-run")
    parser.add_argument("--sizes", nargs="+", type=int, default=[64, 2048])
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.entry, args.forward = args.entry.resolve(), args.forward.resolve()
    if args.blocks < 1 or len(set(args.sizes)) != len(args.sizes) or any(not 1 <= n <= 2048 for n in args.sizes):
        parser.error("use positive blocks and distinct sizes from 1 to 2048")
    with tempfile.TemporaryDirectory() as directory:
        receipt = measure(args, Path(directory))
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
