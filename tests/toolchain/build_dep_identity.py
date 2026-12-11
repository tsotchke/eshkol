#!/usr/bin/env python3
"""The build tree must own its dependency records.

Two ways an incremental build can link a stale object, both seen in practice:

1. The build directory was configured in a DIFFERENT source tree and then
   copied or moved (seeding a lane from another lane's build dir, restoring a
   cache, sharing a container image).  Ninja's dependency log holds absolute
   paths, so after the copy every recorded header path still points at the
   other tree.  A header edited here then invalidates nothing, the includers
   are not rebuilt, and the link fails with an undefined reference to the old
   signature -- or, worse, succeeds against a stale definition.

2. A translation unit reaches a header through a path the scan did not record,
   so editing the header rebuilds nothing.

This check tests both: the cache's recorded source directory must be this
source tree, and, under Ninja, the objects that include a public backend
header must list that header in the dependency log.

Usage: build_dep_identity.py <source-dir> <binary-dir>
"""
import pathlib
import re
import shutil
import subprocess
import sys

# (object path relative to the build dir, header it must depend on)
WATCHED = [
    ("CMakeFiles/eshkol-static.dir/lib/backend/llvm_codegen.cpp.o",
     "inc/eshkol/backend/codegen_context.h"),
    ("CMakeFiles/eshkol-static.dir/lib/backend/hash_codegen.cpp.o",
     "inc/eshkol/backend/codegen_context.h"),
    ("CMakeFiles/eshkol-static.dir/lib/backend/collection_codegen.cpp.o",
     "inc/eshkol/backend/codegen_context.h"),
    ("CMakeFiles/eshkol-static.dir/lib/backend/codegen_context.cpp.o",
     "inc/eshkol/backend/codegen_context.h"),
]


def fail(message):
    print("FAIL: " + message)
    return 1


def main():
    if len(sys.argv) != 3:
        return fail("usage: build_dep_identity.py <source-dir> <binary-dir>")
    source = pathlib.Path(sys.argv[1]).resolve()
    binary = pathlib.Path(sys.argv[2]).resolve()

    cache = binary / "CMakeCache.txt"
    if not cache.is_file():
        return fail("no CMakeCache.txt in %s" % binary)
    recorded = None
    for line in cache.read_text(errors="replace").splitlines():
        match = re.match(r"CMAKE_HOME_DIRECTORY:INTERNAL=(.*)", line)
        if match:
            recorded = pathlib.Path(match.group(1))
    if recorded is None:
        return fail("CMakeCache.txt records no CMAKE_HOME_DIRECTORY")
    try:
        same = recorded.resolve() == source
    except OSError:
        same = False
    if not same:
        return fail(
            "this build directory was configured in %s but is being used for %s. "
            "Its dependency records name the other tree, so a header changed here "
            "rebuilds nothing. Configure a fresh build directory instead of copying "
            "one." % (recorded, source))
    print("PASS: build directory belongs to this source tree (%s)" % source)

    deps_log = binary / ".ninja_deps"
    if not deps_log.is_file():
        print("PASS: no Ninja dependency log to check (generator is not Ninja)")
        print("RESULT: PASS")
        return 0
    ninja = shutil.which("ninja")
    if ninja is None:
        print("PASS: ninja not on PATH; dependency log not read")
        print("RESULT: PASS")
        return 0

    failures = 0
    for obj, header in WATCHED:
        if not (binary / obj).is_file():
            print("PASS: %s not built in this configuration" % obj)
            continue
        run = subprocess.run([ninja, "-t", "deps", obj], cwd=binary,
                             capture_output=True, text=True)
        listed = [line.strip() for line in run.stdout.splitlines()]
        wanted = str(source / header)
        if any(line == wanted for line in listed):
            print("PASS: %s depends on %s" % (obj, header))
            continue
        if not listed or listed[0].endswith("deps not found"):
            print("PASS: %s has no recorded deps yet (never built here)" % obj)
            continue
        failures += 1
        print("FAIL: %s does not list %s among its %d recorded dependencies; "
              "editing that header would not rebuild this object"
              % (obj, header, max(len(listed) - 1, 0)))

    print("RESULT: %s" % ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
