"""Preserve a nonzero exit as a CTest failure even when pass text matched."""
import subprocess
import sys


def main(argv):
    expected = int(argv[0])
    try:
        # Inherit the original streams, working directory, environment and
        # process group. CTest still owns timeouts and the whole process tree.
        status = subprocess.call(argv[1:])
    except OSError as exc:
        print(f"ESHKOL_TEST_COMMAND_FAILED={exc}", file=sys.stderr)
        return 1
    if status == expected:
        return 0
    print(f"ESHKOL_TEST_COMMAND_FAILED={status} expected={expected}", file=sys.stderr)
    return status or 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
