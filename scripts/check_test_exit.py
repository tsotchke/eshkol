"""Preserve a nonzero exit as a CTest failure even when pass text matched."""
import subprocess
import sys


def main(argv):
    try:
        # Inherit the original streams, working directory, environment and
        # process group. CTest still owns timeouts and the whole process tree.
        status = subprocess.call(argv)
    except OSError as exc:
        print(f"ESHKOL_TEST_COMMAND_FAILED={exc}", file=sys.stderr)
        return 1
    if status:
        print(f"ESHKOL_TEST_COMMAND_FAILED={status}", file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
