"""Linux trial launcher. A killed scheduler must not orphan a harness process tree."""

import ctypes
import os
import signal
import sys


def main() -> None:
    parent = int(sys.argv[1])
    libc = ctypes.CDLL(None, use_errno=True)
    # PR_SET_PDEATHSIG. Check again after registration to close the startup race.
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
        raise RuntimeError("Cannot establish trial supervision")
    os.execvp(
        "unshare",
        [
            "unshare",
            "-Urnpf",
            "--kill-child=KILL",
            "--mount-proc",
            "--",
            sys.executable,
            "-I",
            "-B",
            *sys.argv[2:],
        ],
    )


if __name__ == "__main__":
    main()
