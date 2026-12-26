"""Tie a child process to its supervisor so no analytics process is orphaned."""
import ctypes
import os
import signal
import sys


def exit_with_parent(expected_parent: int) -> bool:
    """Ask Linux to signal this process when its parent dies. False if it already has."""
    if sys.platform != "linux":
        return True
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "could not register worker death signal")
    return os.getppid() == expected_parent
