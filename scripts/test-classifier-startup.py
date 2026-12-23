#!/usr/bin/env python3
"""Deny thread creation only in a paused Linux classifier regression child."""
import os
import resource
import selectors
import subprocess
import sys
import time


def main():
    if os.geteuid() == 0:
        raise RuntimeError("run the startup regression unprivileged; root bypasses RLIMIT_NPROC")
    child = subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, bufsize=0)
    original = resource.prlimit(child.pid, resource.RLIMIT_NPROC)
    pending = b""

    def wait_for(marker):
        nonlocal pending
        cutoff = time.monotonic() + 90
        with selectors.DefaultSelector() as selector:
            selector.register(child.stdout, selectors.EVENT_READ)
            while time.monotonic() < cutoff:
                if not selector.select(min(1, max(0, cutoff - time.monotonic()))):
                    continue
                chunk = os.read(child.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError(f"child exited before {marker}: {child.wait()}")
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                pending += chunk
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    if line.strip() == marker.encode():
                        return
        raise TimeoutError(f"child did not reach {marker}")

    try:
        wait_for("CLASSIFIER_STARTUP_READY")
        resource.prlimit(child.pid, resource.RLIMIT_NPROC, (1, original[1]))
        child.stdin.write(b"deny\n")
        child.stdin.flush()
        wait_for("CLASSIFIER_STARTUP_REJECTED")
        resource.prlimit(child.pid, resource.RLIMIT_NPROC, original)
        child.stdin.write(b"retry\n")
        child.stdin.flush()
        wait_for("CLASSIFIER_STARTUP_RETRY_OK")
        if child.wait(timeout=30) != 0:
            raise RuntimeError("startup regression child failed")
    finally:
        if child.poll() is None:
            resource.prlimit(child.pid, resource.RLIMIT_NPROC, original)
            child.kill()
            child.wait(timeout=10)


if __name__ == "__main__":
    main()
