"""Stop only a project-local Uvicorn process, even if another checkout is running."""
import os
from pathlib import Path
import signal
import sys
import time


def servers():
    root = Path(__file__).resolve().parents[1]
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != os.getuid() or (proc / "cwd").resolve() != root:
                continue
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if args[1:4] == [b"-m", b"uvicorn", b"src.api.app:app"] and b"8000" in args:
                yield int(proc.name)
        except OSError:
            continue


if __name__ == "__main__":
    targets = set(servers())
    for sig, seconds in [(signal.SIGTERM, 6), (signal.SIGKILL, 2)]:
        for pid in targets.intersection(servers()):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        end = time.monotonic() + seconds
        while targets and time.monotonic() < end:
            time.sleep(0.2)
            targets.intersection_update(servers())
        if not targets:
            break
    sys.exit(int(bool(targets)))
