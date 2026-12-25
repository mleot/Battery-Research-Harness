"""Opt-in Colab transport policy. Never execute an ambiguous remote update twice in place."""

import json
import math
import os
import re
import subprocess
from pathlib import Path
from time import monotonic, sleep, time


class Disconnected(RuntimeError):
    """A bounded transport failure. Revalidate the local checkpoint before continuing."""


def idle_balance() -> float:
    result = subprocess.run(
        ["colab", "usage"],
        check=True,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    match = re.search(r"Current balance: ([0-9]+(?:\.[0-9]+)?) compute units", result.stdout)
    if not match or not re.search(r"(?m)^Active assignments: 0\s*$", result.stdout):
        raise RuntimeError("cannot verify an idle Colab account")
    return float(match[1])


def transient(message: str) -> bool:
    return any(
        pattern in message.lower()
        for pattern in (
            "connection was lost",
            "connection reset by peer",
            "remote end closed connection",
            "broken pipe",
            "read timed out",
            "connection aborted",
            "connection timed out",
            "temporary failure in name resolution",
            "502 bad gateway",
            "503 service unavailable",
        )
    )


class Managed:
    """One invocation, one append-only journal. Every issued chunk costs budget."""

    def __init__(self, path: Path, reserve: float, steps: int) -> None:
        if not math.isfinite(reserve) or reserve < 1 or type(steps) is not int or steps < 1:
            raise ValueError("invalid reserve or step budget")
        with path.open("x") as file:
            self.stat = os.fstat(file.fileno())
        self.path = path
        self.reserve = reserve
        self.remaining = steps
        self.sessions = 0
        self.session = ""
        self.sample = None
        self.index = 0
        self.started = monotonic()

    def log(self, event: str, **fields: object) -> None:
        row = dict(event=event, job=self.index, session=self.session, unix_s=time(), **fields)
        fd = os.open(self.path, os.O_APPEND | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "a") as file:
            if not os.path.samestat(self.stat, os.fstat(fd)):
                raise RuntimeError("journal replaced")
            file.write(json.dumps(row, allow_nan=False) + "\n")
            file.flush()
            os.fsync(file.fileno())

    def begin(self, session: str, seconds: int) -> None:
        self.session = session
        self.before = idle_balance()
        if not math.isfinite(self.before) or self.before < self.reserve:
            raise RuntimeError("Colab balance below session start threshold")
        self.first_issue = True
        self.sessions += 1
        self.started = monotonic()
        self.log("reserved", balance=self.before, seconds=seconds)

    def finish(self) -> None:
        after = idle_balance()
        self.log(
            "released",
            balance=after,
            observed_units=self.before - after,
            duration_s=monotonic() - self.started,
        )

    def run(self, command: str, args: tuple[str, ...], deadline: float) -> None:
        from benchmarks.particle_gpu import parse_sample

        cmd = ["colab", command, "-s", self.session, *args]
        transfer = command in ("upload", "download")
        for attempt in range(3 if transfer else 1):
            available = deadline - monotonic()
            if command == "upload" and available < 150:
                raise RuntimeError("allow more session time for input transfers")
            if available <= 0:
                raise Disconnected("session deadline")
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=min(available, 240 if command == "exec" else 180),
                    stdin=subprocess.DEVNULL,
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                # Allocation and shutdown may leave an assignment in an unknown state.
                # A worker assertion, bad digest, sign-in error or quota error is final.
                if command == "new" or (
                    isinstance(exc, subprocess.CalledProcessError)
                    and not transient(f"{exc.stdout} {exc.stderr}")
                ):
                    raise
                self.log(
                    "interruption", command=command, attempt=attempt + 1, reason=type(exc).__name__
                )
                if not transfer or attempt == 2:
                    raise Disconnected(f"interrupted {command}") from exc
                sleep(2**attempt)
            else:
                if command == "exec":
                    self.sample = parse_sample(result.stdout)
                return

    def issue(self, steps: int, completed: int, deadline: float) -> None:
        if deadline - monotonic() < 150:
            if getattr(self, "first_issue", False):
                raise RuntimeError("allow more session time for input transfers")
            raise Disconnected("rotate before deadline")
        self.first_issue = False
        if steps > self.remaining:
            raise ValueError("update budget exhausted")
        self.remaining -= steps
        self.sample = None
        self.issued = monotonic()
        self.log("issued", steps=steps, prior_steps=completed, remaining_budget=self.remaining)

    def saved(self, completed: int, steps: int, sha: str, training_s: float) -> None:
        wall = monotonic() - self.issued
        self.log(
            "checkpoint",
            completed=completed,
            sha256=sha,
            steps=steps,
            training_s=training_s,
            wall_s=wall,
            updates_per_s=steps / wall,
            gpu=self.sample,
        )
