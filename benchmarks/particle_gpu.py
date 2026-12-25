"""Optional device-wide sampling around one existing Colab worker invocation."""

import inspect
import json
from pathlib import Path

PREFIX = "PARTICLE_GPU="


def _monitor(source: bytes, marker: str) -> None:
    """Standalone wrapper copied into the exec script. Do not depend on host modules."""
    import json
    import os
    import subprocess
    import threading

    readings: list[tuple[int, int, int]] = []
    stop = threading.Event()

    def poll() -> None:
        while not stop.is_set():
            try:
                # A single-GPU runtime is expected. Never pool unrelated devices,
                # forward worker secrets or relay arbitrary tool output. Colab
                # needs its library search path to load libnvidia-ml.so.
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    env={
                        key: os.environ[key]
                        for key in ("PATH", "LD_LIBRARY_PATH")
                        if key in os.environ
                    },
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                    check=True,
                )
                gpu, used, total = map(int, result.stdout.strip().split(b","))
                if not (0 <= gpu <= 100 and 0 <= used <= total and 0 < total <= 1_048_576):
                    return
                if readings and total != readings[0][2]:
                    return
                readings.append((gpu, used, total))
            except (OSError, ValueError, subprocess.SubprocessError):
                return
            stop.wait(1)

    thread = threading.Thread(target=poll, daemon=True)
    try:
        thread.start()
    except RuntimeError:
        pass  # Exhausted thread resources should not prevent the scheduled fit.
    try:
        # Preserve the worker's normal entry point without editing its source,
        # adding imports to its globals, or moving it into a separate process.
        name = "particle_colab_fit.py"
        exec(compile(source, name, "exec"), {"__name__": "__main__", "__file__": name})
    finally:
        stop.set()
        if thread.is_alive():
            thread.join(timeout=3)
        rows = readings.copy()
        if rows:
            utilization, memory, total = zip(*rows, strict=True)
            sample = {
                "status": "ok",
                "samples": len(rows),
                "mean_gpu_pct": round(sum(utilization) / len(rows), 2),
                "peak_gpu_pct": max(utilization),
                "peak_used_mib": max(memory),
                "total_mib": total[0],
            }
        else:
            sample = {"status": "unavailable", "samples": 0}
        print(marker + json.dumps(sample, allow_nan=False), flush=True)


def build_script(worker: Path, destination: Path) -> None:
    """Wrap trusted local source for colab exec -f. The training bundle is unchanged."""
    source = worker.read_bytes()
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(inspect.getsource(_monitor))
        stream.write(f"\n_monitor({source!r}, {PREFIX!r})\n")


def parse_sample(output: str) -> dict | None:
    """Accept only a single bounded telemetry record, never arbitrary CLI output."""
    markers = [line[len(PREFIX) :] for line in output.splitlines() if line.startswith(PREFIX)]
    if len(markers) != 1 or len(markers[0]) > 512:
        return None
    try:
        data = json.loads(markers[0])
    except ValueError:
        return None
    if not isinstance(data, dict) or type(data.get("samples")) is not int:
        return None
    if data == {"status": "unavailable", "samples": 0}:
        return data
    integer_keys = ("peak_gpu_pct", "peak_used_mib", "total_mib")
    if (
        set(data) != {"status", "samples", "mean_gpu_pct", *integer_keys}
        or data["status"] != "ok"
        or not 1 <= data["samples"] <= 3600
        or any(type(data[k]) is not int for k in integer_keys)
        or type(data["mean_gpu_pct"]) not in (int, float)
        or not 0 <= data["mean_gpu_pct"] <= data["peak_gpu_pct"] <= 100
        or not 0 <= data["peak_used_mib"] <= data["total_mib"] <= 1_048_576
        or data["total_mib"] == 0
    ):
        return None
    return data
