"""Single-owner, local stdio task journal with bounded background execution."""

import fcntl
import json
import sqlite3
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4


def now() -> str:
    return datetime.now(UTC).isoformat()


class Jobs:
    def __init__(self, root: Path) -> None:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if root.stat().st_mode & 0o077:
            raise ValueError("prototype state directory must be private (mode 0700)")
        self.lock = (root / "owner.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.path = root / "tasks.sqlite3"
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending: dict[str, Future] = {}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS jobs
                (id TEXT PRIMARY KEY, created TEXT, updated TEXT, status TEXT, body TEXT)""")
            db.execute(
                "UPDATE jobs SET status='failed', updated=?, body=? WHERE status='working'",
                (
                    now(),
                    json.dumps({"code": -32603, "message": "Server restarted during execution"}),
                ),
            )

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        self.lock.close()

    def start(self, run: Callable[[], dict]) -> dict:
        self.pending = {key: job for key, job in self.pending.items() if not job.done()}
        if len(self.pending) >= 8:
            raise ValueError("DCR task queue is full")
        task_id, created = uuid4().hex, now()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "DELETE FROM jobs WHERE created < ? AND status != 'working'",
                ((datetime.now(UTC) - timedelta(hours=1)).isoformat(),),
            )
            db.execute(
                "INSERT INTO jobs VALUES (?,?,?,'working',NULL)", (task_id, created, created)
            )
        initial = self.get(task_id)
        self.pending[task_id] = self.pool.submit(self._run, task_id, run)
        return {**initial, "resultType": "task"}

    def _run(self, task_id: str, run: Callable[[], dict]) -> None:
        try:
            payload = json.dumps(run(), allow_nan=False)
            status = "completed"
        except Exception:
            status = "failed"
            payload = json.dumps({"code": -32603, "message": "Internal DCR execution error"})
        self._finish(task_id, status, payload)

    def _finish(self, task_id: str, status: str, payload: str | None) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "UPDATE jobs SET status=?, updated=?, body=? WHERE id=? AND status='working'",
                (status, now(), payload, task_id),
            )

    def cancel(self, task_id: str) -> None:
        self.get(task_id)
        job = self.pending.get(task_id)
        if job and job.cancel():
            self._finish(task_id, "cancelled", None)

    def get(self, task_id: str) -> dict:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT created,updated,status,body FROM jobs WHERE id=?", (task_id,)
            ).fetchone()
        if row is None:
            raise KeyError(task_id)
        created, updated, status, body = row
        result = {
            "taskId": task_id,
            "resultType": "complete",
            "createdAt": created,
            "lastUpdatedAt": updated,
            "ttlMs": 3600000,
            "pollIntervalMs": 250,
            "status": status,
        }
        if body is not None:
            result["result" if status == "completed" else "error"] = json.loads(body)
        return result
