"""Exercise the negotiated extension methods as JSON-RPC over the packaged stdio entry point."""

import base64
import hashlib
import importlib.util
import json
import select
import subprocess
import sys
import time
import unittest
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import polars as pl

from examples.synthetic_cycling import write_synthetic_dataset

PREFIX = "io.modelcontextprotocol/"
FILES, TASKS, SKILLS = (PREFIX + name for name in ("files", "tasks", "skills"))
CAPS = {"extensions": {FILES: {}, TASKS: {}, SKILLS: {}}, "elicitation": {"form": {}}}


@contextmanager
def server(root: Path) -> Iterator[Callable[..., dict]]:
    with subprocess.Popen(
        [
            sys.executable,
            "-m",
            "battery.tools.mcp_server",
            str(root / "catalog"),
            "--prototype-state",
            str(root / "private"),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        sequence = 0

        def request(method: str, params: dict | None = None, *, caps: dict | None = None) -> dict:
            nonlocal sequence
            sequence += 1
            meta = {
                PREFIX + "protocolVersion": "2026-07-28",
                PREFIX + "clientInfo": {"name": "battery-test", "version": "1"},
                PREFIX + "clientCapabilities": CAPS if caps is None else caps,
            }
            message = {
                "jsonrpc": "2.0",
                "id": sequence,
                "method": method,
                "params": {**(params or {}), "_meta": meta},
            }
            process.stdin.write(json.dumps(message) + "\n")
            process.stdin.flush()
            if not select.select([process.stdout], [], [], 10)[0]:
                raise TimeoutError(method)
            reply = json.loads(process.stdout.readline())
            assert reply["id"] == sequence
            return reply

        try:
            yield request
        finally:
            process.stdin.close()
            process.wait(timeout=10)


@unittest.skipUnless(importlib.util.find_spec("mcp"), "MCP extra required")
class PrototypeTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        write_synthetic_dataset(self.root / "catalog")

    def test_discovery_skill_task_and_restart(self) -> None:
        with server(self.root) as rpc:
            discovery = rpc("server/discover")["result"]
            self.assertIn("2026-07-28", discovery["supportedVersions"])
            self.assertEqual(set(discovery["capabilities"]["extensions"]), {SKILLS, TASKS, FILES})
            (entry,) = rpc("skills/list")["result"]["skills"]
            self.assertEqual(rpc("skills/get", {"uri": entry["uri"]})["result"]["skill"], entry)
            for item in entry["resources"]:
                (resource,) = rpc("resources/read", {"uri": item["uri"]})["result"]["contents"]
                data = resource["text"].encode()
                self.assertEqual(item["size"], len(data))
                self.assertEqual(item["digest"], "sha256:" + hashlib.sha256(data).hexdigest())
            call = {"name": "analyze_dcr", "arguments": {}}
            immediate = rpc("tools/call", call, caps={})["result"]["structuredContent"]
            task = rpc("tools/call", call)["result"]
            self.assertEqual(task["resultType"], "task")
            key = {"taskId": task["taskId"]}
            self.assertEqual(rpc("tasks/get", key, caps={})["error"]["code"], -32021)
            for _ in range(30):
                state = rpc("tasks/get", key)["result"]
                if state["status"] != "working":
                    break
                time.sleep(state["pollIntervalMs"] / 1000)
            self.assertEqual(state["status"], "completed")
            self.assertEqual(
                state["result"]["structuredContent"]["summaries"], immediate["summaries"]
            )
            self.assertEqual(rpc("tasks/cancel", key)["result"]["resultType"], "complete")
            self.assertEqual(
                rpc("tasks/update", {**key, "inputResponses": {}})["result"]["resultType"],
                "complete",
            )
        with server(self.root) as rpc:
            self.assertEqual(rpc("tasks/get", key)["result"]["status"], "completed")
            self.assertEqual(rpc("tasks/get", {"taskId": "absent"})["error"]["code"], -32602)

    def test_saved_request_replays_through_the_selected_tool(self) -> None:
        def saved_call(source: str, tool: str = "analyze_dcr") -> dict:
            data = source.encode()
            return {
                "name": tool,
                "arguments": {
                    "request_file": {
                        "id": "saved",
                        "mimeType": "application/yaml",
                        "size": len(data),
                        "data": base64.b64encode(data).decode(),
                    }
                },
            }

        with server(self.root) as rpc:
            tools = {t["name"]: t for t in rpc("tools/list")["result"]["tools"]}
            file_schema = tools["prepare_dataset"]["inputSchema"]["properties"]["request_file"]
            self.assertIn(".yaml", file_schema["x-mcp-file"]["accept"])
            ordinary = rpc("tools/list", caps={})["result"]["tools"]
            self.assertTrue(
                all("request_file" not in t["inputSchema"]["properties"] for t in ordinary)
            )
            template = rpc("resources/read", {"uri": "skill://battery-dcr/request.yaml"})["result"][
                "contents"
            ][0]["text"]
            direct = {
                "name": "analyze_dcr",
                "arguments": {
                    "selection": {"cell_ids": ["synthetic-cell"]},
                    "method": {"measurement_times_s": [0.1, 1.0, 10.0]},
                    "group_by": ["cycle"],
                },
            }
            expected = rpc("tools/call", direct, caps={})["result"]["structuredContent"]
            self.assertTrue(expected["summaries"])
            replay = rpc("tools/call", saved_call(template), caps={})["result"]["structuredContent"]
            self.assertEqual(replay["summaries"], expected["summaries"])
            self.assertEqual(
                replay["provenance"]["resolved_config_sha256"],
                expected["provenance"]["resolved_config_sha256"],
            )
            task = rpc("tools/call", saved_call(template))["result"]
            self.assertEqual(task["resultType"], "task")
            for _ in range(30):
                state = rpc("tasks/get", {"taskId": task["taskId"]})["result"]
                if state["status"] != "working":
                    break
                time.sleep(state["pollIntervalMs"] / 1000)
            self.assertEqual(
                state["result"]["structuredContent"]["summaries"], expected["summaries"]
            )
            prepare = saved_call(
                "tool: prepare_dataset\narguments: {dataset_id: synthetic-pulse, revision: 1}",
                "prepare_dataset",
            )
            self.assertEqual(
                rpc("tools/call", prepare)["result"]["structuredContent"]["status"], "ready"
            )
            for source in (
                "tool: list_datasets\narguments: {}",
                "tool: analyze_dcr\narguments: {bad_key: 2}",
                "tool: analyze_dcr\narguments: {}\narguments: {}",
                "tool: analyze_dcr\narguments: {}\n---\n{}",
                "[]",
                "tool: analyze_dcr\narguments: {selection: &selection {}}",
                "tool: analyze_dcr\narguments: {include_diagnostics: !!bool true}",
            ):
                with self.subTest(source=source):
                    self.assertTrue(
                        rpc("tools/call", saved_call(source), caps={})["result"]["isError"]
                    )
            mixed = saved_call(template)
            mixed["arguments"]["group_by"] = ["cell"]
            self.assertTrue(rpc("tools/call", mixed)["result"]["isError"])

    def test_upload_and_elicitation(self) -> None:
        payload = pl.read_parquet(self.root / "catalog/cycling.parquet").write_csv().encode()
        file = {
            "id": "trace",
            "name": "../../ignored.csv",
            "mimeType": "text/csv",
            "size": len(payload),
            "digest": {
                "algorithm": "sha-256",
                "value": base64.urlsafe_b64encode(hashlib.sha256(payload).digest())
                .decode()
                .rstrip("="),
            },
            "data": base64.b64encode(payload).decode(),
        }
        call = {"name": "analyze_uploaded_dcr", "arguments": {"origin": "simulated", "file": file}}
        with server(self.root) as rpc:
            plain = rpc("tools/list", caps={})["result"]["tools"]
            self.assertNotIn(call["name"], [tool["name"] for tool in plain])
            tools = rpc("tools/list")["result"]["tools"]
            upload = next(tool for tool in tools if tool["name"] == call["name"])
            self.assertIn("x-mcp-file", upload["inputSchema"]["properties"]["file"])
            caps = {"elicitation": {"form": {}}}
            challenge = rpc("tools/call", call, caps=caps)["result"]
            self.assertEqual(challenge["inputRequests"]["sign"]["method"], "elicitation/create")
            retry = {**call, "requestState": challenge["requestState"]}
            for action in ("cancel", "decline", "accept"):
                answer = {"action": action, "content": {"chargingPositive": False}}
                result = rpc(
                    "tools/call", {**retry, "inputResponses": {"sign": answer}}, caps=caps
                )["result"]
                self.assertTrue(result["isError"])
            answer = {"sign": {"action": "accept", "content": {"chargingPositive": True}}}
            result = rpc("tools/call", {**retry, "inputResponses": answer}, caps=caps)["result"][
                "structuredContent"
            ]
            self.assertEqual(result["status"], "success")
            baseline = rpc("tools/call", {"name": "analyze_dcr", "arguments": {}}, caps={})[
                "result"
            ]
            self.assertEqual(result["summaries"], baseline["structuredContent"]["summaries"])
            self.assertIn(
                hashlib.sha256(payload).hexdigest(),
                result["provenance"]["input_datasets"][0]["dataset_id"],
            )
            changed = {
                **retry,
                "arguments": {**call["arguments"], "origin": "experimental"},
                "inputResponses": answer,
            }
            self.assertIn("error", rpc("tools/call", changed, caps=caps))
            for bad in (
                {"size": len(payload) + 1},
                {"data": "!!!"},
                {"size": 999999},
                {"digest": {**file["digest"], "value": "A" * 43}},
            ):
                result = rpc(
                    "tools/call",
                    {**call, "arguments": {**call["arguments"], "file": {**file, **bad}}},
                )["result"]
                self.assertTrue(result["isError"])

    def test_queued_cancellation_never_runs_work(self) -> None:
        from battery.tools.mcp_server.jobs import Jobs

        jobs = Jobs(self.root / "queue")
        release, executed = Event(), Event()

        def hold_worker() -> dict:
            release.wait(timeout=5)
            return {}

        def queued() -> dict:
            executed.set()
            return {}

        try:
            jobs.start(hold_worker)
            task = jobs.start(queued)
            jobs.cancel(task["taskId"])
        finally:
            release.set()
            jobs.close()
        self.assertEqual(jobs.get(task["taskId"])["status"], "cancelled")
        self.assertFalse(executed.is_set())
