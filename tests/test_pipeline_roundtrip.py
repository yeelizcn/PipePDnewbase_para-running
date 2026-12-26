"""Real control adapters + HTTP store, with a deterministic CPU model substitute.

This verifies multi-turn data/control flow, not CUDA/vLLM model execution.
"""

import asyncio
from dataclasses import replace
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest

from pd_serving.impl.history_exports import HistoryExports
from pd_serving.impl.gpu_history import GPUHistoryIndex
from pd_serving.impl.kv_transport import (KVHTTPClient, KVHTTPServer, object_key,
                                         ready_key)
from pd_serving.impl.vllm_d_endpoint import VLLMDClusterEndpoint
from pd_serving.impl.vllm_p_worker import VLLMPClusterWorker, VLLMPWorkerConfig
from pd_serving.impl.vllm_service import RemoteKVConnector
from pd_serving.interfaces import execute_pd_flow
from pd_serving.runtime.layer_planner import LayerGroup, TaskLayerPlan
from pd_serving.scheduler import Request, RequestKind


def reference(tokens, layer):
    """Causal, token-sensitive stand-in for one layer's KV values."""
    total, values = 0, []
    for token in tokens:
        total += token
        values.append([total * (layer + 1) + token, total - token * (layer + 1)])
    return values


class _Model:
    def __init__(self, role, store, events, consumed):
        self.role, self.store, self.events, self.consumed = role, store, events, consumed
        self.history = GPUHistoryIndex(128)
        self.exports = HistoryExports(self.history, 5)

    def event(self, name, desc, group=None):
        self.events.append({"event": name, "role": self.role,
                            "namespace": desc["namespace"], "group": group,
                            "ranges": desc["ranges"], "time": time.monotonic()})

    def ack(self, desc, group):
        return self.consumed.setdefault((desc["namespace"], group), threading.Event())

    def publish(self, desc, group, cache):
        start, end = desc["ranges"][group]
        payload = {str(layer): cache[layer][desc["token_start"]:desc["token_count"]]
                   for layer in range(start, end)}
        self.store.put(object_key(desc, 0, group), json.dumps(payload).encode())
        self.event("published", desc, group)
        # Force consumption before producer completion; a full-ready barrier
        # would deadlock here and fail the test instead of passing by chance.
        if group == 0 and not self.ack(desc, group).wait(4):
            raise TimeoutError("consumer did not start before producer finished")

    def consume(self, desc, group):
        payload = json.loads(self.store.wait_get(object_key(desc, 0, group)))
        self.event("consumed", desc, group)
        self.ack(desc, group).set()
        return payload

    def history_rpc(self, operation, body):
        if operation == "describe":
            return self.history.describe(body["session_id"])
        if operation in {"export_status", "export_cancel", "export_release"}:
            return [self.exports.control(operation, body["handle"])]
        if operation == "export_submit":
            desc = body["descriptor"]

            def send(row, job):
                for group, size in enumerate(desc["group_bytes"]):
                    job.check()
                    read = time.monotonic_ns()
                    self.publish(desc, group, row["cache"])
                    job.published(group, read, size)
                self.store.put_json(ready_key(desc, 0), desc)
                self.event("producer_finished", desc)

            return self.exports.submit(body["session_id"], body["turn_index"], desc, send)
        if operation != "export":
            raise ValueError(operation)
        desc = body["descriptor"]
        row = self.history.lookup(body["session_id"], body["turn_index"], desc)
        for group in range(len(desc["ranges"])):
            self.publish(desc, group, row["cache"])
        self.store.put_json(ready_key(desc, 0), desc)
        self.event("producer_finished", desc)
        return desc

    def generate(self, body):
        tokens = body["prompt"]
        params = body["kv_transfer_params"]
        source, target = params["load"], params["save"]
        reused = min(source["token_count"], len(tokens) - 1) // 4 * 4 if source else 0
        loaded, cache = {}, {}
        for layer in range(4):
            if source and reused:
                group = next(i for i, (start, end) in enumerate(source["ranges"])
                             if start <= layer < end)
                if group not in loaded:
                    loaded[group] = self.consume(source, group)
                offset = source["token_start"]
                if offset:
                    identity = source["history_identity"]
                    row = self.history.lookup(identity["session_id"], identity["turn_index"],
                        {"token_count": offset, "token_digest": source["history_digest"]})
                    prefix = row["cache"][layer][:offset]
                else:
                    prefix = []
                received = loaded[group][str(layer)]
                if len(received) != source["token_count"] - offset:
                    raise ValueError("wire payload is not incremental")
                combined = prefix + received
                if combined[:reused] != reference(tokens[:reused], layer):
                    raise ValueError("transferred KV values do not match exact token prefix")
            cache[layer] = reference(tokens, layer)
            if target:
                for group, (_, end) in enumerate(target["ranges"]):
                    if end == layer + 1:
                        self.publish(target, group, cache)
        if target:
            self.store.put_json(ready_key(target, 0), target)
            self.event("producer_finished", target)
        answer = sum(pair[0] for pair in cache[3]) % 101
        if self.role == "d":
            identity = params["retain_history"]
            full_tokens = tokens + [answer, answer + 1]
            computed = len(full_tokens) - 1
            self.history.retain({"id": str(identity), **identity,
                                 "blocks": list(range((computed + 3) // 4)),
                                 "computed_tokens": computed, "token_ids": full_tokens,
                                 "cache": {layer: reference(full_tokens[:computed], layer)
                                           for layer in range(4)}})
        return str(answer)


class _ModelHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.startswith("/v1/pd/history/"):
                value = {"result": self.server.model.history_rpc(self.path.rsplit("/", 1)[1], body)}
            elif self.path == "/v1/completions":
                value = {"choices": [{"text": self.server.model.generate(body)}]}
            else:
                raise ValueError(self.path)
            self.send_response(200)
        except Exception as exc:
            value = {"error": type(exc).__name__ + ": " + str(exc)}
            self.send_response(409)
        data = json.dumps(value).encode()
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class RoundTripTests(unittest.TestCase):
    def test_three_turns_real_adapters_http_groups_and_history(self):
        self.run_roundtrip(paper_groups=False)

    def test_three_turns_paper_generated_groups_and_incremental_kv(self):
        self.run_roundtrip(paper_groups=True)

    def test_three_turns_async_export(self):
        self.run_roundtrip(paper_groups=True, mode="async")

    def run_roundtrip(self, *, paper_groups, mode="locked"):
        with TemporaryDirectory() as directory:
            events, consumed = [], {}
            store_server = KVHTTPServer(("127.0.0.1", 0), Path(directory), "test-secret")
            store = KVHTTPClient(f"http://127.0.0.1:{store_server.server_port}", "test-secret", 5)
            p_server = ThreadingHTTPServer(("127.0.0.1", 0), _ModelHandler)
            d_server = ThreadingHTTPServer(("127.0.0.1", 0), _ModelHandler)
            p_server.model = _Model("p", store, events, consumed)
            d_server.model = _Model("d", store, events, consumed)
            servers = [store_server, p_server, d_server]
            threads = [threading.Thread(target=server.serve_forever, daemon=True) for server in servers]
            for thread in threads:
                thread.start()
            config = SimpleNamespace(
                data={"history_export_mode": mode, "d_endpoints": [{"url": f"http://127.0.0.1:{d_server.server_port}"}]},
                fingerprint="cpu-test-model", tp=1, timeout=6, max_output_tokens=2,
                experiment_id="closed-loop-test", served_model="cpu-model",
                token=lambda: "test-secret", store=lambda: store)
            p = VLLMPClusterWorker(VLLMPWorkerConfig(f"http://127.0.0.1:{p_server.server_port}", (0,)), config)
            d = VLLMDClusterEndpoint(config)
            connector = RemoteKVConnector(config)

            def request(turn, tokens, history):
                rid = f"session-turn-{turn}"
                p_groups = tuple(LayerGroup(a, b, 64, .001) for a, b in [(0, 1), (1, 3), (3, 4)])
                d_groups = tuple(LayerGroup(a, b, 64, .001) for a, b in [(0, 2), (2, 4)]) if history else ()
                plan = TaskLayerPlan(rid, p_groups, d_groups, .01, .02)
                if paper_groups:
                    from pd_serving.impl.prefill_pipeline import plan_prefill_pipeline
                    from pd_serving.impl.reprefill_pipeline import plan_reprefill_pipeline
                    options = dict(request_id=rid, compute_seconds=(1,) * 4,
                                   output_bytes=[(len(tokens) - history) * 16] * 4,
                                   bandwidth_bytes_per_second=1000, launch_seconds=2,
                                   kv_ready_seconds=.25)
                    plan = (plan_reprefill_pipeline(**options, history_bytes=[history * 16] * 4)
                            if history else plan_prefill_pipeline(**options))
                    self.assertTrue(plan.p_to_d)
                    if not history:
                        self.assertEqual([(g.start, g.end) for g in plan.p_to_d], [(0, 4)])
                    self.assertEqual(len(plan.d_to_p), 4 if history else 0)
                return Request(rid, RequestKind.REPREFILL if history else RequestKind.PREFILL,
                               len(tokens) - history, history, token_ids=tuple(tokens),
                               session_id="session", turn_index=turn, layer_plan=plan)

            async def run():
                tokens, history = list(range(1, 16)), 0
                for turn in range(3):
                    req = request(turn, tokens, history)
                    output = await asyncio.wait_for(execute_pd_flow(req, p, d, connector), 12)
                    expected = str(sum(pair[0] for pair in reference(tokens, 3)) % 101)
                    self.assertEqual(output.decoded_text, expected)
                    self.assertIsNone(output.decode_task)
                    versions = await d.describe_history(req)
                    row = max(versions, key=lambda item: item["turn_index"])
                    self.assertEqual(row["turn_index"], turn)
                    history = row["computed_tokens"] // 4 * 4
                    tokens = row["token_ids"][:history] + [41 + turn, 51 + turn, 61 + turn, 71 + turn, 81 + turn]
                    self.assertEqual(list(Path(directory).iterdir()), [])
                    self.assertEqual(d.history_provider.exported, {})
                    self.assertEqual(d_server.model.exports.jobs, {})

                # Missing history and a wrong prefix must fail, never be rebuilt.
                bad = request(3, [999] + tokens[1:], history)
                with self.assertRaisesRegex(RuntimeError, "409"):
                    await asyncio.wait_for(execute_pd_flow(bad, p, d, connector), 12)
                self.assertEqual(list(Path(directory).iterdir()), [])
                missing = request(3, tokens, history)
                with self.assertRaisesRegex(RuntimeError, "409"):
                    await asyncio.wait_for(execute_pd_flow(replace(missing, session_id="absent"), p, d, connector), 12)
                self.assertEqual(list(Path(directory).iterdir()), [])

            try:
                asyncio.run(run())
                namespaces = {entry["namespace"] for entry in events}
                self.assertEqual(len(namespaces), 5)  # P→D ×3 and D→P ×2
                for namespace in namespaces:
                    rows = [entry for entry in events if entry["namespace"] == namespace]
                    first = next(entry for entry in rows if entry["event"] == "consumed" and entry["group"] == 0)
                    finished = next(entry for entry in rows if entry["event"] == "producer_finished")
                    self.assertLess(rows.index(first), rows.index(finished))
                    self.assertEqual(len([entry for entry in rows if entry["event"] == "consumed"]),
                                     len(finished["ranges"]))
                self.assertEqual(len(d_server.model.history.describe("session")), 3)
            finally:
                d_server.model.exports.shutdown()
                p_server.model.exports.shutdown()
                for server in servers:
                    server.shutdown()
                    server.server_close()
                for thread in threads:
                    thread.join()
