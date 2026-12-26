import unittest
from types import SimpleNamespace

from pd_serving.impl.kv_write_hook import install_kv_write_hook
from pd_serving.impl.kv_transport import descriptor
from pd_serving.runtime.layer_planner import group_task_layers


class KVWriteHookTests(unittest.TestCase):
    def backend(self, events):
        backend = SimpleNamespace()
        class Impl:
            def forward(self, layer, fail=False):
                backend.reshape_and_cache_flash()
                if fail:
                    raise ValueError("attention failure")
                events.append("attention")
                return 42
        backend.FlashAttentionImpl = Impl
        backend.reshape_and_cache_flash = lambda: events.append("paged_write_enqueued")
        return backend

    def test_notification_precedes_attention_and_context_is_cleared(self):
        events = []
        backend = self.backend(events)
        install_kv_write_hook(backend, lambda name: events.append("ready:" + name))
        layer = SimpleNamespace(layer_name="layers.0.attn")
        self.assertEqual(backend.FlashAttentionImpl().forward(layer), 42)
        self.assertEqual(events, ["paged_write_enqueued", "ready:layers.0.attn", "attention"])
        with self.assertRaises(ValueError):
            backend.FlashAttentionImpl().forward(layer, fail=True)
        events.clear()
        backend.reshape_and_cache_flash()
        self.assertEqual(events, ["paged_write_enqueued"])
        with self.assertRaises(RuntimeError):
            install_kv_write_hook(backend, lambda _: None)

    def test_failed_cache_write_never_publishes_ready(self):
        backend = self.backend([])
        def failed():
            raise RuntimeError("cache write failed")
        backend.reshape_and_cache_flash = failed
        notifications = []
        install_kv_write_hook(backend, notifications.append)
        with self.assertRaises(RuntimeError):
            backend.FlashAttentionImpl().forward(SimpleNamespace(layer_name="layer"))
        self.assertEqual(notifications, [])

    def test_incremental_descriptor_and_group_bytes(self):
        desc = descriptor("a" * 32, list(range(20)), [(0, 2)], "test", 1,
                          token_start=16, history_identity={"session_id": "s", "turn_index": 1})
        self.assertEqual(desc["token_count"] - desc["token_start"], 4)
        with self.assertRaises(ValueError):
            descriptor("a" * 32, list(range(20)), [(0, 2)], "test", 1, token_start=16)
        plan = group_task_layers("r", new_tokens=4, history_tokens=16,
            d_model=2, d_ff=4, num_layers=2, projection_coeff=.01, linear_coeff=.1,
            attention_coeff=.001, history_coeff=.02, num_kv_heads=1, head_dim=2,
            bytes_per_element=2, tensor_parallel_size=1,
            bandwidth_bytes_per_second=1000, launch_seconds=.001)
        self.assertEqual(sum(g.byte_size for g in plan.p_to_d), 4 * 2 * 2 * 2 * 2)
        self.assertEqual(sum(g.byte_size for g in plan.d_to_p), 16 * 2 * 2 * 2 * 2)

    def test_kappa_fit_rejects_old_hook_and_subtracts_external_wait(self):
        import json
        import tempfile
        from pathlib import Path
        from fit_kappa import collect
        base = {"record_type": "compute_interval", "scope": "layer",
                "actual_L": 16, "actual_H": 32, "warmup": False,
                "kv_ready_seconds": .3, "kv_ready_excluding_external_wait_seconds": .1,
                "timing_schema": 3,
                "kv_ready_path_schema": "layer_entry_to_paged_kv_write_event_v3"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "timings.jsonl"
            rows = [base, {**base, "timing_schema": 2},
                    {**base, "kv_ready_path_schema": "wait_for_layer_load_to_save_kv_layer"},
                    {**base, "warmup": True}]
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            self.assertEqual(dict(collect(str(path))), {(16, 32): [.1]})
