import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from pd_serving.impl.transfer_pool import Channels, stream_count


class ChannelTests(unittest.TestCase):
    def test_independent_channels(self):
        channels = Channels([1, 2], 2)
        release = Event()
        entered = Event()

        def task(slow, submitted_ns):
            with channels.lease() as (stream, count):
                if slow:
                    entered.set()
                    release.wait(2)
                    raise RuntimeError("failed")
                return count

        with ThreadPoolExecutor(2) as pool:
            slow = channels.submit(pool, task, True)
            self.assertTrue(entered.wait(1))
            fast = channels.submit(pool, task, False)
            self.assertEqual(fast.result(1), 2)
            release.set()
            with self.assertRaises(RuntimeError):
                slow.result()
            self.assertEqual(channels.submit(pool, task, False).result(), 1)
        self.assertEqual(channels.active, 0)

    def test_staging_limit(self):
        with self.assertRaises(ValueError):
            stream_count(
                dict(
                    rx=2,
                    max_pending_transfers=4,
                    max_gpu_buffer_bytes=3,
                    max_pinned_memory_bytes=10,
                    max_inflight_kv_bytes=10,
                ),
                "rx",
                2,
                2,
            )
