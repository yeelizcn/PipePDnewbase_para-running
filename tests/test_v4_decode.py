import asyncio
from types import SimpleNamespace
import unittest

from pd_serving.impl.vllm_d_endpoint import VLLMDClusterEndpoint


class DecodeTest(unittest.IsolatedAsyncioTestCase):
    async def test_continuous(self):
        cfg = SimpleNamespace(
            limits=dict(decode_slots=4),
            data={"d_endpoints": [{"url": "http://unused"}]},
            store=lambda: None,
        )
        cluster = VLLMDClusterEndpoint(cfg)
        lengths = dict(zip("ABCDEF", [2, 4, 6, 8, 4, 4]))
        active = {}
        joined = {}
        step = 0

        async def run(name):
            async with cluster._admit(cluster.replicas[0], name):
                joined[name] = step
                active[name] = asyncio.Queue()
                output = []
                for _ in range(lengths[name]):
                    output.append(await active[name].get())
                del active[name]
                return len(output)

        tasks = [asyncio.create_task(run(name)) for name in lengths]
        for step in range(9):
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            self.assertLessEqual(len(active), 4)
            for q in active.values():
                q.put_nowait(step)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
        self.assertEqual(await asyncio.wait_for(asyncio.gather(*tasks), 1), list(lengths.values()))
        self.assertLess(joined["E"], 3)
        self.assertLess(joined["F"], 5)
