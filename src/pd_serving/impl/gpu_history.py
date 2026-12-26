"""D 显存历史的页表与 LRU 管理；不保存 CPU KV，也不重建缺失历史。

这里只管理元数据。真实张量仍在 vLLM GPU cache 中；淘汰后的请求 ID
交给 connector.get_finished，由 vLLM scheduler 安全释放对应页。
"""

from collections import Counter, OrderedDict
from threading import Lock

from .kv_transport import token_digest


class GPUHistoryIndex:
    """按会话淘汰，保留各历史版本；所有 TP rank 执行相同操作。"""

    def __init__(self, max_blocks):
        if type(max_blocks) is not int or max_blocks <= 0:
            raise ValueError("D 历史缓存需要正的 GPU 页预算")
        self.max_blocks = max_blocks
        self.sessions = OrderedDict()
        self.released = set()
        self._pins = Counter()
        self._retired = set()
        # Only unpin runs outside the worker RPC/model execution thread.
        self._lock = Lock()

    def pin(self, session, next_turn, desc):
        with self._lock:
            row = self.lookup(session, next_turn, desc)
            self._pins[row["id"]] += 1
            return row

    def unpin(self, row):
        key = row["id"]
        with self._lock:
            if not self._pins[key]:
                raise RuntimeError("历史页引用已释放")
            self._pins[key] -= 1
            if not self._pins[key]:
                del self._pins[key]
                if key in self._retired:
                    self._retired.remove(key)
                    self.released.add(key)

    def _retire(self, row):
        key = row["id"]
        (self._retired if self._pins[key] else self.released).add(key)

    def clear(self):
        with self._lock:
            if self._pins:
                raise RuntimeError("历史导出尚未排空")
            for rows in self.sessions.values():
                self.released.update(row["id"] for row in rows.values())
            self.sessions.clear()

    @property
    def used_blocks(self):
        """缓存持有的页数，不包括活动 decode 的页。"""
        return sum(len(row["blocks"]) for rows in self.sessions.values()
                   for row in rows.values())

    def retain(self, row):
        """持有已完成请求的页；超预算时按会话 LRU 回收。"""
        with self._lock:
            self._retain(row)

    def _retain(self, row):
        session, turn = row["session_id"], row["turn_index"]
        rows = self.sessions.setdefault(session, {})
        previous = rows.get(turn)
        if previous:
            self._retire(previous)
        rows[turn] = row
        self.sessions.move_to_end(session)
        while self.used_blocks > self.max_blocks:
            _, victims = self.sessions.popitem(last=False)
            for item in victims.values():
                self._retire(item)

    def describe(self, session):
        """查询可用版本和实际计算的 token 前缀；成功查询算一次访问。"""
        rows = self.sessions.get(session)
        if not rows:
            raise KeyError("D 历史缓存缺失或已被 LRU 淘汰")
        self.sessions.move_to_end(session)
        return [{"turn_index": row["turn_index"],
                 "computed_tokens": row["computed_tokens"],
                 "token_ids": row["token_ids"]}
                for row in sorted(rows.values(), key=lambda x: x["turn_index"])]

    def lookup(self, session, next_turn, desc):
        """仅返回会话、历史版本和精确 token 前缀均匹配的 GPU 页表。"""
        rows = self.sessions.get(session)
        if not rows:
            raise KeyError("D 历史缓存缺失或已被 LRU 淘汰；禁止重算历史")
        n = desc["token_count"]
        matches = [row for row in rows.values()
                   if row["turn_index"] == next_turn - 1
                   and 0 < n <= row["computed_tokens"]
                   and token_digest(row["token_ids"][:n]) == desc["token_digest"]]
        if not matches:
            raise ValueError("D 会话存在，但历史版本/token 前缀不匹配或 H 超过已有 KV 长度")
        self.sessions.move_to_end(session)
        return max(matches, key=lambda row: row["turn_index"])

    def drain_released(self):
        """只上报一次淘汰结果；页实际释放由 vLLM 完成。"""
        with self._lock:
            released, self.released = self.released, set()
        return released
