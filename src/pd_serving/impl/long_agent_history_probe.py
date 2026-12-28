"""One bounded G2 history-delivery probe, owned by the replay event loop."""

import asyncio
from time import monotonic_ns


class HistoryWaitProbe:
    """Only a fresh, synchronized layer on an already live peer can release P."""

    def __init__(self, trace, layers, *, timeout_s=5.0):
        self.trace = trace
        self.layers = layers
        self.timeout_s = timeout_s
        self.live = {}
        self.attempted = False
        self.completed = False
        self.pending = None

    def begin(self, forward, stream):
        member, = forward.members
        self.live[forward.forward_id] = forward.replica, stream, member.request.request_id

    def issuing(self, forward, layer):
        # Once the last layer has been issued this forward cannot supply a
        # *new* layer for another window, even if its send/fence is pending.
        if layer == self.layers - 1:
            del self.live[forward.forward_id]
        return monotonic_ns()

    async def delay_delivery(self, forward, layer):
        if self.attempted:
            return
        p, stream, rid = self.live[forward.forward_id]
        peers = {fid: s for fid, (replica, s, request) in self.live.items()
                 if replica == p and s != stream and request != rid and fid != forward.forward_id}
        if not peers:
            return

        # No await between selecting the cohort and opening the window.
        self.attempted = True
        start = monotonic_ns()
        ready = asyncio.get_running_loop().create_future()
        self.pending = p, peers, start, ready
        source = dict(P=p, forward_id=forward.forward_id, stream=stream, request_id=rid, layer=layer)
        self.trace(dict(source, event="history_delay_start", at_ns=start, peer_streams=peers))
        try:
            async with asyncio.timeout(self.timeout_s):
                proof = await ready
        except TimeoutError as error:
            self.trace(dict(source, event="history_delay_timeout", at_ns=monotonic_ns()))
            raise RuntimeError("no fresh independent layer fence during history wait") from error
        finally:
            self.pending = None
        end = monotonic_ns()
        if not start < proof["issued_ns"] <= proof["at_ns"] < end:
            raise RuntimeError("invalid G2 history wait timestamps")
        self.trace(dict(source, event="history_delay_end", at_ns=end, peer_id=proof["forward_id"],
                        peer_stream=proof["stream"], peer_layer=proof["layer"], peer_ready_ns=proof["at_ns"]))
        self.completed = True

    def fenced(self, forward, stream, layer, issued_ns):
        # Called only after the recorded device write event has synchronized.
        row = dict(event="p_layer_write_ready", P=forward.replica, forward_id=forward.forward_id,
                   stream=stream, layer=layer, issued_ns=issued_ns, at_ns=monotonic_ns())
        self.trace(row)
        if self.pending is not None:
            p, peers, start, ready = self.pending
            if (not ready.done() and forward.replica == p and peers.get(forward.forward_id) == stream
                    and issued_ns > start):
                ready.set_result(row)

    def require_complete(self):
        if not self.completed:
            raise RuntimeError("G2 missing independent peer progress during a history wait")
