"""Device-neutral D-side continuous decode coordinator for PipePD long replay."""

from collections import OrderedDict
from dataclasses import dataclass

from .long_agent import D_ACTIVE, Done, Round, Token


@dataclass(frozen=True, slots=True)
class Arrived:
    request: Round
    binding: object  # ready destination-KV handle; backend owns device validation
    p_replica: int
    forward_id: str
    p_to_d_bytes: int
    d_to_p_bytes: int


@dataclass(slots=True)
class _Live:
    arrived: Arrived
    ordinal: int
    last_token: int


class ContinuousDecode:
    """A single D owner only accepts requests after destination KV is ready.

    No barrier for earlier requests: every step is a fresh batch of the live
    members. A later ready member joins the next step. A member finishing now
    releases its slot independently, after the KV commit/eviction fence.
    The task-local caller owns serialization of step/admit and failure reset.
    """

    def __init__(self, replica, ops):
        self.replica = replica
        self.ops = ops
        self.live = OrderedDict()
        self.iteration = 0
        self.poisoned = False

    async def admit(self, arrived, emit):
        if self.poisoned:
            raise RuntimeError("invalid decoder after previous failure")
        round_ = arrived.request
        t = round_.turn
        if (round_.d_replica != self.replica or t.session_id in self.live
                or len(self.live) >= D_ACTIVE):
            raise RuntimeError("D replica, capacity or session exclusivity mismatch")
        try:
            first_id = await self.ops.accept(arrived)
            if not self.token_id(first_id):
                raise RuntimeError("invalid first token from D prompt tail")
            member = _Live(arrived, 1, first_id)
            self.live[t.session_id] = member
            emit(t.request_id, Token(0, first_id))
            if t.budget == 1:
                await self.finish(member, emit)
        except BaseException:
            self.poisoned = True
            raise

    @staticmethod
    def token_id(value):
        return type(value) is int and 0 <= value < 152064

    async def step(self, emit):
        if self.poisoned:
            raise RuntimeError("invalid decoder after previous failure")
        members = tuple(self.live.values())
        if not members:
            return ()
        try:
            self.iteration += 1
            batch = tuple((m.arrived.binding, m.last_token,
                           len(m.arrived.request.turn.token_ids) + m.ordinal - 1) for m in members)
            logits_argmax = await self.ops.step(self.iteration, batch)
            if len(logits_argmax) != len(members) or not all(map(self.token_id, logits_argmax)):
                raise RuntimeError("D step returned invalid output or members")
            for m, token in zip(members, logits_argmax, strict=True):
                rid = m.arrived.request.turn.request_id
                emit(rid, Token(m.ordinal, token))
                m.last_token, m.ordinal = token, m.ordinal + 1
            for m in members:
                if m.ordinal == m.arrived.request.turn.budget:
                    await self.finish(m, emit)
            return tuple(m.arrived.request.turn.request_id for m in members)
        except BaseException:
            self.poisoned = True
            raise

    async def finish(self, member, emit):
        arrived = member.arrived
        run = arrived.request
        t = run.turn
        expected_kv = len(t.token_ids) + member.ordinal - 1 if run.retain else 0
        expected_version = t.turn_index if run.retain else None
        version, length = await self.ops.commit(arrived, expected_kv)
        if (version, length) != (expected_version, expected_kv):
            raise RuntimeError("D commit did not report expected version and live length")
        del self.live[t.session_id]
        emit(t.request_id, Done(t.request_id, run.d_replica, version, length, run.h_used,
                                arrived.p_replica, arrived.forward_id,
                                arrived.p_to_d_bytes, arrived.d_to_p_bytes))
