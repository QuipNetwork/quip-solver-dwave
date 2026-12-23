"""Tests for session-loop helpers — generation-based cancellation."""

from __future__ import annotations

import logging

import pytest

from quip_solver_dwave.session_loop import (
    ALGORITHM,
    BACKEND,
    SOLVER_ID,
    _is_abandoned,
    capabilities_message,
    log_attempt,
    log_progress,
)
from quip_solver_core import families, miner_pb2

from quip_solver_dwave import FEATURES, MAX_EDGES, MAX_NODES


def test_mempool_generation_is_never_abandoned():
    # Generation 0 = mempool job, no PoW cancellation scope. It must survive any
    # watermark, or a reseed would wrongly drop live mempool work.
    assert _is_abandoned(0, 0) is False
    assert _is_abandoned(0, 5) is False
    assert _is_abandoned(0, 10_000) is False


def test_pow_generation_at_or_below_watermark_is_abandoned():
    assert _is_abandoned(3, 5) is True  # below
    assert _is_abandoned(5, 5) is True  # at the watermark


def test_pow_generation_above_watermark_survives():
    assert _is_abandoned(6, 5) is False  # newer than the reseed
    assert _is_abandoned(1, 0) is False  # no cancel yet (watermark 0)


def test_capabilities_message_matches_advertised_caps():
    # Must answer a GetCapabilities without touching the device, so it is a
    # pure function of the same static numbers Hello and --capabilities use.
    caps = capabilities_message()
    assert caps.backend == BACKEND == miner_pb2.BACKEND_DWAVE_QPU
    assert caps.algorithm == ALGORITHM == miner_pb2.ALGORITHM_QUANTUM_ANNEAL
    assert caps.solver_id == SOLVER_ID == "quip-solver-dwave"
    assert list(caps.supported_kinds) == [
        miner_pb2.ISING_SAMPLE,
        miner_pb2.ISING_GENERATE,
    ]
    assert caps.max_nodes == MAX_NODES
    assert caps.max_edges == MAX_EDGES
    assert list(caps.features) == list(FEATURES)
    assert caps.protocol_version == 3
    assert caps.stream_width == 1
    # Every encoding the decoder accepts, I32 (the canonical milli form) first.
    assert list(caps.encodings) == [
        miner_pb2.COEFFICIENT_ENCODING_I32,
        miner_pb2.COEFFICIENT_ENCODING_I16,
        miner_pb2.COEFFICIENT_ENCODING_I8,
        miner_pb2.COEFFICIENT_ENCODING_F16,
        miner_pb2.COEFFICIENT_ENCODING_F32,
        miner_pb2.COEFFICIENT_ENCODING_F64,
    ]
    # Both generators, because families are generated (FAM-58), and every
    # revision the wheel's registry implements.
    assert list(caps.generators) == [
        miner_pb2.GENERATOR_ALGORITHM_BLAKE3_CHACHA8_V1,
        miner_pb2.GENERATOR_ALGORITHM_FAMILY_CHACHA8_V1,
    ]
    assert [
        (f.family_id, list(f.revisions), list(f.params_digests))
        for f in caps.generated_families
    ] == [(family_id, [revision], []) for family_id, revision in families.supported()]
    # Explicit jobs of the same revision, advertised apart from generation.
    assert [
        (f.family_id, list(f.revisions), list(f.params_digests))
        for f in caps.accepted_families
    ] == [("quip/twisted-ice-dimer", [1], [])]


# First 8 bytes of a longer job id, matching the observed CPU miner line.
_JOB_ID = bytes.fromhex("1858b8caf35ae0df") + b"\x00\x01"


def test_attempt_line_matches_the_shared_format(caplog):
    # A finished attempt is info. Energy is milli internally and whole units
    # on the line. Wall and device use the shared duration buckets.
    with caplog.at_level(logging.INFO):
        log_attempt(
            _JOB_ID,
            energy_milli=-14_245_000,
            valid=0,
            total=106,
            wall_ms=21_000,
            device_ms=21_000,
        )
    assert (
        "[quip-solver-dwave] attempt 1858b8caf35ae0df..: energy -14245, valid 0/106 | 21.0s wall, 21.0s device"
        in caplog.text
    )
    assert caplog.records[0].levelno == logging.INFO


def test_rejected_attempt_line_matches_the_shared_format(caplog):
    with caplog.at_level(logging.WARNING):
        log_attempt(_JOB_ID, rejected="MALFORMED", wall_ms=21_000)
    assert (
        "[quip-solver-dwave] attempt 1858b8caf35ae0df..: rejected MALFORMED | 21.0s wall"
        in caplog.text
    )
    assert caplog.records[0].levelno == logging.WARNING


def test_cancelled_attempt_line_is_debug(caplog):
    with caplog.at_level(logging.DEBUG):
        log_attempt(_JOB_ID, cancelled=True, wall_ms=21_000)
    assert (
        "[quip-solver-dwave] attempt 1858b8caf35ae0df..: cancelled after 21.0s"
        in caplog.text
    )
    assert caplog.records[0].levelno == logging.DEBUG


def test_progress_line_matches_the_shared_format(caplog):
    # 10 jobs in 20 seconds is 0.5 jobs/s. Best and the requirement use
    # whole energy units, not milli.
    with caplog.at_level(logging.INFO):
        log_progress(
            jobs_done=10,
            elapsed_s=20.0,
            reads=106,
            sweeps=0,
            best_energy_milli=-14_245_000,
            max_energy_milli=-14_000_000,
            min_solutions=1,
        )
    assert (
        "[quip-solver-dwave] progress: 10 jobs | 0.5 jobs/s | reads=106 sweeps=0 | best=-14245 | requires energy<=-14000, solutions>=1"
        in caplog.text
    )
    assert caplog.records[0].levelno == logging.INFO


def _decision(headroom_s, until_s=0.0, spent_s=0.0, allowance_s=0.0, budget_s=3000.0):
    from quip_solver_dwave.budget import ParticipationDecision

    return ParticipationDecision(
        participate=headroom_s > 0,
        headroom_us=headroom_s * 1_000_000,
        allowance_us=allowance_s * 1_000_000,
        spent_us=spent_s * 1_000_000,
        period_start=0.0,
        period_end=0.0,
        seconds_until_headroom=until_s,
        budget_us=budget_s * 1_000_000,
        exhausted=spent_s >= budget_s,
    )


def test_joining_a_qblock_names_the_headroom_and_the_spend(caplog):
    from quip_solver_dwave.session_loop import _log_qblock_joined

    caplog.set_level(logging.DEBUG)
    _log_qblock_joined(204, _decision(600.0, spent_s=400.0, allowance_s=1000.0))
    assert "joining gen 204" in caplog.text
    assert "600s of headroom" in caplog.text
    assert "spent 400s of 1000s" in caplog.text
    assert [r.levelname for r in caplog.records] == ["INFO"]


def test_sitting_out_a_qblock_reports_the_next_window(caplog):
    from quip_solver_dwave.session_loop import _log_qblock_sat_out

    caplog.set_level(logging.DEBUG)
    _log_qblock_sat_out(205, _decision(-300.0, until_s=21_600.0))
    assert "sitting out gen 205" in caplog.text
    assert "300s past the budget line" in caplog.text
    assert "next window in 6h 0m" in caplog.text
    assert [r.levelname for r in caplog.records] == ["INFO"]


def test_spending_the_allotment_mid_qblock_logs_the_spend_and_the_reset(caplog):
    from quip_solver_dwave.session_loop import _log_allotment_spent

    caplog.set_level(logging.DEBUG)
    _log_allotment_spent(
        _decision(-2000.0, until_s=300.0, spent_s=3000.0, budget_s=3000.0)
    )
    assert "period allotment spent mid-qblock" in caplog.text
    assert "3000s of 3000s" in caplog.text
    assert "after the reset in 5m 0s" in caplog.text
    assert [r.levelname for r in caplog.records] == ["INFO"]


def _pacer_at(spent_s, allowance_s, budget_s=3000.0, reset_day=9):
    """A pacer whose ledger and clock put spend at a chosen point on the line."""
    from datetime import datetime, timezone

    from quip_solver_dwave.budget import BudgetConfig, BudgetPacer, period_bounds
    from quip_solver_dwave.usage import UsageLedger

    led = UsageLedger(":memory:")
    pacer = BudgetPacer(BudgetConfig(budget_s, reset_day), led)
    start, end = period_bounds(
        datetime(2026, 9, 19, tzinfo=timezone.utc).timestamp(), reset_day
    )
    now = start + (end - start) * (allowance_s / budget_s)
    if spent_s:
        led.record(spent_s * 1_000_000, now=now)
    return pacer, now


def test_configure_states_the_quota_the_period_and_the_spend(caplog):
    from quip_solver_dwave.session_loop import _log_budget_configured

    caplog.set_level(logging.DEBUG)
    pacer, now = _pacer_at(spent_s=400.0, allowance_s=1000.0)
    _log_budget_configured(pacer, now)
    assert "budget 3000s per period" in caplog.text
    assert "resets day 9" in caplog.text
    assert "period 2026-09-09 -> 2026-10-09" in caplog.text
    assert "spent 400s of 1000s earned so far; jobs this period: 1" in caplog.text


def test_configure_says_why_it_waits_when_headroom_is_available(caplog):
    # Idle with budget in hand is the confusing case: the line must name the
    # qblock boundary as the reason, or it reads as a hang.
    from quip_solver_dwave.session_loop import _log_budget_configured

    caplog.set_level(logging.DEBUG)
    pacer, now = _pacer_at(spent_s=400.0, allowance_s=1000.0)
    _log_budget_configured(pacer, now)
    assert "waiting: 600s of headroom is available" in caplog.text
    assert "held until the next qblock boundary" in caplog.text
    assert "whole round rather than part of one" in caplog.text


def test_configure_estimates_the_wait_when_spend_is_past_the_line(caplog):
    from quip_solver_dwave.session_loop import _log_budget_configured

    caplog.set_level(logging.DEBUG)
    # 1200s spent against 1000s earned: 200s over, earned back at 3000s/30d.
    pacer, now = _pacer_at(spent_s=1200.0, allowance_s=1000.0)
    _log_budget_configured(pacer, now)
    assert "waiting: 200s past the budget line" in caplog.text
    assert "no credits are granted" in caplog.text
    assert "Next window in 48h 0m" in caplog.text
    assert "following qblock boundary" in caplog.text


@pytest.mark.parametrize("version", [0, 1, 2, 4])
def test_a_welcome_for_another_protocol_is_fatal(monkeypatch, tmp_path, version):
    # The SDK's check_welcome decides: this miner speaks exactly protocol 3,
    # and SPEC §3 requires Fatal(64) and exit 64 on a version mismatch.
    from quip_solver_dwave import EXIT_CONFIG_INVALID
    from quip_solver_dwave.tests.test_solver_offline import FlakySampler, _run

    def script(sent):
        yield miner_pb2.CoordMsg(welcome=miner_pb2.Welcome(protocol_version=version))

    codes: list = []
    sent = _run(monkeypatch, FlakySampler(0), str(tmp_path / "u.db"), script, codes)

    assert codes == [EXIT_CONFIG_INVALID]
    fatals = [m.fatal for m in sent if m.WhichOneof("msg") == "fatal"]
    assert [(f.exit_code, f.reason) for f in fatals] == [
        (EXIT_CONFIG_INVALID, "bad welcome protocol_version")
    ]


@pytest.mark.parametrize(
    "configure",
    [
        miner_pb2.Configure(
            beta_range=miner_pb2.BetaRange(hot=4.0, cold=0.5),
        ),
        miner_pb2.Configure(
            beta_range=miner_pb2.BetaRange(hot=0.0, cold=4.0),
        ),
        miner_pb2.Configure(
            beta_range=miner_pb2.BetaRange(hot=-1.0, cold=4.0),
        ),
        miner_pb2.Configure(
            beta_range=miner_pb2.BetaRange(hot=float("nan"), cold=4.0),
        ),
        miner_pb2.Configure(
            beta_range=miner_pb2.BetaRange(hot=0.5, cold=float("inf")),
        ),
        miner_pb2.Configure(
            beta_schedule=miner_pb2.BETA_SCHEDULE_LINEAR,
        ),
        miner_pb2.Configure(
            beta_schedule=99,  # type: ignore[arg-type]
        ),
    ],
    ids=[
        "reversed-range",
        "zero-hot",
        "negative-hot",
        "nan-hot",
        "inf-cold",
        "linear-unlisted",
        "unknown-schedule",
    ],
)
def test_bad_configure_beta_ladder_is_fatal_without_ready(
    monkeypatch, tmp_path, configure
):
    # SPEC §3 & bad_configure_conformant: an invalid Configure beta ladder
    # sends Fatal(64), exits 64, and never sends Ready or JobRequest.
    from quip_solver_dwave import EXIT_CONFIG_INVALID
    from quip_solver_dwave.tests.test_solver_offline import FlakySampler, _run

    def script(sent):
        yield miner_pb2.CoordMsg(welcome=miner_pb2.Welcome(protocol_version=3))
        yield miner_pb2.CoordMsg(configure=configure)

    codes: list = []
    sent = _run(monkeypatch, FlakySampler(0), str(tmp_path / "u.db"), script, codes)

    assert codes == [EXIT_CONFIG_INVALID]
    kinds = [m.WhichOneof("msg") for m in sent]
    assert "ready" not in kinds
    assert "job_request" not in kinds
    fatals = [m.fatal for m in sent if m.WhichOneof("msg") == "fatal"]
    assert [f.exit_code for f in fatals] == [EXIT_CONFIG_INVALID]


def test_later_configure_sends_no_second_ready_or_credits(monkeypatch, tmp_path):
    # SPEC §3 (version 3): a later Configure resets beta ladder defaults and
    # changes nothing else — no second Ready, no second JobRequest, and the
    # first Configure's queue_depth / backend_toml stay in effect.
    from quip_solver_dwave import EXIT_CLEAN
    from quip_solver_dwave.ocean import OceanSampler
    from quip_solver_dwave.tests.test_solver_offline import _run, _wait_for

    sampler = OceanSampler(mock=True)

    def script(sent):
        yield miner_pb2.CoordMsg(welcome=miner_pb2.Welcome(protocol_version=3))
        yield miner_pb2.CoordMsg(
            configure=miner_pb2.Configure(queue_depth=2, idle_timeout_s=300)
        )
        _wait_for(sent, "job_request", 1)
        # Later Configure with a valid range and a different queue_depth: must
        # NOT send Ready or another JobRequest.
        yield miner_pb2.CoordMsg(
            configure=miner_pb2.Configure(
                queue_depth=5,
                beta_range=miner_pb2.BetaRange(hot=0.5, cold=4.0),
                beta_schedule=miner_pb2.BETA_SCHEDULE_GEOMETRIC,
            )
        )
        # Another later Configure clearing the range.
        yield miner_pb2.CoordMsg(configure=miner_pb2.Configure())
        yield miner_pb2.CoordMsg(ping=miner_pb2.Ping())
        _wait_for(sent, "status", 1)
        yield miner_pb2.CoordMsg(shutdown=miner_pb2.Shutdown(grace_ms=100))

    codes: list = []
    sent = _run(monkeypatch, sampler, str(tmp_path / "u.db"), script, codes)
    sampler.close()

    assert codes == [EXIT_CLEAN]
    assert sum(1 for m in sent if m.WhichOneof("msg") == "ready") == 1
    grants = [
        m.job_request.credits for m in sent if m.WhichOneof("msg") == "job_request"
    ]
    assert grants == [2]


def test_invalid_later_configure_ends_session_with_fatal(monkeypatch, tmp_path):
    # SPEC §3: a ladder that is not valid ends the session on a later Configure
    # in the same way as on the first (Fatal + exit 64).
    from quip_solver_dwave import EXIT_CONFIG_INVALID
    from quip_solver_dwave.ocean import OceanSampler
    from quip_solver_dwave.tests.test_solver_offline import _run, _wait_for

    sampler = OceanSampler(mock=True)

    def script(sent):
        yield miner_pb2.CoordMsg(welcome=miner_pb2.Welcome(protocol_version=3))
        yield miner_pb2.CoordMsg(
            configure=miner_pb2.Configure(queue_depth=1, idle_timeout_s=300)
        )
        _wait_for(sent, "ready", 1)
        yield miner_pb2.CoordMsg(
            configure=miner_pb2.Configure(
                beta_range=miner_pb2.BetaRange(hot=4.0, cold=0.5)
            )
        )

    codes: list = []
    sent = _run(monkeypatch, sampler, str(tmp_path / "u.db"), script, codes)
    sampler.close()

    assert codes == [EXIT_CONFIG_INVALID]
    fatals = [m.fatal for m in sent if m.WhichOneof("msg") == "fatal"]
    assert [f.exit_code for f in fatals] == [EXIT_CONFIG_INVALID]


def test_get_capabilities_repeats_the_hello_capabilities(monkeypatch, tmp_path):
    # quip-solver-drive grades the GetCapabilities reply against the Hello
    # field for field, the native topology hash included. The mock sampler
    # learns a hash only when the session Topology arrives, after Hello, so a
    # reply rebuilt at that point would disagree with the Hello.
    from quip_solver_dwave.ocean import OceanSampler
    from quip_solver_dwave.tests.test_solver_offline import (
        _configure,
        _run,
        _topology,
        _wait_for,
    )

    sampler = OceanSampler(mock=True)

    def script(sent):
        yield miner_pb2.CoordMsg(welcome=miner_pb2.Welcome(protocol_version=3))
        yield _configure(str(tmp_path / "u.db"))
        yield _topology()
        yield miner_pb2.CoordMsg(get_capabilities=miner_pb2.GetCapabilities())
        _wait_for(sent, "capabilities", 1)
        yield miner_pb2.CoordMsg(shutdown=miner_pb2.Shutdown(grace_ms=100))

    sent = _run(monkeypatch, sampler, str(tmp_path / "u.db"), script)
    sampler.close()

    assert sampler.native_topology_hash is not None  # it did change mid-session
    hello = next(m.hello for m in sent if m.WhichOneof("msg") == "hello")
    reply = next(m.capabilities for m in sent if m.WhichOneof("msg") == "capabilities")
    assert reply == hello.capabilities == capabilities_message()


def _drive_subprocess_uds(script_msgs):
    """Run ``python -m quip_solver_dwave --mock`` against a real UDS gRPC server."""
    import os
    import subprocess
    import sys
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    import grpc
    from quip_solver_core import miner_pb2_grpc

    observed: list[miner_pb2.MinerMsg] = []

    class _Coord(miner_pb2_grpc.MinerServiceServicer):
        def Session(self, request_iterator, context):
            requests = iter(request_iterator)
            hello = next(requests, None)
            if hello is not None:
                observed.append(hello)
            for msg in script_msgs:
                yield msg
            for msg in requests:
                observed.append(msg)

    # macOS caps a socket path at 104 bytes, and pytest's tmp_path there is
    # longer, so the socket lives in a short directory under /tmp.
    with tempfile.TemporaryDirectory(prefix="qd-", dir="/tmp") as short_dir:
        sock = os.path.join(short_dir, "coord.sock")
        server = grpc.server(ThreadPoolExecutor(max_workers=2))
        miner_pb2_grpc.add_MinerServiceServicer_to_server(_Coord(), server)
        server.add_insecure_port(f"unix://{sock}")
        server.start()
        try:
            env = os.environ.copy()
            env["QUIP_SESSION_TOKEN"] = "test-token"
            env["QUIP_DWAVE_MOCK"] = "1"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "quip_solver_dwave",
                    "--mock",
                    "--quip-coordinator",
                    f"unix://{sock}",
                ],
                capture_output=True,
                text=True,
                timeout=15,
                env=env,
            )
        finally:
            server.stop(grace=1)
    return proc.returncode, observed


def test_subprocess_bad_welcome_sends_fatal_and_exits_64():
    # End-to-end mirror of drive_miner_bad_welcome: a version 2 Welcome ends
    # with Fatal(64) on the wire and process exit 64.
    from quip_solver_dwave import EXIT_CONFIG_INVALID

    code, observed = _drive_subprocess_uds(
        [miner_pb2.CoordMsg(welcome=miner_pb2.Welcome(protocol_version=2))],
    )
    assert code == EXIT_CONFIG_INVALID
    kinds = [m.WhichOneof("msg") for m in observed]
    assert kinds[0] == "hello"
    assert "ready" not in kinds
    fatals = [m.fatal for m in observed if m.WhichOneof("msg") == "fatal"]
    assert len(fatals) == 1 and fatals[0].exit_code == EXIT_CONFIG_INVALID


def test_subprocess_bad_configure_sends_fatal_without_ready_and_exits_64():
    # End-to-end mirror of drive_miner_bad_configure: a reversed beta_range on
    # Configure ends with Fatal(64) on the wire, no Ready, and process exit 64.
    from quip_solver_dwave import EXIT_CONFIG_INVALID

    code, observed = _drive_subprocess_uds(
        [
            miner_pb2.CoordMsg(welcome=miner_pb2.Welcome(protocol_version=3)),
            miner_pb2.CoordMsg(
                configure=miner_pb2.Configure(
                    queue_depth=3,
                    idle_timeout_s=300,
                    beta_range=miner_pb2.BetaRange(hot=4.0, cold=0.5),
                )
            ),
        ],
    )
    assert code == EXIT_CONFIG_INVALID
    kinds = [m.WhichOneof("msg") for m in observed]
    assert kinds[0] == "hello"
    assert "ready" not in kinds
    assert "job_request" not in kinds
    fatals = [m.fatal for m in observed if m.WhichOneof("msg") == "fatal"]
    assert len(fatals) == 1 and fatals[0].exit_code == EXIT_CONFIG_INVALID
