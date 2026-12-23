"""Job validation, sampling, and Result/Reject construction."""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from quip_solver_core import miner_pb2, session as session_sdk, wire
from quip_solver_core.session import DEFAULT_NUM_SWEEPS

from quip_solver_dwave import FEATURES, MAX_EDGES, MAX_NODES
from quip_solver_dwave.config import SamplingDefaults
from quip_solver_dwave.families import BoundInstance, FamilyJobRejected, bind
from quip_solver_dwave.ocean import SampleResult, SupportsSample, is_solver_offline
from quip_solver_dwave.qp import OffChipError
from quip_solver_dwave.schedule import ScheduleError
from quip_solver_dwave.warm import MalformedWarmStart, WarmStart, warm_start_from_ising

logger = logging.getLogger(__name__)


def now_unix_ms() -> int:
    return int(time.time() * 1000)


class CoefficientsInvalid(ValueError):
    """``IsingProblem.h``/``.j`` do not decode to whole i32 milli values."""


# Little-endian element types per encoding. Integer elements are
# ``stored / scale`` units and need a nonzero scale; float elements are units
# and need scale 0. The rules are quip-solver-core's ``encoding.rs``.
_INTEGER_DTYPES = {
    miner_pb2.COEFFICIENT_ENCODING_I32: np.dtype("<i4"),
    miner_pb2.COEFFICIENT_ENCODING_I16: np.dtype("<i2"),
    miner_pb2.COEFFICIENT_ENCODING_I8: np.dtype("i1"),
}
_FLOAT_DTYPES = {
    miner_pb2.COEFFICIENT_ENCODING_F16: np.dtype("<f2"),
    miner_pb2.COEFFICIENT_ENCODING_F32: np.dtype("<f4"),
    miner_pb2.COEFFICIENT_ENCODING_F64: np.dtype("<f8"),
}
# Advertised in Capabilities.encodings: every form the decoder accepts, the
# canonical I32 milli form first.
ENCODINGS = (*_INTEGER_DTYPES, *_FLOAT_DTYPES)

_I32_MIN = -(2**31)
_I32_MAX = 2**31 - 1


def _elements(raw: bytes, dtype: np.dtype) -> np.ndarray:
    if len(raw) % dtype.itemsize:
        raise CoefficientsInvalid(f"{len(raw)} bytes is not a whole number of {dtype}")
    return np.frombuffer(raw, dtype=dtype)


def _integer_milli(raw: bytes, dtype: np.dtype, scale: int) -> np.ndarray:
    product = _elements(raw, dtype).astype(np.int64) * 1000
    if np.any(product % scale):
        raise CoefficientsInvalid(f"a value at scale {scale} is not a whole milli")
    return product // scale


def _float_milli(raw: bytes, dtype: np.dtype) -> np.ndarray:
    # The multiply can land off the integer (536870.91 * 1000 is
    # 536870910.00000006), so round, then accept only when dividing back
    # recovers the stored value exactly. Sub-milli inputs such as 0.0005 fail.
    value = _elements(raw, dtype).astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        milli = np.round(value * 1000.0)
        exact = np.isfinite(milli) & (milli / 1000.0 == value)
    if not np.all(exact):
        raise CoefficientsInvalid("a float value is not finite or not a whole milli")
    return milli.astype(np.int64)


def decode_coefficients_milli(
    ising: miner_pb2.IsingProblem,
) -> Tuple[List[int], List[int]]:
    """Decode ``h`` and ``j`` to whole milli values, as the coordinator scores them.

    Raises:
        CoefficientsInvalid: Unspecified or unknown encoding, a scale that does
            not match the encoding, a partial element, a non-finite float, or a
            value that is not a whole milli in ``i32`` range.
    """
    encoding = ising.encoding
    scale = int(ising.scale)
    if encoding in _INTEGER_DTYPES:
        if scale == 0:
            raise CoefficientsInvalid("an integer encoding needs a nonzero scale")
        dtype = _INTEGER_DTYPES[encoding]
        h, j = (_integer_milli(raw, dtype, scale) for raw in (ising.h, ising.j))
    elif encoding in _FLOAT_DTYPES:
        if scale != 0:
            raise CoefficientsInvalid("a float encoding needs scale 0")
        dtype = _FLOAT_DTYPES[encoding]
        h, j = (_float_milli(raw, dtype) for raw in (ising.h, ising.j))
    else:
        raise CoefficientsInvalid(f"unsupported coefficient encoding {encoding}")
    for values in (h, j):
        if values.size and (values.min() < _I32_MIN or values.max() > _I32_MAX):
            raise CoefficientsInvalid("a value is outside the i32 milli range")
    return h.tolist(), j.tolist()


def edges_of(ising: miner_pb2.IsingProblem) -> List[Tuple[int, int]]:
    which = ising.WhichOneof("graph")
    if which == "edges":
        e = ising.edges
        return list(zip(e.u, e.v))
    return []


def resolve_graph(
    ising: miner_pb2.IsingProblem,
    session_nodes: Sequence[int],
    session_edges: Sequence[Tuple[int, int]],
    n_h: int,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Return (nodes, edges) for a job.

    Inline EdgeList uses dense 0..n-1 node ids from ``n_h``; topology-hash
    jobs use the session-cached Topology.
    """
    which = ising.WhichOneof("graph")
    if which == "edges":
        return list(range(n_h)), edges_of(ising)
    return list(session_nodes), list(session_edges)


def spins_to_bytes(spins: Sequence[int]) -> bytes:
    return wire.encode_spins_packed(list(spins))


def pack_spin_rows(rows: np.ndarray) -> List[bytes]:
    """Pack each ±1 row into ``Solution.spins`` form in one vectorised call.

    Node i is bit ``i % 8`` of byte ``i // 8``, LSB first, 1 = +1, with zero
    padding bits: ``wire.encode_spins_packed`` per row, without building a
    Python list per read (test_spin_encoding pins the equivalence).
    """
    packed = np.packbits(rows > 0, axis=1, bitorder="little")
    return [row.tobytes() for row in packed]


def sample_dict_to_vector(
    sample: Dict[int, int], nodes: Sequence[int]
) -> List[int]:
    """Map a label-keyed sample into a dense spin vector in ``nodes`` order."""
    out: List[int] = []
    for n in nodes:
        s = sample.get(int(n), 1)
        out.append(1 if s >= 0 else -1)
    return out


class SolverUnavailable(Exception):
    """The solver is offline: SAPI refused the job before any anneal ran.

    Not answered here like other sampler failures, because the answer is not
    per-job. A reject with a refund re-dispatches the next staged job at once,
    and against an offline solver that loop runs at SAPI round-trip speed for
    the whole qblock. The session loop parks the credit instead and probes
    again at the next qblock boundary.
    """

    def __init__(self, job_id: bytes):
        super().__init__(job_id.hex())
        self.job_id = job_id


class _Rejected(Exception):
    """Raised by a validation step to abort the job with a reject reason.

    Lets the guards read as straight-line code and keeps the conversion to a
    Reject message in one place, in :func:`handle_job`.
    """

    def __init__(self, reason: miner_pb2.RejectReason):
        super().__init__(reason)
        self.reason = reason


def _reject(
    job_id: bytes, reason: miner_pb2.RejectReason
) -> List[miner_pb2.MinerMsg]:
    """Build the two-message reply that rejects ``job_id`` for ``reason``.

    A reject is terminal for the job, so it carries the same credit refund a
    Result does: the coordinator consumes a credit on dispatch and reclaims
    nothing on a bare Reject, so a reject without the follow-up JobRequest
    leaks one pipeline slot forever — the conformance driver's credit-ledger
    axis fails exactly this. ``reason`` is a ``miner_pb2`` reject-reason enum.
    """
    return [
        miner_pb2.MinerMsg(reject=miner_pb2.Reject(job_id=job_id, reason=reason)),
        miner_pb2.MinerMsg(job_request=miner_pb2.JobRequest(credits=1)),
    ]


def _validate_job(
    job: miner_pb2.Job,
    session_hash: Optional[bytes],
) -> Tuple[miner_pb2.IsingProblem, List[int], List[int], Optional[BoundInstance]]:
    """Check job-level invariants and decode the milli arrays.

    Args:
        job: The job to validate.
        session_hash: Hash of the cached session ``Topology``, or ``None`` if
            no ``Topology`` has arrived yet.

    Returns:
        The job's ``IsingProblem``, its decoded ``h`` and ``j`` in milli, and
        its validated family instance when the job binds an accepted family.

    Raises:
        _Rejected: Unsupported kind, undecodable ``h``/``j``, a deadline
            already passed, a family binding that fails FAM-65, or a
            ``topology_hash`` the session cannot satisfy.
    """
    if job.kind not in (
        miner_pb2.ISING_SAMPLE,
        miner_pb2.JOB_KIND_UNSPECIFIED,
    ):
        raise _Rejected(miner_pb2.UNSUPPORTED_KIND)

    ising = job.ising if job.HasField("ising") else miner_pb2.IsingProblem()

    try:
        h_milli, j_milli = decode_coefficients_milli(ising)
    except CoefficientsInvalid as err:
        logger.warning("job %s: %s; rejecting MALFORMED", job.job_id.hex(), err)
        raise _Rejected(miner_pb2.MALFORMED) from None

    # TOO_LARGE: the job exceeds the capability envelope this backend
    # advertises in Hello, Capabilities, and --capabilities. Sampling past it
    # would hand Ocean (or the exact mock solver) a problem the miner never
    # claimed to serve.
    if len(h_milli) > MAX_NODES or len(j_milli) > MAX_EDGES:
        raise _Rejected(miner_pb2.TOO_LARGE)

    if job.deadline_ms and job.deadline_ms < now_unix_ms():
        raise _Rejected(miner_pb2.EXPIRED)

    # SPEC §3 (Beta ladder): even a QPU solver with no beta ladder validates
    # every job's beta_range and beta_schedule and rejects invalid ones as
    # MALFORMED, then ignores valid values.
    try:
        session_sdk.check_beta_ladder(ising, FEATURES)
    except ValueError as err:
        logger.warning("job %s: %s; rejecting MALFORMED", job.job_id.hex(), err)
        raise _Rejected(miner_pb2.MALFORMED) from None

    # Before the topology checks: a bound job in the topology_hash form is
    # code 15, whatever the session has cached (FAM-64).
    try:
        bound = bind(ising, h_milli, j_milli)
    except FamilyJobRejected as exc:
        logger.warning("job %s: %s; rejecting", job.job_id.hex(), exc)
        raise _Rejected(exc.reason) from None

    if ising.WhichOneof("graph") == "topology_hash":
        if session_hash is None:
            raise _Rejected(miner_pb2.TOPOLOGY_MISSING)
        if bytes(ising.topology_hash) != bytes(session_hash):
            raise _Rejected(miner_pb2.TOPOLOGY_MISMATCH)

    return ising, h_milli, j_milli, bound


def _fit_bound(bound: BoundInstance, sampler: Any, *, job_id: bytes) -> None:
    """Refuse a family instance the solver's graph cannot hold.

    The instance names native qubits, so it is sampled on them as given:
    nothing is embedded, truncated or dropped. A qubit or coupler that is
    neither on the live graph nor clamped as a defect rejects the job.
    """
    unplaceable = getattr(sampler, "unplaceable", None)
    if unplaceable is None:
        return
    missing_nodes, missing_edges = unplaceable(bound.node_ids, bound.edges)
    if missing_nodes or missing_edges:
        logger.warning(
            "job %s: the solver graph lacks %d qubits and %d couplers of the "
            "family instance; rejecting TOPOLOGY_MISMATCH",
            job_id.hex(),
            missing_nodes,
            missing_edges,
        )
        raise _Rejected(miner_pb2.TOPOLOGY_MISMATCH)


def _build_family_result(
    job_id: bytes,
    bound: BoundInstance,
    result: SampleResult,
    num_sweeps: int,
    postprocess: Optional[Callable[[BoundInstance, np.ndarray], Optional[np.ndarray]]],
) -> List[miner_pb2.MinerMsg]:
    """The Result of a bound job: exact plain-model energies, in instance order.

    A configured postprocess adds its final state ahead of every raw read.
    """
    spins = ordered_spins(bound.node_ids, result)
    if postprocess is not None and spins.shape[0]:
        final = postprocess(bound, spins)
        if final is not None and final.shape[0]:
            spins = np.vstack([final.astype(np.int8), spins])
    energies = bound.energies_milli(spins)
    solutions = [
        miner_pb2.Solution(spins=packed, energy_milli=int(e))
        for packed, e in zip(pack_spin_rows(spins), energies.tolist())
    ]
    return [
        miner_pb2.MinerMsg(
            result=miner_pb2.Result(
                job_id=job_id,
                solutions=solutions,
                meta=sampler_meta(result, num_sweeps),
            )
        ),
        miner_pb2.MinerMsg(job_request=miner_pb2.JobRequest(credits=1)),
    ]


def _resolve_problem(
    ising: miner_pb2.IsingProblem,
    h: Sequence[float],
    j_vals: Sequence[float],
    session_nodes: Sequence[int],
    session_edges: Sequence[Tuple[int, int]],
    *,
    job_id: bytes,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resolve the job's graph and build the sampler's ``h``/``J`` mappings.

    ``IsingProblem.h`` and ``.j`` are dense positional arrays over the
    resolved graph, so a length mismatch is a malformed job rather than
    something to trim to fit. Truncating would drop values the coordinator
    specified (or leave trailing nodes and edges untouched) and then report a
    credible energy for a different problem. A short ``j`` is not "the rest are
    zero" either: the wire format cannot express that, so it is a desync.

    Inline-EdgeList jobs derive their nodes from ``len(h)`` and so never trip
    the node check; it catches a job desynced from the session ``Topology``.

    Returns:
        ``(nodes, h, edges, j)`` as numpy arrays: the resolved node ordering,
        its biases, the resolved edge list, and its couplings.

    Raises:
        _Rejected: ``MALFORMED`` when ``h`` or ``j`` disagrees with the graph.
    """
    nodes, edges = resolve_graph(ising, session_nodes, session_edges, len(h))
    if not nodes and h:
        nodes = list(range(len(h)))

    if len(h) != len(nodes):
        logger.warning(
            "job %s: %d biases for a %d-node graph; rejecting MALFORMED",
            job_id.hex(),
            len(h),
            len(nodes),
        )
        raise _Rejected(miner_pb2.MALFORMED)

    if len(j_vals) != len(edges):
        logger.warning(
            "job %s: %d couplings for a %d-edge graph; rejecting MALFORMED",
            job_id.hex(),
            len(j_vals),
            len(edges),
        )
        raise _Rejected(miner_pb2.MALFORMED)

    # Arrays, not dicts. The submission payload is positional in the solver's
    # own ordering, so a dict keyed by qubit label exists only to be walked
    # once and thrown away — ~13 ms of GIL-bound work per job at production
    # size. quip_solver_dwave.qp maps these straight into the payload.
    return (
        np.asarray(nodes, dtype=np.int64),
        np.asarray(h, dtype=np.float64),
        np.asarray(edges, dtype=np.int64).reshape(-1, 2),
        np.asarray(j_vals, dtype=np.float64),
    )


def _resolve_warm_start(
    ising: miner_pb2.IsingProblem,
    num_nodes: int,
    session_defaults: SamplingDefaults,
    *,
    job_id: bytes,
) -> Optional[WarmStart]:
    """The job's warm start, or ``None`` for a cold job.

    Raises:
        _Rejected: ``MALFORMED`` for a state of the wrong length, a set padding
            bit, or a reversal point of 1000 milli or more (SPEC section 3).
    """
    try:
        return warm_start_from_ising(ising, num_nodes, session_defaults)
    except MalformedWarmStart as exc:
        logger.warning("job %s: %s; rejecting MALFORMED", job_id.hex(), exc)
        raise _Rejected(miner_pb2.MALFORMED) from None


def sampling_params(
    ising: miner_pb2.IsingProblem,
    session_target: Optional["miner_pb2.SetTarget"],
    session_sweeps: int,
    session_defaults: SamplingDefaults = SamplingDefaults(),
) -> Tuple[int, int, int]:
    """Resolve ``(num_reads, anneal_time_us, num_sweeps)`` for one job.

    All follow the same precedence: per-job override, then the session's
    ``SetTarget``, then ``session_defaults`` from ``Configure.backend_toml``,
    then the hard-coded default. Zero means "unset" at every rung, so an
    operator's ``anneal_time_us`` applies to jobs the coordinator left blank
    without ever overriding one it filled in. ``anneal_time_us`` resolving to 0
    means the solver's published default anneal. ``num_sweeps`` does not steer
    the QPU (an annealer runs anneals, not sweeps); it is the resolved budget
    the coordinator pinned, echoed in ``SamplerMeta.sweeps`` because the
    contract grades that echo verbatim (``sweeps_honoured``).

    (Full energy-based adapt for the QPU path is a follow-up; see quip-asx.* —
    it needs the shared GSE model and QPU credits.)
    """
    num_reads = int(ising.num_reads)
    if num_reads == 0 and session_target is not None and session_target.num_reads:
        num_reads = int(session_target.num_reads)
    if num_reads == 0:
        num_reads = session_defaults.num_reads
    if num_reads == 0:
        num_reads = 1

    anneal_time_us = int(ising.anneal_time_us)
    if (
        anneal_time_us == 0
        and session_target is not None
        and session_target.anneal_time_us
    ):
        anneal_time_us = int(session_target.anneal_time_us)
    if anneal_time_us == 0:
        anneal_time_us = session_defaults.anneal_time_us

    num_sweeps = int(ising.num_sweeps)
    if num_sweeps == 0 and session_target is not None and session_target.num_sweeps:
        num_sweeps = int(session_target.num_sweeps)
    if num_sweeps == 0:
        num_sweeps = session_sweeps

    return num_reads, anneal_time_us, num_sweeps


def ordered_spins(
    nodes: "np.ndarray | Sequence[int]", result: SampleResult
) -> np.ndarray:
    """The reads as ``(reads, len(nodes))`` int8 rows in ``nodes`` order.

    One vectorised reorder from the sampler's column order. With no ``nodes``
    the columns come back sorted by label.
    """
    order = nodes if len(nodes) else sorted(result.variables)
    col_of = {v: i for i, v in enumerate(result.variables)}
    spins = result.spins
    n_cols = spins.shape[1]
    # A node the sampler never reported reads as +1, matching the dict path's
    # `sample.get(n, 1)`. Point those at one appended constant column so the
    # reorder stays a single fancy-index.
    idx = np.fromiter(
        (col_of.get(int(n), n_cols) for n in order), dtype=np.intp, count=len(order)
    )
    if idx.size and idx.max() == n_cols:
        spins = np.hstack([spins, np.ones((spins.shape[0], 1), dtype=np.int8)])
    return spins[:, idx] if idx.size else spins[:, :0]


def sampler_meta(result: SampleResult, num_sweeps: int) -> miner_pb2.SamplerMeta:
    """``SamplerMeta`` of one sample: reads, the sweeps echo, and access time."""
    return miner_pb2.SamplerMeta(
        reads=result.num_reads,
        # The resolved budget echo, not work performed: see sampling_params.
        sweeps=num_sweeps,
        device_access_time_us=result.device_access_time_us,
        qpu_access_us=result.device_access_time_us,
        extra=result.extra,
    )


def _build_result(
    job_id: bytes,
    nodes: "np.ndarray | Sequence[int]",
    result: SampleResult,
    num_sweeps: int,
) -> List[miner_pb2.MinerMsg]:
    """Turn a completed sample into a Result plus a follow-up JobRequest.

    Reports the sampler's own energy for the problem it actually annealed.
    Re-scoring here would buy nothing: the coordinator cannot trust a miner's
    energy regardless, so it re-scores whatever it accepts. ``energy_milli`` is
    an integer field, so the only transform is quantizing to milli.
    """
    # One vectorised reorder into session node order, then one vectorised bit
    # pack for every read.
    ordered = ordered_spins(nodes, result)

    solutions = [
        miner_pb2.Solution(
            spins=packed,
            energy_milli=int(round(qpu_e * 1000)),
        )
        for packed, qpu_e in zip(pack_spin_rows(ordered), result.energies)
    ]

    return [
        miner_pb2.MinerMsg(
            result=miner_pb2.Result(
                job_id=job_id,
                solutions=solutions,
                meta=sampler_meta(result, num_sweeps),
            )
        ),
        miner_pb2.MinerMsg(job_request=miner_pb2.JobRequest(credits=1)),
    ]


def handle_job(
    job: miner_pb2.Job,
    sampler: SupportsSample,
    *,
    session_nodes: Sequence[int],
    session_edges: Sequence[Tuple[int, int]],
    session_hash: Optional[bytes] = None,
    session_target: Optional["miner_pb2.SetTarget"] = None,
    session_sweeps: int = DEFAULT_NUM_SWEEPS,
    session_defaults: SamplingDefaults = SamplingDefaults(),
    postprocess: Optional[Callable[[BoundInstance, np.ndarray], Optional[np.ndarray]]] = None,
) -> List[miner_pb2.MinerMsg]:
    """Validate and solve one job; return Result+JobRequest or Reject messages.

    A job that binds an accepted family (``families.bind``) is sampled on the
    instance's native qubits and reported with exact plain-model energies;
    ``postprocess`` then sees its raw reads.

    Validation runs in two steps that raise :class:`_Rejected` rather than
    returning early, so every reject reason converges on one exit here.
    :func:`_validate_job` covers the job itself (kind, decodable h/j, deadline,
    topology hash) and :func:`_resolve_problem` covers agreement between the
    arrays and the resolved graph. ``session_hash`` is the hash of the cached
    ``Topology``, ``None`` until one arrives; a ``topology_hash`` job with no
    cache rejects ``TOPOLOGY_MISSING`` and a differing hash rejects
    ``TOPOLOGY_MISMATCH``, matching the Rust miners.
    """
    job_id = job.job_id
    try:
        ising, h_milli, j_milli, bound = _validate_job(job, session_hash)
        if bound is not None:
            _fit_bound(bound, sampler, job_id=job_id)
            nodes, edges = bound.node_ids, bound.edges
            h_arr = bound.h_milli / 1000.0
            j_arr = bound.j_milli / 1000.0
        else:
            nodes, h_arr, edges, j_arr = _resolve_problem(
                ising,
                [v / 1000.0 for v in h_milli],
                [v / 1000.0 for v in j_milli],
                session_nodes,
                session_edges,
                job_id=job_id,
            )
        warm_start = _resolve_warm_start(
            ising, len(nodes), session_defaults, job_id=job_id
        )
    except _Rejected as exc:
        return _reject(job_id, exc.reason)

    num_reads, anneal_time_us, num_sweeps = sampling_params(
        ising, session_target, session_sweeps, session_defaults
    )
    # Passed only when the job carries one, so a sampler double written before
    # warm starts existed still serves every cold job.
    warm_kwargs: Dict[str, Any] = {} if warm_start is None else {"warm_start": warm_start}
    try:
        result: SampleResult = sampler.sample(
            nodes,
            h_arr,
            edges,
            j_arr,
            num_reads=num_reads,
            # 0 means the solver's own default anneal.
            anneal_time_us=anneal_time_us or None,
            # Use job_id bytes as the defect-clamp seed when present.
            nonce_seed=bytes(job_id) if job_id else None,
            label=f"quip-{job_id.hex()[:8] if job_id else 'job'}",
            # The handle a coordinator Cancel reaches this submission by. The
            # session loop cancels by job id, so the seed cannot double as it:
            # a job with no defects is given no seed at all.
            cancel_key=bytes(job_id) if job_id else None,
            **warm_kwargs,
        )
    except ScheduleError as exc:
        # The job asked for an anneal this chip cannot run. Resending it
        # changes nothing, so it is not the transient OVERLOADED below.
        logger.warning("job %s: %s; rejecting MALFORMED", job_id.hex(), exc)
        return _reject(job_id, miner_pb2.MALFORMED)
    except OffChipError as exc:
        # A graph that does not fit this chip never will, so the coordinator
        # must route it elsewhere rather than resend it here. Expected input,
        # so no traceback.
        logger.warning(
            "job %s: %s; rejecting TOPOLOGY_MISMATCH", job_id.hex(), exc
        )
        return _reject(job_id, miner_pb2.TOPOLOGY_MISMATCH)
    except Exception as exc:
        if is_solver_offline(exc):
            raise SolverUnavailable(job_id) from exc
        # Ocean raises many exception types (Leap auth, network), and a job
        # worker's exception would otherwise die inside a discarded pool
        # Future: no Result, no Reject, a coordinator credit consumed forever,
        # and nothing in the log. Answer the job instead: OVERLOADED marks the
        # failure transient — the coordinator may resend elsewhere or later —
        # and the traceback reaches the operator.
        logger.exception(
            "job %s: sampler raised; rejecting OVERLOADED", job_id.hex()
        )
        return _reject(job_id, miner_pb2.OVERLOADED)
    if bound is not None:
        return _build_family_result(job_id, bound, result, num_sweeps, postprocess)
    return _build_result(job_id, nodes, result, num_sweeps)
