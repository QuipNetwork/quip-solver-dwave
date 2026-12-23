from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import Any as _Any, ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Backend(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    BACKEND_UNSPECIFIED: _ClassVar[Backend]
    BACKEND_CPU: _ClassVar[Backend]
    BACKEND_CUDA: _ClassVar[Backend]
    BACKEND_METAL: _ClassVar[Backend]
    BACKEND_ANE: _ClassVar[Backend]
    BACKEND_DWAVE_QPU: _ClassVar[Backend]
    BACKEND_EXEC: _ClassVar[Backend]
    BACKEND_MOCK: _ClassVar[Backend]

class Algorithm(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ALGORITHM_UNSPECIFIED: _ClassVar[Algorithm]
    ALGORITHM_SA: _ClassVar[Algorithm]
    ALGORITHM_GIBBS: _ClassVar[Algorithm]
    ALGORITHM_QUANTUM_ANNEAL: _ClassVar[Algorithm]
    ALGORITHM_FSA: _ClassVar[Algorithm]
    ALGORITHM_MSA: _ClassVar[Algorithm]
    ALGORITHM_FLATIRON: _ClassVar[Algorithm]
    ALGORITHM_MPS: _ClassVar[Algorithm]
    ALGORITHM_MFA: _ClassVar[Algorithm]
    ALGORITHM_SB: _ClassVar[Algorithm]
    ALGORITHM_BSB: _ClassVar[Algorithm]
    ALGORITHM_GBSB: _ClassVar[Algorithm]
    ALGORITHM_GDSB: _ClassVar[Algorithm]
    ALGORITHM_GGDSB: _ClassVar[Algorithm]
    ALGORITHM_HBSB: _ClassVar[Algorithm]
    ALGORITHM_HDSB: _ClassVar[Algorithm]
    ALGORITHM_SBQA: _ClassVar[Algorithm]
    ALGORITHM_TEDSB: _ClassVar[Algorithm]
    ALGORITHM_EXTERNAL: _ClassVar[Algorithm]
    ALGORITHM_OTSUKA: _ClassVar[Algorithm]
    ALGORITHM_SAT: _ClassVar[Algorithm]
    ALGORITHM_GREEDY: _ClassVar[Algorithm]
    ALGORITHM_PAIR_WORM: _ClassVar[Algorithm]
    ALGORITHM_WEIGHTED_DIMER: _ClassVar[Algorithm]
    ALGORITHM_FLOW: _ClassVar[Algorithm]
    ALGORITHM_TILE_WORM: _ClassVar[Algorithm]
    ALGORITHM_GADGET_REPAIR: _ClassVar[Algorithm]
    ALGORITHM_ROUTING: _ClassVar[Algorithm]
    ALGORITHM_FLOW_LOOPS: _ClassVar[Algorithm]
    ALGORITHM_DIPOLAR: _ClassVar[Algorithm]

class CoefficientEncoding(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    COEFFICIENT_ENCODING_UNSPECIFIED: _ClassVar[CoefficientEncoding]
    COEFFICIENT_ENCODING_I32: _ClassVar[CoefficientEncoding]
    COEFFICIENT_ENCODING_I16: _ClassVar[CoefficientEncoding]
    COEFFICIENT_ENCODING_I8: _ClassVar[CoefficientEncoding]
    COEFFICIENT_ENCODING_F16: _ClassVar[CoefficientEncoding]
    COEFFICIENT_ENCODING_F32: _ClassVar[CoefficientEncoding]
    COEFFICIENT_ENCODING_F64: _ClassVar[CoefficientEncoding]

class GeneratorAlgorithm(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    GENERATOR_ALGORITHM_UNSPECIFIED: _ClassVar[GeneratorAlgorithm]
    GENERATOR_ALGORITHM_BLAKE3_CHACHA8_V1: _ClassVar[GeneratorAlgorithm]
    GENERATOR_ALGORITHM_FAMILY_CHACHA8_V1: _ClassVar[GeneratorAlgorithm]

class JobKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    JOB_KIND_UNSPECIFIED: _ClassVar[JobKind]
    ISING_SAMPLE: _ClassVar[JobKind]
    GATE_CIRCUIT: _ClassVar[JobKind]
    ISING_GENERATE: _ClassVar[JobKind]
    IQM_SAMPLE: _ClassVar[JobKind]

class RejectReason(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    REJECT_REASON_UNSPECIFIED: _ClassVar[RejectReason]
    UNSUPPORTED_KIND: _ClassVar[RejectReason]
    TOO_LARGE: _ClassVar[RejectReason]
    EXPIRED: _ClassVar[RejectReason]
    OVERLOADED: _ClassVar[RejectReason]
    SHUTTING_DOWN: _ClassVar[RejectReason]
    MALFORMED: _ClassVar[RejectReason]
    TOPOLOGY_MISMATCH: _ClassVar[RejectReason]
    TOPOLOGY_MISSING: _ClassVar[RejectReason]
    TARGET_MISSING: _ClassVar[RejectReason]
    FAMILY_UNSUPPORTED: _ClassVar[RejectReason]
    NO_SOLUTION: _ClassVar[RejectReason]

class BetaSchedule(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    BETA_SCHEDULE_UNSPECIFIED: _ClassVar[BetaSchedule]
    BETA_SCHEDULE_GEOMETRIC: _ClassVar[BetaSchedule]
    BETA_SCHEDULE_LINEAR: _ClassVar[BetaSchedule]

class OptionType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    OPTION_TYPE_UNSPECIFIED: _ClassVar[OptionType]
    OPTION_TYPE_BOOL: _ClassVar[OptionType]
    OPTION_TYPE_INT: _ClassVar[OptionType]
    OPTION_TYPE_NUMBER: _ClassVar[OptionType]
    OPTION_TYPE_STRING: _ClassVar[OptionType]

class CalibrateOutcome(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    CALIBRATE_OUTCOME_UNSPECIFIED: _ClassVar[CalibrateOutcome]
    CALIBRATE_OUTCOME_DONE: _ClassVar[CalibrateOutcome]
    CALIBRATE_OUTCOME_FAILED: _ClassVar[CalibrateOutcome]
    CALIBRATE_OUTCOME_DEADLINE_PASSED: _ClassVar[CalibrateOutcome]
BACKEND_UNSPECIFIED: Backend
BACKEND_CPU: Backend
BACKEND_CUDA: Backend
BACKEND_METAL: Backend
BACKEND_ANE: Backend
BACKEND_DWAVE_QPU: Backend
BACKEND_EXEC: Backend
BACKEND_MOCK: Backend
ALGORITHM_UNSPECIFIED: Algorithm
ALGORITHM_SA: Algorithm
ALGORITHM_GIBBS: Algorithm
ALGORITHM_QUANTUM_ANNEAL: Algorithm
ALGORITHM_FSA: Algorithm
ALGORITHM_MSA: Algorithm
ALGORITHM_FLATIRON: Algorithm
ALGORITHM_MPS: Algorithm
ALGORITHM_MFA: Algorithm
ALGORITHM_SB: Algorithm
ALGORITHM_BSB: Algorithm
ALGORITHM_GBSB: Algorithm
ALGORITHM_GDSB: Algorithm
ALGORITHM_GGDSB: Algorithm
ALGORITHM_HBSB: Algorithm
ALGORITHM_HDSB: Algorithm
ALGORITHM_SBQA: Algorithm
ALGORITHM_TEDSB: Algorithm
ALGORITHM_EXTERNAL: Algorithm
ALGORITHM_OTSUKA: Algorithm
ALGORITHM_SAT: Algorithm
ALGORITHM_GREEDY: Algorithm
ALGORITHM_PAIR_WORM: Algorithm
ALGORITHM_WEIGHTED_DIMER: Algorithm
ALGORITHM_FLOW: Algorithm
ALGORITHM_TILE_WORM: Algorithm
ALGORITHM_GADGET_REPAIR: Algorithm
ALGORITHM_ROUTING: Algorithm
ALGORITHM_FLOW_LOOPS: Algorithm
ALGORITHM_DIPOLAR: Algorithm
COEFFICIENT_ENCODING_UNSPECIFIED: CoefficientEncoding
COEFFICIENT_ENCODING_I32: CoefficientEncoding
COEFFICIENT_ENCODING_I16: CoefficientEncoding
COEFFICIENT_ENCODING_I8: CoefficientEncoding
COEFFICIENT_ENCODING_F16: CoefficientEncoding
COEFFICIENT_ENCODING_F32: CoefficientEncoding
COEFFICIENT_ENCODING_F64: CoefficientEncoding
GENERATOR_ALGORITHM_UNSPECIFIED: GeneratorAlgorithm
GENERATOR_ALGORITHM_BLAKE3_CHACHA8_V1: GeneratorAlgorithm
GENERATOR_ALGORITHM_FAMILY_CHACHA8_V1: GeneratorAlgorithm
JOB_KIND_UNSPECIFIED: JobKind
ISING_SAMPLE: JobKind
GATE_CIRCUIT: JobKind
ISING_GENERATE: JobKind
IQM_SAMPLE: JobKind
REJECT_REASON_UNSPECIFIED: RejectReason
UNSUPPORTED_KIND: RejectReason
TOO_LARGE: RejectReason
EXPIRED: RejectReason
OVERLOADED: RejectReason
SHUTTING_DOWN: RejectReason
MALFORMED: RejectReason
TOPOLOGY_MISMATCH: RejectReason
TOPOLOGY_MISSING: RejectReason
TARGET_MISSING: RejectReason
FAMILY_UNSUPPORTED: RejectReason
NO_SOLUTION: RejectReason
BETA_SCHEDULE_UNSPECIFIED: BetaSchedule
BETA_SCHEDULE_GEOMETRIC: BetaSchedule
BETA_SCHEDULE_LINEAR: BetaSchedule
OPTION_TYPE_UNSPECIFIED: OptionType
OPTION_TYPE_BOOL: OptionType
OPTION_TYPE_INT: OptionType
OPTION_TYPE_NUMBER: OptionType
OPTION_TYPE_STRING: OptionType
CALIBRATE_OUTCOME_UNSPECIFIED: CalibrateOutcome
CALIBRATE_OUTCOME_DONE: CalibrateOutcome
CALIBRATE_OUTCOME_FAILED: CalibrateOutcome
CALIBRATE_OUTCOME_DEADLINE_PASSED: CalibrateOutcome

class MinerMsg(_message.Message):
    __slots__ = ("hello", "ready", "job_request", "result", "reject", "status", "fatal", "capabilities", "lease_done", "calibrate_done")
    HELLO_FIELD_NUMBER: _ClassVar[int]
    READY_FIELD_NUMBER: _ClassVar[int]
    JOB_REQUEST_FIELD_NUMBER: _ClassVar[int]
    RESULT_FIELD_NUMBER: _ClassVar[int]
    REJECT_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    FATAL_FIELD_NUMBER: _ClassVar[int]
    CAPABILITIES_FIELD_NUMBER: _ClassVar[int]
    LEASE_DONE_FIELD_NUMBER: _ClassVar[int]
    CALIBRATE_DONE_FIELD_NUMBER: _ClassVar[int]
    hello: Hello
    ready: Ready
    job_request: JobRequest
    result: Result
    reject: Reject
    status: Status
    fatal: Fatal
    capabilities: Capabilities
    lease_done: LeaseDone
    calibrate_done: CalibrateDone
    def __init__(self, hello: _Optional[_Union[Hello, _Mapping[_Any, _Any]]] = ..., ready: _Optional[_Union[Ready, _Mapping[_Any, _Any]]] = ..., job_request: _Optional[_Union[JobRequest, _Mapping[_Any, _Any]]] = ..., result: _Optional[_Union[Result, _Mapping[_Any, _Any]]] = ..., reject: _Optional[_Union[Reject, _Mapping[_Any, _Any]]] = ..., status: _Optional[_Union[Status, _Mapping[_Any, _Any]]] = ..., fatal: _Optional[_Union[Fatal, _Mapping[_Any, _Any]]] = ..., capabilities: _Optional[_Union[Capabilities, _Mapping[_Any, _Any]]] = ..., lease_done: _Optional[_Union[LeaseDone, _Mapping[_Any, _Any]]] = ..., calibrate_done: _Optional[_Union[CalibrateDone, _Mapping[_Any, _Any]]] = ...) -> None: ...

class CoordMsg(_message.Message):
    __slots__ = ("welcome", "configure", "topology", "job", "cancel", "ping", "shutdown", "set_target", "get_capabilities", "calibrate")
    WELCOME_FIELD_NUMBER: _ClassVar[int]
    CONFIGURE_FIELD_NUMBER: _ClassVar[int]
    TOPOLOGY_FIELD_NUMBER: _ClassVar[int]
    JOB_FIELD_NUMBER: _ClassVar[int]
    CANCEL_FIELD_NUMBER: _ClassVar[int]
    PING_FIELD_NUMBER: _ClassVar[int]
    SHUTDOWN_FIELD_NUMBER: _ClassVar[int]
    SET_TARGET_FIELD_NUMBER: _ClassVar[int]
    GET_CAPABILITIES_FIELD_NUMBER: _ClassVar[int]
    CALIBRATE_FIELD_NUMBER: _ClassVar[int]
    welcome: Welcome
    configure: Configure
    topology: Topology
    job: Job
    cancel: Cancel
    ping: Ping
    shutdown: Shutdown
    set_target: SetTarget
    get_capabilities: GetCapabilities
    calibrate: Calibrate
    def __init__(self, welcome: _Optional[_Union[Welcome, _Mapping[_Any, _Any]]] = ..., configure: _Optional[_Union[Configure, _Mapping[_Any, _Any]]] = ..., topology: _Optional[_Union[Topology, _Mapping[_Any, _Any]]] = ..., job: _Optional[_Union[Job, _Mapping[_Any, _Any]]] = ..., cancel: _Optional[_Union[Cancel, _Mapping[_Any, _Any]]] = ..., ping: _Optional[_Union[Ping, _Mapping[_Any, _Any]]] = ..., shutdown: _Optional[_Union[Shutdown, _Mapping[_Any, _Any]]] = ..., set_target: _Optional[_Union[SetTarget, _Mapping[_Any, _Any]]] = ..., get_capabilities: _Optional[_Union[GetCapabilities, _Mapping[_Any, _Any]]] = ..., calibrate: _Optional[_Union[Calibrate, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Hello(_message.Message):
    __slots__ = ("miner_id", "session_token", "capabilities")
    MINER_ID_FIELD_NUMBER: _ClassVar[int]
    SESSION_TOKEN_FIELD_NUMBER: _ClassVar[int]
    CAPABILITIES_FIELD_NUMBER: _ClassVar[int]
    miner_id: str
    session_token: str
    capabilities: Capabilities
    def __init__(self, miner_id: _Optional[str] = ..., session_token: _Optional[str] = ..., capabilities: _Optional[_Union[Capabilities, _Mapping[_Any, _Any]]] = ...) -> None: ...

class Welcome(_message.Message):
    __slots__ = ("protocol_version",)
    PROTOCOL_VERSION_FIELD_NUMBER: _ClassVar[int]
    protocol_version: int
    def __init__(self, protocol_version: _Optional[int] = ...) -> None: ...

class Configure(_message.Message):
    __slots__ = ("queue_depth", "idle_timeout_s", "heartbeat_s", "reconnect_window_s", "backend_toml", "beta_range", "beta_schedule")
    QUEUE_DEPTH_FIELD_NUMBER: _ClassVar[int]
    IDLE_TIMEOUT_S_FIELD_NUMBER: _ClassVar[int]
    HEARTBEAT_S_FIELD_NUMBER: _ClassVar[int]
    RECONNECT_WINDOW_S_FIELD_NUMBER: _ClassVar[int]
    BACKEND_TOML_FIELD_NUMBER: _ClassVar[int]
    BETA_RANGE_FIELD_NUMBER: _ClassVar[int]
    BETA_SCHEDULE_FIELD_NUMBER: _ClassVar[int]
    queue_depth: int
    idle_timeout_s: int
    heartbeat_s: int
    reconnect_window_s: int
    backend_toml: str
    beta_range: BetaRange
    beta_schedule: BetaSchedule
    def __init__(self, queue_depth: _Optional[int] = ..., idle_timeout_s: _Optional[int] = ..., heartbeat_s: _Optional[int] = ..., reconnect_window_s: _Optional[int] = ..., backend_toml: _Optional[str] = ..., beta_range: _Optional[_Union[BetaRange, _Mapping[_Any, _Any]]] = ..., beta_schedule: _Optional[_Union[BetaSchedule, str]] = ...) -> None: ...

class BetaRange(_message.Message):
    __slots__ = ("hot", "cold")
    HOT_FIELD_NUMBER: _ClassVar[int]
    COLD_FIELD_NUMBER: _ClassVar[int]
    hot: float
    cold: float
    def __init__(self, hot: _Optional[float] = ..., cold: _Optional[float] = ...) -> None: ...

class Ready(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class Topology(_message.Message):
    __slots__ = ("hash", "nodes", "edges", "allowed_h_milli", "allowed_j_milli")
    HASH_FIELD_NUMBER: _ClassVar[int]
    NODES_FIELD_NUMBER: _ClassVar[int]
    EDGES_FIELD_NUMBER: _ClassVar[int]
    ALLOWED_H_MILLI_FIELD_NUMBER: _ClassVar[int]
    ALLOWED_J_MILLI_FIELD_NUMBER: _ClassVar[int]
    hash: bytes
    nodes: _containers.RepeatedScalarFieldContainer[int]
    edges: EdgeList
    allowed_h_milli: _containers.RepeatedScalarFieldContainer[int]
    allowed_j_milli: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, hash: _Optional[bytes] = ..., nodes: _Optional[_Iterable[int]] = ..., edges: _Optional[_Union[EdgeList, _Mapping[_Any, _Any]]] = ..., allowed_h_milli: _Optional[_Iterable[int]] = ..., allowed_j_milli: _Optional[_Iterable[int]] = ...) -> None: ...

class SetTarget(_message.Message):
    __slots__ = ("max_energy_milli", "min_solutions", "min_diversity_milli", "num_reads", "num_sweeps", "anneal_time_us", "max_proof_solutions")
    MAX_ENERGY_MILLI_FIELD_NUMBER: _ClassVar[int]
    MIN_SOLUTIONS_FIELD_NUMBER: _ClassVar[int]
    MIN_DIVERSITY_MILLI_FIELD_NUMBER: _ClassVar[int]
    NUM_READS_FIELD_NUMBER: _ClassVar[int]
    NUM_SWEEPS_FIELD_NUMBER: _ClassVar[int]
    ANNEAL_TIME_US_FIELD_NUMBER: _ClassVar[int]
    MAX_PROOF_SOLUTIONS_FIELD_NUMBER: _ClassVar[int]
    max_energy_milli: int
    min_solutions: int
    min_diversity_milli: int
    num_reads: int
    num_sweeps: int
    anneal_time_us: int
    max_proof_solutions: int
    def __init__(self, max_energy_milli: _Optional[int] = ..., min_solutions: _Optional[int] = ..., min_diversity_milli: _Optional[int] = ..., num_reads: _Optional[int] = ..., num_sweeps: _Optional[int] = ..., anneal_time_us: _Optional[int] = ..., max_proof_solutions: _Optional[int] = ...) -> None: ...

class EdgeList(_message.Message):
    __slots__ = ("u", "v")
    U_FIELD_NUMBER: _ClassVar[int]
    V_FIELD_NUMBER: _ClassVar[int]
    u: _containers.RepeatedScalarFieldContainer[int]
    v: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, u: _Optional[_Iterable[int]] = ..., v: _Optional[_Iterable[int]] = ...) -> None: ...

class IsingProblem(_message.Message):
    __slots__ = ("topology_hash", "edges", "encoding", "scale", "h", "j", "family", "num_reads", "num_sweeps", "anneal_time_us", "initial_spins", "start_beta_milli", "reversal_s_milli", "reversal_pause_us", "beta_range", "beta_schedule")
    TOPOLOGY_HASH_FIELD_NUMBER: _ClassVar[int]
    EDGES_FIELD_NUMBER: _ClassVar[int]
    ENCODING_FIELD_NUMBER: _ClassVar[int]
    SCALE_FIELD_NUMBER: _ClassVar[int]
    H_FIELD_NUMBER: _ClassVar[int]
    J_FIELD_NUMBER: _ClassVar[int]
    FAMILY_FIELD_NUMBER: _ClassVar[int]
    NUM_READS_FIELD_NUMBER: _ClassVar[int]
    NUM_SWEEPS_FIELD_NUMBER: _ClassVar[int]
    ANNEAL_TIME_US_FIELD_NUMBER: _ClassVar[int]
    INITIAL_SPINS_FIELD_NUMBER: _ClassVar[int]
    START_BETA_MILLI_FIELD_NUMBER: _ClassVar[int]
    REVERSAL_S_MILLI_FIELD_NUMBER: _ClassVar[int]
    REVERSAL_PAUSE_US_FIELD_NUMBER: _ClassVar[int]
    BETA_RANGE_FIELD_NUMBER: _ClassVar[int]
    BETA_SCHEDULE_FIELD_NUMBER: _ClassVar[int]
    topology_hash: bytes
    edges: EdgeList
    encoding: CoefficientEncoding
    scale: int
    h: bytes
    j: bytes
    family: FamilyBinding
    num_reads: int
    num_sweeps: int
    anneal_time_us: int
    initial_spins: _containers.RepeatedScalarFieldContainer[bytes]
    start_beta_milli: int
    reversal_s_milli: int
    reversal_pause_us: int
    beta_range: BetaRange
    beta_schedule: BetaSchedule
    def __init__(self, topology_hash: _Optional[bytes] = ..., edges: _Optional[_Union[EdgeList, _Mapping[_Any, _Any]]] = ..., encoding: _Optional[_Union[CoefficientEncoding, str]] = ..., scale: _Optional[int] = ..., h: _Optional[bytes] = ..., j: _Optional[bytes] = ..., family: _Optional[_Union[FamilyBinding, _Mapping[_Any, _Any]]] = ..., num_reads: _Optional[int] = ..., num_sweeps: _Optional[int] = ..., anneal_time_us: _Optional[int] = ..., initial_spins: _Optional[_Iterable[bytes]] = ..., start_beta_milli: _Optional[int] = ..., reversal_s_milli: _Optional[int] = ..., reversal_pause_us: _Optional[int] = ..., beta_range: _Optional[_Union[BetaRange, _Mapping[_Any, _Any]]] = ..., beta_schedule: _Optional[_Union[BetaSchedule, str]] = ...) -> None: ...

class IqmProblem(_message.Message):
    __slots__ = ("edges", "upper_bounds", "encoding", "scale", "h", "j", "num_reads", "num_sweeps")
    EDGES_FIELD_NUMBER: _ClassVar[int]
    UPPER_BOUNDS_FIELD_NUMBER: _ClassVar[int]
    ENCODING_FIELD_NUMBER: _ClassVar[int]
    SCALE_FIELD_NUMBER: _ClassVar[int]
    H_FIELD_NUMBER: _ClassVar[int]
    J_FIELD_NUMBER: _ClassVar[int]
    NUM_READS_FIELD_NUMBER: _ClassVar[int]
    NUM_SWEEPS_FIELD_NUMBER: _ClassVar[int]
    edges: EdgeList
    upper_bounds: _containers.RepeatedScalarFieldContainer[int]
    encoding: CoefficientEncoding
    scale: int
    h: bytes
    j: bytes
    num_reads: int
    num_sweeps: int
    def __init__(self, edges: _Optional[_Union[EdgeList, _Mapping[_Any, _Any]]] = ..., upper_bounds: _Optional[_Iterable[int]] = ..., encoding: _Optional[_Union[CoefficientEncoding, str]] = ..., scale: _Optional[int] = ..., h: _Optional[bytes] = ..., j: _Optional[bytes] = ..., num_reads: _Optional[int] = ..., num_sweeps: _Optional[int] = ...) -> None: ...

class Provenance(_message.Message):
    __slots__ = ("is_pow", "order_id")
    IS_POW_FIELD_NUMBER: _ClassVar[int]
    ORDER_ID_FIELD_NUMBER: _ClassVar[int]
    is_pow: bool
    order_id: bytes
    def __init__(self, is_pow: _Optional[bool] = ..., order_id: _Optional[bytes] = ...) -> None: ...

class Job(_message.Message):
    __slots__ = ("job_id", "kind", "generation", "deadline_ms", "ising", "provenance", "generator", "iqm")
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    GENERATION_FIELD_NUMBER: _ClassVar[int]
    DEADLINE_MS_FIELD_NUMBER: _ClassVar[int]
    ISING_FIELD_NUMBER: _ClassVar[int]
    PROVENANCE_FIELD_NUMBER: _ClassVar[int]
    GENERATOR_FIELD_NUMBER: _ClassVar[int]
    IQM_FIELD_NUMBER: _ClassVar[int]
    job_id: bytes
    kind: JobKind
    generation: int
    deadline_ms: int
    ising: IsingProblem
    provenance: Provenance
    generator: IsingProblemGenerator
    iqm: IqmProblem
    def __init__(self, job_id: _Optional[bytes] = ..., kind: _Optional[_Union[JobKind, str]] = ..., generation: _Optional[int] = ..., deadline_ms: _Optional[int] = ..., ising: _Optional[_Union[IsingProblem, _Mapping[_Any, _Any]]] = ..., provenance: _Optional[_Union[Provenance, _Mapping[_Any, _Any]]] = ..., generator: _Optional[_Union[IsingProblemGenerator, _Mapping[_Any, _Any]]] = ..., iqm: _Optional[_Union[IqmProblem, _Mapping[_Any, _Any]]] = ...) -> None: ...

class JobRequest(_message.Message):
    __slots__ = ("credits",)
    CREDITS_FIELD_NUMBER: _ClassVar[int]
    credits: int
    def __init__(self, credits: _Optional[int] = ...) -> None: ...

class Cancel(_message.Message):
    __slots__ = ("max_generation",)
    MAX_GENERATION_FIELD_NUMBER: _ClassVar[int]
    max_generation: int
    def __init__(self, max_generation: _Optional[int] = ...) -> None: ...

class Ping(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class Shutdown(_message.Message):
    __slots__ = ("grace_ms",)
    GRACE_MS_FIELD_NUMBER: _ClassVar[int]
    grace_ms: int
    def __init__(self, grace_ms: _Optional[int] = ...) -> None: ...

class Solution(_message.Message):
    __slots__ = ("energy_milli", "spins", "values")
    ENERGY_MILLI_FIELD_NUMBER: _ClassVar[int]
    SPINS_FIELD_NUMBER: _ClassVar[int]
    VALUES_FIELD_NUMBER: _ClassVar[int]
    energy_milli: int
    spins: bytes
    values: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, energy_milli: _Optional[int] = ..., spins: _Optional[bytes] = ..., values: _Optional[_Iterable[int]] = ...) -> None: ...

class SamplerMeta(_message.Message):
    __slots__ = ("reads", "sweeps", "device_access_time_us", "qpu_access_us", "extra")
    class ExtraEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    READS_FIELD_NUMBER: _ClassVar[int]
    SWEEPS_FIELD_NUMBER: _ClassVar[int]
    DEVICE_ACCESS_TIME_US_FIELD_NUMBER: _ClassVar[int]
    QPU_ACCESS_US_FIELD_NUMBER: _ClassVar[int]
    EXTRA_FIELD_NUMBER: _ClassVar[int]
    reads: int
    sweeps: int
    device_access_time_us: int
    qpu_access_us: int
    extra: _containers.ScalarMap[str, str]
    def __init__(self, reads: _Optional[int] = ..., sweeps: _Optional[int] = ..., device_access_time_us: _Optional[int] = ..., qpu_access_us: _Optional[int] = ..., extra: _Optional[_Mapping[str, str]] = ...) -> None: ...

class Result(_message.Message):
    __slots__ = ("job_id", "solutions", "meta", "salt", "nonce")
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    SOLUTIONS_FIELD_NUMBER: _ClassVar[int]
    META_FIELD_NUMBER: _ClassVar[int]
    SALT_FIELD_NUMBER: _ClassVar[int]
    NONCE_FIELD_NUMBER: _ClassVar[int]
    job_id: bytes
    solutions: _containers.RepeatedCompositeFieldContainer[Solution]
    meta: SamplerMeta
    salt: bytes
    nonce: bytes
    def __init__(self, job_id: _Optional[bytes] = ..., solutions: _Optional[_Iterable[_Union[Solution, _Mapping[_Any, _Any]]]] = ..., meta: _Optional[_Union[SamplerMeta, _Mapping[_Any, _Any]]] = ..., salt: _Optional[bytes] = ..., nonce: _Optional[bytes] = ...) -> None: ...

class Reject(_message.Message):
    __slots__ = ("job_id", "reason")
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    job_id: bytes
    reason: RejectReason
    def __init__(self, job_id: _Optional[bytes] = ..., reason: _Optional[_Union[RejectReason, str]] = ...) -> None: ...

class Status(_message.Message):
    __slots__ = ("miner_id", "utilization", "jobs_done", "abandoned_generation", "sampler_stats", "headroom", "limit_reached")
    class SamplerStatsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    MINER_ID_FIELD_NUMBER: _ClassVar[int]
    UTILIZATION_FIELD_NUMBER: _ClassVar[int]
    JOBS_DONE_FIELD_NUMBER: _ClassVar[int]
    ABANDONED_GENERATION_FIELD_NUMBER: _ClassVar[int]
    SAMPLER_STATS_FIELD_NUMBER: _ClassVar[int]
    HEADROOM_FIELD_NUMBER: _ClassVar[int]
    LIMIT_REACHED_FIELD_NUMBER: _ClassVar[int]
    miner_id: str
    utilization: float
    jobs_done: int
    abandoned_generation: int
    sampler_stats: _containers.ScalarMap[str, str]
    headroom: float
    limit_reached: bool
    def __init__(self, miner_id: _Optional[str] = ..., utilization: _Optional[float] = ..., jobs_done: _Optional[int] = ..., abandoned_generation: _Optional[int] = ..., sampler_stats: _Optional[_Mapping[str, str]] = ..., headroom: _Optional[float] = ..., limit_reached: _Optional[bool] = ...) -> None: ...

class Fatal(_message.Message):
    __slots__ = ("exit_code", "reason", "restart_required")
    EXIT_CODE_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    RESTART_REQUIRED_FIELD_NUMBER: _ClassVar[int]
    exit_code: int
    reason: str
    restart_required: bool
    def __init__(self, exit_code: _Optional[int] = ..., reason: _Optional[str] = ..., restart_required: _Optional[bool] = ...) -> None: ...

class GetCapabilities(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class Capabilities(_message.Message):
    __slots__ = ("supported_kinds", "max_nodes", "max_edges", "features", "protocol_version", "stream_width", "native_topology_hash", "encodings", "generators", "backend", "algorithm", "max_degree", "max_local_field_milli", "exact_resolution_milli", "solver_id", "generated_families", "accepted_families", "solve_options")
    SUPPORTED_KINDS_FIELD_NUMBER: _ClassVar[int]
    MAX_NODES_FIELD_NUMBER: _ClassVar[int]
    MAX_EDGES_FIELD_NUMBER: _ClassVar[int]
    FEATURES_FIELD_NUMBER: _ClassVar[int]
    PROTOCOL_VERSION_FIELD_NUMBER: _ClassVar[int]
    STREAM_WIDTH_FIELD_NUMBER: _ClassVar[int]
    NATIVE_TOPOLOGY_HASH_FIELD_NUMBER: _ClassVar[int]
    ENCODINGS_FIELD_NUMBER: _ClassVar[int]
    GENERATORS_FIELD_NUMBER: _ClassVar[int]
    BACKEND_FIELD_NUMBER: _ClassVar[int]
    ALGORITHM_FIELD_NUMBER: _ClassVar[int]
    MAX_DEGREE_FIELD_NUMBER: _ClassVar[int]
    MAX_LOCAL_FIELD_MILLI_FIELD_NUMBER: _ClassVar[int]
    EXACT_RESOLUTION_MILLI_FIELD_NUMBER: _ClassVar[int]
    SOLVER_ID_FIELD_NUMBER: _ClassVar[int]
    GENERATED_FAMILIES_FIELD_NUMBER: _ClassVar[int]
    ACCEPTED_FAMILIES_FIELD_NUMBER: _ClassVar[int]
    SOLVE_OPTIONS_FIELD_NUMBER: _ClassVar[int]
    supported_kinds: _containers.RepeatedScalarFieldContainer[JobKind]
    max_nodes: int
    max_edges: int
    features: _containers.RepeatedScalarFieldContainer[str]
    protocol_version: int
    stream_width: int
    native_topology_hash: bytes
    encodings: _containers.RepeatedScalarFieldContainer[CoefficientEncoding]
    generators: _containers.RepeatedScalarFieldContainer[GeneratorAlgorithm]
    backend: Backend
    algorithm: Algorithm
    max_degree: int
    max_local_field_milli: int
    exact_resolution_milli: int
    solver_id: str
    generated_families: _containers.RepeatedCompositeFieldContainer[FamilySupport]
    accepted_families: _containers.RepeatedCompositeFieldContainer[FamilySupport]
    solve_options: _containers.RepeatedCompositeFieldContainer[SolveOption]
    def __init__(self, supported_kinds: _Optional[_Iterable[_Union[JobKind, str]]] = ..., max_nodes: _Optional[int] = ..., max_edges: _Optional[int] = ..., features: _Optional[_Iterable[str]] = ..., protocol_version: _Optional[int] = ..., stream_width: _Optional[int] = ..., native_topology_hash: _Optional[bytes] = ..., encodings: _Optional[_Iterable[_Union[CoefficientEncoding, str]]] = ..., generators: _Optional[_Iterable[_Union[GeneratorAlgorithm, str]]] = ..., backend: _Optional[_Union[Backend, str]] = ..., algorithm: _Optional[_Union[Algorithm, str]] = ..., max_degree: _Optional[int] = ..., max_local_field_milli: _Optional[int] = ..., exact_resolution_milli: _Optional[int] = ..., solver_id: _Optional[str] = ..., generated_families: _Optional[_Iterable[_Union[FamilySupport, _Mapping[_Any, _Any]]]] = ..., accepted_families: _Optional[_Iterable[_Union[FamilySupport, _Mapping[_Any, _Any]]]] = ..., solve_options: _Optional[_Iterable[_Union[SolveOption, _Mapping[_Any, _Any]]]] = ...) -> None: ...

class SolveOption(_message.Message):
    __slots__ = ("name", "type")
    NAME_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    name: str
    type: OptionType
    def __init__(self, name: _Optional[str] = ..., type: _Optional[_Union[OptionType, str]] = ...) -> None: ...

class IsingProblemGenerator(_message.Message):
    __slots__ = ("algorithm", "topology_hash", "last_proof_block_hash", "miner_account", "base_salt", "salt_start", "salt_count", "family", "topology_order_digest")
    ALGORITHM_FIELD_NUMBER: _ClassVar[int]
    TOPOLOGY_HASH_FIELD_NUMBER: _ClassVar[int]
    LAST_PROOF_BLOCK_HASH_FIELD_NUMBER: _ClassVar[int]
    MINER_ACCOUNT_FIELD_NUMBER: _ClassVar[int]
    BASE_SALT_FIELD_NUMBER: _ClassVar[int]
    SALT_START_FIELD_NUMBER: _ClassVar[int]
    SALT_COUNT_FIELD_NUMBER: _ClassVar[int]
    FAMILY_FIELD_NUMBER: _ClassVar[int]
    TOPOLOGY_ORDER_DIGEST_FIELD_NUMBER: _ClassVar[int]
    algorithm: GeneratorAlgorithm
    topology_hash: bytes
    last_proof_block_hash: bytes
    miner_account: bytes
    base_salt: bytes
    salt_start: int
    salt_count: int
    family: FamilyDescriptor
    topology_order_digest: bytes
    def __init__(self, algorithm: _Optional[_Union[GeneratorAlgorithm, str]] = ..., topology_hash: _Optional[bytes] = ..., last_proof_block_hash: _Optional[bytes] = ..., miner_account: _Optional[bytes] = ..., base_salt: _Optional[bytes] = ..., salt_start: _Optional[int] = ..., salt_count: _Optional[int] = ..., family: _Optional[_Union[FamilyDescriptor, _Mapping[_Any, _Any]]] = ..., topology_order_digest: _Optional[bytes] = ...) -> None: ...

class Calibrate(_message.Message):
    __slots__ = ("family", "instances", "deadline_ms")
    FAMILY_FIELD_NUMBER: _ClassVar[int]
    INSTANCES_FIELD_NUMBER: _ClassVar[int]
    DEADLINE_MS_FIELD_NUMBER: _ClassVar[int]
    family: FamilyDescriptor
    instances: _containers.RepeatedCompositeFieldContainer[CalibrationInstance]
    deadline_ms: int
    def __init__(self, family: _Optional[_Union[FamilyDescriptor, _Mapping[_Any, _Any]]] = ..., instances: _Optional[_Iterable[_Union[CalibrationInstance, _Mapping[_Any, _Any]]]] = ..., deadline_ms: _Optional[int] = ...) -> None: ...

class CalibrationInstance(_message.Message):
    __slots__ = ("id", "nonce", "achieved_energy_milli", "max_energy_milli")
    ID_FIELD_NUMBER: _ClassVar[int]
    NONCE_FIELD_NUMBER: _ClassVar[int]
    ACHIEVED_ENERGY_MILLI_FIELD_NUMBER: _ClassVar[int]
    MAX_ENERGY_MILLI_FIELD_NUMBER: _ClassVar[int]
    id: str
    nonce: bytes
    achieved_energy_milli: int
    max_energy_milli: int
    def __init__(self, id: _Optional[str] = ..., nonce: _Optional[bytes] = ..., achieved_energy_milli: _Optional[int] = ..., max_energy_milli: _Optional[int] = ...) -> None: ...

class CalibrateDone(_message.Message):
    __slots__ = ("outcome", "summary")
    OUTCOME_FIELD_NUMBER: _ClassVar[int]
    SUMMARY_FIELD_NUMBER: _ClassVar[int]
    outcome: CalibrateOutcome
    summary: str
    def __init__(self, outcome: _Optional[_Union[CalibrateOutcome, str]] = ..., summary: _Optional[str] = ...) -> None: ...

class LeaseDone(_message.Message):
    __slots__ = ("job_id", "salts_done", "best_energy_milli")
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    SALTS_DONE_FIELD_NUMBER: _ClassVar[int]
    BEST_ENERGY_MILLI_FIELD_NUMBER: _ClassVar[int]
    job_id: bytes
    salts_done: int
    best_energy_milli: int
    def __init__(self, job_id: _Optional[bytes] = ..., salts_done: _Optional[int] = ..., best_energy_milli: _Optional[int] = ...) -> None: ...

class FamilyDescriptor(_message.Message):
    __slots__ = ("family_id", "revision", "params", "params_digest")
    FAMILY_ID_FIELD_NUMBER: _ClassVar[int]
    REVISION_FIELD_NUMBER: _ClassVar[int]
    PARAMS_FIELD_NUMBER: _ClassVar[int]
    PARAMS_DIGEST_FIELD_NUMBER: _ClassVar[int]
    family_id: str
    revision: int
    params: bytes
    params_digest: bytes
    def __init__(self, family_id: _Optional[str] = ..., revision: _Optional[int] = ..., params: _Optional[bytes] = ..., params_digest: _Optional[bytes] = ...) -> None: ...

class FamilyBinding(_message.Message):
    __slots__ = ("family", "nonce", "instance_digest", "metadata", "topology_order_digest", "node_ids", "offset_milli")
    FAMILY_FIELD_NUMBER: _ClassVar[int]
    NONCE_FIELD_NUMBER: _ClassVar[int]
    INSTANCE_DIGEST_FIELD_NUMBER: _ClassVar[int]
    METADATA_FIELD_NUMBER: _ClassVar[int]
    TOPOLOGY_ORDER_DIGEST_FIELD_NUMBER: _ClassVar[int]
    NODE_IDS_FIELD_NUMBER: _ClassVar[int]
    OFFSET_MILLI_FIELD_NUMBER: _ClassVar[int]
    family: FamilyDescriptor
    nonce: bytes
    instance_digest: bytes
    metadata: bytes
    topology_order_digest: bytes
    node_ids: _containers.RepeatedScalarFieldContainer[int]
    offset_milli: int
    def __init__(self, family: _Optional[_Union[FamilyDescriptor, _Mapping[_Any, _Any]]] = ..., nonce: _Optional[bytes] = ..., instance_digest: _Optional[bytes] = ..., metadata: _Optional[bytes] = ..., topology_order_digest: _Optional[bytes] = ..., node_ids: _Optional[_Iterable[int]] = ..., offset_milli: _Optional[int] = ...) -> None: ...

class FamilySupport(_message.Message):
    __slots__ = ("family_id", "revisions", "params_digests")
    FAMILY_ID_FIELD_NUMBER: _ClassVar[int]
    REVISIONS_FIELD_NUMBER: _ClassVar[int]
    PARAMS_DIGESTS_FIELD_NUMBER: _ClassVar[int]
    family_id: str
    revisions: _containers.RepeatedScalarFieldContainer[int]
    params_digests: _containers.RepeatedScalarFieldContainer[bytes]
    def __init__(self, family_id: _Optional[str] = ..., revisions: _Optional[_Iterable[int]] = ..., params_digests: _Optional[_Iterable[bytes]] = ...) -> None: ...
