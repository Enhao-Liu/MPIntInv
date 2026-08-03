"""Interval multiplicities from finite-grid filtration outputs.

This module implements the second step after interval candidate filtering:
evaluate the interval multiplicity formula only on retained candidates.  The
candidate generation code stays in ``finite_grid_interval_candidates.py``.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field, replace
import ctypes
import gc
import hashlib
from itertools import islice
import json
from multiprocessing import get_context
import os
from operator import index as integer_index
from pathlib import Path
import sys
from time import perf_counter
from typing import Callable, Iterable, Iterator, Mapping, Optional, Sequence, TextIO
import warnings

from finite_grid_interval_candidates import (
    CandidateGenerationLimitError,
    CandidateGenerationStats,
    CandidateParseError,
    GridBounds,
    GridPoint,
    IntervalCandidate,
    IntervalCandidateComputation,
    PathLike,
    ProjectiveTopToSinkIndex,
    ResolutionSupportData,
    _ConditionedIntervalSearchContext,
    _ADJACENT_SINK_BRIDGE_POLICY_VERSION,
    _MULTI_SINK_GEOMETRY_TRANSITION_POLICY_VERSION,
    _MULTI_SINK_RADICAL_STRIP_POLICY_VERSION,
    _SINGLE_SINK_GEOMETRY_POLICY_VERSION,
    _SINGLE_SINK_RADICAL_STRIP_POLICY_VERSION,
    _SOCLE_CONE_LARGE_COMPLETE_PATHS,
    _SOCLE_CONE_MINIMUM_WORK_RATIO,
    _SOCLE_CONE_POLICY_VERSION,
    _SOCLE_CONE_SMALL_COMPLETE_PATHS,
    _SourcePrefixComponent,
    _conditioned_single_sink_survivor_refinement_plan,
    _conditioned_source_prefix_groups,
    _refine_conditioned_source_prefix_components,
    _iter_conditioned_sink_antichains,
    _iter_intervals_for_sink_antichain,
    _interval_column_ranges,
    _parse_points_field,
    _parse_resolution_txt,
    _prepare_conditioned_interval_search,
    _prepare_conditioned_source_search,
    _require_compressed_grid,
    build_projective_top_to_sink_index,
    iter_intervals_from_supports,
    load_resolution_support_data,
)
from utils import Interval


_MIB = 1024 * 1024


def _normalize_gf2_sparse_rows(
    rows: Iterable[int],
    target_size: int,
    *,
    column_index: int,
) -> tuple[int, ...]:
    """Canonicalize sparse row entries using GF(2) parity, not set union."""

    support: set[int] = set()
    for raw_row in rows:
        row = int(raw_row)
        if row < 0 or row >= target_size:
            raise ValueError(
                f"Column {column_index} has row index {row}, "
                f"outside 0..{target_size - 1}."
            )
        if row in support:
            support.remove(row)
        else:
            support.add(row)
    return tuple(sorted(support))


def _byte_budget_from_environment(name: str, default: int) -> int:
    """Read a nonnegative byte budget, accepting optional binary-size suffixes."""

    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    normalized = raw_value.strip().lower().replace("_", "")
    suffixes = (
        ("gib", 1024**3),
        ("mib", 1024**2),
        ("kib", 1024),
        ("gb", 1000**3),
        ("mb", 1000**2),
        ("kb", 1000),
        ("b", 1),
    )
    multiplier = 1
    for suffix, candidate_multiplier in suffixes:
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)].strip()
            multiplier = candidate_multiplier
            break
    try:
        value = int(normalized) * multiplier
    except ValueError:
        warnings.warn(
            f"Ignoring invalid {name}={raw_value!r}; using {default} bytes.",
            RuntimeWarning,
            stacklevel=2,
        )
        return default
    if value < 0:
        warnings.warn(
            f"Ignoring negative {name}={raw_value!r}; using {default} bytes.",
            RuntimeWarning,
            stacklevel=2,
        )
        return default
    return value


def _nonnegative_integer_from_environment(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value.strip().replace("_", ""))
    except ValueError:
        warnings.warn(
            f"Ignoring invalid {name}={raw_value!r}; using {default}.",
            RuntimeWarning,
            stacklevel=2,
        )
        return default
    if value < 0:
        warnings.warn(
            f"Ignoring negative {name}={raw_value!r}; using {default}.",
            RuntimeWarning,
            stacklevel=2,
        )
        return default
    return value


_ACTIVE_GRADE_CACHE_BYTES = _byte_budget_from_environment(
    "MPINTINV_ACTIVE_GRADE_CACHE_BYTES",
    16 * _MIB,
)
_ALPHA_TEMPLATE_CACHE_BYTES = _byte_budget_from_environment(
    "MPINTINV_ALPHA_TEMPLATE_CACHE_BYTES",
    128 * _MIB,
)
_TRANSITION_ACTIVE_GRADE_MEMO_BYTES = _byte_budget_from_environment(
    "MPINTINV_TRANSITION_ACTIVE_GRADE_MEMO_BYTES",
    2 * _MIB,
)
_TRANSITION_ALPHA_ATOM_MEMO_BYTES = _byte_budget_from_environment(
    "MPINTINV_TRANSITION_ALPHA_ATOM_MEMO_BYTES",
    8 * _MIB,
)
_ALPHA_TEMPLATE_PROBATION_ENTRIES = max(
    0,
    _nonnegative_integer_from_environment(
        "MPINTINV_ALPHA_TEMPLATE_PROBATION_ENTRIES",
        4096,
    ),
)
_WORKER_TRIM_RSS_BYTES = _byte_budget_from_environment(
    "MPINTINV_WORKER_TRIM_RSS_BYTES",
    2 * 1024**3,
)
_WORKER_TRIM_GROWTH_BYTES = _byte_budget_from_environment(
    "MPINTINV_WORKER_TRIM_GROWTH_BYTES",
    512 * _MIB,
)
_WORKER_TRIM_CANDIDATE_INTERVAL = max(
    0,
    _nonnegative_integer_from_environment(
        "MPINTINV_WORKER_TRIM_CANDIDATE_INTERVAL",
        512,
    ),
)


_CACHE_MISS = object()


@dataclass
class _ByteBudgetLRU:
    """LRU whose retained entries are bounded by an estimated owned-byte budget."""

    byte_budget: int
    entries: OrderedDict[object, object] = field(default_factory=OrderedDict)
    entry_bytes: dict[object, int] = field(default_factory=dict)
    current_bytes: int = 0

    def get(self, key: object) -> object:
        try:
            value = self.entries.pop(key)
        except KeyError:
            return _CACHE_MISS
        self.entries[key] = value
        return value

    def insert(self, key: object, value: object, estimated_bytes: int) -> bool:
        size = max(1, int(estimated_bytes))
        old_value = self.entries.pop(key, _CACHE_MISS)
        if old_value is not _CACHE_MISS:
            self.current_bytes -= self.entry_bytes.pop(key)
        if self.byte_budget <= 0 or size > self.byte_budget:
            return False
        while self.entries and self.current_bytes + size > self.byte_budget:
            oldest_key, _oldest_value = self.entries.popitem(last=False)
            self.current_bytes -= self.entry_bytes.pop(oldest_key)
        self.entries[key] = value
        self.entry_bytes[key] = size
        self.current_bytes += size
        return True

    def clear(self) -> None:
        self.entries.clear()
        self.entry_bytes.clear()
        self.current_bytes = 0

    def __len__(self) -> int:
        return len(self.entries)


@dataclass
class _ByteBudgetMemo:
    """Fast clear-on-budget memo for a short-lived DFS task.

    Unlike the worker-wide LRU, reads are plain dictionary lookups. Clearing
    the generation when full keeps estimated retained bytes bounded without
    paying an ordering update in the inner block-assembly loop.
    """

    byte_budget: int
    entries: dict[object, object] = field(default_factory=dict)
    current_bytes: int = 0

    def get(self, key: object) -> object:
        return self.entries.get(key, _CACHE_MISS)

    def insert(self, key: object, value: object, estimated_bytes: int) -> bool:
        if key in self.entries:
            return True
        size = max(1, int(estimated_bytes))
        if self.byte_budget <= 0 or size > self.byte_budget:
            return False
        if self.current_bytes + size > self.byte_budget:
            self.entries.clear()
            self.current_bytes = 0
        self.entries[key] = value
        self.current_bytes += size
        return True

    def clear(self) -> None:
        self.entries.clear()
        self.current_bytes = 0

    def __len__(self) -> int:
        return len(self.entries)


def _new_active_grade_cache() -> _ByteBudgetLRU:
    return _ByteBudgetLRU(_ACTIVE_GRADE_CACHE_BYTES)


def _new_alpha_template_cache() -> _ByteBudgetLRU:
    return _ByteBudgetLRU(_ALPHA_TEMPLATE_CACHE_BYTES)


@dataclass
class _ProjectiveBlockAssemblyCache:
    active_p0_indices: _ByteBudgetLRU = field(default_factory=_new_active_grade_cache)
    alpha_templates: _ByteBudgetLRU = field(default_factory=_new_alpha_template_cache)
    alpha_template_probation: OrderedDict[tuple[int, int], None] = field(
        default_factory=OrderedDict
    )


@dataclass
class _InjectiveBlockAssemblyCache:
    active_q0_indices: _ByteBudgetLRU = field(default_factory=_new_active_grade_cache)
    alpha_templates: _ByteBudgetLRU = field(default_factory=_new_alpha_template_cache)
    alpha_template_probation: OrderedDict[tuple[int, int], None] = field(
        default_factory=OrderedDict
    )


@dataclass(frozen=True)
class ProjectivePresentationData:
    """The minimal finite-grid projective presentation matrix ``P_1 -> P_0``."""

    bounds: GridBounds
    p1_grades: tuple[GridPoint, ...]
    p0_grades: tuple[GridPoint, ...]
    matrix_columns: tuple[tuple[int, ...], ...]
    field: str = "GF(2)"
    projective_path: Optional[Path] = None

    def __post_init__(self) -> None:
        p1_grades = _normalize_points_with_multiplicity(self.p1_grades)
        p0_grades = _normalize_points_with_multiplicity(self.p0_grades)
        if len(self.matrix_columns) != len(p1_grades):
            raise ValueError(
                "The P_1 -> P_0 matrix must have one sparse column per P_1 summand; "
                f"got {len(self.matrix_columns)} columns and {len(p1_grades)} P_1 grades."
            )
        normalized_columns: list[tuple[int, ...]] = []
        for column_index, rows in enumerate(self.matrix_columns, start=1):
            row_tuple = _normalize_gf2_sparse_rows(
                rows,
                len(p0_grades),
                column_index=column_index,
            )
            normalized_columns.append(row_tuple)
        for field_name, grades in (("p1_grades", p1_grades), ("p0_grades", p0_grades)):
            for grade in grades:
                if not self.bounds.contains(grade):
                    raise ValueError(f"{field_name} contains {grade}, outside {self.bounds}.")
        if self.field != "GF(2)":
            raise ValueError(f"Interval multiplicity computation currently supports GF(2), got {self.field}.")
        object.__setattr__(self, "p1_grades", p1_grades)
        object.__setattr__(self, "p0_grades", p0_grades)
        object.__setattr__(self, "matrix_columns", tuple(normalized_columns))


@dataclass(frozen=True)
class InjectiveCopresentationData:
    """The minimal finite-grid injective copresentation matrix ``Q^0 -> Q^1``."""

    bounds: GridBounds
    q0_grades: tuple[GridPoint, ...]
    q1_grades: tuple[GridPoint, ...]
    matrix_columns: tuple[tuple[int, ...], ...]
    field: str = "GF(2)"
    injective_path: Optional[Path] = None

    def __post_init__(self) -> None:
        q0_grades = _normalize_points_with_multiplicity(self.q0_grades)
        q1_grades = _normalize_points_with_multiplicity(self.q1_grades)
        if len(self.matrix_columns) != len(q0_grades):
            raise ValueError(
                "The Q^0 -> Q^1 matrix must have one sparse column per Q^0 summand; "
                f"got {len(self.matrix_columns)} columns and {len(q0_grades)} Q^0 grades."
            )
        normalized_columns: list[tuple[int, ...]] = []
        for column_index, rows in enumerate(self.matrix_columns, start=1):
            row_tuple = _normalize_gf2_sparse_rows(
                rows,
                len(q1_grades),
                column_index=column_index,
            )
            normalized_columns.append(row_tuple)
        for field_name, grades in (("q0_grades", q0_grades), ("q1_grades", q1_grades)):
            for grade in grades:
                if not self.bounds.contains(grade):
                    raise ValueError(f"{field_name} contains {grade}, outside {self.bounds}.")
        if self.field != "GF(2)":
            raise ValueError(f"Interval multiplicity computation currently supports GF(2), got {self.field}.")
        object.__setattr__(self, "q0_grades", q0_grades)
        object.__setattr__(self, "q1_grades", q1_grades)
        object.__setattr__(self, "matrix_columns", tuple(normalized_columns))


@dataclass(frozen=True)
class IntervalMultiplicity:
    """A retained candidate with nonzero computed interval multiplicity."""

    interval_index: int
    candidate: IntervalCandidate
    multiplicity: int
    rank_with_g3: int
    rank_without_g3: int


@dataclass(frozen=True)
class IntervalMultiplicityComputation:
    """Result returned by interval multiplicity computations."""

    presentation: ProjectivePresentationData | InjectiveCopresentationData
    candidate_count: int
    nonzero_multiplicities: tuple[IntervalMultiplicity, ...]
    output_path: Optional[Path] = None
    skipped: bool = False
    message: str = ""
    source_kind: str = "projective_presentation"
    source_path: Optional[Path] = None


@dataclass(frozen=True)
class IntervalMultiplicityComparison:
    """Comparison of projective-presentation and injective-copresentation results."""

    projective_result: IntervalMultiplicityComputation
    injective_result: IntervalMultiplicityComputation
    consistent: bool
    mismatches: tuple[tuple[int, int, int, IntervalCandidate], ...]
    output_path: Optional[Path] = None


@dataclass(frozen=True)
class MultiplicityMethodSelection:
    """Primary/verification formula selected for a streaming computation."""

    requested_method: str
    primary_method: str
    verification_method: Optional[str]
    p0_size: int
    p1_size: int
    q0_size: int
    q1_size: int
    projective_available: bool = True
    injective_available: bool = True
    warmup_verified: bool = False
    warmup_candidate_count: int = 0
    projective_warmup_seconds: Optional[float] = None
    injective_warmup_seconds: Optional[float] = None
    projective_estimated_work: int = 0
    injective_estimated_work: int = 0
    warmup_consistent: bool = True
    reason: str = ""


@dataclass(frozen=True)
class StreamingIntervalMultiplicityComputation:
    """Multiplicity result together with lazy candidate-search counters."""

    multiplicity_result: IntervalMultiplicityComputation
    generation_stats: CandidateGenerationStats
    method_selection: MultiplicityMethodSelection
    workers: int = 1
    execution_mode: str = "serial"
    checkpoint_path: Optional[Path] = None
    resumed_task_count: int = 0
    completed_task_count: int = 0


@dataclass(frozen=True)
class _ParallelNonzeroMultiplicity:
    local_interval_index: int
    candidate: IntervalCandidate
    multiplicity: int
    rank_with_g3: int
    rank_without_g3: int


@dataclass(frozen=True)
class _ParallelSearchTask:
    task_order: int
    sink_task_index: int
    source_prefix_index: int
    source_prefix_count: int
    sink_indices: tuple[int, ...]
    source_prefix_components: Optional[tuple[_SourcePrefixComponent, ...]]
    active_source_indices: tuple[int, ...]
    socle_filter_prevalidated: bool
    physical_source_prefix_groups: Optional[
        tuple[tuple[_SourcePrefixComponent, ...], ...]
    ] = None


@dataclass(frozen=True)
class _ParallelSearchTaskResult:
    task_order: int
    sink_task_index: int
    source_prefix_index: int
    source_prefix_count: int
    sink_indices: tuple[int, ...]
    source_prefix_components: Optional[tuple[_SourcePrefixComponent, ...]]
    conditioned_source_antichains_visited: int
    generated_count: int
    geometry_rejected_count: int
    socle_layer_rejected_count: int
    radical_layer_rejected_count: int
    retained_count: int
    nonzero_multiplicities: tuple[_ParallelNonzeroMultiplicity, ...]


@dataclass(frozen=True)
class _ParallelPhysicalSearchTask:
    """One exact ordered child of an unchanged logical checkpoint task."""

    logical_task: _ParallelSearchTask
    worker_task: _ParallelSearchTask
    plan_id: str
    physical_index: int
    physical_count: int


@dataclass(frozen=True)
class _ParallelPhysicalCheckpointResult:
    """A completed physical child saved before its logical siblings finish."""

    logical_source_prefix_components: Optional[
        tuple[_SourcePrefixComponent, ...]
    ]
    plan_id: str
    physical_index: int
    physical_count: int
    result: _ParallelSearchTaskResult


_PARALLEL_CHECKPOINT_FORMAT = "mpintinv_streaming_multiplicity_checkpoint"
_PARALLEL_CHECKPOINT_VERSION = 2
_PARALLEL_PHYSICAL_CHECKPOINT_FORMAT = (
    "mpintinv_streaming_multiplicity_physical_checkpoint"
)
_PARALLEL_PHYSICAL_CHECKPOINT_VERSION = 1
_PARALLEL_PHYSICAL_REFINEMENT_POLICY_VERSION = 1


_PARALLEL_WORKER_SEARCH_CONTEXT: Optional[_ConditionedIntervalSearchContext] = None
_PARALLEL_WORKER_METHOD: Optional[str] = None
_PARALLEL_WORKER_PRESENTATION: Optional[ProjectivePresentationData] = None
_PARALLEL_WORKER_COPRESENTATION: Optional[InjectiveCopresentationData] = None
_PARALLEL_WORKER_PROJECTIVE_CACHE: Optional[_ProjectiveBlockAssemblyCache] = None
_PARALLEL_WORKER_INJECTIVE_CACHE: Optional[_InjectiveBlockAssemblyCache] = None
_PARALLEL_WORKER_SINGLE_SINK_TRANSITION_BASIS = False
_PARALLEL_WORKER_RSS_BASELINE = 0
_PARALLEL_WORKER_MALLOC_TRIM: object = None


def load_projective_presentation_data(projective_txt: PathLike) -> ProjectivePresentationData:
    """Load the minimal finite-grid projective presentation matrix ``P_1 -> P_0``."""

    projective = _parse_resolution_txt(projective_txt)
    _require_compressed_grid(projective)
    if len(projective.generator_grades) < 2 or len(projective.matrix_columns) < 1:
        raise CandidateParseError(f"{projective.path} does not contain a P_1 -> P_0 matrix block.")
    return ProjectivePresentationData(
        bounds=GridBounds(projective.grid_max),
        p1_grades=projective.generator_grades[-2],
        p0_grades=projective.generator_grades[-1],
        matrix_columns=projective.matrix_columns[-1],
        field=projective.field,
        projective_path=projective.path,
    )


def load_injective_copresentation_data(injective_txt: PathLike) -> InjectiveCopresentationData:
    """Load the minimal finite-grid injective copresentation matrix ``Q^0 -> Q^1``."""

    injective = _parse_resolution_txt(injective_txt)
    _require_compressed_grid(injective)
    if len(injective.generator_grades) < 2 or len(injective.matrix_columns) < 1:
        raise CandidateParseError(f"{injective.path} does not contain a Q^0 -> Q^1 matrix block.")
    return InjectiveCopresentationData(
        bounds=GridBounds(injective.grid_max),
        q0_grades=injective.generator_grades[0],
        q1_grades=injective.generator_grades[1],
        matrix_columns=injective.matrix_columns[0],
        field=injective.field,
        injective_path=injective.path,
    )


def _validate_support_data_for_available_formulas(
    support_data: ResolutionSupportData,
    presentation: Optional[ProjectivePresentationData],
    copresentation: Optional[InjectiveCopresentationData],
) -> None:
    """Verify that externally supplied candidate supports match available formulas."""

    if presentation is not None:
        if support_data.bounds != presentation.bounds:
            raise ValueError(
                "support_data and the projective presentation use different grids: "
                f"{support_data.bounds} and {presentation.bounds}."
            )
        if support_data.top_p0_support != tuple(sorted(set(presentation.p0_grades))):
            raise ValueError("support_data top_p0_support does not match the projective resolution.")
        if support_data.top_p1_support != tuple(sorted(set(presentation.p1_grades))):
            raise ValueError("support_data top_p1_support does not match the projective resolution.")

    if copresentation is not None:
        if support_data.bounds != copresentation.bounds:
            raise ValueError(
                "support_data and the injective copresentation use different grids: "
                f"{support_data.bounds} and {copresentation.bounds}."
            )
        if support_data.soc_q0_support != tuple(sorted(set(copresentation.q0_grades))):
            raise ValueError("support_data soc_q0_support does not match the injective coresolution.")
        if support_data.soc_q1_support != tuple(sorted(set(copresentation.q1_grades))):
            raise ValueError("support_data soc_q1_support does not match the injective coresolution.")


def compute_interval_multiplicities_from_candidate_result(
    candidate_result: IntervalCandidateComputation,
    output_path: Optional[PathLike] = None,
    *,
    single_sink_transition_basis: bool = False,
) -> IntervalMultiplicityComputation:
    """Compute interval multiplicities for the candidates retained in Step 1."""

    projective_path = candidate_result.support_data.projective_path
    if projective_path is None:
        raise ValueError("candidate_result does not record a projective resolution path.")
    return compute_interval_multiplicities(
        projective_path,
        candidate_result.candidates,
        output_path=output_path,
        single_sink_transition_basis=single_sink_transition_basis,
    )


def compute_interval_multiplicities_streaming_from_resolutions(
    projective_txt: Optional[PathLike] = None,
    injective_txt: Optional[PathLike] = None,
    output_path: Optional[PathLike] = None,
    *,
    support_data: Optional[ResolutionSupportData] = None,
    criterion: str = "crt1_2d",
    max_antichains: Optional[int] = 200000,
    max_candidates: Optional[int] = 200000,
    socle_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]] = None,
    socle_filter_r: Optional[int] = None,
    radical_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]] = None,
    radical_filter_r: Optional[int] = None,
    socle_cone_pruning: str = "adaptive",
    adjacent_sink_bridge_pruning: bool = True,
    single_sink_geometry_pruning: bool = True,
    single_sink_radical_pruning: bool = True,
    single_sink_transition_basis: bool = False,
    multi_sink_geometry_pruning: bool = True,
    multi_sink_radical_pruning: bool = True,
    projective_top_to_sink_pruning: str = "off",
    progress_callback: Optional[Callable[[CandidateGenerationStats], None]] = None,
    progress_every: int = 100000,
    multiplicity_method: str = "auto",
    auto_warmup_candidates: int = 20,
    auto_timing_tolerance: float = 0.1,
    workers: int = 1,
    max_in_flight_tasks: Optional[int] = None,
    checkpoint_path: Optional[PathLike] = None,
    resume_checkpoint: bool = True,
    source_prefix_tasks_per_sink: int = 1,
    source_prefix_refinement_factor: int = 1,
    source_prefix_refinement_min_weight: int = 1,
    source_prefix_survivor_memo_limit: int = 200000,
) -> StreamingIntervalMultiplicityComputation:
    """Generate candidates lazily and evaluate each multiplicity once.

    Zero-multiplicity candidates are discarded immediately.  This is the
    large-grid entry point when the intermediate candidate collection and its
    txt file are not needed by a downstream consumer.  Formula paths that do
    not exist are treated as unavailable in ``auto`` mode.  If only one
    formula is available, it is selected directly and complete
    ``support_data`` must be supplied for candidate generation.  If both are
    available, a small candidate prefix is evaluated by both formulas; exact
    agreement is checked before timings and block-size estimates select the
    primary formula for the remainder.
    ``workers=1`` preserves serial execution; an integer greater than one uses
    exactly that many worker processes.  Parallel results are merged in sink-
    antichain and source-prefix order so interval indices and saved output
    remain deterministic.  Completed futures immediately free queue capacity;
    ordered merging does not block task submission.  ``max_in_flight_tasks``
    bounds queued tasks and defaults to twice the requested worker count.
    ``source_prefix_tasks_per_sink`` partitions each sink search into at most
    that many ordered, workload-balanced tasks.  Heavy source-prefix subtrees
    are recursively split without changing the DFS search space or result
    order.  ``source_prefix_refinement_factor`` defines the target average
    number of physical children per sink.  For an eligible single-sink search,
    an exact survivor-count DAG allocates children adaptively across its
    unchanged logical tasks.  Other searches, or a DAG exceeding
    ``source_prefix_survivor_memo_limit``, atomically fall back to raw-subtree
    refinement.  For an eligible survivor-count plan,
    ``source_prefix_refinement_min_weight`` is a whole-sink survivor threshold;
    once reached, every logical task is balanced against the same global
    target.  Physical results are merged back into the unchanged logical task
    identity, and a checkpoint sidecar preserves completed children across
    restarts.  These physical scheduling options do not enter the logical
    checkpoint signature.  A checkpoint path enables
    append-only task checkpoints and exact resume for multiprocessing runs.
    ``single_sink_transition_basis=True``
    enables an exact projective-only execution optimization whose task-local
    rollback basis is discarded at every logical/physical task boundary.  It
    does not enter the checkpoint signature because it cannot change results.
    ``projective_top_to_sink_pruning="source_dag"`` builds a conservative
    GF(2) index from the projective presentation and removes a source before
    DFS when its exact-grade block vanishes in the associated-top quotient
    ``P_0(b) / (im(alpha(b)) + span(P_0(c): c < source))`` at a comparable
    sink. This is a necessary zero condition, not a heuristic. It changes the
    candidate stream and source-prefix plan, so its policy and mask digest
    enter the checkpoint signature; an unpruned checkpoint cannot be resumed.
    """

    requested_method = _normalize_multiplicity_method(multiplicity_method)
    normalized_top_to_sink_pruning = _normalize_projective_top_to_sink_pruning(
        projective_top_to_sink_pruning
    )
    if requested_method == "auto":
        auto_warmup_candidates = _validate_positive_integer(
            auto_warmup_candidates,
            "auto_warmup_candidates",
        )
    if requested_method == "auto" and not 0.0 <= auto_timing_tolerance < 1.0:
        raise ValueError("auto_timing_tolerance must be in [0, 1).")
    if max_antichains is not None and max_antichains < 0:
        raise ValueError("max_antichains must be nonnegative.")
    if max_candidates is not None and max_candidates < 0:
        raise ValueError("max_candidates must be nonnegative.")
    if progress_every < 1:
        raise ValueError("progress_every must be at least 1.")
    if not isinstance(single_sink_transition_basis, bool):
        raise ValueError("single_sink_transition_basis must be a boolean.")
    worker_count = _validate_worker_count(workers)
    source_prefix_task_count = _validate_positive_integer(
        source_prefix_tasks_per_sink,
        "source_prefix_tasks_per_sink",
    )
    source_prefix_refinement_count = _validate_positive_integer(
        source_prefix_refinement_factor,
        "source_prefix_refinement_factor",
    )
    source_prefix_refinement_weight = _validate_positive_integer(
        source_prefix_refinement_min_weight,
        "source_prefix_refinement_min_weight",
    )
    source_prefix_survivor_limit = _validate_positive_integer(
        source_prefix_survivor_memo_limit,
        "source_prefix_survivor_memo_limit",
    )
    if not isinstance(resume_checkpoint, bool):
        raise ValueError("resume_checkpoint must be a boolean.")
    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    if checkpoint is not None and worker_count == 1:
        raise ValueError("checkpoint_path currently requires workers greater than 1.")
    if max_in_flight_tasks is None:
        in_flight_task_count = None
    else:
        if isinstance(max_in_flight_tasks, bool):
            raise ValueError("max_in_flight_tasks must be a positive integer when provided.")
        try:
            in_flight_task_count = integer_index(max_in_flight_tasks)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "max_in_flight_tasks must be a positive integer when provided."
            ) from exc
        if in_flight_task_count < 1:
            raise ValueError("max_in_flight_tasks must be positive when provided.")

    projective_path = Path(projective_txt) if projective_txt is not None else None
    injective_path = Path(injective_txt) if injective_txt is not None else None
    if projective_path is not None and not projective_path.is_file():
        if requested_method == "projective":
            raise FileNotFoundError(
                f"Requested projective resolution does not exist: {projective_path}."
            )
        projective_path = None
    if injective_path is not None and not injective_path.is_file():
        if requested_method == "injective":
            raise FileNotFoundError(
                f"Requested injective coresolution does not exist: {injective_path}."
            )
        injective_path = None
    if projective_path is None and injective_path is None:
        raise ValueError(
            "At least one existing multiplicity formula input must be provided."
        )
    if requested_method == "projective" and projective_path is None:
        raise ValueError(
            "The projective method was requested but no projective resolution is available."
        )
    if requested_method == "injective" and injective_path is None:
        raise ValueError(
            "The injective method was requested but no injective coresolution is available."
        )

    presentation = (
        load_projective_presentation_data(projective_path)
        if projective_path is not None
        else None
    )
    copresentation = (
        load_injective_copresentation_data(injective_path)
        if injective_path is not None
        else None
    )
    if support_data is None:
        if projective_path is None or injective_path is None:
            raise ValueError(
                "Complete support_data is required when only one resolution formula "
                "input is available."
            )
        support_data = load_resolution_support_data(projective_path, injective_path)
    else:
        _validate_support_data_for_available_formulas(
            support_data,
            presentation,
            copresentation,
        )

    if (
        presentation is not None
        and copresentation is not None
        and presentation.bounds != copresentation.bounds
    ):
        raise ValueError(
            "Projective and injective multiplicity inputs use different compressed grids: "
            f"{presentation.bounds} and {copresentation.bounds}."
        )
    projective_top_to_sink_index: Optional[ProjectiveTopToSinkIndex] = None
    if normalized_top_to_sink_pruning == "source_dag":
        if presentation is None:
            raise ValueError(
                "projective_top_to_sink_pruning='source_dag' requires an existing "
                "projective presentation."
            )
        projective_top_to_sink_index = build_projective_top_to_sink_index(
            presentation,
            support_data.top_p0_support,
            support_data.soc_q0_support,
        )

    if worker_count > 1:
        return _compute_parallel_interval_multiplicities(
            projective_txt=projective_path,
            injective_txt=injective_path,
            output_path=output_path,
            support_data=support_data,
            presentation=presentation,
            copresentation=copresentation,
            criterion=criterion,
            max_antichains=max_antichains,
            max_candidates=max_candidates,
            socle_layer_supports=socle_layer_supports,
            socle_filter_r=socle_filter_r,
            radical_layer_supports=radical_layer_supports,
            radical_filter_r=radical_filter_r,
            socle_cone_pruning=socle_cone_pruning,
            adjacent_sink_bridge_pruning=adjacent_sink_bridge_pruning,
            single_sink_geometry_pruning=single_sink_geometry_pruning,
            single_sink_radical_pruning=single_sink_radical_pruning,
            single_sink_transition_basis=single_sink_transition_basis,
            multi_sink_geometry_pruning=multi_sink_geometry_pruning,
            multi_sink_radical_pruning=multi_sink_radical_pruning,
            projective_top_to_sink_pruning=normalized_top_to_sink_pruning,
            projective_top_to_sink_index=projective_top_to_sink_index,
            progress_callback=progress_callback,
            progress_every=progress_every,
            requested_method=requested_method,
            auto_warmup_candidates=auto_warmup_candidates,
            auto_timing_tolerance=auto_timing_tolerance,
            workers=worker_count,
            max_in_flight_tasks=in_flight_task_count,
            checkpoint_path=checkpoint,
            resume_checkpoint=resume_checkpoint,
            source_prefix_tasks_per_sink=source_prefix_task_count,
            source_prefix_refinement_factor=source_prefix_refinement_count,
            source_prefix_refinement_min_weight=source_prefix_refinement_weight,
            source_prefix_survivor_memo_limit=source_prefix_survivor_limit,
        )
    generation_stats = CandidateGenerationStats()
    candidates = iter_intervals_from_supports(
        support_data.bounds,
        support_data,
        criterion=criterion,
        max_antichains=max_antichains,
        max_candidates=max_candidates,
        socle_layer_supports=socle_layer_supports,
        socle_filter_r=socle_filter_r,
        radical_layer_supports=radical_layer_supports,
        radical_filter_r=radical_filter_r,
        socle_cone_pruning=socle_cone_pruning,
        adjacent_sink_bridge_pruning=adjacent_sink_bridge_pruning,
        single_sink_geometry_pruning=single_sink_geometry_pruning,
        single_sink_radical_pruning=single_sink_radical_pruning,
        projective_top_to_sink_index=projective_top_to_sink_index,
        multi_sink_geometry_pruning=multi_sink_geometry_pruning,
        multi_sink_radical_pruning=multi_sink_radical_pruning,
        stats=generation_stats,
        progress_callback=progress_callback,
        progress_every=progress_every,
    )
    if requested_method == "auto" and presentation is not None and copresentation is not None:
        multiplicity_result, method_selection = _compute_auto_interval_multiplicities(
            presentation,
            copresentation,
            candidates,
            output_path=output_path,
            warmup_candidate_count=auto_warmup_candidates,
            timing_tolerance=auto_timing_tolerance,
            single_sink_transition_basis=single_sink_transition_basis,
        )
    else:
        primary_method = (
            requested_method
            if requested_method != "auto"
            else ("projective" if presentation is not None else "injective")
        )
        if primary_method == "projective":
            assert projective_path is not None and presentation is not None
            multiplicity_result = compute_interval_multiplicities(
                projective_path,
                candidates,
                output_path=output_path,
                single_sink_transition_basis=single_sink_transition_basis,
            )
        else:
            assert injective_path is not None and copresentation is not None
            multiplicity_result = compute_interval_multiplicities_from_injective_copresentation(
                injective_path,
                candidates,
                output_path=output_path,
            )
        method_selection = _available_method_selection(
            requested_method=requested_method,
            primary_method=primary_method,
            presentation=presentation,
            copresentation=copresentation,
        )
    return StreamingIntervalMultiplicityComputation(
        multiplicity_result=multiplicity_result,
        generation_stats=generation_stats,
        method_selection=method_selection,
        workers=1,
        execution_mode="serial",
    )


def _validate_worker_count(workers: int) -> int:
    worker_count = _validate_positive_integer(workers, "workers")
    available_cpus = os.cpu_count()
    if available_cpus is not None and worker_count > available_cpus:
        warnings.warn(
            f"workers={worker_count} exceeds the detected CPU count {available_cpus}; "
            "the requested worker count will still be used.",
            RuntimeWarning,
            stacklevel=2,
        )
    return worker_count


def _validate_positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, not a boolean.")
    try:
        normalized = integer_index(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if normalized < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return normalized


def _compute_parallel_interval_multiplicities(
    *,
    projective_txt: Optional[PathLike],
    injective_txt: Optional[PathLike],
    output_path: Optional[PathLike],
    support_data: ResolutionSupportData,
    presentation: Optional[ProjectivePresentationData],
    copresentation: Optional[InjectiveCopresentationData],
    criterion: str,
    max_antichains: Optional[int],
    max_candidates: Optional[int],
    socle_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    socle_filter_r: Optional[int],
    radical_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    radical_filter_r: Optional[int],
    socle_cone_pruning: str,
    adjacent_sink_bridge_pruning: bool,
    single_sink_geometry_pruning: bool,
    single_sink_radical_pruning: bool,
    single_sink_transition_basis: bool,
    multi_sink_geometry_pruning: bool,
    multi_sink_radical_pruning: bool,
    projective_top_to_sink_pruning: str,
    projective_top_to_sink_index: Optional[ProjectiveTopToSinkIndex],
    progress_callback: Optional[Callable[[CandidateGenerationStats], None]],
    progress_every: int,
    requested_method: str,
    auto_warmup_candidates: int,
    auto_timing_tolerance: float,
    workers: int,
    max_in_flight_tasks: Optional[int],
    checkpoint_path: Optional[Path],
    resume_checkpoint: bool,
    source_prefix_tasks_per_sink: int,
    source_prefix_refinement_factor: int,
    source_prefix_refinement_min_weight: int,
    source_prefix_survivor_memo_limit: int,
) -> StreamingIntervalMultiplicityComputation:
    search_context = _prepare_conditioned_interval_search(
        support_data.bounds,
        support_data,
        criterion=criterion,
        socle_layer_supports=socle_layer_supports,
        socle_filter_r=socle_filter_r,
        radical_layer_supports=radical_layer_supports,
        radical_filter_r=radical_filter_r,
        socle_cone_pruning=socle_cone_pruning,
        adjacent_sink_bridge_pruning=adjacent_sink_bridge_pruning,
        single_sink_geometry_pruning=single_sink_geometry_pruning,
        single_sink_radical_pruning=single_sink_radical_pruning,
        multi_sink_geometry_pruning=multi_sink_geometry_pruning,
        multi_sink_radical_pruning=multi_sink_radical_pruning,
        projective_top_to_sink_index=projective_top_to_sink_index,
    )
    normalized_socle_supports = search_context.socle_supports
    normalized_radical_supports = search_context.radical_supports
    normalized_socle_cone_pruning = search_context.socle_cone_pruning
    normalized_adjacent_sink_bridge_pruning = (
        search_context.adjacent_sink_bridge_pruning
    )
    normalized_single_sink_geometry_pruning = (
        search_context.single_sink_geometry_pruning
    )
    normalized_single_sink_radical_pruning = (
        search_context.single_sink_radical_pruning
    )
    normalized_multi_sink_geometry_pruning = (
        search_context.multi_sink_geometry_pruning
    )
    normalized_multi_sink_radical_pruning = (
        search_context.multi_sink_radical_pruning
    )
    checkpoint_primary_method = _checkpoint_primary_method_for_resume(
        checkpoint_path,
        resume_checkpoint,
    )
    method_selection = _parallel_method_selection(
        projective_txt=projective_txt,
        injective_txt=injective_txt,
        support_data=support_data,
        presentation=presentation,
        copresentation=copresentation,
        criterion=criterion,
        max_antichains=max_antichains,
        max_candidates=max_candidates,
        socle_layer_supports=normalized_socle_supports,
        socle_filter_r=search_context.socle_r,
        radical_layer_supports=normalized_radical_supports,
        radical_filter_r=search_context.radical_r,
        socle_cone_pruning=normalized_socle_cone_pruning,
        adjacent_sink_bridge_pruning=normalized_adjacent_sink_bridge_pruning,
        single_sink_geometry_pruning=normalized_single_sink_geometry_pruning,
        single_sink_radical_pruning=normalized_single_sink_radical_pruning,
        multi_sink_geometry_pruning=normalized_multi_sink_geometry_pruning,
        multi_sink_radical_pruning=normalized_multi_sink_radical_pruning,
        projective_top_to_sink_index=projective_top_to_sink_index,
        requested_method=requested_method,
        auto_warmup_candidates=auto_warmup_candidates,
        auto_timing_tolerance=auto_timing_tolerance,
        checkpoint_primary_method=checkpoint_primary_method,
        single_sink_transition_basis=single_sink_transition_basis,
    )
    primary_method = method_selection.primary_method
    in_flight_limit = (
        2 * workers
        if max_in_flight_tasks is None
        else int(max_in_flight_tasks)
    )
    generation_stats = CandidateGenerationStats()
    nonzero: list[IntervalMultiplicity] = []
    candidate_count = 0
    next_progress = progress_every
    active_sink_task_index = 0
    source_antichains_for_active_sink = 0

    checkpoint_signature = _parallel_checkpoint_signature(
        projective_txt=projective_txt,
        injective_txt=injective_txt,
        support_data=support_data,
        criterion=criterion,
        max_antichains=max_antichains,
        max_candidates=max_candidates,
        socle_layer_supports=normalized_socle_supports,
        socle_filter_r=search_context.socle_r,
        radical_layer_supports=normalized_radical_supports,
        radical_filter_r=search_context.radical_r,
        requested_method=requested_method,
        primary_method=primary_method,
        source_prefix_tasks_per_sink=source_prefix_tasks_per_sink,
        socle_cone_pruning=normalized_socle_cone_pruning,
        adjacent_sink_bridge_pruning=normalized_adjacent_sink_bridge_pruning,
        single_sink_geometry_pruning=normalized_single_sink_geometry_pruning,
        single_sink_radical_pruning=normalized_single_sink_radical_pruning,
        multi_sink_geometry_pruning=normalized_multi_sink_geometry_pruning,
        multi_sink_radical_pruning=normalized_multi_sink_radical_pruning,
        projective_top_to_sink_pruning=projective_top_to_sink_pruning,
        projective_top_to_sink_index=projective_top_to_sink_index,
    )
    checkpoint_results, checkpoint_complete_task_count, checkpoint_file = (
        _prepare_parallel_checkpoint(
            checkpoint_path,
            checkpoint_signature,
            support_data.bounds,
            resume=resume_checkpoint,
        )
    )
    completed_checkpoint_orders = frozenset(checkpoint_results)
    try:
        if source_prefix_refinement_factor > 1:
            physical_checkpoint_results, physical_checkpoint_file = (
                _prepare_parallel_physical_checkpoint(
                    checkpoint_path,
                    checkpoint_signature,
                    support_data.bounds,
                    resume=resume_checkpoint,
                    completed_task_orders=completed_checkpoint_orders,
                )
            )
        else:
            physical_checkpoint_results = {}
            physical_checkpoint_file = None
    except BaseException:
        if checkpoint_file is not None:
            checkpoint_file.close()
        raise

    def merge_task(task_result: _ParallelSearchTaskResult) -> None:
        nonlocal active_sink_task_index
        nonlocal candidate_count
        nonlocal next_progress
        nonlocal source_antichains_for_active_sink
        if task_result.source_prefix_index == 1:
            if task_result.sink_task_index != active_sink_task_index + 1:
                raise RuntimeError("Parallel sink-task merge order is inconsistent.")
            active_sink_task_index = task_result.sink_task_index
            source_antichains_for_active_sink = 0
            generation_stats.sink_antichains_visited += 1
        elif task_result.sink_task_index != active_sink_task_index:
            raise RuntimeError("Parallel source-prefix tasks are not contiguous by sink.")

        source_antichains_for_active_sink += (
            task_result.conditioned_source_antichains_visited
        )
        if (
            max_antichains is not None
            and source_antichains_for_active_sink > max_antichains
        ):
            sinks = tuple(
                search_context.sink_dag.points[index]
                for index in task_result.sink_indices
            )
            raise CandidateGenerationLimitError(
                "Conditioned source antichain generation exceeded "
                f"max_antichains={max_antichains} for sinks={sinks}."
            )
        generation_stats.conditioned_source_antichains_visited += (
            task_result.conditioned_source_antichains_visited
        )
        generation_stats.generated_count += task_result.generated_count
        generation_stats.geometry_rejected_count += task_result.geometry_rejected_count
        generation_stats.socle_layer_rejected_count += task_result.socle_layer_rejected_count
        generation_stats.radical_layer_rejected_count += task_result.radical_layer_rejected_count
        generation_stats.retained_count += task_result.retained_count
        if max_candidates is not None and generation_stats.generated_count > max_candidates:
            raise CandidateGenerationLimitError(
                f"Candidate generation exceeded max_candidates={max_candidates}."
            )
        interval_offset = candidate_count
        for record in task_result.nonzero_multiplicities:
            nonzero.append(
                IntervalMultiplicity(
                    interval_index=interval_offset + record.local_interval_index,
                    candidate=record.candidate,
                    multiplicity=record.multiplicity,
                    rank_with_g3=record.rank_with_g3,
                    rank_without_g3=record.rank_without_g3,
                )
            )
        candidate_count += task_result.retained_count
        if (
            progress_callback is not None
            and generation_stats.conditioned_source_antichains_visited >= next_progress
        ):
            progress_callback(generation_stats)
            next_progress = (
                generation_stats.conditioned_source_antichains_visited // progress_every + 1
            ) * progress_every

    pending: dict[
        Future[_ParallelSearchTaskResult], _ParallelPhysicalSearchTask
    ] = {}
    physical_queue: deque[_ParallelPhysicalSearchTask] = deque()
    physical_accumulators: dict[
        int, tuple[_ParallelSearchTask, list[Optional[_ParallelSearchTaskResult]]]
    ] = {}
    completed_buffer: dict[int, _ParallelSearchTaskResult] = {}
    next_merge_order = 1
    total_planned_tasks = 0
    resumed_task_count = 0
    task_iterator = iter(
        _iter_parallel_search_tasks(
            search_context,
            max_antichains=max_antichains,
            source_prefix_tasks_per_sink=source_prefix_tasks_per_sink,
            source_prefix_refinement_factor=source_prefix_refinement_factor,
            source_prefix_refinement_min_weight=(
                source_prefix_refinement_min_weight
            ),
            source_prefix_survivor_memo_limit=(
                source_prefix_survivor_memo_limit
            ),
            completed_task_orders=completed_checkpoint_orders,
        )
    )
    task_iterator_exhausted = False

    def merge_completed_in_order() -> None:
        nonlocal next_merge_order
        while next_merge_order in completed_buffer:
            merge_task(completed_buffer.pop(next_merge_order))
            next_merge_order += 1

    def accept_physical_result(
        physical_task: _ParallelPhysicalSearchTask,
        result: _ParallelSearchTaskResult,
    ) -> Optional[_ParallelSearchTaskResult]:
        _validate_checkpoint_task_result(physical_task.worker_task, result)
        if physical_task.physical_count == 1:
            return result
        accumulator = physical_accumulators.get(
            physical_task.logical_task.task_order
        )
        if accumulator is None:
            raise RuntimeError("Physical task completed without a logical accumulator.")
        logical_task, slots = accumulator
        if logical_task != physical_task.logical_task:
            raise RuntimeError("Physical task logical identity changed while running.")
        slot_index = physical_task.physical_index - 1
        if slots[slot_index] is not None:
            raise ValueError(
                "A physical task result was received more than once for "
                f"logical task {logical_task.task_order}."
            )
        slots[slot_index] = result
        if any(slot is None for slot in slots):
            return None
        ordered_results = tuple(slot for slot in slots if slot is not None)
        del physical_accumulators[logical_task.task_order]
        return _aggregate_parallel_physical_results(
            logical_task,
            ordered_results,
        )

    spawn_context = get_context("spawn")
    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=spawn_context,
            initializer=_initialize_parallel_multiplicity_worker,
            initargs=(
                [
                    support_data,
                    (
                        None
                        if projective_txt is None
                        else str(projective_txt)
                    ),
                    (
                        None
                        if injective_txt is None
                        else str(injective_txt)
                    ),
                    criterion,
                    normalized_socle_supports,
                    search_context.socle_r,
                    normalized_radical_supports,
                    search_context.radical_r,
                    normalized_adjacent_sink_bridge_pruning,
                    normalized_single_sink_geometry_pruning,
                    normalized_single_sink_radical_pruning,
                    normalized_multi_sink_geometry_pruning,
                    normalized_multi_sink_radical_pruning,
                    primary_method,
                    single_sink_transition_basis,
                ],
            ),
        ) as executor:

            def fill_available_slots() -> None:
                nonlocal resumed_task_count
                nonlocal task_iterator_exhausted
                nonlocal total_planned_tasks
                while len(pending) < in_flight_limit:
                    if physical_queue:
                        physical_task = physical_queue.popleft()
                        future = executor.submit(
                            _evaluate_parallel_search_task,
                            physical_task.worker_task,
                            (
                                max_antichains
                                if physical_task.physical_count == 1
                                and physical_task.logical_task.source_prefix_count == 1
                                else None
                            ),
                        )
                        pending[future] = physical_task
                        continue
                    if task_iterator_exhausted:
                        break
                    try:
                        task = next(task_iterator)
                    except StopIteration:
                        task_iterator_exhausted = True
                        continue
                    total_planned_tasks = task.task_order
                    checkpoint_result = checkpoint_results.pop(task.task_order, None)
                    if checkpoint_result is not None:
                        _validate_checkpoint_task_result(task, checkpoint_result)
                        completed_buffer[task.task_order] = checkpoint_result
                        resumed_task_count += 1
                        merge_completed_in_order()
                        continue
                    physical_tasks = _parallel_physical_tasks(task)
                    if len(physical_tasks) == 1:
                        physical_queue.append(physical_tasks[0])
                        continue
                    slots: list[Optional[_ParallelSearchTaskResult]] = [
                        None
                    ] * len(physical_tasks)
                    physical_accumulators[task.task_order] = (task, slots)
                    restored_child_count = 0
                    for physical_task in physical_tasks:
                        key = (
                            task.task_order,
                            physical_task.plan_id,
                            physical_task.physical_index,
                        )
                        saved_child = physical_checkpoint_results.pop(key, None)
                        if saved_child is None:
                            physical_queue.append(physical_task)
                            continue
                        if (
                            saved_child.logical_source_prefix_components
                            != task.source_prefix_components
                            or saved_child.plan_id != physical_task.plan_id
                            or saved_child.physical_index
                            != physical_task.physical_index
                            or saved_child.physical_count
                            != physical_task.physical_count
                        ):
                            raise ValueError(
                                "Physical checkpoint child does not match its "
                                f"logical plan for task {task.task_order}."
                            )
                        logical_result = accept_physical_result(
                            physical_task,
                            saved_child.result,
                        )
                        restored_child_count += 1
                    if restored_child_count == len(physical_tasks):
                        if logical_result is None:
                            raise RuntimeError(
                                "A complete physical checkpoint plan did not aggregate."
                            )
                        completed_buffer[task.task_order] = logical_result
                        _append_parallel_checkpoint_result(
                            checkpoint_file,
                            logical_result,
                        )
                        resumed_task_count += 1
                        merge_completed_in_order()

            fill_available_slots()
            while pending:
                done, _not_done = wait(tuple(pending), return_when=FIRST_COMPLETED)
                for future in done:
                    physical_task = pending.pop(future)
                    task_result = _parallel_future_result(
                        physical_task.worker_task,
                        future,
                    )
                    _append_parallel_physical_checkpoint_result(
                        physical_checkpoint_file,
                        physical_task,
                        task_result,
                    )
                    logical_result = accept_physical_result(
                        physical_task,
                        task_result,
                    )
                    if logical_result is not None:
                        completed_buffer[
                            physical_task.logical_task.task_order
                        ] = logical_result
                        _append_parallel_checkpoint_result(
                            checkpoint_file,
                            logical_result,
                        )

                # Refill before ordered merging so a slow earlier task cannot
                # leave otherwise available workers idle.
                fill_available_slots()
                merge_completed_in_order()

            fill_available_slots()
            merge_completed_in_order()

        if completed_buffer:
            raise RuntimeError("Parallel task results could not be merged in deterministic order.")
        if physical_queue or physical_accumulators:
            raise RuntimeError("Parallel physical task sequence is incomplete.")
        if next_merge_order != total_planned_tasks + 1:
            raise RuntimeError("Parallel task sequence is incomplete.")
        unused_checkpoint_orders = set(checkpoint_results)
        if unused_checkpoint_orders:
            raise ValueError(
                "Checkpoint contains tasks that are not present in the current search: "
                f"{sorted(unused_checkpoint_orders)[:5]}."
            )
        invalid_physical_orders = sorted(
            {
                task_order
                for task_order, _plan_id, _physical_index in (
                    physical_checkpoint_results
                )
                if not 1 <= task_order <= total_planned_tasks
            }
        )
        if invalid_physical_orders:
            raise ValueError(
                "Physical checkpoint contains tasks that are not present in the "
                f"current search: {invalid_physical_orders[:5]}."
            )
        if (
            checkpoint_complete_task_count is not None
            and checkpoint_complete_task_count != total_planned_tasks
        ):
            raise ValueError(
                "Checkpoint completion record does not match the current task count: "
                f"{checkpoint_complete_task_count} != {total_planned_tasks}."
            )
    except BaseException:
        if checkpoint_file is not None:
            checkpoint_file.close()
        if physical_checkpoint_file is not None:
            physical_checkpoint_file.close()
        raise

    if physical_checkpoint_file is not None:
        physical_checkpoint_file.close()
        physical_checkpoint_file = None

    if primary_method == "projective":
        if presentation is None:
            raise RuntimeError("Selected projective formula is unavailable.")
        selected_source = presentation
        source_kind = "projective_presentation"
        source_path = presentation.projective_path
        default_output = _default_multiplicity_output_path(
            presentation.projective_path or "projective.txt"
        )
    else:
        if copresentation is None:
            raise RuntimeError("Selected injective formula is unavailable.")
        selected_source = copresentation
        source_kind = "injective_copresentation"
        source_path = copresentation.injective_path
        default_output = _default_injective_multiplicity_output_path(
            copresentation.injective_path or "injective.txt"
        )
    output = Path(output_path) if output_path is not None else default_output
    if candidate_count == 0:
        skipped = True
        message = (
            f"Selected {primary_method} for multiprocessing with {workers} workers. "
            "No interval candidates were retained; the persistence module has no interval "
            "summand candidates."
        )
    else:
        skipped = False
        message = (
            f"Selected {primary_method} and computed multiplicities for {candidate_count} "
            f"interval candidates with {workers} workers; {len(nonzero)} have nonzero "
            f"multiplicity. Resumed {resumed_task_count} of {total_planned_tasks} tasks."
        )
    multiplicity_result = IntervalMultiplicityComputation(
        presentation=selected_source,
        candidate_count=candidate_count,
        nonzero_multiplicities=tuple(nonzero),
        output_path=output,
        skipped=skipped,
        message=message,
        source_kind=source_kind,
        source_path=source_path,
    )
    try:
        write_interval_multiplicities_text(multiplicity_result, output)
        if checkpoint_file is not None and checkpoint_complete_task_count is None:
            _append_parallel_checkpoint_complete(checkpoint_file, total_planned_tasks)
    finally:
        if checkpoint_file is not None:
            checkpoint_file.close()
        if physical_checkpoint_file is not None:
            physical_checkpoint_file.close()
    return StreamingIntervalMultiplicityComputation(
        multiplicity_result=multiplicity_result,
        generation_stats=generation_stats,
        method_selection=method_selection,
        workers=workers,
        execution_mode="multiprocessing",
        checkpoint_path=checkpoint_path,
        resumed_task_count=resumed_task_count,
        completed_task_count=total_planned_tasks,
    )


def _parallel_method_selection(
    *,
    projective_txt: Optional[PathLike],
    injective_txt: Optional[PathLike],
    support_data: ResolutionSupportData,
    presentation: Optional[ProjectivePresentationData],
    copresentation: Optional[InjectiveCopresentationData],
    criterion: str,
    max_antichains: Optional[int],
    max_candidates: Optional[int],
    socle_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    socle_filter_r: Optional[int],
    radical_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    radical_filter_r: Optional[int],
    socle_cone_pruning: str,
    adjacent_sink_bridge_pruning: bool,
    single_sink_geometry_pruning: bool,
    single_sink_radical_pruning: bool,
    multi_sink_geometry_pruning: bool,
    multi_sink_radical_pruning: bool,
    projective_top_to_sink_index: Optional[ProjectiveTopToSinkIndex],
    requested_method: str,
    auto_warmup_candidates: int,
    auto_timing_tolerance: float,
    checkpoint_primary_method: Optional[str],
    single_sink_transition_basis: bool,
) -> MultiplicityMethodSelection:
    if requested_method != "auto":
        return _explicit_method_selection(requested_method, presentation, copresentation)
    if presentation is None or copresentation is None:
        primary_method = "projective" if presentation is not None else "injective"
        return _available_method_selection(
            requested_method="auto",
            primary_method=primary_method,
            presentation=presentation,
            copresentation=copresentation,
        )

    warmup_candidates = tuple(
        islice(
            iter_intervals_from_supports(
                support_data.bounds,
                support_data,
                criterion=criterion,
                max_antichains=max_antichains,
                max_candidates=max_candidates,
                socle_layer_supports=socle_layer_supports,
                socle_filter_r=socle_filter_r,
                radical_layer_supports=radical_layer_supports,
                radical_filter_r=radical_filter_r,
                socle_cone_pruning=socle_cone_pruning,
                adjacent_sink_bridge_pruning=adjacent_sink_bridge_pruning,
                single_sink_geometry_pruning=single_sink_geometry_pruning,
                single_sink_radical_pruning=single_sink_radical_pruning,
                multi_sink_geometry_pruning=multi_sink_geometry_pruning,
                multi_sink_radical_pruning=multi_sink_radical_pruning,
                projective_top_to_sink_index=projective_top_to_sink_index,
            ),
            auto_warmup_candidates,
        )
    )
    projective_work, injective_work = _estimated_warmup_work(
        warmup_candidates,
        presentation,
        copresentation,
    )
    projective_seconds = None
    injective_seconds = None
    if warmup_candidates:
        projective_cache = _ProjectiveBlockAssemblyCache()
        injective_cache = _InjectiveBlockAssemblyCache()
        projective_evaluator = (
            _ProjectiveSingleSinkTransitionEvaluator(
                presentation,
                projective_cache,
            )
            if single_sink_transition_basis
            else None
        )
        start = perf_counter()
        projective_values = tuple(
            (
                projective_evaluator.evaluate(candidate)
                if projective_evaluator is not None
                else _interval_multiplicity(
                    candidate,
                    presentation,
                    projective_cache,
                )
            )
            for candidate in warmup_candidates
        )
        projective_seconds = perf_counter() - start
        start = perf_counter()
        injective_values = tuple(
            _interval_multiplicity_from_injective(candidate, copresentation, injective_cache)
            for candidate in warmup_candidates
        )
        injective_seconds = perf_counter() - start
        for interval_index, (projective_value, injective_value) in enumerate(
            zip(projective_values, injective_values),
            start=1,
        ):
            if projective_value[0] != injective_value[0]:
                raise ValueError(
                    "Projective and injective multiplicity formulas disagree during automatic "
                    f"warmup at candidate {interval_index}: "
                    f"projective={projective_value[0]}, injective={injective_value[0]}."
                )
        primary_method, reason = _select_auto_primary_method(
            projective_seconds,
            injective_seconds,
            projective_work,
            injective_work,
            auto_timing_tolerance,
        )
    else:
        primary_method = "projective" if projective_work <= injective_work else "injective"
        reason = "No candidates were retained; selected by the presentation-size estimate."

    if checkpoint_primary_method in {"projective", "injective"}:
        primary_method = checkpoint_primary_method
        reason = (
            "Resuming a checkpoint; retained its primary formula after "
            "the automatic formula-consistency warmup."
        )

    return MultiplicityMethodSelection(
        requested_method="auto",
        primary_method=primary_method,
        verification_method="injective" if primary_method == "projective" else "projective",
        p0_size=len(presentation.p0_grades),
        p1_size=len(presentation.p1_grades),
        q0_size=len(copresentation.q0_grades),
        q1_size=len(copresentation.q1_grades),
        warmup_verified=bool(warmup_candidates),
        warmup_candidate_count=len(warmup_candidates),
        projective_warmup_seconds=projective_seconds,
        injective_warmup_seconds=injective_seconds,
        projective_estimated_work=projective_work,
        injective_estimated_work=injective_work,
        warmup_consistent=True,
        reason=reason,
    )


def _worker_resident_bytes() -> Optional[int]:
    """Return current Linux RSS without importing a process-monitoring dependency."""

    if not sys.platform.startswith("linux"):
        return None
    try:
        fields = Path("/proc/self/statm").read_text(encoding="ascii").split()
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        return int(fields[1]) * page_size
    except (IndexError, OSError, TypeError, ValueError):
        return None


def _release_worker_heap_to_os() -> bool:
    """Ask glibc to release wholly unused arenas; safely no-op elsewhere."""

    global _PARALLEL_WORKER_MALLOC_TRIM
    if _PARALLEL_WORKER_MALLOC_TRIM is None:
        if not sys.platform.startswith("linux"):
            _PARALLEL_WORKER_MALLOC_TRIM = False
        else:
            try:
                libc = ctypes.CDLL(None)
                malloc_trim = libc.malloc_trim
                malloc_trim.argtypes = [ctypes.c_size_t]
                malloc_trim.restype = ctypes.c_int
                _PARALLEL_WORKER_MALLOC_TRIM = (libc, malloc_trim)
            except (AttributeError, OSError):
                _PARALLEL_WORKER_MALLOC_TRIM = False
    if _PARALLEL_WORKER_MALLOC_TRIM is False:
        return False
    _libc, malloc_trim = _PARALLEL_WORKER_MALLOC_TRIM
    return bool(malloc_trim(0))


def _maybe_release_worker_heap() -> bool:
    """Trim only after a low-frequency check finds substantial post-init RSS growth."""

    global _PARALLEL_WORKER_RSS_BASELINE

    if _WORKER_TRIM_RSS_BYTES == 0:
        return False
    rss_bytes = _worker_resident_bytes()
    if rss_bytes is None:
        return False
    if not _PARALLEL_WORKER_RSS_BASELINE or rss_bytes < _PARALLEL_WORKER_RSS_BASELINE:
        _PARALLEL_WORKER_RSS_BASELINE = rss_bytes
        return False
    if (
        rss_bytes < _WORKER_TRIM_RSS_BYTES
        or rss_bytes - _PARALLEL_WORKER_RSS_BASELINE < _WORKER_TRIM_GROWTH_BYTES
    ):
        return False
    released = _release_worker_heap_to_os()
    _PARALLEL_WORKER_RSS_BASELINE = _worker_resident_bytes() or rss_bytes
    return released


def _build_parallel_multiplicity_worker_state(
    support_data: ResolutionSupportData,
    projective_txt: Optional[str],
    injective_txt: Optional[str],
    criterion: str,
    socle_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    socle_filter_r: Optional[int],
    radical_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    radical_filter_r: Optional[int],
    adjacent_sink_bridge_pruning: bool,
    single_sink_geometry_pruning: bool,
    single_sink_radical_pruning: bool,
    multi_sink_geometry_pruning: bool,
    multi_sink_radical_pruning: bool,
    primary_method: str,
    single_sink_transition_basis: bool,
) -> None:
    global _PARALLEL_WORKER_SEARCH_CONTEXT
    global _PARALLEL_WORKER_METHOD
    global _PARALLEL_WORKER_PRESENTATION
    global _PARALLEL_WORKER_COPRESENTATION
    global _PARALLEL_WORKER_PROJECTIVE_CACHE
    global _PARALLEL_WORKER_INJECTIVE_CACHE
    global _PARALLEL_WORKER_SINGLE_SINK_TRANSITION_BASIS

    _PARALLEL_WORKER_SEARCH_CONTEXT = _prepare_conditioned_interval_search(
        support_data.bounds,
        support_data,
        criterion=criterion,
        socle_layer_supports=socle_layer_supports,
        socle_filter_r=socle_filter_r,
        radical_layer_supports=radical_layer_supports,
        radical_filter_r=radical_filter_r,
        socle_cone_pruning="off",
        adjacent_sink_bridge_pruning=adjacent_sink_bridge_pruning,
        single_sink_geometry_pruning=single_sink_geometry_pruning,
        single_sink_radical_pruning=single_sink_radical_pruning,
        multi_sink_geometry_pruning=multi_sink_geometry_pruning,
        multi_sink_radical_pruning=multi_sink_radical_pruning,
    )
    _PARALLEL_WORKER_METHOD = primary_method
    _PARALLEL_WORKER_SINGLE_SINK_TRANSITION_BASIS = (
        single_sink_transition_basis
    )
    if primary_method == "projective":
        if projective_txt is None:
            raise ValueError("Parallel projective worker has no projective resolution input.")
        _PARALLEL_WORKER_PRESENTATION = load_projective_presentation_data(projective_txt)
        _PARALLEL_WORKER_COPRESENTATION = None
        _PARALLEL_WORKER_PROJECTIVE_CACHE = _ProjectiveBlockAssemblyCache()
        _PARALLEL_WORKER_INJECTIVE_CACHE = None
    else:
        if injective_txt is None:
            raise ValueError("Parallel injective worker has no injective coresolution input.")
        _PARALLEL_WORKER_PRESENTATION = None
        _PARALLEL_WORKER_COPRESENTATION = load_injective_copresentation_data(injective_txt)
        _PARALLEL_WORKER_PROJECTIVE_CACHE = None
        _PARALLEL_WORKER_INJECTIVE_CACHE = _InjectiveBlockAssemblyCache()


def _initialize_parallel_multiplicity_worker(
    initializer_payload: list[object],
) -> None:
    """Build worker state, then drop spawn-only input copies retained by the pool."""

    global _PARALLEL_WORKER_RSS_BASELINE
    global _PARALLEL_WORKER_MALLOC_TRIM

    if len(initializer_payload) != 15:
        raise ValueError("Parallel worker initializer payload is incomplete.")
    _build_parallel_multiplicity_worker_state(*initializer_payload)
    initializer_payload.clear()
    gc.collect()
    _PARALLEL_WORKER_MALLOC_TRIM = None
    _release_worker_heap_to_os()
    _PARALLEL_WORKER_RSS_BASELINE = _worker_resident_bytes() or 0


def _iter_parallel_search_tasks(
    context: _ConditionedIntervalSearchContext,
    *,
    max_antichains: Optional[int],
    source_prefix_tasks_per_sink: int,
    source_prefix_refinement_factor: int = 1,
    source_prefix_refinement_min_weight: int = 1,
    source_prefix_survivor_memo_limit: int = 200000,
    completed_task_orders: frozenset[int] = frozenset(),
) -> Iterator[_ParallelSearchTask]:
    task_order = 0
    for sink_task_index, sink_indices in enumerate(
        _iter_conditioned_sink_antichains(context),
        start=1,
    ):
        if max_antichains is not None and sink_task_index > max_antichains:
            raise CandidateGenerationLimitError(
                f"Sink antichain generation exceeded max_antichains={max_antichains}."
            )
        prepared_search = _prepare_conditioned_source_search(context, sink_indices)
        active_source_indices = (
            ()
            if prepared_search is None
            else tuple(sorted(prepared_search.active_source_indices))
        )
        socle_filter_prevalidated = bool(
            prepared_search is not None and prepared_search.socle_filter_prevalidated
        )
        if source_prefix_tasks_per_sink == 1:
            source_prefix_groups: tuple[
                Optional[tuple[_SourcePrefixComponent, ...]], ...
            ] = (None,)
        elif prepared_search is None:
            source_prefix_groups = ((),)
        else:
            source_prefix_groups = _conditioned_source_prefix_groups(
                context,
                sink_indices,
                source_prefix_tasks_per_sink,
                prepared_search=prepared_search,
            )
        source_prefix_count = len(source_prefix_groups)
        prospective_task_orders = range(
            task_order + 1,
            task_order + source_prefix_count + 1,
        )
        survivor_plan = None
        if (
            source_prefix_refinement_factor > 1
            and prepared_search is not None
            and any(
                planned_order not in completed_task_orders
                for planned_order in prospective_task_orders
            )
        ):
            survivor_plan = _conditioned_single_sink_survivor_refinement_plan(
                context,
                sink_indices,
                source_prefix_groups,
                source_prefix_refinement_factor,
                prepared_search=prepared_search,
                minimum_total_weight=source_prefix_refinement_min_weight,
                memo_entry_limit=source_prefix_survivor_memo_limit,
            )
        for source_prefix_index, source_prefix_components in enumerate(
            source_prefix_groups,
            start=1,
        ):
            task_order += 1
            physical_source_prefix_groups = None
            if (
                source_prefix_refinement_factor > 1
                and task_order not in completed_task_orders
                and prepared_search is not None
            ):
                if survivor_plan is not None:
                    refined_groups = (
                        survivor_plan.physical_groups_by_logical_task[
                            source_prefix_index - 1
                        ]
                    )
                else:
                    refinement_components = source_prefix_components
                    if refinement_components is None:
                        materialized_groups = _conditioned_source_prefix_groups(
                            context,
                            sink_indices,
                            1,
                            prepared_search=prepared_search,
                        )
                        if len(materialized_groups) != 1:
                            raise RuntimeError(
                                "Could not materialize one logical source-prefix forest."
                            )
                        refinement_components = materialized_groups[0]
                    refined_groups = _refine_conditioned_source_prefix_components(
                        context,
                        sink_indices,
                        refinement_components,
                        source_prefix_refinement_factor,
                        prepared_search=prepared_search,
                        minimum_total_weight=source_prefix_refinement_min_weight,
                    )
                if len(refined_groups) > 1:
                    physical_source_prefix_groups = refined_groups
            yield _ParallelSearchTask(
                task_order=task_order,
                sink_task_index=sink_task_index,
                source_prefix_index=source_prefix_index,
                source_prefix_count=source_prefix_count,
                sink_indices=sink_indices,
                source_prefix_components=source_prefix_components,
                active_source_indices=active_source_indices,
                socle_filter_prevalidated=socle_filter_prevalidated,
                physical_source_prefix_groups=physical_source_prefix_groups,
            )


def _source_prefix_components_payload(
    components: Optional[tuple[_SourcePrefixComponent, ...]],
) -> object:
    if components is None:
        return None
    return [
        {
            "indices": list(component.indices),
            "include_descendants": component.include_descendants,
        }
        for component in components
    ]


def _parallel_physical_plan_id(task: _ParallelSearchTask) -> str:
    groups = task.physical_source_prefix_groups
    if not groups or len(groups) < 2:
        raise ValueError("A physical plan requires at least two ordered groups.")
    payload = {
        "policy_version": _PARALLEL_PHYSICAL_REFINEMENT_POLICY_VERSION,
        "logical_key": {
            "task_order": task.task_order,
            "sink_task_index": task.sink_task_index,
            "source_prefix_index": task.source_prefix_index,
            "source_prefix_count": task.source_prefix_count,
            "sink_indices": list(task.sink_indices),
            "source_prefix_components": _source_prefix_components_payload(
                task.source_prefix_components
            ),
        },
        "physical_groups": [
            _source_prefix_components_payload(group) for group in groups
        ],
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _parallel_physical_tasks(
    logical_task: _ParallelSearchTask,
) -> tuple[_ParallelPhysicalSearchTask, ...]:
    groups = logical_task.physical_source_prefix_groups
    if not groups or len(groups) < 2:
        return (
            _ParallelPhysicalSearchTask(
                logical_task=logical_task,
                worker_task=logical_task,
                plan_id="",
                physical_index=1,
                physical_count=1,
            ),
        )
    plan_id = _parallel_physical_plan_id(logical_task)
    physical_count = len(groups)
    tasks = []
    for physical_index, physical_components in enumerate(groups, start=1):
        worker_task = _ParallelSearchTask(
            task_order=logical_task.task_order,
            sink_task_index=logical_task.sink_task_index,
            source_prefix_index=logical_task.source_prefix_index,
            source_prefix_count=logical_task.source_prefix_count,
            sink_indices=logical_task.sink_indices,
            source_prefix_components=physical_components,
            active_source_indices=logical_task.active_source_indices,
            socle_filter_prevalidated=logical_task.socle_filter_prevalidated,
        )
        tasks.append(
            _ParallelPhysicalSearchTask(
                logical_task=logical_task,
                worker_task=worker_task,
                plan_id=plan_id,
                physical_index=physical_index,
                physical_count=physical_count,
            )
        )
    return tuple(tasks)


def _aggregate_parallel_physical_results(
    logical_task: _ParallelSearchTask,
    physical_results: Sequence[_ParallelSearchTaskResult],
) -> _ParallelSearchTaskResult:
    expected_groups = logical_task.physical_source_prefix_groups
    if not expected_groups or len(expected_groups) != len(physical_results):
        raise ValueError("Physical task results do not match the logical plan.")

    conditioned_source_antichains_visited = 0
    generated_count = 0
    geometry_rejected_count = 0
    socle_layer_rejected_count = 0
    radical_layer_rejected_count = 0
    retained_count = 0
    records = []
    for physical_index, (expected_components, result) in enumerate(
        zip(expected_groups, physical_results),
        start=1,
    ):
        worker_task = _ParallelSearchTask(
            task_order=logical_task.task_order,
            sink_task_index=logical_task.sink_task_index,
            source_prefix_index=logical_task.source_prefix_index,
            source_prefix_count=logical_task.source_prefix_count,
            sink_indices=logical_task.sink_indices,
            source_prefix_components=expected_components,
            active_source_indices=logical_task.active_source_indices,
            socle_filter_prevalidated=logical_task.socle_filter_prevalidated,
        )
        _validate_checkpoint_task_result(worker_task, result)
        previous_local_index = 0
        for record in result.nonzero_multiplicities:
            if not (
                previous_local_index < record.local_interval_index <= result.retained_count
            ):
                raise ValueError(
                    "Physical task nonzero interval indices are not strictly ordered "
                    f"for child {physical_index}."
                )
            previous_local_index = record.local_interval_index
            records.append(
                _ParallelNonzeroMultiplicity(
                    local_interval_index=(
                        retained_count + record.local_interval_index
                    ),
                    candidate=record.candidate,
                    multiplicity=record.multiplicity,
                    rank_with_g3=record.rank_with_g3,
                    rank_without_g3=record.rank_without_g3,
                )
            )
        conditioned_source_antichains_visited += (
            result.conditioned_source_antichains_visited
        )
        generated_count += result.generated_count
        geometry_rejected_count += result.geometry_rejected_count
        socle_layer_rejected_count += result.socle_layer_rejected_count
        radical_layer_rejected_count += result.radical_layer_rejected_count
        retained_count += result.retained_count

    return _ParallelSearchTaskResult(
        task_order=logical_task.task_order,
        sink_task_index=logical_task.sink_task_index,
        source_prefix_index=logical_task.source_prefix_index,
        source_prefix_count=logical_task.source_prefix_count,
        sink_indices=logical_task.sink_indices,
        source_prefix_components=logical_task.source_prefix_components,
        conditioned_source_antichains_visited=(
            conditioned_source_antichains_visited
        ),
        generated_count=generated_count,
        geometry_rejected_count=geometry_rejected_count,
        socle_layer_rejected_count=socle_layer_rejected_count,
        radical_layer_rejected_count=radical_layer_rejected_count,
        retained_count=retained_count,
        nonzero_multiplicities=tuple(records),
    )


def _evaluate_parallel_search_task(
    task: _ParallelSearchTask,
    max_antichains: Optional[int],
) -> _ParallelSearchTaskResult:
    context = _PARALLEL_WORKER_SEARCH_CONTEXT
    method = _PARALLEL_WORKER_METHOD
    if context is None or method is None:
        raise RuntimeError("Parallel multiplicity worker was not initialized.")

    stats = CandidateGenerationStats(sink_antichains_visited=1)
    records = []
    evaluated_candidate_count = 0
    last_heap_check_candidate_count = 0
    next_heap_check = _WORKER_TRIM_CANDIDATE_INTERVAL
    projective_evaluator: Optional[_ProjectiveSingleSinkTransitionEvaluator] = None
    for local_interval_index, candidate in enumerate(
        _iter_intervals_for_sink_antichain(
            context,
            task.sink_indices,
            source_prefix_components=task.source_prefix_components,
            active_source_indices_override=task.active_source_indices,
            socle_filter_prevalidated=task.socle_filter_prevalidated,
            max_antichains=max_antichains,
            max_candidates=None,
            stats=stats,
        ),
        start=1,
    ):
        evaluated_candidate_count = local_interval_index
        if method == "projective":
            if _PARALLEL_WORKER_PRESENTATION is None or _PARALLEL_WORKER_PROJECTIVE_CACHE is None:
                raise RuntimeError("Projective parallel worker state is incomplete.")
            if _PARALLEL_WORKER_SINGLE_SINK_TRANSITION_BASIS:
                if projective_evaluator is None:
                    projective_evaluator = _ProjectiveSingleSinkTransitionEvaluator(
                        _PARALLEL_WORKER_PRESENTATION,
                        _PARALLEL_WORKER_PROJECTIVE_CACHE,
                    )
                value = projective_evaluator.evaluate(candidate)
            else:
                value = _interval_multiplicity(
                    candidate,
                    _PARALLEL_WORKER_PRESENTATION,
                    _PARALLEL_WORKER_PROJECTIVE_CACHE,
                )
        else:
            if _PARALLEL_WORKER_COPRESENTATION is None or _PARALLEL_WORKER_INJECTIVE_CACHE is None:
                raise RuntimeError("Injective parallel worker state is incomplete.")
            value = _interval_multiplicity_from_injective(
                candidate,
                _PARALLEL_WORKER_COPRESENTATION,
                _PARALLEL_WORKER_INJECTIVE_CACHE,
            )
        multiplicity, rank_with_g3, rank_without_g3 = value
        if multiplicity:
            records.append(
                _ParallelNonzeroMultiplicity(
                    local_interval_index=local_interval_index,
                    candidate=candidate,
                    multiplicity=multiplicity,
                    rank_with_g3=rank_with_g3,
                    rank_without_g3=rank_without_g3,
                )
            )
        if next_heap_check and local_interval_index >= next_heap_check:
            _maybe_release_worker_heap()
            last_heap_check_candidate_count = local_interval_index
            next_heap_check += _WORKER_TRIM_CANDIDATE_INTERVAL
    result = _ParallelSearchTaskResult(
        task_order=task.task_order,
        sink_task_index=task.sink_task_index,
        source_prefix_index=task.source_prefix_index,
        source_prefix_count=task.source_prefix_count,
        sink_indices=task.sink_indices,
        source_prefix_components=task.source_prefix_components,
        conditioned_source_antichains_visited=stats.conditioned_source_antichains_visited,
        generated_count=stats.generated_count,
        geometry_rejected_count=stats.geometry_rejected_count,
        socle_layer_rejected_count=stats.socle_layer_rejected_count,
        radical_layer_rejected_count=stats.radical_layer_rejected_count,
        retained_count=stats.retained_count,
        nonzero_multiplicities=tuple(records),
    )
    if (
        evaluated_candidate_count == 0
        or evaluated_candidate_count != last_heap_check_candidate_count
    ):
        _maybe_release_worker_heap()
    return result


def _parallel_future_result(
    task: _ParallelSearchTask,
    future: Future[_ParallelSearchTaskResult],
) -> _ParallelSearchTaskResult:
    try:
        result = future.result()
    except CandidateGenerationLimitError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Parallel search task {task.task_order} failed.") from exc
    _validate_checkpoint_task_result(task, result)
    return result


def _validate_checkpoint_task_result(
    task: _ParallelSearchTask,
    result: _ParallelSearchTaskResult,
) -> None:
    task_key = (
        task.task_order,
        task.sink_task_index,
        task.source_prefix_index,
        task.source_prefix_count,
        task.sink_indices,
        task.source_prefix_components,
    )
    result_key = (
        result.task_order,
        result.sink_task_index,
        result.source_prefix_index,
        result.source_prefix_count,
        result.sink_indices,
        result.source_prefix_components,
    )
    if result_key != task_key:
        raise ValueError(
            f"Parallel task/checkpoint mismatch for task order {task.task_order}: "
            f"expected {task_key}, received {result_key}."
        )
    counters = (
        result.conditioned_source_antichains_visited,
        result.generated_count,
        result.geometry_rejected_count,
        result.socle_layer_rejected_count,
        result.radical_layer_rejected_count,
        result.retained_count,
    )
    if any(counter < 0 for counter in counters):
        raise ValueError(
            f"Parallel task {task.task_order} contains a negative generation count."
        )
    if not (
        result.retained_count
        <= result.generated_count
        <= result.conditioned_source_antichains_visited
    ):
        raise ValueError(
            f"Parallel task {task.task_order} contains inconsistent generation counts."
        )
    previous_local_index = 0
    for record in result.nonzero_multiplicities:
        if not (
            previous_local_index
            < record.local_interval_index
            <= result.retained_count
        ):
            raise ValueError(
                f"Parallel task {task.task_order} contains invalid nonzero interval indices."
            )
        previous_local_index = record.local_interval_index


def _checkpoint_primary_method_for_resume(
    checkpoint_path: Optional[Path],
    resume_checkpoint: bool,
) -> Optional[str]:
    """Return the recorded primary formula without consuming checkpoint tasks."""

    if (
        not resume_checkpoint
        or checkpoint_path is None
        or not checkpoint_path.is_file()
    ):
        return None
    try:
        with checkpoint_path.open("r", encoding="utf-8") as checkpoint_file:
            for raw_line in checkpoint_file:
                if not raw_line.strip():
                    continue
                header = json.loads(raw_line)
                if not isinstance(header, dict) or header.get("type") != "header":
                    return None
                signature = header.get("signature")
                if not isinstance(signature, dict):
                    return None
                primary_method = signature.get("primary_method")
                return (
                    primary_method
                    if primary_method in {"projective", "injective"}
                    else None
                )
    except (OSError, json.JSONDecodeError):
        return None
    return None


def _parallel_checkpoint_signature(
    *,
    projective_txt: Optional[PathLike],
    injective_txt: Optional[PathLike],
    support_data: ResolutionSupportData,
    criterion: str,
    max_antichains: Optional[int],
    max_candidates: Optional[int],
    socle_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    socle_filter_r: Optional[int],
    radical_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    radical_filter_r: Optional[int],
    requested_method: str,
    primary_method: str,
    source_prefix_tasks_per_sink: int,
    socle_cone_pruning: str,
    adjacent_sink_bridge_pruning: bool,
    single_sink_geometry_pruning: bool,
    single_sink_radical_pruning: bool,
    multi_sink_geometry_pruning: bool,
    multi_sink_radical_pruning: bool,
    projective_top_to_sink_pruning: str,
    projective_top_to_sink_index: Optional[ProjectiveTopToSinkIndex],
) -> dict[str, object]:
    signature: dict[str, object] = {
        "projective_sha256": (
            _sha256_file(projective_txt) if projective_txt is not None else None
        ),
        "injective_sha256": (
            _sha256_file(injective_txt) if injective_txt is not None else None
        ),
        "criterion": criterion,
        "max_antichains": max_antichains,
        "max_candidates": max_candidates,
        "socle_filter_r": socle_filter_r,
        "socle_layer_supports": _checkpoint_layer_supports(
            socle_layer_supports,
            socle_filter_r,
        ),
        "radical_filter_r": radical_filter_r,
        "radical_layer_supports": _checkpoint_layer_supports(
            radical_layer_supports,
            radical_filter_r,
        ),
        "requested_method": requested_method,
        "primary_method": primary_method,
        "source_prefix_tasks_per_sink": source_prefix_tasks_per_sink,
    }
    if projective_txt is None or injective_txt is None:
        signature["support_data_sha256"] = _support_data_sha256(support_data)
    if adjacent_sink_bridge_pruning:
        signature["adjacent_sink_bridge_pruning"] = {
            "enabled": True,
            "policy_version": _ADJACENT_SINK_BRIDGE_POLICY_VERSION,
        }
    if single_sink_geometry_pruning:
        signature["single_sink_geometry_pruning"] = {
            "enabled": True,
            "policy_version": _SINGLE_SINK_GEOMETRY_POLICY_VERSION,
        }
    if single_sink_radical_pruning:
        signature["single_sink_radical_pruning"] = {
            "enabled": True,
            "policy_version": _SINGLE_SINK_RADICAL_STRIP_POLICY_VERSION,
        }
    if multi_sink_geometry_pruning:
        signature["multi_sink_geometry_pruning"] = {
            "enabled": True,
            "policy_version": _MULTI_SINK_GEOMETRY_TRANSITION_POLICY_VERSION,
        }
    if multi_sink_radical_pruning:
        signature["multi_sink_radical_pruning"] = {
            "enabled": True,
            "policy_version": _MULTI_SINK_RADICAL_STRIP_POLICY_VERSION,
        }
    if projective_top_to_sink_pruning == "source_dag":
        if projective_top_to_sink_index is None:
            raise ValueError(
                "source_dag projective top-to-sink pruning requires a pruning index."
            )
        signature["projective_top_to_sink_pruning"] = {
            "mode": "source_dag",
            "criterion": projective_top_to_sink_index.criterion,
            "policy_version": projective_top_to_sink_index.policy_version,
            "mask_sha256": projective_top_to_sink_index.mask_sha256,
            "source_count": len(projective_top_to_sink_index.source_points),
            "sink_count": len(projective_top_to_sink_index.sink_points),
            "comparable_pair_count": (
                projective_top_to_sink_index.comparable_pair_count
            ),
            "rejected_pair_count": projective_top_to_sink_index.rejected_pair_count,
        }
    elif projective_top_to_sink_index is not None:
        raise ValueError(
            "A projective top-to-sink index was supplied while pruning is disabled."
        )
    if socle_cone_pruning != "off":
        signature["socle_cone_pruning"] = {
            "mode": socle_cone_pruning,
            "policy_version": _SOCLE_CONE_POLICY_VERSION,
            "small_complete_paths": _SOCLE_CONE_SMALL_COMPLETE_PATHS,
            "large_complete_paths": _SOCLE_CONE_LARGE_COMPLETE_PATHS,
            "minimum_work_ratio": _SOCLE_CONE_MINIMUM_WORK_RATIO,
        }
    return signature


def _sha256_file(path: PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _support_data_sha256(support_data: ResolutionSupportData) -> str:
    payload = {
        "bounds": list(support_data.bounds.max_grade),
        "top_p0_support": [list(point) for point in support_data.top_p0_support],
        "top_p1_support": [list(point) for point in support_data.top_p1_support],
        "soc_q0_support": [list(point) for point in support_data.soc_q0_support],
        "soc_q1_support": [list(point) for point in support_data.soc_q1_support],
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _checkpoint_layer_supports(
    layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    layer_cap: Optional[int],
) -> Optional[dict[str, object]]:
    if layer_supports is None or layer_cap is None:
        return None
    digest = hashlib.sha256()
    layer_sizes = []
    for layer in sorted(layer_supports):
        normalized_layer = int(layer)
        if normalized_layer > layer_cap:
            continue
        points = sorted(layer_supports[layer])
        layer_sizes.append([normalized_layer, len(points)])
        digest.update(f"layer:{normalized_layer}\n".encode("ascii"))
        for x_coord, y_coord in points:
            digest.update(f"{int(x_coord)},{int(y_coord)}\n".encode("ascii"))
    return {
        "sha256": digest.hexdigest(),
        "layer_sizes": layer_sizes,
    }


def _prepare_parallel_checkpoint(
    checkpoint_path: Optional[Path],
    signature: Mapping[str, object],
    bounds: GridBounds,
    *,
    resume: bool,
) -> tuple[dict[int, _ParallelSearchTaskResult], Optional[int], Optional[TextIO]]:
    if checkpoint_path is None:
        return {}, None, None
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if not resume or not checkpoint_path.exists():
        header = {
            "type": "header",
            "format": _PARALLEL_CHECKPOINT_FORMAT,
            "version": _PARALLEL_CHECKPOINT_VERSION,
            "signature": dict(signature),
        }
        checkpoint_path.write_text(
            _checkpoint_json_line(header) + "\n",
            encoding="utf-8",
        )
        return {}, None, checkpoint_path.open("a", encoding="utf-8")

    results, complete_task_count = _load_parallel_checkpoint(
        checkpoint_path,
        signature,
        bounds,
    )
    return results, complete_task_count, checkpoint_path.open("a", encoding="utf-8")


def _parallel_physical_checkpoint_path(checkpoint_path: Path) -> Path:
    return Path(f"{checkpoint_path}.physical.jsonl")


def _prepare_parallel_physical_checkpoint(
    checkpoint_path: Optional[Path],
    signature: Mapping[str, object],
    bounds: GridBounds,
    *,
    resume: bool,
    completed_task_orders: frozenset[int],
) -> tuple[
    dict[tuple[int, str, int], _ParallelPhysicalCheckpointResult],
    Optional[TextIO],
]:
    if checkpoint_path is None:
        return {}, None
    physical_path = _parallel_physical_checkpoint_path(checkpoint_path)
    if not resume or not physical_path.exists():
        header = {
            "type": "header",
            "format": _PARALLEL_PHYSICAL_CHECKPOINT_FORMAT,
            "version": _PARALLEL_PHYSICAL_CHECKPOINT_VERSION,
            "signature": dict(signature),
        }
        physical_path.write_text(
            _checkpoint_json_line(header) + "\n",
            encoding="utf-8",
        )
        return {}, physical_path.open("a", encoding="utf-8")
    results = _load_parallel_physical_checkpoint(
        physical_path,
        signature,
        bounds,
        completed_task_orders=completed_task_orders,
    )
    return results, physical_path.open("a", encoding="utf-8")


def _load_parallel_physical_checkpoint(
    physical_path: Path,
    expected_signature: Mapping[str, object],
    bounds: GridBounds,
    *,
    completed_task_orders: frozenset[int],
) -> dict[tuple[int, str, int], _ParallelPhysicalCheckpointResult]:
    results: dict[
        tuple[int, str, int], _ParallelPhysicalCheckpointResult
    ] = {}
    header_seen = False
    truncate_at: Optional[int] = None
    with physical_path.open("rb") as checkpoint_file:
        line_index = 0
        while True:
            line_start = checkpoint_file.tell()
            raw_line = checkpoint_file.readline()
            if not raw_line:
                break
            line_index += 1
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                if checkpoint_file.read(1):
                    raise ValueError(
                        f"Physical checkpoint {physical_path} has malformed JSON "
                        f"at line {line_index}."
                    ) from exc
                truncate_at = line_start
                break
            if not isinstance(record, dict):
                raise ValueError(
                    f"Physical checkpoint {physical_path} line {line_index} "
                    "is not an object."
                )
            if not header_seen:
                header_seen = True
                if (
                    record.get("type") != "header"
                    or record.get("format") != _PARALLEL_PHYSICAL_CHECKPOINT_FORMAT
                    or record.get("version") != _PARALLEL_PHYSICAL_CHECKPOINT_VERSION
                ):
                    raise ValueError(
                        f"Physical checkpoint {physical_path} has an incompatible header."
                    )
                if record.get("signature") != dict(expected_signature):
                    raise ValueError(
                        f"Physical checkpoint {physical_path} does not match the "
                        "current inputs or options."
                    )
                continue
            if record.get("type") != "physical_task_result":
                raise ValueError(
                    f"Physical checkpoint {physical_path} has unknown record type "
                    f"{record.get('type')!r} at line {line_index}."
                )
            physical_result = _parallel_physical_result_from_checkpoint(
                record,
                bounds,
            )
            task_order = physical_result.result.task_order
            if task_order in completed_task_orders:
                continue
            key = (
                task_order,
                physical_result.plan_id,
                physical_result.physical_index,
            )
            if key in results:
                raise ValueError(
                    f"Physical checkpoint {physical_path} repeats child {key}."
                )
            results[key] = physical_result
    if not header_seen:
        raise ValueError(
            f"Physical checkpoint {physical_path} has no valid header."
        )
    if truncate_at is not None:
        with physical_path.open("r+b") as checkpoint_file:
            checkpoint_file.truncate(truncate_at)
    return results


def _append_parallel_physical_checkpoint_result(
    checkpoint_file: Optional[TextIO],
    task: _ParallelPhysicalSearchTask,
    result: _ParallelSearchTaskResult,
) -> None:
    if checkpoint_file is None or task.physical_count == 1:
        return
    checkpoint_file.write(
        _checkpoint_json_line(
            _parallel_physical_result_to_checkpoint(task, result)
        )
        + "\n"
    )
    checkpoint_file.flush()


def _load_parallel_checkpoint(
    checkpoint_path: Path,
    expected_signature: Mapping[str, object],
    bounds: GridBounds,
) -> tuple[dict[int, _ParallelSearchTaskResult], Optional[int]]:
    results: dict[int, _ParallelSearchTaskResult] = {}
    complete_task_count: Optional[int] = None
    header_seen = False
    truncate_at: Optional[int] = None
    with checkpoint_path.open("rb") as checkpoint_file:
        line_index = 0
        while True:
            line_start = checkpoint_file.tell()
            raw_line = checkpoint_file.readline()
            if not raw_line:
                break
            line_index += 1
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                if checkpoint_file.read(1):
                    raise ValueError(
                        f"Checkpoint {checkpoint_path} has malformed JSON at line {line_index}."
                    ) from exc
                truncate_at = line_start
                break
            if not isinstance(record, dict):
                raise ValueError(
                    f"Checkpoint {checkpoint_path} line {line_index} is not an object."
                )
            if not header_seen:
                header_seen = True
                if (
                    record.get("type") != "header"
                    or record.get("format") != _PARALLEL_CHECKPOINT_FORMAT
                    or record.get("version") != _PARALLEL_CHECKPOINT_VERSION
                ):
                    raise ValueError(f"Checkpoint {checkpoint_path} has an incompatible header.")
                if record.get("signature") != dict(expected_signature):
                    raise ValueError(
                        f"Checkpoint {checkpoint_path} does not match the current inputs or options."
                    )
                continue

            record_type = record.get("type")
            if record_type == "task_result":
                if complete_task_count is not None:
                    raise ValueError(
                        f"Checkpoint {checkpoint_path} has a task after its completion record."
                    )
                result = _parallel_task_result_from_checkpoint(record, bounds)
                if result.task_order in results:
                    raise ValueError(
                        f"Checkpoint {checkpoint_path} repeats task {result.task_order}."
                    )
                results[result.task_order] = result
            elif record_type == "complete":
                if complete_task_count is not None:
                    raise ValueError(
                        f"Checkpoint {checkpoint_path} repeats its completion record."
                    )
                try:
                    complete_task_count = int(record["task_count"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Checkpoint {checkpoint_path} has an invalid completion record."
                    ) from exc
            else:
                raise ValueError(
                    f"Checkpoint {checkpoint_path} has unknown record type {record_type!r} "
                    f"at line {line_index}."
                )
    if not header_seen:
        raise ValueError(f"Checkpoint {checkpoint_path} has no valid header.")
    if truncate_at is not None:
        with checkpoint_path.open("r+b") as checkpoint_file:
            checkpoint_file.truncate(truncate_at)
    return results, complete_task_count


def _append_parallel_checkpoint_result(
    checkpoint_file: Optional[TextIO],
    result: _ParallelSearchTaskResult,
) -> None:
    if checkpoint_file is None:
        return
    checkpoint_file.write(_checkpoint_json_line(_parallel_task_result_to_checkpoint(result)) + "\n")
    checkpoint_file.flush()


def _append_parallel_checkpoint_complete(
    checkpoint_file: TextIO,
    task_count: int,
) -> None:
    checkpoint_file.write(
        _checkpoint_json_line({"type": "complete", "task_count": task_count}) + "\n"
    )
    checkpoint_file.flush()


def _checkpoint_json_line(record: Mapping[str, object]) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


def _parallel_task_result_to_checkpoint(
    result: _ParallelSearchTaskResult,
) -> dict[str, object]:
    return {
        "type": "task_result",
        "task_order": result.task_order,
        "sink_task_index": result.sink_task_index,
        "source_prefix_index": result.source_prefix_index,
        "source_prefix_count": result.source_prefix_count,
        "sink_indices": list(result.sink_indices),
        "source_prefix_components": (
            None
            if result.source_prefix_components is None
            else [
                {
                    "indices": list(component.indices),
                    "include_descendants": component.include_descendants,
                }
                for component in result.source_prefix_components
            ]
        ),
        "conditioned_source_antichains_visited": (
            result.conditioned_source_antichains_visited
        ),
        "generated_count": result.generated_count,
        "geometry_rejected_count": result.geometry_rejected_count,
        "socle_layer_rejected_count": result.socle_layer_rejected_count,
        "radical_layer_rejected_count": result.radical_layer_rejected_count,
        "retained_count": result.retained_count,
        "nonzero_multiplicities": [
            {
                "local_interval_index": record.local_interval_index,
                "candidate": _candidate_to_checkpoint(record.candidate),
                "multiplicity": record.multiplicity,
                "rank_with_g3": record.rank_with_g3,
                "rank_without_g3": record.rank_without_g3,
            }
            for record in result.nonzero_multiplicities
        ],
    }


def _parallel_physical_result_to_checkpoint(
    task: _ParallelPhysicalSearchTask,
    result: _ParallelSearchTaskResult,
) -> dict[str, object]:
    _validate_checkpoint_task_result(task.worker_task, result)
    payload = _parallel_task_result_to_checkpoint(result)
    payload.update(
        {
            "type": "physical_task_result",
            "plan_id": task.plan_id,
            "physical_index": task.physical_index,
            "physical_count": task.physical_count,
            "logical_source_prefix_components": (
                _source_prefix_components_payload(
                    task.logical_task.source_prefix_components
                )
            ),
        }
    )
    return payload


def _source_prefix_components_from_payload(
    payload: object,
) -> Optional[tuple[_SourcePrefixComponent, ...]]:
    if payload is None:
        return None
    return tuple(
        _SourcePrefixComponent(
            indices=tuple(int(index) for index in component["indices"]),
            include_descendants=bool(component["include_descendants"]),
        )
        for component in payload
    )


def _parallel_task_result_from_checkpoint(
    payload: Mapping[str, object],
    bounds: GridBounds,
) -> _ParallelSearchTaskResult:
    try:
        source_prefix_components = _source_prefix_components_from_payload(
            payload["source_prefix_components"]
        )
        records = tuple(
            _ParallelNonzeroMultiplicity(
                local_interval_index=int(record["local_interval_index"]),
                candidate=_candidate_from_checkpoint(record["candidate"], bounds),
                multiplicity=int(record["multiplicity"]),
                rank_with_g3=int(record["rank_with_g3"]),
                rank_without_g3=int(record["rank_without_g3"]),
            )
            for record in payload["nonzero_multiplicities"]
        )
        return _ParallelSearchTaskResult(
            task_order=int(payload["task_order"]),
            sink_task_index=int(payload["sink_task_index"]),
            source_prefix_index=int(payload["source_prefix_index"]),
            source_prefix_count=int(payload["source_prefix_count"]),
            sink_indices=tuple(int(index) for index in payload["sink_indices"]),
            source_prefix_components=source_prefix_components,
            conditioned_source_antichains_visited=int(
                payload["conditioned_source_antichains_visited"]
            ),
            generated_count=int(payload["generated_count"]),
            geometry_rejected_count=int(payload.get("geometry_rejected_count", 0)),
            socle_layer_rejected_count=int(payload.get("socle_layer_rejected_count", 0)),
            radical_layer_rejected_count=int(payload.get("radical_layer_rejected_count", 0)),
            retained_count=int(payload["retained_count"]),
            nonzero_multiplicities=records,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Checkpoint contains an invalid task-result record.") from exc


def _parallel_physical_result_from_checkpoint(
    payload: Mapping[str, object],
    bounds: GridBounds,
) -> _ParallelPhysicalCheckpointResult:
    try:
        plan_id = str(payload["plan_id"])
        if len(plan_id) != 64 or any(
            character not in "0123456789abcdef" for character in plan_id
        ):
            raise ValueError("invalid plan digest")
        physical_index = int(payload["physical_index"])
        physical_count = int(payload["physical_count"])
        if physical_count < 2 or not 1 <= physical_index <= physical_count:
            raise ValueError("invalid physical child position")
        logical_components = _source_prefix_components_from_payload(
            payload["logical_source_prefix_components"]
        )
        result = _parallel_task_result_from_checkpoint(payload, bounds)
        return _ParallelPhysicalCheckpointResult(
            logical_source_prefix_components=logical_components,
            plan_id=plan_id,
            physical_index=physical_index,
            physical_count=physical_count,
            result=result,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Physical checkpoint contains an invalid task-result record."
        ) from exc


def _candidate_to_checkpoint(candidate: IntervalCandidate) -> dict[str, object]:
    return {
        "src": _checkpoint_points(candidate.src),
        "snk": _checkpoint_points(candidate.snk),
        "src_1_circ": _checkpoint_points(candidate.src_1_circ),
        "src_uuset": _checkpoint_points(candidate.src_uuset),
        "snk_1_circ": _checkpoint_points(candidate.snk_1_circ),
        "snk_ddset": _checkpoint_points(candidate.snk_ddset),
    }


def _candidate_from_checkpoint(
    payload: object,
    bounds: GridBounds,
) -> IntervalCandidate:
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint candidate is not an object.")
    src = _checkpoint_points_from_payload(payload.get("src"))
    snk = _checkpoint_points_from_payload(payload.get("snk"))
    column_ranges = _interval_column_ranges(src, snk, bounds)
    if column_ranges is None:
        raise ValueError("Checkpoint candidate has an empty interval hull.")
    return IntervalCandidate(
        interval=Interval(src, snk),
        src=src,
        snk=snk,
        src_1_circ=_checkpoint_points_from_payload(payload.get("src_1_circ")),
        src_uuset=_checkpoint_points_from_payload(payload.get("src_uuset")),
        snk_1_circ=_checkpoint_points_from_payload(payload.get("snk_1_circ")),
        snk_ddset=_checkpoint_points_from_payload(payload.get("snk_ddset")),
        column_ranges=column_ranges,
        points=None,
    )


def _checkpoint_points(points: Iterable[GridPoint]) -> list[list[int]]:
    return [[int(point[0]), int(point[1])] for point in points]


def _checkpoint_points_from_payload(payload: object) -> tuple[GridPoint, ...]:
    if not isinstance(payload, list):
        raise ValueError("Checkpoint point collection is not a list.")
    points = []
    for point in payload:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError("Checkpoint contains an invalid grid point.")
        points.append((int(point[0]), int(point[1])))
    return tuple(points)


def _compute_auto_interval_multiplicities(
    presentation: ProjectivePresentationData,
    copresentation: InjectiveCopresentationData,
    candidates: Iterable[IntervalCandidate],
    *,
    output_path: Optional[PathLike],
    warmup_candidate_count: int,
    timing_tolerance: float,
    single_sink_transition_basis: bool = False,
) -> tuple[IntervalMultiplicityComputation, MultiplicityMethodSelection]:
    candidate_iterator = iter(candidates)
    warmup_candidates = tuple(islice(candidate_iterator, warmup_candidate_count))
    projective_cache = _ProjectiveBlockAssemblyCache()
    injective_cache = _InjectiveBlockAssemblyCache()
    projective_evaluator = (
        _ProjectiveSingleSinkTransitionEvaluator(
            presentation,
            projective_cache,
        )
        if single_sink_transition_basis
        else None
    )

    projective_values: tuple[tuple[int, int, int], ...] = ()
    injective_values: tuple[tuple[int, int, int], ...] = ()
    projective_seconds: Optional[float] = None
    injective_seconds: Optional[float] = None
    projective_work, injective_work = _estimated_warmup_work(
        warmup_candidates,
        presentation,
        copresentation,
    )

    if warmup_candidates:
        start = perf_counter()
        projective_values = tuple(
            (
                projective_evaluator.evaluate(candidate)
                if projective_evaluator is not None
                else _interval_multiplicity(
                    candidate,
                    presentation,
                    projective_cache,
                )
            )
            for candidate in warmup_candidates
        )
        projective_seconds = perf_counter() - start

        start = perf_counter()
        injective_values = tuple(
            _interval_multiplicity_from_injective(candidate, copresentation, injective_cache)
            for candidate in warmup_candidates
        )
        injective_seconds = perf_counter() - start

        for interval_index, (projective_value, injective_value) in enumerate(
            zip(projective_values, injective_values),
            start=1,
        ):
            if projective_value[0] != injective_value[0]:
                raise ValueError(
                    "Projective and injective multiplicity formulas disagree during automatic "
                    f"warmup at candidate {interval_index}: "
                    f"projective={projective_value[0]}, injective={injective_value[0]}."
                )

        primary_method, reason = _select_auto_primary_method(
            projective_seconds,
            injective_seconds,
            projective_work,
            injective_work,
            timing_tolerance,
        )
    else:
        primary_method = "projective" if projective_work <= injective_work else "injective"
        reason = "No candidates were retained; selected by the presentation-size estimate."

    verification_method = "injective" if primary_method == "projective" else "projective"
    selection = MultiplicityMethodSelection(
        requested_method="auto",
        primary_method=primary_method,
        verification_method=verification_method,
        p0_size=len(presentation.p0_grades),
        p1_size=len(presentation.p1_grades),
        q0_size=len(copresentation.q0_grades),
        q1_size=len(copresentation.q1_grades),
        warmup_verified=bool(warmup_candidates),
        warmup_candidate_count=len(warmup_candidates),
        projective_warmup_seconds=projective_seconds,
        injective_warmup_seconds=injective_seconds,
        projective_estimated_work=projective_work,
        injective_estimated_work=injective_work,
        warmup_consistent=True,
        reason=reason,
    )

    if primary_method == "projective":
        source = presentation
        source_kind = "projective_presentation"
        source_path = presentation.projective_path
        warmup_values = projective_values
        evaluate = (
            projective_evaluator.evaluate
            if projective_evaluator is not None
            else lambda candidate: _interval_multiplicity(
                candidate,
                presentation,
                projective_cache,
            )
        )
        default_output = _default_multiplicity_output_path(presentation.projective_path or "projective.txt")
    else:
        source = copresentation
        source_kind = "injective_copresentation"
        source_path = copresentation.injective_path
        warmup_values = injective_values
        evaluate = lambda candidate: _interval_multiplicity_from_injective(
            candidate,
            copresentation,
            injective_cache,
        )
        default_output = _default_injective_multiplicity_output_path(
            copresentation.injective_path or "injective.txt"
        )

    nonzero: list[IntervalMultiplicity] = []
    for interval_index, (candidate, value) in enumerate(
        zip(warmup_candidates, warmup_values),
        start=1,
    ):
        _append_nonzero_multiplicity(nonzero, interval_index, candidate, value)

    candidate_count = len(warmup_candidates)
    for interval_index, candidate in enumerate(candidate_iterator, start=candidate_count + 1):
        candidate_count = interval_index
        _append_nonzero_multiplicity(nonzero, interval_index, candidate, evaluate(candidate))

    output = Path(output_path) if output_path is not None else default_output
    if candidate_count == 0:
        message = (
            f"Auto-selected {primary_method} by presentation-size estimate. "
            "No interval candidates were retained in Step 1; the persistence module has no "
            "interval summand candidates."
        )
        skipped = True
    else:
        message = (
            f"Auto-selected {primary_method} after checking {len(warmup_candidates)} warmup "
            f"candidates with both formulas. Computed multiplicities for {candidate_count} "
            f"interval candidates; {len(nonzero)} have nonzero multiplicity."
        )
        if not nonzero:
            message += " No interval summand was detected among the retained candidates."
        skipped = False

    result = IntervalMultiplicityComputation(
        presentation=source,
        candidate_count=candidate_count,
        nonzero_multiplicities=tuple(nonzero),
        output_path=output,
        skipped=skipped,
        message=message,
        source_kind=source_kind,
        source_path=source_path,
    )
    write_interval_multiplicities_text(result, output)
    return result, selection


def _append_nonzero_multiplicity(
    destination: list[IntervalMultiplicity],
    interval_index: int,
    candidate: IntervalCandidate,
    value: tuple[int, int, int],
) -> None:
    multiplicity, rank_with_g3, rank_without_g3 = value
    if multiplicity:
        destination.append(
            IntervalMultiplicity(
                interval_index=interval_index,
                candidate=candidate,
                multiplicity=multiplicity,
                rank_with_g3=rank_with_g3,
                rank_without_g3=rank_without_g3,
            )
        )


def _normalize_projective_top_to_sink_pruning(mode: str) -> str:
    normalized = str(mode).strip().lower()
    if normalized not in {"off", "source_dag"}:
        raise ValueError(
            "projective_top_to_sink_pruning must be 'off' or 'source_dag', "
            f"got {mode!r}."
        )
    return normalized


def _normalize_multiplicity_method(method: str) -> str:
    normalized = str(method).strip().lower()
    if normalized not in {"auto", "projective", "injective"}:
        raise ValueError(
            "multiplicity_method must be 'auto', 'projective', or 'injective', "
            f"got {method!r}."
        )
    return normalized


def _available_method_selection(
    *,
    requested_method: str,
    primary_method: str,
    presentation: Optional[ProjectivePresentationData],
    copresentation: Optional[InjectiveCopresentationData],
) -> MultiplicityMethodSelection:
    projective_available = presentation is not None
    injective_available = copresentation is not None
    if primary_method == "projective" and not projective_available:
        raise ValueError("The projective formula is not available.")
    if primary_method == "injective" and not injective_available:
        raise ValueError("The injective formula is not available.")

    p0_size = 0 if presentation is None else len(presentation.p0_grades)
    p1_size = 0 if presentation is None else len(presentation.p1_grades)
    q0_size = 0 if copresentation is None else len(copresentation.q0_grades)
    q1_size = 0 if copresentation is None else len(copresentation.q1_grades)
    projective_work = (
        0
        if presentation is None
        else _estimated_rank_work(p0_size, p0_size + p1_size)
    )
    injective_work = (
        0
        if copresentation is None
        else _estimated_rank_work(q0_size, q0_size + q1_size)
    )
    verification_method: Optional[str] = None
    if primary_method == "projective" and injective_available:
        verification_method = "injective"
    elif primary_method == "injective" and projective_available:
        verification_method = "projective"
    reason = (
        f"The {primary_method} method was requested explicitly."
        if requested_method != "auto"
        else f"Only the {primary_method} formula input is available."
    )
    return MultiplicityMethodSelection(
        requested_method=requested_method,
        primary_method=primary_method,
        verification_method=verification_method,
        p0_size=p0_size,
        p1_size=p1_size,
        q0_size=q0_size,
        q1_size=q1_size,
        projective_available=projective_available,
        injective_available=injective_available,
        projective_estimated_work=projective_work,
        injective_estimated_work=injective_work,
        reason=reason,
    )


def _explicit_method_selection(
    method: str,
    presentation: Optional[ProjectivePresentationData],
    copresentation: Optional[InjectiveCopresentationData],
) -> MultiplicityMethodSelection:
    return _available_method_selection(
        requested_method=method,
        primary_method=method,
        presentation=presentation,
        copresentation=copresentation,
    )


def _estimated_warmup_work(
    candidates: Sequence[IntervalCandidate],
    presentation: ProjectivePresentationData,
    copresentation: InjectiveCopresentationData,
) -> tuple[int, int]:
    if not candidates:
        projective_shape = (
            len(presentation.p0_grades),
            len(presentation.p0_grades) + len(presentation.p1_grades),
        )
        injective_shape = (
            len(copresentation.q0_grades),
            len(copresentation.q0_grades) + len(copresentation.q1_grades),
        )
        return _estimated_rank_work(*projective_shape), _estimated_rank_work(*injective_shape)

    projective_work = 0
    injective_work = 0
    for candidate in candidates:
        source_count = len(candidate.src)
        sink_count = len(candidate.snk)
        upper_count = len(candidate.src_1_circ) + len(candidate.src_uuset)
        lower_count = len(candidate.snk_ddset) + len(candidate.snk_1_circ)

        projective_rows = len(presentation.p0_grades) * (upper_count + sink_count)
        projective_columns = (
            len(presentation.p0_grades) * (source_count + lower_count)
            + len(presentation.p1_grades) * (upper_count + sink_count)
        )
        injective_rows = len(copresentation.q0_grades) * (source_count + lower_count)
        injective_columns = (
            len(copresentation.q0_grades) * (upper_count + sink_count)
            + len(copresentation.q1_grades) * (source_count + lower_count)
        )
        projective_work += _estimated_rank_work(projective_rows, projective_columns)
        injective_work += _estimated_rank_work(injective_rows, injective_columns)
    return projective_work, injective_work


def _estimated_rank_work(row_count: int, column_count: int) -> int:
    if row_count <= 0:
        return 0
    bit_words = max(1, (column_count + 29) // 30)
    pivot_bound = max(1, min(row_count, max(1, column_count)))
    return row_count * pivot_bound * bit_words


def _select_auto_primary_method(
    projective_seconds: float,
    injective_seconds: float,
    projective_work: int,
    injective_work: int,
    timing_tolerance: float,
) -> tuple[str, str]:
    slower_time = max(projective_seconds, injective_seconds)
    timing_gap = abs(projective_seconds - injective_seconds)
    if slower_time > 0.0 and timing_gap > timing_tolerance * slower_time:
        method = "projective" if projective_seconds < injective_seconds else "injective"
        return method, "Selected by the measured warmup runtime."

    if projective_work != injective_work:
        method = "projective" if projective_work < injective_work else "injective"
        return method, "Warmup runtimes were close; selected by the estimated GF(2) rank workload."
    return "projective", "Warmup runtime and workload estimates tied; selected projective deterministically."


def compute_interval_multiplicities_from_injective_candidate_result(
    candidate_result: IntervalCandidateComputation,
    injective_txt: Optional[PathLike] = None,
    output_path: Optional[PathLike] = None,
) -> IntervalMultiplicityComputation:
    """Compute interval multiplicities from the injective copresentation in Step 1."""

    injective_path = Path(injective_txt) if injective_txt is not None else candidate_result.support_data.injective_path
    if injective_path is None:
        raise ValueError("candidate_result does not record an injective coresolution path.")
    return compute_interval_multiplicities_from_injective_copresentation(
        injective_path,
        candidate_result.candidates,
        output_path=output_path,
    )


def compute_interval_multiplicities(
    projective_txt: PathLike,
    candidates: Iterable[IntervalCandidate],
    output_path: Optional[PathLike] = None,
    *,
    single_sink_transition_basis: bool = False,
) -> IntervalMultiplicityComputation:
    """Compute nonzero interval multiplicities from retained interval candidates.

    The implementation follows Theorem ``formula-pp(M)-icp(ass)`` and the fast
    block-matrix convention in Proposition ``fast-way-block-matrices`` from the
    local manuscript.  Only nonzero multiplicities are stored in the returned
    result and in the optional txt report.  The optional single-sink transition
    basis changes only block assembly/elimination order and falls back to this
    original formula for unsupported candidates.
    """

    presentation = load_projective_presentation_data(projective_txt)
    output = Path(output_path) if output_path is not None else _default_multiplicity_output_path(projective_txt)

    nonzero: list[IntervalMultiplicity] = []
    block_cache = _ProjectiveBlockAssemblyCache()
    if not isinstance(single_sink_transition_basis, bool):
        raise ValueError("single_sink_transition_basis must be a boolean.")
    transition_evaluator = (
        _ProjectiveSingleSinkTransitionEvaluator(
            presentation,
            block_cache,
        )
        if single_sink_transition_basis
        else None
    )
    candidate_count = 0
    for interval_index, candidate in enumerate(candidates, start=1):
        candidate_count = interval_index
        multiplicity, rank_with_g3, rank_without_g3 = (
            transition_evaluator.evaluate(candidate)
            if transition_evaluator is not None
            else _interval_multiplicity(
                candidate,
                presentation,
                block_cache,
            )
        )
        if multiplicity:
            nonzero.append(
                IntervalMultiplicity(
                    interval_index=interval_index,
                    candidate=candidate,
                    multiplicity=multiplicity,
                    rank_with_g3=rank_with_g3,
                    rank_without_g3=rank_without_g3,
                )
            )

    if candidate_count == 0:
        result = IntervalMultiplicityComputation(
            presentation=presentation,
            candidate_count=0,
            nonzero_multiplicities=(),
            output_path=output,
            skipped=True,
            message="No interval candidates were retained in Step 1; the persistence module has no interval summand candidates.",
            source_kind="projective_presentation",
            source_path=presentation.projective_path,
        )
        write_interval_multiplicities_text(result, output)
        return result

    message = (
        f"Computed multiplicities for {candidate_count} interval candidates; "
        f"{len(nonzero)} have nonzero multiplicity."
    )
    if not nonzero:
        message += " No interval summand was detected among the retained candidates."
    result = IntervalMultiplicityComputation(
        presentation=presentation,
        candidate_count=candidate_count,
        nonzero_multiplicities=tuple(nonzero),
        output_path=output,
        skipped=False,
        message=message,
        source_kind="projective_presentation",
        source_path=presentation.projective_path,
    )
    write_interval_multiplicities_text(result, output)
    return result


def compute_interval_multiplicities_from_injective_copresentation(
    injective_txt: PathLike,
    candidates: Iterable[IntervalCandidate],
    output_path: Optional[PathLike] = None,
) -> IntervalMultiplicityComputation:
    """Compute nonzero interval multiplicities from an injective copresentation.

    This implements the dual formula in Theorem ``formula-icp(M)-pp(ass)``.
    The block ranks are built directly from the finite-grid copresentation
    matrix ``Q^0 -> Q^1`` over GF(2).
    """

    copresentation = load_injective_copresentation_data(injective_txt)
    output = (
        Path(output_path)
        if output_path is not None
        else _default_injective_multiplicity_output_path(injective_txt)
    )

    nonzero: list[IntervalMultiplicity] = []
    block_cache = _InjectiveBlockAssemblyCache()
    candidate_count = 0
    for interval_index, candidate in enumerate(candidates, start=1):
        candidate_count = interval_index
        multiplicity, rank_with_g3, rank_without_g3 = _interval_multiplicity_from_injective(
            candidate,
            copresentation,
            block_cache,
        )
        if multiplicity:
            nonzero.append(
                IntervalMultiplicity(
                    interval_index=interval_index,
                    candidate=candidate,
                    multiplicity=multiplicity,
                    rank_with_g3=rank_with_g3,
                    rank_without_g3=rank_without_g3,
                )
            )

    if candidate_count == 0:
        result = IntervalMultiplicityComputation(
            presentation=copresentation,
            candidate_count=0,
            nonzero_multiplicities=(),
            output_path=output,
            skipped=True,
            message="No interval candidates were retained in Step 1; the persistence module has no interval summand candidates.",
            source_kind="injective_copresentation",
            source_path=copresentation.injective_path,
        )
        write_interval_multiplicities_text(result, output)
        return result

    message = (
        f"Computed multiplicities from injective copresentation for {candidate_count} "
        f"interval candidates; {len(nonzero)} have nonzero multiplicity."
    )
    if not nonzero:
        message += " No interval summand was detected among the retained candidates."
    result = IntervalMultiplicityComputation(
        presentation=copresentation,
        candidate_count=candidate_count,
        nonzero_multiplicities=tuple(nonzero),
        output_path=output,
        skipped=False,
        message=message,
        source_kind="injective_copresentation",
        source_path=copresentation.injective_path,
    )
    write_interval_multiplicities_text(result, output)
    return result


def compare_interval_multiplicity_methods(
    candidate_result: IntervalCandidateComputation,
    *,
    projective_output_path: Optional[PathLike] = None,
    injective_output_path: Optional[PathLike] = None,
    comparison_output_path: Optional[PathLike] = None,
) -> IntervalMultiplicityComparison:
    """Compute multiplicities both ways and compare every candidate multiplicity."""

    projective_path = candidate_result.support_data.projective_path
    injective_path = candidate_result.support_data.injective_path
    if projective_path is None:
        raise ValueError("candidate_result does not record a projective resolution path.")
    if injective_path is None:
        raise ValueError("candidate_result does not record an injective coresolution path.")

    projective_result = compute_interval_multiplicities(
        projective_path,
        candidate_result.candidates,
        output_path=projective_output_path,
    )
    injective_result = compute_interval_multiplicities_from_injective_copresentation(
        injective_path,
        candidate_result.candidates,
        output_path=injective_output_path,
    )
    comparison_output = Path(comparison_output_path) if comparison_output_path is not None else None
    return compare_interval_multiplicity_results(
        projective_result,
        injective_result,
        candidates=candidate_result.candidates,
        output_path=comparison_output,
    )


def compare_interval_multiplicity_results(
    projective_result: IntervalMultiplicityComputation,
    injective_result: IntervalMultiplicityComputation,
    *,
    candidates: Optional[Sequence[IntervalCandidate]] = None,
    output_path: Optional[PathLike] = None,
) -> IntervalMultiplicityComparison:
    """Compare two interval multiplicity computations candidate-by-candidate.

    A complete candidate sequence is optional because any mismatch has a
    nonzero record on at least one side, and that record already carries the
    corresponding candidate.  Omitting ``candidates`` keeps a regenerated
    large-grid comparison streaming.
    """

    if projective_result.candidate_count != injective_result.candidate_count:
        raise ValueError(
            "Cannot compare multiplicity results with different candidate counts: "
            f"{projective_result.candidate_count} and {injective_result.candidate_count}."
        )

    projective_records = {
        record.interval_index: record for record in projective_result.nonzero_multiplicities
    }
    injective_records = {
        record.interval_index: record for record in injective_result.nonzero_multiplicities
    }
    candidate_by_index = (
        {index: candidate for index, candidate in enumerate(candidates, start=1)}
        if candidates is not None
        else {}
    )
    mismatches = []
    for interval_index in sorted(set(projective_records).union(injective_records)):
        projective_record = projective_records.get(interval_index)
        injective_record = injective_records.get(interval_index)
        projective_multiplicity = projective_record.multiplicity if projective_record is not None else 0
        injective_multiplicity = injective_record.multiplicity if injective_record is not None else 0
        if projective_multiplicity != injective_multiplicity:
            candidate = candidate_by_index.get(interval_index)
            if candidate is None:
                source_record = projective_record if projective_record is not None else injective_record
                if source_record is None:
                    raise RuntimeError(f"Missing candidate for mismatch at interval {interval_index}.")
                candidate = source_record.candidate
            mismatches.append(
                (
                    interval_index,
                    projective_multiplicity,
                    injective_multiplicity,
                    candidate,
                )
            )

    result = IntervalMultiplicityComparison(
        projective_result=projective_result,
        injective_result=injective_result,
        consistent=not mismatches,
        mismatches=tuple(mismatches),
        output_path=Path(output_path) if output_path is not None else None,
    )
    if result.output_path is not None:
        write_interval_multiplicity_comparison_text(result, result.output_path)
    return result


def load_interval_multiplicities_text(path: PathLike) -> IntervalMultiplicityComputation:
    """Load a txt file written by ``write_interval_multiplicities_text``.

    The saved file stores only nonzero intervals.  This loader reconstructs the
    compact interval candidates needed for downstream previews and
    visualization; it does not recompute any rank formula.
    """

    input_path = Path(path)
    raw_lines = input_path.read_text(encoding="utf-8").splitlines()
    header: dict[str, str] = {}
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith("#"):
            break
        content = stripped[1:].strip()
        key, separator, value = content.partition(":")
        if separator:
            header[key.strip()] = value.strip()

    try:
        bounds = GridBounds(_parse_grid_max_header(header["grid max"]))
    except KeyError as exc:
        raise CandidateParseError(f"Missing grid max header in {input_path}.") from exc

    source_kind = header.get("source_kind", "projective_presentation")
    source_path = _optional_path_from_header(header.get("source_path"))
    presentation = _empty_presentation_for_loaded_multiplicities(source_kind, bounds, source_path)

    records: list[IntervalMultiplicity] = []
    current: dict[str, str] = {}

    def flush_current() -> None:
        if not current:
            return
        if "interval_index" not in current:
            raise CandidateParseError(f"Malformed interval record in {input_path}: missing interval index.")
        src = _parse_points_field(current.get("src", "-"))
        snk = _parse_points_field(current.get("snk", "-"))
        column_ranges = _interval_column_ranges(src, snk, bounds)
        if column_ranges is None:
            raise CandidateParseError(f"Interval in {input_path} has an empty hull: src={src}, snk={snk}.")
        candidate = IntervalCandidate(
            interval=Interval(src, snk),
            src=src,
            snk=snk,
            src_1_circ=_parse_points_field(current.get("src_1_circ", "-")),
            src_uuset=_parse_points_field(current.get("src_uuset", "-")),
            snk_1_circ=_parse_points_field(current.get("snk_1_circ", "-")),
            snk_ddset=_parse_points_field(current.get("snk_ddset", "-")),
            column_ranges=column_ranges,
            points=None,
        )
        records.append(
            IntervalMultiplicity(
                interval_index=int(current["interval_index"]),
                candidate=candidate,
                multiplicity=int(current.get("multiplicity", "0")),
                rank_with_g3=int(current.get("rank_with_g3", "0")),
                rank_without_g3=int(current.get("rank_without_g3", "0")),
            )
        )

    for raw_line in raw_lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("interval "):
            flush_current()
            current = {"interval_index": line.split(maxsplit=1)[1].strip()}
            continue
        key, separator, value = line.partition(":")
        if separator:
            current[key.strip()] = value.strip()
    flush_current()

    return IntervalMultiplicityComputation(
        presentation=presentation,
        candidate_count=int(header.get("candidate_intervals", len(records))),
        nonzero_multiplicities=tuple(records),
        output_path=input_path,
        skipped=_parse_bool_header(header.get("skipped", "False")),
        message=header.get("message", ""),
        source_kind=source_kind,
        source_path=source_path,
    )


def write_interval_multiplicities_text(
    result: IntervalMultiplicityComputation,
    path: PathLike,
) -> Path:
    """Write nonzero multiplicities without serializing local filesystem paths."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    source = result.presentation
    lines = [
        "# finite_grid_interval_multiplicities",
        f"# source_kind: {result.source_kind}",
        "# grid min: 0 0",
        f"# grid max: {_format_point_plain(source.bounds.max_grade)}",
        f"# candidate_intervals: {result.candidate_count}",
        f"# nonzero_intervals: {len(result.nonzero_multiplicities)}",
        f"# skipped: {result.skipped}",
        f"# message: {result.message}",
    ]

    for record in result.nonzero_multiplicities:
        candidate = record.candidate
        lines.extend(
            [
                "",
                f"interval {record.interval_index}",
                f"multiplicity: {record.multiplicity}",
                f"size: {candidate.size}",
                f"src: {_format_points(candidate.src)}",
                f"snk: {_format_points(candidate.snk)}",
                f"src_1_circ: {_format_points(candidate.src_1_circ)}",
                f"src_uuset: {_format_points(candidate.src_uuset)}",
                f"snk_1_circ: {_format_points(candidate.snk_1_circ)}",
                f"snk_ddset: {_format_points(candidate.snk_ddset)}",
            ]
        )

    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def write_interval_multiplicity_comparison_text(
    result: IntervalMultiplicityComparison,
    path: PathLike,
) -> Path:
    """Write a summary comparing projective and injective multiplicity outputs."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# finite_grid_interval_multiplicity_comparison",
        f"# candidate_intervals: {result.projective_result.candidate_count}",
        f"# projective_nonzero: {len(result.projective_result.nonzero_multiplicities)}",
        f"# injective_nonzero: {len(result.injective_result.nonzero_multiplicities)}",
        f"# consistent: {result.consistent}",
        f"# mismatches: {len(result.mismatches)}",
    ]
    for interval_index, projective_multiplicity, injective_multiplicity, candidate in result.mismatches:
        lines.extend(
            [
                "",
                f"interval {interval_index}",
                f"projective_multiplicity: {projective_multiplicity}",
                f"injective_multiplicity: {injective_multiplicity}",
                f"src: {_format_points(candidate.src)}",
                f"snk: {_format_points(candidate.snk)}",
            ]
        )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


@dataclass(frozen=True)
class _CoefficientMatrix:
    row_labels: tuple[GridPoint, ...]
    col_labels: tuple[GridPoint, ...]
    rows: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.rows) != len(self.row_labels):
            raise ValueError("Coefficient matrix row count does not match row labels.")
        column_count = len(self.col_labels)
        for row in self.rows:
            if row < 0 or row.bit_length() > column_count:
                raise ValueError("Coefficient matrix row contains a column outside the label range.")


def _interval_multiplicity(
    candidate: IntervalCandidate,
    presentation: ProjectivePresentationData,
    block_cache: Optional[_ProjectiveBlockAssemblyCache] = None,
) -> tuple[int, int, int]:
    if len(candidate.column_ranges) != presentation.bounds.max_grade[0] + 1:
        raise ValueError("Candidate column ranges do not match the projective presentation grid.")

    g1 = _g1_coefficient_matrix(candidate)
    g2 = _g2_coefficient_matrix(candidate)
    g3 = _g3_coefficient_matrix(candidate)
    rank_with_g3, rank_without_g3 = _projective_multiplicity_block_ranks(
        presentation,
        g1,
        g2,
        g3,
        block_cache or _ProjectiveBlockAssemblyCache(),
    )
    multiplicity = rank_with_g3 - rank_without_g3
    if multiplicity < 0:
        raise ValueError(
            "Computed a negative interval multiplicity. This indicates an inconsistent block construction."
        )
    return multiplicity, rank_with_g3, rank_without_g3


def _interval_multiplicity_from_injective(
    candidate: IntervalCandidate,
    copresentation: InjectiveCopresentationData,
    block_cache: Optional[_InjectiveBlockAssemblyCache] = None,
) -> tuple[int, int, int]:
    if len(candidate.column_ranges) != copresentation.bounds.max_grade[0] + 1:
        raise ValueError("Candidate column ranges do not match the injective copresentation grid.")

    g1 = _g1_coefficient_matrix(candidate)
    g2 = _g2_coefficient_matrix(candidate)
    g3 = _g3_coefficient_matrix(candidate)
    rank_with_g3, rank_without_g3 = _injective_multiplicity_block_ranks(
        copresentation,
        g1,
        g2,
        g3,
        block_cache or _InjectiveBlockAssemblyCache(),
    )
    multiplicity = rank_with_g3 - rank_without_g3
    if multiplicity < 0:
        raise ValueError(
            "Computed a negative interval multiplicity from injective data. "
            "This indicates an inconsistent block construction."
        )
    return multiplicity, rank_with_g3, rank_without_g3


def _g1_coefficient_matrix(candidate: IntervalCandidate) -> _CoefficientMatrix:
    row_labels = candidate.src_1_circ + candidate.src_uuset
    col_labels = candidate.src
    rows: list[int] = []

    for row_label in candidate.src_1_circ:
        row_bits = 0
        for col_index, source in enumerate(col_labels):
            if _leq(source, row_label):
                row_bits ^= 1 << col_index
        rows.append(row_bits)

    for row_label in candidate.src_uuset:
        choice = _choose_source_for_proper_source(row_label, col_labels)
        rows.append(1 << col_labels.index(choice))

    return _CoefficientMatrix(row_labels=row_labels, col_labels=col_labels, rows=tuple(rows))


def _g2_coefficient_matrix(candidate: IntervalCandidate) -> _CoefficientMatrix:
    row_labels = candidate.snk
    col_labels = candidate.snk_ddset + candidate.snk_1_circ
    rows = [0 for _ in row_labels]

    for col_index, col_label in enumerate(candidate.snk_ddset):
        choice = _choose_sink_for_proper_sink(col_label, row_labels)
        rows[row_labels.index(choice)] ^= 1 << col_index

    sink_1_offset = len(candidate.snk_ddset)
    for offset, col_label in enumerate(candidate.snk_1_circ):
        col_index = sink_1_offset + offset
        for row_index, sink in enumerate(row_labels):
            if _leq(col_label, sink):
                rows[row_index] ^= 1 << col_index

    return _CoefficientMatrix(row_labels=row_labels, col_labels=col_labels, rows=tuple(rows))


def _g3_coefficient_matrix(candidate: IntervalCandidate) -> _CoefficientMatrix:
    row_labels = candidate.snk
    col_labels = candidate.src
    rows = [0 for _ in row_labels]
    sink, source = _choose_sink_source_path(candidate)
    rows[row_labels.index(sink)] = 1 << col_labels.index(source)
    return _CoefficientMatrix(row_labels=row_labels, col_labels=col_labels, rows=tuple(rows))


def _choose_source_for_proper_source(
    proper_source: GridPoint,
    sources: Sequence[GridPoint],
) -> GridPoint:
    for source in sources:
        if _leq(source, proper_source):
            return source
    raise ValueError(f"No source in {sources!r} is <= proper source {proper_source}.")


def _choose_sink_for_proper_sink(
    proper_sink: GridPoint,
    sinks: Sequence[GridPoint],
) -> GridPoint:
    for sink in sinks:
        if _leq(proper_sink, sink):
            return sink
    raise ValueError(f"No sink in {sinks!r} is >= proper sink {proper_sink}.")


def _choose_sink_source_path(candidate: IntervalCandidate) -> tuple[GridPoint, GridPoint]:
    for sink in candidate.snk:
        for source in candidate.src:
            if _leq(source, sink):
                return sink, source
    raise ValueError(f"Interval candidate has no comparable source-sink pair: {candidate!r}.")


def _multiplicity_block_rank(
    presentation: ProjectivePresentationData,
    g1: _CoefficientMatrix,
    g2: _CoefficientMatrix,
    g3: _CoefficientMatrix,
    *,
    include_g3: bool,
) -> int:
    cache = _ProjectiveBlockAssemblyCache()
    rows, top_row_count, group_1_offset = _projective_common_block_rows(
        presentation,
        g1,
        g2,
        cache,
    )
    if include_g3:
        _add_pprime_g_block(
            rows,
            top_row_count,
            group_1_offset,
            presentation,
            g3,
            cache,
        )
    return _gf2_rank_from_rows(rows)


def _projective_multiplicity_block_ranks(
    presentation: ProjectivePresentationData,
    g1: _CoefficientMatrix,
    g2: _CoefficientMatrix,
    g3: _CoefficientMatrix,
    cache: _ProjectiveBlockAssemblyCache,
) -> tuple[int, int]:
    rows, top_row_count, group_1_offset = _projective_common_block_rows(
        presentation,
        g1,
        g2,
        cache,
    )
    rank_without_g3 = _gf2_rank_from_rows(rows)
    _add_pprime_g_block(
        rows,
        top_row_count,
        group_1_offset,
        presentation,
        g3,
        cache,
    )
    rank_with_g3 = _gf2_rank_from_rows(rows)
    return rank_with_g3, rank_without_g3


def _projective_common_block_rows(
    presentation: ProjectivePresentationData,
    g1: _CoefficientMatrix,
    g2: _CoefficientMatrix,
    cache: _ProjectiveBlockAssemblyCache,
) -> tuple[list[int], int, int]:
    x_grades = presentation.p0_grades
    y_grades = presentation.p1_grades
    top_labels = g1.row_labels
    bottom_labels = g2.row_labels

    top_row_count = len(x_grades) * len(top_labels)
    bottom_row_count = len(x_grades) * len(bottom_labels)
    row_count = top_row_count + bottom_row_count

    group_1_cols = len(x_grades) * len(g1.col_labels)
    group_2_cols = len(x_grades) * len(g2.col_labels)
    group_3_cols = len(y_grades) * len(top_labels)
    group_4_cols = len(y_grades) * len(bottom_labels)
    group_1_offset = 0
    group_2_offset = group_1_offset + group_1_cols
    group_3_offset = group_2_offset + group_2_cols
    group_4_offset = group_3_offset + group_3_cols

    rows = [0 for _ in range(row_count)]
    _add_pprime_g_block(rows, 0, group_1_offset, presentation, g1, cache)
    _add_pprime_alpha_block(rows, 0, group_3_offset, top_labels, presentation, cache)
    _add_pprime_g_block(rows, top_row_count, group_2_offset, presentation, g2, cache)
    _add_pprime_alpha_block(
        rows,
        top_row_count,
        group_4_offset,
        bottom_labels,
        presentation,
        cache,
    )
    return rows, top_row_count, group_1_offset


def _injective_multiplicity_block_rank(
    copresentation: InjectiveCopresentationData,
    g1: _CoefficientMatrix,
    g2: _CoefficientMatrix,
    g3: _CoefficientMatrix,
    *,
    include_g3: bool,
) -> int:
    cache = _InjectiveBlockAssemblyCache()
    rows, top_row_count, group_2_offset = _injective_common_block_rows(
        copresentation,
        g1,
        g2,
        cache,
    )
    if include_g3:
        _add_p_g_block(
            rows,
            0,
            group_2_offset,
            copresentation,
            g3,
            cache,
        )
    return _gf2_rank_from_rows(rows)


def _injective_multiplicity_block_ranks(
    copresentation: InjectiveCopresentationData,
    g1: _CoefficientMatrix,
    g2: _CoefficientMatrix,
    g3: _CoefficientMatrix,
    cache: _InjectiveBlockAssemblyCache,
) -> tuple[int, int]:
    rows, top_row_count, group_2_offset = _injective_common_block_rows(
        copresentation,
        g1,
        g2,
        cache,
    )
    rank_without_g3 = _gf2_rank_from_rows(rows)
    _add_p_g_block(
        rows,
        0,
        group_2_offset,
        copresentation,
        g3,
        cache,
    )
    rank_with_g3 = _gf2_rank_from_rows(rows)
    return rank_with_g3, rank_without_g3


def _injective_common_block_rows(
    copresentation: InjectiveCopresentationData,
    g1: _CoefficientMatrix,
    g2: _CoefficientMatrix,
    cache: _InjectiveBlockAssemblyCache,
) -> tuple[list[int], int, int]:
    x_grades = copresentation.q0_grades
    y_grades = copresentation.q1_grades
    source_labels = g1.col_labels
    top_labels = g1.row_labels
    sink_labels = g2.row_labels
    bottom_labels = g2.col_labels

    top_row_count = len(x_grades) * len(source_labels)
    bottom_row_count = len(x_grades) * len(bottom_labels)
    row_count = top_row_count + bottom_row_count

    group_1_cols = len(x_grades) * len(top_labels)
    group_2_cols = len(x_grades) * len(sink_labels)
    group_3_cols = len(y_grades) * len(source_labels)
    group_4_cols = len(y_grades) * len(bottom_labels)
    group_1_offset = 0
    group_2_offset = group_1_offset + group_1_cols
    group_3_offset = group_2_offset + group_2_cols
    group_4_offset = group_3_offset + group_3_cols

    rows = [0 for _ in range(row_count)]
    _add_p_g_block(rows, 0, group_1_offset, copresentation, g1, cache)
    _add_p_alpha_block(rows, 0, group_3_offset, source_labels, copresentation, cache)
    _add_p_g_block(rows, top_row_count, group_2_offset, copresentation, g2, cache)
    _add_p_alpha_block(
        rows,
        top_row_count,
        group_4_offset,
        bottom_labels,
        copresentation,
        cache,
    )
    return rows, top_row_count, group_2_offset


def _add_pprime_g_block(
    rows: list[int],
    row_offset: int,
    column_offset: int,
    presentation: ProjectivePresentationData,
    matrix: _CoefficientMatrix,
    cache: _ProjectiveBlockAssemblyCache,
) -> None:
    row_stride = len(matrix.row_labels)
    column_stride = len(matrix.col_labels)
    if not row_stride or not column_stride:
        return
    for local_row, row_bits in enumerate(matrix.rows):
        value = row_bits
        while value:
            low_bit = value & -value
            local_col = low_bit.bit_length() - 1
            active_x_indices = _projective_active_p0_indices(
                matrix.col_labels[local_col],
                presentation,
                cache,
            )
            local_bit = 1 << (column_offset + local_col)
            for x_index in active_x_indices:
                rows[row_offset + x_index * row_stride + local_row] ^= (
                    local_bit << (x_index * column_stride)
                )
            value ^= low_bit


def _add_p_g_block(
    rows: list[int],
    row_offset: int,
    column_offset: int,
    copresentation: InjectiveCopresentationData,
    matrix: _CoefficientMatrix,
    cache: _InjectiveBlockAssemblyCache,
) -> None:
    row_stride = len(matrix.col_labels)
    column_stride = len(matrix.row_labels)
    if not row_stride or not column_stride:
        return
    for local_col, row_bits in enumerate(matrix.rows):
        active_x_indices = _injective_active_q0_indices(
            matrix.row_labels[local_col],
            copresentation,
            cache,
        )
        value = row_bits
        while value:
            low_bit = value & -value
            local_row = low_bit.bit_length() - 1
            local_bit = 1 << (column_offset + local_col)
            for x_index in active_x_indices:
                rows[row_offset + x_index * row_stride + local_row] ^= (
                    local_bit << (x_index * column_stride)
                )
            value ^= low_bit


def _add_pprime_alpha_block(
    rows: list[int],
    row_offset: int,
    column_offset: int,
    target_labels: Sequence[GridPoint],
    presentation: ProjectivePresentationData,
    cache: _ProjectiveBlockAssemblyCache,
) -> None:
    template = _projective_alpha_template(tuple(target_labels), presentation, cache)
    for local_row, row_bits in template:
        rows[row_offset + local_row] ^= row_bits << column_offset


def _add_p_alpha_block(
    rows: list[int],
    row_offset: int,
    column_offset: int,
    target_labels: Sequence[GridPoint],
    copresentation: InjectiveCopresentationData,
    cache: _InjectiveBlockAssemblyCache,
) -> None:
    template = _injective_alpha_template(tuple(target_labels), copresentation, cache)
    for local_row, row_bits in template:
        rows[row_offset + local_row] ^= row_bits << column_offset


def _projective_active_p0_indices(
    target_grade: GridPoint,
    presentation: ProjectivePresentationData,
    cache: _ProjectiveBlockAssemblyCache,
) -> tuple[int, ...]:
    cached = cache.active_p0_indices.get(target_grade)
    if cached is not _CACHE_MISS:
        return cached
    indices = tuple(
        index
        for index, grade in enumerate(presentation.p0_grades)
        if _leq(grade, target_grade)
    )
    cache.active_p0_indices.insert(
        target_grade,
        indices,
        _estimated_active_grade_entry_bytes(target_grade, indices),
    )
    return indices


def _injective_active_q0_indices(
    source_grade: GridPoint,
    copresentation: InjectiveCopresentationData,
    cache: _InjectiveBlockAssemblyCache,
) -> tuple[int, ...]:
    cached = cache.active_q0_indices.get(source_grade)
    if cached is not _CACHE_MISS:
        return cached
    indices = tuple(
        index
        for index, grade in enumerate(copresentation.q0_grades)
        if _leq(source_grade, grade)
    )
    cache.active_q0_indices.insert(
        source_grade,
        indices,
        _estimated_active_grade_entry_bytes(source_grade, indices),
    )
    return indices


def _projective_alpha_template(
    target_labels: tuple[GridPoint, ...],
    presentation: ProjectivePresentationData,
    cache: _ProjectiveBlockAssemblyCache,
) -> tuple[tuple[int, int], ...]:
    cached = cache.alpha_templates.get(target_labels)
    if cached is not _CACHE_MISS:
        return cached
    label_count = len(target_labels)
    if not label_count:
        template = ()
    else:
        local_rows = [0 for _ in range(len(presentation.p0_grades) * label_count)]
        for y_index, y_grade in enumerate(presentation.p1_grades):
            active_labels = tuple(
                label_index
                for label_index, target_label in enumerate(target_labels)
                if _leq(y_grade, target_label)
            )
            for x_index in presentation.matrix_columns[y_index]:
                row_base = x_index * label_count
                column_base = y_index * label_count
                for label_index in active_labels:
                    local_rows[row_base + label_index] ^= 1 << (column_base + label_index)
        template = tuple(
            (row_index, row_bits)
            for row_index, row_bits in enumerate(local_rows)
            if row_bits
        )
    if _alpha_template_should_be_admitted(
        target_labels,
        cache.alpha_template_probation,
    ):
        cache.alpha_templates.insert(
            target_labels,
            template,
            _estimated_alpha_template_entry_bytes(target_labels, template),
        )
    return template


def _injective_alpha_template(
    target_labels: tuple[GridPoint, ...],
    copresentation: InjectiveCopresentationData,
    cache: _InjectiveBlockAssemblyCache,
) -> tuple[tuple[int, int], ...]:
    cached = cache.alpha_templates.get(target_labels)
    if cached is not _CACHE_MISS:
        return cached
    label_count = len(target_labels)
    if not label_count:
        template = ()
    else:
        local_rows = [0 for _ in range(len(copresentation.q0_grades) * label_count)]
        for x_index, y_rows in enumerate(copresentation.matrix_columns):
            row_base = x_index * label_count
            for y_index in y_rows:
                y_grade = copresentation.q1_grades[y_index]
                column_base = y_index * label_count
                for label_index, target_label in enumerate(target_labels):
                    if _leq(target_label, y_grade):
                        local_rows[row_base + label_index] ^= 1 << (
                            column_base + label_index
                        )
        template = tuple(
            (row_index, row_bits)
            for row_index, row_bits in enumerate(local_rows)
            if row_bits
        )
    if _alpha_template_should_be_admitted(
        target_labels,
        cache.alpha_template_probation,
    ):
        cache.alpha_templates.insert(
            target_labels,
            template,
            _estimated_alpha_template_entry_bytes(target_labels, template),
        )
    return template


def _alpha_template_should_be_admitted(
    target_labels: tuple[GridPoint, ...],
    probation: OrderedDict[tuple[int, int], None],
) -> bool:
    """Admit only label tuples observed twice, without retaining their full first value."""

    if _ALPHA_TEMPLATE_PROBATION_ENTRIES == 0:
        return False
    token = (hash(target_labels), len(target_labels))
    if token in probation:
        probation.pop(token)
        return True
    probation[token] = None
    if len(probation) > _ALPHA_TEMPLATE_PROBATION_ENTRIES:
        probation.popitem(last=False)
    return False


def _estimated_active_grade_entry_bytes(
    grade: GridPoint,
    indices: tuple[int, ...],
) -> int:
    return (
        256
        + sys.getsizeof(grade)
        + sum(sys.getsizeof(coordinate) for coordinate in grade)
        + sys.getsizeof(indices)
        + sum(sys.getsizeof(index) for index in indices)
    )


def _estimated_alpha_template_entry_bytes(
    target_labels: tuple[GridPoint, ...],
    template: tuple[tuple[int, int], ...],
) -> int:
    label_bytes = sys.getsizeof(target_labels) + sum(
        sys.getsizeof(label)
        + sum(sys.getsizeof(coordinate) for coordinate in label)
        for label in target_labels
    )
    template_bytes = sys.getsizeof(template) + sum(
        sys.getsizeof(entry)
        + sys.getsizeof(entry[0])
        + sys.getsizeof(entry[1])
        for entry in template
    )
    return 256 + label_bytes + template_bytes


def _gf2_rank_from_rows(rows: Iterable[int]) -> int:
    basis = _GF2IncrementalRank()
    for row in rows:
        basis.add(row)
    return basis.rank


class _GF2IncrementalRank:
    """Incremental row-echelon rank for integer bit-vectors over GF(2)."""

    def __init__(self) -> None:
        self._basis_by_pivot: dict[int, int] = {}
        self.rank = 0

    def add(self, vector: int) -> bool:
        value = vector
        while value:
            pivot = value.bit_length() - 1
            basis_vector = self._basis_by_pivot.get(pivot)
            if basis_vector is None:
                self._basis_by_pivot[pivot] = value
                self.rank += 1
                return True
            value ^= basis_vector
        return False


class _RollbackGF2Basis:
    """Insertion-only GF(2) row basis with exact branch rollback.

    Existing pivot rows are never rewritten when a later row is inserted.
    Consequently a snapshot is only the length of ``_inserted_pivots`` and
    rollback can delete the pivots inserted below that DFS branch without
    copying a potentially large basis.
    """

    def __init__(self) -> None:
        self._basis_by_pivot: dict[int, int] = {}
        self._inserted_pivots: list[int] = []

    @property
    def rank(self) -> int:
        return len(self._basis_by_pivot)

    def snapshot(self) -> int:
        return len(self._inserted_pivots)

    def rollback(self, snapshot: int) -> None:
        if snapshot < 0 or snapshot > len(self._inserted_pivots):
            raise ValueError("GF(2) rollback snapshot is outside the current branch.")
        while len(self._inserted_pivots) > snapshot:
            del self._basis_by_pivot[self._inserted_pivots.pop()]

    def add(self, vector: int) -> bool:
        value = vector
        while value:
            pivot = value.bit_length() - 1
            basis_vector = self._basis_by_pivot.get(pivot)
            if basis_vector is None:
                self._basis_by_pivot[pivot] = value
                self._inserted_pivots.append(pivot)
                return True
            value ^= basis_vector
        return False

    def add_rows(self, rows: Iterable[int]) -> None:
        for row in rows:
            self.add(row)


class _ProjectiveSingleSinkTransitionEvaluator:
    """Exact projective fast path along a source-antichain transition DFS.

    For a single sink with one terminal proper source, every nonterminal
    source-corner row becomes final once the next source is chosen. A stable
    permutation interleaves the P0 source block and P1 corner block for each
    source position. Final corner rows can then live in a rollback basis
    across descendant and sibling candidates. The terminal top rows and both
    variants of the bottom rows remain temporary, so the two ranks are still
    the ranks of the original block matrices rather than an appended-g3
    approximation.

    The evaluator owns only the current DFS branch. Active-grade and alpha
    data go through the existing byte-budgeted block cache. Unsupported
    candidate shapes reset the branch and use the original formula.
    """

    def __init__(
        self,
        presentation: ProjectivePresentationData,
        cache: _ProjectiveBlockAssemblyCache,
    ) -> None:
        self._presentation = presentation
        self._cache = cache
        self._p0_count = len(presentation.p0_grades)
        self._p1_count = len(presentation.p1_grades)
        self._source_stride = self._p0_count + self._p1_count
        self.active_grade_memo = _ByteBudgetMemo(
            _TRANSITION_ACTIVE_GRADE_MEMO_BYTES
        )
        self.alpha_atom_memo = _ByteBudgetMemo(
            _TRANSITION_ALPHA_ATOM_MEMO_BYTES
        )
        self.fast_path_evaluation_count = 0
        self.fallback_evaluation_count = 0
        self._reset_branch()

    @property
    def branch_corner_count(self) -> int:
        return len(self._current_corners)

    @property
    def persistent_basis_rank(self) -> int:
        return self._basis.rank

    def _reset_branch(self, sink: tuple[GridPoint, ...] = ()) -> None:
        self._basis = _RollbackGF2Basis()
        self._corner_snapshots = [0]
        self._current_sources: tuple[GridPoint, ...] = ()
        self._current_corners: tuple[GridPoint, ...] = ()
        self._current_sink = sink

    @staticmethod
    def _common_prefix_length(
        left: Sequence[GridPoint],
        right: Sequence[GridPoint],
    ) -> int:
        count = 0
        for left_item, right_item in zip(left, right):
            if left_item != right_item:
                break
            count += 1
        return count

    def _source_offset(self, source_index: int) -> int:
        return source_index * self._source_stride

    def _alpha_offset(self, top_label_index: int) -> int:
        return top_label_index * self._source_stride + self._p0_count

    def _active_p0_indices(self, grade: GridPoint) -> tuple[int, ...]:
        cached = self.active_grade_memo.get(grade)
        if cached is not _CACHE_MISS:
            return cached
        indices = tuple(
            index
            for index, p0_grade in enumerate(self._presentation.p0_grades)
            if _leq(p0_grade, grade)
        )
        self.active_grade_memo.insert(
            grade,
            indices,
            384 + 40 * len(indices),
        )
        return indices

    def _alpha_atom(self, label: GridPoint) -> tuple[tuple[int, int], ...]:
        cached = self.alpha_atom_memo.get(label)
        if cached is not _CACHE_MISS:
            return cached
        local_rows = [0] * self._p0_count
        for p1_index, p1_grade in enumerate(self._presentation.p1_grades):
            if not _leq(p1_grade, label):
                continue
            bit = 1 << p1_index
            for p0_index in self._presentation.matrix_columns[p1_index]:
                local_rows[p0_index] ^= bit
        atom = tuple(
            (p0_index, row_bits)
            for p0_index, row_bits in enumerate(local_rows)
            if row_bits
        )
        # The fixed overheads deliberately overestimate ordinary CPython tuple
        # and integer objects; big-int payload is charged by bit length.
        estimated_bytes = 512 + sum(
            128 + (row_bits.bit_length() + 7) // 8
            for _p0_index, row_bits in atom
        )
        self.alpha_atom_memo.insert(
            label,
            atom,
            estimated_bytes,
        )
        return atom

    def _top_label_rows(
        self,
        label: GridPoint,
        sources: tuple[GridPoint, ...],
        source_bits: int,
        alpha_offset: int,
    ) -> tuple[int, ...]:
        rows = [0] * self._p0_count
        remaining = source_bits
        while remaining:
            bit = remaining & -remaining
            source_index = bit.bit_length() - 1
            source_column_offset = self._source_offset(source_index)
            for p0_index in self._active_p0_indices(sources[source_index]):
                rows[p0_index] ^= 1 << (source_column_offset + p0_index)
            remaining ^= bit
        for p0_index, alpha_bits in self._alpha_atom(label):
            rows[p0_index] ^= alpha_bits << alpha_offset
        return tuple(rows)

    @staticmethod
    def _coefficient_shapes_are_supported(
        candidate: IntervalCandidate,
        g1: _CoefficientMatrix,
        g2: _CoefficientMatrix,
        g3: _CoefficientMatrix,
    ) -> bool:
        source_count = len(candidate.src)
        if (
            source_count == 0
            or len(candidate.src_1_circ) + 1 != source_count
            or g1.row_labels != candidate.src_1_circ + candidate.src_uuset
            or g1.col_labels != candidate.src
            or len(g1.rows) != source_count
            or g2.row_labels != candidate.snk
            or len(g2.rows) != 1
            or g3.row_labels != candidate.snk
            or g3.col_labels != candidate.src
            or len(g3.rows) != 1
        ):
            return False
        for corner_index, source_bits in enumerate(
            g1.rows[: len(candidate.src_1_circ)]
        ):
            # Corner i is finalized after sources 0..i+1. If it references a
            # later source, retaining its row across descendants is invalid.
            if source_bits & ~((1 << (corner_index + 2)) - 1):
                return False
        return True

    def _update_persistent_core(
        self,
        candidate: IntervalCandidate,
        g1: _CoefficientMatrix,
    ) -> None:
        sources = candidate.src
        corners = candidate.src_1_circ
        common_sources = self._common_prefix_length(
            self._current_sources,
            sources,
        )
        common_corners = min(
            self._common_prefix_length(self._current_corners, corners),
            max(0, common_sources - 1),
        )
        self._basis.rollback(self._corner_snapshots[common_corners])
        del self._corner_snapshots[common_corners + 1 :]

        for corner_index in range(common_corners, len(corners)):
            rows = self._top_label_rows(
                corners[corner_index],
                sources,
                g1.rows[corner_index],
                self._alpha_offset(corner_index),
            )
            self._basis.add_rows(rows)
            self._corner_snapshots.append(self._basis.snapshot())

        self._current_sources = sources
        self._current_corners = corners

    def _bottom_rows(
        self,
        candidate: IntervalCandidate,
        g2: _CoefficientMatrix,
        g3: _CoefficientMatrix,
        *,
        include_g3: bool,
    ) -> tuple[int, ...]:
        bottom_start = len(candidate.src) * self._source_stride
        alpha_bottom_start = bottom_start + len(g2.col_labels) * self._p0_count
        rows = [0] * self._p0_count

        remaining = g2.rows[0]
        while remaining:
            bit = remaining & -remaining
            bottom_label_index = bit.bit_length() - 1
            column_offset = bottom_start + bottom_label_index * self._p0_count
            for p0_index in self._active_p0_indices(
                g2.col_labels[bottom_label_index]
            ):
                rows[p0_index] ^= 1 << (column_offset + p0_index)
            remaining ^= bit

        for p0_index, alpha_bits in self._alpha_atom(g2.row_labels[0]):
            rows[p0_index] ^= alpha_bits << alpha_bottom_start

        if include_g3:
            source_bits = g3.rows[0]
            while source_bits:
                bit = source_bits & -source_bits
                source_index = bit.bit_length() - 1
                source_offset = self._source_offset(source_index)
                for p0_index in self._active_p0_indices(
                    candidate.src[source_index]
                ):
                    rows[p0_index] ^= 1 << (source_offset + p0_index)
                source_bits ^= bit
        return tuple(rows)

    def _fallback(self, candidate: IntervalCandidate) -> tuple[int, int, int]:
        self._reset_branch()
        self.fallback_evaluation_count += 1
        return _interval_multiplicity(
            candidate,
            self._presentation,
            self._cache,
        )

    def evaluate(self, candidate: IntervalCandidate) -> tuple[int, int, int]:
        if (
            self._source_stride == 0
            or len(candidate.snk) != 1
            or len(candidate.src_uuset) != 1
        ):
            return self._fallback(candidate)

        # Preserve the original grid validation and error message.
        if (
            len(candidate.column_ranges)
            != self._presentation.bounds.max_grade[0] + 1
        ):
            return self._fallback(candidate)

        g1 = _g1_coefficient_matrix(candidate)
        g2 = _g2_coefficient_matrix(candidate)
        g3 = _g3_coefficient_matrix(candidate)
        if not self._coefficient_shapes_are_supported(candidate, g1, g2, g3):
            return self._fallback(candidate)

        if candidate.snk != self._current_sink:
            self._reset_branch(candidate.snk)
        self._update_persistent_core(candidate, g1)

        core_snapshot = self._basis.snapshot()
        terminal_label_index = len(candidate.src_1_circ)
        self._basis.add_rows(
            self._top_label_rows(
                candidate.src_uuset[0],
                candidate.src,
                g1.rows[terminal_label_index],
                self._alpha_offset(terminal_label_index),
            )
        )
        top_snapshot = self._basis.snapshot()

        self._basis.add_rows(
            self._bottom_rows(candidate, g2, g3, include_g3=False)
        )
        rank_without_g3 = self._basis.rank
        self._basis.rollback(top_snapshot)

        self._basis.add_rows(
            self._bottom_rows(candidate, g2, g3, include_g3=True)
        )
        rank_with_g3 = self._basis.rank
        self._basis.rollback(core_snapshot)

        multiplicity = rank_with_g3 - rank_without_g3
        if multiplicity < 0:
            raise ValueError(
                "Computed a negative interval multiplicity. This indicates an "
                "inconsistent block construction."
            )
        self.fast_path_evaluation_count += 1
        return multiplicity, rank_with_g3, rank_without_g3


def _default_multiplicity_output_path(projective_txt: PathLike) -> Path:
    path = Path(projective_txt)
    prefix = _output_prefix_from_resolution_path(path, ".finite_grid.projective_resolution.txt")
    return Path("outputs") / "interval_multiplicities" / f"{prefix}.interval_multiplicities.projective.txt"


def _default_injective_multiplicity_output_path(injective_txt: PathLike) -> Path:
    path = Path(injective_txt)
    prefix = _output_prefix_from_resolution_path(path, ".finite_grid.injective_coresolution.txt")
    return Path("outputs") / "interval_multiplicities" / f"{prefix}.interval_multiplicities.injective.txt"


def _output_prefix_from_resolution_path(path: Path, suffix: str) -> str:
    name = path.name
    prefix = name[: -len(suffix)] if name.endswith(suffix) else path.stem
    return prefix[: -len(".scc2020")] if prefix.endswith(".scc2020") else prefix


def _parse_grid_max_header(value: str) -> GridPoint:
    tokens = value.split()
    if len(tokens) != 2:
        raise CandidateParseError(f"Expected grid max header with two integers, got {value!r}.")
    return (int(tokens[0]), int(tokens[1]))


def _optional_path_from_header(value: Optional[str]) -> Optional[Path]:
    if value is None or value in {"", "None"}:
        return None
    return Path(value)


def _parse_bool_header(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise CandidateParseError(f"Expected boolean header value, got {value!r}.")


def _empty_presentation_for_loaded_multiplicities(
    source_kind: str,
    bounds: GridBounds,
    source_path: Optional[Path],
) -> ProjectivePresentationData | InjectiveCopresentationData:
    if source_kind == "injective_copresentation":
        return InjectiveCopresentationData(
            bounds=bounds,
            q0_grades=(),
            q1_grades=(),
            matrix_columns=(),
            injective_path=source_path,
        )
    return ProjectivePresentationData(
        bounds=bounds,
        p1_grades=(),
        p0_grades=(),
        matrix_columns=(),
        projective_path=source_path,
    )


def _as_grid_point(point: Sequence[int]) -> GridPoint:
    if len(point) != 2:
        raise ValueError(f"Expected a 2D grid point, got {point!r}.")
    return (int(point[0]), int(point[1]))


def _normalize_points_with_multiplicity(points: Iterable[Sequence[int]]) -> tuple[GridPoint, ...]:
    return tuple(_as_grid_point(point) for point in points)


def _leq(left: GridPoint, right: GridPoint) -> bool:
    return left[0] <= right[0] and left[1] <= right[1]


def _format_point_plain(point: GridPoint) -> str:
    return f"{point[0]} {point[1]}"


def _format_point(point: GridPoint) -> str:
    return f"({point[0]}, {point[1]})"


def _format_points(points: Sequence[GridPoint]) -> str:
    if not points:
        return "-"
    return " ".join(_format_point(point) for point in points)
