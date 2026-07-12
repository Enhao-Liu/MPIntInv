"""Interval multiplicities from finite-grid filtration outputs.

This module implements the second step after interval candidate filtering:
evaluate the interval multiplicity formula only on retained candidates.  The
candidate generation code stays in ``finite_grid_interval_candidates.py``.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import islice
from multiprocessing import get_context
import os
from operator import index as integer_index
from pathlib import Path
from time import perf_counter
from typing import Callable, Iterable, Mapping, Optional, Sequence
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
    ResolutionSupportData,
    _ConditionedIntervalSearchContext,
    _iter_conditioned_sink_antichains,
    _iter_intervals_for_sink_antichain,
    _interval_column_ranges,
    _parse_points_field,
    _parse_resolution_txt,
    _prepare_conditioned_interval_search,
    _require_compressed_grid,
    iter_intervals_from_supports,
    load_resolution_support_data,
)
from utils import Interval


_ACTIVE_GRADE_CACHE_SIZE = 8192
_ALPHA_TEMPLATE_CACHE_SIZE = 512


@dataclass
class _ProjectiveBlockAssemblyCache:
    active_p0_indices: OrderedDict[GridPoint, tuple[int, ...]] = field(default_factory=OrderedDict)
    alpha_templates: OrderedDict[
        tuple[GridPoint, ...],
        tuple[tuple[int, int], ...],
    ] = field(default_factory=OrderedDict)


@dataclass
class _InjectiveBlockAssemblyCache:
    active_q0_indices: OrderedDict[GridPoint, tuple[int, ...]] = field(default_factory=OrderedDict)
    alpha_templates: OrderedDict[
        tuple[GridPoint, ...],
        tuple[tuple[int, int], ...],
    ] = field(default_factory=OrderedDict)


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
            row_tuple = tuple(sorted(set(int(row) for row in rows)))
            for row in row_tuple:
                if row < 0 or row >= len(p0_grades):
                    raise ValueError(
                        f"Column {column_index} has row index {row}, outside 0..{len(p0_grades) - 1}."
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
            row_tuple = tuple(sorted(set(int(row) for row in rows)))
            for row in row_tuple:
                if row < 0 or row >= len(q1_grades):
                    raise ValueError(
                        f"Column {column_index} has row index {row}, outside 0..{len(q1_grades) - 1}."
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
    verification_method: str
    p0_size: int
    p1_size: int
    q0_size: int
    q1_size: int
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


@dataclass(frozen=True)
class _ParallelNonzeroMultiplicity:
    local_interval_index: int
    candidate: IntervalCandidate
    multiplicity: int
    rank_with_g3: int
    rank_without_g3: int


@dataclass(frozen=True)
class _ParallelSinkTaskResult:
    task_index: int
    conditioned_source_antichains_visited: int
    generated_count: int
    retained_count: int
    nonzero_multiplicities: tuple[_ParallelNonzeroMultiplicity, ...]


_PARALLEL_WORKER_SEARCH_CONTEXT: Optional[_ConditionedIntervalSearchContext] = None
_PARALLEL_WORKER_METHOD: Optional[str] = None
_PARALLEL_WORKER_PRESENTATION: Optional[ProjectivePresentationData] = None
_PARALLEL_WORKER_COPRESENTATION: Optional[InjectiveCopresentationData] = None
_PARALLEL_WORKER_PROJECTIVE_CACHE: Optional[_ProjectiveBlockAssemblyCache] = None
_PARALLEL_WORKER_INJECTIVE_CACHE: Optional[_InjectiveBlockAssemblyCache] = None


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


def compute_interval_multiplicities_from_candidate_result(
    candidate_result: IntervalCandidateComputation,
    output_path: Optional[PathLike] = None,
) -> IntervalMultiplicityComputation:
    """Compute interval multiplicities for the candidates retained in Step 1."""

    projective_path = candidate_result.support_data.projective_path
    if projective_path is None:
        raise ValueError("candidate_result does not record a projective resolution path.")
    return compute_interval_multiplicities(
        projective_path,
        candidate_result.candidates,
        output_path=output_path,
    )


def compute_interval_multiplicities_streaming_from_resolutions(
    projective_txt: PathLike,
    injective_txt: PathLike,
    output_path: Optional[PathLike] = None,
    *,
    criterion: str = "crt1_2d",
    max_antichains: Optional[int] = 200000,
    max_candidates: Optional[int] = 200000,
    socle_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]] = None,
    socle_filter_r: Optional[int] = None,
    radical_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]] = None,
    radical_filter_r: Optional[int] = None,
    progress_callback: Optional[Callable[[CandidateGenerationStats], None]] = None,
    progress_every: int = 100000,
    multiplicity_method: str = "auto",
    auto_warmup_candidates: int = 20,
    auto_timing_tolerance: float = 0.1,
    workers: int = 1,
    max_in_flight_tasks: Optional[int] = None,
) -> StreamingIntervalMultiplicityComputation:
    """Generate candidates lazily and evaluate each multiplicity once.

    Zero-multiplicity candidates are discarded immediately.  This is the
    large-grid entry point when the intermediate candidate collection and its
    txt file are not needed by a downstream consumer.  In ``auto`` mode, a
    small candidate prefix is evaluated by both formulas.  Its timings and
    exact block-size estimates select the primary formula for the remainder.
    ``workers=1`` preserves serial execution; an integer greater than one uses
    exactly that many worker processes.  Parallel results are merged in sink-
    antichain order so interval indices and saved output remain deterministic.
    ``max_in_flight_tasks`` bounds queued sink tasks and defaults to twice the
    requested worker count.
    """

    requested_method = _normalize_multiplicity_method(multiplicity_method)
    if requested_method == "auto" and auto_warmup_candidates < 1:
        raise ValueError("auto_warmup_candidates must be positive.")
    if requested_method == "auto" and not 0.0 <= auto_timing_tolerance < 1.0:
        raise ValueError("auto_timing_tolerance must be in [0, 1).")
    if max_antichains is not None and max_antichains < 0:
        raise ValueError("max_antichains must be nonnegative.")
    if max_candidates is not None and max_candidates < 0:
        raise ValueError("max_candidates must be nonnegative.")
    if progress_every < 1:
        raise ValueError("progress_every must be at least 1.")
    worker_count = _validate_worker_count(workers)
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

    support_data = load_resolution_support_data(projective_txt, injective_txt)
    presentation = load_projective_presentation_data(projective_txt)
    copresentation = load_injective_copresentation_data(injective_txt)
    if presentation.bounds != copresentation.bounds:
        raise ValueError(
            "Projective and injective multiplicity inputs use different compressed grids: "
            f"{presentation.bounds} and {copresentation.bounds}."
        )
    if worker_count > 1:
        return _compute_parallel_interval_multiplicities(
            projective_txt=projective_txt,
            injective_txt=injective_txt,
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
            progress_callback=progress_callback,
            progress_every=progress_every,
            requested_method=requested_method,
            auto_warmup_candidates=auto_warmup_candidates,
            auto_timing_tolerance=auto_timing_tolerance,
            workers=worker_count,
            max_in_flight_tasks=in_flight_task_count,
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
        stats=generation_stats,
        progress_callback=progress_callback,
        progress_every=progress_every,
    )
    if requested_method == "auto":
        multiplicity_result, method_selection = _compute_auto_interval_multiplicities(
            presentation,
            copresentation,
            candidates,
            output_path=output_path,
            warmup_candidate_count=auto_warmup_candidates,
            timing_tolerance=auto_timing_tolerance,
        )
    elif requested_method == "projective":
        multiplicity_result = compute_interval_multiplicities(
            projective_txt,
            candidates,
            output_path=output_path,
        )
        method_selection = _explicit_method_selection(
            requested_method,
            presentation,
            copresentation,
        )
    else:
        multiplicity_result = compute_interval_multiplicities_from_injective_copresentation(
            injective_txt,
            candidates,
            output_path=output_path,
        )
        method_selection = _explicit_method_selection(
            requested_method,
            presentation,
            copresentation,
        )
    return StreamingIntervalMultiplicityComputation(
        multiplicity_result=multiplicity_result,
        generation_stats=generation_stats,
        method_selection=method_selection,
        workers=1,
        execution_mode="serial",
    )


def _validate_worker_count(workers: int) -> int:
    if isinstance(workers, bool):
        raise ValueError("workers must be a positive integer, not a boolean.")
    try:
        worker_count = integer_index(workers)
    except (TypeError, ValueError) as exc:
        raise ValueError("workers must be a positive integer.") from exc
    if worker_count < 1:
        raise ValueError("workers must be a positive integer.")
    available_cpus = os.cpu_count()
    if available_cpus is not None and worker_count > available_cpus:
        warnings.warn(
            f"workers={worker_count} exceeds the detected CPU count {available_cpus}; "
            "the requested worker count will still be used.",
            RuntimeWarning,
            stacklevel=2,
        )
    return worker_count


def _compute_parallel_interval_multiplicities(
    *,
    projective_txt: PathLike,
    injective_txt: PathLike,
    output_path: Optional[PathLike],
    support_data: ResolutionSupportData,
    presentation: ProjectivePresentationData,
    copresentation: InjectiveCopresentationData,
    criterion: str,
    max_antichains: Optional[int],
    max_candidates: Optional[int],
    socle_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    socle_filter_r: Optional[int],
    radical_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    radical_filter_r: Optional[int],
    progress_callback: Optional[Callable[[CandidateGenerationStats], None]],
    progress_every: int,
    requested_method: str,
    auto_warmup_candidates: int,
    auto_timing_tolerance: float,
    workers: int,
    max_in_flight_tasks: Optional[int],
) -> StreamingIntervalMultiplicityComputation:
    method_selection = _parallel_method_selection(
        projective_txt=projective_txt,
        injective_txt=injective_txt,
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
        requested_method=requested_method,
        auto_warmup_candidates=auto_warmup_candidates,
        auto_timing_tolerance=auto_timing_tolerance,
    )
    primary_method = method_selection.primary_method
    search_context = _prepare_conditioned_interval_search(
        support_data.bounds,
        support_data,
        criterion=criterion,
        socle_layer_supports=socle_layer_supports,
        socle_filter_r=socle_filter_r,
        radical_layer_supports=radical_layer_supports,
        radical_filter_r=radical_filter_r,
    )
    in_flight_limit = (
        2 * workers
        if max_in_flight_tasks is None
        else int(max_in_flight_tasks)
    )
    generation_stats = CandidateGenerationStats()
    nonzero: list[IntervalMultiplicity] = []
    candidate_count = 0
    next_progress = progress_every

    def merge_task(task_result: _ParallelSinkTaskResult) -> None:
        nonlocal candidate_count, next_progress
        generation_stats.sink_antichains_visited += 1
        generation_stats.conditioned_source_antichains_visited += (
            task_result.conditioned_source_antichains_visited
        )
        generation_stats.generated_count += task_result.generated_count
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

    pending: deque[tuple[int, Future[_ParallelSinkTaskResult]]] = deque()
    spawn_context = get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=spawn_context,
        initializer=_initialize_parallel_multiplicity_worker,
        initargs=(
            str(projective_txt),
            str(injective_txt),
            criterion,
            socle_layer_supports,
            socle_filter_r,
            radical_layer_supports,
            radical_filter_r,
            primary_method,
        ),
    ) as executor:
        for task_index, sink_indices in enumerate(
            _iter_conditioned_sink_antichains(search_context),
            start=1,
        ):
            if max_antichains is not None and task_index > max_antichains:
                raise CandidateGenerationLimitError(
                    f"Sink antichain generation exceeded max_antichains={max_antichains}."
                )
            pending.append(
                (
                    task_index,
                    executor.submit(
                        _evaluate_parallel_sink_task,
                        task_index,
                        sink_indices,
                        max_antichains,
                    ),
                )
            )
            if len(pending) >= in_flight_limit:
                expected_task_index, future = pending.popleft()
                merge_task(_parallel_future_result(expected_task_index, future))

        while pending:
            expected_task_index, future = pending.popleft()
            merge_task(_parallel_future_result(expected_task_index, future))

    selected_source = presentation if primary_method == "projective" else copresentation
    source_kind = (
        "projective_presentation"
        if primary_method == "projective"
        else "injective_copresentation"
    )
    source_path = (
        presentation.projective_path
        if primary_method == "projective"
        else copresentation.injective_path
    )
    default_output = (
        _default_multiplicity_output_path(presentation.projective_path or "projective.txt")
        if primary_method == "projective"
        else _default_injective_multiplicity_output_path(
            copresentation.injective_path or "injective.txt"
        )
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
            "multiplicity."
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
    write_interval_multiplicities_text(multiplicity_result, output)
    return StreamingIntervalMultiplicityComputation(
        multiplicity_result=multiplicity_result,
        generation_stats=generation_stats,
        method_selection=method_selection,
        workers=workers,
        execution_mode="multiprocessing",
    )


def _parallel_method_selection(
    *,
    projective_txt: PathLike,
    injective_txt: PathLike,
    support_data: ResolutionSupportData,
    presentation: ProjectivePresentationData,
    copresentation: InjectiveCopresentationData,
    criterion: str,
    max_antichains: Optional[int],
    max_candidates: Optional[int],
    socle_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    socle_filter_r: Optional[int],
    radical_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    radical_filter_r: Optional[int],
    requested_method: str,
    auto_warmup_candidates: int,
    auto_timing_tolerance: float,
) -> MultiplicityMethodSelection:
    if requested_method != "auto":
        return _explicit_method_selection(requested_method, presentation, copresentation)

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
        start = perf_counter()
        projective_values = tuple(
            _interval_multiplicity(candidate, presentation, projective_cache)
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

    return MultiplicityMethodSelection(
        requested_method="auto",
        primary_method=primary_method,
        verification_method="injective" if primary_method == "projective" else "projective",
        p0_size=len(presentation.p0_grades),
        p1_size=len(presentation.p1_grades),
        q0_size=len(copresentation.q0_grades),
        q1_size=len(copresentation.q1_grades),
        warmup_candidate_count=len(warmup_candidates),
        projective_warmup_seconds=projective_seconds,
        injective_warmup_seconds=injective_seconds,
        projective_estimated_work=projective_work,
        injective_estimated_work=injective_work,
        warmup_consistent=True,
        reason=reason,
    )


def _initialize_parallel_multiplicity_worker(
    projective_txt: str,
    injective_txt: str,
    criterion: str,
    socle_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    socle_filter_r: Optional[int],
    radical_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    radical_filter_r: Optional[int],
    primary_method: str,
) -> None:
    global _PARALLEL_WORKER_SEARCH_CONTEXT
    global _PARALLEL_WORKER_METHOD
    global _PARALLEL_WORKER_PRESENTATION
    global _PARALLEL_WORKER_COPRESENTATION
    global _PARALLEL_WORKER_PROJECTIVE_CACHE
    global _PARALLEL_WORKER_INJECTIVE_CACHE

    support_data = load_resolution_support_data(projective_txt, injective_txt)
    _PARALLEL_WORKER_SEARCH_CONTEXT = _prepare_conditioned_interval_search(
        support_data.bounds,
        support_data,
        criterion=criterion,
        socle_layer_supports=socle_layer_supports,
        socle_filter_r=socle_filter_r,
        radical_layer_supports=radical_layer_supports,
        radical_filter_r=radical_filter_r,
    )
    _PARALLEL_WORKER_METHOD = primary_method
    if primary_method == "projective":
        _PARALLEL_WORKER_PRESENTATION = load_projective_presentation_data(projective_txt)
        _PARALLEL_WORKER_COPRESENTATION = None
        _PARALLEL_WORKER_PROJECTIVE_CACHE = _ProjectiveBlockAssemblyCache()
        _PARALLEL_WORKER_INJECTIVE_CACHE = None
    else:
        _PARALLEL_WORKER_PRESENTATION = None
        _PARALLEL_WORKER_COPRESENTATION = load_injective_copresentation_data(injective_txt)
        _PARALLEL_WORKER_PROJECTIVE_CACHE = None
        _PARALLEL_WORKER_INJECTIVE_CACHE = _InjectiveBlockAssemblyCache()


def _evaluate_parallel_sink_task(
    task_index: int,
    sink_indices: tuple[int, ...],
    max_antichains: Optional[int],
) -> _ParallelSinkTaskResult:
    context = _PARALLEL_WORKER_SEARCH_CONTEXT
    method = _PARALLEL_WORKER_METHOD
    if context is None or method is None:
        raise RuntimeError("Parallel multiplicity worker was not initialized.")

    stats = CandidateGenerationStats(sink_antichains_visited=1)
    records = []
    for local_interval_index, candidate in enumerate(
        _iter_intervals_for_sink_antichain(
            context,
            sink_indices,
            max_antichains=max_antichains,
            max_candidates=None,
            stats=stats,
        ),
        start=1,
    ):
        if method == "projective":
            if _PARALLEL_WORKER_PRESENTATION is None or _PARALLEL_WORKER_PROJECTIVE_CACHE is None:
                raise RuntimeError("Projective parallel worker state is incomplete.")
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
    return _ParallelSinkTaskResult(
        task_index=task_index,
        conditioned_source_antichains_visited=stats.conditioned_source_antichains_visited,
        generated_count=stats.generated_count,
        retained_count=stats.retained_count,
        nonzero_multiplicities=tuple(records),
    )


def _parallel_future_result(
    expected_task_index: int,
    future: Future[_ParallelSinkTaskResult],
) -> _ParallelSinkTaskResult:
    try:
        result = future.result()
    except CandidateGenerationLimitError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Parallel sink task {expected_task_index} failed.") from exc
    if result.task_index != expected_task_index:
        raise RuntimeError(
            f"Parallel sink task order mismatch: expected {expected_task_index}, "
            f"received {result.task_index}."
        )
    return result


def _compute_auto_interval_multiplicities(
    presentation: ProjectivePresentationData,
    copresentation: InjectiveCopresentationData,
    candidates: Iterable[IntervalCandidate],
    *,
    output_path: Optional[PathLike],
    warmup_candidate_count: int,
    timing_tolerance: float,
) -> tuple[IntervalMultiplicityComputation, MultiplicityMethodSelection]:
    candidate_iterator = iter(candidates)
    warmup_candidates = tuple(islice(candidate_iterator, warmup_candidate_count))
    projective_cache = _ProjectiveBlockAssemblyCache()
    injective_cache = _InjectiveBlockAssemblyCache()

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
            _interval_multiplicity(candidate, presentation, projective_cache)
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
        evaluate = lambda candidate: _interval_multiplicity(candidate, presentation, projective_cache)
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


def _normalize_multiplicity_method(method: str) -> str:
    normalized = str(method).strip().lower()
    if normalized not in {"auto", "projective", "injective"}:
        raise ValueError(
            "multiplicity_method must be 'auto', 'projective', or 'injective', "
            f"got {method!r}."
        )
    return normalized


def _explicit_method_selection(
    method: str,
    presentation: ProjectivePresentationData,
    copresentation: InjectiveCopresentationData,
) -> MultiplicityMethodSelection:
    verification_method = "injective" if method == "projective" else "projective"
    projective_work, injective_work = _estimated_warmup_work((), presentation, copresentation)
    return MultiplicityMethodSelection(
        requested_method=method,
        primary_method=method,
        verification_method=verification_method,
        p0_size=len(presentation.p0_grades),
        p1_size=len(presentation.p1_grades),
        q0_size=len(copresentation.q0_grades),
        q1_size=len(copresentation.q1_grades),
        projective_estimated_work=projective_work,
        injective_estimated_work=injective_work,
        reason=f"The {method} method was requested explicitly.",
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
) -> IntervalMultiplicityComputation:
    """Compute nonzero interval multiplicities from retained interval candidates.

    The implementation follows Theorem ``formula-pp(M)-icp(ass)`` and the fast
    block-matrix convention in Proposition ``fast-way-block-matrices`` from the
    local manuscript.  Only nonzero multiplicities are stored in the returned
    result and in the optional txt report.
    """

    presentation = load_projective_presentation_data(projective_txt)
    output = Path(output_path) if output_path is not None else _default_multiplicity_output_path(projective_txt)

    nonzero: list[IntervalMultiplicity] = []
    block_cache = _ProjectiveBlockAssemblyCache()
    candidate_count = 0
    for interval_index, candidate in enumerate(candidates, start=1):
        candidate_count = interval_index
        multiplicity, rank_with_g3, rank_without_g3 = _interval_multiplicity(
            candidate,
            presentation,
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
    try:
        indices = cache.active_p0_indices.pop(target_grade)
    except KeyError:
        indices = tuple(
            index
            for index, grade in enumerate(presentation.p0_grades)
            if _leq(grade, target_grade)
        )
        _bounded_cache_insert(
            cache.active_p0_indices,
            target_grade,
            indices,
            _ACTIVE_GRADE_CACHE_SIZE,
        )
        return indices
    cache.active_p0_indices[target_grade] = indices
    return indices


def _injective_active_q0_indices(
    source_grade: GridPoint,
    copresentation: InjectiveCopresentationData,
    cache: _InjectiveBlockAssemblyCache,
) -> tuple[int, ...]:
    try:
        indices = cache.active_q0_indices.pop(source_grade)
    except KeyError:
        indices = tuple(
            index
            for index, grade in enumerate(copresentation.q0_grades)
            if _leq(source_grade, grade)
        )
        _bounded_cache_insert(
            cache.active_q0_indices,
            source_grade,
            indices,
            _ACTIVE_GRADE_CACHE_SIZE,
        )
        return indices
    cache.active_q0_indices[source_grade] = indices
    return indices


def _projective_alpha_template(
    target_labels: tuple[GridPoint, ...],
    presentation: ProjectivePresentationData,
    cache: _ProjectiveBlockAssemblyCache,
) -> tuple[tuple[int, int], ...]:
    try:
        template = cache.alpha_templates.pop(target_labels)
    except KeyError:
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
        _bounded_cache_insert(
            cache.alpha_templates,
            target_labels,
            template,
            _ALPHA_TEMPLATE_CACHE_SIZE,
        )
        return template
    cache.alpha_templates[target_labels] = template
    return template


def _injective_alpha_template(
    target_labels: tuple[GridPoint, ...],
    copresentation: InjectiveCopresentationData,
    cache: _InjectiveBlockAssemblyCache,
) -> tuple[tuple[int, int], ...]:
    try:
        template = cache.alpha_templates.pop(target_labels)
    except KeyError:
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
        _bounded_cache_insert(
            cache.alpha_templates,
            target_labels,
            template,
            _ALPHA_TEMPLATE_CACHE_SIZE,
        )
        return template
    cache.alpha_templates[target_labels] = template
    return template


def _bounded_cache_insert(
    cache: OrderedDict,
    key: object,
    value: object,
    max_size: int,
) -> None:
    if len(cache) >= max_size:
        cache.popitem(last=False)
    cache[key] = value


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
