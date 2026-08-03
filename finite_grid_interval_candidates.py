"""Candidate interval filtering for compressed finite-grid modules.

This module implements the first, conservative filtering step for interval
multiplicity computations. It reads the finite-grid projective and injective
outputs produced by Scheme 1, extracts the support data used in the critical
set criteria, and keeps only intervals that can still have nonzero interval
multiplicity.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right, insort
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
import hashlib
import json
from multiprocessing import get_context
import os
import re
from dataclasses import dataclass, field, replace
from itertools import combinations
from operator import index as integer_index
from pathlib import Path
from typing import AbstractSet, Callable, Iterable, Iterator, Mapping, Optional, Sequence

from intappx import (
    get_prop_src_snk_Rfree,
    get_prop_src_snk_from_extrema_Rfree,
    get_src_snk_Rfree,
    int_hull_Rfree,
)
from utils import Interval, Representation

GridPoint = tuple[int, int]
PathLike = str | Path
ZeroPairOracle = Callable[[GridPoint, GridPoint], bool]
POINT_PATTERN = re.compile(r"\((-?\d+),\s*(-?\d+)\)")
_EMPTY_GRID_POINTS: frozenset[GridPoint] = frozenset()
_LAYER_SUPPORT_CACHE_FORMAT = "mpintinv_finite_grid_layer_supports"
_LAYER_SUPPORT_CACHE_VERSION = 3
_LAYER_SUPPORT_OUTPUT_DIRECTORY = "finite_grid_layer_supports"
_SOCLE_CONE_PRUNING_MODES = frozenset({"off", "adaptive", "always"})
_SOCLE_CONE_POLICY_VERSION = 1
_SOCLE_CONE_SMALL_COMPLETE_PATHS = 64
_SOCLE_CONE_LARGE_COMPLETE_PATHS = 100000
_SOCLE_CONE_MINIMUM_WORK_RATIO = 3
_ADJACENT_SINK_BRIDGE_POLICY_VERSION = 1
_SINGLE_SINK_GEOMETRY_POLICY_VERSION = 1
_SINGLE_SINK_RADICAL_STRIP_POLICY_VERSION = 2
_MULTI_SINK_GEOMETRY_TRANSITION_POLICY_VERSION = 1
_MULTI_SINK_RADICAL_STRIP_POLICY_VERSION = 1
_PROJECTIVE_TOP_TO_SINK_POLICY_VERSION = 2
_PROJECTIVE_TOP_TO_SINK_CRITERION = "top_quotient_survival_mod_relations"

_PROJECTIVE_TOP_TO_SINK_CACHE_MAX_REFERENCES = 4_000_000

class CandidateParseError(ValueError):
    """Raised when finite-grid resolution txt input cannot be parsed."""


class CandidateGenerationLimitError(RuntimeError):
    """Raised when candidate generation exceeds an explicit safety limit."""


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


@dataclass
class CandidateGenerationStats:
    """Mutable counters populated by the lazy candidate generator."""

    sink_antichains_visited: int = 0
    conditioned_source_antichains_visited: int = 0
    generated_count: int = 0
    geometry_rejected_count: int = 0
    socle_layer_rejected_count: int = 0
    radical_layer_rejected_count: int = 0
    retained_count: int = 0


@dataclass(frozen=True)
class GridBounds:
    """Compressed 2D grid bounds with implicit minimum (0, 0)."""

    max_grade: GridPoint

    def __post_init__(self) -> None:
        max_grade = _as_grid_point(self.max_grade)
        if max_grade[0] < 0 or max_grade[1] < 0:
            raise ValueError(f"Grid max must be nonnegative, got {max_grade}.")
        object.__setattr__(self, "max_grade", max_grade)

    @property
    def min_grade(self) -> GridPoint:
        return (0, 0)

    @property
    def dimensions(self) -> tuple[int, int]:
        return (self.max_grade[0] + 1, self.max_grade[1] + 1)

    def contains(self, point: GridPoint) -> bool:
        point = _as_grid_point(point)
        return 0 <= point[0] <= self.max_grade[0] and 0 <= point[1] <= self.max_grade[1]

    def representation(self) -> Representation:
        return Representation(list(self.dimensions))


@dataclass(frozen=True)
class ResolutionSupportData:
    """Supports needed for the crt0 and 2D-grid crt1 interval criteria."""

    bounds: GridBounds
    top_p0_support: tuple[GridPoint, ...]
    top_p1_support: tuple[GridPoint, ...]
    soc_q0_support: tuple[GridPoint, ...]
    soc_q1_support: tuple[GridPoint, ...]
    projective_path: Optional[Path] = None
    injective_path: Optional[Path] = None

    def __post_init__(self) -> None:
        for field_name in (
            "top_p0_support",
            "top_p1_support",
            "soc_q0_support",
            "soc_q1_support",
        ):
            points = _normalize_points(getattr(self, field_name))
            for point in points:
                if not self.bounds.contains(point):
                    raise ValueError(f"{field_name} contains {point}, outside {self.bounds}.")
            object.__setattr__(self, field_name, points)

    def representation(self) -> Representation:
        return self.bounds.representation()


@dataclass(frozen=True)
class _CompactColumnRanges(Sequence[Optional[tuple[int, int]]]):
    """Piecewise-constant column ranges with the standard sequence interface."""

    segments: tuple[tuple[int, int, Optional[tuple[int, int]]], ...]
    width: int
    _segment_ends: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.width < 0:
            raise ValueError("Column-range width must be nonnegative.")
        expected_start = 0
        for start, end, _value in self.segments:
            if start != expected_start or end <= start or end > self.width:
                raise ValueError("Compact column-range segments must partition the full width.")
            expected_start = end
        if expected_start != self.width:
            raise ValueError("Compact column-range segments must cover the full width.")
        object.__setattr__(
            self,
            "_segment_ends",
            tuple(end for _start, end, _value in self.segments),
        )

    def __len__(self) -> int:
        return self.width

    def __iter__(self) -> Iterator[Optional[tuple[int, int]]]:
        for start, end, value in self.segments:
            for _x_coord in range(start, end):
                yield value

    def __getitem__(
        self,
        index: int | slice,
    ) -> Optional[tuple[int, int]] | tuple[Optional[tuple[int, int]], ...]:
        if isinstance(index, slice):
            return tuple(self[x_coord] for x_coord in range(*index.indices(self.width)))
        normalized_index = int(index)
        if normalized_index < 0:
            normalized_index += self.width
        if normalized_index < 0 or normalized_index >= self.width:
            raise IndexError("column range index out of range")
        segment_index = bisect_right(self._segment_ends, normalized_index)
        return self.segments[segment_index][2]

    def materialize(self) -> tuple[Optional[tuple[int, int]], ...]:
        return tuple(self)

    def contains(self, point: GridPoint) -> bool:
        x_coord, y_coord = point
        if x_coord < 0 or x_coord >= self.width:
            return False
        value = self.segments[bisect_right(self._segment_ends, x_coord)][2]
        if value is None:
            return False
        return value[0] <= y_coord <= value[1]


@dataclass(frozen=True)
class IntervalCandidate:
    """A candidate interval with cached criterion data."""

    interval: Interval
    src: tuple[GridPoint, ...]
    snk: tuple[GridPoint, ...]
    src_1_circ: tuple[GridPoint, ...]
    src_uuset: tuple[GridPoint, ...]
    snk_1_circ: tuple[GridPoint, ...]
    snk_ddset: tuple[GridPoint, ...]
    column_ranges: Sequence[Optional[tuple[int, int]]]
    points: Optional[tuple[GridPoint, ...]] = None

    @property
    def size(self) -> int:
        return _column_ranges_size(self.column_ranges)


@dataclass(frozen=True)
class IntervalCandidateComputation:
    """Result returned by compute_interval_candidates."""

    support_data: ResolutionSupportData
    candidates: tuple[IntervalCandidate, ...]
    generated_count: int
    retained_count: int
    criterion: str
    generation_mode: str
    socle_filter_r: Optional[int] = None
    radical_filter_r: Optional[int] = None
    output_path: Optional[Path] = None


@dataclass(frozen=True)
class SubmoduleIntervalFamily:
    """A socle-layer constrained family of interval submodules.

    The sinks are a possible ``max(I)``.  Each source candidate ``a`` satisfies
    the top restriction ``a in supp(soc^(h_I(a)+1) M / soc^h_I(a) M)`` and has
    the property that the rectangles from ``a`` to all comparable sinks stay
    inside the socle-layer allowed region.  Concrete intervals in the family are
    obtained by choosing a canonical connected source antichain from these
    candidates.
    """

    sinks: tuple[GridPoint, ...]
    source_candidates: tuple[GridPoint, ...]


@dataclass(frozen=True)
class SubmoduleIntervalFamilyComputation:
    """Socle-layer interval families for possible submodules ``V_I -> M``."""

    bounds: GridBounds
    r: int
    sink_antichain_count: int
    families: tuple[SubmoduleIntervalFamily, ...]
    output_path: Optional[Path] = None

    @property
    def retained_family_count(self) -> int:
        return len(self.families)


@dataclass(frozen=True)
class RankFilteredSubmoduleInterval:
    """A concrete interval passing the injective-copresentation rank test."""

    family_index: int
    interval: "ConcreteSubmoduleInterval"


@dataclass(frozen=True)
class ConcreteSubmoduleInterval:
    """A concrete source/sink interval with only the data needed downstream."""

    src: tuple[GridPoint, ...]
    snk: tuple[GridPoint, ...]
    column_ranges: tuple[Optional[tuple[int, int]], ...]

    @property
    def interval(self) -> Interval:
        return Interval(self.src, self.snk)

    @property
    def size(self) -> int:
        return _column_ranges_size(self.column_ranges)


@dataclass(frozen=True)
class RankFilteredSubmoduleIntervalComputation:
    """Concrete submodule candidates retained by the rank necessary test."""

    bounds: GridBounds
    source_mode: str
    tested_intervals: int
    retained_intervals: tuple[RankFilteredSubmoduleInterval, ...]
    retained_interval_count: Optional[int] = None
    output_path: Optional[Path] = None

    @property
    def retained_count(self) -> int:
        if self.retained_interval_count is not None:
            return self.retained_interval_count
        return len(self.retained_intervals)


@dataclass(frozen=True)
class ProjectivePresentationData:
    """The first finite-grid projective presentation matrix P_1 -> P_0."""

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
            raise ValueError(f"Higher radical support computation currently supports GF(2), got {self.field}.")
        object.__setattr__(self, "p1_grades", p1_grades)
        object.__setattr__(self, "p0_grades", p0_grades)
        object.__setattr__(self, "matrix_columns", tuple(normalized_columns))


@dataclass(frozen=True)
class ProjectiveTopToSinkIndex:
    """Projective associated-top survival masks for conservative source pruning.

    A source bit is set for a sink when the pair is incomparable, or when at
    least one ``P_0`` generator born exactly at the source survives modulo both
    ``im(alpha(sink))`` and all ``P_0`` generators born at a strictly smaller
    grade. Incomparable pairs are deliberately neutral so masks for a
    multi-sink antichain can be intersected directly.
    """

    source_points: tuple[GridPoint, ...]
    sink_points: tuple[GridPoint, ...]
    compatible_source_masks_by_sink: tuple[int, ...]
    criterion: str = _PROJECTIVE_TOP_TO_SINK_CRITERION
    policy_version: int = _PROJECTIVE_TOP_TO_SINK_POLICY_VERSION
    comparable_pair_count: int = field(init=False)
    rejected_pair_count: int = field(init=False)
    mask_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        source_points = tuple(_as_grid_point(point) for point in self.source_points)
        sink_points = tuple(_as_grid_point(point) for point in self.sink_points)
        if source_points != tuple(sorted(set(source_points))):
            raise ValueError(
                "Projective top-to-sink source points must be sorted and unique."
            )
        if sink_points != tuple(sorted(set(sink_points))):
            raise ValueError(
                "Projective top-to-sink sink points must be sorted and unique."
            )
        if self.criterion != _PROJECTIVE_TOP_TO_SINK_CRITERION:
            raise ValueError(
                "Unknown projective top-to-sink criterion "
                f"{self.criterion!r}; expected {_PROJECTIVE_TOP_TO_SINK_CRITERION!r}."
            )
        if self.policy_version != _PROJECTIVE_TOP_TO_SINK_POLICY_VERSION:
            raise ValueError(
                "Unsupported projective top-to-sink policy version "
                f"{self.policy_version}; expected {_PROJECTIVE_TOP_TO_SINK_POLICY_VERSION}."
            )
        if len(self.compatible_source_masks_by_sink) != len(sink_points):
            raise ValueError(
                "Projective top-to-sink masks must have one entry per sink point."
            )

        full_source_mask = (1 << len(source_points)) - 1
        normalized_masks = []
        comparable_pair_count = 0
        rejected_pair_count = 0
        for sink, raw_mask in zip(
            sink_points,
            self.compatible_source_masks_by_sink,
        ):
            if isinstance(raw_mask, bool):
                raise ValueError(
                    "Projective top-to-sink masks must be integers, not booleans."
                )
            try:
                mask = integer_index(raw_mask)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Projective top-to-sink masks must be integers."
                ) from exc
            if mask < 0 or mask & ~full_source_mask:
                raise ValueError(
                    "Projective top-to-sink mask has a bit outside source_points."
                )
            for source_index, source in enumerate(source_points):
                if _leq(source, sink):
                    comparable_pair_count += 1
                    if not (mask >> source_index) & 1:
                        rejected_pair_count += 1
                elif not (mask >> source_index) & 1:
                    raise ValueError(
                        "Projective top-to-sink masks must leave incomparable pairs neutral."
                    )
            normalized_masks.append(mask)

        digest_payload = {
            "criterion": self.criterion,
            "policy_version": self.policy_version,
            "source_points": [list(point) for point in source_points],
            "sink_points": [list(point) for point in sink_points],
            "compatible_source_masks_by_sink": [
                format(mask, "x") for mask in normalized_masks
            ],
        }
        mask_sha256 = hashlib.sha256(
            json.dumps(
                digest_payload,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        object.__setattr__(self, "source_points", source_points)
        object.__setattr__(self, "sink_points", sink_points)
        object.__setattr__(
            self,
            "compatible_source_masks_by_sink",
            tuple(normalized_masks),
        )
        object.__setattr__(self, "comparable_pair_count", comparable_pair_count)
        object.__setattr__(self, "rejected_pair_count", rejected_pair_count)
        object.__setattr__(self, "mask_sha256", mask_sha256)

    def compatible_mask_for_sinks(self, sink_indices: Iterable[int]) -> int:
        """Return the source mask satisfying every comparable selected pair."""

        compatible_mask = (1 << len(self.source_points)) - 1
        for sink_index in sink_indices:
            compatible_mask &= self.compatible_source_masks_by_sink[int(sink_index)]
        return compatible_mask


@dataclass(frozen=True)
class InjectiveCopresentationData:
    """The first finite-grid injective copresentation matrix Q^0 -> Q^1."""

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
            raise ValueError(f"Higher socle support computation currently supports GF(2), got {self.field}.")
        object.__setattr__(self, "q0_grades", q0_grades)
        object.__setattr__(self, "q1_grades", q1_grades)
        object.__setattr__(self, "matrix_columns", tuple(normalized_columns))


@dataclass(frozen=True)
class SocleLayerSupport:
    """Support and pointwise dimensions for one socle layer."""

    layer: int
    support: tuple[GridPoint, ...]
    dimensions: tuple[tuple[GridPoint, int], ...]

    def dimension_dict(self) -> dict[GridPoint, int]:
        return dict(self.dimensions)


@dataclass(frozen=True)
class SocleLayerSupportComputation:
    """Socle-layer supports computed from an injective copresentation."""

    copresentation: InjectiveCopresentationData
    max_layer: int
    layers: tuple[SocleLayerSupport, ...]
    workers_used: int = 1
    cache_path: Optional[Path] = None
    loaded_from_cache: bool = False

    def layer(self, layer: int) -> SocleLayerSupport:
        for support in self.layers:
            if support.layer == layer:
                return support
        raise KeyError(f"No socle layer {layer} in this computation.")


@dataclass(frozen=True)
class RadicalLayerSupport:
    """Support and pointwise dimensions for one radical layer."""

    layer: int
    support: tuple[GridPoint, ...]
    dimensions: tuple[tuple[GridPoint, int], ...]

    def dimension_dict(self) -> dict[GridPoint, int]:
        return dict(self.dimensions)


@dataclass(frozen=True)
class RadicalLayerSupportComputation:
    """Radical-layer supports computed from a projective presentation."""

    presentation: ProjectivePresentationData
    max_layer: int
    layers: tuple[RadicalLayerSupport, ...]
    workers_used: int = 1
    cache_path: Optional[Path] = None
    loaded_from_cache: bool = False

    def layer(self, layer: int) -> RadicalLayerSupport:
        for support in self.layers:
            if support.layer == layer:
                return support
        raise KeyError(f"No radical layer {layer} in this computation.")


@dataclass(frozen=True)
class _LayerSupportBlockResult:
    """Sparse layer data produced by one independent x-coordinate block."""

    supports: tuple[tuple[int, tuple[GridPoint, ...]], ...]
    dimensions: tuple[tuple[int, tuple[tuple[GridPoint, int], ...]], ...]


@dataclass(frozen=True)
class _ParsedResolution:
    path: Path
    num_parameters: int
    generator_sizes: tuple[int, ...]
    generator_grades: tuple[tuple[GridPoint, ...], ...]
    matrix_columns: tuple[tuple[tuple[int, ...], ...], ...]
    grid_min: GridPoint
    grid_max: GridPoint
    field: str = "GF(2)"


@dataclass(frozen=True)
class _ColumnRangeSummary:
    column_ranges: tuple[Optional[tuple[int, int]], ...]
    sources: tuple[GridPoint, ...]
    sinks: tuple[GridPoint, ...]
    connected: bool


@dataclass(frozen=True)
class _CompactColumnRangeSummary:
    segments: tuple[tuple[int, int, Optional[tuple[int, int]]], ...]
    sources: tuple[GridPoint, ...]
    sinks: tuple[GridPoint, ...]
    connected: bool
    width: int

    def compact_ranges(self) -> _CompactColumnRanges:
        return _CompactColumnRanges(self.segments, self.width)

    def materialize(self) -> tuple[Optional[tuple[int, int]], ...]:
        ranges: list[Optional[tuple[int, int]]] = []
        for start, end, value in self.segments:
            ranges.extend([value] * (end - start))
        if len(ranges) != self.width:
            raise ValueError("Compact column-range segments do not cover the full width.")
        return tuple(ranges)


@dataclass(frozen=True)
class _AntichainDag:
    points: tuple[GridPoint, ...]
    successors: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class _ConditionedIntervalSearchContext:
    bounds: GridBounds
    support_data: ResolutionSupportData
    criterion: str
    source_dag: _AntichainDag
    sink_dag: _AntichainDag
    source_predecessors_by_sink: tuple[tuple[int, ...], ...]
    potentially_covered_sinks: frozenset[int]
    socle_supports: Optional[dict[int, set[GridPoint]]]
    socle_r: Optional[int]
    radical_supports: Optional[dict[int, set[GridPoint]]]
    radical_r: Optional[int]
    layer_filter_schedule: tuple[tuple[int, str, AbstractSet[GridPoint]], ...]
    top_p1_support: frozenset[GridPoint]
    soc_q1_support: frozenset[GridPoint]
    socle_cone_pruning: str
    adjacent_sink_bridge_pruning: bool
    single_sink_geometry_pruning: bool
    single_sink_radical_pruning: bool
    multi_sink_geometry_pruning: bool
    multi_sink_radical_pruning: bool
    projective_top_to_sink_index: Optional[ProjectiveTopToSinkIndex] = None


@dataclass(frozen=True)
class _ConditionedSourceSearch:
    sinks: tuple[GridPoint, ...]
    sink_corners: tuple[GridPoint, ...]
    sink_end_breakpoints: tuple[int, ...]
    sink_upper_suffix: tuple[int, ...]
    full_sink_mask: int
    full_requirement_mask: int
    active_source_indices: frozenset[int]
    source_coverage: tuple[int, ...]
    active_successors: tuple[tuple[int, ...], ...]
    reachable_coverage: tuple[int, ...]
    start_indices: tuple[int, ...]
    completion_indices: frozenset[int]
    socle_filter_prevalidated: bool = False
    socle_cone_pruned: bool = False
    socle_cone_decision: str = "off"
    socle_cone_complete_path_count: int = 0
    socle_cone_complete_path_count_capped: bool = False
    socle_cone_scanned_cells: int = 0
    socle_cone_active_before: int = 0


@dataclass(frozen=True)
class _ConditionedCandidateGeometry:
    summary: _CompactColumnRangeSummary
    source_corners: tuple[GridPoint, ...]
    proper_sources: tuple[GridPoint, ...]
    sink_corners: tuple[GridPoint, ...]
    proper_sinks: tuple[GridPoint, ...]


@dataclass(frozen=True)
class _SourcePrefixComponent:
    indices: tuple[int, ...]
    include_descendants: bool = True


@dataclass(frozen=True)
class _SingleSinkSurvivorRefinementPlan:
    """Exact physical refinements that preserve every logical DFS task."""

    physical_groups_by_logical_task: tuple[
        tuple[tuple[_SourcePrefixComponent, ...], ...],
        ...,
    ]
    logical_survivor_weights: tuple[int, ...]
    target_survivor_weight: int
    memo_entry_count: int


class _SingleSinkSurvivorMemoLimitExceeded(RuntimeError):
    """Internal signal that exact survivor planning must fall back atomically."""


@dataclass(frozen=True)
class _ColumnRangeBounds:
    min_x: int
    max_x: int
    min_y: int
    max_y: int


def load_resolution_support_data(
    projective_txt: PathLike,
    injective_txt: PathLike,
) -> ResolutionSupportData:
    """Load crt support data from Scheme 1 finite-grid txt outputs."""

    projective = _parse_resolution_txt(projective_txt)
    injective = _parse_resolution_txt(injective_txt)

    _require_compressed_grid(projective)
    _require_compressed_grid(injective)
    if projective.grid_max != injective.grid_max:
        raise CandidateParseError(
            f"Projective grid max {projective.grid_max} does not match "
            f"injective grid max {injective.grid_max}."
        )

    if len(projective.generator_grades) < 1:
        raise CandidateParseError("Projective resolution has no terms.")
    if len(injective.generator_grades) < 1:
        raise CandidateParseError("Injective coresolution has no terms.")

    return ResolutionSupportData(
        bounds=GridBounds(projective.grid_max),
        top_p0_support=projective.generator_grades[-1],
        top_p1_support=projective.generator_grades[-2]
        if len(projective.generator_grades) >= 2
        else (),
        soc_q0_support=injective.generator_grades[0],
        soc_q1_support=injective.generator_grades[1]
        if len(injective.generator_grades) >= 2
        else (),
        projective_path=projective.path,
        injective_path=injective.path,
    )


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


def default_layer_support_output_path(
    source_txt: PathLike,
    kind: str,
    *,
    max_layer: int,
    min_layer: int = 1,
    stop_at_empty: bool = False,
    support_only: bool = False,
    output_dir: Optional[PathLike] = None,
) -> Path:
    """Return a stable, general-purpose output path for computed layer data.

    The default directory is ``outputs/finite_grid_layer_supports`` beside this
    module.  The path encodes every mathematical option, while the cache file
    itself also records and validates the complete source-file SHA-256 digest.
    """

    normalized_kind = kind.strip().lower()
    if normalized_kind not in {"socle", "radical"}:
        raise ValueError("kind must be either 'socle' or 'radical'.")
    source = Path(source_txt).expanduser().resolve()
    root = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parent / "outputs" / _LAYER_SUPPORT_OUTPUT_DIRECTORY
    )
    source_label = source.stem[:96].rstrip("._-")
    source_content_digest = _file_sha256(source)[:12]
    detail_label = "supports" if support_only else "dimensions"
    stop_label = "stop_at_empty" if stop_at_empty else "full_range"
    return root / (
        f"{source_label}.{normalized_kind}_layers.L{min_layer}-L{max_layer}."
        f"{detail_label}.{stop_label}.{source_content_digest}.jsonl.gz"
    )


def compute_radical_layer_supports_from_projective_txt(
    projective_txt: PathLike,
    max_layer: int,
    *,
    min_layer: int = 1,
    stop_at_empty: bool = False,
    support_only: bool = False,
    workers: int = 1,
    cache_path: Optional[PathLike] = None,
    reuse_cache: bool = True,
) -> RadicalLayerSupportComputation:
    """Compute radical-layer supports from a projective txt file.

    ``workers`` partitions the finite grid into independent x-coordinate
    blocks.  When ``cache_path`` is provided, a versioned cache is validated
    against the source-file digest and all mathematical parameters before it
    is reused.
    """

    presentation = load_projective_presentation_data(projective_txt)
    cache = Path(cache_path) if cache_path is not None else None
    cache_key = _layer_support_cache_key(
        "radical",
        Path(projective_txt),
        max_layer=max_layer,
        min_layer=min_layer,
        stop_at_empty=stop_at_empty,
        support_only=support_only,
    )
    if cache is not None and reuse_cache:
        cached = _load_radical_layer_support_cache(cache, cache_key, presentation)
        if cached is not None:
            return cached

    computed = compute_radical_layer_supports(
        presentation,
        max_layer,
        min_layer=min_layer,
        stop_at_empty=stop_at_empty,
        support_only=support_only,
        workers=workers,
    )
    result = RadicalLayerSupportComputation(
        presentation=computed.presentation,
        max_layer=computed.max_layer,
        layers=computed.layers,
        workers_used=computed.workers_used,
        cache_path=cache,
        loaded_from_cache=False,
    )
    if cache is not None:
        _write_layer_support_cache(
            cache,
            cache_key,
            result.max_layer,
            result.layers,
            grid_height=result.presentation.bounds.dimensions[1],
        )
    return result


def compute_radical_layer_supports(
    presentation: ProjectivePresentationData,
    max_layer: int,
    *,
    min_layer: int = 1,
    stop_at_empty: bool = False,
    support_only: bool = False,
    workers: int = 1,
) -> RadicalLayerSupportComputation:
    """Compute supports of ``rad^(j-1) M / rad^j M`` from ``P_1 -> P_0``.

    This follows the local formula from the Radical layers section:

    ``dim(rad^r M / rad^(r+1) M)_x =
    |L_r(x)| - (rank D_{R_<r+1(x), C(x)} - rank D_{R_<r(x), C(x)})``.

    Public layer labels are 1-based, so layer ``j`` stores the formula with
    internal radical depth ``r = j - 1``.  The largest possible public layer on
    a grid with upper grade ``(n, m)`` is ``n + m + 1``.

    For each grid point, rows of ``P_0`` are added by increasing distance from
    their projective grade to the point, and an incremental GF(2) row-rank basis
    records the rank increase of each distance shell.
    """

    if min_layer < 1:
        raise ValueError("min_layer must be at least 1.")
    max_possible_layer = presentation.bounds.max_grade[0] + presentation.bounds.max_grade[1] + 1
    if max_layer < min_layer:
        raise ValueError(f"max_layer={max_layer} is smaller than min_layer={min_layer}.")
    if max_layer > max_possible_layer:
        raise ValueError(
            f"max_layer={max_layer} exceeds n+m+1={max_possible_layer} for grid max "
            f"{presentation.bounds.max_grade}."
        )

    worker_count = _validated_layer_worker_count(workers, presentation.bounds.dimensions[0])
    block_results = _compute_radical_layer_blocks(
        presentation,
        max_layer=max_layer,
        min_layer=min_layer,
        support_only=support_only,
        workers=worker_count,
    )
    layer_supports, layer_dimensions = _merge_layer_support_blocks(
        block_results,
        max_layer=max_layer,
        support_only=support_only,
    )

    final_max_layer = max_layer
    if stop_at_empty:
        for layer in range(min_layer, max_layer + 1):
            layer_is_empty = not layer_supports[layer] if support_only else not layer_dimensions[layer]
            if layer_is_empty:
                final_max_layer = layer
                break

    if support_only:
        layers = tuple(
            RadicalLayerSupport(
                layer=layer,
                support=tuple(sorted(layer_supports[layer])),
                dimensions=(),
            )
            for layer in range(min_layer, final_max_layer + 1)
        )
    else:
        layers = tuple(
            RadicalLayerSupport(
                layer=layer,
                support=tuple(sorted(layer_dimensions[layer])),
                dimensions=tuple(sorted(layer_dimensions[layer].items())),
            )
            for layer in range(min_layer, final_max_layer + 1)
        )
    return RadicalLayerSupportComputation(
        presentation=presentation,
        max_layer=final_max_layer,
        layers=layers,
        workers_used=worker_count,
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


def compute_socle_layer_supports_from_injective_txt(
    injective_txt: PathLike,
    max_layer: int,
    *,
    min_layer: int = 1,
    stop_at_empty: bool = False,
    support_only: bool = False,
    workers: int = 1,
    cache_path: Optional[PathLike] = None,
    reuse_cache: bool = True,
) -> SocleLayerSupportComputation:
    """Compute socle-layer supports from a finite-grid injective txt file.

    ``max_layer`` is the largest layer to compute.  On a grid with upper
    coordinate ``(n, m)``, the allowed maximum is ``n + m + 1``.  Set
    ``min_layer=2`` when the ordinary socle support from ``Q^0`` is already
    displayed elsewhere.  ``workers`` partitions the finite grid into
    independent x-coordinate blocks.  When ``cache_path`` is provided, a
    versioned cache is validated against the source-file digest and all
    mathematical parameters before it is reused.
    """

    copresentation = load_injective_copresentation_data(injective_txt)
    cache = Path(cache_path) if cache_path is not None else None
    cache_key = _layer_support_cache_key(
        "socle",
        Path(injective_txt),
        max_layer=max_layer,
        min_layer=min_layer,
        stop_at_empty=stop_at_empty,
        support_only=support_only,
    )
    if cache is not None and reuse_cache:
        cached = _load_socle_layer_support_cache(cache, cache_key, copresentation)
        if cached is not None:
            return cached

    computed = compute_socle_layer_supports(
        copresentation,
        max_layer,
        min_layer=min_layer,
        stop_at_empty=stop_at_empty,
        support_only=support_only,
        workers=workers,
    )
    result = SocleLayerSupportComputation(
        copresentation=computed.copresentation,
        max_layer=computed.max_layer,
        layers=computed.layers,
        workers_used=computed.workers_used,
        cache_path=cache,
        loaded_from_cache=False,
    )
    if cache is not None:
        _write_layer_support_cache(
            cache,
            cache_key,
            result.max_layer,
            result.layers,
            grid_height=result.copresentation.bounds.dimensions[1],
        )
    return result


def compute_socle_layer_supports(
    copresentation: InjectiveCopresentationData,
    max_layer: int,
    *,
    min_layer: int = 1,
    stop_at_empty: bool = False,
    support_only: bool = False,
    workers: int = 1,
) -> SocleLayerSupportComputation:
    """Compute supports of ``soc^j M / soc^{j-1} M`` from ``Q^0 -> Q^1``.

    The implementation follows the local formula in Section 3.1 of the
    referenced manuscript:

    ``dim (soc^r M)_x = |C_r(x)| - rank C_{R(x), C_r(x)}``.

    For each grid point, active columns are added in increasing layer order and
    an incremental GF(2) row-echelon basis is maintained.  This avoids rebuilding
    and reranking a submatrix for every ``(x, r)`` pair.

    Set ``stop_at_empty=True`` to keep layers only through the first empty layer.
    Set ``support_only=True`` when downstream code only needs membership in the
    layer support; this skips storing pointwise dimensions.
    """

    if min_layer < 1:
        raise ValueError("min_layer must be at least 1.")
    max_possible_layer = copresentation.bounds.max_grade[0] + copresentation.bounds.max_grade[1] + 1
    if max_layer < min_layer:
        raise ValueError(f"max_layer={max_layer} is smaller than min_layer={min_layer}.")
    if max_layer > max_possible_layer:
        raise ValueError(
            f"max_layer={max_layer} exceeds n+m+1={max_possible_layer} for grid max "
            f"{copresentation.bounds.max_grade}."
        )

    worker_count = _validated_layer_worker_count(workers, copresentation.bounds.dimensions[0])
    block_results = _compute_socle_layer_blocks(
        copresentation,
        max_layer=max_layer,
        min_layer=min_layer,
        support_only=support_only,
        workers=worker_count,
    )
    layer_supports, layer_dimensions = _merge_layer_support_blocks(
        block_results,
        max_layer=max_layer,
        support_only=support_only,
    )

    final_max_layer = max_layer
    if stop_at_empty:
        for layer in range(min_layer, max_layer + 1):
            layer_is_empty = not layer_supports[layer] if support_only else not layer_dimensions[layer]
            if layer_is_empty:
                final_max_layer = layer
                break

    if support_only:
        layers = tuple(
            SocleLayerSupport(
                layer=layer,
                support=tuple(sorted(layer_supports[layer])),
                dimensions=(),
            )
            for layer in range(min_layer, final_max_layer + 1)
        )
    else:
        layers = tuple(
            SocleLayerSupport(
                layer=layer,
                support=tuple(sorted(layer_dimensions[layer])),
                dimensions=tuple(sorted(layer_dimensions[layer].items())),
            )
            for layer in range(min_layer, final_max_layer + 1)
        )
    return SocleLayerSupportComputation(
        copresentation=copresentation,
        max_layer=final_max_layer,
        layers=layers,
        workers_used=worker_count,
    )


def compute_module_support(copresentation: InjectiveCopresentationData) -> tuple[GridPoint, ...]:
    """Return ``supp M`` from an injective copresentation ``Q^0 -> Q^1``.

    At each grid point ``x`` this computes
    ``dim M_x = |A(x)| - rank C_{B(x), A(x)}`` over GF(2), where
    ``A(x) = {j | x <= a_j}`` and ``B(x) = {i | x <= b_i}``.
    """

    context = _InjectiveRankContext(copresentation)
    support = []
    max_x, max_y = copresentation.bounds.max_grade
    for x_coord in range(max_x + 1):
        for y_coord in range(max_y + 1):
            point = (x_coord, y_coord)
            row_mask = _active_grade_mask(point, context.q1_active_masks_by_x)
            column_mask = _active_grade_mask(point, context.q0_active_masks_by_x)
            if column_mask.bit_count() - _restricted_column_rank(row_mask, column_mask, context) > 0:
                support.append(point)
    return tuple(support)


def module_support_from_socle_layers(
    module_socle_layer_supports: Mapping[int, Iterable[GridPoint]],
) -> tuple[GridPoint, ...]:
    """Return the union of already computed socle-layer supports."""

    support: set[GridPoint] = set()
    for points in module_socle_layer_supports.values():
        support.update(_normalize_points(points))
    return tuple(sorted(support))


def compute_reachability_regions(
    copresentation: InjectiveCopresentationData,
    omegas: Optional[Iterable[GridPoint]] = None,
    *,
    module_support: Optional[Iterable[GridPoint]] = None,
) -> dict[GridPoint, tuple[GridPoint, ...]]:
    """Compute projected-kernel reachability regions ``R_omega``.

    For ``omega`` in the selected column labels, this returns the points ``x``
    with ``x <= omega`` and nonzero projection

    ``ker C_{B(x), A(x)} -> k^{A_omega}``.

    The rank criterion used is

    ``rank C_{B(x), A(x)} < rank C_{B(x), A(x) \\ A_omega} + |A_omega|``.
    """

    context = _InjectiveRankContext(copresentation)
    omega_tuple = _normalize_points(
        omegas if omegas is not None else context.q0_point_masks
    )
    if module_support is not None:
        support_points = _normalize_points(module_support)
        points_by_omega = {
            omega: tuple(point for point in support_points if _leq(point, omega))
            for omega in omega_tuple
        }
    else:
        points_by_omega = {
            omega: tuple(
                (x_coord, y_coord)
                for x_coord in range(omega[0] + 1)
                for y_coord in range(omega[1] + 1)
            )
            for omega in omega_tuple
        }

    regions: dict[GridPoint, tuple[GridPoint, ...]] = {}
    for omega in omega_tuple:
        omega_mask = context.q0_point_masks.get(omega, 0)
        if not omega_mask:
            regions[omega] = ()
            continue
        reachable = []
        for point in points_by_omega[omega]:
            row_mask = _active_grade_mask(point, context.q1_active_masks_by_x)
            column_mask = _active_grade_mask(point, context.q0_active_masks_by_x)
            if not column_mask & omega_mask:
                continue
            rank_all = _restricted_column_rank(row_mask, column_mask, context)
            rank_without = _restricted_column_rank(row_mask, column_mask & ~omega_mask, context)
            if rank_all < rank_without + omega_mask.bit_count():
                reachable.append(point)
        regions[omega] = tuple(reachable)
    return regions


def build_interval_candidate(interval: Interval, bounds: GridBounds) -> IntervalCandidate:
    """Build cached finite-grid interval data from a utils.Interval."""

    points = interval_points(interval, bounds)
    if not points:
        raise ValueError("An interval candidate must have a nonempty hull.")
    if not is_interval_points(points, bounds):
        raise ValueError("The candidate hull is not a connected convex interval.")

    src, snk = interval_sources_sinks(points, bounds)
    normalized_interval = Interval(src, snk)
    src_uuset, snk_ddset = proper_sources_sinks_from_extrema(src, snk, bounds)
    column_ranges = _interval_column_ranges(src, snk, bounds)
    if column_ranges is None:
        raise ValueError("An interval candidate must have a nonempty hull.")
    return IntervalCandidate(
        interval=normalized_interval,
        src=src,
        snk=snk,
        src_1_circ=src_1_circ(src),
        src_uuset=src_uuset,
        snk_1_circ=snk_1_circ(snk),
        snk_ddset=snk_ddset,
        column_ranges=column_ranges,
        points=None,
    )


def interval_points(interval: Interval, bounds: GridBounds) -> tuple[GridPoint, ...]:
    """Return the sorted hull points of a utils.Interval in the compressed grid."""

    return _normalize_points(int_hull_Rfree(interval, _gridsize(bounds)))


def interval_sources_sinks(
    points: Iterable[GridPoint],
    bounds: GridBounds,
) -> tuple[tuple[GridPoint, ...], tuple[GridPoint, ...]]:
    """Return source and sink antichains for a point set."""

    point_tuple = _normalize_points(points)
    if not point_tuple:
        return (), ()
    src, snk = get_src_snk_Rfree(list(point_tuple))
    return _normalize_points(src), _normalize_points(snk)


def proper_sources_sinks(
    points: Iterable[GridPoint],
    bounds: GridBounds,
) -> tuple[tuple[GridPoint, ...], tuple[GridPoint, ...]]:
    """Return src(uuset I) and snk(ddset I) for an interval point set."""

    point_tuple = _normalize_points(points)
    if not point_tuple:
        return (), ()
    src_uuset, snk_ddset = get_prop_src_snk_Rfree(list(point_tuple), _gridsize(bounds))
    return _normalize_points(src_uuset), _normalize_points(snk_ddset)


def proper_sources_sinks_from_extrema(
    sources: Iterable[GridPoint],
    sinks: Iterable[GridPoint],
    bounds: GridBounds,
) -> tuple[tuple[GridPoint, ...], tuple[GridPoint, ...]]:
    """Return src(uuset I) and snk(ddset I) directly from source/sink antichains."""

    source_tuple = _normalize_points(sources)
    sink_tuple = _normalize_points(sinks)
    if len(bounds.dimensions) == 2:
        return _proper_sources_sinks_from_extrema_2d(source_tuple, sink_tuple, bounds)

    src_uuset, snk_ddset = get_prop_src_snk_from_extrema_Rfree(
        list(source_tuple),
        list(sink_tuple),
        _gridsize(bounds),
    )
    return _normalize_points(src_uuset), _normalize_points(snk_ddset)


def src_1_circ(
    sources: Iterable[GridPoint],
    rep: Optional[Representation] = None,
) -> tuple[GridPoint, ...]:
    """Return adjacent joins of sources ordered by increasing second coordinate."""

    ordered = sorted(_normalize_points(sources), key=lambda point: (point[1], point[0]))
    return _normalize_points(
        _join_grid(left, right)
        for left, right in zip(ordered, ordered[1:])
    )


def snk_1_circ(
    sinks: Iterable[GridPoint],
    rep: Optional[Representation] = None,
) -> tuple[GridPoint, ...]:
    """Return adjacent meets of sinks ordered by increasing second coordinate."""

    ordered = sorted(_normalize_points(sinks), key=lambda point: (point[1], point[0]))
    return _normalize_points(
        _meet_grid(left, right)
        for left, right in zip(ordered, ordered[1:])
    )


def is_interval_points(points: Iterable[GridPoint], bounds: GridBounds) -> bool:
    """Return True when points form a nonempty connected convex interval."""

    point_tuple = _normalize_points(points)
    if not point_tuple:
        return False
    src, snk = interval_sources_sinks(point_tuple, bounds)
    interval = Interval(src, snk)
    return set(point_tuple) == set(interval_points(interval, bounds)) and _is_connected_points(point_tuple)


def passes_crt0(
    interval: Interval | IntervalCandidate,
    support_data: ResolutionSupportData,
) -> bool:
    """Check the crt0 necessary criterion."""

    candidate = _ensure_candidate(interval, support_data)
    return set(candidate.src).issubset(support_data.top_p0_support) and set(
        candidate.snk
    ).issubset(support_data.soc_q0_support)


def passes_crt1_2d(
    interval: Interval | IntervalCandidate,
    support_data: ResolutionSupportData,
) -> bool:
    """Check the specialized 2D-grid crt1 necessary criterion."""

    candidate = _ensure_candidate(interval, support_data)
    if not passes_crt0(candidate, support_data):
        return False
    source_constraint = set(candidate.src_1_circ).union(candidate.src_uuset)
    sink_constraint = set(candidate.snk_1_circ).union(candidate.snk_ddset)
    return source_constraint.issubset(support_data.top_p1_support) and sink_constraint.issubset(
        support_data.soc_q1_support
    )


def passes_zero_pair(
    interval: Interval | IntervalCandidate,
    oracle: Optional[ZeroPairOracle],
    support_data: Optional[ResolutionSupportData] = None,
) -> bool:
    """Check the optional zero-pair criterion when an oracle is available."""

    if oracle is None:
        return True
    if isinstance(interval, IntervalCandidate):
        candidate = interval
    elif support_data is not None:
        candidate = build_interval_candidate(interval, support_data.bounds)
    else:
        raise ValueError("support_data is required for non-cached intervals.")

    for source in candidate.src:
        for sink in candidate.snk:
            if _leq(source, sink) and not oracle(source, sink):
                return False
    return True


def filter_interval_candidates(
    intervals: Iterable[Interval | IntervalCandidate | tuple[Iterable[GridPoint], Iterable[GridPoint]]],
    support_data: ResolutionSupportData,
    *,
    criterion: str = "crt1_2d",
    zero_pair_oracle: Optional[ZeroPairOracle] = None,
) -> list[IntervalCandidate]:
    """Filter supplied intervals by a conservative necessary criterion."""

    retained = []
    for interval_like in intervals:
        candidate = _ensure_candidate(interval_like, support_data)
        if _passes_criterion(candidate, support_data, criterion) and passes_zero_pair(
            candidate,
            zero_pair_oracle,
        ):
            retained.append(candidate)
    return retained


def enumerate_rectangular_intervals(bounds: GridBounds) -> list[IntervalCandidate]:
    """Generate all rectangular intervals in the compressed grid."""

    candidates = []
    max_x, max_y = bounds.max_grade
    for x0 in range(max_x + 1):
        for y0 in range(max_y + 1):
            for x1 in range(x0, max_x + 1):
                for y1 in range(y0, max_y + 1):
                    candidates.append(build_interval_candidate(Interval([(x0, y0)], [(x1, y1)]), bounds))
    return candidates


def iter_intervals_from_supports(
    bounds: GridBounds,
    support_data: ResolutionSupportData,
    *,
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
    multi_sink_geometry_pruning: bool = True,
    multi_sink_radical_pruning: bool = True,
    projective_top_to_sink_index: Optional[ProjectiveTopToSinkIndex] = None,
    stats: Optional[CandidateGenerationStats] = None,
    progress_callback: Optional[Callable[[CandidateGenerationStats], None]] = None,
    progress_every: int = 100000,
) -> Iterator[IntervalCandidate]:
    """Yield exact candidates without materializing either antichain family.

    Sink antichains are traversed lazily.  For each fixed sink antichain, the
    possible source support is restricted by comparability and by the source
    point's required socle layer before source antichains are traversed.  The
    returned family is the same family selected by the exhaustive Cartesian
    search, but the search does not construct its global source-by-sink product.
    """

    generation_stats = stats if stats is not None else CandidateGenerationStats()
    yield from _iter_intervals_from_supports_conditioned(
        bounds,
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
        stats=generation_stats,
        progress_callback=progress_callback,
        progress_every=progress_every,
    )


def enumerate_intervals_from_supports(
    bounds: GridBounds,
    support_data: ResolutionSupportData,
    *,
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
    multi_sink_geometry_pruning: bool = True,
    multi_sink_radical_pruning: bool = True,
    projective_top_to_sink_index: Optional[ProjectiveTopToSinkIndex] = None,
) -> list[IntervalCandidate]:
    """Generate and filter intervals from P0-source and Q0-sink supports."""

    candidates, _generated_count = _enumerate_intervals_from_supports_with_stats(
        bounds,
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
    )
    return candidates


def compute_interval_candidates(
    projective_txt: PathLike,
    injective_txt: PathLike,
    output_path: Optional[PathLike] = None,
    *,
    criterion: str = "crt1_2d",
    generation_mode: str = "support_antichains",
    max_antichains: Optional[int] = 200000,
    max_candidates: Optional[int] = 200000,
    point_display_limit: Optional[int] = None,
    include_size: bool = False,
    socle_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]] = None,
    socle_filter_r: Optional[int] = None,
    radical_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]] = None,
    radical_filter_r: Optional[int] = None,
    socle_cone_pruning: str = "adaptive",
    adjacent_sink_bridge_pruning: bool = True,
    single_sink_geometry_pruning: bool = True,
    single_sink_radical_pruning: bool = True,
    multi_sink_geometry_pruning: bool = True,
    multi_sink_radical_pruning: bool = True,
) -> IntervalCandidateComputation:
    """Compute interval candidates and optionally write a txt report."""

    support_data = load_resolution_support_data(projective_txt, injective_txt)
    if generation_mode == "support_antichains":
        candidates, generated_count = _enumerate_intervals_from_supports_with_stats(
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
        )
    elif generation_mode == "rectangles":
        rectangles = enumerate_rectangular_intervals(support_data.bounds)
        generated_count = len(rectangles)
        if max_candidates is not None and generated_count > max_candidates:
            raise CandidateGenerationLimitError(
                f"Generated {generated_count} rectangles, exceeding max_candidates={max_candidates}."
            )
        candidates = filter_interval_candidates(rectangles, support_data, criterion=criterion)
        normalized_socle_supports, effective_socle_r = _normalize_optional_socle_filter(
            socle_layer_supports,
            socle_filter_r,
        )
        normalized_radical_supports, effective_radical_r = _normalize_optional_radical_filter(
            radical_layer_supports,
            radical_filter_r,
        )
        if (
            (normalized_socle_supports is not None and effective_socle_r is not None)
            or (normalized_radical_supports is not None and effective_radical_r is not None)
        ):
            candidates = [
                candidate
                for candidate in candidates
                if _passes_layer_filters_from_ranges(
                    candidate.src,
                    candidate.snk,
                    candidate.column_ranges,
                    normalized_socle_supports,
                    effective_socle_r,
                    normalized_radical_supports,
                    effective_radical_r,
                )
            ]
    else:
        raise ValueError(f"Unknown generation_mode: {generation_mode!r}.")

    result = IntervalCandidateComputation(
        support_data=support_data,
        candidates=tuple(candidates),
        generated_count=generated_count,
        retained_count=len(candidates),
        criterion=criterion,
        generation_mode=generation_mode,
        socle_filter_r=_effective_socle_filter_r(socle_layer_supports, socle_filter_r),
        radical_filter_r=_effective_radical_filter_r(radical_layer_supports, radical_filter_r),
        output_path=Path(output_path) if output_path is not None else _default_output_path(projective_txt),
    )
    if result.output_path is not None:
        write_interval_candidates_text(
            result,
            result.output_path,
            point_display_limit=point_display_limit,
            include_size=include_size,
        )
    return result


def load_interval_candidates_text(
    path: PathLike,
    *,
    projective_txt: Optional[PathLike] = None,
    injective_txt: Optional[PathLike] = None,
) -> IntervalCandidateComputation:
    """Load a candidate txt file written by ``write_interval_candidates_text``."""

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

    projective_path = Path(projective_txt) if projective_txt is not None else Path(header["projective_resolution"])
    injective_path = Path(injective_txt) if injective_txt is not None else Path(header["injective_coresolution"])
    support_data = load_resolution_support_data(projective_path, injective_path)

    candidates = []
    current: dict[str, str] = {}

    def flush_current() -> None:
        if not current:
            return
        src = _parse_points_field(current.get("src", "-"))
        snk = _parse_points_field(current.get("snk", "-"))
        column_ranges = _interval_column_ranges(src, snk, support_data.bounds)
        if column_ranges is None:
            raise CandidateParseError(f"Candidate in {input_path} has an empty interval: src={src}, snk={snk}.")
        candidates.append(
            IntervalCandidate(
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
        )

    for raw_line in raw_lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("interval "):
            flush_current()
            current = {}
            continue
        key, separator, value = line.partition(":")
        if separator:
            current[key.strip()] = value.strip()
    flush_current()

    return IntervalCandidateComputation(
        support_data=support_data,
        candidates=tuple(candidates),
        generated_count=int(header.get("generated_intervals", len(candidates))),
        retained_count=int(header.get("retained_intervals", len(candidates))),
        criterion=header.get("criterion", "unknown"),
        generation_mode=header.get("generation_mode", "unknown"),
        socle_filter_r=int(header["socle_filter_r"]) if "socle_filter_r" in header else None,
        radical_filter_r=int(header["radical_filter_r"]) if "radical_filter_r" in header else None,
        output_path=input_path,
    )


def write_interval_candidates_text(
    result: IntervalCandidateComputation,
    path: PathLike,
    *,
    point_display_limit: Optional[int] = None,
    include_size: bool = False,
) -> Path:
    """Write candidate intervals as a human-readable txt file.

    By default this writes only extrema and criterion support data.  Internal
    interval points and interval sizes are intentionally omitted because large
    grids make those fields bulky and downstream computations reconstruct size
    from the compact column-range representation when needed.
    """

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    support = result.support_data
    lines = [
        "# finite_grid_interval_candidates",
        f"# projective_resolution: {support.projective_path}",
        f"# injective_coresolution: {support.injective_path}",
        "# grid min: 0 0",
        f"# grid max: {_format_point_plain(support.bounds.max_grade)}",
        f"# criterion: {result.criterion}",
        f"# generation_mode: {result.generation_mode}",
        f"# generated_intervals: {result.generated_count}",
        f"# retained_intervals: {result.retained_count}",
    ]
    if result.socle_filter_r is not None:
        lines.append(f"# socle_filter_r: {result.socle_filter_r}")
    if result.radical_filter_r is not None:
        lines.append(f"# radical_filter_r: {result.radical_filter_r}")

    for index, candidate in enumerate(result.candidates, start=1):
        lines.extend(
            [
                "",
                f"interval {index}",
                f"src: {_format_points(candidate.src)}",
                f"snk: {_format_points(candidate.snk)}",
                f"src_1_circ: {_format_points(candidate.src_1_circ)}",
                f"src_uuset: {_format_points(candidate.src_uuset)}",
                f"snk_1_circ: {_format_points(candidate.snk_1_circ)}",
                f"snk_ddset: {_format_points(candidate.snk_ddset)}",
            ]
        )
        if include_size:
            lines.append(f"size: {candidate.size}")
        if point_display_limit is not None and candidate.size <= point_display_limit:
            points = candidate.points
            if points is None:
                points = interval_points(candidate.interval, support.bounds)
            lines.append(f"points: {_format_points(points)}")
        elif point_display_limit is not None:
            lines.append(f"points: omitted; size exceeds {point_display_limit}")

    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def interval_socle_layer_support(
    candidate: IntervalCandidate,
    layer: int,
) -> tuple[GridPoint, ...]:
    """Return ``supp(soc^layer V_I / soc^(layer-1) V_I)``.

    This is the set of grid points ``x`` in the interval with ``h_I(x)=layer-1``
    from formula ``eqn:soc-layer-interval``.
    """

    if layer < 1:
        raise ValueError("layer must be at least 1.")
    supports = interval_socle_layer_supports_up_to(candidate, layer)
    return supports.get(layer, ())


def interval_socle_layer_supports_up_to(
    candidate: IntervalCandidate,
    max_layer: int,
) -> dict[int, tuple[GridPoint, ...]]:
    """Return interval socle-layer supports for layers ``1..max_layer``."""

    if max_layer < 1:
        raise ValueError("max_layer must be at least 1.")
    by_height = _interval_height_supports_up_to(candidate, max_layer - 1)
    return {
        layer: tuple(sorted(by_height.get(layer - 1, ())))
        for layer in range(1, max_layer + 1)
    }


def passes_crit_r_socle_layers(
    candidate: IntervalCandidate,
    module_socle_layer_supports: dict[int, frozenset[GridPoint]] | dict[int, set[GridPoint]],
    r: int,
) -> bool:
    """Return whether an interval satisfies the socle-layer support criterion.

    The layer cap ``r`` is 1-based: layer ``j`` means
    ``soc^j V_I / soc^(j-1) V_I``.
    """

    if r < 1:
        raise ValueError("r must be at least 1.")
    interval_layers = _interval_height_supports_up_to(candidate, r - 1)
    for height, points in interval_layers.items():
        module_support = module_socle_layer_supports.get(height + 1, frozenset())
        if not points.issubset(module_support):
            return False
    return True


def interval_radical_layer_support(
    candidate: IntervalCandidate,
    layer: int,
) -> tuple[GridPoint, ...]:
    """Return ``supp(rad^(layer-1) V_I / rad^layer V_I)``."""

    if layer < 1:
        raise ValueError("layer must be at least 1.")
    supports = interval_radical_layer_supports_up_to(candidate, layer)
    return supports.get(layer, ())


def interval_radical_layer_supports_up_to(
    candidate: IntervalCandidate,
    max_layer: int,
) -> dict[int, tuple[GridPoint, ...]]:
    """Return interval radical-layer supports for layers ``1..max_layer``."""

    if max_layer < 1:
        raise ValueError("max_layer must be at least 1.")
    by_depth = _interval_depth_supports_up_to(candidate, max_layer - 1)
    return {
        layer: tuple(sorted(by_depth.get(layer - 1, ())))
        for layer in range(1, max_layer + 1)
    }


def passes_radical_layer_supports(
    candidate: IntervalCandidate,
    module_radical_layer_supports: dict[int, frozenset[GridPoint]] | dict[int, set[GridPoint]],
    r: int,
) -> bool:
    """Return whether an interval satisfies radical-layer support inclusion."""

    if r < 1:
        raise ValueError("r must be at least 1.")
    interval_layers = _interval_depth_supports_up_to(candidate, r - 1)
    for depth, points in interval_layers.items():
        module_support = module_radical_layer_supports.get(depth + 1, frozenset())
        if not points.issubset(module_support):
            return False
    return True


def generate_submodule_interval_families_from_socle_layers(
    bounds: GridBounds,
    module_socle_layer_supports: dict[int, frozenset[GridPoint]] | dict[int, set[GridPoint]],
    *,
    r: int,
    reachability_regions: Optional[Mapping[GridPoint, Iterable[GridPoint]]] = None,
    module_support: Optional[Iterable[GridPoint]] = None,
    output_path: Optional[PathLike] = None,
) -> SubmoduleIntervalFamilyComputation:
    """Generate socle-constrained interval families for submodules ``V_I -> M``.

    This uses only the supports of ``soc^k M / soc^(k-1) M``.  The first layer
    supplies possible sink antichains ``max(I)``.  For each sink antichain, the
    formula ``eqn:soc-layer-interval`` determines which grid points may occur at
    each height ``h_I(x)``.  The source candidates are then cut down by the
    top-restriction criterion for minimal points.

    If ``reachability_regions`` is supplied, a point ``x`` is allowed for a
    sink antichain ``W`` only when ``x in R_omega`` for every ``omega in W`` with
    ``x <= omega``.  This implements the projected-kernel reachability pruning
    criterion before concrete source antichains are enumerated.

    The returned objects are families, not fully enumerated source antichains,
    because without projective/top constraints the number of concrete intervals
    can be exponential.
    """

    if r < 0:
        raise ValueError("r must be nonnegative.")

    normalized_supports = {
        int(layer): set(_normalize_points(points))
        for layer, points in module_socle_layer_supports.items()
    }
    reachability_sets = _normalize_reachability_regions(reachability_regions)
    module_support_set = (
        set(_normalize_points(module_support)) if module_support is not None else None
    )
    sink_antichains = _generate_antichains(normalized_supports.get(1, ()), None)

    families: list[SubmoduleIntervalFamily] = []
    for sinks in sink_antichains:
        reachability_allowed = None
        if reachability_sets is not None:
            _require_reachability_regions_for_sinks(sinks, reachability_sets)
            reachability_allowed = lambda point, sinks=sinks: _point_reachable_to_sinks(
                point,
                sinks,
                reachability_sets,
            )
            if module_support_set is not None and not _sinks_share_reachability_component(
                sinks,
                module_support_set,
                reachability_allowed,
            ):
                continue
        source_candidates = _source_candidates_for_submodule_family(
            sinks,
            bounds,
            normalized_supports,
            r,
            point_allowed=reachability_allowed,
        )
        if source_candidates:
            families.append(
                SubmoduleIntervalFamily(
                    sinks=sinks,
                    source_candidates=source_candidates,
                )
            )

    result = SubmoduleIntervalFamilyComputation(
        bounds=bounds,
        r=r,
        sink_antichain_count=len(sink_antichains),
        families=tuple(families),
        output_path=Path(output_path) if output_path is not None else None,
    )
    if output_path is not None:
        write_submodule_interval_families_text(result, output_path)
    return result


def write_submodule_interval_families_text(
    result: SubmoduleIntervalFamilyComputation,
    path: PathLike,
) -> Path:
    """Write socle-constrained submodule interval families."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# relative_betti_submodule_interval_families",
        "# source: socle_layers_only",
        "# criterion: crit_r_socle_layers",
        f"# r: {result.r}",
        "# grid min: 0 0",
        f"# grid max: {_format_point_plain(result.bounds.max_grade)}",
        f"# sink_antichains: {result.sink_antichain_count}",
        f"# retained_families: {result.retained_family_count}",
        "# note: source_candidates satisfy the top-restriction criterion for possible minimal points.",
    ]

    for index, family in enumerate(result.families, start=1):
        lines.extend(
            [
                "",
                f"family {index}",
                f"snk: {_format_points(family.sinks)}",
                f"source_candidate_ranges: {_format_point_column_ranges(family.source_candidates)}",
            ]
        )

    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def filter_submodule_families_by_injective_rank(
    family_result: SubmoduleIntervalFamilyComputation,
    copresentation: InjectiveCopresentationData,
    *,
    source_mode: str = "single_source",
    output_path: Optional[PathLike] = None,
    retain_intervals: Optional[bool] = None,
) -> RankFilteredSubmoduleIntervalComputation:
    """Expand submodule families and apply the injective rank necessary test.

    ``source_mode="single_source"`` expands one-source intervals only and is the
    safest large-grid default.  ``source_mode="minimal_covers"`` expands source
    antichains that cover the chosen sinks minimally.  ``source_mode="all_antichains"``
    is complete but can be exponentially large.

    If ``output_path`` is supplied, retained intervals are streamed to disk by
    default instead of kept in memory.  Pass ``retain_intervals=True`` to also
    keep them in the returned object.
    """

    if family_result.bounds != copresentation.bounds:
        raise ValueError(
            f"family bounds {family_result.bounds} do not match copresentation bounds {copresentation.bounds}."
        )
    if source_mode not in {"single_source", "minimal_covers", "all_antichains"}:
        raise ValueError(f"Unknown source_mode: {source_mode!r}.")

    if retain_intervals is None:
        retain_intervals = output_path is None

    rank_context = _InjectiveRankContext(copresentation)
    retained: list[RankFilteredSubmoduleInterval] = []
    tested = 0
    retained_count = 0
    output = Path(output_path) if output_path is not None else None
    body_path: Optional[Path] = None
    body_file = None
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        body_path = output.with_name(output.name + ".body.tmp")
        body_file = body_path.open("w", encoding="utf-8")

    try:
        for family_index, family in enumerate(family_result.families, start=1):
            for candidate in _iter_concrete_intervals_from_family(
                family,
                family_result.bounds,
                source_mode=source_mode,
            ):
                tested += 1
                if not _passes_injective_rank_test(candidate, rank_context):
                    continue
                retained_count += 1
                retained_interval = RankFilteredSubmoduleInterval(
                    family_index=family_index,
                    interval=candidate,
                )
                if retain_intervals:
                    retained.append(retained_interval)
                if body_file is not None:
                    body_file.write(
                        "\n".join(
                            _rank_filtered_interval_lines(retained_count, retained_interval)
                        )
                        + "\n"
                    )
    finally:
        if body_file is not None:
            body_file.close()

    result = RankFilteredSubmoduleIntervalComputation(
        bounds=family_result.bounds,
        source_mode=source_mode,
        tested_intervals=tested,
        retained_intervals=tuple(retained),
        retained_interval_count=retained_count,
        output_path=output,
    )
    if output is not None and body_path is not None:
        _write_rank_filtered_submodule_intervals_from_body(result, output, body_path)
    return result


def write_rank_filtered_submodule_intervals_text(
    result: RankFilteredSubmoduleIntervalComputation,
    path: PathLike,
) -> Path:
    """Write concrete intervals retained by the injective rank test."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = _rank_filtered_header_lines(result)

    for index, retained in enumerate(result.retained_intervals, start=1):
        lines.extend(_rank_filtered_interval_lines(index, retained))

    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def _rank_filtered_header_lines(
    result: RankFilteredSubmoduleIntervalComputation,
) -> list[str]:
    return [
        "# relative_betti_rank_filtered_submodule_intervals",
        "# source: submodule_interval_families",
        "# criterion: injective_rank_necessary_test",
        f"# source_mode: {result.source_mode}",
        "# grid min: 0 0",
        f"# grid max: {_format_point_plain(result.bounds.max_grade)}",
        f"# tested_intervals: {result.tested_intervals}",
        f"# retained_intervals: {result.retained_count}",
    ]


def _rank_filtered_interval_lines(
    index: int,
    retained: RankFilteredSubmoduleInterval,
) -> list[str]:
    candidate = retained.interval
    return [
        "",
        f"interval {index}",
        f"family_index: {retained.family_index}",
        f"src: {_format_points(candidate.src)}",
        f"snk: {_format_points(candidate.snk)}",
    ]


def _write_rank_filtered_submodule_intervals_from_body(
    result: RankFilteredSubmoduleIntervalComputation,
    output: Path,
    body_path: Path,
) -> None:
    with output.open("w", encoding="utf-8") as output_file:
        output_file.write("\n".join(_rank_filtered_header_lines(result)) + "\n")
        with body_path.open("r", encoding="utf-8") as body_file:
            for chunk in iter(lambda: body_file.read(1024 * 1024), ""):
                output_file.write(chunk)
    body_path.unlink(missing_ok=True)


def _prepare_conditioned_interval_search(
    bounds: GridBounds,
    support_data: ResolutionSupportData,
    *,
    criterion: str,
    socle_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    socle_filter_r: Optional[int],
    radical_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    radical_filter_r: Optional[int],
    socle_cone_pruning: str = "adaptive",
    adjacent_sink_bridge_pruning: bool = True,
    single_sink_geometry_pruning: bool = True,
    single_sink_radical_pruning: bool = True,
    multi_sink_geometry_pruning: bool = True,
    multi_sink_radical_pruning: bool = True,
    projective_top_to_sink_index: Optional[ProjectiveTopToSinkIndex] = None,
) -> _ConditionedIntervalSearchContext:
    if bounds != support_data.bounds:
        raise ValueError(f"bounds {bounds} do not match support data bounds {support_data.bounds}.")
    if criterion not in {"crt0", "crt1", "crt1_2d"}:
        raise ValueError(f"Unknown criterion: {criterion!r}.")
    normalized_socle_cone_pruning = _normalize_socle_cone_pruning(
        socle_cone_pruning
    )

    normalized_socle_supports, effective_socle_r = _normalize_optional_socle_filter(
        socle_layer_supports,
        socle_filter_r,
    )
    normalized_radical_supports, effective_radical_r = _normalize_optional_radical_filter(
        radical_layer_supports,
        radical_filter_r,
    )
    use_adjacent_criterion = criterion in {"crt1", "crt1_2d"}
    source_dag = _build_source_antichain_dag(
        support_data.top_p0_support,
        support_data.top_p1_support if use_adjacent_criterion else None,
    )
    sink_dag = _build_sink_antichain_dag(
        support_data.soc_q0_support,
        support_data.soc_q1_support if use_adjacent_criterion else None,
    )
    if projective_top_to_sink_index is not None:
        if projective_top_to_sink_index.source_points != source_dag.points:
            raise ValueError(
                "Projective top-to-sink source points do not match the source DAG."
            )
        if projective_top_to_sink_index.sink_points != sink_dag.points:
            raise ValueError(
                "Projective top-to-sink sink points do not match the sink DAG."
            )
    source_predecessors_by_sink = tuple(
        tuple(
            source_index
            for source_index, source in enumerate(source_dag.points)
            if _leq(source, sink)
        )
        for sink in sink_dag.points
    )
    potentially_covered_sinks = frozenset(
        sink_index
        for sink_index, predecessors in enumerate(source_predecessors_by_sink)
        if predecessors
    )
    return _ConditionedIntervalSearchContext(
        bounds=bounds,
        support_data=support_data,
        criterion=criterion,
        source_dag=source_dag,
        sink_dag=sink_dag,
        source_predecessors_by_sink=source_predecessors_by_sink,
        potentially_covered_sinks=potentially_covered_sinks,
        socle_supports=normalized_socle_supports,
        socle_r=effective_socle_r,
        radical_supports=normalized_radical_supports,
        radical_r=effective_radical_r,
        layer_filter_schedule=_build_layer_filter_schedule(
            normalized_socle_supports,
            effective_socle_r,
            normalized_radical_supports,
            effective_radical_r,
        ),
        top_p1_support=frozenset(support_data.top_p1_support),
        soc_q1_support=frozenset(support_data.soc_q1_support),
        socle_cone_pruning=normalized_socle_cone_pruning,
        adjacent_sink_bridge_pruning=bool(adjacent_sink_bridge_pruning),
        single_sink_geometry_pruning=bool(single_sink_geometry_pruning),
        single_sink_radical_pruning=bool(single_sink_radical_pruning),
        multi_sink_geometry_pruning=bool(multi_sink_geometry_pruning),
        multi_sink_radical_pruning=bool(multi_sink_radical_pruning),
        projective_top_to_sink_index=projective_top_to_sink_index,
    )


def _iter_conditioned_sink_antichains(
    context: _ConditionedIntervalSearchContext,
) -> Iterator[tuple[int, ...]]:
    yield from _iter_antichain_index_paths(
        context.sink_dag,
        context.potentially_covered_sinks,
    )


def _passes_single_sink_radical_finalized_strip(
    sources: Sequence[GridPoint],
    x_start: int,
    x_end: int,
    y_end: int,
    module_radical_layer_supports: Mapping[int, AbstractSet[GridPoint]],
    r: int,
) -> bool:
    """Check one finalized strip with a linear sweep over its grid points.

    Source paths have increasing x and decreasing y.  Throughout
    ``[x_start, x_end)`` every parent source has x-coordinate at most the
    current point, while eligibility changes only when the sweep reaches its
    y-coordinate.  Radical depth is the maximum source-to-point distance, so
    it equals ``x + y - min(source_x + source_y)`` over eligible parents.
    """

    if r < 1 or not sources or x_start >= x_end:
        return True
    source_offset = len(sources) - 1
    minimum_source_sum: Optional[int] = None
    for y_coord in range(sources[-1][1], y_end + 1):
        while source_offset >= 0 and sources[source_offset][1] <= y_coord:
            source_x, source_y = sources[source_offset]
            source_sum = source_x + source_y
            minimum_source_sum = (
                source_sum
                if minimum_source_sum is None
                else min(minimum_source_sum, source_sum)
            )
            source_offset -= 1
        if minimum_source_sum is None:
            continue
        for x_coord in range(x_start, x_end):
            depth = x_coord + y_coord - minimum_source_sum
            if depth >= r:
                break
            if (x_coord, y_coord) not in module_radical_layer_supports.get(
                depth + 1,
                _EMPTY_GRID_POINTS,
            ):
                return False
    return True


def _single_sink_radical_transition_guard(
    context: _ConditionedIntervalSearchContext,
    search: _ConditionedSourceSearch,
) -> Optional[Callable[[tuple[int, ...], int], bool]]:
    """Return an exact guard for radical-invalid finalized source strips.

    Appending a source with x-coordinate ``b`` permanently finalizes the
    preceding strip ending at ``b - 1``.  No later source can lie below a point
    in that strip, so a radical-layer failure there can never be repaired by a
    descendant path.  The terminal strip is deliberately left to the normal
    candidate filter because a later source can change its radical depths.
    """

    if (
        not context.single_sink_radical_pruning
        or len(search.sinks) != 1
        or context.radical_supports is None
        or context.radical_r is None
        or context.radical_r < 1
    ):
        return None

    sink = search.sinks[0]
    width = context.bounds.max_grade[0] + 1
    grid_point_count = width * (context.bounds.max_grade[1] + 1)
    if all(
        len(context.radical_supports.get(layer, _EMPTY_GRID_POINTS))
        >= grid_point_count
        for layer in range(1, context.radical_r + 1)
    ):
        return None

    points = context.source_dag.points

    def transition_accepts(
        parent_path: tuple[int, ...],
        child_index: int,
    ) -> bool:
        if not parent_path:
            return True
        parent_sources = tuple(points[index] for index in parent_path)
        last_source = parent_sources[-1]
        child_source = points[child_index]
        x_start = last_source[0]
        x_end = child_source[0]
        if not (
            x_start < x_end
            and last_source[1] > child_source[1]
            and x_end <= sink[0]
        ):
            return False

        accepted = _passes_single_sink_radical_finalized_strip(
            parent_sources,
            x_start,
            x_end,
            sink[1],
            context.radical_supports,
            context.radical_r,
        )
        return accepted

    return transition_accepts


def _fixed_sink_upper_envelope(
    search: _ConditionedSourceSearch,
    width: int,
) -> tuple[Optional[int], ...]:
    """Return the fixed upper staircase determined by a sink antichain."""

    upper_by_x: list[Optional[int]] = [None] * width
    sink_offset = 0
    for x_coord in range(width):
        while (
            sink_offset < len(search.sinks)
            and search.sinks[sink_offset][0] < x_coord
        ):
            sink_offset += 1
        if sink_offset < len(search.sinks):
            upper_by_x[x_coord] = search.sink_upper_suffix[sink_offset]
    return tuple(upper_by_x)


def _passes_multi_sink_radical_finalized_strip(
    sources: Sequence[GridPoint],
    x_start: int,
    x_end: int,
    upper_by_x: Sequence[Optional[int]],
    module_radical_layer_supports: Mapping[int, AbstractSet[GridPoint]],
    r: int,
) -> bool:
    """Check one finalized strip below a fixed sink staircase exactly.

    When a child source has x-coordinate ``x_end``, later sources all have
    x-coordinate at least ``x_end``.  They therefore cannot be below any point
    in ``[x_start, x_end)``, so neither membership in the interval nor radical
    depth on this strip can change below a descendant path.  For an eligible
    parent source ``a``, the distance is ``x + y - (a_x + a_y)``; taking the
    maximum distance is consequently the same as taking the minimum eligible
    source-coordinate sum.
    """

    if r < 1 or not sources or x_start >= x_end:
        return True
    if x_start < 0 or x_end > len(upper_by_x):
        return False

    strip_upper = upper_by_x[x_start]
    if strip_upper is None or strip_upper < sources[-1][1]:
        return True

    source_offset = len(sources) - 1
    minimum_source_sum: Optional[int] = None
    for y_coord in range(sources[-1][1], strip_upper + 1):
        while source_offset >= 0 and sources[source_offset][1] <= y_coord:
            source_x, source_y = sources[source_offset]
            source_sum = source_x + source_y
            minimum_source_sum = (
                source_sum
                if minimum_source_sum is None
                else min(minimum_source_sum, source_sum)
            )
            source_offset -= 1
        if minimum_source_sum is None:
            continue
        # At x_start this is the smallest depth in the remaining strip.
        # As y grows, the eligible minimum source sum can only decrease, so
        # once this depth reaches r no later point has a checked layer < r.
        if x_start + y_coord - minimum_source_sum >= r:
            break
        for x_coord in range(x_start, x_end):
            upper_y = upper_by_x[x_coord]
            # The sink upper envelope is nonincreasing in x.
            if upper_y is None or y_coord > upper_y:
                break
            depth = x_coord + y_coord - minimum_source_sum
            if depth >= r:
                break
            if (x_coord, y_coord) not in module_radical_layer_supports.get(
                depth + 1,
                _EMPTY_GRID_POINTS,
            ):
                return False
    return True


def _multi_sink_radical_transition_guard(
    context: _ConditionedIntervalSearchContext,
    search: _ConditionedSourceSearch,
) -> Optional[Callable[[tuple[int, ...], int], bool]]:
    """Return an exact radical guard for finalized multi-sink strips."""

    if (
        not context.multi_sink_radical_pruning
        or len(search.sinks) < 2
        or context.radical_supports is None
        or context.radical_r is None
        or context.radical_r < 1
    ):
        return None

    width = context.bounds.max_grade[0] + 1
    grid_point_count = width * (context.bounds.max_grade[1] + 1)
    if all(
        len(context.radical_supports.get(layer, _EMPTY_GRID_POINTS))
        >= grid_point_count
        for layer in range(1, context.radical_r + 1)
    ):
        return None

    points = context.source_dag.points
    upper_by_x = _fixed_sink_upper_envelope(search, width)

    def transition_accepts(
        parent_path: tuple[int, ...],
        child_index: int,
    ) -> bool:
        if not parent_path:
            return True
        parent_sources = tuple(points[index] for index in parent_path)
        last_source = parent_sources[-1]
        child_source = points[child_index]
        x_start = last_source[0]
        x_end = child_source[0]
        if not (
            x_start < x_end
            and last_source[1] > child_source[1]
            and x_end <= width
        ):
            return False
        return _passes_multi_sink_radical_finalized_strip(
            parent_sources,
            x_start,
            x_end,
            upper_by_x,
            context.radical_supports,
            context.radical_r,
        )

    return transition_accepts


def _multi_sink_fixed_proper_sources_pass(
    context: _ConditionedIntervalSearchContext,
    search: _ConditionedSourceSearch,
) -> bool:
    """Check proper sources at the fixed internal sink-staircase drops."""

    return all(
        (left_sink[0] + 1, right_sink[1] + 1) in context.top_p1_support
        for left_sink, right_sink in zip(search.sinks, search.sinks[1:])
    )


def _multi_sink_geometry_start_allowed(
    context: _ConditionedIntervalSearchContext,
    search: _ConditionedSourceSearch,
    source: GridPoint,
) -> bool:
    """Check the two proper extrema fixed by the first source."""

    source_x, _source_y = source
    first_sink = search.sinks[0]
    _max_x, max_y = context.bounds.max_grade
    return (
        _multi_sink_fixed_proper_sources_pass(context, search)
        and (
            first_sink[1] >= max_y
            or (source_x, first_sink[1] + 1) in context.top_p1_support
        )
        and (
            source_x <= 0
            or (source_x - 1, first_sink[1]) in context.soc_q1_support
        )
    )


def _multi_sink_geometry_terminal_allowed(
    context: _ConditionedIntervalSearchContext,
    search: _ConditionedSourceSearch,
    source: GridPoint,
) -> bool:
    """Check terminal proper extrema without pruning source descendants."""

    last_sink = search.sinks[-1]
    max_x, _max_y = context.bounds.max_grade
    return (
        (
            last_sink[0] >= max_x
            or (last_sink[0] + 1, source[1]) in context.top_p1_support
        )
        and (
            source[1] <= 0
            or (last_sink[0], source[1] - 1) in context.soc_q1_support
        )
    )


def _multi_sink_geometry_edge_allowed(
    context: _ConditionedIntervalSearchContext,
    upper_by_x: Sequence[Optional[int]],
    left_source: GridPoint,
    right_source: GridPoint,
) -> bool:
    """Check the connected strip and proper sink finalized by one edge."""

    finalized_x = right_source[0] - 1
    if finalized_x < 0 or finalized_x >= len(upper_by_x):
        return False
    upper_y = upper_by_x[finalized_x]
    return (
        upper_y is not None
        and left_source[1] <= upper_y
        and (
            left_source[1] <= 0
            or (finalized_x, left_source[1] - 1) in context.soc_q1_support
        )
    )


def _multi_sink_geometry_transition_guard(
    context: _ConditionedIntervalSearchContext,
    search: _ConditionedSourceSearch,
) -> Optional[Callable[[tuple[int, ...], int], bool]]:
    """Move immutable multi-sink CRT1 geometry failures into source DFS.

    For every canonical connected 2D interval, its proper sinks decompose into
    a left boundary, one point ``(right_x - 1, left_y - 1)`` for each adjacent
    source pair, and a terminal right boundary.  Appending the right source
    permanently finalizes the middle point and all columns to its left.  The
    terminal boundary is intentionally checked only when that path is yielded,
    because a later source replaces it.
    """

    if (
        not context.multi_sink_geometry_pruning
        or context.criterion not in {"crt1", "crt1_2d"}
        or len(search.sinks) < 2
    ):
        return None

    points = context.source_dag.points
    width = context.bounds.max_grade[0] + 1
    upper_by_x = _fixed_sink_upper_envelope(search, width)
    start_allowed = tuple(
        _multi_sink_geometry_start_allowed(context, search, source)
        for source in points
    )
    terminal_allowed = tuple(
        _multi_sink_geometry_terminal_allowed(context, search, source)
        for source in points
    )
    can_reach_valid_terminal = [False] * len(points)
    for source_index in range(len(points) - 1, -1, -1):
        if source_index not in search.active_source_indices:
            continue
        source = points[source_index]
        can_reach_valid_terminal[source_index] = (
            terminal_allowed[source_index]
            or any(
                can_reach_valid_terminal[next_index]
                and _multi_sink_geometry_edge_allowed(
                    context,
                    upper_by_x,
                    source,
                    points[next_index],
                )
                for next_index in search.active_successors[source_index]
            )
        )

    def transition_accepts(
        parent_path: tuple[int, ...],
        child_index: int,
    ) -> bool:
        if not parent_path:
            return True
        if not start_allowed[parent_path[0]]:
            return False
        left_source = points[parent_path[-1]]
        right_source = points[child_index]
        if not can_reach_valid_terminal[child_index]:
            return False
        return _multi_sink_geometry_edge_allowed(
            context,
            upper_by_x,
            left_source,
            right_source,
        )

    return transition_accepts


def _multi_sink_geometry_yield_allowed(
    context: _ConditionedIntervalSearchContext,
    search: _ConditionedSourceSearch,
    sources: Sequence[GridPoint],
) -> bool:
    """Reject only the current yield for a replaceable terminal boundary."""

    if (
        not context.multi_sink_geometry_pruning
        or context.criterion not in {"crt1", "crt1_2d"}
        or len(search.sinks) < 2
    ):
        return True
    return (
        bool(sources)
        and _multi_sink_geometry_start_allowed(context, search, sources[0])
        and _multi_sink_geometry_terminal_allowed(context, search, sources[-1])
    )


def _combine_transition_guards(
    *guards: Optional[Callable[[tuple[int, ...], int], bool]],
) -> Optional[Callable[[tuple[int, ...], int], bool]]:
    active_guards = tuple(guard for guard in guards if guard is not None)
    if not active_guards:
        return None
    if len(active_guards) == 1:
        return active_guards[0]

    def transition_accepts(parent_path: tuple[int, ...], child_index: int) -> bool:
        return all(guard(parent_path, child_index) for guard in active_guards)

    return transition_accepts


def _iter_intervals_for_sink_antichain(
    context: _ConditionedIntervalSearchContext,
    sink_indices: tuple[int, ...],
    *,
    source_start_indices: Optional[Iterable[int]] = None,
    source_prefix_components: Optional[Sequence[_SourcePrefixComponent]] = None,
    active_source_indices_override: Optional[Iterable[int]] = None,
    socle_filter_prevalidated: bool = False,
    max_antichains: Optional[int],
    max_candidates: Optional[int],
    stats: CandidateGenerationStats,
    progress_callback: Optional[Callable[[CandidateGenerationStats], None]] = None,
    progress_every: int = 100000,
) -> Iterator[IntervalCandidate]:
    if source_start_indices is not None and source_prefix_components is not None:
        raise ValueError("Specify source_start_indices or source_prefix_components, not both.")
    search = _prepare_conditioned_source_search(
        context,
        sink_indices,
        active_source_indices_override=active_source_indices_override,
        socle_filter_prevalidated=socle_filter_prevalidated,
    )
    if search is None:
        return
    sinks = search.sinks
    selected_start_indices: Optional[tuple[int, ...]] = search.start_indices
    if source_start_indices is not None:
        requested_starts = frozenset(int(index) for index in source_start_indices)
        selected_start_indices = tuple(
            index for index in search.start_indices if index in requested_starts
        )
        if not selected_start_indices:
            return
    transition_accepts = _combine_transition_guards(
        _multi_sink_geometry_transition_guard(context, search),
        _single_sink_radical_transition_guard(context, search),
        _multi_sink_radical_transition_guard(context, search),
    )

    source_antichains_for_sinks = 0
    for source_indices, coverage in _iter_antichain_paths_with_coverage(
        context.source_dag,
        search.active_source_indices,
        search.source_coverage,
        search.full_requirement_mask,
        start_indices=(
            None
            if source_prefix_components is not None
            else selected_start_indices
        ),
        prefix_components=source_prefix_components,
        active_successors=search.active_successors,
        reachable_coverage=search.reachable_coverage,
        completion_indices=search.completion_indices,
        transition_accepts=transition_accepts,
    ):
        source_antichains_for_sinks += 1
        stats.conditioned_source_antichains_visited += 1
        if (
            progress_callback is not None
            and stats.conditioned_source_antichains_visited % progress_every == 0
        ):
            progress_callback(stats)
        if max_antichains is not None and source_antichains_for_sinks > max_antichains:
            raise CandidateGenerationLimitError(
                "Conditioned source antichain generation exceeded "
                f"max_antichains={max_antichains} for sinks={_format_points(sinks)}."
            )
        if coverage != search.full_requirement_mask:
            continue

        sources = tuple(context.source_dag.points[index] for index in source_indices)
        stats.generated_count += 1
        if max_candidates is not None and stats.generated_count > max_candidates:
            raise CandidateGenerationLimitError(
                f"Candidate generation exceeded max_candidates={max_candidates}."
            )

        if not _multi_sink_geometry_yield_allowed(context, search, sources):
            stats.geometry_rejected_count += 1
            continue

        geometry = _conditioned_candidate_geometry_if_passes(
            sources,
            search,
            context,
        )
        if geometry is None:
            stats.geometry_rejected_count += 1
            continue
        summary = geometry.summary

        filter_column_ranges: Sequence[Optional[tuple[int, int]]] = summary.compact_ranges()
        filter_failure = _first_failed_layer_filter_from_ranges(
            sources,
            sinks,
            filter_column_ranges,
            context.socle_supports,
            context.socle_r,
            context.radical_supports,
            context.radical_r,
            filter_schedule=context.layer_filter_schedule,
        )
        if filter_failure is not None:
            if filter_failure == "socle":
                stats.socle_layer_rejected_count += 1
            else:
                stats.radical_layer_rejected_count += 1
            continue

        stats.retained_count += 1
        yield IntervalCandidate(
            interval=Interval(sources, sinks),
            src=sources,
            snk=sinks,
            src_1_circ=geometry.source_corners,
            src_uuset=geometry.proper_sources,
            snk_1_circ=geometry.sink_corners,
            snk_ddset=geometry.proper_sinks,
            column_ranges=filter_column_ranges,
            points=None,
        )


def _prepare_conditioned_source_search(
    context: _ConditionedIntervalSearchContext,
    sink_indices: tuple[int, ...],
    *,
    active_source_indices_override: Optional[Iterable[int]] = None,
    socle_filter_prevalidated: bool = False,
) -> Optional[_ConditionedSourceSearch]:
    sinks = tuple(context.sink_dag.points[index] for index in sink_indices)
    full_sink_mask = (1 << len(sinks)) - 1
    sink_end_breakpoints = tuple(
        sorted(
            {
                sink_x + 1
                for sink_x, _sink_y in sinks
                if sink_x + 1 <= context.bounds.max_grade[0] + 1
            }
        )
    )
    sink_upper_suffix_list = [0] * len(sinks)
    suffix_max: Optional[int] = None
    for sink_offset in range(len(sinks) - 1, -1, -1):
        sink_y = sinks[sink_offset][1]
        suffix_max = sink_y if suffix_max is None else max(suffix_max, sink_y)
        sink_upper_suffix_list[sink_offset] = suffix_max
    raw_source_coverage: dict[int, int] = {}
    for sink_offset, sink_index in enumerate(sink_indices):
        sink_bit = 1 << sink_offset
        for source_index in context.source_predecessors_by_sink[sink_index]:
            raw_source_coverage[source_index] = raw_source_coverage.get(source_index, 0) | sink_bit

    compatible_source_mask = (
        (1 << len(context.source_dag.points)) - 1
        if context.projective_top_to_sink_index is None
        else context.projective_top_to_sink_index.compatible_mask_for_sinks(sink_indices)
    )
    source_coverage = [0] * len(context.source_dag.points)
    active_source_indices = set()
    all_coverage = 0
    for source_index, coverage in raw_source_coverage.items():
        if not (compatible_source_mask >> source_index) & 1:
            continue
        source = context.source_dag.points[source_index]
        if not _source_point_passes_socle_filter(
            source,
            sinks,
            context.socle_supports,
            context.socle_r,
        ):
            continue
        active_source_indices.add(source_index)
        source_coverage[source_index] = coverage
        all_coverage |= coverage

    if all_coverage != full_sink_mask:
        return None

    frozen_active_indices = frozenset(active_source_indices)
    active_successors = tuple(
        tuple(
            next_index
            for next_index in successors
            if next_index in frozen_active_indices
        )
        for successors in context.source_dag.successors
    )
    source_coverage_tuple = tuple(source_coverage)
    reachable_coverage = _reachable_coverage_masks(
        context.source_dag,
        frozen_active_indices,
        source_coverage_tuple,
        active_successors=active_successors,
    )
    start_indices = tuple(
        index
        for index in sorted(frozen_active_indices)
        if reachable_coverage[index] == full_sink_mask
    )
    search = _ConditionedSourceSearch(
        sinks=sinks,
        sink_corners=_adjacent_sink_meets(sinks),
        sink_end_breakpoints=sink_end_breakpoints,
        sink_upper_suffix=tuple(sink_upper_suffix_list),
        full_sink_mask=full_sink_mask,
        full_requirement_mask=full_sink_mask,
        active_source_indices=frozen_active_indices,
        source_coverage=source_coverage_tuple,
        active_successors=active_successors,
        reachable_coverage=reachable_coverage,
        start_indices=start_indices,
        completion_indices=frozen_active_indices,
        socle_cone_active_before=len(frozen_active_indices),
    )
    if active_source_indices_override is not None:
        requested_indices = frozenset(
            int(index) for index in active_source_indices_override
        )
        if not requested_indices.issubset(search.active_source_indices):
            raise ValueError(
                "active_source_indices_override contains a source that is not "
                "active for this sink antichain."
            )
        restricted_search = _restrict_conditioned_source_search(
            context,
            search,
            requested_indices,
            socle_filter_prevalidated=socle_filter_prevalidated,
            socle_cone_pruned=(requested_indices != search.active_source_indices),
            socle_cone_decision="override",
        )
        return _finalize_conditioned_source_search(context, restricted_search)
    adapted_search = _adapt_conditioned_source_search(context, search)
    return _finalize_conditioned_source_search(context, adapted_search)


def _add_adjacent_sink_bridge_requirements(
    context: _ConditionedIntervalSearchContext,
    search: Optional[_ConditionedSourceSearch],
) -> Optional[_ConditionedSourceSearch]:
    """Add the exact connectivity requirements for adjacent sink pairs.

    For adjacent sinks ``s_i`` and ``s_(i+1)``, a canonical 2D interval is
    connected exactly when at least one selected source lies below their meet.
    One extra coverage bit per adjacent pair lets the existing reachability DP
    reject an impossible sink before DFS and prune prefixes that cannot obtain
    a still-missing bridge.
    """

    if (
        search is None
        or not context.adjacent_sink_bridge_pruning
        or len(search.sinks) < 2
    ):
        return search

    sink_count = len(search.sinks)
    full_requirement_mask = (1 << (2 * sink_count - 1)) - 1
    source_requirements = list(search.source_coverage)
    all_requirements = 0
    adjacent_sink_mask = (1 << (sink_count - 1)) - 1
    for source_index in search.active_source_indices:
        sink_coverage = source_requirements[source_index]
        adjacent_pairs = (
            sink_coverage & (sink_coverage >> 1) & adjacent_sink_mask
        )
        requirements = sink_coverage | (adjacent_pairs << sink_count)
        source_requirements[source_index] = requirements
        all_requirements |= requirements

    if all_requirements != full_requirement_mask:
        return None

    source_requirement_tuple = tuple(source_requirements)
    reachable_requirements = _reachable_coverage_masks(
        context.source_dag,
        search.active_source_indices,
        source_requirement_tuple,
        active_successors=search.active_successors,
    )
    start_indices = tuple(
        source_index
        for source_index in sorted(search.active_source_indices)
        if reachable_requirements[source_index] == full_requirement_mask
    )
    if not start_indices:
        return None
    return replace(
        search,
        full_requirement_mask=full_requirement_mask,
        source_coverage=source_requirement_tuple,
        reachable_coverage=reachable_requirements,
        start_indices=start_indices,
    )


def _finalize_conditioned_source_search(
    context: _ConditionedIntervalSearchContext,
    search: Optional[_ConditionedSourceSearch],
) -> Optional[_ConditionedSourceSearch]:
    """Apply exact search-graph constraints after all source restrictions."""

    bridged = _add_adjacent_sink_bridge_requirements(context, search)
    return _add_single_sink_geometry_requirements(context, bridged)


def _single_sink_geometry_start_allowed(
    context: _ConditionedIntervalSearchContext,
    sink: GridPoint,
    source: GridPoint,
) -> bool:
    """Return whether ``source`` may be first for a canonical one-sink CRT1 interval."""

    source_x, _source_y = source
    _sink_x, sink_y = sink
    _max_x, max_y = context.bounds.max_grade
    return (
        (sink_y >= max_y or (source_x, sink_y + 1) in context.top_p1_support)
        and (source_x <= 0 or (source_x - 1, sink_y) in context.soc_q1_support)
    )


def _single_sink_geometry_edge_allowed(
    context: _ConditionedIntervalSearchContext,
    left_source: GridPoint,
    right_source: GridPoint,
) -> bool:
    """Return whether one source transition has its required proper sink."""

    return (
        right_source[0] - 1,
        left_source[1] - 1,
    ) in context.soc_q1_support


def _single_sink_geometry_terminal_allowed(
    context: _ConditionedIntervalSearchContext,
    sink: GridPoint,
    source: GridPoint,
) -> bool:
    """Return whether ``source`` may be last for a canonical one-sink CRT1 interval."""

    sink_x, _sink_y = sink
    _source_x, source_y = source
    max_x, _max_y = context.bounds.max_grade
    return (
        (sink_x >= max_x or (sink_x + 1, source_y) in context.top_p1_support)
        and (source_y <= 0 or (sink_x, source_y - 1) in context.soc_q1_support)
    )


def _add_single_sink_geometry_requirements(
    context: _ConditionedIntervalSearchContext,
    search: Optional[_ConditionedSourceSearch],
) -> Optional[_ConditionedSourceSearch]:
    """Move every one-sink CRT1 geometry condition into the source-path DAG.

    With one fixed sink, the interval hull is automatically canonical and
    connected.  Its remaining proper-source/proper-sink conditions split
    exactly into a first-source condition, one condition per source edge, and
    a last-source condition.  Invalid last sources remain traversable because
    a later source can still terminate the path validly.
    """

    if (
        search is None
        or not context.single_sink_geometry_pruning
        or context.criterion not in {"crt1", "crt1_2d"}
        or len(search.sinks) != 1
    ):
        return search

    sink = search.sinks[0]
    points = context.source_dag.points
    terminal_indices = frozenset(
        source_index
        for source_index in search.active_source_indices
        if _single_sink_geometry_terminal_allowed(
            context,
            sink,
            points[source_index],
        )
    )
    if not terminal_indices:
        return None

    geometry_successors = tuple(
        tuple(
            next_index
            for next_index in successors
            if _single_sink_geometry_edge_allowed(
                context,
                points[source_index],
                points[next_index],
            )
        )
        if source_index in search.active_source_indices
        else ()
        for source_index, successors in enumerate(search.active_successors)
    )

    can_reach_terminal = [False] * len(points)
    for source_index in range(len(points) - 1, -1, -1):
        if source_index not in search.active_source_indices:
            continue
        can_reach_terminal[source_index] = (
            source_index in terminal_indices
            or any(can_reach_terminal[next_index] for next_index in geometry_successors[source_index])
        )
    pruned_successors = tuple(
        tuple(
            next_index
            for next_index in successors
            if can_reach_terminal[next_index]
        )
        for successors in geometry_successors
    )
    reachable_coverage = _reachable_coverage_masks(
        context.source_dag,
        search.active_source_indices,
        search.source_coverage,
        active_successors=pruned_successors,
    )
    start_indices = tuple(
        source_index
        for source_index in sorted(search.active_source_indices)
        if can_reach_terminal[source_index]
        and reachable_coverage[source_index] == search.full_requirement_mask
        and _single_sink_geometry_start_allowed(
            context,
            sink,
            points[source_index],
        )
    )
    if not start_indices:
        return None
    return replace(
        search,
        active_successors=pruned_successors,
        reachable_coverage=reachable_coverage,
        start_indices=start_indices,
        completion_indices=terminal_indices,
    )


def _adapt_conditioned_source_search(
    context: _ConditionedIntervalSearchContext,
    search: _ConditionedSourceSearch,
) -> Optional[_ConditionedSourceSearch]:
    """Choose an exact per-sink socle-cone strategy deterministically."""

    if context.socle_supports is None or context.socle_r is None:
        return replace(search, socle_cone_decision="no_filter")
    if context.socle_cone_pruning == "off":
        return replace(search, socle_cone_decision="off")

    complete_path_count = 0
    path_count_capped = False
    if context.socle_cone_pruning == "always":
        decision = "always"
    else:
        complete_path_count, path_count_capped = _conditioned_complete_path_count_capped(
            search,
            _SOCLE_CONE_LARGE_COMPLETE_PATHS,
        )
        if complete_path_count <= _SOCLE_CONE_SMALL_COMPLETE_PATHS:
            return replace(
                search,
                socle_cone_decision="small",
                socle_cone_complete_path_count=complete_path_count,
                socle_cone_complete_path_count_capped=path_count_capped,
            )
        if complete_path_count >= _SOCLE_CONE_LARGE_COMPLETE_PATHS:
            decision = "large"
        else:
            scan_bound = _socle_cone_scan_cell_bound(context, search)
            scan_work_bound = scan_bound * len(search.sinks)
            if complete_path_count < (
                _SOCLE_CONE_MINIMUM_WORK_RATIO * max(1, scan_work_bound)
            ):
                return replace(
                    search,
                    socle_cone_decision="direct_cost",
                    socle_cone_complete_path_count=complete_path_count,
                    socle_cone_complete_path_count_capped=False,
                )
            decision = "cost"

    safe_indices, scanned_cells = _socle_cone_safe_source_indices(
        context,
        search,
    )
    search_with_diagnostics = replace(
        search,
        socle_filter_prevalidated=True,
        socle_cone_pruned=(safe_indices != search.active_source_indices),
        socle_cone_decision=decision,
        socle_cone_complete_path_count=complete_path_count,
        socle_cone_complete_path_count_capped=path_count_capped,
        socle_cone_scanned_cells=scanned_cells,
    )
    return _restrict_conditioned_source_search(
        context,
        search_with_diagnostics,
        safe_indices,
        socle_filter_prevalidated=True,
        socle_cone_pruned=(safe_indices != search.active_source_indices),
        socle_cone_decision=decision,
    )


def _conditioned_complete_path_count_capped(
    search: _ConditionedSourceSearch,
    cap: int,
) -> tuple[int, bool]:
    """Count coverage-complete DFS paths exactly, saturating just above ``cap``."""

    if cap < 1:
        raise ValueError("cap must be positive.")
    saturation = cap + 1
    count_cache: dict[tuple[int, int], int] = {}

    def child_states(last_index: int, coverage: int) -> tuple[tuple[int, int], ...]:
        children = []
        for next_index in search.active_successors[last_index]:
            if (
                coverage != search.full_requirement_mask
                and coverage | search.reachable_coverage[next_index]
                != search.full_requirement_mask
            ):
                continue
            children.append(
                (next_index, coverage | search.source_coverage[next_index])
            )
        return tuple(children)

    def count_state(initial_state: tuple[int, int]) -> int:
        stack: list[tuple[tuple[int, int], bool]] = [(initial_state, False)]
        while stack:
            state, expanded = stack.pop()
            if state in count_cache:
                continue
            last_index, coverage = state
            children = child_states(last_index, coverage)
            if not expanded:
                stack.append((state, True))
                for child in reversed(children):
                    if child not in count_cache:
                        stack.append((child, False))
                continue

            count = (
                1
                if coverage == search.full_requirement_mask
                and last_index in search.completion_indices
                else 0
            )
            for child in children:
                count += count_cache[child]
                if count >= saturation:
                    count = saturation
                    break
            count_cache[state] = count
        return count_cache[initial_state]

    total = 0
    for start_index in search.start_indices:
        total += count_state(
            (start_index, search.source_coverage[start_index])
        )
        if total >= saturation:
            total = saturation
            break
    return min(total, cap), total > cap


def _socle_cone_scan_cell_bound(
    context: _ConditionedIntervalSearchContext,
    search: _ConditionedSourceSearch,
) -> int:
    """Return a deterministic upper bound for the row-skyline scan."""

    if not search.active_source_indices:
        return 0
    active_sources = tuple(
        context.source_dag.points[index]
        for index in search.active_source_indices
    )
    min_x = min(point[0] for point in active_sources)
    min_y = min(point[1] for point in active_sources)
    max_y = max(point[1] for point in search.sinks)
    cell_count = 0
    for y_coord in range(min_y, max_y + 1):
        row_max_x = max(
            (
                sink_x
                for sink_x, sink_y in search.sinks
                if sink_y >= y_coord
            ),
            default=min_x - 1,
        )
        if row_max_x >= min_x:
            cell_count += row_max_x - min_x + 1
    return cell_count


def _socle_cone_safe_source_indices(
    context: _ConditionedIntervalSearchContext,
    search: _ConditionedSourceSearch,
) -> tuple[frozenset[int], int]:
    """Build the exact bad-point skyline and retain sources northeast of it."""

    socle_supports = context.socle_supports
    socle_r = context.socle_r
    if socle_supports is None or socle_r is None:
        return search.active_source_indices, 0
    if not search.active_source_indices:
        return frozenset(), 0

    active_sources = tuple(
        context.source_dag.points[index]
        for index in search.active_source_indices
    )
    min_x = min(point[0] for point in active_sources)
    min_y = min(point[1] for point in active_sources)
    max_y = max(point[1] for point in search.sinks)
    skyline_by_y: dict[int, int] = {}
    suffix_rightmost_bad = -1
    scanned_cells = 0

    for y_coord in range(max_y, min_y - 1, -1):
        row_max_x = max(
            (
                sink_x
                for sink_x, sink_y in search.sinks
                if sink_y >= y_coord
            ),
            default=min_x - 1,
        )
        rightmost_bad = -1
        for x_coord in range(row_max_x, min_x - 1, -1):
            scanned_cells += 1
            point = (x_coord, y_coord)
            height = _height_from_sinks_fast(point, search.sinks)
            if height < 0:
                continue
            if height >= socle_r:
                break
            if point not in socle_supports.get(height + 1, _EMPTY_GRID_POINTS):
                rightmost_bad = x_coord
                break
        suffix_rightmost_bad = max(suffix_rightmost_bad, rightmost_bad)
        skyline_by_y[y_coord] = suffix_rightmost_bad

    safe_indices = frozenset(
        source_index
        for source_index in search.active_source_indices
        if context.source_dag.points[source_index][0]
        > skyline_by_y[context.source_dag.points[source_index][1]]
    )
    return safe_indices, scanned_cells


def _restrict_conditioned_source_search(
    context: _ConditionedIntervalSearchContext,
    search: _ConditionedSourceSearch,
    active_source_indices: frozenset[int],
    *,
    socle_filter_prevalidated: bool,
    socle_cone_pruned: bool,
    socle_cone_decision: str,
) -> Optional[_ConditionedSourceSearch]:
    """Rebuild the active DAG after exact source removal or worker override."""

    all_coverage = 0
    for source_index in active_source_indices:
        all_coverage |= search.source_coverage[source_index]
    if all_coverage != search.full_requirement_mask:
        return None

    active_successors = tuple(
        (
            tuple(
                next_index
                for next_index in successors
                if next_index in active_source_indices
            )
            if source_index in active_source_indices
            else ()
        )
        for source_index, successors in enumerate(context.source_dag.successors)
    )
    reachable_coverage = _reachable_coverage_masks(
        context.source_dag,
        active_source_indices,
        search.source_coverage,
        active_successors=active_successors,
    )
    start_indices = tuple(
        source_index
        for source_index in sorted(active_source_indices)
        if reachable_coverage[source_index] == search.full_requirement_mask
    )
    if not start_indices:
        return None
    return replace(
        search,
        active_source_indices=active_source_indices,
        active_successors=active_successors,
        reachable_coverage=reachable_coverage,
        start_indices=start_indices,
        completion_indices=search.completion_indices.intersection(active_source_indices),
        socle_filter_prevalidated=socle_filter_prevalidated,
        socle_cone_pruned=socle_cone_pruned,
        socle_cone_decision=socle_cone_decision,
    )


def _conditioned_source_start_indices(
    context: _ConditionedIntervalSearchContext,
    sink_indices: tuple[int, ...],
) -> tuple[int, ...]:
    """Return the exact, ordered first-source prefixes for one sink antichain."""

    search = _prepare_conditioned_source_search(context, sink_indices)
    return () if search is None else search.start_indices


def _conditioned_source_prefix_groups(
    context: _ConditionedIntervalSearchContext,
    sink_indices: tuple[int, ...],
    requested_task_count: int,
    *,
    prepared_search: Optional[_ConditionedSourceSearch] = None,
) -> tuple[tuple[_SourcePrefixComponent, ...], ...]:
    """Partition one source DFS forest into ordered, workload-aware tasks."""

    if requested_task_count < 1:
        raise ValueError("requested_task_count must be positive.")
    search = (
        prepared_search
        if prepared_search is not None
        else _prepare_conditioned_source_search(context, sink_indices)
    )
    if search is None or not search.start_indices:
        return ((),)

    count_cap = (1 << 63) - 1
    count_cache: dict[tuple[int, int], int] = {}

    def children(last_index: int, coverage: int) -> tuple[tuple[int, int], ...]:
        descendants = []
        for next_index in search.active_successors[last_index]:
            if (
                coverage != search.full_requirement_mask
                and coverage | search.reachable_coverage[next_index] != search.full_requirement_mask
            ):
                continue
            descendants.append(
                (next_index, coverage | search.source_coverage[next_index])
            )
        return tuple(descendants)

    def subtree_count(last_index: int, coverage: int) -> int:
        key = (last_index, coverage)
        cached = count_cache.get(key)
        if cached is not None:
            return cached
        count = 1
        for next_index, next_coverage in children(last_index, coverage):
            count = min(count_cap, count + subtree_count(next_index, next_coverage))
        count_cache[key] = count
        return count

    components = [
        _SourcePrefixComponent((start_index,))
        for start_index in search.start_indices
    ]

    def component_coverage(component: _SourcePrefixComponent) -> int:
        coverage = 0
        for point_index in component.indices:
            coverage |= search.source_coverage[point_index]
        return coverage

    def component_weight(component: _SourcePrefixComponent) -> int:
        if not component.include_descendants:
            return 1
        coverage = component_coverage(component)
        return subtree_count(component.indices[-1], coverage)

    total_weight = min(
        count_cap,
        sum(component_weight(component) for component in components),
    )
    target_weight = max(1, (total_weight + requested_task_count - 1) // requested_task_count)
    split_limit = max(requested_task_count * 4, requested_task_count)
    split_count = 0
    while split_count < split_limit:
        weighted = [
            (component_weight(component), component_index)
            for component_index, component in enumerate(components)
            if component.include_descendants
        ]
        if not weighted:
            break
        largest_weight, largest_index = max(weighted, key=lambda item: (item[0], -item[1]))
        if len(components) >= requested_task_count and largest_weight <= target_weight:
            break
        component = components[largest_index]
        coverage = component_coverage(component)
        descendants = children(component.indices[-1], coverage)
        if not descendants:
            components[largest_index] = _SourcePrefixComponent(
                component.indices,
                include_descendants=False,
            )
            continue
        replacement = [_SourcePrefixComponent(component.indices, include_descendants=False)]
        replacement.extend(
            _SourcePrefixComponent(component.indices + (next_index,))
            for next_index, _next_coverage in descendants
        )
        components[largest_index : largest_index + 1] = replacement
        split_count += 1

    weights = tuple(component_weight(component) for component in components)
    return _partition_weighted_source_prefix_components(
        tuple(components),
        weights,
        requested_task_count,
    )


def _partition_weighted_source_prefix_components(
    components: tuple[_SourcePrefixComponent, ...],
    weights: tuple[int, ...],
    requested_task_count: int,
) -> tuple[tuple[_SourcePrefixComponent, ...], ...]:
    if len(components) != len(weights):
        raise ValueError("Source-prefix components and weights have different lengths.")
    if not components:
        return ((),)

    group_count = min(requested_task_count, len(components))
    groups: list[tuple[_SourcePrefixComponent, ...]] = []
    current: list[_SourcePrefixComponent] = []
    current_weight = 0
    remaining_weight = sum(weights)
    remaining_groups = group_count
    for component_index, (component, weight) in enumerate(zip(components, weights)):
        components_left = len(components) - component_index
        if current and len(groups) < group_count - 1:
            target = max(1, (remaining_weight + remaining_groups - 1) // remaining_groups)
            close_for_balance = (
                current_weight >= target
                or (
                    current_weight + weight > target
                    and abs(current_weight - target)
                    <= abs(current_weight + weight - target)
                )
            )
            close_to_preserve_nonempty_groups = components_left == remaining_groups - 1
            if close_for_balance or close_to_preserve_nonempty_groups:
                groups.append(tuple(current))
                remaining_weight -= current_weight
                remaining_groups -= 1
                current = []
                current_weight = 0
        current.append(component)
        current_weight += weight
    if current:
        groups.append(tuple(current))
    return tuple(groups)


_SINGLE_SINK_SURVIVOR_CACHE_MISSING = object()
_SingleSinkRadicalProfile = tuple[int, ...]


class _SingleSinkSurvivorCounter:
    """Count retained one-sink suffixes from an exact radical-envelope state.

    A state stores the newest source followed by the older record minima of
    ``source_x + source_y``.  Its thresholds are the corresponding source
    y-coordinates.  This is a canonical run-length encoding of the function

    ``mu(y) = min(source_x + source_y for source_y <= y)``.

    Geometry is already encoded by ``search.active_successors`` and
    ``search.completion_indices``.  Socle support must either be absent or
    exactly prevalidated before this counter is constructed.  The counter is
    used only for physical-task weights; normal enumeration still visits all
    accepted zero-survivor branches and therefore preserves every statistic.
    """

    def __init__(
        self,
        context: _ConditionedIntervalSearchContext,
        search: _ConditionedSourceSearch,
        memo_entry_limit: int,
    ) -> None:
        self.context = context
        self.search = search
        self.points = context.source_dag.points
        self.source_sums = tuple(
            x_coord + y_coord for x_coord, y_coord in self.points
        )
        self.sink = search.sinks[0]
        self.radical_supports = context.radical_supports
        self.radical_r = context.radical_r
        self.memo_entry_limit = memo_entry_limit
        self._known_states: set[_SingleSinkRadicalProfile] = set()
        self._count_cache: dict[_SingleSinkRadicalProfile, int] = {}
        self._transition_cache: dict[
            tuple[_SingleSinkRadicalProfile, int],
            Optional[_SingleSinkRadicalProfile],
        ] = {}
        self._terminal_cache: dict[_SingleSinkRadicalProfile, bool] = {}

    @property
    def memo_entry_count(self) -> int:
        return (
            len(self._known_states)
            + len(self._count_cache)
            + len(self._transition_cache)
            + len(self._terminal_cache)
        )

    def _reserve_memo_entry(self) -> None:
        if self.memo_entry_count >= self.memo_entry_limit:
            raise _SingleSinkSurvivorMemoLimitExceeded(
                "Single-sink survivor memo limit was exceeded."
            )

    def _register_state(
        self,
        state: _SingleSinkRadicalProfile,
    ) -> _SingleSinkRadicalProfile:
        if state not in self._known_states:
            self._reserve_memo_entry()
            self._known_states.add(state)
        return state

    def _cache_transition(
        self,
        key: tuple[_SingleSinkRadicalProfile, int],
        value: Optional[_SingleSinkRadicalProfile],
    ) -> Optional[_SingleSinkRadicalProfile]:
        self._reserve_memo_entry()
        self._transition_cache[key] = value
        return value

    def _first_state(self, source_index: int) -> _SingleSinkRadicalProfile:
        return self._register_state((source_index,))

    def _extend_state(
        self,
        state: _SingleSinkRadicalProfile,
        child_index: int,
    ) -> _SingleSinkRadicalProfile:
        if self.radical_supports is None or self.radical_r is None:
            return self._register_state((child_index,))
        child_sum = self.source_sums[child_index]
        offset = 0
        while (
            offset < len(state)
            and self.source_sums[state[offset]] >= child_sum
        ):
            offset += 1
        return self._register_state((child_index,) + state[offset:])

    def _strip_passes(
        self,
        state: _SingleSinkRadicalProfile,
        x_start: int,
        x_end: int,
    ) -> bool:
        radical_supports = self.radical_supports
        radical_r = self.radical_r
        if (
            radical_supports is None
            or radical_r is None
            or radical_r < 1
            or x_start >= x_end
        ):
            return True

        record_offset = 0
        minimum_source_sum: Optional[int] = None
        start_y = self.points[state[0]][1]
        for y_coord in range(start_y, self.sink[1] + 1):
            while (
                record_offset < len(state)
                and self.points[state[record_offset]][1] <= y_coord
            ):
                minimum_source_sum = self.source_sums[state[record_offset]]
                record_offset += 1
            if minimum_source_sum is None:
                continue
            for x_coord in range(x_start, x_end):
                depth = x_coord + y_coord - minimum_source_sum
                if depth >= radical_r:
                    break
                if (x_coord, y_coord) not in radical_supports.get(
                    depth + 1,
                    _EMPTY_GRID_POINTS,
                ):
                    return False
        return True

    def transition(
        self,
        state: _SingleSinkRadicalProfile,
        child_index: int,
    ) -> Optional[_SingleSinkRadicalProfile]:
        key = (state, child_index)
        cached = self._transition_cache.get(
            key,
            _SINGLE_SINK_SURVIVOR_CACHE_MISSING,
        )
        if cached is not _SINGLE_SINK_SURVIVOR_CACHE_MISSING:
            return cached  # type: ignore[return-value]

        last_index = state[0]
        last_source = self.points[last_index]
        child_source = self.points[child_index]
        if not self._strip_passes(
            state,
            last_source[0],
            child_source[0],
        ):
            return self._cache_transition(key, None)
        child_state = self._extend_state(state, child_index)
        return self._cache_transition(key, child_state)

    def terminal_passes(
        self,
        state: _SingleSinkRadicalProfile,
    ) -> bool:
        cached = self._terminal_cache.get(
            state,
            _SINGLE_SINK_SURVIVOR_CACHE_MISSING,
        )
        if cached is not _SINGLE_SINK_SURVIVOR_CACHE_MISSING:
            return bool(cached)
        last_source = self.points[state[0]]
        accepted = self._strip_passes(
            state,
            last_source[0],
            self.sink[0] + 1,
        )
        self._reserve_memo_entry()
        self._terminal_cache[state] = accepted
        return accepted

    def count(self, state: _SingleSinkRadicalProfile) -> int:
        """Return the exact retained suffix count without Python recursion."""

        cached = self._count_cache.get(state)
        if cached is not None:
            return cached

        stack: list[tuple[_SingleSinkRadicalProfile, bool]] = [
            (state, False)
        ]
        while stack:
            current, expanded = stack.pop()
            if current in self._count_cache:
                continue
            last_index = current[0]
            if not expanded:
                stack.append((current, True))
                child_states = []
                for child_index in self.search.active_successors[last_index]:
                    child_state = self.transition(current, child_index)
                    if (
                        child_state is not None
                        and child_state not in self._count_cache
                    ):
                        child_states.append(child_state)
                stack.extend(
                    (child_state, False)
                    for child_state in reversed(child_states)
                )
                continue

            total = int(
                last_index in self.search.completion_indices
                and self.terminal_passes(current)
            )
            for child_index in self.search.active_successors[last_index]:
                child_state = self.transition(current, child_index)
                if child_state is not None:
                    total += self._count_cache[child_state]
            self._reserve_memo_entry()
            self._count_cache[current] = total
        return self._count_cache[state]

    def prefix_state(
        self,
        indices: tuple[int, ...],
    ) -> Optional[_SingleSinkRadicalProfile]:
        if not indices:
            raise ValueError("A source-prefix component cannot be empty.")
        first_index = indices[0]
        if first_index not in self.search.active_source_indices:
            raise ValueError("A source-prefix component contains an inactive point.")
        state = self._first_state(first_index)
        previous_index = first_index
        for child_index in indices[1:]:
            if child_index not in self.search.active_successors[previous_index]:
                raise ValueError("A source-prefix component is not a DAG path.")
            next_state = self.transition(state, child_index)
            if next_state is None:
                return None
            state = next_state
            previous_index = child_index
        return state

    def component_weight(
        self,
        component: _SourcePrefixComponent,
        state: Optional[_SingleSinkRadicalProfile] = None,
    ) -> int:
        if state is None:
            state = self.prefix_state(component.indices)
        if state is None:
            return 0
        if component.include_descendants:
            return self.count(state)
        return int(
            state[0] in self.search.completion_indices
            and self.terminal_passes(state)
        )


@dataclass(frozen=True)
class _WeightedSourcePrefixComponent:
    component: _SourcePrefixComponent
    state: Optional[_SingleSinkRadicalProfile]
    survivor_weight: int


def _prepare_single_sink_survivor_counter(
    context: _ConditionedIntervalSearchContext,
    sink_indices: tuple[int, ...],
    search: _ConditionedSourceSearch,
    memo_entry_limit: int,
) -> Optional[_SingleSinkSurvivorCounter]:
    """Return an exact counter only when every non-radical filter is in the DAG."""

    if len(sink_indices) != 1 or len(search.sinks) != 1:
        return None
    if context.criterion not in {"crt0", "crt1", "crt1_2d"}:
        return None
    if (
        context.criterion in {"crt1", "crt1_2d"}
        and not context.single_sink_geometry_pruning
    ):
        return None
    if (
        context.socle_supports is not None
        and context.socle_r is not None
        and not search.socle_filter_prevalidated
    ):
        return None
    if (
        context.radical_supports is not None
        and context.radical_r is not None
        and not context.single_sink_radical_pruning
    ):
        return None
    if search.full_requirement_mask != 1:
        return None
    if any(
        search.source_coverage[source_index] != 1
        for source_index in search.active_source_indices
    ):
        return None
    return _SingleSinkSurvivorCounter(
        context,
        search,
        memo_entry_limit,
    )


def _split_survivor_weighted_component(
    counter: _SingleSinkSurvivorCounter,
    weighted: _WeightedSourcePrefixComponent,
) -> tuple[_WeightedSourcePrefixComponent, ...]:
    component = weighted.component
    state = weighted.state
    if not component.include_descendants or state is None:
        return (weighted,)

    path = component.indices
    last_index = state[0]
    terminal_component = _SourcePrefixComponent(
        path,
        include_descendants=False,
    )
    replacement = [
        _WeightedSourcePrefixComponent(
            terminal_component,
            state,
            counter.component_weight(terminal_component, state),
        )
    ]
    for child_index in counter.search.active_successors[last_index]:
        child_state = counter.transition(state, child_index)
        if child_state is None:
            # The production radical transition guard skips this entire branch.
            continue
        child_component = _SourcePrefixComponent(path + (child_index,))
        replacement.append(
            _WeightedSourcePrefixComponent(
                child_component,
                child_state,
                counter.count(child_state),
            )
        )
    if sum(item.survivor_weight for item in replacement) != weighted.survivor_weight:
        raise RuntimeError("Single-sink survivor split did not conserve weight.")
    return tuple(replacement)


def _survivor_weighted_frontier(
    counter: _SingleSinkSurvivorCounter,
    components: tuple[_SourcePrefixComponent, ...],
    target_weight: int,
) -> tuple[_WeightedSourcePrefixComponent, ...]:
    frontier = []
    for component in components:
        state = counter.prefix_state(component.indices)
        frontier.append(
            _WeightedSourcePrefixComponent(
                component,
                state,
                counter.component_weight(component, state),
            )
        )

    while True:
        splittable = [
            (item.survivor_weight, item_index)
            for item_index, item in enumerate(frontier)
            if item.component.include_descendants
            and item.state is not None
            and item.survivor_weight > target_weight
        ]
        if not splittable:
            break
        _largest_weight, largest_index = max(
            splittable,
            key=lambda item: (item[0], -item[1]),
        )
        replacement = _split_survivor_weighted_component(
            counter,
            frontier[largest_index],
        )
        if len(replacement) == 1 and replacement[0] == frontier[largest_index]:
            raise RuntimeError("A heavy survivor component could not be split.")
        if len(frontier) - 1 + len(replacement) > counter.memo_entry_limit:
            raise _SingleSinkSurvivorMemoLimitExceeded(
                "Single-sink survivor component limit was exceeded."
            )
        frontier[largest_index : largest_index + 1] = replacement
    return tuple(frontier)


def _contiguous_minimax_source_prefix_partition(
    weighted_components: tuple[_WeightedSourcePrefixComponent, ...],
    requested_task_count: int,
) -> tuple[tuple[_SourcePrefixComponent, ...], ...]:
    """Return an exact ordered partition minimizing its maximum survivor weight."""

    if not weighted_components:
        return ((),)
    if requested_task_count < 1:
        raise ValueError("requested_task_count must be positive.")
    if len(weighted_components) < requested_task_count:
        raise _SingleSinkSurvivorMemoLimitExceeded(
            "Too few exact frontier components for the requested partition."
        )

    weights = tuple(item.survivor_weight for item in weighted_components)

    def groups_needed(limit: int) -> int:
        group_count = 1
        current_weight = 0
        for weight in weights:
            if current_weight and current_weight + weight > limit:
                group_count += 1
                current_weight = 0
            current_weight += weight
        return group_count

    total_weight = sum(weights)
    lower = max(
        max(weights, default=0),
        (total_weight + requested_task_count - 1) // requested_task_count,
    )
    upper = total_weight
    while lower < upper:
        middle = (lower + upper) // 2
        if groups_needed(middle) <= requested_task_count:
            upper = middle
        else:
            lower = middle + 1
    limit = lower

    groups: list[list[_WeightedSourcePrefixComponent]] = []
    current: list[_WeightedSourcePrefixComponent] = []
    current_weight = 0
    for item in weighted_components:
        if current and current_weight + item.survivor_weight > limit:
            groups.append(current)
            current = []
            current_weight = 0
        current.append(item)
        current_weight += item.survivor_weight
    if current:
        groups.append(current)

    while len(groups) < requested_task_count:
        split_index = next(
            (
                group_index
                for group_index, group in enumerate(groups)
                if len(group) > 1
            ),
            None,
        )
        if split_index is None:
            raise _SingleSinkSurvivorMemoLimitExceeded(
                "Could not reconstruct the requested exact partition."
            )
        group = groups[split_index]
        groups[split_index : split_index + 1] = [group[:-1], group[-1:]]

    return tuple(
        tuple(item.component for item in group)
        for group in groups
    )


def _conditioned_single_sink_survivor_refinement_plan(
    context: _ConditionedIntervalSearchContext,
    sink_indices: tuple[int, ...],
    logical_source_prefix_groups: Sequence[
        Optional[Sequence[_SourcePrefixComponent]]
    ],
    refinement_factor: int,
    *,
    prepared_search: Optional[_ConditionedSourceSearch] = None,
    minimum_total_weight: int = 1,
    memo_entry_limit: int = 200000,
) -> Optional[_SingleSinkSurvivorRefinementPlan]:
    """Plan adaptive exact physical groups, or atomically request raw fallback."""

    for value, name in (
        (refinement_factor, "refinement_factor"),
        (minimum_total_weight, "minimum_total_weight"),
        (memo_entry_limit, "memo_entry_limit"),
    ):
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a positive integer.")
        try:
            normalized_value = integer_index(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a positive integer.") from exc
        if normalized_value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    normalized_refinement_factor = integer_index(refinement_factor)
    normalized_minimum_weight = integer_index(minimum_total_weight)
    normalized_memo_limit = integer_index(memo_entry_limit)

    search = (
        prepared_search
        if prepared_search is not None
        else _prepare_conditioned_source_search(context, sink_indices)
    )
    if search is None or not logical_source_prefix_groups:
        return None
    counter = _prepare_single_sink_survivor_counter(
        context,
        sink_indices,
        search,
        normalized_memo_limit,
    )
    if counter is None:
        return None

    normalized_groups = []
    for group in logical_source_prefix_groups:
        if group is None:
            materialized = _conditioned_source_prefix_groups(
                context,
                sink_indices,
                1,
                prepared_search=search,
            )
            if len(materialized) != 1:
                raise RuntimeError("Could not materialize one logical source forest.")
            normalized_groups.append(materialized[0])
        else:
            normalized_groups.append(tuple(group))

    try:
        logical_weights = tuple(
            sum(counter.component_weight(component) for component in group)
            for group in normalized_groups
        )
        total_survivors = sum(logical_weights)
        target_weight = max(
            1,
            (
                total_survivors
                + len(normalized_groups) * normalized_refinement_factor
                - 1
            )
            // (len(normalized_groups) * normalized_refinement_factor),
        )

        groups_by_logical_task = []
        for group, logical_weight in zip(normalized_groups, logical_weights):
            requested_count = max(
                1,
                (logical_weight + target_weight - 1) // target_weight,
            )
            if total_survivors < normalized_minimum_weight or requested_count == 1:
                groups_by_logical_task.append((group,))
                continue
            frontier = _survivor_weighted_frontier(
                counter,
                group,
                target_weight,
            )
            groups_by_logical_task.append(
                _contiguous_minimax_source_prefix_partition(
                    frontier,
                    requested_count,
                )
            )
    except _SingleSinkSurvivorMemoLimitExceeded:
        return None

    return _SingleSinkSurvivorRefinementPlan(
        physical_groups_by_logical_task=tuple(groups_by_logical_task),
        logical_survivor_weights=logical_weights,
        target_survivor_weight=target_weight,
        memo_entry_count=counter.memo_entry_count,
    )


def _refine_conditioned_source_prefix_components(
    context: _ConditionedIntervalSearchContext,
    sink_indices: tuple[int, ...],
    source_prefix_components: Sequence[_SourcePrefixComponent],
    requested_task_count: int,
    *,
    prepared_search: Optional[_ConditionedSourceSearch] = None,
    minimum_total_weight: int = 1,
) -> tuple[tuple[_SourcePrefixComponent, ...], ...]:
    """Split one logical prefix task into an exact ordered subtree partition.

    The returned component groups are contiguous pieces of the original DFS
    traversal.  Running them in order therefore produces exactly the same
    candidates, candidate order, and generation statistics as running
    ``source_prefix_components`` once.  A scheduler may execute the groups in
    parallel, then merge their results in the returned order.

    Refinement is skipped when the estimated total DFS-subtree weight is
    strictly below ``minimum_total_weight``.  A weight equal to the threshold
    remains eligible for splitting.

    Completed logical tasks do not need to be repartitioned: this function is
    intended to refine an individual unfinished logical task without changing
    its external identity or checkpoint key.
    """

    if requested_task_count < 1:
        raise ValueError("requested_task_count must be positive.")
    if isinstance(minimum_total_weight, bool):
        raise ValueError("minimum_total_weight must be a positive integer.")
    try:
        normalized_minimum_total_weight = integer_index(minimum_total_weight)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "minimum_total_weight must be a positive integer."
        ) from exc
    if normalized_minimum_total_weight < 1:
        raise ValueError("minimum_total_weight must be a positive integer.")
    components = list(source_prefix_components)
    if requested_task_count == 1 or not components:
        return (tuple(components),)

    search = (
        prepared_search
        if prepared_search is not None
        else _prepare_conditioned_source_search(context, sink_indices)
    )
    if search is None:
        return (tuple(components),)

    count_cap = (1 << 63) - 1
    count_cache: dict[tuple[int, int], int] = {}

    def component_coverage(component: _SourcePrefixComponent) -> int:
        coverage = 0
        for point_index in component.indices:
            coverage |= search.source_coverage[point_index]
        return coverage

    def children(last_index: int, coverage: int) -> tuple[tuple[int, int], ...]:
        descendants = []
        for next_index in search.active_successors[last_index]:
            if (
                coverage != search.full_requirement_mask
                and coverage | search.reachable_coverage[next_index]
                != search.full_requirement_mask
            ):
                continue
            descendants.append(
                (next_index, coverage | search.source_coverage[next_index])
            )
        return tuple(descendants)

    def subtree_count(last_index: int, coverage: int) -> int:
        key = (last_index, coverage)
        cached = count_cache.get(key)
        if cached is not None:
            return cached
        count = 1
        for next_index, next_coverage in children(last_index, coverage):
            count = min(
                count_cap,
                count + subtree_count(next_index, next_coverage),
            )
        count_cache[key] = count
        return count

    def component_weight(component: _SourcePrefixComponent) -> int:
        if not component.include_descendants:
            return 1
        return subtree_count(
            component.indices[-1],
            component_coverage(component),
        )

    total_weight = min(
        count_cap,
        sum(component_weight(component) for component in components),
    )
    if total_weight < normalized_minimum_total_weight:
        return (tuple(components),)
    target_weight = max(
        1,
        (total_weight + requested_task_count - 1) // requested_task_count,
    )
    split_limit = requested_task_count * 4
    split_count = 0
    while split_count < split_limit:
        weighted = [
            (component_weight(component), component_index)
            for component_index, component in enumerate(components)
            if component.include_descendants
        ]
        if not weighted:
            break
        largest_weight, largest_index = max(
            weighted,
            key=lambda item: (item[0], -item[1]),
        )
        if (
            len(components) >= requested_task_count
            and largest_weight <= target_weight
        ):
            break
        component = components[largest_index]
        coverage = component_coverage(component)
        descendants = children(component.indices[-1], coverage)
        if not descendants:
            components[largest_index] = _SourcePrefixComponent(
                component.indices,
                include_descendants=False,
            )
            continue
        replacement = [
            _SourcePrefixComponent(
                component.indices,
                include_descendants=False,
            )
        ]
        replacement.extend(
            _SourcePrefixComponent(component.indices + (next_index,))
            for next_index, _next_coverage in descendants
        )
        components[largest_index : largest_index + 1] = replacement
        split_count += 1

    weights = tuple(component_weight(component) for component in components)
    return _partition_weighted_source_prefix_components(
        tuple(components),
        weights,
        requested_task_count,
    )


def _conditioned_candidate_geometry_if_passes(
    sources: tuple[GridPoint, ...],
    search: _ConditionedSourceSearch,
    context: _ConditionedIntervalSearchContext,
) -> Optional[_ConditionedCandidateGeometry]:
    """Build one conditioned candidate without repeating its envelope scan."""

    raw_segments = _conditioned_lower_upper_segments(sources, search, context.bounds)
    compact_segments = tuple(
        (
            start,
            end,
            (lower_y, upper_y)
            if lower_y is not None and upper_y is not None and lower_y <= upper_y
            else None,
        )
        for start, end, lower_y, upper_y in raw_segments
    )
    summary = _compact_summary_from_segments(
        compact_segments,
        context.bounds.max_grade[0] + 1,
    )
    if summary is None:
        return None
    if not summary.connected or summary.sources != sources or summary.sinks != search.sinks:
        return None

    proper_sources, proper_sinks = _proper_sources_sinks_from_raw_segments(
        raw_segments,
        context.bounds,
    )
    if context.criterion in {"crt1", "crt1_2d"}:
        # Adjacent joins/meets are already enforced by the conditioned DAGs.
        if any(point not in context.top_p1_support for point in proper_sources):
            return None
        if any(point not in context.soc_q1_support for point in proper_sinks):
            return None

    return _ConditionedCandidateGeometry(
        summary=summary,
        source_corners=_adjacent_source_joins(sources),
        proper_sources=proper_sources,
        sink_corners=search.sink_corners,
        proper_sinks=proper_sinks,
    )


def _conditioned_lower_upper_segments(
    sources: tuple[GridPoint, ...],
    search: _ConditionedSourceSearch,
    bounds: GridBounds,
) -> tuple[tuple[int, int, Optional[int], Optional[int]], ...]:
    """Return the hull envelope using one monotone pass over both antichains."""

    max_x, _max_y = bounds.max_grade
    breakpoints = {0, max_x + 1, *search.sink_end_breakpoints}
    breakpoints.update(source_x for source_x, _source_y in sources)
    ordered_breakpoints = sorted(breakpoints)

    source_offset = 0
    lower_y: Optional[int] = None
    sink_offset = 0
    segments = []
    for start, end in zip(ordered_breakpoints, ordered_breakpoints[1:]):
        if start >= end:
            continue
        while source_offset < len(sources) and sources[source_offset][0] <= start:
            source_y = sources[source_offset][1]
            lower_y = source_y if lower_y is None else min(lower_y, source_y)
            source_offset += 1
        while sink_offset < len(search.sinks) and search.sinks[sink_offset][0] < start:
            sink_offset += 1
        upper_y = (
            search.sink_upper_suffix[sink_offset]
            if sink_offset < len(search.sink_upper_suffix)
            else None
        )
        segments.append((start, end, lower_y, upper_y))
    return tuple(segments)


def _adjacent_source_joins(sources: Sequence[GridPoint]) -> tuple[GridPoint, ...]:
    return tuple(
        (right[0], left[1])
        for left, right in zip(sources, sources[1:])
    )


def _adjacent_sink_meets(sinks: Sequence[GridPoint]) -> tuple[GridPoint, ...]:
    return tuple(
        (left[0], right[1])
        for left, right in zip(sinks, sinks[1:])
    )


def _iter_intervals_from_supports_conditioned(
    bounds: GridBounds,
    support_data: ResolutionSupportData,
    *,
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
    stats: CandidateGenerationStats,
    progress_callback: Optional[Callable[[CandidateGenerationStats], None]],
    progress_every: int,
) -> Iterator[IntervalCandidate]:
    if bounds != support_data.bounds:
        raise ValueError(f"bounds {bounds} do not match support data bounds {support_data.bounds}.")
    if criterion not in {"crt0", "crt1", "crt1_2d"}:
        raise ValueError(f"Unknown criterion: {criterion!r}.")
    if max_antichains is not None and max_antichains < 0:
        raise ValueError("max_antichains must be nonnegative.")
    if max_candidates is not None and max_candidates < 0:
        raise ValueError("max_candidates must be nonnegative.")
    if progress_every < 1:
        raise ValueError("progress_every must be at least 1.")

    context = _prepare_conditioned_interval_search(
        bounds,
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
    for sink_indices in _iter_conditioned_sink_antichains(context):
        stats.sink_antichains_visited += 1
        if progress_callback is not None and stats.sink_antichains_visited % progress_every == 0:
            progress_callback(stats)
        if max_antichains is not None and stats.sink_antichains_visited > max_antichains:
            raise CandidateGenerationLimitError(
                f"Sink antichain generation exceeded max_antichains={max_antichains}."
            )
        yield from _iter_intervals_for_sink_antichain(
            context,
            sink_indices,
            max_antichains=max_antichains,
            max_candidates=max_candidates,
            stats=stats,
            progress_callback=progress_callback,
            progress_every=progress_every,
        )


def _source_point_passes_socle_filter(
    source: GridPoint,
    sinks: Sequence[GridPoint],
    module_socle_layer_supports: Optional[Mapping[int, set[GridPoint]]],
    socle_filter_r: Optional[int],
) -> bool:
    if module_socle_layer_supports is None or socle_filter_r is None:
        return True
    height = _interval_height_from_sinks(source, sinks)
    if height < 0:
        return False
    layer = height + 1
    if layer > socle_filter_r:
        return True
    return source in module_socle_layer_supports.get(layer, set())


def _extrema_criterion_data_if_passes(
    sources: tuple[GridPoint, ...],
    sinks: tuple[GridPoint, ...],
    bounds: GridBounds,
    support_data: ResolutionSupportData,
    criterion: str,
) -> Optional[
    tuple[
        tuple[GridPoint, ...],
        tuple[GridPoint, ...],
        tuple[GridPoint, ...],
        tuple[GridPoint, ...],
    ]
]:
    if not set(sources).issubset(support_data.top_p0_support) or not set(sinks).issubset(
        support_data.soc_q0_support
    ):
        return None

    source_corners = src_1_circ(sources)
    sink_corners = snk_1_circ(sinks)
    proper_sources, proper_sinks = proper_sources_sinks_from_extrema(sources, sinks, bounds)
    if criterion in {"crt1", "crt1_2d"}:
        if not set(source_corners).union(proper_sources).issubset(support_data.top_p1_support):
            return None
        if not set(sink_corners).union(proper_sinks).issubset(support_data.soc_q1_support):
            return None
    return source_corners, proper_sources, sink_corners, proper_sinks


def _build_source_antichain_dag(
    points: Iterable[GridPoint],
    allowed_joins: Optional[Iterable[GridPoint]],
) -> _AntichainDag:
    point_tuple = _normalize_points(points)
    if allowed_joins is None:
        return _build_unrestricted_antichain_dag(point_tuple)

    by_x: dict[int, list[int]] = {}
    by_y: dict[int, list[int]] = {}
    for index, (x_coord, y_coord) in enumerate(point_tuple):
        by_x.setdefault(x_coord, []).append(index)
        by_y.setdefault(y_coord, []).append(index)

    successors = [set() for _ in point_tuple]
    for join_x, join_y in _normalize_points(allowed_joins):
        left_indices = by_y.get(join_y, ())
        right_indices = by_x.get(join_x, ())
        for left_index in left_indices:
            if point_tuple[left_index][0] >= join_x:
                continue
            for right_index in right_indices:
                if point_tuple[right_index][1] < join_y:
                    successors[left_index].add(right_index)
    return _AntichainDag(
        points=point_tuple,
        successors=tuple(tuple(sorted(indices)) for indices in successors),
    )


def _build_sink_antichain_dag(
    points: Iterable[GridPoint],
    allowed_meets: Optional[Iterable[GridPoint]],
) -> _AntichainDag:
    point_tuple = _normalize_points(points)
    if allowed_meets is None:
        return _build_unrestricted_antichain_dag(point_tuple)

    by_x: dict[int, list[int]] = {}
    by_y: dict[int, list[int]] = {}
    for index, (x_coord, y_coord) in enumerate(point_tuple):
        by_x.setdefault(x_coord, []).append(index)
        by_y.setdefault(y_coord, []).append(index)

    successors = [set() for _ in point_tuple]
    for meet_x, meet_y in _normalize_points(allowed_meets):
        left_indices = by_x.get(meet_x, ())
        right_indices = by_y.get(meet_y, ())
        for left_index in left_indices:
            if point_tuple[left_index][1] <= meet_y:
                continue
            for right_index in right_indices:
                if point_tuple[right_index][0] > meet_x:
                    successors[left_index].add(right_index)
    return _AntichainDag(
        points=point_tuple,
        successors=tuple(tuple(sorted(indices)) for indices in successors),
    )


def _build_unrestricted_antichain_dag(points: tuple[GridPoint, ...]) -> _AntichainDag:
    successors = []
    for left_index, left in enumerate(points):
        successors.append(
            tuple(
                right_index
                for right_index in range(left_index + 1, len(points))
                if left[0] < points[right_index][0] and left[1] > points[right_index][1]
            )
        )
    return _AntichainDag(points=points, successors=tuple(successors))


def _iter_antichain_index_paths(
    dag: _AntichainDag,
    active_indices: Optional[frozenset[int]] = None,
) -> Iterator[tuple[int, ...]]:
    active = active_indices if active_indices is not None else frozenset(range(len(dag.points)))
    active_successors = tuple(
        tuple(next_index for next_index in successors if next_index in active)
        for successors in dag.successors
    )
    path: list[int] = []

    def dfs(last_index: int) -> Iterator[tuple[int, ...]]:
        yield tuple(path)
        for next_index in active_successors[last_index]:
            path.append(next_index)
            yield from dfs(next_index)
            path.pop()

    for start_index in sorted(active):
        path.append(start_index)
        yield from dfs(start_index)
        path.pop()


def _iter_antichain_paths_with_coverage(
    dag: _AntichainDag,
    active_indices: frozenset[int],
    coverage_masks: Sequence[int] | Mapping[int, int],
    full_coverage: int,
    *,
    start_indices: Optional[Iterable[int]] = None,
    prefix_components: Optional[Sequence[_SourcePrefixComponent]] = None,
    active_successors: Optional[Sequence[Sequence[int]]] = None,
    reachable_coverage: Optional[Sequence[int]] = None,
    completion_indices: Optional[AbstractSet[int]] = None,
    transition_accepts: Optional[
        Callable[[tuple[int, ...], int], bool]
    ] = None,
) -> Iterator[tuple[tuple[int, ...], int]]:
    if start_indices is not None and prefix_components is not None:
        raise ValueError("Specify start_indices or prefix_components, not both.")
    if active_successors is None:
        active_successors = tuple(
            tuple(next_index for next_index in successors if next_index in active_indices)
            for successors in dag.successors
        )
    if reachable_coverage is None:
        reachable_coverage = _reachable_coverage_masks(
            dag,
            active_indices,
            coverage_masks,
            active_successors=active_successors,
        )

    ordered_start_indices = (
        sorted(active_indices)
        if start_indices is None
        else tuple(int(index) for index in start_indices)
    )

    path: list[int] = []

    def dfs(
        last_index: int,
        coverage: int,
        *,
        include_descendants: bool = True,
    ) -> Iterator[tuple[tuple[int, ...], int]]:
        if completion_indices is None or last_index in completion_indices:
            yield tuple(path), coverage
        if not include_descendants:
            return
        for next_index in active_successors[last_index]:
            if coverage != full_coverage and coverage | reachable_coverage[next_index] != full_coverage:
                continue
            if transition_accepts is not None and not transition_accepts(
                tuple(path),
                next_index,
            ):
                continue
            path.append(next_index)
            yield from dfs(
                next_index,
                coverage | coverage_masks[next_index],
            )
            path.pop()

    if prefix_components is not None:
        for component in prefix_components:
            if not component.indices:
                continue
            coverage = 0
            previous_index: Optional[int] = None
            component_is_valid = True
            path.clear()
            for point_index in component.indices:
                if point_index not in active_indices:
                    raise ValueError("Source-prefix component contains an inactive point.")
                if (
                    previous_index is not None
                    and point_index not in active_successors[previous_index]
                ):
                    raise ValueError("Source-prefix component is not a DAG path.")
                if (
                    previous_index is not None
                    and transition_accepts is not None
                    and not transition_accepts(tuple(path), point_index)
                ):
                    component_is_valid = False
                    break
                coverage |= coverage_masks[point_index]
                previous_index = point_index
                path.append(point_index)
            if not component_is_valid:
                path.clear()
                continue
            yield from dfs(
                component.indices[-1],
                coverage,
                include_descendants=component.include_descendants,
            )
            path.clear()
        return

    for start_index in ordered_start_indices:
        if start_index not in active_indices:
            continue
        if reachable_coverage[start_index] != full_coverage:
            continue
        path.append(start_index)
        yield from dfs(start_index, coverage_masks[start_index])
        path.pop()


def _reachable_coverage_masks(
    dag: _AntichainDag,
    active_indices: frozenset[int],
    coverage_masks: Sequence[int] | Mapping[int, int],
    *,
    active_successors: Optional[Sequence[Sequence[int]]] = None,
) -> tuple[int, ...]:
    if active_successors is None:
        active_successors = tuple(
            tuple(next_index for next_index in successors if next_index in active_indices)
            for successors in dag.successors
        )
    reachable_coverage = [0] * len(dag.points)
    for point_index in range(len(dag.points) - 1, -1, -1):
        if point_index not in active_indices:
            continue
        coverage = coverage_masks[point_index]
        for next_index in active_successors[point_index]:
            coverage |= reachable_coverage[next_index]
        reachable_coverage[point_index] = coverage
    return tuple(reachable_coverage)


def _compact_interval_column_range_summary(
    sources: Sequence[GridPoint],
    sinks: Sequence[GridPoint],
    bounds: GridBounds,
) -> Optional[_CompactColumnRangeSummary]:
    for point in (*sources, *sinks):
        if not bounds.contains(point):
            return None

    max_x, _max_y = bounds.max_grade
    source_by_x = sorted(sources)
    sink_by_x = sorted(sinks)
    breakpoints = {0, max_x + 1}
    breakpoints.update(source[0] for source in source_by_x)
    breakpoints.update(sink[0] + 1 for sink in sink_by_x if sink[0] + 1 <= max_x + 1)
    ordered_breakpoints = sorted(breakpoints)
    segments = []
    for start, end in zip(ordered_breakpoints, ordered_breakpoints[1:]):
        if start >= end:
            continue
        lower_y = _segment_lower_y(start, source_by_x)
        upper_y = _segment_upper_y(start, sink_by_x)
        value = (
            (lower_y, upper_y)
            if lower_y is not None and upper_y is not None and lower_y <= upper_y
            else None
        )
        segments.append((start, end, value))

    return _compact_summary_from_segments(tuple(segments), max_x + 1)


def _compact_summary_from_segments(
    segments: tuple[tuple[int, int, Optional[tuple[int, int]]], ...],
    width: int,
) -> Optional[_CompactColumnRangeSummary]:
    has_nonempty_column = False
    sources = []
    best_lower = None
    sink_candidates = []
    previous_range = None
    connected = True

    for start, end, value in segments:
        if value is None:
            continue
        lower_y, upper_y = value
        has_nonempty_column = True
        if best_lower is None or lower_y < best_lower:
            sources.append((start, lower_y))
            best_lower = lower_y
        sink_candidates.append((end - 1, upper_y))
        if previous_range is not None:
            previous_lower, _previous_upper = previous_range
            if previous_lower > upper_y:
                connected = False
        previous_range = value

    if not has_nonempty_column:
        return None

    sinks = []
    best_upper = None
    for x_coord, upper_y in reversed(sink_candidates):
        if best_upper is None or upper_y > best_upper:
            sinks.append((x_coord, upper_y))
            best_upper = upper_y

    return _CompactColumnRangeSummary(
        segments=segments,
        sources=tuple(sources),
        sinks=tuple(sorted(sinks)),
        connected=connected,
        width=width,
    )


def _enumerate_intervals_from_supports_with_stats(
    bounds: GridBounds,
    support_data: ResolutionSupportData,
    *,
    criterion: str,
    max_antichains: Optional[int],
    max_candidates: Optional[int],
    socle_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]] = None,
    socle_filter_r: Optional[int] = None,
    radical_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]] = None,
    radical_filter_r: Optional[int] = None,
    socle_cone_pruning: str = "adaptive",
    adjacent_sink_bridge_pruning: bool = True,
    single_sink_geometry_pruning: bool = True,
    single_sink_radical_pruning: bool = True,
    multi_sink_geometry_pruning: bool = True,
    multi_sink_radical_pruning: bool = True,
    projective_top_to_sink_index: Optional[ProjectiveTopToSinkIndex] = None,
) -> tuple[list[IntervalCandidate], int]:
    stats = CandidateGenerationStats()
    retained = list(
        iter_intervals_from_supports(
            bounds,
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
            stats=stats,
        )
    )
    retained.sort(key=lambda candidate: (candidate.src, candidate.snk))
    return retained, stats.generated_count


def _candidate_from_extrema(
    src: tuple[GridPoint, ...],
    snk: tuple[GridPoint, ...],
    column_ranges: tuple[Optional[tuple[int, int]], ...],
    bounds: GridBounds,
) -> IntervalCandidate:
    src_uuset, snk_ddset = proper_sources_sinks_from_extrema(src, snk, bounds)
    return IntervalCandidate(
        interval=Interval(src, snk),
        src=src,
        snk=snk,
        src_1_circ=src_1_circ(src),
        src_uuset=src_uuset,
        snk_1_circ=snk_1_circ(snk),
        snk_ddset=snk_ddset,
        column_ranges=column_ranges,
        points=None,
    )


def _candidate_from_extrema_if_passes(
    src: tuple[GridPoint, ...],
    snk: tuple[GridPoint, ...],
    column_ranges: tuple[Optional[tuple[int, int]], ...],
    bounds: GridBounds,
    support_data: ResolutionSupportData,
    criterion: str,
) -> Optional[IntervalCandidate]:
    if criterion == "crt0":
        if not set(src).issubset(support_data.top_p0_support) or not set(snk).issubset(
            support_data.soc_q0_support
        ):
            return None
    elif criterion in {"crt1", "crt1_2d"}:
        if not set(src).issubset(support_data.top_p0_support) or not set(snk).issubset(
            support_data.soc_q0_support
        ):
            return None
        src_1 = src_1_circ(src)
        if not set(src_1).issubset(support_data.top_p1_support):
            return None
        snk_1 = snk_1_circ(snk)
        if not set(snk_1).issubset(support_data.soc_q1_support):
            return None
        src_uuset, snk_ddset = proper_sources_sinks_from_extrema(src, snk, bounds)
        if not set(src_uuset).issubset(support_data.top_p1_support):
            return None
        if not set(snk_ddset).issubset(support_data.soc_q1_support):
            return None
        return IntervalCandidate(
            interval=Interval(src, snk),
            src=src,
            snk=snk,
            src_1_circ=src_1,
            src_uuset=src_uuset,
            snk_1_circ=snk_1,
            snk_ddset=snk_ddset,
            column_ranges=column_ranges,
            points=None,
        )
    else:
        raise ValueError(f"Unknown criterion: {criterion!r}.")

    return _candidate_from_extrema(src, snk, column_ranges, bounds)


def _normalize_socle_cone_pruning(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("socle_cone_pruning must be a string.")
    mode = value.strip().lower()
    if mode not in _SOCLE_CONE_PRUNING_MODES:
        allowed = ", ".join(sorted(_SOCLE_CONE_PRUNING_MODES))
        raise ValueError(
            f"socle_cone_pruning must be one of {allowed}; got {value!r}."
        )
    return mode


def _normalize_optional_socle_filter(
    socle_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    socle_filter_r: Optional[int],
) -> tuple[Optional[dict[int, set[GridPoint]]], Optional[int]]:
    if socle_layer_supports is None:
        if socle_filter_r is not None:
            raise ValueError("socle_filter_r requires socle_layer_supports.")
        return None, None

    normalized = {
        int(layer): set(_normalize_points(points))
        for layer, points in socle_layer_supports.items()
    }
    effective_r = _effective_socle_filter_r(normalized, socle_filter_r)
    if effective_r is not None and effective_r < 1:
        raise ValueError("socle_filter_r must be at least 1.")
    return normalized, effective_r


def _effective_socle_filter_r(
    socle_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    socle_filter_r: Optional[int],
) -> Optional[int]:
    if socle_layer_supports is None:
        return None
    if socle_filter_r is not None:
        return int(socle_filter_r)
    layers = [int(layer) for layer in socle_layer_supports]
    return max(layers) if layers else None


def _normalize_optional_radical_filter(
    radical_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    radical_filter_r: Optional[int],
) -> tuple[Optional[dict[int, set[GridPoint]]], Optional[int]]:
    if radical_layer_supports is None:
        if radical_filter_r is not None:
            raise ValueError("radical_filter_r requires radical_layer_supports.")
        return None, None

    normalized = {
        int(layer): set(_normalize_points(points))
        for layer, points in radical_layer_supports.items()
    }
    effective_r = _effective_radical_filter_r(normalized, radical_filter_r)
    if effective_r is not None and effective_r < 1:
        raise ValueError("radical_filter_r must be at least 1.")
    return normalized, effective_r


def _effective_radical_filter_r(
    radical_layer_supports: Optional[Mapping[int, Iterable[GridPoint]]],
    radical_filter_r: Optional[int],
) -> Optional[int]:
    if radical_layer_supports is None:
        return None
    if radical_filter_r is not None:
        return int(radical_filter_r)
    layers = [int(layer) for layer in radical_layer_supports]
    return max(layers) if layers else None


def _build_layer_filter_schedule(
    module_socle_layer_supports: Optional[Mapping[int, AbstractSet[GridPoint]]],
    socle_filter_r: Optional[int],
    module_radical_layer_supports: Optional[Mapping[int, AbstractSet[GridPoint]]],
    radical_filter_r: Optional[int],
) -> tuple[tuple[int, str, AbstractSet[GridPoint]], ...]:
    """Bind layer checks once, ordered by the smaller support first."""

    max_layer = max(socle_filter_r or 0, radical_filter_r or 0)
    schedule: list[tuple[int, str, AbstractSet[GridPoint]]] = []
    for layer in range(1, max_layer + 1):
        checks: list[tuple[int, str, AbstractSet[GridPoint]]] = []
        if (
            module_socle_layer_supports is not None
            and socle_filter_r is not None
            and layer <= socle_filter_r
        ):
            allowed = module_socle_layer_supports.get(layer, _EMPTY_GRID_POINTS)
            checks.append((len(allowed), "socle", allowed))
        if (
            module_radical_layer_supports is not None
            and radical_filter_r is not None
            and layer <= radical_filter_r
        ):
            allowed = module_radical_layer_supports.get(layer, _EMPTY_GRID_POINTS)
            checks.append((len(allowed), "radical", allowed))
        schedule.extend(
            (layer, filter_name, allowed)
            for _support_size, filter_name, allowed in sorted(
                checks,
                key=lambda check: (check[0], check[1]),
            )
        )
    return tuple(schedule)


def _passes_crit_r_socle_layers_from_ranges(
    sinks: Sequence[GridPoint],
    column_ranges: Sequence[Optional[tuple[int, int]]],
    module_socle_layer_supports: Mapping[int, set[GridPoint]],
    r: int,
) -> bool:
    if r < 1:
        return True
    bounds = _column_ranges_bounds(column_ranges)
    if bounds is None:
        return True
    for layer in range(1, r + 1):
        if not _passes_socle_layer_from_ranges(
            sinks,
            column_ranges,
            module_socle_layer_supports,
            layer,
            bounds=bounds,
        ):
            return False
    return True


def _passes_layer_filters_from_ranges(
    sources: Sequence[GridPoint],
    sinks: Sequence[GridPoint],
    column_ranges: Sequence[Optional[tuple[int, int]]],
    module_socle_layer_supports: Optional[Mapping[int, set[GridPoint]]],
    socle_filter_r: Optional[int],
    module_radical_layer_supports: Optional[Mapping[int, set[GridPoint]]],
    radical_filter_r: Optional[int],
    *,
    filter_schedule: Optional[
        Sequence[tuple[int, str, AbstractSet[GridPoint]]]
    ] = None,
) -> bool:
    return (
        _first_failed_layer_filter_from_ranges(
            sources,
            sinks,
            column_ranges,
            module_socle_layer_supports,
            socle_filter_r,
            module_radical_layer_supports,
            radical_filter_r,
            filter_schedule=filter_schedule,
        )
        is None
    )


def _first_failed_layer_filter_from_ranges(
    sources: Sequence[GridPoint],
    sinks: Sequence[GridPoint],
    column_ranges: Sequence[Optional[tuple[int, int]]],
    module_socle_layer_supports: Optional[Mapping[int, set[GridPoint]]],
    socle_filter_r: Optional[int],
    module_radical_layer_supports: Optional[Mapping[int, set[GridPoint]]],
    radical_filter_r: Optional[int],
    *,
    filter_schedule: Optional[
        Sequence[tuple[int, str, AbstractSet[GridPoint]]]
    ] = None,
) -> Optional[str]:
    """Return the first failing layer-filter family, if any.

    The result preserves the existing filter order, so a candidate that fails
    both families is attributed to the check that rejected it first.
    """
    schedule = (
        _build_layer_filter_schedule(
            module_socle_layer_supports,
            socle_filter_r,
            module_radical_layer_supports,
            radical_filter_r,
        )
        if filter_schedule is None
        else filter_schedule
    )
    if not schedule:
        return None
    bounds = _column_ranges_bounds(column_ranges)
    if bounds is None:
        return None

    for layer, filter_name, allowed in schedule:
        if filter_name == "socle":
            if not _passes_socle_layer_from_ranges(
                sinks,
                column_ranges,
                module_socle_layer_supports or {},
                layer,
                bounds=bounds,
                allowed_points=allowed,
            ):
                return "socle"
        elif not _passes_radical_layer_from_ranges(
            sources,
            column_ranges,
            module_radical_layer_supports or {},
            layer,
            bounds=bounds,
            allowed_points=allowed,
        ):
            return "radical"
    return None


def _passes_socle_layer_from_ranges(
    sinks: Sequence[GridPoint],
    column_ranges: Sequence[Optional[tuple[int, int]]],
    module_socle_layer_supports: Mapping[int, set[GridPoint]],
    layer: int,
    *,
    bounds: Optional[_ColumnRangeBounds] = None,
    allowed_points: Optional[AbstractSet[GridPoint]] = None,
) -> bool:
    if layer < 1:
        return True
    height = layer - 1
    allowed = (
        module_socle_layer_supports.get(layer, _EMPTY_GRID_POINTS)
        if allowed_points is None
        else allowed_points
    )
    if bounds is None:
        bounds = _column_ranges_bounds(column_ranges)
    if bounds is None:
        return True

    compact_ranges = (
        column_ranges if isinstance(column_ranges, _CompactColumnRanges) else None
    )
    width = compact_ranges.width if compact_ranges is not None else len(column_ranges)
    segment_ends = compact_ranges._segment_ends if compact_ranges is not None else ()
    segments = compact_ranges.segments if compact_ranges is not None else ()
    seen: Optional[set[GridPoint]] = set() if len(sinks) > 1 else None
    for sink in sinks:
        sink_x, sink_y = sink
        y_start = sink_y - height
        if y_start < bounds.min_y:
            y_start = bounds.min_y
        y_end = sink_y if sink_y < bounds.max_y else bounds.max_y
        x_start = sink_x - height
        if x_start < bounds.min_x:
            x_start = bounds.min_x
        x_end = sink_x if sink_x < bounds.max_x else bounds.max_x
        iterate_y = y_end - y_start <= x_end - x_start
        coordinate_start = y_start if iterate_y else x_start
        coordinate_end = y_end if iterate_y else x_end
        for coordinate in range(coordinate_start, coordinate_end + 1):
            if iterate_y:
                y_coord = coordinate
                x_coord = sink_x - (height - (sink_y - y_coord))
            else:
                x_coord = coordinate
                y_coord = sink_y - (height - (sink_x - x_coord))
            if x_coord < 0 or x_coord >= width:
                continue
            point = (x_coord, y_coord)
            if seen is not None and point in seen:
                continue
            value = (
                segments[bisect_right(segment_ends, x_coord)][2]
                if compact_ranges is not None
                else column_ranges[x_coord]
            )
            if value is None or y_coord < value[0] or y_coord > value[1]:
                continue
            if seen is not None:
                seen.add(point)
            if point in allowed:
                continue

            reaches_expected_height = False
            for other_sink_x, other_sink_y in sinks:
                if x_coord > other_sink_x or y_coord > other_sink_y:
                    continue
                distance = (other_sink_x - x_coord) + (other_sink_y - y_coord)
                if distance > height:
                    break
                reaches_expected_height |= distance == height
            else:
                if reaches_expected_height:
                    return False
    return True


def _passes_radical_layer_supports_from_ranges(
    sources: Sequence[GridPoint],
    column_ranges: Sequence[Optional[tuple[int, int]]],
    module_radical_layer_supports: Mapping[int, set[GridPoint]],
    r: int,
) -> bool:
    if r < 1:
        return True
    bounds = _column_ranges_bounds(column_ranges)
    if bounds is None:
        return True
    for layer in range(1, r + 1):
        if not _passes_radical_layer_from_ranges(
            sources,
            column_ranges,
            module_radical_layer_supports,
            layer,
            bounds=bounds,
        ):
            return False
    return True


def _passes_radical_layer_from_ranges(
    sources: Sequence[GridPoint],
    column_ranges: Sequence[Optional[tuple[int, int]]],
    module_radical_layer_supports: Mapping[int, set[GridPoint]],
    layer: int,
    *,
    bounds: Optional[_ColumnRangeBounds] = None,
    allowed_points: Optional[AbstractSet[GridPoint]] = None,
) -> bool:
    if layer < 1:
        return True
    depth = layer - 1
    allowed = (
        module_radical_layer_supports.get(layer, _EMPTY_GRID_POINTS)
        if allowed_points is None
        else allowed_points
    )
    if bounds is None:
        bounds = _column_ranges_bounds(column_ranges)
    if bounds is None:
        return True

    compact_ranges = (
        column_ranges if isinstance(column_ranges, _CompactColumnRanges) else None
    )
    width = compact_ranges.width if compact_ranges is not None else len(column_ranges)
    segment_ends = compact_ranges._segment_ends if compact_ranges is not None else ()
    segments = compact_ranges.segments if compact_ranges is not None else ()
    seen: Optional[set[GridPoint]] = set() if len(sources) > 1 else None
    for source in sources:
        source_x, source_y = source
        y_start = source_y if source_y > bounds.min_y else bounds.min_y
        y_end = source_y + depth
        if y_end > bounds.max_y:
            y_end = bounds.max_y
        x_start = source_x if source_x > bounds.min_x else bounds.min_x
        x_end = source_x + depth
        if x_end > bounds.max_x:
            x_end = bounds.max_x
        iterate_y = y_end - y_start <= x_end - x_start
        coordinate_start = y_start if iterate_y else x_start
        coordinate_end = y_end if iterate_y else x_end
        for coordinate in range(coordinate_start, coordinate_end + 1):
            if iterate_y:
                y_coord = coordinate
                x_coord = source_x + (depth - (y_coord - source_y))
            else:
                x_coord = coordinate
                y_coord = source_y + (depth - (x_coord - source_x))
            if x_coord < 0 or x_coord >= width:
                continue
            point = (x_coord, y_coord)
            if seen is not None and point in seen:
                continue
            value = (
                segments[bisect_right(segment_ends, x_coord)][2]
                if compact_ranges is not None
                else column_ranges[x_coord]
            )
            if value is None or y_coord < value[0] or y_coord > value[1]:
                continue
            if seen is not None:
                seen.add(point)
            if point in allowed:
                continue

            reaches_expected_depth = False
            for other_source_x, other_source_y in sources:
                if other_source_x > x_coord or other_source_y > y_coord:
                    continue
                distance = (x_coord - other_source_x) + (y_coord - other_source_y)
                if distance > depth:
                    break
                reaches_expected_depth |= distance == depth
            else:
                if reaches_expected_depth:
                    return False
    return True


def _generate_antichains(
    points: Iterable[GridPoint],
    max_antichains: Optional[int],
    *,
    adjacent_pair_allowed: Optional[Callable[[GridPoint, GridPoint], bool]] = None,
) -> tuple[tuple[GridPoint, ...], ...]:
    if max_antichains is not None and max_antichains < 0:
        raise ValueError("max_antichains must be nonnegative.")
    point_tuple = _normalize_points(points)
    antichains: list[tuple[GridPoint, ...]] = []

    def dfs(start_index: int, current: tuple[GridPoint, ...]) -> None:
        for point_index in range(start_index, len(point_tuple)):
            point = point_tuple[point_index]
            if current:
                previous = current[-1]
                if not (previous[0] < point[0] and previous[1] > point[1]):
                    continue
                if adjacent_pair_allowed is not None and not adjacent_pair_allowed(previous, point):
                    continue
            antichain = current + (point,)
            if max_antichains is not None and len(antichains) >= max_antichains:
                raise CandidateGenerationLimitError(
                    f"Antichain generation exceeded max_antichains={max_antichains}."
                )
            antichains.append(antichain)
            dfs(point_index + 1, antichain)

    dfs(0, ())
    return tuple(antichains)


def _source_sink_pair_feasible(sources: Sequence[GridPoint], sinks: Sequence[GridPoint]) -> bool:
    return all(any(_leq(source, sink) for sink in sinks) for source in sources) and all(
        any(_leq(source, sink) for source in sources) for sink in sinks
    )


def _interval_column_ranges(
    sources: Sequence[GridPoint],
    sinks: Sequence[GridPoint],
    bounds: GridBounds,
) -> Optional[tuple[Optional[tuple[int, int]], ...]]:
    summary = _interval_column_range_summary(sources, sinks, bounds)
    return None if summary is None else summary.column_ranges


def _interval_column_range_summary(
    sources: Sequence[GridPoint],
    sinks: Sequence[GridPoint],
    bounds: GridBounds,
) -> Optional[_ColumnRangeSummary]:
    for point in (*sources, *sinks):
        if not bounds.contains(point):
            return None
    width, height = bounds.dimensions
    if height < width:
        return _interval_column_range_summary_by_rows(sources, sinks, bounds)
    return _interval_column_range_summary_by_columns(sources, sinks, bounds)


def _interval_column_range_summary_by_columns(
    sources: Sequence[GridPoint],
    sinks: Sequence[GridPoint],
    bounds: GridBounds,
) -> Optional[_ColumnRangeSummary]:
    source_by_x = sorted(sources)
    sink_by_x = sorted(sinks)
    max_x, _max_y = bounds.max_grade
    breakpoints = {0, max_x + 1}
    breakpoints.update(source[0] for source in source_by_x)
    breakpoints.update(sink[0] + 1 for sink in sink_by_x if sink[0] + 1 <= max_x + 1)
    ordered_breakpoints = sorted(breakpoints)
    segments = []
    for start, end in zip(ordered_breakpoints, ordered_breakpoints[1:]):
        if start >= end:
            continue
        lower_y = _segment_lower_y(start, source_by_x)
        upper_y = _segment_upper_y(start, sink_by_x)
        value = (
            (lower_y, upper_y)
            if lower_y is not None and upper_y is not None and lower_y <= upper_y
            else None
        )
        segments.append((start, end, value))
    return _summary_from_value_segments(segments, max_x)


def _interval_column_range_summary_by_rows(
    sources: Sequence[GridPoint],
    sinks: Sequence[GridPoint],
    bounds: GridBounds,
) -> Optional[_ColumnRangeSummary]:
    max_x, max_y = bounds.max_grade
    row_intervals = []
    for y_coord in range(max_y + 1):
        left_x = None
        for source_x, source_y in sources:
            if source_y <= y_coord:
                left_x = source_x if left_x is None else min(left_x, source_x)
        if left_x is None:
            continue

        right_x = None
        for sink_x, sink_y in sinks:
            if y_coord <= sink_y:
                right_x = sink_x if right_x is None else max(right_x, sink_x)
        if right_x is None or left_x > right_x:
            continue
        row_intervals.append((y_coord, left_x, right_x))

    if not row_intervals:
        return None

    breakpoints = {0, max_x + 1}
    for _y_coord, left_x, right_x in row_intervals:
        breakpoints.add(left_x)
        if right_x + 1 <= max_x + 1:
            breakpoints.add(right_x + 1)

    ordered_breakpoints = sorted(breakpoints)
    segments = []
    for start, end in zip(ordered_breakpoints, ordered_breakpoints[1:]):
        if start >= end:
            continue
        active_rows = [
            y_coord
            for y_coord, left_x, right_x in row_intervals
            if left_x <= start <= right_x
        ]
        value = (min(active_rows), max(active_rows)) if active_rows else None
        segments.append((start, end, value))
    return _summary_from_value_segments(segments, max_x)


def _segment_lower_y(
    x_coord: int,
    sources: Sequence[GridPoint],
) -> Optional[int]:
    lower_y = None
    for source_x, source_y in sources:
        if source_x <= x_coord:
            lower_y = source_y if lower_y is None else min(lower_y, source_y)
    return lower_y


def _segment_upper_y(
    x_coord: int,
    sinks: Sequence[GridPoint],
) -> Optional[int]:
    upper_y = None
    for sink_x, sink_y in sinks:
        if x_coord <= sink_x:
            upper_y = sink_y if upper_y is None else max(upper_y, sink_y)
    return upper_y


def _summary_from_value_segments(
    segments: Sequence[tuple[int, int, Optional[tuple[int, int]]]],
    max_x: int,
) -> Optional[_ColumnRangeSummary]:
    ranges: list[Optional[tuple[int, int]]] = []
    has_nonempty_column = False
    sources = []
    best_lower = None
    sink_candidates = []
    previous_range = None
    connected = True

    current_x = 0
    for start, end, value in segments:
        if start > current_x:
            ranges.extend([None] * (start - current_x))
        length = end - start
        if value is None:
            ranges.extend([None] * length)
        else:
            lower_y, upper_y = value
            ranges.extend([value] * length)
            has_nonempty_column = True
            if best_lower is None or lower_y < best_lower:
                sources.append((start, lower_y))
                best_lower = lower_y
            sink_candidates.append((end - 1, upper_y))
            if previous_range is not None:
                previous_lower, _previous_upper = previous_range
                if previous_lower > upper_y:
                    connected = False
            previous_range = value
        current_x = end
    if current_x <= max_x:
        ranges.extend([None] * (max_x + 1 - current_x))

    if not has_nonempty_column:
        return None

    sinks = []
    best_upper = None
    for x_coord, upper_y in reversed(sink_candidates):
        if best_upper is None or upper_y > best_upper:
            sinks.append((x_coord, upper_y))
            best_upper = upper_y

    return _ColumnRangeSummary(
        column_ranges=tuple(ranges),
        sources=tuple(sources),
        sinks=tuple(sorted(sinks)),
        connected=connected,
    )


def _proper_sources_sinks_from_extrema_2d(
    sources: Sequence[GridPoint],
    sinks: Sequence[GridPoint],
    bounds: GridBounds,
) -> tuple[tuple[GridPoint, ...], tuple[GridPoint, ...]]:
    raw_segments = _lower_upper_segments(sources, sinks, bounds)
    return _proper_sources_sinks_from_raw_segments(raw_segments, bounds)


def _proper_sources_sinks_from_raw_segments(
    raw_segments: Sequence[tuple[int, int, Optional[int], Optional[int]]],
    bounds: GridBounds,
) -> tuple[tuple[GridPoint, ...], tuple[GridPoint, ...]]:
    y_bound = bounds.max_grade[1] + 1

    src_uuset = []
    best_up_y = y_bound
    for start, _end, lower_y, upper_y in raw_segments:
        if lower_y is None:
            continue
        if upper_y is None or lower_y > upper_y:
            threshold = lower_y
        else:
            threshold = upper_y + 1
        if threshold < y_bound and threshold < best_up_y:
            src_uuset.append((start, threshold))
            best_up_y = threshold

    snk_ddset = []
    best_down_y = -1
    for start, end, lower_y, upper_y in reversed(raw_segments):
        if upper_y is None:
            continue
        if lower_y is None or lower_y > upper_y:
            threshold = upper_y
        else:
            threshold = lower_y - 1
        if threshold >= 0 and threshold > best_down_y:
            snk_ddset.append((end - 1, threshold))
            best_down_y = threshold

    return tuple(src_uuset), tuple(sorted(snk_ddset))


def _lower_upper_segments(
    sources: Sequence[GridPoint],
    sinks: Sequence[GridPoint],
    bounds: GridBounds,
) -> tuple[tuple[int, int, Optional[int], Optional[int]], ...]:
    max_x, _max_y = bounds.max_grade
    breakpoints = {0, max_x + 1}
    breakpoints.update(source[0] for source in sources)
    breakpoints.update(sink[0] + 1 for sink in sinks if sink[0] + 1 <= max_x + 1)
    ordered_breakpoints = sorted(breakpoints)
    segments = []
    for start, end in zip(ordered_breakpoints, ordered_breakpoints[1:]):
        if start >= end:
            continue
        segments.append(
            (
                start,
                end,
                _segment_lower_y(start, sources),
                _segment_upper_y(start, sinks),
            )
        )
    return tuple(segments)


def _is_canonical_interval_extrema(
    sources: Sequence[GridPoint],
    sinks: Sequence[GridPoint],
    column_ranges: Sequence[Optional[tuple[int, int]]],
) -> bool:
    if not _is_antichain(sources) or not _is_antichain(sinks):
        return False
    if not _column_ranges_connected(column_ranges):
        return False
    return _column_range_sources(column_ranges) == tuple(sources) and _column_range_sinks(
        column_ranges
    ) == tuple(sinks)


def _column_range_sources(
    column_ranges: Sequence[Optional[tuple[int, int]]],
) -> tuple[GridPoint, ...]:
    sources = []
    best_lower = None
    for x_coord, value in enumerate(column_ranges):
        if value is None:
            continue
        lower_y, _upper_y = value
        if best_lower is None or lower_y < best_lower:
            sources.append((x_coord, lower_y))
            best_lower = lower_y
    return tuple(sources)


def _column_range_sinks(
    column_ranges: Sequence[Optional[tuple[int, int]]],
) -> tuple[GridPoint, ...]:
    sinks = []
    best_upper = None
    for x_coord in range(len(column_ranges) - 1, -1, -1):
        value = column_ranges[x_coord]
        if value is None:
            continue
        _lower_y, upper_y = value
        if best_upper is None or upper_y > best_upper:
            sinks.append((x_coord, upper_y))
            best_upper = upper_y
    return tuple(sorted(sinks))


def _column_ranges_connected(column_ranges: Sequence[Optional[tuple[int, int]]]) -> bool:
    previous_range = None
    has_nonempty_column = False
    for value in column_ranges:
        if value is None:
            continue
        has_nonempty_column = True
        if previous_range is not None:
            previous_lower, _previous_upper = previous_range
            _current_lower, current_upper = value
            if previous_lower > current_upper:
                return False
        previous_range = value
    if not has_nonempty_column:
        return False
    return True


def _points_from_column_ranges(
    column_ranges: Sequence[Optional[tuple[int, int]]],
) -> tuple[GridPoint, ...]:
    points = []
    for x_coord, value in enumerate(column_ranges):
        if value is None:
            continue
        lower_y, upper_y = value
        points.extend((x_coord, y_coord) for y_coord in range(lower_y, upper_y + 1))
    return tuple(points)


def _interval_height_supports_up_to(
    candidate: IntervalCandidate,
    max_height: int,
) -> dict[int, set[GridPoint]]:
    if max_height < 0:
        return {}
    if not candidate.snk:
        return {}

    points_to_check: set[GridPoint] = set()
    for sink in candidate.snk:
        for dx in range(max_height + 1):
            x_coord = sink[0] - dx
            if x_coord < 0 or x_coord >= len(candidate.column_ranges):
                continue
            remaining = max_height - dx
            for dy in range(remaining + 1):
                point = (x_coord, sink[1] - dy)
                if _point_in_column_ranges(point, candidate.column_ranges):
                    points_to_check.add(point)

    supports: dict[int, set[GridPoint]] = {}
    for point in points_to_check:
        height = _interval_height_from_sinks(point, candidate.snk)
        if 0 <= height <= max_height:
            supports.setdefault(height, set()).add(point)
    return supports


def _interval_depth_supports_up_to(
    candidate: IntervalCandidate,
    max_depth: int,
) -> dict[int, set[GridPoint]]:
    if max_depth < 0:
        return {}
    if not candidate.src:
        return {}

    points_to_check: set[GridPoint] = set()
    for source in candidate.src:
        for dx in range(max_depth + 1):
            x_coord = source[0] + dx
            if x_coord < 0 or x_coord >= len(candidate.column_ranges):
                continue
            remaining = max_depth - dx
            for dy in range(remaining + 1):
                point = (x_coord, source[1] + dy)
                if _point_in_column_ranges(point, candidate.column_ranges):
                    points_to_check.add(point)

    supports: dict[int, set[GridPoint]] = {}
    for point in points_to_check:
        depth = _interval_depth_from_sources(point, candidate.src)
        if 0 <= depth <= max_depth:
            supports.setdefault(depth, set()).add(point)
    return supports


def _normalize_reachability_regions(
    reachability_regions: Optional[Mapping[GridPoint, Iterable[GridPoint]]],
) -> Optional[dict[GridPoint, frozenset[GridPoint]]]:
    if reachability_regions is None:
        return None
    return {
        _as_grid_point(omega): frozenset(_normalize_points(points))
        for omega, points in reachability_regions.items()
    }


def _require_reachability_regions_for_sinks(
    sinks: Sequence[GridPoint],
    reachability_regions: Mapping[GridPoint, frozenset[GridPoint]],
) -> None:
    missing = [sink for sink in sinks if sink not in reachability_regions]
    if missing:
        raise ValueError(f"Missing reachability regions for sink grades: {_format_points(missing)}.")


def _point_reachable_to_sinks(
    point: GridPoint,
    sinks: Sequence[GridPoint],
    reachability_regions: Mapping[GridPoint, frozenset[GridPoint]],
) -> bool:
    return all(
        not _leq(point, sink) or point in reachability_regions[sink]
        for sink in sinks
    )


def _sinks_share_reachability_component(
    sinks: Sequence[GridPoint],
    module_support: set[GridPoint],
    point_allowed: Callable[[GridPoint], bool],
) -> bool:
    if not sinks:
        return False
    sink_set = set(sinks)
    if not all(sink in module_support and point_allowed(sink) for sink in sink_set):
        return False

    start = sinks[0]
    visited = {start}
    stack = [start]
    while stack:
        x_coord, y_coord = stack.pop()
        for neighbor in (
            (x_coord - 1, y_coord),
            (x_coord + 1, y_coord),
            (x_coord, y_coord - 1),
            (x_coord, y_coord + 1),
        ):
            if neighbor in visited or neighbor not in module_support:
                continue
            if not point_allowed(neighbor):
                continue
            visited.add(neighbor)
            stack.append(neighbor)
    return sink_set.issubset(visited)


def _source_candidates_for_submodule_family(
    sinks: tuple[GridPoint, ...],
    bounds: GridBounds,
    module_socle_layer_supports: dict[int, set[GridPoint]],
    r: int,
    *,
    point_allowed: Optional[Callable[[GridPoint], bool]] = None,
) -> tuple[GridPoint, ...]:
    allowed_points = _socle_allowed_points_for_sinks(sinks, bounds, module_socle_layer_supports, r)
    if not allowed_points:
        return ()
    if point_allowed is not None:
        allowed_points = {point for point in allowed_points if point_allowed(point)}
        if not allowed_points:
            return ()

    allowed_prefix = _grid_prefix_sum(allowed_points, bounds)
    source_candidates = []
    for point in sorted(allowed_points):
        comparable_sinks = tuple(sink for sink in sinks if _leq(point, sink))
        if not comparable_sinks:
            continue
        if all(_rectangle_is_full(allowed_prefix, point, sink) for sink in comparable_sinks):
            source_candidates.append(point)
    return tuple(source_candidates)


def _iter_concrete_intervals_from_family(
    family: SubmoduleIntervalFamily,
    bounds: GridBounds,
    *,
    source_mode: str,
) -> Iterable[ConcreteSubmoduleInterval]:
    if source_mode == "minimal_covers":
        source_iterable = _generate_minimal_cover_source_antichains(
            family.source_candidates,
            family.sinks,
        )
    elif source_mode == "single_source":
        source_iterable = ((point,) for point in family.source_candidates)
    elif source_mode == "all_antichains":
        source_iterable = _iter_antichains(family.source_candidates)
    else:
        raise ValueError(f"Unknown source_mode: {source_mode!r}.")

    seen: set[tuple[tuple[GridPoint, ...], tuple[GridPoint, ...]]] = set()
    for sources in source_iterable:
        if not _source_sink_pair_feasible(sources, family.sinks):
            continue
        column_ranges = _interval_column_ranges(sources, family.sinks, bounds)
        if column_ranges is None:
            continue
        if not _is_canonical_interval_extrema(sources, family.sinks, column_ranges):
            continue
        key = (sources, family.sinks)
        if key in seen:
            continue
        seen.add(key)
        yield ConcreteSubmoduleInterval(
            src=sources,
            snk=family.sinks,
            column_ranges=column_ranges,
        )


def _generate_minimal_cover_source_antichains(
    source_candidates: Iterable[GridPoint],
    sinks: tuple[GridPoint, ...],
) -> Iterable[tuple[GridPoint, ...]]:
    sink_count = len(sinks)
    if sink_count == 0:
        return

    full_mask = (1 << sink_count) - 1
    point_masks = []
    for point in _normalize_points(source_candidates):
        mask = 0
        point_x, point_y = point
        for sink_index, (sink_x, sink_y) in enumerate(sinks):
            if point_x <= sink_x and point_y <= sink_y:
                mask |= 1 << sink_index
        if mask:
            point_masks.append((point, mask))

    def dfs(start_index: int, current: tuple[GridPoint, ...], coverage: int) -> Iterable[tuple[GridPoint, ...]]:
        if coverage == full_mask:
            if _is_minimal_sink_cover(current, sinks):
                yield current
            return
        if len(current) >= sink_count:
            return

        for point_index in range(start_index, len(point_masks)):
            point, mask = point_masks[point_index]
            new_coverage = coverage | mask
            if new_coverage == coverage:
                continue
            if current:
                previous = current[-1]
                if not (previous[0] < point[0] and previous[1] > point[1]):
                    continue
            yield from dfs(point_index + 1, current + (point,), new_coverage)

    yield from dfs(0, (), 0)


def _iter_antichains(points: Iterable[GridPoint]) -> Iterable[tuple[GridPoint, ...]]:
    point_tuple = _normalize_points(points)

    def dfs(start_index: int, current: tuple[GridPoint, ...]) -> Iterable[tuple[GridPoint, ...]]:
        for point_index in range(start_index, len(point_tuple)):
            point = point_tuple[point_index]
            if current:
                previous = current[-1]
                if not (previous[0] < point[0] and previous[1] > point[1]):
                    continue
            antichain = current + (point,)
            yield antichain
            yield from dfs(point_index + 1, antichain)

    yield from dfs(0, ())


def _is_minimal_sink_cover(
    sources: Sequence[GridPoint],
    sinks: Sequence[GridPoint],
) -> bool:
    if not sources:
        return False
    for source_index, source in enumerate(sources):
        has_unique_sink = False
        for sink in sinks:
            if not _leq(source, sink):
                continue
            if not any(
                other_index != source_index and _leq(other, sink)
                for other_index, other in enumerate(sources)
            ):
                has_unique_sink = True
                break
        if not has_unique_sink:
            return False
    return True


@dataclass
class _InjectiveRankContext:
    copresentation: InjectiveCopresentationData

    def __post_init__(self) -> None:
        self.column_masks = _column_row_masks(self.copresentation.matrix_columns)
        self.q0_masks_by_x = _grade_bit_masks_by_x(
            self.copresentation.q0_grades,
            self.copresentation.bounds,
        )
        self.q1_masks_by_x = _grade_bit_masks_by_x(
            self.copresentation.q1_grades,
            self.copresentation.bounds,
        )
        self.q0_active_masks_by_x = _active_grade_masks_by_x(
            self.copresentation.q0_grades,
            self.copresentation.bounds,
        )
        self.q1_active_masks_by_x = _active_grade_masks_by_x(
            self.copresentation.q1_grades,
            self.copresentation.bounds,
        )
        self.q0_point_masks = _grade_point_masks(self.copresentation.q0_grades)
        self.rank_cache: dict[tuple[int, int], int] = {}
        self.rank_test_cache: dict[tuple[int, int, tuple[GridPoint, ...]], bool] = {}


def _passes_injective_rank_test(
    candidate: ConcreteSubmoduleInterval | IntervalCandidate,
    context: _InjectiveRankContext,
) -> bool:
    row_mask = _grade_mask_in_column_ranges(candidate.column_ranges, context.q1_masks_by_x)
    column_mask = _grade_mask_in_column_ranges(candidate.column_ranges, context.q0_masks_by_x)
    if not column_mask:
        return False

    test_key = (row_mask, column_mask, candidate.snk)
    cached = context.rank_test_cache.get(test_key)
    if cached is not None:
        return cached

    rank_all = _restricted_column_rank(row_mask, column_mask, context)
    for sink in candidate.snk:
        omega_mask = context.q0_point_masks.get(sink, 0) & column_mask
        if not omega_mask:
            context.rank_test_cache[test_key] = False
            return False
        rank_without = _restricted_column_rank(row_mask, column_mask & ~omega_mask, context)
        if rank_all >= rank_without + omega_mask.bit_count():
            context.rank_test_cache[test_key] = False
            return False
    context.rank_test_cache[test_key] = True
    return True


def _restricted_column_rank(
    row_mask: int,
    column_mask: int,
    context: _InjectiveRankContext,
) -> int:
    key = (row_mask, column_mask)
    cached = context.rank_cache.get(key)
    if cached is not None:
        return cached
    basis = _GF2IncrementalRank()
    remaining_columns = column_mask
    while remaining_columns:
        column_bit = remaining_columns & -remaining_columns
        column_index = column_bit.bit_length() - 1
        basis.add(context.column_masks[column_index] & row_mask)
        remaining_columns ^= column_bit
    context.rank_cache[key] = basis.rank
    return basis.rank


def _socle_allowed_points_for_sinks(
    sinks: tuple[GridPoint, ...],
    bounds: GridBounds,
    module_socle_layer_supports: dict[int, set[GridPoint]],
    r: int,
) -> set[GridPoint]:
    allowed_points: set[GridPoint] = set()
    if not sinks:
        return allowed_points

    max_x, max_y = bounds.max_grade
    support_for_layer = module_socle_layer_supports.get
    if len(sinks) == 1:
        sink_x, sink_y = sinks[0]
        for dx in range(r + 1):
            x_coord = sink_x - dx
            if x_coord < 0 or x_coord > max_x:
                continue
            for dy in range(r - dx + 1):
                y_coord = sink_y - dy
                if y_coord < 0:
                    break
                if y_coord > max_y:
                    continue
                height = dx + dy
                point = (x_coord, y_coord)
                if point in support_for_layer(height + 1, ()):
                    allowed_points.add(point)
        return allowed_points

    for sink in sinks:
        sink_x, sink_y = sink
        for dx in range(r + 1):
            x_coord = sink_x - dx
            if x_coord < 0 or x_coord > max_x:
                continue
            for dy in range(r - dx + 1):
                y_coord = sink_y - dy
                if y_coord < 0:
                    break
                if y_coord > max_y:
                    continue
                point = (x_coord, y_coord)
                height = _height_from_sinks_fast(point, sinks)
                if 0 <= height <= r and point in module_socle_layer_supports.get(height + 1, ()):
                    allowed_points.add(point)
    return allowed_points


def _height_from_sinks_fast(
    point: GridPoint,
    sinks: Sequence[GridPoint],
) -> int:
    point_x, point_y = point
    height = -1
    for sink_x, sink_y in sinks:
        if point_x <= sink_x and point_y <= sink_y:
            distance = (sink_x - point_x) + (sink_y - point_y)
            if distance > height:
                height = distance
    return height


def _interval_height_from_sinks(
    point: GridPoint,
    sinks: Sequence[GridPoint],
) -> int:
    height = -1
    for sink in sinks:
        if _leq(point, sink):
            height = max(height, (sink[0] - point[0]) + (sink[1] - point[1]))
    return height


def _interval_depth_from_sources(
    point: GridPoint,
    sources: Sequence[GridPoint],
) -> int:
    depth = -1
    for source in sources:
        if _leq(source, point):
            depth = max(depth, (point[0] - source[0]) + (point[1] - source[1]))
    return depth


def _grid_prefix_sum(
    points: set[GridPoint],
    bounds: GridBounds,
) -> list[list[int]]:
    max_x, max_y = bounds.max_grade
    prefix = [[0] * (max_y + 2) for _ in range(max_x + 2)]
    for x_coord, y_coord in points:
        if bounds.contains((x_coord, y_coord)):
            prefix[x_coord + 1][y_coord + 1] += 1
    for x_coord in range(max_x + 1):
        running = 0
        for y_coord in range(max_y + 1):
            running += prefix[x_coord + 1][y_coord + 1]
            prefix[x_coord + 1][y_coord + 1] = (
                prefix[x_coord][y_coord + 1] + running
            )
    return prefix


def _rectangle_is_full(
    prefix: Sequence[Sequence[int]],
    lower: GridPoint,
    upper: GridPoint,
) -> bool:
    if not _leq(lower, upper):
        return False
    x0, y0 = lower
    x1, y1 = upper
    actual = (
        prefix[x1 + 1][y1 + 1]
        - prefix[x0][y1 + 1]
        - prefix[x1 + 1][y0]
        + prefix[x0][y0]
    )
    expected = (x1 - x0 + 1) * (y1 - y0 + 1)
    return actual == expected


def _point_in_column_ranges(
    point: GridPoint,
    column_ranges: Sequence[Optional[tuple[int, int]]],
) -> bool:
    if isinstance(column_ranges, _CompactColumnRanges):
        return column_ranges.contains(point)
    x_coord, y_coord = point
    if x_coord < 0 or x_coord >= len(column_ranges):
        return False
    value = column_ranges[x_coord]
    if value is None:
        return False
    lower_y, upper_y = value
    return lower_y <= y_coord <= upper_y


def _grade_point_masks(grades: Sequence[GridPoint]) -> dict[GridPoint, int]:
    point_masks: dict[GridPoint, int] = {}
    for index, grade in enumerate(grades):
        point_masks[grade] = point_masks.get(grade, 0) | (1 << index)
    return point_masks


def _grade_bit_masks_by_x(
    grades: Sequence[GridPoint],
    bounds: GridBounds,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    by_x: list[list[tuple[int, int]]] = [[] for _ in range(bounds.max_grade[0] + 1)]
    for index, grade in enumerate(grades):
        x_coord, y_coord = grade
        if 0 <= x_coord <= bounds.max_grade[0]:
            by_x[x_coord].append((y_coord, 1 << index))
    return tuple(tuple(sorted(entries)) for entries in by_x)


def _active_grade_masks_by_x(
    grades: Sequence[GridPoint],
    bounds: GridBounds,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    exact_by_x = _grade_bit_masks_by_x(grades, bounds)
    active_by_x: list[tuple[tuple[int, int], ...]] = [() for _ in exact_by_x]
    y_masks: dict[int, int] = {}
    for x_coord in range(bounds.max_grade[0], -1, -1):
        for y_coord, point_mask in exact_by_x[x_coord]:
            y_masks[y_coord] = y_masks.get(y_coord, 0) | point_mask
        active_by_x[x_coord] = tuple(sorted(y_masks.items()))
    return tuple(active_by_x)


def _active_grade_mask(
    point: GridPoint,
    active_masks_by_x: Sequence[Sequence[tuple[int, int]]],
) -> int:
    x_coord, y_coord = point
    if x_coord < 0 or x_coord >= len(active_masks_by_x):
        return 0
    mask = 0
    for grade_y, point_mask in active_masks_by_x[x_coord]:
        if grade_y >= y_coord:
            mask |= point_mask
    return mask


def _grade_mask_in_column_ranges(
    column_ranges: Sequence[Optional[tuple[int, int]]],
    masks_by_x: Sequence[Sequence[tuple[int, int]]],
) -> int:
    mask = 0
    for x_coord, value in enumerate(column_ranges):
        if value is None or x_coord >= len(masks_by_x):
            continue
        lower_y, upper_y = value
        for y_coord, point_mask in masks_by_x[x_coord]:
            if y_coord < lower_y:
                continue
            if y_coord > upper_y:
                break
            mask |= point_mask
    return mask


def _column_ranges_size(column_ranges: Sequence[Optional[tuple[int, int]]]) -> int:
    if isinstance(column_ranges, _CompactColumnRanges):
        return sum(
            (end - start) * (value[1] - value[0] + 1)
            for start, end, value in column_ranges.segments
            if value is not None
        )
    size = 0
    for value in column_ranges:
        if value is None:
            continue
        lower_y, upper_y = value
        size += upper_y - lower_y + 1
    return size


def _column_ranges_bounds(
    column_ranges: Sequence[Optional[tuple[int, int]]],
) -> Optional[_ColumnRangeBounds]:
    if isinstance(column_ranges, _CompactColumnRanges):
        nonempty_segments = tuple(
            (start, end, value)
            for start, end, value in column_ranges.segments
            if value is not None
        )
        if not nonempty_segments:
            return None
        return _ColumnRangeBounds(
            min_x=nonempty_segments[0][0],
            max_x=nonempty_segments[-1][1] - 1,
            min_y=min(value[0] for _start, _end, value in nonempty_segments),
            max_y=max(value[1] for _start, _end, value in nonempty_segments),
        )
    min_x = None
    max_x = None
    min_y = None
    max_y = None
    for x_coord, value in enumerate(column_ranges):
        if value is None:
            continue
        lower_y, upper_y = value
        min_x = x_coord if min_x is None else min(min_x, x_coord)
        max_x = x_coord if max_x is None else max(max_x, x_coord)
        min_y = lower_y if min_y is None else min(min_y, lower_y)
        max_y = upper_y if max_y is None else max(max_y, upper_y)
    if min_x is None or max_x is None or min_y is None or max_y is None:
        return None
    return _ColumnRangeBounds(min_x=min_x, max_x=max_x, min_y=min_y, max_y=max_y)


def _column_ranges_max_y(column_ranges: Sequence[Optional[tuple[int, int]]]) -> Optional[int]:
    if isinstance(column_ranges, _CompactColumnRanges):
        values = tuple(
            value
            for _start, _end, value in column_ranges.segments
            if value is not None
        )
        return max((value[1] for value in values), default=None)
    max_y = None
    for value in column_ranges:
        if value is None:
            continue
        _lower_y, upper_y = value
        max_y = upper_y if max_y is None else max(max_y, upper_y)
    return max_y


def _is_antichain(points: Sequence[GridPoint]) -> bool:
    for left, right in combinations(points, 2):
        if _leq(left, right) or _leq(right, left):
            return False
    return True


def _passes_criterion(
    candidate: IntervalCandidate,
    support_data: ResolutionSupportData,
    criterion: str,
) -> bool:
    if criterion == "crt0":
        return passes_crt0(candidate, support_data)
    if criterion in {"crt1", "crt1_2d"}:
        return passes_crt1_2d(candidate, support_data)
    raise ValueError(f"Unknown criterion: {criterion!r}.")


def _ensure_candidate(
    interval: Interval | IntervalCandidate | tuple[Iterable[GridPoint], Iterable[GridPoint]],
    support_data: ResolutionSupportData,
) -> IntervalCandidate:
    if isinstance(interval, IntervalCandidate):
        return interval
    if isinstance(interval, Interval):
        return build_interval_candidate(interval, support_data.bounds)
    if isinstance(interval, tuple) and len(interval) == 2:
        return build_interval_candidate(Interval(interval[0], interval[1]), support_data.bounds)
    raise TypeError(f"Unsupported interval value: {interval!r}.")


def _parse_resolution_txt(path: PathLike) -> _ParsedResolution:
    path = Path(path)
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    meaningful_lines = []
    for raw_line in raw_lines:
        content = raw_line.partition("#")[0].strip()
        if content:
            meaningful_lines.append(content)

    if len(meaningful_lines) < 3 or meaningful_lines[0] != "scc2020":
        raise CandidateParseError(f"{path} is not an scc2020-style finite-grid txt file.")
    try:
        num_parameters = int(meaningful_lines[1])
    except ValueError as exc:
        raise CandidateParseError(f"Invalid parameter count in {path}.") from exc
    if num_parameters != 2:
        raise CandidateParseError(f"Only 2-parameter outputs are supported, got {num_parameters}.")

    field = "GF(2)"
    index = 2
    while index < len(meaningful_lines) and meaningful_lines[index].startswith("--"):
        field = _parse_option_line(meaningful_lines[index], field)
        index += 1
    if index >= len(meaningful_lines):
        raise CandidateParseError(f"Missing generator sizes in {path}.")
    generator_sizes = tuple(int(token) for token in meaningful_lines[index].split())
    index += 1
    while index < len(meaningful_lines) and meaningful_lines[index].startswith("--"):
        field = _parse_option_line(meaningful_lines[index], field)
        index += 1

    data_lines = meaningful_lines[index:]
    expected_data_lines = sum(generator_sizes)
    if len(data_lines) != expected_data_lines:
        raise CandidateParseError(
            f"{path} has {len(data_lines)} data lines, expected {expected_data_lines}."
        )

    offset = 0
    generator_grades: list[tuple[GridPoint, ...]] = []
    matrix_columns: list[tuple[tuple[int, ...], ...]] = []
    for block_index, size in enumerate(generator_sizes[:-1]):
        grades = []
        columns = []
        target_size = generator_sizes[block_index + 1]
        for _ in range(size):
            line = data_lines[offset]
            grades.append(_parse_column_grade(line, num_parameters))
            columns.append(_parse_column_rows(line, num_parameters, target_size))
            offset += 1
        generator_grades.append(tuple(grades))
        matrix_columns.append(tuple(columns))

    final_grades = []
    if generator_sizes:
        for _ in range(generator_sizes[-1]):
            final_grades.append(_parse_grade_only_line(data_lines[offset], num_parameters))
            offset += 1
    generator_grades.append(tuple(final_grades))

    grid_min = _parse_grid_comment(raw_lines, "grid min")
    grid_max = _parse_grid_comment(raw_lines, "grid max")
    if grid_min is None:
        raise CandidateParseError(f"Missing '# grid min:' comment in {path}.")
    if grid_max is None:
        raise CandidateParseError(f"Missing '# grid max:' comment in {path}.")

    return _ParsedResolution(
        path=path,
        num_parameters=num_parameters,
        generator_sizes=generator_sizes,
        generator_grades=tuple(generator_grades),
        matrix_columns=tuple(matrix_columns),
        grid_min=grid_min,
        grid_max=grid_max,
        field=field,
    )


def _parse_column_grade(line: str, num_parameters: int) -> GridPoint:
    tokens = line.replace(";", " ; ").split()
    if len(tokens) < num_parameters:
        raise CandidateParseError(f"Missing grade in line: {line!r}.")
    return _parse_grade_tokens(tokens[:num_parameters])


def _parse_column_rows(line: str, num_parameters: int, target_size: int) -> tuple[int, ...]:
    tokens = line.replace(";", " ; ").split()
    entries = tokens[num_parameters:]
    if entries and entries[0] == ";":
        entries = entries[1:]
    rows: set[int] = set()
    for entry in entries:
        if entry == ";":
            continue
        row_token, separator, coeff_token = entry.partition(":")
        try:
            row = int(row_token) - 1
            coeff = int(coeff_token) if separator else 1
        except ValueError as exc:
            raise CandidateParseError(f"Invalid matrix entry {entry!r} in line {line!r}.") from exc
        if row < 0 or row >= target_size:
            raise CandidateParseError(f"Row index {row + 1} is outside 1..{target_size} in line {line!r}.")
        if coeff % 2:
            if row in rows:
                rows.remove(row)
            else:
                rows.add(row)
    return tuple(sorted(rows))


def _parse_option_line(line: str, field: str) -> str:
    tokens = line.split()
    if not tokens:
        return field
    if tokens[0] == "--field":
        return " ".join(tokens[1:])
    return field


def _parse_grade_only_line(line: str, num_parameters: int) -> GridPoint:
    tokens = line.split()
    if len(tokens) != num_parameters:
        raise CandidateParseError(f"Expected a grade-only line, got: {line!r}.")
    return _parse_grade_tokens(tokens)


def _parse_grade_tokens(tokens: Sequence[str]) -> GridPoint:
    if len(tokens) != 2:
        raise CandidateParseError(f"Expected a 2D grade, got {tokens!r}.")
    try:
        return (int(tokens[0]), int(tokens[1]))
    except ValueError as exc:
        raise CandidateParseError(f"Finite-grid grades must be integers, got {tokens!r}.") from exc


def _parse_points_field(value: str) -> tuple[GridPoint, ...]:
    value = value.strip()
    if not value or value == "-":
        return ()
    points = tuple((int(match.group(1)), int(match.group(2))) for match in POINT_PATTERN.finditer(value))
    if not points:
        raise CandidateParseError(f"Could not parse point field: {value!r}.")
    return _normalize_points(points)


def _parse_grid_comment(raw_lines: Sequence[str], key: str) -> Optional[GridPoint]:
    prefix = f"{key}:"
    for raw_line in raw_lines:
        stripped = raw_line.strip()
        if not stripped.startswith("#"):
            continue
        comment = stripped[1:].strip()
        if comment.startswith(prefix):
            return _parse_grade_tokens(comment[len(prefix) :].split())
    return None


def _require_compressed_grid(resolution: _ParsedResolution) -> None:
    if resolution.grid_min != (0, 0):
        raise CandidateParseError(
            f"{resolution.path} has grid min {resolution.grid_min}; expected compressed grid min (0, 0)."
        )
    GridBounds(resolution.grid_max)


def _as_grid_point(point: Sequence[int]) -> GridPoint:
    if len(point) != 2:
        raise ValueError(f"Expected a 2D grid point, got {point!r}.")
    return (int(point[0]), int(point[1]))


def _normalize_points_with_multiplicity(points: Iterable[Sequence[int]]) -> tuple[GridPoint, ...]:
    return tuple(_as_grid_point(point) for point in points)


def _normalize_points(points: Iterable[Sequence[int]]) -> tuple[GridPoint, ...]:
    return tuple(sorted({_as_grid_point(point) for point in points}))


def _gridsize(bounds: GridBounds) -> tuple[int, int]:
    return bounds.dimensions


def _leq(left: GridPoint, right: GridPoint) -> bool:
    return left[0] <= right[0] and left[1] <= right[1]


def _join_grid(left: GridPoint, right: GridPoint) -> GridPoint:
    return (max(left[0], right[0]), max(left[1], right[1]))


def _meet_grid(left: GridPoint, right: GridPoint) -> GridPoint:
    return (min(left[0], right[0]), min(left[1], right[1]))


def _is_connected_points(points: Sequence[GridPoint]) -> bool:
    if not points:
        return False
    point_tuple = tuple(points)
    visited = {point_tuple[0]}
    stack = [point_tuple[0]]
    while stack:
        point = stack.pop()
        for other in point_tuple:
            if other not in visited and (_leq(point, other) or _leq(other, point)):
                visited.add(other)
                stack.append(other)
    return len(visited) == len(point_tuple)


def _l1_distance(left: GridPoint, right: GridPoint) -> int:
    return abs(left[0] - right[0]) + abs(left[1] - right[1])


def _validated_layer_worker_count(workers: int, x_count: int) -> int:
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise TypeError("workers must be an integer.")
    if workers < 1:
        raise ValueError("workers must be at least 1.")
    return min(workers, x_count)


def _partition_x_blocks(x_count: int, workers: int) -> tuple[tuple[int, int, int], ...]:
    block_count = min(x_count, workers)
    return tuple(
        (offset, x_count, block_count)
        for offset in range(block_count)
    )


def _group_indices_by_grade(
    grades: Sequence[GridPoint],
) -> tuple[tuple[int, int, tuple[int, ...]], ...]:
    grouped: dict[GridPoint, list[int]] = {}
    for index, grade in enumerate(grades):
        grouped.setdefault(grade, []).append(index)
    return tuple(
        (grade[0], grade[1], tuple(indices))
        for grade, indices in sorted(grouped.items())
    )


def _group_masks_by_grade(
    grades: Sequence[GridPoint],
) -> tuple[tuple[int, int, int], ...]:
    grouped: dict[GridPoint, int] = {}
    for index, grade in enumerate(grades):
        grouped[grade] = grouped.get(grade, 0) | (1 << index)
    return tuple(
        (grade[0], grade[1], mask)
        for grade, mask in sorted(grouped.items())
    )


def _compute_socle_layer_blocks(
    copresentation: InjectiveCopresentationData,
    *,
    max_layer: int,
    min_layer: int,
    support_only: bool,
    workers: int,
) -> Iterator[_LayerSupportBlockResult]:
    blocks = _partition_x_blocks(copresentation.bounds.dimensions[0], workers)
    if len(blocks) == 1:
        yield _compute_socle_layer_block(
            copresentation,
            blocks[0][0],
            blocks[0][1],
            blocks[0][2],
            max_layer,
            min_layer,
            support_only,
        )
        return

    with ProcessPoolExecutor(
        max_workers=len(blocks),
        mp_context=get_context("spawn"),
    ) as executor:
        pending = {
            executor.submit(
                _compute_socle_layer_block,
                copresentation,
                start,
                stop,
                step,
                max_layer,
                min_layer,
                support_only,
            )
            for start, stop, step in blocks
        }
        while pending:
            completed, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                yield future.result()


def _compute_socle_layer_block(
    copresentation: InjectiveCopresentationData,
    x_start: int,
    x_stop: int,
    x_step: int,
    max_layer: int,
    min_layer: int,
    support_only: bool,
) -> _LayerSupportBlockResult:
    """Compute socle supports while incrementally sweeping each x-column."""

    column_masks = _column_row_masks(copresentation.matrix_columns)
    q0_grade_groups = _group_indices_by_grade(copresentation.q0_grades)
    q1_grade_masks = _group_masks_by_grade(copresentation.q1_grades)
    max_y = copresentation.bounds.max_grade[1]
    supports: dict[int, list[GridPoint]] = {}
    dimensions: dict[int, list[tuple[GridPoint, int]]] = {}

    for x_coord in range(x_start, x_stop, x_step):
        row_masks_starting_at_y = [0] * (max_y + 1)
        for grade_x, grade_y, row_mask in q1_grade_masks:
            if x_coord <= grade_x:
                row_masks_starting_at_y[grade_y] |= row_mask

        columns_starting_at_y: list[list[tuple[int, tuple[int, ...]]]] = [
            [] for _ in range(max_y + 1)
        ]
        for grade_x, grade_y, column_indices in q0_grade_groups:
            if x_coord <= grade_x and grade_x - x_coord < max_layer:
                columns_starting_at_y[grade_y].append(
                    (grade_x + grade_y, column_indices)
                )

        active_row_mask = 0
        active_columns_by_diagonal: dict[int, list[int]] = {}
        active_diagonals: list[int] = []
        for y_coord in range(max_y, -1, -1):
            active_row_mask |= row_masks_starting_at_y[y_coord]
            for diagonal, column_indices in columns_starting_at_y[y_coord]:
                columns = active_columns_by_diagonal.get(diagonal)
                if columns is None:
                    columns = []
                    active_columns_by_diagonal[diagonal] = columns
                    insort(active_diagonals, diagonal)
                columns.extend(column_indices)

            last_diagonal = x_coord + y_coord + max_layer - 1
            diagonal_stop = bisect_right(active_diagonals, last_diagonal)
            if diagonal_stop == 0:
                continue

            point = (x_coord, y_coord)
            basis = _GF2IncrementalRank()
            active_column_count = 0
            previous_socle_dimension = 0
            for diagonal_index in range(diagonal_stop):
                diagonal = active_diagonals[diagonal_index]
                column_indices = active_columns_by_diagonal[diagonal]
                for column_index in column_indices:
                    active_column_count += 1
                    basis.add(column_masks[column_index] & active_row_mask)
                socle_dimension = active_column_count - basis.rank
                layer_dimension = socle_dimension - previous_socle_dimension
                layer = diagonal - x_coord - y_coord + 1
                if layer_dimension > 0 and layer >= min_layer:
                    if support_only:
                        supports.setdefault(layer, []).append(point)
                    else:
                        dimensions.setdefault(layer, []).append((point, layer_dimension))
                previous_socle_dimension = socle_dimension

    return _LayerSupportBlockResult(
        supports=tuple(
            (layer, tuple(points)) for layer, points in sorted(supports.items())
        ),
        dimensions=tuple(
            (layer, tuple(values)) for layer, values in sorted(dimensions.items())
        ),
    )


def _compute_radical_layer_blocks(
    presentation: ProjectivePresentationData,
    *,
    max_layer: int,
    min_layer: int,
    support_only: bool,
    workers: int,
) -> Iterator[_LayerSupportBlockResult]:
    blocks = _partition_x_blocks(presentation.bounds.dimensions[0], workers)
    if len(blocks) == 1:
        yield _compute_radical_layer_block(
            presentation,
            blocks[0][0],
            blocks[0][1],
            blocks[0][2],
            max_layer,
            min_layer,
            support_only,
        )
        return

    with ProcessPoolExecutor(
        max_workers=len(blocks),
        mp_context=get_context("spawn"),
    ) as executor:
        pending = {
            executor.submit(
                _compute_radical_layer_block,
                presentation,
                start,
                stop,
                step,
                max_layer,
                min_layer,
                support_only,
            )
            for start, stop, step in blocks
        }
        while pending:
            completed, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                yield future.result()


def _compute_radical_layer_block(
    presentation: ProjectivePresentationData,
    x_start: int,
    x_stop: int,
    x_step: int,
    max_layer: int,
    min_layer: int,
    support_only: bool,
) -> _LayerSupportBlockResult:
    """Compute radical supports while incrementally sweeping each x-column."""

    row_column_masks = _row_column_masks(
        len(presentation.p0_grades),
        presentation.matrix_columns,
    )
    p0_grade_groups = _group_indices_by_grade(presentation.p0_grades)
    p1_grade_masks = _group_masks_by_grade(presentation.p1_grades)
    max_y = presentation.bounds.max_grade[1]
    max_depth = max_layer - 1
    supports: dict[int, list[GridPoint]] = {}
    dimensions: dict[int, list[tuple[GridPoint, int]]] = {}

    for x_coord in range(x_start, x_stop, x_step):
        column_masks_starting_at_y = [0] * (max_y + 1)
        for grade_x, grade_y, column_mask in p1_grade_masks:
            if grade_x <= x_coord:
                column_masks_starting_at_y[grade_y] |= column_mask

        rows_starting_at_y: list[list[tuple[int, tuple[int, ...]]]] = [
            [] for _ in range(max_y + 1)
        ]
        for grade_x, grade_y, row_indices in p0_grade_groups:
            if grade_x <= x_coord and x_coord - grade_x <= max_depth:
                rows_starting_at_y[grade_y].append(
                    (grade_x + grade_y, row_indices)
                )

        active_column_mask = 0
        active_rows_by_diagonal: dict[int, list[int]] = {}
        active_diagonals: list[int] = []
        for y_coord in range(max_y + 1):
            active_column_mask |= column_masks_starting_at_y[y_coord]
            for diagonal, row_indices in rows_starting_at_y[y_coord]:
                rows = active_rows_by_diagonal.get(diagonal)
                if rows is None:
                    rows = []
                    active_rows_by_diagonal[diagonal] = rows
                    insort(active_diagonals, diagonal)
                rows.extend(row_indices)

            point_diagonal = x_coord + y_coord
            first_diagonal = point_diagonal - max_depth
            diagonal_start = bisect_left(active_diagonals, first_diagonal)
            if diagonal_start == len(active_diagonals):
                continue

            point = (x_coord, y_coord)
            basis = _GF2IncrementalRank()
            previous_rank = 0
            for diagonal_index in range(
                len(active_diagonals) - 1,
                diagonal_start - 1,
                -1,
            ):
                diagonal = active_diagonals[diagonal_index]
                row_indices = active_rows_by_diagonal[diagonal]
                for row_index in row_indices:
                    basis.add(row_column_masks[row_index] & active_column_mask)
                rank_increase = basis.rank - previous_rank
                layer_dimension = len(row_indices) - rank_increase
                layer = point_diagonal - diagonal + 1
                if layer_dimension > 0 and layer >= min_layer:
                    if support_only:
                        supports.setdefault(layer, []).append(point)
                    else:
                        dimensions.setdefault(layer, []).append((point, layer_dimension))
                previous_rank = basis.rank

    return _LayerSupportBlockResult(
        supports=tuple(
            (layer, tuple(points)) for layer, points in sorted(supports.items())
        ),
        dimensions=tuple(
            (layer, tuple(values)) for layer, values in sorted(dimensions.items())
        ),
    )


def _merge_layer_support_blocks(
    block_results: Iterable[_LayerSupportBlockResult],
    *,
    max_layer: int,
    support_only: bool,
) -> tuple[list[list[GridPoint]], list[dict[GridPoint, int]]]:
    if support_only:
        layer_supports = [[] for _ in range(max_layer + 1)]
        layer_dimensions: list[dict[GridPoint, int]] = []
        for block in block_results:
            for layer, points in block.supports:
                layer_supports[layer].extend(points)
    else:
        layer_supports = []
        layer_dimensions = [dict() for _ in range(max_layer + 1)]
        for block in block_results:
            for layer, values in block.dimensions:
                layer_dimensions[layer].update(values)
    return layer_supports, layer_dimensions


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _layer_support_cache_key(
    kind: str,
    source_path: Path,
    *,
    max_layer: int,
    min_layer: int,
    stop_at_empty: bool,
    support_only: bool,
) -> dict[str, object]:
    resolved_source = source_path.expanduser().resolve()
    source_stat = resolved_source.stat()
    return {
        "kind": kind,
        "source_name": resolved_source.name,
        "source_size": source_stat.st_size,
        "source_sha256": _file_sha256(resolved_source),
        "max_layer": max_layer,
        "min_layer": min_layer,
        "stop_at_empty": stop_at_empty,
        "support_only": support_only,
    }


def _write_layer_support_cache(
    cache_path: Path,
    cache_key: Mapping[str, object],
    result_max_layer: int,
    layers: Sequence[SocleLayerSupport | RadicalLayerSupport],
    *,
    grid_height: int,
) -> None:
    metadata = {
        "format": _LAYER_SUPPORT_CACHE_FORMAT,
        "version": _LAYER_SUPPORT_CACHE_VERSION,
        "key": dict(cache_key),
        "result_max_layer": result_max_layer,
        "grid_height": grid_height,
        "layer_count": len(layers),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}")
    try:
        if cache_path.suffix == ".gz":
            handle = gzip.open(temporary_path, "wt", encoding="utf-8")
        else:
            handle = temporary_path.open("w", encoding="utf-8")
        with handle:
            serialized_metadata = json.dumps(
                metadata,
                separators=(",", ":"),
                sort_keys=True,
            )
            handle.write(serialized_metadata)
            handle.write("\n")
            for layer in layers:
                handle.write(f'{{"layer":{layer.layer},"support_flat":')
                _write_json_item_array(
                    handle,
                    (
                        str(point[0] * grid_height + point[1])
                        for point in layer.support
                    ),
                )
                handle.write(',"dimensions_flat":')
                _write_json_item_array(
                    handle,
                    (
                        f"[{point[0] * grid_height + point[1]},{dimension}]"
                        for point, dimension in layer.dimensions
                    ),
                )
                handle.write("}\n")
        os.replace(temporary_path, cache_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_json_item_array(handle, items: Iterable[str], chunk_size: int = 8192) -> None:
    handle.write("[")
    first_chunk = True
    chunk: list[str] = []
    for item in items:
        chunk.append(item)
        if len(chunk) == chunk_size:
            if not first_chunk:
                handle.write(",")
            handle.write(",".join(chunk))
            first_chunk = False
            chunk.clear()
    if chunk:
        if not first_chunk:
            handle.write(",")
        handle.write(",".join(chunk))
    handle.write("]")


def _read_layer_support_cache(
    cache_path: Path,
    expected_key: Mapping[str, object],
) -> Optional[
    tuple[
        int,
        tuple[
            tuple[int, tuple[GridPoint, ...], tuple[tuple[GridPoint, int], ...]],
            ...,
        ],
    ]
]:
    if not cache_path.is_file():
        return None
    try:
        if cache_path.suffix == ".gz":
            handle = gzip.open(cache_path, "rt", encoding="utf-8")
        else:
            handle = cache_path.open("r", encoding="utf-8")
        with handle:
            metadata = json.loads(handle.readline())
            if not isinstance(metadata, dict):
                return None
            if metadata.get("format") != _LAYER_SUPPORT_CACHE_FORMAT:
                return None
            if metadata.get("version") != _LAYER_SUPPORT_CACHE_VERSION:
                return None
            if metadata.get("key") != dict(expected_key):
                return None
            result_max_layer = int(metadata["result_max_layer"])
            grid_height = int(metadata["grid_height"])
            layer_count = int(metadata["layer_count"])
            if grid_height < 1 or layer_count < 0:
                return None
            decoded_layers = []
            for line in handle:
                if not line.strip():
                    continue
                raw_layer = json.loads(line)
                if not isinstance(raw_layer, dict):
                    return None
                decoded_layers.append(_decode_cached_layer(raw_layer, grid_height))
        if len(decoded_layers) != layer_count:
            return None
        return result_max_layer, tuple(decoded_layers)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _decode_cached_layer(
    raw_layer: Mapping[str, object],
    grid_height: int,
) -> tuple[int, tuple[GridPoint, ...], tuple[tuple[GridPoint, int], ...]]:
    layer = int(raw_layer["layer"])
    raw_support = raw_layer["support_flat"]
    raw_dimensions = raw_layer["dimensions_flat"]
    if not isinstance(raw_support, list) or not isinstance(raw_dimensions, list):
        raise ValueError("Invalid layer-support cache payload.")
    support = tuple(
        (flat_index // grid_height, flat_index % grid_height)
        for value in raw_support
        for flat_index in (int(value),)
        if flat_index >= 0
    )
    if len(support) != len(raw_support):
        raise ValueError("Invalid layer support in cache payload.")
    dimensions = tuple(
        (
            ((flat_index // grid_height, flat_index % grid_height), int(value[1]))
            for value in raw_dimensions
            if isinstance(value, list) and len(value) == 2
            for flat_index in (int(value[0]),)
            if flat_index >= 0
        )
    )
    if len(dimensions) != len(raw_dimensions):
        raise ValueError("Invalid layer dimension in cache payload.")
    return layer, support, dimensions


def _load_socle_layer_support_cache(
    cache_path: Path,
    cache_key: Mapping[str, object],
    copresentation: InjectiveCopresentationData,
) -> Optional[SocleLayerSupportComputation]:
    cached = _read_layer_support_cache(cache_path, cache_key)
    if cached is None:
        return None
    result_max_layer, decoded_layers = cached
    try:
        layers = tuple(
            SocleLayerSupport(*decoded_layer)
            for decoded_layer in decoded_layers
        )
    except (ValueError, KeyError, TypeError):
        return None
    return SocleLayerSupportComputation(
        copresentation=copresentation,
        max_layer=result_max_layer,
        layers=layers,
        workers_used=0,
        cache_path=cache_path,
        loaded_from_cache=True,
    )


def _load_radical_layer_support_cache(
    cache_path: Path,
    cache_key: Mapping[str, object],
    presentation: ProjectivePresentationData,
) -> Optional[RadicalLayerSupportComputation]:
    cached = _read_layer_support_cache(cache_path, cache_key)
    if cached is None:
        return None
    result_max_layer, decoded_layers = cached
    try:
        layers = tuple(
            RadicalLayerSupport(*decoded_layer)
            for decoded_layer in decoded_layers
        )
    except (ValueError, KeyError, TypeError):
        return None
    return RadicalLayerSupportComputation(
        presentation=presentation,
        max_layer=result_max_layer,
        layers=layers,
        workers_used=0,
        cache_path=cache_path,
        loaded_from_cache=True,
    )


def _column_row_masks(columns: Sequence[Sequence[int]]) -> tuple[int, ...]:
    masks = []
    for rows in columns:
        mask = 0
        for row in rows:
            mask |= 1 << row
        masks.append(mask)
    return tuple(masks)


def _row_column_masks(row_count: int, columns: Sequence[Sequence[int]]) -> tuple[int, ...]:
    masks = [0] * row_count
    for column_index, rows in enumerate(columns):
        for row in rows:
            masks[row] |= 1 << column_index
    return tuple(masks)


def _active_row_mask(point: GridPoint, row_grades: Sequence[GridPoint]) -> int:
    mask = 0
    for row_index, grade in enumerate(row_grades):
        if _leq(point, grade):
            mask |= 1 << row_index
    return mask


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

    def contains(self, vector: int) -> bool:
        """Return whether ``vector`` lies in the current GF(2) span."""

        value = vector
        while value:
            pivot = value.bit_length() - 1
            basis_vector = self._basis_by_pivot.get(pivot)
            if basis_vector is None:
                return False
            value ^= basis_vector
        return True

    def quotient_coordinate_images(self, dimension: int) -> tuple[int, ...]:
        """Return images of standard coordinates modulo the current span.

        The result uses the non-pivot coordinates, in increasing order, as a
        compact basis of the quotient. For any vector ``v``, XOR-ing the
        returned images of its set bits gives its quotient class; that class is
        zero exactly when ``v`` lies in this basis span.
        """

        if dimension < 0:
            raise ValueError("GF(2) quotient dimension must be nonnegative.")
        for pivot, basis_vector in self._basis_by_pivot.items():
            if pivot >= dimension or basis_vector >> dimension:
                raise ValueError(
                    "GF(2) basis contains a coordinate outside the quotient dimension."
                )

        images = [0] * dimension
        quotient_index = 0
        for coordinate in range(dimension):
            if coordinate not in self._basis_by_pivot:
                images[coordinate] = 1 << quotient_index
                quotient_index += 1

        # Each echelon vector has only coordinates below its highest pivot, so
        # increasing pivot order guarantees every required image is available.
        for pivot in sorted(self._basis_by_pivot):
            remainder = self._basis_by_pivot[pivot] ^ (1 << pivot)
            image = 0
            while remainder:
                lowest_bit = remainder & -remainder
                coordinate = lowest_bit.bit_length() - 1
                image ^= images[coordinate]
                remainder ^= lowest_bit
            images[pivot] = image
        return tuple(images)


def _projective_top_quotient_mask_at_sink(
    quotient_coordinate_images: Sequence[int],
    sink: GridPoint,
    source_points: tuple[GridPoint, ...],
    p0_indices_by_grade: Mapping[GridPoint, Sequence[int]],
    candidate_source_mask: Optional[int] = None,
    eligible_p0_events: Optional[
        Callable[[int, int], Sequence[tuple[int, int, int]]]
    ] = None,
) -> int:
    """Return sources whose associated-top class can survive at ``sink``.

    For each comparable source ``a``, this tests whether adding the exact
    ``P_0(a)`` block increases the rank of
    ``im(alpha(sink)) + span(P_0(c): c < a)``. The relation span has already
    been quotiented out of every coordinate image. Sources are grouped along
    the smaller coordinate family and swept along the other coordinate, so
    the strict-lower-grade quotient basis is insertion-only inside each group.
    """

    full_source_mask = (1 << len(source_points)) - 1
    compatible_mask = (
        full_source_mask
        if candidate_source_mask is None
        else candidate_source_mask & full_source_mask
    )
    comparable_sources = tuple(
        (source_index, source)
        for source_index, source in enumerate(source_points)
        if (compatible_mask >> source_index) & 1 and _leq(source, sink)
    )
    if not comparable_sources:
        return compatible_mask

    distinct_x = len({source[0] for _source_index, source in comparable_sources})
    distinct_y = len({source[1] for _source_index, source in comparable_sources})
    fixed_axis = 0 if distinct_x <= distinct_y else 1
    sweep_axis = 1 - fixed_axis
    source_groups: dict[int, list[tuple[int, GridPoint]]] = {}
    for source_index, source in comparable_sources:
        source_groups.setdefault(source[fixed_axis], []).append(
            (source_index, source)
        )

    if eligible_p0_events is None:
        raise ValueError("eligible_p0_events is required for top-quotient sweeps.")
    for fixed_coordinate, group_sources in source_groups.items():
        basis = _GF2IncrementalRank()
        eligible_p0 = eligible_p0_events(
            fixed_axis,
            fixed_coordinate,
        )
        cursor = 0
        for source_index, source in sorted(
            group_sources,
            key=lambda item: item[1][sweep_axis],
        ):
            sweep_coordinate = source[sweep_axis]
            while (
                cursor < len(eligible_p0)
                and eligible_p0[cursor][0] < sweep_coordinate
            ):
                basis.add(quotient_coordinate_images[eligible_p0[cursor][2]])
                cursor += 1

            equal_end = cursor
            while (
                equal_end < len(eligible_p0)
                and eligible_p0[equal_end][0] == sweep_coordinate
            ):
                _p0_sweep, p0_fixed, p0_index = eligible_p0[equal_end]
                if p0_fixed < fixed_coordinate:
                    basis.add(quotient_coordinate_images[p0_index])
                equal_end += 1

            exact_indices = p0_indices_by_grade.get(source, ())
            if not exact_indices or all(
                basis.contains(quotient_coordinate_images[p0_index])
                for p0_index in exact_indices
            ):
                compatible_mask &= ~(1 << source_index)

            # Exact P_0(source) belongs to the lower-grade space for every
            # later source in this fixed-coordinate sweep.
            for p0_index in exact_indices:
                basis.add(quotient_coordinate_images[p0_index])
            cursor = equal_end

    return compatible_mask


def build_projective_top_to_sink_index(
    presentation: ProjectivePresentationData,
    source_points: Iterable[GridPoint],
    sink_points: Iterable[GridPoint],
) -> ProjectiveTopToSinkIndex:
    """Build the associated-top survival necessary-condition index over GF(2).

    For a comparable pair ``a <= b``, the bit is cleared exactly when
    ``E_a`` is contained in ``im(alpha(b)) + L_<a``, where ``E_a`` is spanned
    by all ``P_0`` coordinates born exactly at ``a`` and ``L_<a`` by the
    coordinates born at grades ``c <= a, c != a``. If an interval summand has
    source ``a`` and contains ``b``, its associated-top quotient at ``b`` must
    be nonzero; consequently this containment is a rigorous one-sided zero
    certificate. Passing the test is necessary, not sufficient.

    The presentation must describe actual relations of the module. Minimality
    is not required for safety, but every sparse entry must define a
    homogeneous projective map. This implementation deliberately supports only
    GF(2), matching the bit-vector rank routines used by the multiplicity code.
    """

    if presentation.field != "GF(2)":
        raise ValueError(
            "Projective top-to-sink pruning currently supports GF(2), got "
            f"{presentation.field}."
        )
    normalized_sources = _normalize_points(source_points)
    normalized_sinks = _normalize_points(sink_points)
    presentation_source_points = tuple(sorted(set(presentation.p0_grades)))
    if normalized_sources != presentation_source_points:
        raise ValueError(
            "Projective top-to-sink source points must equal the distinct P_0 grades."
        )
    for sink in normalized_sinks:
        if not presentation.bounds.contains(sink):
            raise ValueError(
                f"Projective top-to-sink sink {sink} lies outside {presentation.bounds}."
            )

    p0_indices_by_grade: dict[GridPoint, tuple[int, ...]] = {}
    mutable_p0_indices: dict[GridPoint, list[int]] = {}
    for p0_index, grade in enumerate(presentation.p0_grades):
        mutable_p0_indices.setdefault(grade, []).append(p0_index)
    p0_indices_by_grade = {
        grade: tuple(indices)
        for grade, indices in mutable_p0_indices.items()
    }

    column_masks = _column_row_masks(presentation.matrix_columns)
    for p1_index, rows in enumerate(presentation.matrix_columns):
        p1_grade = presentation.p1_grades[p1_index]
        for p0_index in rows:
            p0_grade = presentation.p0_grades[p0_index]
            if not _leq(p0_grade, p1_grade):
                raise ValueError(
                    "Projective top-to-sink pruning requires homogeneous matrix "
                    f"entries, but P_1 grade {p1_grade} maps to P_0 grade {p0_grade}."
                )

    p0_events_by_fixed_axis = (
        tuple(
            sorted(
                (grade[1], grade[0], p0_index)
                for p0_index, grade in enumerate(presentation.p0_grades)
            )
        ),
        tuple(
            sorted(
                (grade[0], grade[1], p0_index)
                for p0_index, grade in enumerate(presentation.p0_grades)
            )
        ),
    )
    eligible_p0_cache: dict[
        tuple[int, int],
        tuple[tuple[int, int, int], ...],
    ] = {}
    cached_reference_count = 0

    def eligible_p0_events(
        fixed_axis: int,
        fixed_coordinate: int,
    ) -> tuple[tuple[int, int, int], ...]:
        nonlocal cached_reference_count
        cache_key = (fixed_axis, fixed_coordinate)
        cached = eligible_p0_cache.get(cache_key)
        if cached is not None:
            return cached
        eligible = tuple(
            event
            for event in p0_events_by_fixed_axis[fixed_axis]
            if event[1] <= fixed_coordinate
        )
        if (
            cached_reference_count + len(eligible)
            <= _PROJECTIVE_TOP_TO_SINK_CACHE_MAX_REFERENCES
        ):
            eligible_p0_cache[cache_key] = eligible
            cached_reference_count += len(eligible)
        return eligible

    compatible_masks_by_sink: dict[GridPoint, int] = {}

    def record_mask(sink: GridPoint, relation_basis: _GF2IncrementalRank) -> None:
        # The relation-only condition is much cheaper and is a subset of the
        # strong top-quotient failures.  On large presentations it eliminates
        # most sources before the lower-grade sweeps below.
        weak_survivor_mask = (1 << len(normalized_sources)) - 1
        for source_index, source in enumerate(normalized_sources):
            if not _leq(source, sink):
                continue
            if all(
                relation_basis.contains(1 << p0_index)
                for p0_index in p0_indices_by_grade[source]
            ):
                weak_survivor_mask &= ~(1 << source_index)
        if not any(
            (weak_survivor_mask >> source_index) & 1
            and _leq(source, sink)
            for source_index, source in enumerate(normalized_sources)
        ):
            compatible_masks_by_sink[sink] = weak_survivor_mask
            return

        quotient_images = relation_basis.quotient_coordinate_images(
            len(presentation.p0_grades)
        )
        compatible_masks_by_sink[sink] = _projective_top_quotient_mask_at_sink(
            quotient_images,
            sink,
            normalized_sources,
            p0_indices_by_grade,
            candidate_source_mask=weak_survivor_mask,
            eligible_p0_events=eligible_p0_events,
        )

    # Along the top and right boundaries the evaluated relation spaces are
    # nested. Reusing one incremental alpha basis avoids rebuilding the same
    # elimination state for every boundary sink. Interior sinks use the exact
    # generic fallback below.
    max_x, max_y = presentation.bounds.max_grade
    top_sinks = tuple(
        sink for sink in normalized_sinks
        if sink[1] == max_y
    )
    right_sinks = tuple(
        sink for sink in normalized_sinks
        if sink[0] == max_x and sink[1] != max_y
    )
    interior_sinks = tuple(
        sink for sink in normalized_sinks
        if sink[1] != max_y and sink[0] != max_x
    )

    top_columns = sorted(
        (grade[0], column_masks[p1_index])
        for p1_index, grade in enumerate(presentation.p1_grades)
    )
    relation_basis = _GF2IncrementalRank()
    column_cursor = 0
    for sink in top_sinks:
        while (
            column_cursor < len(top_columns)
            and top_columns[column_cursor][0] <= sink[0]
        ):
            relation_basis.add(top_columns[column_cursor][1])
            column_cursor += 1
        record_mask(sink, relation_basis)

    right_columns = sorted(
        (grade[1], column_masks[p1_index])
        for p1_index, grade in enumerate(presentation.p1_grades)
    )
    relation_basis = _GF2IncrementalRank()
    column_cursor = 0
    for sink in right_sinks:
        while (
            column_cursor < len(right_columns)
            and right_columns[column_cursor][0] <= sink[1]
        ):
            relation_basis.add(right_columns[column_cursor][1])
            column_cursor += 1
        record_mask(sink, relation_basis)

    for sink in interior_sinks:
        relation_basis = _GF2IncrementalRank()
        for p1_index, p1_grade in enumerate(presentation.p1_grades):
            if _leq(p1_grade, sink):
                relation_basis.add(column_masks[p1_index])
        record_mask(sink, relation_basis)

    return ProjectiveTopToSinkIndex(
        source_points=normalized_sources,
        sink_points=normalized_sinks,
        compatible_source_masks_by_sink=tuple(
            compatible_masks_by_sink[sink]
            for sink in normalized_sinks
        ),
    )


def _default_output_path(projective_txt: PathLike) -> Path:
    path = Path(projective_txt)
    suffix = ".finite_grid.projective_resolution.txt"
    name = path.name
    prefix = name[: -len(suffix)] if name.endswith(suffix) else path.stem
    return Path("outputs") / "interval_candidates" / f"{prefix}.interval_candidates.txt"


def _format_point_plain(point: GridPoint) -> str:
    return f"{point[0]} {point[1]}"


def _format_point(point: GridPoint) -> str:
    return f"({point[0]}, {point[1]})"


def _format_points(points: Sequence[GridPoint]) -> str:
    if not points:
        return "-"
    return " ".join(_format_point(point) for point in points)


def _format_point_column_ranges(points: Sequence[GridPoint]) -> str:
    if not points:
        return "-"
    by_x: dict[int, list[int]] = {}
    for x_coord, y_coord in _normalize_points(points):
        by_x.setdefault(x_coord, []).append(y_coord)

    parts = []
    for x_coord in sorted(by_x):
        y_values = sorted(set(by_x[x_coord]))
        ranges = []
        start = previous = y_values[0]
        for y_coord in y_values[1:]:
            if y_coord == previous + 1:
                previous = y_coord
                continue
            ranges.append((start, previous))
            start = previous = y_coord
        ranges.append((start, previous))
        formatted_ranges = ",".join(
            str(left) if left == right else f"{left}-{right}"
            for left, right in ranges
        )
        parts.append(f"{x_coord}:{formatted_ranges}")
    return " ".join(parts)
