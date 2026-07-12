"""Streaming grade analysis tools for scc2020 chain-complex files.

The functions in this module are intentionally lightweight: they parse only the
grade coordinates at the start of each scc2020 data row and do not materialize
boundary matrices.  This makes them suitable for large complexes where the file
is much larger than available memory.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import random
import tempfile
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional, Sequence, Union


PathLike = Union[str, Path]
Grade = tuple[float, float]
DEFAULT_QUANTILES = (0.5, 0.9, 0.95, 0.99, 0.995, 0.999, 0.9995, 0.9999)
DEFAULT_PROGRESSIVE_ALPHA_QUANTILES = (0.99, 0.995, 0.999, 0.9995, 0.9999)
DEFAULT_X_CUTOFF_STRATEGY = "quantile"


@dataclass(frozen=True)
class Scc2020StreamHeader:
    """Header metadata needed for streaming scc2020 grade records."""

    path: Path
    num_parameters: int
    sizes: tuple[int, ...]
    field: str
    reverse_coordinates: tuple[int, ...]
    header_end_line: int

    @property
    def max_dim(self) -> int:
        return len(self.sizes) - 1

    @property
    def expected_data_lines_with_final_block(self) -> int:
        return sum(self.sizes)

    @property
    def expected_data_lines_without_final_block(self) -> int:
        return sum(self.sizes[:-1])

    def dim_for_data_index(self, data_index: int) -> Optional[int]:
        """Return the chain dimension for a zero-based data-row index."""
        offset = 0
        for block_index, block_size in enumerate(self.sizes):
            if data_index < offset + block_size:
                return self.max_dim - block_index
            offset += block_size
        return None

    def to_dict(self) -> dict:
        return {
            "path": str(self.path),
            "num_parameters": self.num_parameters,
            "sizes_high_to_low": list(self.sizes),
            "field": self.field,
            "reverse_coordinates": list(self.reverse_coordinates),
            "header_end_line": self.header_end_line,
            "max_dim": self.max_dim,
            "expected_data_lines_with_final_block": self.expected_data_lines_with_final_block,
            "expected_data_lines_without_final_block": self.expected_data_lines_without_final_block,
        }


@dataclass(frozen=True)
class AxisSummary:
    """Streaming statistics for one grade coordinate."""

    count: int
    finite_count: int
    nonfinite_count: int
    minimum: Optional[float]
    maximum: Optional[float]
    positive_count: int
    nonpositive_count: int
    quantiles: dict[str, float]
    sample_count: int
    exact_quantiles: bool
    sample: tuple[float, ...] = field(default_factory=tuple, repr=False)

    def to_dict(self, *, include_sample: bool = False) -> dict:
        data = {
            "count": self.count,
            "finite_count": self.finite_count,
            "nonfinite_count": self.nonfinite_count,
            "min": self.minimum,
            "max": self.maximum,
            "positive_count": self.positive_count,
            "nonpositive_count": self.nonpositive_count,
            "quantiles": self.quantiles,
            "sample_count": self.sample_count,
            "exact_quantiles": self.exact_quantiles,
        }
        if include_sample:
            data["sample"] = list(self.sample)
        return data


@dataclass(frozen=True)
class GradeDimensionSummary:
    """Grade statistics for one chain dimension C_dim."""

    dim: int
    count: int
    x: AxisSummary
    y: AxisSummary

    def to_dict(self, *, include_samples: bool = False) -> dict:
        return {
            "dim": self.dim,
            "label": f"C_{self.dim}",
            "count": self.count,
            "x": self.x.to_dict(include_sample=include_samples),
            "y": self.y.to_dict(include_sample=include_samples),
        }


@dataclass(frozen=True)
class GradeScanResult:
    """Streaming grade scan result for one scc2020 file."""

    path: Path
    header: Scc2020StreamHeader
    dimensions: tuple[GradeDimensionSummary, ...]
    overall: GradeDimensionSummary
    data_lines_seen: int
    warnings: tuple[str, ...]

    def by_dim(self) -> dict[int, GradeDimensionSummary]:
        return {summary.dim: summary for summary in self.dimensions}

    def to_dict(self, *, include_samples: bool = False) -> dict:
        return {
            "path": str(self.path),
            "header": self.header.to_dict(),
            "data_lines_seen": self.data_lines_seen,
            "warnings": list(self.warnings),
            "dimensions": [
                summary.to_dict(include_samples=include_samples)
                for summary in self.dimensions
            ],
            "overall": self.overall.to_dict(include_samples=include_samples),
        }


@dataclass(frozen=True)
class BigradeBettiResult:
    """Betti numbers for the subcomplex present at one bigrade."""

    path: Path
    x_cutoff: float
    y_cutoff: float
    included_sizes: tuple[int, ...]
    boundary_ranks: tuple[int, ...]
    betti_numbers: tuple[int, ...]
    reduced_betti_numbers: tuple[int, ...]
    field: str

    def reduced_homology_vanishes(self, degrees: Sequence[int]) -> bool:
        return all(self.reduced_betti_numbers[degree] == 0 for degree in degrees)

    def to_dict(self) -> dict:
        return {
            "path": str(self.path),
            "x_cutoff": self.x_cutoff,
            "y_cutoff": self.y_cutoff,
            "included_sizes": {
                f"C_{dim}": size for dim, size in enumerate(self.included_sizes)
            },
            "boundary_ranks": {
                f"d_{dim}": rank
                for dim, rank in enumerate(self.boundary_ranks)
                if dim > 0
            },
            "betti_numbers": {
                f"H_{dim}": betti
                for dim, betti in enumerate(self.betti_numbers)
            },
            "reduced_betti_numbers": {
                f"reduced_H_{dim}": betti
                for dim, betti in enumerate(self.reduced_betti_numbers)
            },
            "field": self.field,
        }


@dataclass(frozen=True)
class TopRowHomologyCutoffCheck:
    """Reduced-homology check at ``(alpha quantile, f_max)``."""

    path: Path
    alpha_quantile: float
    alpha_cutoff: float
    f_max: float
    degrees: tuple[int, ...]
    betti_result: BigradeBettiResult
    reduced_homology_vanishes: bool
    quantile_is_exact: bool
    tail_counts_above_cutoff: dict[str, int]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "path": str(self.path),
            "alpha_quantile": self.alpha_quantile,
            "alpha_cutoff": self.alpha_cutoff,
            "f_max": self.f_max,
            "degrees": [f"H_{degree}" for degree in self.degrees],
            "reduced_homology_vanishes": self.reduced_homology_vanishes,
            "quantile_is_exact": self.quantile_is_exact,
            "tail_counts_above_cutoff": self.tail_counts_above_cutoff,
            "betti_at_cutoff_bigrade": self.betti_result.to_dict(),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ProgressiveHomologyCutoffResult:
    """First alpha quantile whose ``(alpha_cutoff, f_max)`` reduced homology vanishes."""

    path: Path
    degrees: tuple[int, ...]
    selected: Optional[TopRowHomologyCutoffCheck]
    checks: tuple[TopRowHomologyCutoffCheck, ...]

    @property
    def found(self) -> bool:
        return self.selected is not None

    def to_dict(self) -> dict:
        return {
            "path": str(self.path),
            "degrees": [f"H_{degree}" for degree in self.degrees],
            "found": self.found,
            "selected": self.selected.to_dict() if self.selected else None,
            "checks": [check.to_dict() for check in self.checks],
        }


@dataclass(frozen=True)
class SubsampledGrid:
    """Coarse monotone axes for later compression-grid reduction."""

    x_values: tuple[float, ...]
    y_values: tuple[float, ...]
    x_mode: str
    y_mode: str
    x_cutoff: Optional[float]
    y_cutoff: Optional[float]
    source_path: Optional[Path] = None
    x_cutoff_strategy: Optional[str] = None
    x_cutoff_quantile: Optional[float] = None
    x_quantile_method: Optional[str] = None
    y_transform: str = "identity"
    y_transform_reference: Optional[float] = None

    @property
    def n(self) -> int:
        return len(self.x_values) - 1

    @property
    def m(self) -> int:
        return len(self.y_values) - 1

    def compress_grade(self, grade: Grade, *, overflow: str = "raise") -> Optional[tuple[int, int]]:
        """Map a grade to the first sampled grid point above it.

        ``overflow`` controls grades above the sampled range:
        - ``"raise"`` raises a ValueError.
        - ``"clip"`` maps to the last coordinate.
        - ``"drop"`` returns None.
        """
        return compress_grade_to_grid(grade, self, overflow=overflow)

    def to_dict(self) -> dict:
        return {
            "source_path": str(self.source_path) if self.source_path else None,
            "x_values": list(self.x_values),
            "y_values": list(self.y_values),
            "n": self.n,
            "m": self.m,
            "x_mode": self.x_mode,
            "y_mode": self.y_mode,
            "x_cutoff": self.x_cutoff,
            "y_cutoff": self.y_cutoff,
            "x_cutoff_strategy": self.x_cutoff_strategy,
            "x_cutoff_quantile": self.x_cutoff_quantile,
            "x_quantile_method": self.x_quantile_method,
            "y_transform": self.y_transform,
            "y_transform_reference": self.y_transform_reference,
        }


@dataclass(frozen=True)
class Scc2020ReproduceResult:
    """Summary of an scc2020 reproduction against a sampled grid."""

    input_path: Path
    output_path: Path
    grid: SubsampledGrid
    original_sizes: tuple[int, ...]
    reproduced_sizes: tuple[int, ...]
    grade_mode: str
    flip_x: bool
    flip_y: bool
    superlevel_y: bool
    y_transform_reference: Optional[float]
    field: str

    def to_dict(self) -> dict:
        return {
            "input_path": str(self.input_path),
            "output_path": str(self.output_path),
            "grid": self.grid.to_dict(),
            "original_sizes_high_to_low": list(self.original_sizes),
            "reproduced_sizes_high_to_low": list(self.reproduced_sizes),
            "grade_mode": self.grade_mode,
            "flip_x": self.flip_x,
            "flip_y": self.flip_y,
            "superlevel_y": self.superlevel_y,
            "y_transform_reference": self.y_transform_reference,
            "field": self.field,
        }


class _ReservoirSampler:
    def __init__(self, capacity: int, seed: int) -> None:
        self.capacity = max(0, int(capacity))
        self.random = random.Random(seed)
        self.seen = 0
        self.sample: list[float] = []

    def update(self, value: float) -> None:
        self.seen += 1
        if self.capacity == 0:
            return
        if len(self.sample) < self.capacity:
            self.sample.append(value)
            return
        replacement_index = self.random.randrange(self.seen)
        if replacement_index < self.capacity:
            self.sample[replacement_index] = value


class _AxisAccumulator:
    def __init__(self, sample_size: int, seed: int) -> None:
        self.count = 0
        self.finite_count = 0
        self.nonfinite_count = 0
        self.minimum = math.inf
        self.maximum = -math.inf
        self.positive_count = 0
        self.nonpositive_count = 0
        self.sampler = _ReservoirSampler(sample_size, seed)

    def update(self, value: float) -> None:
        self.count += 1
        if not math.isfinite(value):
            self.nonfinite_count += 1
            return
        self.finite_count += 1
        if value < self.minimum:
            self.minimum = value
        if value > self.maximum:
            self.maximum = value
        if value > 0:
            self.positive_count += 1
        else:
            self.nonpositive_count += 1
        self.sampler.update(value)

    def summary(self, quantiles: Sequence[float], *, keep_sample: bool = False) -> AxisSummary:
        sample = tuple(sorted(self.sampler.sample))
        return AxisSummary(
            count=self.count,
            finite_count=self.finite_count,
            nonfinite_count=self.nonfinite_count,
            minimum=None if self.finite_count == 0 else self.minimum,
            maximum=None if self.finite_count == 0 else self.maximum,
            positive_count=self.positive_count,
            nonpositive_count=self.nonpositive_count,
            quantiles={
                _format_quantile_key(q): _sample_quantile(sample, q)
                for q in quantiles
                if sample
            },
            sample_count=len(sample),
            exact_quantiles=len(sample) == self.finite_count,
            sample=sample if keep_sample else (),
        )


class _DimAccumulator:
    def __init__(self, dim: int, sample_size: int, seed: int) -> None:
        self.dim = dim
        self.count = 0
        self.x = _AxisAccumulator(sample_size, seed + 1009 * (dim + 1))
        self.y = _AxisAccumulator(sample_size, seed + 2003 * (dim + 1))

    def update(self, x_value: float, y_value: float) -> None:
        self.count += 1
        self.x.update(x_value)
        self.y.update(y_value)

    def summary(self, quantiles: Sequence[float], *, keep_samples: bool = False) -> GradeDimensionSummary:
        return GradeDimensionSummary(
            dim=self.dim,
            count=self.count,
            x=self.x.summary(quantiles, keep_sample=keep_samples),
            y=self.y.summary(quantiles, keep_sample=keep_samples),
        )


def read_scc2020_stream_header(path: PathLike) -> Scc2020StreamHeader:
    """Read scc2020 header metadata without loading the data blocks."""
    source_path = Path(path)
    lines = _meaningful_lines(source_path)

    for line_number, content in lines:
        if content == "scc2020":
            break
    else:
        raise ValueError(f"{source_path} is not an scc2020 file.")

    num_line_number, num_line = next(lines, (None, None))
    if num_line_number is None or num_line is None:
        raise ValueError(f"{source_path} has no parameter-count line.")
    num_parameters = int(num_line)

    field = "GF(2)"
    reverse_coordinates: tuple[int, ...] = ()
    sizes: Optional[tuple[int, ...]] = None
    header_end_line = num_line_number

    for line_number, content in lines:
        if content.startswith("--"):
            reverse_coordinates, field = _parse_header_option(
                content,
                reverse_coordinates=reverse_coordinates,
                field=field,
                num_parameters=num_parameters,
            )
            header_end_line = line_number
            continue
        sizes = tuple(int(token) for token in content.split())
        header_end_line = line_number
        break

    if sizes is None:
        raise ValueError(f"{source_path} has no generator-size line.")
    if not sizes:
        raise ValueError(f"{source_path} has an empty generator-size line.")

    for line_number, content in lines:
        if not content.startswith("--"):
            break
        reverse_coordinates, field = _parse_header_option(
            content,
            reverse_coordinates=reverse_coordinates,
            field=field,
            num_parameters=num_parameters,
        )
        header_end_line = line_number

    return Scc2020StreamHeader(
        path=source_path,
        num_parameters=num_parameters,
        sizes=sizes,
        field=field,
        reverse_coordinates=reverse_coordinates,
        header_end_line=header_end_line,
    )


def iter_scc2020_grade_records(
    path: PathLike,
    *,
    dims: Optional[Sequence[int]] = None,
    coordinate_indices: tuple[int, int] = (0, 1),
) -> Iterator[tuple[int, float, float]]:
    """Yield ``(dim, x, y)`` grade records from an scc2020 file.

    The dimension is inferred from the header generator sizes, so the parser
    does not depend on optional comments such as ``# Boundary C_2 -> C_1``.
    """
    source_path = Path(path)
    header = read_scc2020_stream_header(source_path)
    requested_dims = set(dims) if dims is not None else None
    data_index = 0

    for line_number, content in _meaningful_lines(source_path):
        if line_number <= header.header_end_line:
            continue
        dim = header.dim_for_data_index(data_index)
        data_index += 1
        if dim is None:
            continue
        if requested_dims is not None and dim not in requested_dims:
            continue
        yield dim, *_parse_grade_pair(content, header, coordinate_indices)


def scan_scc2020_grades(
    path: PathLike,
    *,
    dims: Optional[Sequence[int]] = None,
    coordinate_indices: tuple[int, int] = (0, 1),
    sample_size: int = 200_000,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    keep_samples: bool = False,
    seed: int = 1729,
) -> GradeScanResult:
    """Stream an scc2020 file and summarize grade-coordinate distributions."""
    source_path = Path(path)
    header = read_scc2020_stream_header(source_path)
    requested_dims = set(dims) if dims is not None else set(range(header.max_dim + 1))
    accumulators = {
        dim: _DimAccumulator(dim, sample_size, seed)
        for dim in sorted(requested_dims)
    }
    overall = _DimAccumulator(-1, sample_size, seed + 999_983)
    warnings: list[str] = []
    data_index = 0

    for line_number, content in _meaningful_lines(source_path):
        if line_number <= header.header_end_line:
            continue
        dim = header.dim_for_data_index(data_index)
        data_index += 1
        if dim is None:
            warnings.append(f"Line {line_number}: data row exceeds header-declared generator sizes.")
            continue
        if dim not in accumulators:
            continue
        try:
            x_value, y_value = _parse_grade_pair(content, header, coordinate_indices)
        except ValueError as exc:
            warnings.append(f"Line {line_number}: {exc}")
            continue
        accumulators[dim].update(x_value, y_value)
        overall.update(x_value, y_value)

    if data_index not in {
        header.expected_data_lines_with_final_block,
        header.expected_data_lines_without_final_block,
    }:
        warnings.append(
            "Data line count does not match header sizes: "
            f"got {data_index}, expected {header.expected_data_lines_without_final_block} "
            f"without final C_0 grades or {header.expected_data_lines_with_final_block} with them."
        )

    dimensions = tuple(
        accumulator.summary(quantiles, keep_samples=keep_samples)
        for accumulator in accumulators.values()
    )
    return GradeScanResult(
        path=source_path,
        header=header,
        dimensions=dimensions,
        overall=overall.summary(quantiles, keep_samples=keep_samples),
        data_lines_seen=data_index,
        warnings=tuple(warnings),
    )


def suggest_alpha_cutoffs(
    path: PathLike,
    *,
    dims: Optional[Sequence[int]] = None,
    quantiles: Sequence[float] = (0.99, 0.995, 0.999, 0.9999),
    sample_size: int = 200_000,
    count_tails: bool = True,
    seed: int = 1729,
) -> dict:
    """Estimate alpha cutoff candidates and optionally count exact tail sizes."""
    header = read_scc2020_stream_header(path)
    alpha_dims = tuple(dims) if dims is not None else tuple(range(1, header.max_dim + 1))
    scan = scan_scc2020_grades(
        path,
        dims=alpha_dims,
        sample_size=sample_size,
        quantiles=quantiles,
        keep_samples=False,
        seed=seed,
    )
    candidate_values = {
        key: value
        for key, value in scan.overall.x.quantiles.items()
        if math.isfinite(value)
    }

    tail_counts_by_cutoff: dict[float, dict[str, int]] = {}
    if count_tails and candidate_values:
        tail_counts_by_cutoff = count_axis_values_above(
            path,
            cutoffs=tuple(candidate_values.values()),
            axis="x",
            dims=alpha_dims,
        )

    candidates = []
    for key, cutoff in candidate_values.items():
        counts_for_cutoff = tail_counts_by_cutoff.get(cutoff, {})
        total_above = counts_for_cutoff.get("overall")
        fraction_above = None
        if total_above is not None and scan.overall.count:
            fraction_above = total_above / scan.overall.count
        candidates.append(
            {
                "quantile": key,
                "cutoff": cutoff,
                "count_above": total_above,
                "fraction_above": fraction_above,
                "counts_above_by_dim": counts_for_cutoff,
            }
        )

    return {
        "path": str(Path(path)),
        "alpha_coordinate": "x",
        "dims": [f"C_{dim}" for dim in alpha_dims],
        "sample_size": sample_size,
        "quantiles_are_exact": scan.overall.x.exact_quantiles,
        "overall_alpha": scan.overall.x.to_dict(),
        "per_dim_alpha": {
            f"C_{summary.dim}": summary.x.to_dict()
            for summary in scan.dimensions
        },
        "candidates": candidates,
        "warnings": list(scan.warnings),
    }


def count_axis_values_above(
    path: PathLike,
    *,
    cutoffs: Sequence[float],
    axis: str = "x",
    dims: Optional[Sequence[int]] = None,
) -> dict[float, dict[str, int]]:
    """Count exact numbers of grade records with one coordinate above cutoffs."""
    if axis not in {"x", "y"}:
        raise ValueError("axis must be 'x' or 'y'.")
    requested_dims = set(dims) if dims is not None else None
    sorted_cutoffs = tuple(sorted(set(float(cutoff) for cutoff in cutoffs)))
    counts = {cutoff: {"overall": 0} for cutoff in sorted_cutoffs}

    for dim, x_value, y_value in iter_scc2020_grade_records(path, dims=dims):
        if requested_dims is not None and dim not in requested_dims:
            continue
        value = x_value if axis == "x" else y_value
        for cutoff in sorted_cutoffs:
            if value <= cutoff:
                continue
            counts[cutoff]["overall"] += 1
            dim_label = f"C_{dim}"
            counts[cutoff][dim_label] = counts[cutoff].get(dim_label, 0) + 1
    return counts


def betti_at_bigrade(
    path: PathLike,
    *,
    x_cutoff: float,
    y_cutoff: float,
) -> BigradeBettiResult:
    """Compute GF(2) Betti numbers for the subcomplex at one bigrade.

    This is intended for occasional cutoff checks.  It streams the file twice:
    once to mark included generators and once to rank the restricted boundary
    matrices.  The rank routine uses Python integer bitsets, which is exact but
    not intended as a high-throughput replacement for 2pac on very large files.
    """
    source_path = Path(path)
    header = read_scc2020_stream_header(source_path)
    if header.num_parameters != 2:
        raise ValueError("betti_at_bigrade currently supports exactly two parameters.")
    if header.field != "GF(2)":
        raise ValueError(f"Only GF(2) is supported, got {header.field}.")

    size_by_dim = _sizes_low_to_high(header)
    included_by_dim = [bytearray(size) for size in size_by_dim]
    seen_by_dim = [0 for _ in size_by_dim]
    data_index = 0

    for line_number, content in _meaningful_lines(source_path):
        if line_number <= header.header_end_line:
            continue
        dim = header.dim_for_data_index(data_index)
        data_index += 1
        if dim is None:
            continue
        local_index = seen_by_dim[dim]
        seen_by_dim[dim] += 1
        x_value, y_value = _parse_grade_pair(content, header, (0, 1))
        if x_value <= x_cutoff and y_value <= y_cutoff:
            included_by_dim[dim][local_index] = 1

    if seen_by_dim[0] != size_by_dim[0]:
        raise ValueError(
            "betti_at_bigrade requires a complete scc2020 file with final C_0 grades."
        )

    row_maps = [_restricted_index_map(flags) for flags in included_by_dim]
    included_sizes = tuple(sum(flags) for flags in included_by_dim)
    boundary_columns: list[list[tuple[int, ...]]] = [
        [] for _ in range(header.max_dim + 1)
    ]

    seen_by_dim = [0 for _ in size_by_dim]
    data_index = 0
    for line_number, content in _meaningful_lines(source_path):
        if line_number <= header.header_end_line:
            continue
        dim = header.dim_for_data_index(data_index)
        data_index += 1
        if dim is None:
            continue
        local_index = seen_by_dim[dim]
        seen_by_dim[dim] += 1
        if dim == 0 or not included_by_dim[dim][local_index]:
            continue
        restricted_rows = []
        target_map = row_maps[dim - 1]
        for row in _parse_boundary_rows(content, header):
            mapped_row = target_map[row]
            if mapped_row >= 0:
                restricted_rows.append(mapped_row)
        boundary_columns[dim].append(tuple(sorted(set(restricted_rows))))

    boundary_ranks = [0 for _ in range(header.max_dim + 2)]
    for dim in range(1, header.max_dim + 1):
        boundary_ranks[dim] = _rank_gf2_columns(boundary_columns[dim])

    betti_numbers = []
    for dim in range(header.max_dim + 1):
        betti_numbers.append(
            included_sizes[dim] - boundary_ranks[dim] - boundary_ranks[dim + 1]
        )
    reduced_betti_numbers = list(betti_numbers)
    if reduced_betti_numbers:
        reduced_betti_numbers[0] = max(reduced_betti_numbers[0] - 1, 0)

    return BigradeBettiResult(
        path=source_path,
        x_cutoff=float(x_cutoff),
        y_cutoff=float(y_cutoff),
        included_sizes=included_sizes,
        boundary_ranks=tuple(boundary_ranks[: header.max_dim + 1]),
        betti_numbers=tuple(betti_numbers),
        reduced_betti_numbers=tuple(reduced_betti_numbers),
        field=header.field,
    )


def check_top_row_reduced_homology_at_alpha_quantile(
    path: PathLike,
    *,
    alpha_quantile: float = 0.9,
    degrees: Optional[Sequence[int]] = None,
    sample_size: int = 200_000,
    seed: int = 1729,
) -> TopRowHomologyCutoffCheck:
    """Check whether reduced homology vanishes at one ``(alpha_q, f_max)`` bigrade.

    The alpha quantile is computed from positive-dimensional simplices
    ``C_1, ..., C_max``.  The f value is the maximum second grade over the full
    complex.  This gives a cheap single-candidate cutoff test; it does not
    compute persistent homology along the whole top f-row.
    """
    source_path = Path(path)
    header = read_scc2020_stream_header(source_path)
    alpha_dims = tuple(range(1, header.max_dim + 1))
    quantile_key = _format_quantile_key(alpha_quantile)

    alpha_scan = scan_scc2020_grades(
        source_path,
        dims=alpha_dims,
        sample_size=sample_size,
        quantiles=(alpha_quantile,),
        seed=seed,
    )
    if quantile_key not in alpha_scan.overall.x.quantiles:
        raise ValueError(f"Could not compute alpha quantile {alpha_quantile}.")
    alpha_cutoff = alpha_scan.overall.x.quantiles[quantile_key]

    full_scan = scan_scc2020_grades(
        source_path,
        sample_size=sample_size,
        quantiles=(),
        seed=seed,
    )
    if full_scan.overall.y.maximum is None:
        raise ValueError("Could not determine f_max from an empty complex.")
    f_max = full_scan.overall.y.maximum

    betti = betti_at_bigrade(
        source_path,
        x_cutoff=alpha_cutoff,
        y_cutoff=f_max,
    )
    tail_counts = count_axis_values_above(
        source_path,
        cutoffs=(alpha_cutoff,),
        axis="x",
        dims=alpha_dims,
    )[alpha_cutoff]
    requested_degrees = _resolve_homology_degrees(header, degrees)
    reduced_vanishes = betti.reduced_homology_vanishes(requested_degrees)

    return TopRowHomologyCutoffCheck(
        path=source_path,
        alpha_quantile=float(alpha_quantile),
        alpha_cutoff=alpha_cutoff,
        f_max=f_max,
        degrees=requested_degrees,
        betti_result=betti,
        reduced_homology_vanishes=reduced_vanishes,
        quantile_is_exact=alpha_scan.overall.x.exact_quantiles,
        tail_counts_above_cutoff=tail_counts,
        warnings=tuple(alpha_scan.warnings + full_scan.warnings),
    )


def find_progressive_top_row_homology_cutoff(
    path: PathLike,
    *,
    alpha_quantiles: Sequence[float] = DEFAULT_PROGRESSIVE_ALPHA_QUANTILES,
    degrees: Optional[Sequence[int]] = None,
    sample_size: int = 200_000,
    seed: int = 1729,
) -> ProgressiveHomologyCutoffResult:
    """Try alpha quantiles until reduced homology vanishes at ``(alpha_q, f_max)``."""
    if not alpha_quantiles:
        raise ValueError("alpha_quantiles must contain at least one quantile.")
    source_path = Path(path)
    header = read_scc2020_stream_header(source_path)
    alpha_dims = tuple(range(1, header.max_dim + 1))
    requested_degrees = _resolve_homology_degrees(header, degrees)

    alpha_scan = scan_scc2020_grades(
        source_path,
        dims=alpha_dims,
        sample_size=sample_size,
        quantiles=tuple(alpha_quantiles),
        seed=seed,
    )
    full_scan = scan_scc2020_grades(
        source_path,
        sample_size=sample_size,
        quantiles=(),
        seed=seed,
    )
    if full_scan.overall.y.maximum is None:
        raise ValueError("Could not determine f_max from an empty complex.")
    f_max = full_scan.overall.y.maximum
    common_warnings = tuple(alpha_scan.warnings + full_scan.warnings)

    checks: list[TopRowHomologyCutoffCheck] = []
    selected: Optional[TopRowHomologyCutoffCheck] = None
    for alpha_quantile in alpha_quantiles:
        quantile_key = _format_quantile_key(alpha_quantile)
        if quantile_key not in alpha_scan.overall.x.quantiles:
            raise ValueError(f"Could not compute alpha quantile {alpha_quantile}.")
        alpha_cutoff = alpha_scan.overall.x.quantiles[quantile_key]
        betti = betti_at_bigrade(
            source_path,
            x_cutoff=alpha_cutoff,
            y_cutoff=f_max,
        )
        tail_counts = count_axis_values_above(
            source_path,
            cutoffs=(alpha_cutoff,),
            axis="x",
            dims=alpha_dims,
        )[alpha_cutoff]
        reduced_vanishes = betti.reduced_homology_vanishes(requested_degrees)
        check = TopRowHomologyCutoffCheck(
            path=source_path,
            alpha_quantile=float(alpha_quantile),
            alpha_cutoff=alpha_cutoff,
            f_max=f_max,
            degrees=requested_degrees,
            betti_result=betti,
            reduced_homology_vanishes=reduced_vanishes,
            quantile_is_exact=alpha_scan.overall.x.exact_quantiles,
            tail_counts_above_cutoff=tail_counts,
            warnings=common_warnings,
        )
        checks.append(check)
        if reduced_vanishes:
            selected = check
            break

    return ProgressiveHomologyCutoffResult(
        path=source_path,
        degrees=requested_degrees,
        selected=selected,
        checks=tuple(checks),
    )


def estimate_alpha_quantile_cutoff(
    path: PathLike,
    *,
    alpha_quantile: float = 0.99,
    dims: Optional[Sequence[int]] = None,
    sample_size: int = 200_000,
    seed: int = 1729,
) -> float:
    """Estimate an alpha/rips cutoff directly from one x-axis quantile.

    Unlike ``find_progressive_top_row_homology_cutoff``, this does not compute
    Betti numbers.  It is intended for very large scc2020 files where the
    homology-aware cutoff check is too expensive.
    """
    source_path = Path(path)
    header = read_scc2020_stream_header(source_path)
    alpha_dims = tuple(dims) if dims is not None else tuple(range(1, header.max_dim + 1))
    quantile_key = _format_quantile_key(alpha_quantile)
    scan = scan_scc2020_grades(
        source_path,
        dims=alpha_dims,
        sample_size=sample_size,
        quantiles=(alpha_quantile,),
        seed=seed,
    )
    if quantile_key not in scan.overall.x.quantiles:
        raise ValueError(f"Could not compute alpha quantile {alpha_quantile}.")
    return scan.overall.x.quantiles[quantile_key]


def exact_alpha_quantile_cutoff(
    path: PathLike,
    *,
    alpha_quantile: float = 0.99,
    dims: Optional[Sequence[int]] = None,
    temp_dir: Optional[PathLike] = None,
) -> float:
    """Compute an exact alpha/rips quantile over all finite records.

    The default dimensions are positive chain dimensions ``C_1,...,C_k``.
    Values are written to a temporary ``float64`` memmap file and sorted there,
    avoiding a Python list of hundreds of millions of float objects.
    """
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("exact alpha quantiles require numpy.") from exc

    source_path = Path(path)
    header = read_scc2020_stream_header(source_path)
    alpha_dims = tuple(dims) if dims is not None else tuple(range(1, header.max_dim + 1))
    if not alpha_dims:
        raise ValueError("Exact alpha quantile needs at least one chain dimension.")
    for dim in alpha_dims:
        if dim < 0 or dim > header.max_dim:
            raise ValueError(f"Chain dimension C_{dim} is outside 0..{header.max_dim}.")

    size_by_dim = _sizes_low_to_high(header)
    expected_values = sum(size_by_dim[dim] for dim in alpha_dims)
    if expected_values <= 0:
        raise ValueError("No alpha values are available for the requested dimensions.")

    temp_parent = Path(temp_dir) if temp_dir is not None else source_path.parent
    temp_parent.mkdir(parents=True, exist_ok=True)
    temp_file = tempfile.NamedTemporaryFile(
        prefix=f"{source_path.stem}.alpha_quantile.",
        suffix=".float64.tmp",
        dir=temp_parent,
        delete=False,
    )
    temp_path = Path(temp_file.name)
    temp_file.close()

    values = None
    try:
        values = np.memmap(temp_path, dtype="float64", mode="w+", shape=(expected_values,))
        count = 0
        for _dim, x_value, _y_value in iter_scc2020_grade_records(source_path, dims=alpha_dims):
            if math.isfinite(x_value):
                values[count] = x_value
                count += 1
        values.flush()
        del values
        values = None

        if count == 0:
            raise ValueError("No finite alpha values are available for the requested dimensions.")
        if count < expected_values:
            with temp_path.open("r+b") as handle:
                handle.truncate(count * 8)

        values = np.memmap(temp_path, dtype="float64", mode="r+", shape=(count,))
        values.sort()
        if alpha_quantile <= 0:
            cutoff = float(values[0])
        elif alpha_quantile >= 1:
            cutoff = float(values[count - 1])
        else:
            position = alpha_quantile * (count - 1)
            lower_index = int(math.floor(position))
            upper_index = int(math.ceil(position))
            if lower_index == upper_index:
                cutoff = float(values[lower_index])
            else:
                weight = position - lower_index
                cutoff = float(values[lower_index]) * (1.0 - weight) + float(values[upper_index]) * weight
        return _normalize_float(cutoff)
    finally:
        if values is not None:
            del values
        temp_path.unlink(missing_ok=True)


def build_subsampled_grid(
    path: PathLike,
    *,
    dims: Optional[Sequence[int]] = None,
    x_mode: str = "all",
    y_mode: str = "all",
    x_step: Optional[int] = None,
    x_count: Optional[int] = None,
    y_step: Optional[int] = None,
    y_count: Optional[int] = None,
    x_cutoff: Optional[float] = None,
    x_auto_cutoff: bool = True,
    x_cutoff_strategy: str = DEFAULT_X_CUTOFF_STRATEGY,
    x_cutoff_quantiles: Sequence[float] = DEFAULT_PROGRESSIVE_ALPHA_QUANTILES,
    x_quantile_method: str = "sample",
    x_cutoff_degrees: Optional[Sequence[int]] = None,
    include_x_tail: bool = False,
    y_cutoff: Optional[float] = None,
    superlevel_y: bool = False,
    sample_size: int = 200_000,
    seed: int = 1729,
    exact_quantile_temp_dir: Optional[PathLike] = None,
) -> SubsampledGrid:
    """Build coarse x/y axes from observed grade coordinates."""
    observed_modes = {"all", "step", "count"}
    source_path = Path(path)
    resolved_x_cutoff = x_cutoff
    resolved_x_cutoff_strategy: Optional[str] = "manual" if x_cutoff is not None else None
    resolved_x_cutoff_quantile: Optional[float] = None

    if x_mode not in observed_modes:
        raise ValueError("x_mode must be one of: all, step, count.")
    if y_mode not in observed_modes:
        raise ValueError("y_mode must be one of: all, step, count.")
    if x_cutoff_strategy not in {"quantile", "homology"}:
        raise ValueError("x_cutoff_strategy must be one of: quantile, homology.")
    if x_quantile_method not in {"sample", "exact"}:
        raise ValueError("x_quantile_method must be one of: sample, exact.")

    if x_auto_cutoff and x_cutoff is None:
        if not x_cutoff_quantiles:
            raise ValueError("x_cutoff_quantiles must contain at least one quantile.")
        if x_cutoff_strategy == "homology":
            cutoff_result = find_progressive_top_row_homology_cutoff(
                source_path,
                alpha_quantiles=x_cutoff_quantiles,
                degrees=x_cutoff_degrees,
                sample_size=sample_size,
                seed=seed,
            )
            if cutoff_result.selected is None:
                raise ValueError("Automatic x cutoff was not found for the requested homology degrees.")
            resolved_x_cutoff = cutoff_result.selected.alpha_cutoff
            resolved_x_cutoff_quantile = cutoff_result.selected.alpha_quantile
        else:
            alpha_quantile = float(x_cutoff_quantiles[0])
            if x_quantile_method == "exact":
                resolved_x_cutoff = exact_alpha_quantile_cutoff(
                    source_path,
                    alpha_quantile=alpha_quantile,
                    dims=dims,
                    temp_dir=exact_quantile_temp_dir,
                )
            else:
                resolved_x_cutoff = estimate_alpha_quantile_cutoff(
                    source_path,
                    alpha_quantile=alpha_quantile,
                    dims=dims,
                    sample_size=sample_size,
                    seed=seed,
                )
            resolved_x_cutoff_quantile = alpha_quantile
        resolved_x_cutoff_strategy = x_cutoff_strategy

    # User-controlled x-axis sampling is by observed alpha/rips values.  If a
    # cutoff is used, the sampled axis ends at the effective cutoff unless an
    # explicit tail bin is requested.
    x_values = build_observed_sampled_axis_from_scc2020(
        source_path,
        axis="x",
        mode=x_mode,
        step=x_step,
        count=x_count,
        dims=dims,
        cutoff=resolved_x_cutoff,
        include_tail=include_x_tail,
    )

    y_transform_reference = None
    if superlevel_y:
        superlevel = compute_superlevel_y_grades(source_path)
        y_transform_reference = superlevel["reference"]
        y_values = build_observed_sampled_axis_from_values_by_dim(
            superlevel["values_by_dim"],
            mode=y_mode,
            step=y_step,
            count=y_count,
            dims=dims,
            cutoff=y_cutoff,
            include_tail=False,
        )
    else:
        # User-controlled y-axis sampling is by observed function values, not by
        # artificial numeric interpolation between f_min and f_max.
        y_values = build_observed_sampled_axis_from_scc2020(
            source_path,
            axis="y",
            mode=y_mode,
            step=y_step,
            count=y_count,
            dims=dims,
            cutoff=y_cutoff,
            include_tail=False,
        )
    return SubsampledGrid(
        x_values=x_values,
        y_values=y_values,
        x_mode=x_mode,
        y_mode=y_mode,
        x_cutoff=resolved_x_cutoff,
        y_cutoff=y_cutoff,
        source_path=source_path,
        x_cutoff_strategy=resolved_x_cutoff_strategy,
        x_cutoff_quantile=resolved_x_cutoff_quantile,
        x_quantile_method=x_quantile_method if resolved_x_cutoff_strategy == "quantile" else None,
        y_transform="superlevel" if superlevel_y else "identity",
        y_transform_reference=y_transform_reference,
    )


def compute_superlevel_y_grades(path: PathLike) -> dict[str, object]:
    """Compute legal superlevel-y grades from an scc2020 function filtration.

    The input function-alpha/function-rips files use sublevel y-grades: a
    simplex is born at the maximum vertex f-value.  A simple sign flip of those
    grades is not a valid filtered chain complex.  For a superlevel filtration
    where high f appears first, vertices get ``f_max - f(v)`` and each
    positive-dimensional generator gets the maximum transformed y-grade of its
    boundary faces.  Equivalently, a simplex is born at
    ``f_max - min_vertex_f``.
    """
    source_path = Path(path)
    header = read_scc2020_stream_header(source_path)
    if header.num_parameters != 2:
        raise ValueError("superlevel-y currently supports exactly two parameters.")
    if header.field != "GF(2)":
        raise ValueError(f"Only GF(2) is supported, got {header.field}.")

    size_by_dim = _sizes_low_to_high(header)
    values_by_dim: list[array] = [array("d") for _ in size_by_dim]

    c0_values = array("d", [0.0]) * size_by_dim[0]
    seen_by_dim = [0 for _ in size_by_dim]
    data_index = 0
    for line_number, content in _meaningful_lines(source_path):
        if line_number <= header.header_end_line:
            continue
        dim = header.dim_for_data_index(data_index)
        data_index += 1
        if dim is None:
            continue
        local_index = seen_by_dim[dim]
        seen_by_dim[dim] += 1
        if dim == 0:
            _x_value, y_value = _parse_grade_pair(content, header, (0, 1))
            c0_values[local_index] = y_value

    if seen_by_dim[0] != size_by_dim[0]:
        raise ValueError("superlevel-y requires a complete file with final C_0 grades.")
    if not c0_values:
        raise ValueError("superlevel-y requires at least one C_0 generator.")

    f_max = max(c0_values)
    for index, value in enumerate(c0_values):
        c0_values[index] = _normalize_float(f_max - value)
    values_by_dim[0] = c0_values

    for current_dim in range(1, header.max_dim + 1):
        previous_values = values_by_dim[current_dim - 1]
        current_values = array("d", [0.0]) * size_by_dim[current_dim]
        seen_by_dim = [0 for _ in size_by_dim]
        data_index = 0
        for line_number, content in _meaningful_lines(source_path):
            if line_number <= header.header_end_line:
                continue
            dim = header.dim_for_data_index(data_index)
            data_index += 1
            if dim is None:
                continue
            local_index = seen_by_dim[dim]
            seen_by_dim[dim] += 1
            if dim != current_dim:
                continue
            rows = _parse_boundary_rows(content, header)
            if not rows:
                raise ValueError(
                    f"C_{current_dim} generator {local_index + 1} has empty boundary; "
                    "cannot infer a superlevel-y grade from faces."
                )
            current_values[local_index] = _normalize_float(max(previous_values[row] for row in rows))
        if seen_by_dim[current_dim] != size_by_dim[current_dim]:
            raise ValueError(
                f"Expected {size_by_dim[current_dim]} C_{current_dim} generators, "
                f"seen {seen_by_dim[current_dim]}."
            )
        values_by_dim[current_dim] = current_values

    return {
        "values_by_dim": tuple(values_by_dim),
        "reference": _normalize_float(f_max),
    }


def collect_distinct_axis_values(
    path: PathLike,
    *,
    axis: str,
    dims: Optional[Sequence[int]] = None,
    cutoff: Optional[float] = None,
    max_values: Optional[int] = None,
) -> tuple[float, ...]:
    """Return sorted distinct observed values from one grade coordinate."""
    if axis not in {"x", "y"}:
        raise ValueError("axis must be 'x' or 'y'.")
    values: set[float] = set()
    for _dim, x_value, y_value in iter_scc2020_grade_records(path, dims=dims):
        value = x_value if axis == "x" else y_value
        if cutoff is not None and value > cutoff:
            continue
        values.add(_normalize_float(value))
        if max_values is not None and len(values) > max_values:
            raise ValueError(
                f"Observed {axis}-axis has more than {max_values} distinct values."
            )
    if not values:
        raise ValueError(f"No observed {axis}-axis values were found.")
    return tuple(sorted(values))


def build_observed_sampled_axis_from_scc2020(
    path: PathLike,
    *,
    axis: str,
    mode: str,
    step: Optional[int] = None,
    count: Optional[int] = None,
    dims: Optional[Sequence[int]] = None,
    cutoff: Optional[float] = None,
    include_tail: bool = False,
) -> tuple[float, ...]:
    """Subsample observed scc2020 grade values, optionally with a tail bin.

    If ``cutoff`` is provided, only observed values ``<= cutoff`` are sampled
    and the effective cutoff is used as the axis maximum.  In ``count`` mode,
    the cutoff counts toward the requested number of coordinates, so
    ``count=2048`` yields indices ``0..2047`` with the cutoff at index 2047.
    When ``include_tail`` is true, the original observed maximum is appended
    after the cutoff as a tail/full coordinate.
    """
    all_values = collect_distinct_axis_values(path, axis=axis, dims=dims)
    if cutoff is None:
        values_for_sampling = all_values
        effective_cutoff = None
    else:
        effective_cutoff = min(float(cutoff), all_values[-1])
        values_for_sampling = tuple(value for value in all_values if value <= effective_cutoff)
        if not values_for_sampling:
            raise ValueError(
                f"No observed {axis}-axis values are <= cutoff {effective_cutoff}."
            )

    selected = build_user_sampled_axis(
        values_for_sampling,
        mode=mode,
        step=step,
        count=count,
    )
    if effective_cutoff is not None and selected[-1] < effective_cutoff:
        normalized_cutoff = _normalize_float(effective_cutoff)
        if mode == "count" and count is not None and len(selected) >= count:
            selected = selected[:-1] + (normalized_cutoff,)
        else:
            selected = selected + (normalized_cutoff,)
    if include_tail and effective_cutoff is not None and all_values[-1] > selected[-1]:
        selected = selected + (all_values[-1],)
    return selected


def build_observed_sampled_axis_from_values_by_dim(
    values_by_dim: Sequence[Sequence[float]],
    *,
    mode: str,
    step: Optional[int] = None,
    count: Optional[int] = None,
    dims: Optional[Sequence[int]] = None,
    cutoff: Optional[float] = None,
    include_tail: bool = False,
) -> tuple[float, ...]:
    """Subsample an axis from already computed grade values."""
    requested_dims = set(dims) if dims is not None else set(range(len(values_by_dim)))
    values: set[float] = set()
    for dim in requested_dims:
        if dim < 0 or dim >= len(values_by_dim):
            raise ValueError(f"Chain dimension C_{dim} is outside 0..{len(values_by_dim) - 1}.")
        for value in values_by_dim[dim]:
            values.add(_normalize_float(float(value)))
    if not values:
        raise ValueError("No observed y-axis values were found.")

    all_values = tuple(sorted(values))
    if cutoff is None:
        values_for_sampling = all_values
        effective_cutoff = None
    else:
        effective_cutoff = min(float(cutoff), all_values[-1])
        values_for_sampling = tuple(value for value in all_values if value <= effective_cutoff)
        if not values_for_sampling:
            raise ValueError(f"No observed y-axis values are <= cutoff {effective_cutoff}.")

    selected = build_user_sampled_axis(
        values_for_sampling,
        mode=mode,
        step=step,
        count=count,
    )
    if effective_cutoff is not None and selected[-1] < effective_cutoff:
        normalized_cutoff = _normalize_float(effective_cutoff)
        if mode == "count" and count is not None and len(selected) >= count:
            selected = selected[:-1] + (normalized_cutoff,)
        else:
            selected = selected + (normalized_cutoff,)
    if include_tail and effective_cutoff is not None and all_values[-1] > selected[-1]:
        selected = selected + (all_values[-1],)
    return selected


def build_user_sampled_axis(
    observed_values: Sequence[float],
    *,
    mode: str,
    step: Optional[int] = None,
    count: Optional[int] = None,
) -> tuple[float, ...]:
    """Subsample sorted observed values while preserving observed min and max.

    ``mode='all'`` keeps every observed value.

    ``mode='step'`` means index stride: ``step=3`` keeps observed values at
    indices 0, 3, 6, ... plus the final observed value.
    The step is therefore a positive integer, with ``step=1`` preserving every
    observed value.

    ``mode='count'`` keeps approximately ``count`` observed values, evenly
    spaced by index, including the first and final observed values.
    """
    values = tuple(sorted(set(_normalize_float(float(value)) for value in observed_values)))
    if not values:
        raise ValueError("observed_values must contain at least one value.")
    for value in values:
        if not math.isfinite(value):
            raise ValueError("Observed axis values must be finite.")
    if len(values) == 1:
        return values

    if mode == "all":
        selected = list(values)
    elif mode == "step":
        if step is None or step < 1:
            raise ValueError("step mode requires an integer step >= 1.")
        # Always append the final observed value so the sampled axis preserves
        # the original coordinate maximum even when the stride does not land on it.
        selected = list(values[::step])
        if selected[-1] != values[-1]:
            selected.append(values[-1])
    elif mode == "count":
        if count is None or count < 2:
            raise ValueError("count mode requires count >= 2.")
        if len(values) <= count:
            selected = list(values)
        else:
            indices = {
                round(index * (len(values) - 1) / (count - 1))
                for index in range(count)
            }
            indices.add(0)
            indices.add(len(values) - 1)
            selected = [values[index] for index in sorted(indices)]
    else:
        raise ValueError("mode must be one of: all, step, count.")

    return tuple(selected)


def compress_grade_to_grid(
    grade: Grade,
    grid: SubsampledGrid,
    *,
    overflow: str = "raise",
) -> Optional[tuple[int, int]]:
    """Compress a grade to sampled grid coordinates with order preservation."""
    if overflow not in {"raise", "clip", "drop"}:
        raise ValueError("overflow must be one of: raise, clip, drop.")
    x_index = _axis_index(grade[0], grid.x_values, overflow=overflow)
    if x_index is None:
        return None
    y_index = _axis_index(grade[1], grid.y_values, overflow=overflow)
    if y_index is None:
        return None
    return x_index, y_index


def load_subsampled_grid(path: PathLike) -> SubsampledGrid:
    """Load a grid JSON written by the ``grid`` CLI subcommand."""
    source = Path(path)
    data = json.loads(source.read_text(encoding="utf-8"))
    return SubsampledGrid(
        x_values=tuple(float(value) for value in data["x_values"]),
        y_values=tuple(float(value) for value in data["y_values"]),
        x_mode=str(data.get("x_mode", "unknown")),
        y_mode=str(data.get("y_mode", "unknown")),
        x_cutoff=data.get("x_cutoff"),
        y_cutoff=data.get("y_cutoff"),
        source_path=Path(data["source_path"]) if data.get("source_path") else None,
        x_cutoff_strategy=data.get("x_cutoff_strategy"),
        x_cutoff_quantile=data.get("x_cutoff_quantile"),
        x_quantile_method=data.get("x_quantile_method"),
        y_transform=str(data.get("y_transform", "identity")),
        y_transform_reference=data.get("y_transform_reference"),
    )


def default_filtered_scc2020_path(
    input_path: PathLike,
    grid: SubsampledGrid,
    *,
    output_dir: Optional[PathLike] = None,
    flip_x: bool = False,
    flip_y: bool = False,
    superlevel_y: bool = False,
) -> Path:
    """Return a non-overwriting default output name such as ``*.cutoff_subx.scc2020.txt``."""
    source = Path(input_path)
    directory = Path(output_dir) if output_dir is not None else source.parent
    base_name, suffix = _split_scc2020_name(source.name)

    parts = []
    if grid.x_cutoff is not None:
        parts.append("cutoff")
    if grid.y_cutoff is not None:
        parts.append("cutoffy")
    if grid.x_mode in {"step", "count"}:
        parts.append("subx")
    if grid.y_mode in {"step", "count"}:
        parts.append("suby")
    if flip_x:
        parts.append("flipx")
    if flip_y:
        parts.append("flipy")
    if superlevel_y or grid.y_transform == "superlevel":
        parts.append("supery")
    if not parts:
        parts.append("filtered")

    tag = "_".join(parts)
    return directory / f"{base_name}.{tag}{suffix}"


def _split_scc2020_name(name: str) -> tuple[str, str]:
    if name.endswith(".scc2020.txt"):
        return name[: -len(".scc2020.txt")], ".scc2020.txt"
    if name.endswith(".scc2020"):
        return name[: -len(".scc2020")], ".scc2020"
    if name.endswith(".txt"):
        return name[: -len(".txt")], ".scc2020.txt"
    return name, ".scc2020.txt"


def reproduce_scc2020_with_grid(
    input_path: PathLike,
    output_path: PathLike,
    grid: SubsampledGrid,
    *,
    grade_mode: str = "auto",
    flip_x: bool = False,
    flip_y: bool = False,
    superlevel_y: bool = False,
) -> Scc2020ReproduceResult:
    """Reproduce a filtered/regraded scc2020 file against a sampled grid.

    ``grade_mode='identity'`` keeps original grades for retained simplices.
    ``grade_mode='ceil'`` maps each retained grade coordinate to the first
    sampled grid value above it.  The default ``grade_mode='auto'`` chooses
    ``ceil`` when either axis was subsampled by ``step`` or ``count``, and
    ``identity`` for cutoff-only grids.

    The retained subcomplex is determined by the sampled grid maxima: generators
    with ``x <= grid.x_values[-1]`` and ``y <= grid.y_values[-1]`` are kept, and
    boundary indices are rebuilt for the resulting submatrix.
    """
    source = Path(input_path)
    destination = Path(output_path)
    if source.resolve() == destination.resolve():
        raise ValueError("Refusing to overwrite the input scc2020 file; choose a different output path.")
    resolved_grade_mode = _resolve_reproduce_grade_mode(grade_mode, grid)
    header = read_scc2020_stream_header(source)
    if header.num_parameters != 2:
        raise ValueError("reproduce_scc2020_with_grid currently supports exactly two parameters.")
    if header.field != "GF(2)":
        raise ValueError(f"Only GF(2) is supported, got {header.field}.")
    resolved_superlevel_y = bool(superlevel_y or grid.y_transform == "superlevel")
    if resolved_superlevel_y and flip_y:
        raise ValueError("Use either superlevel_y or flip_y, not both.")
    if grid.y_transform not in {"identity", "superlevel"}:
        raise ValueError(f"Unknown grid y_transform: {grid.y_transform!r}.")
    if superlevel_y and grid.y_transform == "identity":
        raise ValueError("The grid was built for identity y grades; rebuild it with --superlevel-y.")

    x_max = grid.x_values[-1]
    y_max = grid.y_values[-1]
    superlevel: Optional[dict[str, object]] = None
    superlevel_y_by_dim: Optional[tuple[Sequence[float], ...]] = None
    y_transform_reference = grid.y_transform_reference
    if resolved_superlevel_y:
        superlevel = compute_superlevel_y_grades(source)
        superlevel_y_by_dim = superlevel["values_by_dim"]  # type: ignore[assignment]
        y_transform_reference = float(superlevel["reference"])
    size_by_dim = _sizes_low_to_high(header)
    included_by_dim = [bytearray(size) for size in size_by_dim]
    index_maps = [array("q", [-1]) * size for size in size_by_dim]
    new_counts = [0 for _ in size_by_dim]
    seen_by_dim = [0 for _ in size_by_dim]
    data_index = 0

    for line_number, content in _meaningful_lines(source):
        if line_number <= header.header_end_line:
            continue
        dim = header.dim_for_data_index(data_index)
        data_index += 1
        if dim is None:
            continue
        local_index = seen_by_dim[dim]
        seen_by_dim[dim] += 1
        x_value, y_value = _parse_grade_pair(content, header, (0, 1))
        if superlevel_y_by_dim is not None:
            y_value = float(superlevel_y_by_dim[dim][local_index])
        if x_value <= x_max and y_value <= y_max:
            included_by_dim[dim][local_index] = 1
            index_maps[dim][local_index] = new_counts[dim]
            new_counts[dim] += 1

    if seen_by_dim[0] != size_by_dim[0]:
        raise ValueError("reproduce_scc2020_with_grid requires a complete file with final C_0 grades.")

    reproduced_sizes_high_to_low = tuple(new_counts[dim] for dim in range(header.max_dim, -1, -1))
    destination.parent.mkdir(parents=True, exist_ok=True)

    seen_by_dim = [0 for _ in size_by_dim]
    data_index = 0
    with destination.open("w", encoding="utf-8") as out:
        out.write("scc2020\n")
        out.write("2\n")
        out.write(" ".join(str(size) for size in reproduced_sizes_high_to_low) + "\n")
        out.write(f"--field {header.field}\n")
        out.write("# reproduced_by: scc2020_grade_tools.reproduce_scc2020_with_grid\n")
        out.write(f"# grade_mode: {resolved_grade_mode}\n")
        out.write(f"# grid_x_max: {_format_coordinate(x_max)}\n")
        out.write(f"# grid_y_max: {_format_coordinate(y_max)}\n")
        if flip_x:
            out.write("# transform: flip_x\n")
        if flip_y:
            out.write("# transform: flip_y\n")
        if resolved_superlevel_y:
            out.write("# transform: superlevel_y\n")
            out.write(f"# y_transform_reference: {_format_coordinate(float(y_transform_reference))}\n")

        for line_number, content in _meaningful_lines(source):
            if line_number <= header.header_end_line:
                continue
            dim = header.dim_for_data_index(data_index)
            data_index += 1
            if dim is None:
                continue
            local_index = seen_by_dim[dim]
            seen_by_dim[dim] += 1
            if not included_by_dim[dim][local_index]:
                continue

            grade = _parse_grade_pair(content, header, (0, 1))
            if superlevel_y_by_dim is not None:
                grade = (grade[0], float(superlevel_y_by_dim[dim][local_index]))
            output_grade = _reproduce_grade(grade, grid, grade_mode=resolved_grade_mode, flip_x=flip_x, flip_y=flip_y)
            if dim == 0:
                out.write(_format_grade(output_grade) + "\n")
                continue

            restricted_rows = []
            row_map = index_maps[dim - 1]
            for row in _parse_boundary_rows(content, header):
                mapped_row = row_map[row]
                if mapped_row < 0:
                    raise ValueError(
                        f"Boundary row {row + 1} of C_{dim} generator {local_index + 1} "
                        "was excluded; cutoff did not define a subcomplex."
                    )
                restricted_rows.append(mapped_row + 1)
            out.write(_format_grade(output_grade) + " ;")
            if restricted_rows:
                out.write(" " + " ".join(str(row) for row in sorted(set(restricted_rows))))
            out.write("\n")

    return Scc2020ReproduceResult(
        input_path=source,
        output_path=destination,
        grid=grid,
        original_sizes=header.sizes,
        reproduced_sizes=reproduced_sizes_high_to_low,
        grade_mode=resolved_grade_mode,
        flip_x=flip_x,
        flip_y=flip_y,
        superlevel_y=resolved_superlevel_y,
        y_transform_reference=y_transform_reference,
        field=header.field,
    )


def write_scan_tsv(results: Sequence[GradeScanResult], path: PathLike) -> Path:
    """Write a compact TSV with per-dimension ranges and sample quantiles."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    quantile_keys = sorted(
        {
            key
            for result in results
            for summary in (*result.dimensions, result.overall)
            for key in set(summary.x.quantiles) | set(summary.y.quantiles)
        }
    )
    with out.open("w", encoding="utf-8") as handle:
        handle.write(
            "file\tdim\tcount\tx_min\tx_max\ty_min\ty_max\tx_sample_count\ty_sample_count"
        )
        for key in quantile_keys:
            handle.write(f"\tx_{key}\ty_{key}")
        handle.write("\n")
        for result in results:
            for summary in (*result.dimensions, result.overall):
                handle.write(
                    f"{result.path.name}\t{summary.dim if summary.dim >= 0 else 'overall'}"
                    f"\t{summary.count}\t{_tsv_number(summary.x.minimum)}"
                    f"\t{_tsv_number(summary.x.maximum)}\t{_tsv_number(summary.y.minimum)}"
                    f"\t{_tsv_number(summary.y.maximum)}\t{summary.x.sample_count}"
                    f"\t{summary.y.sample_count}"
                )
                for key in quantile_keys:
                    handle.write(
                        f"\t{_tsv_number(summary.x.quantiles.get(key))}"
                        f"\t{_tsv_number(summary.y.quantiles.get(key))}"
                    )
                handle.write("\n")
    return out


def write_json(data: object, path: PathLike) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def _meaningful_lines(path: Path) -> Iterator[tuple[int, str]]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            content = raw_line.partition("#")[0].strip()
            if content:
                yield line_number, content


def _parse_header_option(
    line: str,
    *,
    reverse_coordinates: tuple[int, ...],
    field: str,
    num_parameters: int,
) -> tuple[tuple[int, ...], str]:
    tokens = line.split()
    if not tokens:
        return reverse_coordinates, field
    if tokens[0] == "--reverse":
        coordinates = tuple(int(token) for token in tokens[1:])
        for coordinate in coordinates:
            if coordinate < 1 or coordinate > num_parameters:
                raise ValueError(f"--reverse coordinate {coordinate} is outside 1..{num_parameters}.")
        return coordinates, field
    if tokens[0] == "--field":
        return reverse_coordinates, " ".join(tokens[1:])
    return reverse_coordinates, field


def _parse_grade_pair(
    line: str,
    header: Scc2020StreamHeader,
    coordinate_indices: tuple[int, int],
) -> tuple[float, float]:
    for coordinate_index in coordinate_indices:
        if coordinate_index < 0 or coordinate_index >= header.num_parameters:
            raise ValueError(
                f"Coordinate index {coordinate_index} is outside "
                f"0..{header.num_parameters - 1} for this scc2020 file."
            )
    tokens = line.replace(";", " ; ").split()
    if len(tokens) < header.num_parameters:
        raise ValueError(
            f"Expected at least {header.num_parameters} grade coordinates, got {line!r}."
        )
    values = [
        _parse_coordinate(tokens[index])
        for index in coordinate_indices
    ]
    reversed_indices = {coordinate - 1 for coordinate in header.reverse_coordinates}
    if coordinate_indices[0] in reversed_indices:
        values[0] = -values[0]
    if coordinate_indices[1] in reversed_indices:
        values[1] = -values[1]
    return values[0], values[1]


def _parse_boundary_rows(line: str, header: Scc2020StreamHeader) -> tuple[int, ...]:
    tokens = line.replace(";", " ; ").split()
    entries = tokens[header.num_parameters :]
    if entries and entries[0] == ";":
        entries = entries[1:]

    rows: set[int] = set()
    for entry in entries:
        if entry == ";":
            continue
        row_token, separator, coeff_token = entry.partition(":")
        row = int(row_token) - 1
        coeff = int(coeff_token) if separator else 1
        if coeff % 2:
            if row in rows:
                rows.remove(row)
            else:
                rows.add(row)
    return tuple(sorted(rows))


def _parse_coordinate(token: str) -> float:
    lowered = token.lower()
    if lowered in {"inf", "+inf", "infinity", "+infinity"}:
        return math.inf
    if lowered in {"-inf", "-infinity"}:
        return -math.inf
    return float(token)


def _sizes_low_to_high(header: Scc2020StreamHeader) -> tuple[int, ...]:
    return tuple(header.sizes[header.max_dim - dim] for dim in range(header.max_dim + 1))


def _resolve_homology_degrees(
    header: Scc2020StreamHeader,
    degrees: Optional[Sequence[int]],
) -> tuple[int, ...]:
    if degrees is None:
        return tuple(range(header.max_dim))
    resolved = tuple(int(degree) for degree in degrees)
    for degree in resolved:
        if degree < 0 or degree > header.max_dim:
            raise ValueError(f"Homology degree H_{degree} is outside 0..{header.max_dim}.")
    return resolved


def _restricted_index_map(flags: bytearray) -> list[int]:
    mapping = [-1] * len(flags)
    next_index = 0
    for old_index, is_included in enumerate(flags):
        if is_included:
            mapping[old_index] = next_index
            next_index += 1
    return mapping


def _rank_gf2_columns(columns: Sequence[Sequence[int]]) -> int:
    basis: dict[int, int] = {}
    for column in columns:
        bitset = 0
        for row in column:
            bitset ^= 1 << row
        while bitset:
            pivot = bitset.bit_length() - 1
            if pivot in basis:
                bitset ^= basis[pivot]
            else:
                basis[pivot] = bitset
                break
    return len(basis)


def _sample_quantile(sorted_sample: Sequence[float], q: float) -> float:
    if not sorted_sample:
        raise ValueError("Cannot compute a quantile of an empty sample.")
    if q <= 0:
        return sorted_sample[0]
    if q >= 1:
        return sorted_sample[-1]
    position = q * (len(sorted_sample) - 1)
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))
    if lower_index == upper_index:
        return sorted_sample[lower_index]
    weight = position - lower_index
    return sorted_sample[lower_index] * (1.0 - weight) + sorted_sample[upper_index] * weight


def _format_quantile_key(q: float) -> str:
    text = f"{q:.8f}".rstrip("0").rstrip(".")
    return f"q{text}"


def _axis_index(value: float, axis_values: Sequence[float], *, overflow: str) -> Optional[int]:
    index = bisect.bisect_left(axis_values, value)
    if index < len(axis_values):
        return index
    if overflow == "clip":
        return len(axis_values) - 1
    if overflow == "drop":
        return None
    raise ValueError(f"Grade coordinate {value} is above sampled axis maximum {axis_values[-1]}.")


def _reproduce_grade(
    grade: Grade,
    grid: SubsampledGrid,
    *,
    grade_mode: str,
    flip_x: bool,
    flip_y: bool,
) -> Grade:
    if grade_mode == "identity":
        x_value, y_value = grade
    elif grade_mode == "ceil":
        x_value = _ceil_to_axis(grade[0], grid.x_values)
        y_value = _ceil_to_axis(grade[1], grid.y_values)
    else:
        raise AssertionError(f"Unknown grade mode: {grade_mode}")
    if flip_x:
        x_value = -x_value
    if flip_y:
        y_value = -y_value
    return (_normalize_float(x_value), _normalize_float(y_value))


def _resolve_reproduce_grade_mode(grade_mode: str, grid: SubsampledGrid) -> str:
    if grade_mode == "auto":
        if grid.x_mode in {"step", "count"} or grid.y_mode in {"step", "count"}:
            return "ceil"
        return "identity"
    if grade_mode in {"identity", "ceil"}:
        return grade_mode
    raise ValueError("grade_mode must be one of: auto, identity, ceil.")


def _ceil_to_axis(value: float, axis_values: Sequence[float]) -> float:
    index = bisect.bisect_left(axis_values, value)
    if index >= len(axis_values):
        raise ValueError(f"Grade coordinate {value} is above sampled axis maximum {axis_values[-1]}.")
    return axis_values[index]


def _format_grade(grade: Grade) -> str:
    return f"{_format_coordinate(grade[0])} {_format_coordinate(grade[1])}"


def _format_coordinate(value: float) -> str:
    normalized = _normalize_float(value)
    if normalized == 0:
        normalized = 0.0
    return f"{normalized:.17g}"


def _normalize_float(value: float) -> float:
    if float(value).is_integer():
        return float(int(value))
    return float(value)


def _tsv_number(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{value:.17g}"


def _parse_float_list(text: str) -> tuple[float, ...]:
    return tuple(float(part) for part in text.split(",") if part)


def _parse_int_list(text: Optional[str]) -> Optional[tuple[int, ...]]:
    if text is None or text == "":
        return None
    return tuple(int(part) for part in text.split(",") if part)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    summary_parser = subparsers.add_parser("summary", help="stream grade ranges and quantiles")
    summary_parser.add_argument("paths", nargs="+", type=Path)
    summary_parser.add_argument("--dims", help="comma-separated chain dimensions, e.g. 1,2,3")
    summary_parser.add_argument("--sample-size", type=int, default=200_000)
    summary_parser.add_argument("--quantiles", default=",".join(str(q) for q in DEFAULT_QUANTILES))
    summary_parser.add_argument("--json", type=Path, help="write full JSON summary")
    summary_parser.add_argument("--tsv", type=Path, help="write compact TSV summary")

    cutoff_parser = subparsers.add_parser("cutoffs", help="suggest alpha cutoff candidates")
    cutoff_parser.add_argument("path", type=Path)
    cutoff_parser.add_argument("--dims", help="comma-separated chain dimensions; default excludes C_0")
    cutoff_parser.add_argument("--sample-size", type=int, default=200_000)
    cutoff_parser.add_argument("--quantiles", default="0.99,0.995,0.999,0.9999")
    cutoff_parser.add_argument("--no-tail-counts", action="store_true")
    cutoff_parser.add_argument("--json", type=Path, help="write JSON report")

    homology_parser = subparsers.add_parser(
        "homology-cutoff",
        help="check reduced homology at one (alpha quantile, f_max) bigrade",
    )
    homology_parser.add_argument("path", type=Path)
    homology_parser.add_argument(
        "--alpha-quantiles",
        default=",".join(str(q) for q in DEFAULT_PROGRESSIVE_ALPHA_QUANTILES),
        help="comma-separated quantiles tried in order",
    )
    homology_parser.add_argument(
        "--alpha-quantile",
        type=float,
        help="single quantile to test; overrides --alpha-quantiles",
    )
    homology_parser.add_argument(
        "--degrees",
        help="comma-separated homology degrees; default checks H_0,...,H_{k-1} for C_0,...,C_k",
    )
    homology_parser.add_argument("--sample-size", type=int, default=200_000)
    homology_parser.add_argument("--json", type=Path, help="write JSON report")

    grid_parser = subparsers.add_parser("grid", help="build sampled x/y compression axes")
    grid_parser.add_argument("path", type=Path)
    grid_parser.add_argument("--dims", help="comma-separated chain dimensions")
    grid_parser.add_argument(
        "--x-mode",
        choices=("all", "step", "count"),
        default="all",
    )
    grid_parser.add_argument(
        "--x-step",
        type=int,
        help="positive integer observed-x index stride for --x-mode step; 1 keeps all observed values",
    )
    grid_parser.add_argument("--x-count", type=int, help="number of x-axis values for --x-mode count")
    grid_parser.add_argument(
        "--y-mode",
        choices=("all", "step", "count"),
        default="all",
    )
    grid_parser.add_argument(
        "--y-step",
        type=int,
        help="positive integer observed-y index stride for --y-mode step; 1 keeps all observed values",
    )
    grid_parser.add_argument("--y-count", type=int, help="number of y-axis values for --y-mode count")
    grid_parser.add_argument("--x-cutoff", type=float)
    grid_parser.add_argument(
        "--x-auto-cutoff",
        dest="x_auto_cutoff",
        action="store_true",
        help="choose x cutoff automatically; enabled by default",
    )
    grid_parser.add_argument(
        "--no-x-auto-cutoff",
        dest="x_auto_cutoff",
        action="store_false",
        help="disable automatic x cutoff and use the original observed x maximum unless --x-cutoff is set",
    )
    grid_parser.add_argument(
        "--x-cutoff-strategy",
        choices=("quantile", "homology"),
        default=DEFAULT_X_CUTOFF_STRATEGY,
        help=(
            "automatic x cutoff strategy: quantile uses the first --x-cutoff-quantiles "
            "value directly; homology tries quantiles until reduced homology vanishes"
        ),
    )
    grid_parser.add_argument(
        "--x-cutoff-quantiles",
        default=",".join(str(q) for q in DEFAULT_PROGRESSIVE_ALPHA_QUANTILES),
        help=(
            "comma-separated x cutoff quantiles; quantile strategy uses the first value "
            "only, homology strategy tries them in order"
        ),
    )
    grid_parser.add_argument(
        "--x-quantile-method",
        choices=("sample", "exact"),
        default="sample",
        help=(
            "method for --x-cutoff-strategy quantile: sample uses the streaming reservoir "
            "estimate controlled by --sample-size; exact sorts all finite alpha values"
        ),
    )
    grid_parser.add_argument(
        "--exact-temp-dir",
        type=Path,
        help="temporary directory for --x-quantile-method exact float64 memmap files",
    )
    grid_parser.add_argument(
        "--x-cutoff-degrees",
        help="homology degrees for --x-auto-cutoff; default checks H_0,...,H_{k-1}",
    )
    grid_parser.add_argument(
        "--x-tail",
        action="store_true",
        help="append original x_max as a tail bin after x cutoff",
    )
    grid_parser.add_argument("--no-x-tail", action="store_true", help=argparse.SUPPRESS)
    grid_parser.add_argument("--y-cutoff", type=float)
    grid_parser.add_argument(
        "--superlevel-y",
        action="store_true",
        help="build y-axis from legal superlevel grades: vertices f_max-f(v), higher simplices from boundary faces",
    )
    grid_parser.add_argument("--sample-size", type=int, default=200_000)
    grid_parser.add_argument("--json", type=Path, required=True)
    grid_parser.set_defaults(x_auto_cutoff=True)

    reproduce_parser = subparsers.add_parser("reproduce", help="reproduce scc2020 boundary matrices using a sampled grid")
    reproduce_parser.add_argument("path", type=Path)
    reproduce_parser.add_argument("--grid", type=Path, required=True, help="grid JSON produced by the grid subcommand")
    reproduce_parser.add_argument("--output", type=Path, help="output scc2020 path; defaults to *.cutoff_subx*.scc2020.txt")
    reproduce_parser.add_argument("--output-dir", type=Path, help="directory for the default output name")
    reproduce_parser.add_argument(
        "--grade-mode",
        choices=("auto", "identity", "ceil"),
        default="auto",
        help="auto uses ceil for step/count grids and identity for cutoff-only grids",
    )
    reproduce_parser.add_argument("--flip-x", action="store_true", help="write x grades with opposite sign")
    reproduce_parser.add_argument("--flip-y", action="store_true", help="write y/f grades with opposite sign")
    reproduce_parser.add_argument(
        "--superlevel-y",
        action="store_true",
        help="write legal superlevel y/f grades; use this instead of --flip-y when high f should appear first",
    )
    reproduce_parser.add_argument("--json", type=Path, help="write reproduction summary JSON")

    args = parser.parse_args(argv)

    if args.command == "summary":
        dims = _parse_int_list(args.dims)
        quantiles = _parse_float_list(args.quantiles)
        results = [
            scan_scc2020_grades(
                path,
                dims=dims,
                sample_size=args.sample_size,
                quantiles=quantiles,
            )
            for path in args.paths
        ]
        if args.tsv:
            write_scan_tsv(results, args.tsv)
        data = [result.to_dict() for result in results]
        if args.json:
            write_json(data, args.json)
        else:
            print(json.dumps(data, indent=2, sort_keys=True))
        return 0

    if args.command == "cutoffs":
        report = suggest_alpha_cutoffs(
            args.path,
            dims=_parse_int_list(args.dims),
            quantiles=_parse_float_list(args.quantiles),
            sample_size=args.sample_size,
            count_tails=not args.no_tail_counts,
        )
        if args.json:
            write_json(report, args.json)
        else:
            print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if args.command == "homology-cutoff":
        if args.alpha_quantile is not None:
            report = check_top_row_reduced_homology_at_alpha_quantile(
                args.path,
                alpha_quantile=args.alpha_quantile,
                degrees=_parse_int_list(args.degrees),
                sample_size=args.sample_size,
            ).to_dict()
        else:
            report = find_progressive_top_row_homology_cutoff(
                args.path,
                alpha_quantiles=_parse_float_list(args.alpha_quantiles),
                degrees=_parse_int_list(args.degrees),
                sample_size=args.sample_size,
            ).to_dict()
        if args.json:
            write_json(report, args.json)
        else:
            print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if args.command == "grid":
        grid = build_subsampled_grid(
            args.path,
            dims=_parse_int_list(args.dims),
            x_mode=args.x_mode,
            y_mode=args.y_mode,
            x_step=args.x_step,
            x_count=args.x_count,
            y_step=args.y_step,
            y_count=args.y_count,
            x_cutoff=args.x_cutoff,
            x_auto_cutoff=args.x_auto_cutoff,
            x_cutoff_strategy=args.x_cutoff_strategy,
            x_cutoff_quantiles=_parse_float_list(args.x_cutoff_quantiles),
            x_quantile_method=args.x_quantile_method,
            x_cutoff_degrees=_parse_int_list(args.x_cutoff_degrees),
            include_x_tail=args.x_tail and not args.no_x_tail,
            y_cutoff=args.y_cutoff,
            superlevel_y=args.superlevel_y,
            sample_size=args.sample_size,
            exact_quantile_temp_dir=args.exact_temp_dir,
        )
        write_json(grid.to_dict(), args.json)
        return 0

    if args.command == "reproduce":
        grid = load_subsampled_grid(args.grid)
        output_path = args.output or default_filtered_scc2020_path(
            args.path,
            grid,
            output_dir=args.output_dir,
            flip_x=args.flip_x,
            flip_y=args.flip_y,
            superlevel_y=args.superlevel_y,
        )
        result = reproduce_scc2020_with_grid(
            args.path,
            output_path,
            grid,
            grade_mode=args.grade_mode,
            flip_x=args.flip_x,
            flip_y=args.flip_y,
            superlevel_y=args.superlevel_y,
        )
        if args.json:
            write_json(result.to_dict(), args.json)
        else:
            print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        return 0

    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
