"""Executable exact-real reference kernels for the unified WSUA math contracts.

This is a mathematical reference, not a reconstruction of the trained PyTorch
model. It intentionally uses only the Python standard library so Fraction-based
tests can check exact identities without numerical tolerances.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import cosh, exp, log, tanh
from typing import Sequence, TypeVar

Scalar = TypeVar("Scalar", int, float, Fraction)
Vector = Sequence[Scalar]
Matrix = Sequence[Sequence[Scalar]]


def _check_vector_lengths(*vectors: Vector) -> int:
    if not vectors:
        return 0
    size = len(vectors[0])
    if any(len(vector) != size for vector in vectors):
        raise ValueError("vector dimensions do not agree")
    return size


def _check_matrix(matrix: Matrix) -> tuple[int, int]:
    if not matrix:
        return 0, 0
    columns = len(matrix[0])
    if any(len(row) != columns for row in matrix):
        raise ValueError("matrix must be rectangular")
    return len(matrix), columns


def dot(left: Vector, right: Vector) -> Scalar:
    """Finite-dimensional Euclidean inner product."""
    _check_vector_lengths(left, right)
    return sum((a * b for a, b in zip(left, right)), 0)


def synaptic_read(matrix: Matrix, query: Vector) -> tuple[Scalar, ...]:
    """Read S^T q for a key-by-value matrix S."""
    rows, columns = _check_matrix(matrix)
    if len(query) != rows:
        raise ValueError("query dimension must equal the matrix key dimension")
    return tuple(
        sum((query[i] * matrix[i][j] for i in range(rows)), 0)
        for j in range(columns)
    )


def residual_write(
    matrix: Matrix, address: Vector, target: Vector, gain: Scalar
) -> tuple[tuple[Scalar, ...], ...]:
    """S' = S + gain * address * (target - S^T address)^T."""
    rows, columns = _check_matrix(matrix)
    if len(address) != rows or len(target) != columns:
        raise ValueError("address/target dimensions do not match matrix")
    prediction = synaptic_read(matrix, address)
    residual = tuple(y - y_hat for y, y_hat in zip(target, prediction))
    return tuple(
        tuple(
            matrix[i][j] + gain * address[i] * residual[j]
            for j in range(columns)
        )
        for i in range(rows)
    )


def rank_one_erase(
    direction: Vector, state: Vector, gain: Scalar
) -> tuple[Scalar, ...]:
    """Apply (I - gain * e e^T) state."""
    _check_vector_lengths(direction, state)
    projection = dot(direction, state)
    return tuple(
        value - gain * projection * axis
        for value, axis in zip(state, direction)
    )


def diagonal_decay(
    decay: Vector, state: Vector
) -> tuple[Scalar, ...]:
    """Apply a diagonal/grouped retention vector coordinatewise."""
    _check_vector_lengths(decay, state)
    return tuple(rate * value for rate, value in zip(decay, state))


def decay_then_erase(
    decay: Vector, direction: Vector, state: Vector, gain: Scalar
) -> tuple[Scalar, ...]:
    """Apply grouped diagonal decay first, then symmetric rank-one erase."""
    return rank_one_erase(direction, diagonal_decay(decay, state), gain)


def matrix_frobenius_sq(matrix: Matrix) -> Scalar:
    """Squared Frobenius energy of a key-by-value matrix."""
    rows, columns = _check_matrix(matrix)
    return sum(
        (dot(tuple(matrix[i][j] for i in range(rows)),
             tuple(matrix[i][j] for i in range(rows)))
         for j in range(columns)),
        0,
    )


def left_diagonal_decay(decay: Vector, matrix: Matrix) -> tuple[tuple[Scalar, ...], ...]:
    """Apply grouped diagonal retention on the matrix row/key axis."""
    rows, _ = _check_matrix(matrix)
    if len(decay) != rows:
        raise ValueError("decay dimension must equal the matrix key dimension")
    return tuple(
        tuple(decay[i] * value for value in matrix[i])
        for i in range(rows)
    )


def left_rank_one_erase(
    direction: Vector, matrix: Matrix, gain: Scalar
) -> tuple[tuple[Scalar, ...], ...]:
    """Apply symmetric rank-one erasure to every value column."""
    rows, columns = _check_matrix(matrix)
    if len(direction) != rows:
        raise ValueError("erase direction dimension must equal matrix key dimension")
    reads = synaptic_read(matrix, direction)
    return tuple(
        tuple(
            matrix[i][j] - gain * reads[j] * direction[i]
            for j in range(columns)
        )
        for i in range(rows)
    )


def synaptic_precondition(
    decay: Vector, erase_direction: Vector, matrix: Matrix, erase_gain: Scalar
) -> tuple[tuple[Scalar, ...], ...]:
    """One pre-write transform: grouped decay followed by rank-one erase."""
    return left_rank_one_erase(
        erase_direction,
        left_diagonal_decay(decay, matrix),
        erase_gain,
    )


def synaptic_write_by_mix(
    mix: Scalar,
    matrix: Matrix,
    address: Vector,
    target: Vector,
    gain: Scalar,
) -> tuple[tuple[Scalar, ...], ...]:
    """One continuous additive-to-residual write law on the same matrix.

    mix=0 is the native additive baseline; mix=1 is the predictive-residual
    endpoint. Intermediate values interpolate the update coefficient.
    """
    if not 0 <= mix <= 1:
        raise ValueError("residual mix must lie in [0, 1]")
    rows, columns = _check_matrix(matrix)
    if len(address) != rows or len(target) != columns:
        raise ValueError("address/target dimensions do not match matrix")
    prediction = synaptic_read(matrix, address)
    return tuple(
        tuple(
            matrix[i][j]
            + gain * address[i] * (target[j] - mix * prediction[j])
            for j in range(columns)
        )
        for i in range(rows)
    )


def unified_synaptic_operator_with_mix(
    mix: Scalar,
    decay: Vector,
    erase_direction: Vector,
    write_address: Vector,
    matrix: Matrix,
    erase_gain: Scalar,
    write_gain: Scalar,
    target: Vector,
) -> tuple[tuple[Scalar, ...], ...]:
    """One unified WSUA synaptic map: decay -> erase -> continuous write."""
    preconditioned = synaptic_precondition(
        decay, erase_direction, matrix, erase_gain
    )
    return synaptic_write_by_mix(
        mix, preconditioned, write_address, target, write_gain
    )


def unified_synaptic_operator(
    decay: Vector,
    erase_direction: Vector,
    write_address: Vector,
    matrix: Matrix,
    erase_gain: Scalar,
    write_gain: Scalar,
    target: Vector,
) -> tuple[tuple[Scalar, ...], ...]:
    """Compatibility name for the predictive-residual endpoint (mix=1)."""
    return unified_synaptic_operator_with_mix(
        1, decay, erase_direction, write_address, matrix,
        erase_gain, write_gain, target
    )


def merged_mean(a: Scalar, b: Scalar, left: Scalar, right: Scalar) -> Scalar:
    return a * left + b * right


def merged_variance(
    a: Scalar,
    b: Scalar,
    mean_left: Scalar,
    mean_right: Scalar,
    variance_left: Scalar,
    variance_right: Scalar,
) -> Scalar:
    """Pooled variance with its between-centroid term."""
    return (
        a * variance_left
        + b * variance_right
        + a * b * (mean_left - mean_right) ** 2
    )


def merged_covariance(
    a: Scalar,
    b: Scalar,
    key_left: Scalar,
    key_right: Scalar,
    value_left: Scalar,
    value_right: Scalar,
    covariance_left: Scalar,
    covariance_right: Scalar,
) -> Scalar:
    """Pooled covariance with the between-centroid cross term."""
    return (
        a * covariance_left
        + b * covariance_right
        + a * b * (key_left - key_right) * (value_left - value_right)
    )


def two_pole_log_partition(n: float, a: float, b: float) -> float:
    """Log partition of equal-mass logits a±b+log(n/2)."""
    if n <= 0:
        raise ValueError("two-pole mass n must be positive")
    return log(exp(a + b + log(n / 2)) + exp(a - b + log(n / 2)))


def two_pole_log_partition_collapsed(n: float, a: float, b: float) -> float:
    """Equivalent log(n) + a + log(cosh(b)) expression."""
    if n <= 0:
        raise ValueError("two-pole mass n must be positive")
    return log(n) + a + log(cosh(b))


def two_pole_value(a: float, b: float, mean: float, contrast: float) -> float:
    """Softmax-weighted value of the symmetric two poles mean±contrast."""
    plus = exp(a + b)
    minus = exp(a - b)
    return (plus * (mean + contrast) + minus * (mean - contrast)) / (plus + minus)


def two_pole_value_collapsed(
    a: float, b: float, mean: float, contrast: float
) -> float:
    """Equivalent mean + contrast*tanh(b) expression."""
    return mean + contrast * tanh(b)


@dataclass(frozen=True)
class RecordVersion:
    source_id: int
    version_id: int
    valid_from: int
    valid_until: int
    known_at: int


def record_visible(
    record: RecordVersion,
    source_id: int,
    version_id: int,
    valid_time: int,
    as_of: int,
) -> bool:
    """Check identity, world-time validity, and record-time availability."""
    return (
        record.source_id == source_id
        and record.version_id == version_id
        and record.valid_from <= valid_time < record.valid_until
        and record.known_at <= as_of
    )


def bounded_record_table(
    records: Sequence[RecordVersion | None], slot_budget: int
) -> tuple[RecordVersion | None, ...]:
    """Validate a fixed-slot table; no unbounded history is implied."""
    if slot_budget < 0:
        raise ValueError("slot budget must be nonnegative")
    if len(records) > slot_budget:
        raise ValueError("record table exceeds its declared slot budget")
    return tuple(records) + (None,) * (slot_budget - len(records))
