"""Reference semantics for the one shared WSUA evidence operator.

FACPA, CMT, SET and LRC are score factors or support constraints over one
record table. The associative matrix contributes one sentinel candidate.
Within each query evaluation, all candidates share one normalized posterior.
Two-hop refinement mixes those query-conditioned posteriors and reads, with a
posterior-conditioned atom-value map preserving the expectation identity.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from math import cosh, exp, isclose, isfinite, log, tanh
from typing import Sequence


@dataclass(frozen=True)
class FactorQuery:
    content: tuple[float, ...]
    entity: tuple[float, ...]
    relation: tuple[float, ...]


@dataclass(frozen=True)
class RecordVersion:
    source_id: int
    version_id: int
    valid_from: int
    valid_until: int
    known_at: int


@dataclass(frozen=True)
class SourceHandle:
    source_id: int
    version_id: int
    digest: int
    tokenizer_revision: int
    token_start: int
    token_end: int
    known_at: int
    permitted: bool


@dataclass(frozen=True)
class QueryScope:
    source_id: int
    version_id: int
    valid_time: int
    as_of: int
    query_position: int
    exact_only: bool = False


@dataclass(frozen=True)
class SourceReadWitness:
    handle: SourceHandle
    observed_digest: int
    observed_tokenizer_revision: int
    observed_start: int
    observed_end: int
    token_ids: tuple[int, ...]
    key_payload: tuple[float, ...]
    value_payload: tuple[float, ...]


@dataclass(frozen=True)
class SharedCell:
    key_mean: tuple[float, ...]
    key_contrast: tuple[float, ...]
    entity_key: tuple[float, ...]
    relation_key: tuple[float, ...]
    value_mean: tuple[float, ...]
    value_contrast: tuple[float, ...]
    mass: float
    lifecycle: RecordVersion
    handle: SourceHandle | None = None
    source_read: SourceReadWitness | None = None


@dataclass(frozen=True)
class HistorySignal:
    priority: float = 0.0
    usage: float = 0.0
    novelty: float = 0.0
    interference: float = 0.0
    retention: float = 0.0


@dataclass(frozen=True)
class ScoreWeights:
    entity: float = 1.0
    relation: float = 1.0
    priority: float = 1.0
    usage: float = 1.0
    novelty: float = 1.0
    interference: float = 1.0
    retention: float = 1.0


@dataclass(frozen=True)
class RetentionChoice:
    keep: tuple[bool, ...]


@dataclass(frozen=True)
class UnifiedLossTerms:
    token_cross_entropy: float
    exact_counterfactual: float
    source_counterfactual: float


def unified_objective(terms: UnifiedLossTerms) -> float:
    """One WSUA objective over the shared trajectory.

    Coefficients match the current full-objective source: CE + .03 exact
    counterfactual + .03 source counterfactual.
    """
    return (
        terms.token_cross_entropy
        + 0.03 * terms.exact_counterfactual
        + 0.03 * terms.source_counterfactual
    )


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("dot-product dimensions differ")
    return sum(a * b for a, b in zip(left, right))


def source_handle_valid(
    handle: SourceHandle, record: RecordVersion, as_of: int, query_position: int
) -> bool:
    return (
        handle.source_id == record.source_id
        and handle.version_id == record.version_id
        and handle.tokenizer_revision > 0
        and handle.token_start < handle.token_end
        and handle.token_end <= query_position
        and handle.known_at <= as_of
        and handle.permitted
    )


def source_reference_allowed(scope: QueryScope, cell: SharedCell) -> bool:
    if cell.handle is None:
        return cell.source_read is None and not scope.exact_only
    if not source_handle_valid(
        cell.handle, cell.lifecycle, scope.as_of, scope.query_position
    ):
        return False
    if cell.source_read is None:
        return not scope.exact_only
    read = cell.source_read
    return (
        read.handle == cell.handle
        and read.observed_digest == read.handle.digest
        and read.observed_tokenizer_revision == read.handle.tokenizer_revision
        and read.observed_start == read.handle.token_start
        and read.observed_end == read.handle.token_end
        and len(read.token_ids) == read.handle.token_end - read.handle.token_start
    )


def cell_base_key(cell: SharedCell) -> tuple[float, ...]:
    return cell.source_read.key_payload if cell.source_read is not None else cell.key_mean


def cell_base_value(cell: SharedCell) -> tuple[float, ...]:
    return cell.source_read.value_payload if cell.source_read is not None else cell.value_mean


def cell_eligible(scope: QueryScope, cell: SharedCell) -> bool:
    r = cell.lifecycle
    return (
        r.source_id == scope.source_id
        and r.version_id == scope.version_id
        and r.valid_from <= scope.valid_time < r.valid_until
        and r.known_at <= scope.as_of
        and source_reference_allowed(scope, cell)
    )


def facpa_score(query: FactorQuery, cell: SharedCell) -> float:
    """Entity and relation factors contribute to the same row score."""
    return _dot(query.entity, cell.entity_key) + _dot(
        query.relation, cell.relation_key
    )


def shared_cell_base_logit(
    weights: ScoreWeights,
    query: FactorQuery,
    cell: SharedCell,
    history: HistorySignal,
) -> float:
    return (
        _dot(query.content, cell_base_key(cell))
        + weights.entity * _dot(query.entity, cell.entity_key)
        + weights.relation * _dot(query.relation, cell.relation_key)
        + weights.priority * history.priority
        + weights.usage * history.usage
        + weights.novelty * history.novelty
        - weights.interference * history.interference
        + weights.retention * history.retention
    )


def cmt_pole_logit(
    weights: ScoreWeights,
    query: FactorQuery,
    cell: SharedCell,
    history: HistorySignal,
    positive: bool,
) -> float:
    if cell.mass <= 0:
        raise ValueError("CMT cell mass must be positive")
    base = shared_cell_base_logit(weights, query, cell, history)
    contrast = _dot(query.content, cell.key_contrast)
    return base + (contrast if positive else -contrast) + log(cell.mass / 2.0)


def retention_utility(
    weights: ScoreWeights,
    query: FactorQuery,
    cell: SharedCell,
    history: HistorySignal,
) -> float:
    """Exact collapsed two-pole evidence score used for SET row utility."""
    if cell.mass <= 0:
        return 0.0
    contrast = _dot(query.content, cell.key_contrast)
    return (
        log(cell.mass)
        + shared_cell_base_logit(weights, query, cell, history)
        + log(cosh(contrast))
    )


def total_retention_utility(scores: Sequence[float], keep: Sequence[bool]) -> float:
    if len(scores) != len(keep):
        raise ValueError("score and retention dimensions differ")
    return sum(score for score, retained in zip(scores, keep) if retained)


def optimal_retention_choice(
    occupied: Sequence[bool],
    protected: Sequence[bool],
    scores: Sequence[float],
    budget: int,
) -> RetentionChoice:
    """Exact optimizer for additive row utility and unit per-row slot cost.

    Protected rows must be occupied and are always retained. Among remaining
    occupied rows, retain the highest strictly positive utilities up to the
    remaining capacity. Ties are resolved by ascending row index.
    """
    n = len(occupied)
    if len(protected) != n or len(scores) != n:
        raise ValueError("retention table dimensions differ")
    if budget < 0:
        raise ValueError("retention budget must be nonnegative")
    protected_rows = [i for i, flag in enumerate(protected) if flag]
    if any(not occupied[i] for i in protected_rows):
        raise ValueError("a protected row must be occupied")
    if len(protected_rows) > budget:
        raise ValueError("protected rows exceed the shared slot budget")
    keep = [False] * n
    for i in protected_rows:
        keep[i] = True
    candidates = [
        i for i in range(n)
        if occupied[i] and not protected[i] and scores[i] > 0.0
    ]
    candidates.sort(key=lambda i: (-scores[i], i))
    remaining = budget - len(protected_rows)
    for i in candidates[:remaining]:
        keep[i] = True
    return RetentionChoice(tuple(keep))


def retention_feasible(
    occupied: Sequence[bool],
    protected: Sequence[bool],
    choice: RetentionChoice,
    budget: int,
) -> bool:
    if not (len(occupied) == len(protected) == len(choice.keep)):
        raise ValueError("retention table dimensions differ")
    if budget < 0:
        return False
    return (
        all(not p or k for p, k in zip(protected, choice.keep))
        and all(not k or o for o, k in zip(occupied, choice.keep))
        and sum(choice.keep) <= budget
    )



def two_hop_shared_read(
    first_read: Sequence[float],
    first_posterior: dict[tuple[str, int | None, bool | None], float],
    second_read: Sequence[float],
    second_posterior: dict[tuple[str, int | None, bool | None], float],
    hop_mix: float,
) -> tuple[tuple[float, ...], dict[tuple[str, int | None, bool | None], float]]:
    """Mix two query-refined reads over the same atom support and one old state.

    Each hop has its own normalized Gibbs scores over the same atom domain.
    The hop gate is convex, so the combined posterior/read remains normalized
    and its scale is bounded by the two read scales.
    """
    if not 0.0 <= hop_mix <= 1.0:
        raise ValueError("two-hop mix must lie in [0, 1]")
    if set(first_posterior) != set(second_posterior):
        raise ValueError("both hops must use the same shared atom support")
    if len(first_read) != len(second_read):
        raise ValueError("two-hop read dimensions differ")
    posterior = {
        atom: (1.0 - hop_mix) * first_posterior[atom]
        + hop_mix * second_posterior[atom]
        for atom in first_posterior
    }
    read = tuple(
        (1.0 - hop_mix) * first_read[j] + hop_mix * second_read[j]
        for j in range(len(first_read))
    )
    return read, posterior


def two_hop_mixture_value_map(
    first_posterior: dict[tuple[str, int | None, bool | None], float],
    first_values: dict[tuple[str, int | None, bool | None], Sequence[float]],
    second_posterior: dict[tuple[str, int | None, bool | None], float],
    second_values: dict[tuple[str, int | None, bool | None], Sequence[float]],
    hop_mix: float,
) -> tuple[
    dict[tuple[str, int | None, bool | None], float],
    dict[tuple[str, int | None, bool | None], tuple[float, ...]],
]:
    """Build a value map whose expectation equals the mixed two-hop read.

    Values are posterior-mass-weighted across the two query evaluations.
    If an atom has zero mixed posterior mass, its value is defined as zero;
    it contributes nothing to the expectation.
    """
    if not 0.0 <= hop_mix <= 1.0:
        raise ValueError("two-hop mix must lie in [0, 1]")
    supports = (
        set(first_posterior),
        set(second_posterior),
        set(first_values),
        set(second_values),
    )
    if any(support != supports[0] for support in supports[1:]):
        raise ValueError("posterior and value maps must use identical atom support")
    if any(p < 0.0 for p in first_posterior.values()) or any(
        p < 0.0 for p in second_posterior.values()
    ):
        raise ValueError("posterior masses must be nonnegative")

    posterior: dict[tuple[str, int | None, bool | None], float] = {}
    values: dict[tuple[str, int | None, bool | None], tuple[float, ...]] = {}
    for atom in first_posterior:
        first_value = tuple(first_values[atom])
        second_value = tuple(second_values[atom])
        if len(first_value) != len(second_value):
            raise ValueError("hop value dimensions differ")
        mass_first = (1.0 - hop_mix) * first_posterior[atom]
        mass_second = hop_mix * second_posterior[atom]
        mass = mass_first + mass_second
        posterior[atom] = mass
        if mass == 0.0:
            values[atom] = (0.0,) * len(first_value)
        else:
            values[atom] = tuple(
                (mass_first * first_value[j] + mass_second * second_value[j]) / mass
                for j in range(len(first_value))
            )
    return posterior, values


def verify_source_payload_digest(payload: bytes, expected_sha256: str) -> bool:
    """Verify retrieved source bytes against a declared SHA-256 digest.

    This verifies content integrity only. Source authorization, version
    registration, tokenizer mapping and provenance remain separate checks.
    """
    if len(expected_sha256) != 64 or any(
        ch not in "0123456789abcdefABCDEF" for ch in expected_sha256
    ):
        raise ValueError("expected_sha256 must be a 64-character hexadecimal digest")
    return hashlib.sha256(payload).hexdigest() == expected_sha256.lower()


def scalar_softmax_read(
    keys: Sequence[float],
    values: Sequence[float],
    masses: Sequence[float],
    query: float,
) -> float:
    """Scalar mass-weighted softmax read used for CMT compression diagnostics.

    This deliberately exposes query-dependent retrieval differences that
    first/second-moment equality alone cannot rule out.
    """
    if not (len(keys) == len(values) == len(masses)) or not keys:
        raise ValueError("keys, values and masses must be nonempty and aligned")
    if any(mass <= 0.0 for mass in masses):
        raise ValueError("all candidate masses must be positive")
    if any(not isfinite(v) for v in (*keys, *values, *masses, query)):
        raise ValueError("softmax diagnostic inputs must be finite")
    logits = [query * key + log(mass) for key, mass in zip(keys, masses)]
    pivot = max(logits)
    weights = [exp(score - pivot) for score in logits]
    denominator = sum(weights)
    return sum(w * v for w, v in zip(weights, values)) / denominator

def shared_posterior_read(
    query: FactorQuery,
    weights: ScoreWeights,
    synaptic_score: float,
    synaptic_value: Sequence[float],
    cells: Sequence[SharedCell],
    histories: Sequence[HistorySignal],
    occupied: Sequence[bool],
    scope: QueryScope,
    retention: RetentionChoice,
) -> tuple[tuple[float, ...], dict[tuple[str, int | None, bool | None], float]]:
    """One partition and posterior for the synaptic atom and all eligible poles."""
    n = len(cells)
    if not all(len(x) == n for x in (histories, occupied, retention.keep)):
        raise ValueError("all shared row arrays must have equal length")
    if not synaptic_value:
        raise ValueError("synaptic sentinel value must be nonempty")

    candidates: list[tuple[tuple[str, int | None, bool | None], float, tuple[float, ...]]] = [
        (("synaptic", None, None), synaptic_score, tuple(synaptic_value))
    ]
    for i, (cell, history) in enumerate(zip(cells, histories)):
        if cell_eligible(scope, cell) and occupied[i] and retention.keep[i]:
            base = shared_cell_base_logit(weights, query, cell, history)
            contrast = _dot(query.content, cell.key_contrast)
            candidates.append((
                ("record", i, False),
                base - contrast + log(cell.mass / 2.0),
                tuple(a - b for a, b in zip(cell_base_value(cell), cell.value_contrast)),
            ))
            candidates.append((
                ("record", i, True),
                base + contrast + log(cell.mass / 2.0),
                tuple(a + b for a, b in zip(cell_base_value(cell), cell.value_contrast)),
            ))

    width = len(synaptic_value)
    if any(len(value) != width for _, _, value in candidates):
        raise ValueError("all shared candidate values must have the same width")
    # Stable Gibbs normalization; the sentinel is always present.
    pivot = max(score for _, score, _ in candidates)
    unnormalized = [exp(score - pivot) for _, score, _ in candidates]
    partition = sum(unnormalized)
    posterior = {
        key: weight / partition
        for (key, _, _), weight in zip(candidates, unnormalized)
    }
    read = tuple(
        sum(
            posterior[key] * value[j]
            for (key, _, value) in candidates
        )
        for j in range(width)
    )
    return read, posterior
