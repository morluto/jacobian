"""Exact bounded native kernels for combinatorics on words."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

from pydantic_core import PydanticCustomError

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.logic.languages.words._fixed_point_admission import (
    require_fixed_point_prefix_budget,
)
from jacobian.math.logic.languages.words._models import (
    FactorsLengthResult,
    IncidenceMatrixResult,
    PeriodsResult,
    SubstitutionDependencyGraphResult,
    SubstitutionFixedPointPrefixResult,
    SubstitutionPrimitivityProfileResult,
    require_word_family_allocation,
)
from jacobian.math.logic.languages.words.values import (
    MAX_MORPHISM_IMAGE_LENGTH,
    MAX_MORPHISM_OUTPUT_LENGTH,
    FiniteWord,
    ProlongableSubstitution,
    Substitution,
    SubstitutionDependencyEdge,
    SubstitutionDependencyGraph,
    WordMorphism,
    _require_dependency_occurrence_bound,
)
from jacobian.math.matrices.values import IntegerMatrix


@dataclass(frozen=True, slots=True)
class FactorAnalysis:
    factor_length: int
    factors: tuple[tuple[str, ...], ...]
    occurrences: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class PeriodAnalysis:
    periods: tuple[int, ...]
    least_period: int
    primitive: bool


@dataclass(frozen=True, slots=True)
class FixedPointPrefixAnalysis:
    prefix: FiniteWord
    least_iterate_depth: int
    retained_prefix_lengths: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PrimitivityAnalysis:
    strongly_connected_components: tuple[tuple[str, ...], ...]
    irreducible: bool
    aperiodic: bool | None
    primitive: bool
    least_positive_power: int | None
    exponent_upper_bound: int
    obstruction: Literal[
        "NONE", "REDUCIBLE_DEPENDENCY_GRAPH", "PERIODIC_DEPENDENCY_GRAPH"
    ]


def prefixes(word: FiniteWord) -> tuple[FiniteWord, ...]:
    """Return every prefix, ordered by increasing length, including empty."""

    require_word_family_allocation(word, "prefixes")
    return tuple(
        FiniteWord(alphabet=word.alphabet, letters=word.letters[:length])
        for length in range(len(word.letters) + 1)
    )


def suffixes(word: FiniteWord) -> tuple[FiniteWord, ...]:
    """Return every suffix, ordered by starting position, including empty."""

    require_word_family_allocation(word, "suffixes")
    return tuple(
        FiniteWord(alphabet=word.alphabet, letters=word.letters[start:])
        for start in range(len(word.letters) + 1)
    )


def factors_of_length(word: FiniteWord, factor_length: int) -> FactorAnalysis:
    if type(factor_length) is not int or not 0 <= factor_length <= len(word.letters):
        raise OperationDomainValidationError(
            location=("factor_length",),
            code="word.factor_length_out_of_range",
            message="factor length must be an integer between zero and the word length",
        )
    positions: dict[tuple[str, ...], list[int]] = {}
    for start in range(len(word.letters) - factor_length + 1):
        factor = word.letters[start : start + factor_length]
        positions.setdefault(factor, []).append(start)
    factors = tuple(positions)
    return FactorAnalysis(
        factor_length=factor_length,
        factors=factors,
        occurrences=tuple(tuple(positions[factor]) for factor in factors),
    )


def factor_occurrences(word: FiniteWord, pattern: tuple[str, ...]) -> tuple[int, ...]:
    if any(letter not in word.alphabet for letter in pattern):
        raise ValueError("pattern letter is outside the declared alphabet")
    if not pattern:
        return tuple(range(len(word.letters) + 1))
    return tuple(
        start
        for start in range(len(word.letters) - len(pattern) + 1)
        if word.letters[start : start + len(pattern)] == pattern
    )


def periods(word: FiniteWord) -> PeriodAnalysis:
    length = len(word.letters)
    if length == 0:
        return PeriodAnalysis(periods=(), least_period=0, primitive=False)
    values = tuple(
        period
        for period in range(1, length + 1)
        if all(
            word.letters[index] == word.letters[index + period]
            for index in range(length - period)
        )
    )
    _, exponent = primitive_root(word)
    return PeriodAnalysis(
        periods=values,
        least_period=values[0],
        primitive=exponent == 1,
    )


def primitive_root(word: FiniteWord) -> tuple[tuple[str, ...], int]:
    length = len(word.letters)
    if length == 0:
        return ((), 1)
    for root_length in range(1, length + 1):
        if length % root_length == 0:
            root = word.letters[:root_length]
            if root * (length // root_length) == word.letters:
                return (root, length // root_length)
    raise RuntimeError("finite word did not admit itself as a primitive root")


def conjugates(word: FiniteWord) -> tuple[tuple[str, ...], ...]:
    if not word.letters:
        return ((),)
    rotations = {
        word.letters[index:] + word.letters[:index]
        for index in range(len(word.letters))
    }
    rank = {symbol: index for index, symbol in enumerate(word.alphabet)}
    return tuple(
        sorted(rotations, key=lambda value: tuple(rank[item] for item in value))
    )


def parikh_vector(word: FiniteWord) -> tuple[int, ...]:
    return tuple(word.letters.count(symbol) for symbol in word.alphabet)


def prefix_function(word: FiniteWord) -> tuple[int, ...]:
    result = [0] * len(word.letters)
    for index in range(1, len(word.letters)):
        border = result[index - 1]
        while border and word.letters[index] != word.letters[border]:
            border = result[border - 1]
        if word.letters[index] == word.letters[border]:
            border += 1
        result[index] = border
    return tuple(result)


def _require_morphism(value: object, *, location: tuple[str, ...]) -> WordMorphism:
    if not isinstance(value, WordMorphism):
        raise OperationDomainValidationError(
            location=location,
            code="word.morphism_type",
            message="morphism must be a WordMorphism value",
        )
    return value


def _require_word(value: object, *, location: tuple[str, ...]) -> FiniteWord:
    if not isinstance(value, FiniteWord):
        raise OperationDomainValidationError(
            location=location,
            code="word.word_type",
            message="word must be a FiniteWord value",
        )
    return value


def _require_apply_axis(morphism: WordMorphism, word: FiniteWord) -> None:
    if word.alphabet != morphism.source_alphabet:
        raise OperationDomainValidationError(
            location=("word", "morphism"),
            code="word.morphism_source_axis_mismatch",
            message="word alphabet must equal the morphism source alphabet",
        )


def _require_composable(first: WordMorphism, second: WordMorphism) -> None:
    if first.target_alphabet != second.source_alphabet:
        raise OperationDomainValidationError(
            location=("first", "second"),
            code="word.morphism_axis_mismatch",
            message="first target alphabet must equal second source alphabet",
        )


def _require_endomorphism(morphism: WordMorphism, *, location: tuple[str, ...]) -> None:
    if morphism.source_alphabet != morphism.target_alphabet:
        raise OperationDomainValidationError(
            location=location,
            code="word.morphism_not_endomorphism",
            message="morphism power/iteration requires identical source and target alphabets",
        )


def _require_exponent(exponent: int) -> None:
    if type(exponent) is not int or not 0 <= exponent <= 16:
        raise OperationDomainValidationError(
            location=("exponent",),
            code="word.morphism_exponent_out_of_range",
            message="exponent must be an integer between 0 and 16",
        )


def _require_steps(steps: int) -> None:
    if type(steps) is not int or not 0 <= steps <= 16:
        raise OperationDomainValidationError(
            location=("steps",),
            code="word.morphism_steps_out_of_range",
            message="steps must be an integer between 0 and 16",
        )


def _substitute(
    letters: tuple[str, ...], images: dict[str, tuple[str, ...]]
) -> tuple[str, ...]:
    return tuple(child for symbol in letters for child in images[symbol])


def apply_morphism(morphism: WordMorphism, word: FiniteWord) -> FiniteWord:
    _require_morphism(morphism, location=("morphism",))
    _require_word(word, location=("word",))
    _require_apply_axis(morphism, word)
    image_map = dict(zip(morphism.source_alphabet, morphism.images, strict=True))
    output_length = sum(len(image_map[letter]) for letter in word.letters)
    if output_length > MAX_MORPHISM_OUTPUT_LENGTH:
        raise OperationResourceAdmissionError(
            location=("word", "morphism"),
            code="word.morphism_output_budget",
            message=(
                f"morphism output exceeds the length bound ({output_length} > "
                f"{MAX_MORPHISM_OUTPUT_LENGTH})"
            ),
        )
    letters = _substitute(word.letters, image_map)
    return FiniteWord(alphabet=morphism.target_alphabet, letters=letters)


def compose_morphisms(first: WordMorphism, second: WordMorphism) -> WordMorphism:
    _require_morphism(first, location=("first",))
    _require_morphism(second, location=("second",))
    _require_composable(first, second)
    second_map = dict(zip(second.source_alphabet, second.images, strict=True))
    if any(
        sum(len(second_map[letter]) for letter in image) > MAX_MORPHISM_IMAGE_LENGTH
        for image in first.images
    ):
        raise OperationResourceAdmissionError(
            location=("first", "second"),
            code="word.composed_morphism_image_budget",
            message="composed morphism image exceeds the length bound",
        )
    images = tuple(_substitute(image, second_map) for image in first.images)
    return WordMorphism(
        source_alphabet=first.source_alphabet,
        target_alphabet=second.target_alphabet,
        images=images,
    )


def morphism_image_lengths(morphism: WordMorphism) -> tuple[int, ...]:
    """Return one image length per source symbol, in source order."""

    _require_morphism(morphism, location=("morphism",))
    return tuple(len(image) for image in morphism.images)


@dataclass(frozen=True, slots=True)
class FactorComplexityAnalysis:
    max_order: int
    complexity: tuple[int, ...]
    families: tuple[tuple[tuple[str, ...], ...], ...]


def factor_complexity_prefix(
    word: FiniteWord, max_order: int
) -> FactorComplexityAnalysis:
    """Return distinct-factor counts p(0)..p(max) of the supplied prefix.

    The scope is exactly the supplied finite word; no infinite-language limit
    is asserted. p(0) == 1 (the empty factor) whenever the request is admitted.
    """

    if type(max_order) is not int or not 0 <= max_order <= len(word.letters):
        raise OperationDomainValidationError(
            location=("max_order",),
            code="word.complexity_order_out_of_range",
            message="max_order must lie between 0 and the word length",
        )
    total_cells = sum(
        (len(word.letters) - order + 1) * max(1, order)
        for order in range(max_order + 1)
    )
    if total_cells > 200_000:
        raise OperationResourceAdmissionError(
            location=("word", "max_order"),
            code="word.complexity_family_budget",
            message="factor-family materialization exceeds the allocation bound",
        )
    families: list[tuple[tuple[str, ...], ...]] = []
    complexity: list[int] = []
    for order in range(max_order + 1):
        if order == 0:
            families.append(((),))
            complexity.append(1)
            continue
        analysis = factors_of_length(word, order)
        families.append(analysis.factors)
        complexity.append(len(analysis.factors))
    return FactorComplexityAnalysis(
        max_order=max_order,
        complexity=tuple(complexity),
        families=tuple(families),
    )


@dataclass(frozen=True, slots=True)
class RauzyGraphAnalysis:
    order: int
    vertices: tuple[tuple[str, ...], ...]
    edges: tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...]
    occurrences: tuple[tuple[int, ...], ...]


def rauzy_graph(word: FiniteWord, order: int) -> RauzyGraphAnalysis:
    """Return the Rauzy graph of the supplied prefix at the declared order.

    Vertices are distinct length-``order`` factors; edges are distinct
    length-``order+1`` factors with (prefix, factor, suffix) labels and
    occurrence positions. The scope is the supplied word only.
    """

    if type(order) is not int or not 0 <= order < len(word.letters):
        raise OperationDomainValidationError(
            location=("order",),
            code="word.rauzy_order_out_of_range",
            message="order must lie between 0 and word length minus one",
        )
    vertex_analysis = factors_of_length(word, order) if order else None
    edge_analysis = factors_of_length(word, order + 1)
    vertices = ((),) if order == 0 else vertex_analysis.factors  # type: ignore[union-attr]
    vertex_index = {vertex: index for index, vertex in enumerate(vertices)}
    edges: list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []
    for factor in edge_analysis.factors:
        prefix, suffix = factor[:-1], factor[1:]
        if prefix not in vertex_index or suffix not in vertex_index:
            raise RuntimeError("rauzy edge endpoints missing from vertex family")
        edges.append((prefix, factor, suffix))
    return RauzyGraphAnalysis(
        order=order,
        vertices=vertices,
        edges=tuple(edges),
        occurrences=edge_analysis.occurrences,
    )


def _iterated_images(
    morphism: WordMorphism, seeds: tuple[tuple[str, ...], ...], steps: int, limit: int
) -> tuple[tuple[str, ...], ...] | None:
    """Expand the final images if every seed fits its result carrier."""
    if steps == 0 or not any(seeds):
        return seeds
    rules = dict(zip(morphism.source_alphabet, morphism.images, strict=True))
    counts = {symbol: Counter(image) for symbol, image in rules.items()}
    # Substitution concatenates images, so lengths add with multiplicity. Even
    # at maximum input and depth, each letter's exact length is at most 10_000**16.
    lengths = dict.fromkeys(rules, 1)
    for _ in range(steps):
        lengths = {
            symbol: sum(n * lengths[child] for child, n in row.items())
            for symbol, row in counts.items()
        }
    if any(sum(lengths[symbol] for symbol in seed) > limit for seed in seeds):
        return None

    # Trace the dependencies from the requested roots. At each remaining
    # depth, every required image occurs inside an admitted final image.
    needed = [{symbol for seed in seeds for symbol in seed if lengths[symbol]}]
    for _ in range(steps):
        needed.append({child for symbol in needed[-1] for child in counts[symbol]})
    expanded: dict[str, tuple[str, ...]] = {
        symbol: (symbol,) for symbol in needed.pop()
    }
    for layer in reversed(needed):
        expanded = {symbol: _substitute(rules[symbol], expanded) for symbol in layer}
    expanded.update((symbol, ()) for symbol in rules if not lengths[symbol])
    return tuple(_substitute(seed, expanded) for seed in seeds)


def morphism_power(morphism: WordMorphism, exponent: int) -> WordMorphism:
    """Return ``morphism ** exponent`` with explicit source/target axes."""

    _require_morphism(morphism, location=("morphism",))
    _require_exponent(exponent)
    _require_endomorphism(morphism, location=("morphism",))
    seeds = tuple((symbol,) for symbol in morphism.source_alphabet)
    images = _iterated_images(morphism, seeds, exponent, MAX_MORPHISM_IMAGE_LENGTH)
    if images is None:
        raise OperationResourceAdmissionError(
            location=("morphism", "exponent"),
            code="word.morphism_power_budget",
            message=f"morphism power image exceeds the {MAX_MORPHISM_IMAGE_LENGTH}-letter bound",
        )
    return WordMorphism(
        source_alphabet=morphism.source_alphabet,
        target_alphabet=morphism.target_alphabet,
        images=images,
    )


def iterate_morphism(
    morphism: WordMorphism, word: FiniteWord, steps: int
) -> FiniteWord:
    """Return the ``steps``-fold iterate ``morphism**steps(word)``."""

    _require_morphism(morphism, location=("morphism",))
    _require_word(word, location=("word",))
    _require_steps(steps)
    _require_endomorphism(morphism, location=("morphism",))
    _require_apply_axis(morphism, word)
    images = _iterated_images(
        morphism, (word.letters,), steps, MAX_MORPHISM_OUTPUT_LENGTH
    )
    if images is None:
        raise OperationResourceAdmissionError(
            location=("word", "morphism", "steps"),
            code="word.morphism_iterate_budget",
            message=f"morphism iterate output exceeds the {MAX_MORPHISM_OUTPUT_LENGTH}-letter bound",
        )
    return FiniteWord(alphabet=word.alphabet, letters=images[0])


def incidence_matrix(morphism: WordMorphism) -> IntegerMatrix:
    """Return target-by-source counts in the canonical ZZ matrix carrier."""
    return IntegerMatrix(
        row_count=len(morphism.target_alphabet),
        column_count=len(morphism.source_alphabet),
        entries=tuple(
            tuple(image.count(target) for image in morphism.images)
            for target in morphism.target_alphabet
        ),
    )


def substitution_dependency_graph(
    substitution: Substitution,
) -> SubstitutionDependencyGraph:
    """Return every nonzero letter dependency in alphabet row order."""

    _require_dependency_occurrence_bound(substitution)
    morphism = substitution.morphism
    edges = tuple(
        SubstitutionDependencyEdge(
            source=source,
            target=target,
            multiplicity=image.count(target),
            positions=tuple(
                position for position, letter in enumerate(image) if letter == target
            ),
        )
        for source, image in zip(morphism.source_alphabet, morphism.images, strict=True)
        for target in morphism.target_alphabet
        if target in image
    )
    return SubstitutionDependencyGraph(substitution=substitution, edges=edges)


def fixed_point_prefix(
    source: ProlongableSubstitution, prefix_length: int
) -> FixedPointPrefixAnalysis:
    """Return the requested prefix from the least sufficient seed iterate."""

    require_fixed_point_prefix_budget(source, prefix_length)
    morphism = source.substitution.morphism
    image_map = dict(zip(morphism.source_alphabet, morphism.images, strict=True))
    current: tuple[str, ...] = (source.seed,)
    retained_prefix_lengths = [min(1, prefix_length)]
    depth = 0
    while len(current) < prefix_length:
        next_prefix: list[str] = []
        for letter in current:
            for output in image_map[letter]:
                next_prefix.append(output)
                if len(next_prefix) == prefix_length:
                    break
            if len(next_prefix) == prefix_length:
                break
        current = tuple(next_prefix)
        depth += 1
        retained_prefix_lengths.append(len(current))
    return FixedPointPrefixAnalysis(
        prefix=FiniteWord(
            alphabet=morphism.target_alphabet,
            letters=current[:prefix_length],
        ),
        least_iterate_depth=depth,
        retained_prefix_lengths=tuple(retained_prefix_lengths),
    )


def _boolean_product(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...]:
    product: list[int] = []
    for left_row in left:
        row = 0
        remaining = left_row
        while remaining:
            bit = remaining & -remaining
            row |= right[bit.bit_length() - 1]
            remaining ^= bit
        product.append(row)
    return tuple(product)


def substitution_primitivity_profile(
    dependency_graph: SubstitutionDependencyGraph,
) -> PrimitivityAnalysis:
    """Decide primitivity by Boolean powers through the Wielandt bound."""

    _require_dependency_occurrence_bound(dependency_graph.substitution)
    import networkx as nx

    alphabet = dependency_graph.substitution.morphism.source_alphabet
    images = dependency_graph.substitution.morphism.images
    expected_support = {
        (source, target)
        for source, image in zip(alphabet, images, strict=True)
        for target in image
    }
    actual_support = {(edge.source, edge.target) for edge in dependency_graph.edges}
    if actual_support != expected_support:
        raise PydanticCustomError(
            "word.dependency_support_mismatch",
            "dependency graph support must match the retained substitution",
        )
    index = {symbol: position for position, symbol in enumerate(alphabet)}
    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_nodes_from(alphabet)
    graph.add_edges_from((edge.source, edge.target) for edge in dependency_graph.edges)

    components = tuple(
        sorted(
            (
                tuple(sorted(component, key=index.__getitem__))
                for component in nx.strongly_connected_components(graph)
            ),
            key=lambda component: index[component[0]],
        )
    )
    irreducible = len(components) == 1
    aperiodic = nx.is_aperiodic(graph) if irreducible else None

    order = len(alphabet)
    exponent_upper_bound = 1 if order == 1 else (order - 1) ** 2 + 1
    adjacency_rows = [0] * order
    for edge in dependency_graph.edges:
        adjacency_rows[index[edge.source]] |= 1 << index[edge.target]
    adjacency = tuple(adjacency_rows)
    full_row = (1 << order) - 1
    power = adjacency
    least_positive_power = None
    for exponent in range(1, exponent_upper_bound + 1):
        if all(row == full_row for row in power):
            least_positive_power = exponent
            break
        power = _boolean_product(power, adjacency)

    primitive = least_positive_power is not None
    if primitive != (irreducible and aperiodic is True):
        raise RuntimeError("graph and Boolean-power primitivity criteria disagree")
    obstruction: Literal[
        "NONE", "REDUCIBLE_DEPENDENCY_GRAPH", "PERIODIC_DEPENDENCY_GRAPH"
    ]
    if primitive:
        obstruction = "NONE"
    elif not irreducible:
        obstruction = "REDUCIBLE_DEPENDENCY_GRAPH"
    else:
        obstruction = "PERIODIC_DEPENDENCY_GRAPH"

    return PrimitivityAnalysis(
        strongly_connected_components=components,
        irreducible=irreducible,
        aperiodic=aperiodic,
        primitive=primitive,
        least_positive_power=least_positive_power,
        exponent_upper_bound=exponent_upper_bound,
        obstruction=obstruction,
    )


__all__ = [
    "FactorAnalysis",
    "FactorComplexityAnalysis",
    "FixedPointPrefixAnalysis",
    "PeriodAnalysis",
    "PrimitivityAnalysis",
    "RauzyGraphAnalysis",
    "apply_morphism",
    "compose_morphisms",
    "conjugates",
    "factor_complexity_prefix",
    "factor_occurrences",
    "factors_of_length",
    "fixed_point_prefix",
    "incidence_matrix",
    "iterate_morphism",
    "morphism_image_lengths",
    "morphism_power",
    "parikh_vector",
    "periods",
    "prefix_function",
    "prefixes",
    "primitive_root",
    "rauzy_graph",
    "substitution_dependency_graph",
    "substitution_primitivity_profile",
    "suffixes",
    "verify_factors_length",
    "verify_incidence_matrix",
    "verify_periods",
    "verify_substitution_dependency_graph",
    "verify_substitution_fixed_point_prefix",
    "verify_substitution_primitivity_profile",
]


def verify_factors_length(claim: FactorsLengthResult) -> bool:
    """Verify factor slices and occurrence summaries against the source word."""

    try:
        analysis = factors_of_length(claim.word, claim.factor_length)
        return (
            claim.factors == analysis.factors
            and claim.occurrences == analysis.occurrences
            and claim.multiplicities == tuple(map(len, analysis.occurrences))
            and claim.first_occurrence
            == tuple(positions[0] for positions in analysis.occurrences)
            and claim.distinct_count == len(analysis.factors)
        )
    except OperationDomainValidationError:
        return False


def verify_periods(claim: PeriodsResult) -> bool:
    """Verify a period and primitivity profile against its source word."""

    try:
        analysis = periods(claim.word)
        return (
            claim.periods == analysis.periods
            and claim.least_period == analysis.least_period
            and claim.is_primitive == analysis.primitive
        )
    except PydanticCustomError:
        return False


def verify_incidence_matrix(claim: IncidenceMatrixResult) -> bool:
    """Verify a morphism incidence matrix against its alphabet axes."""

    try:
        return claim.matrix == incidence_matrix(claim.morphism)
    except PydanticCustomError:
        return False


def verify_substitution_dependency_graph(
    claim: SubstitutionDependencyGraphResult,
) -> bool:
    """Verify every dependency edge and occurrence against its substitution."""

    try:
        return claim.graph == substitution_dependency_graph(claim.substitution)
    except PydanticCustomError:
        return False


def verify_substitution_primitivity_profile(
    claim: SubstitutionPrimitivityProfileResult,
) -> bool:
    """Verify a substitution primitivity claim against its dependency graph."""

    try:
        analysis = substitution_primitivity_profile(claim.dependency_graph)
        return (
            claim.strongly_connected_components
            == analysis.strongly_connected_components
            and claim.irreducible == analysis.irreducible
            and claim.aperiodic == analysis.aperiodic
            and claim.primitive == analysis.primitive
            and claim.least_positive_power == analysis.least_positive_power
            and claim.exponent_upper_bound == analysis.exponent_upper_bound
            and claim.obstruction == analysis.obstruction
        )
    except PydanticCustomError:
        return False


def verify_substitution_fixed_point_prefix(
    claim: SubstitutionFixedPointPrefixResult,
) -> bool:
    """Verify a fixed-point prefix and iterate ledger against its source."""

    try:
        analysis = fixed_point_prefix(claim.source, claim.prefix_length)
        return (
            claim.prefix == analysis.prefix
            and claim.least_iterate_depth == analysis.least_iterate_depth
            and claim.retained_prefix_lengths == analysis.retained_prefix_lengths
        )
    except PydanticCustomError:
        return False
