"""Supported native first-order term-rewriting operations."""

from typing import Literal

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.logic.term_rewriting._kernel import (
    _bounded_unify,
    _critical_pairs,
    _expanded_node_count,
    _NormalizationBudgetError,
    _term_node_count,
    _validate_critical_pair_source,
    _variable_symbols,
    apply_substitution,
    critical_pairs,
    match,
    normal_form,
    rewrite_steps,
    selected_rewrite_step,
    term_at_position,
    unify,
)
from jacobian.math.logic.term_rewriting._models import (
    CriticalPairsResult,
    MatchingResult,
    NormalFormResult,
    RewriteStepResult,
    RewriteStepSelection,
    SubstitutionResult,
    UnificationResult,
)
from jacobian.math.logic.term_rewriting.values import (
    MAX_NORMAL_FORM_RESULT_NODES,
    MAX_REWRITE_APPLICATIONS,
    MAX_REWRITE_RESULT_NODES,
    MAX_RULES,
    MAX_SUBSTITUTION_BINDINGS,
    MAX_TERM_NODES,
    RankedSignature,
    RewriteApplication,
    RewriteRule,
    Substitution,
    Term,
    _require_term_depth,
    _require_term_nodes,
)

__all__ = [
    "apply_substitution",
    "critical_pairs",
    "critical_pairs_result",
    "match",
    "matching_result",
    "normal_form",
    "normal_form_result",
    "rewrite_step_result",
    "rewrite_steps",
    "selected_rewrite_step",
    "substitution_result",
    "term_at_position",
    "unification_result",
    "unify",
]


def _domain_error(
    error: ValueError,
    *,
    fallback_code: str,
    location: tuple[str | int, ...],
) -> OperationDomainValidationError:
    return OperationDomainValidationError(
        location=location,
        code=getattr(error, "type", f"term_rewriting.{fallback_code}"),
        message=str(error),
    )


def _admit_terms(
    signature: RankedSignature,
    terms: tuple[Term, ...],
    *,
    location: tuple[str | int, ...],
) -> None:
    try:
        for term in terms:
            signature.validate_term(term)
            _require_term_nodes(term, maximum=MAX_TERM_NODES)
        _require_term_depth(*terms)
    except ValueError as error:
        raise _domain_error(
            error, fallback_code="signature", location=location
        ) from error


def _rule_terms(rules: tuple[RewriteRule, ...]) -> tuple[Term, ...]:
    return tuple(side for rule in rules for side in (rule.lhs, rule.rhs))


def _require_binding_count(count: int) -> None:
    if count > MAX_SUBSTITUTION_BINDINGS:
        raise OperationResourceAdmissionError(
            location=("substitution", "mapping"),
            code="term_rewriting.substitution_bindings",
            message=(
                "substitution binding count exceeds the supported bound of "
                f"{MAX_SUBSTITUTION_BINDINGS}"
            ),
        )


def _require_rewrite_result_nodes(
    applications: tuple[RewriteApplication, ...],
    *,
    limit: int = MAX_REWRITE_RESULT_NODES,
) -> None:
    nodes = 0
    for application in applications:
        nodes += _term_node_count(application.term)
        nodes += sum(
            _term_node_count(value)
            for value in application.substitution.mapping.values()
        )
    if nodes > limit:
        raise OperationResourceAdmissionError(
            location=("result",),
            code="term_rewriting.result_nodes",
            message=f"rewrite result nodes exceed the supported bound of {limit}",
        )


def _require_application_work(term: Term, rules: tuple[RewriteRule, ...]) -> None:
    estimated = _term_node_count(term) * len(rules)
    if estimated > MAX_REWRITE_APPLICATIONS:
        raise OperationResourceAdmissionError(
            location=("term", "rules"),
            code="term_rewriting.application_work",
            message=(
                "rewrite position/rule work exceeds the supported bound of "
                f"{MAX_REWRITE_APPLICATIONS}"
            ),
        )


def _term_variable_occurrences(term: Term) -> int:
    """Count variable occurrences without constructing a substituted term."""
    count = 0
    stack = [term]
    while stack:
        current = stack.pop()
        if current.is_variable:
            count += 1
        else:
            stack.extend(current.children)
    return count


def _rewrite_application_upper_bound(source_nodes: int, rule: RewriteRule) -> int:
    """Bound one retained application before matching or rewriting it."""
    expanded_rhs = _term_node_count(
        rule.rhs
    ) + source_nodes * _term_variable_occurrences(rule.rhs)
    retained_bindings = len(_variable_symbols(rule.lhs)) * source_nodes
    # The source term is charged conservatively in full; the exact redex
    # subtraction is only knowable after matching and would weaken admission.
    return source_nodes + expanded_rhs + retained_bindings


def _require_rewrite_result_envelope(
    term: Term,
    rules: tuple[RewriteRule, ...],
    selection: RewriteStepSelection | None,
    *,
    limit: int = MAX_REWRITE_RESULT_NODES,
) -> None:
    """Admit retained source/rules and every application before enumeration."""
    source_nodes = _term_node_count(term)
    retained_nodes = source_nodes + sum(
        _term_node_count(rule.lhs) + _term_node_count(rule.rhs) for rule in rules
    )
    if selection is None:
        application_count = source_nodes * len(rules)
        application_cost = max(
            (_rewrite_application_upper_bound(source_nodes, rule) for rule in rules),
            default=0,
        )
    else:
        application_count = 1
        application_cost = _rewrite_application_upper_bound(
            source_nodes, rules[selection.rule_index]
        )
    total = retained_nodes + application_count * application_cost
    if total > limit:
        raise OperationResourceAdmissionError(
            location=("result",),
            code="term_rewriting.result_nodes",
            message=(
                "retained rewrite source and applications exceed the supported "
                f"node bound of {limit}"
            ),
        )


def _require_substitution_result_envelope(
    term: Term,
    substitution: Substitution,
    result_nodes: int,
    *,
    limit: int = MAX_REWRITE_RESULT_NODES,
) -> None:
    """Admit source, every retained mapping value, and result before applying."""
    retained_nodes = _term_node_count(term) + sum(
        _term_node_count(value) for value in substitution.mapping.values()
    )
    if retained_nodes + result_nodes > limit:
        raise OperationResourceAdmissionError(
            location=("result",),
            code="term_rewriting.result_nodes",
            message=(
                "retained substitution source, bindings, and result exceed the "
                f"supported node bound of {limit}"
            ),
        )


def substitution_result(
    signature: RankedSignature,
    term: Term,
    substitution: Substitution,
) -> SubstitutionResult:
    """Apply a substitution to a term after signature and depth admission."""

    _require_binding_count(len(substitution.mapping))
    replacements = tuple(substitution.mapping.values())
    _admit_terms(signature, (term, *replacements), location=("term",))
    estimated_nodes = _expanded_node_count(
        term,
        {key: _term_node_count(value) for key, value in substitution.mapping.items()},
    )
    _require_substitution_result_envelope(term, substitution, estimated_nodes)
    result = apply_substitution(term, substitution.mapping)
    _require_term_nodes(result, maximum=MAX_REWRITE_RESULT_NODES)
    try:
        _require_term_depth(result)
    except ValueError as error:
        raise _domain_error(
            error, fallback_code="term_depth", location=("substitution",)
        ) from error
    return SubstitutionResult._from_kernel(
        signature=signature,
        term=term,
        substitution=substitution,
        result=result,
    )


def matching_result(
    signature: RankedSignature,
    pattern: Term,
    subject: Term,
) -> MatchingResult:
    """Match a canonical pattern and subject after signature admission."""

    _admit_terms(signature, (pattern, subject), location=("pattern",))
    _require_binding_count(len(_variable_symbols(pattern)))
    result = match(pattern, subject)
    if result is None:
        return MatchingResult._from_kernel(
            signature=signature,
            pattern=pattern,
            subject=subject,
            matched=False,
            substitution={},
        )
    return MatchingResult._from_kernel(
        signature=signature,
        pattern=pattern,
        subject=subject,
        matched=True,
        substitution=result,
    )


def unification_result(
    signature: RankedSignature,
    left: Term,
    right: Term,
) -> UnificationResult:
    """Unify canonical terms after signature and result-depth admission."""

    _admit_terms(signature, (left, right), location=("left",))
    try:
        result = _bounded_unify(left, right)
    except ValueError as error:
        fallback_code = (
            "substitution_bindings"
            if "substitution bindings" in str(error)
            else "unification_bound"
        )
        raise OperationResourceAdmissionError(
            location=("left", "right"),
            code=f"term_rewriting.{fallback_code}",
            message=str(error),
        ) from error
    if result is not None:
        try:
            _require_term_depth(*result.values())
        except ValueError as error:
            raise _domain_error(
                error,
                fallback_code="unification_bound",
                location=("left", "right"),
            ) from error
    if result is None:
        return UnificationResult._from_kernel(
            signature=signature,
            left=left,
            right=right,
            unified=False,
            substitution={},
        )
    return UnificationResult._from_kernel(
        signature=signature,
        left=left,
        right=right,
        unified=True,
        substitution=result,
    )


def rewrite_step_result(
    signature: RankedSignature,
    term: Term,
    rules: tuple[RewriteRule, ...],
    selection: RewriteStepSelection | None,
) -> RewriteStepResult:
    """Enumerate or select one rewrite step for canonical source values."""

    _admit_terms(
        signature,
        (term, *_rule_terms(rules)),
        location=("term", "rules"),
    )
    if selection is None:
        _require_application_work(term, rules)
    elif selection.rule_index >= len(rules):
        # Preserve the existing typed selection error path below.
        pass
    else:
        _require_rewrite_result_envelope(term, rules, selection)
    if selection is None:
        _require_rewrite_result_envelope(term, rules, selection)
    scope: Literal["ALL_APPLICABLE_STEPS", "SELECTED_STEP"]
    try:
        if selection is None:
            applications = rewrite_steps(term, rules)
            scope = "ALL_APPLICABLE_STEPS"
        else:
            if selection.rule_index >= len(rules):
                raise ValueError("selected rule_index is out of range")
            term_at_position(term, selection.position)
            application = selected_rewrite_step(
                term,
                rules,
                selection.position,
                selection.rule_index,
            )
            applications = () if application is None else (application,)
            scope = "SELECTED_STEP"
        _require_term_depth(*(application.term for application in applications))
        _require_binding_count(
            max(
                (len(application.substitution.mapping) for application in applications),
                default=0,
            )
        )
        _require_rewrite_result_nodes(applications)
    except OperationResourceAdmissionError:
        raise
    except ValueError as error:
        code = (
            "term_depth"
            if "term depth" in str(error)
            else "selection_rule_index"
            if "rule_index" in str(error)
            else "selection_position"
        )
        raise _domain_error(
            error, fallback_code=code, location=("selection",)
        ) from error
    return RewriteStepResult._from_kernel(
        signature=signature,
        source_term=term,
        rules=rules,
        selection=selection,
        scope=scope,
        applications=applications,
    )


def normal_form_result(
    signature: RankedSignature,
    term: Term,
    rules: tuple[RewriteRule, ...],
    strategy: Literal["LEFTMOST_OUTERMOST_RULE_ORDER"],
    max_steps: int,
) -> NormalFormResult:
    """Run bounded canonical normalization after signature admission."""

    if (
        strategy != "LEFTMOST_OUTERMOST_RULE_ORDER"
        or type(max_steps) is not int
        or not 1 <= max_steps <= 1000
        or not 1 <= len(rules) <= MAX_RULES
    ):
        raise OperationDomainValidationError(
            location=("strategy", "max_steps", "rules"),
            code="term_rewriting.normal_form_request",
            message="normalization requires the declared strategy, 1 to 1000 steps and an admitted nonempty rule list",
        )
    source_term = term
    _admit_terms(
        signature,
        (term, *_rule_terms(rules)),
        location=("term", "rules"),
    )
    retained = _term_node_count(term) + sum(
        _term_node_count(side) for side in _rule_terms(rules)
    )
    try:
        term, status, steps, next_step = normal_form(
            term,
            rules,
            max_steps,
            cumulative_node_limit=MAX_NORMAL_FORM_RESULT_NODES - retained,
        )
        observed = (term,) if next_step is None else (term, next_step.term)
        _require_term_depth(*observed)
        if next_step is not None:
            _require_binding_count(len(next_step.substitution.mapping))
            _require_rewrite_result_nodes(
                (next_step,), limit=MAX_NORMAL_FORM_RESULT_NODES
            )
        if _term_node_count(term) > MAX_NORMAL_FORM_RESULT_NODES:
            raise OperationResourceAdmissionError(
                location=("result",),
                code="term_rewriting.normal_form_nodes",
                message=(
                    "normal-form result nodes exceed the supported bound of "
                    f"{MAX_NORMAL_FORM_RESULT_NODES}"
                ),
            )
    except _NormalizationBudgetError as error:
        raise OperationResourceAdmissionError(
            location=("term", "rules"),
            code="term_rewriting.normal_form_bound",
            message=str(error),
        ) from error
    except OperationResourceAdmissionError:
        raise
    except ValueError as error:
        fallback_code = (
            "term_depth" if "term depth" in str(error) else "normal_form_bound"
        )
        raise _domain_error(
            error, fallback_code=fallback_code, location=("term", "rules")
        ) from error
    return NormalFormResult._from_kernel(
        signature=signature,
        source_term=source_term,
        rules=rules,
        strategy=strategy,
        max_steps=max_steps,
        term=term,
        status=status,
        steps=steps,
        next_step=next_step,
    )


def critical_pairs_result(
    signature: RankedSignature,
    rules: tuple[RewriteRule, ...],
) -> CriticalPairsResult:
    """Compute the complete critical-pair profile for canonical rule values."""

    try:
        _validate_critical_pair_source(signature, rules)
        _require_term_depth(*_rule_terms(rules))
    except ValueError as error:
        raise _domain_error(
            error, fallback_code="critical_pair_source", location=("rules",)
        ) from error
    return CriticalPairsResult._from_kernel(
        signature=signature,
        rules=rules,
        profile=_critical_pairs(signature, rules),
    )
