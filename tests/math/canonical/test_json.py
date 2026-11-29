from __future__ import annotations

import hashlib

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from sympy import Integer

from jacobian._exact import CanonicalRational, require_bounded_rational
from jacobian.canonical import (
    CanonicalizationError,
    CanonicalLimits,
    canonicalize_json,
    encode_strict_json,
    format_canonical_integer,
    loads_strict_json,
    sha256_digest,
    strict_json_object_size,
)


def test_sha256_digest_uses_the_canonical_prefixed_format() -> None:
    for value in (b"", b"\x00", b"jacobian", b"\xde\xad\xbe\xef" * 100):
        assert sha256_digest(value) == "sha256:" + hashlib.sha256(value).hexdigest()


def test_format_canonical_integer_accepts_integral_backend_scalars() -> None:
    assert format_canonical_integer(Integer(-12)) == "-12"


def test_equivalent_rationals_have_identical_canonical_bytes() -> None:
    first = canonicalize_json({"weight": {"num": "2", "den": "4"}})
    second = canonicalize_json({"weight": {"num": "1", "den": "2"}})

    assert first == second == b'{"weight":{"den":"2","num":"1"}}'


def test_strict_json_encoding_preserves_unreduced_rationals_and_unicode() -> None:
    decomposed = "e\u0301"

    encoded = encode_strict_json(
        {"weight": {"num": "2", "den": "4"}, "label": decomposed}
    )

    assert encoded.decode("utf-8") == (
        f'{{"label":"{decomposed}","weight":{{"den":"4","num":"2"}}}}'
    )
    assert encode_strict_json(decomposed) == b'"e\xcc\x81"'


def test_canonical_encoding_enforces_only_a_caller_supplied_byte_limit() -> None:
    value = {"value": "longer than this boundary"}

    assert encode_strict_json(value)
    assert canonicalize_json(value)
    with pytest.raises(CanonicalizationError, match="configured size limit"):
        encode_strict_json(value, limits=CanonicalLimits(max_output_bytes=8))
    with pytest.raises(CanonicalizationError, match="configured size limit"):
        canonicalize_json(value, limits=CanonicalLimits(max_output_bytes=8))


@pytest.mark.parametrize(
    ("fields", "value"),
    [
        ((), {}),
        ((("value", 1),), {"value": 0}),
        (
            (('quoted"key', 1), ("é", 5)),
            {'quoted"key': 0, "é": [1, 2]},
        ),
    ],
)
def test_strict_json_object_size_matches_encoded_empty_single_and_escaped_keys(
    fields: tuple[tuple[str, int], ...], value: dict[str, object]
) -> None:
    assert strict_json_object_size(fields) == len(encode_strict_json(value))


@pytest.mark.parametrize(
    "value",
    [
        {"weight": 0.5},
        '{"x": 1, "x": 2}',
        {"weight": {"num": "1", "den": "0"}},
    ],
)
def test_ambiguous_or_inexact_json_is_rejected(value: object) -> None:
    with pytest.raises(CanonicalizationError, match=r"not allowed|duplicate|zero"):
        canonicalize_json(value)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ('{"value": NaN}', "non-finite JSON value is not allowed"),
        (
            '{"secret": 1, "secret": 2}',
            "duplicate JSON object key: 'secret'. Remove or rename one occurrence.",
        ),
        ({"value": (1, 2)}, "unsupported JSON value type"),
    ],
)
def test_canonical_errors_preserve_only_repair_relevant_context(
    value: object,
    message: str,
) -> None:
    with pytest.raises(CanonicalizationError) as raised:
        canonicalize_json(value)

    assert str(raised.value) == message
    assert "NaN" not in str(raised.value)
    assert "tuple" not in str(raised.value)


def test_canonical_rational_wire_model_rejects_unreduced_input() -> None:
    with pytest.raises(ValidationError) as error:
        CanonicalRational.model_validate_json(
            encode_strict_json({"num": "2", "den": "4"})
        )
    assert (
        error.value.errors()[0]["type"]
        == "canonical_rational.noncanonical_representation"
    )


@pytest.mark.parametrize(
    "value",
    [
        {"num": "-101", "den": "1"},
        {"num": "1", "den": "101"},
    ],
)
def test_bounded_rational_rejects_oversized_canonical_components(
    value: dict[str, str],
) -> None:
    max_digits = 2
    with pytest.raises(
        ValueError, match=rf"test rational exceeds the {max_digits}-digit bound"
    ):
        require_bounded_rational(
            CanonicalRational.model_validate_json(encode_strict_json(value)),
            max_digits=max_digits,
            label="test rational",
        )


@pytest.mark.parametrize("digits", [1, 2, 17, 256])
def test_rational_digit_bound_is_exact_across_binary_and_decimal_edges(
    digits: int,
) -> None:
    for magnitude in (
        1,
        2 ** (3 * digits) - 1,
        2 ** (3 * digits),
        10**digits - 1,
        10**digits,
    ):
        for value in (
            CanonicalRational(num=magnitude, den=1),
            CanonicalRational(num=-magnitude, den=1),
            CanonicalRational(num=1, den=magnitude),
        ):
            if len(str(magnitude)) <= digits:
                require_bounded_rational(value, max_digits=digits, label="component")
            else:
                with pytest.raises(ValueError, match="component exceeds"):
                    require_bounded_rational(
                        value, max_digits=digits, label="component"
                    )


def test_negative_zero_is_not_a_canonical_integer_encoding() -> None:
    with pytest.raises(CanonicalizationError, match=r"canonical decimal"):
        canonicalize_json({"num": "-0", "den": "1"})
    with pytest.raises(ValidationError) as error:
        CanonicalRational.model_validate_json(
            encode_strict_json({"num": "-0", "den": "1"})
        )
    assert error.value.errors()[0]["type"] == "string_pattern_mismatch"


def test_num_den_is_a_reserved_exact_rational_shape() -> None:
    assert canonicalize_json({"num": "2", "den": "4"}) == canonicalize_json(
        {"num": "1", "den": "2"}
    )


def test_num_den_schema_property_map_is_regular_json() -> None:
    encoded = canonicalize_json(
        {
            "num": {"type": "string"},
            "den": {"type": "string"},
        }
    )

    assert encoded == b'{"den":{"type":"string"},"num":{"type":"string"}}'


def test_unicode_bom_and_non_json_tuples_are_rejected() -> None:
    with pytest.raises(CanonicalizationError, match=r"BOM"):
        canonicalize_json(b'\xef\xbb\xbf{"value":1}')
    with pytest.raises(CanonicalizationError, match=r"unsupported JSON value type"):
        canonicalize_json({"value": (1, 2)})


def test_nesting_beyond_the_configured_limit_is_rejected() -> None:
    with pytest.raises(CanonicalizationError, match="depth"):
        canonicalize_json(
            {"a": {"b": {"c": {"d": 1}}}},
            limits=CanonicalLimits(max_depth=2),
        )


@pytest.mark.property
@settings(max_examples=100)
@given(
    numerator=st.integers(min_value=-(10**100), max_value=10**100),
    denominator=st.integers(min_value=1, max_value=10**50),
    scale=st.integers(min_value=1, max_value=10**12),
)
def test_scaled_rationals_have_the_same_canonical_bytes(
    numerator: int,
    denominator: int,
    scale: int,
) -> None:
    reduced = canonicalize_json({"num": str(numerator), "den": str(denominator)})
    scaled = canonicalize_json(
        {
            "num": str(numerator * scale),
            "den": str(denominator * scale),
        }
    )

    assert scaled == reduced


def test_strict_decoder_enforces_its_configured_depth() -> None:
    limits = CanonicalLimits(max_depth=2)
    assert loads_strict_json("[[0]]", limits=limits) == [[0]]
    with pytest.raises(CanonicalizationError, match="depth"):
        loads_strict_json("[[[0]]]", limits=limits)


def test_strict_decoder_reports_oversized_numeric_literals_as_encoding_errors() -> None:
    with pytest.raises(CanonicalizationError):
        loads_strict_json("9" * 5000)


def test_strict_decoder_reports_invalid_unicode_as_encoding_error() -> None:
    with pytest.raises(CanonicalizationError, match="UTF-8"):
        loads_strict_json('"\ud800"')


@pytest.mark.property
@given(
    units=st.lists(
        st.one_of(
            st.integers(0xD7FD, 0xD802),
            st.integers(0xDBFD, 0xDC02),
            st.integers(0xDFFD, 0xE002),
            st.integers(0, 0xFFFF),
        ),
        min_size=1,
        max_size=8,
    ),
)
@example(units=[0xD800])
@example(units=[0xDC00])
@example(units=[0xDBFF, 0xDFFF])
def test_escaped_json_strings_follow_utf16_pairing_rules(units: list[int]) -> None:
    encoded_units = b"".join(unit.to_bytes(2, "big") for unit in units)
    quoted = '"' + "".join(f"\\u{unit:04x}" for unit in units) + '"'
    document = "{" + quoted + ":[" + quoted + "]}"
    try:
        scalar_text = encoded_units.decode("utf-16-be")
    except UnicodeDecodeError:
        # Check both positions independently. An invalid key must not mask an invalid value.
        for source in ("{" + quoted + ":0}", "[" + quoted + "]"):
            with pytest.raises(CanonicalizationError, match="UTF-8"):
                loads_strict_json(source)
        native_key = {"".join(map(chr, units)): 0}
        for encode in (encode_strict_json, canonicalize_json):
            with pytest.raises(CanonicalizationError):
                encode(native_key)
    else:
        value = loads_strict_json(document)
        assert value == {scalar_text: [scalar_text]}
        assert loads_strict_json(encode_strict_json(value)) == value
