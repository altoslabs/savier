"""Tests of savier.feature_names."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from savier import feature_names

NEG = feature_names.NEG_CONTROL_PREFIXES


def _neg(name: object) -> bool:
    return bool(feature_names.neg_mask_for_column(pd.Series([name], dtype=object), NEG)[0])


def _excluded(name: object) -> bool:
    return bool(feature_names.excluded_mask_for_column(pd.Series([name], dtype=object))[0])


@pytest.mark.parametrize("name", ["UnassignedCodeword_0123", "unassignedcodeword_0123"])
def test_unassigned_codeword_is_excluded_in_any_case(name: str) -> None:
    assert (_excluded(name), _neg(name)) == (True, False)


@pytest.mark.parametrize(
    "name",
    [
        "NegControlProbe_00042",
        "negcontrolprobe_00042",
        "NegControlCodeword_0500",
        "Blank-0001",
        "BLANK_0097",
        "blank_0097",
        "antisense_PROX1",
        "ANTISENSE_PROX1",
    ],
)
def test_negative_controls_match_in_any_case(name: str) -> None:
    assert (_neg(name), _excluded(name)) == (True, False)


@pytest.mark.parametrize(
    "name",
    ["EPCAM", "DeprecatedCodeword_0001", "BlankX_1", "xNegControlProbe_1", "", None, 3.5],
)
def test_genes_deprecated_codewords_and_non_names_are_neither(name: object) -> None:
    assert (_neg(name), _excluded(name)) == (False, False)


_NAMES = [
    "EPCAM",
    "UnassignedCodeword_0001",
    "NegControlProbe_00042",
    "DeprecatedCodeword_0002",
    "BLANK_0097",
    "unassignedcodeword_0003",
    "antisense_PROX1",
]


def test_dictionary_encoded_column_gives_the_same_mask() -> None:
    plain = pd.Series(_NAMES * 3, dtype="object")
    encoded = plain.astype("category")

    np.testing.assert_array_equal(
        feature_names.excluded_mask_for_column(plain),
        feature_names.excluded_mask_for_column(encoded),
    )
    np.testing.assert_array_equal(
        feature_names.neg_mask_for_column(plain, NEG),
        feature_names.neg_mask_for_column(encoded, NEG),
    )


def test_the_slide_masks_are_the_column_masks() -> None:
    is_real, is_neg = feature_names.build_feature_masks(_NAMES, NEG)
    names = pd.Series(_NAMES)
    excluded = feature_names.excluded_mask_for_column(names)
    np.testing.assert_array_equal(is_neg, feature_names.neg_mask_for_column(names, NEG))
    np.testing.assert_array_equal(is_real, ~is_neg & ~excluded)
    assert is_real.tolist() == [True, False, False, True, False, False, False]


def test_image_qc_and_molecule_qc_use_one_negative_control_definition() -> None:
    from savier.imageqc.snr import slide, transcripts
    from savier.moleculeqc import features as molecule_features

    assert transcripts.neg_mask_for_column is feature_names.neg_mask_for_column
    assert molecule_features.neg_mask_for_column is feature_names.neg_mask_for_column
    assert slide.build_feature_masks is feature_names.build_feature_masks


@pytest.mark.parametrize(
    "prefixes", [feature_names.NEG_CONTROL_PREFIXES, ("MyControl_",), ("Blank", "EPCAM")]
)
def test_both_analyses_select_the_same_negative_controls(
    prefixes: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from savier.moleculeqc import features as molecule_features

    names = [
        "EPCAM",
        "NegControlProbe_00042",
        "Blank-0001",
        "blankx_2",
        "antisense_PROX1",
        "MyControl_1",
        "mycontrol_2",
        "UnassignedCodeword_0001",
    ]
    _, is_neg = feature_names.build_feature_masks(names, prefixes)
    image_controls = {name for name, neg in zip(names, is_neg, strict=True) if neg}

    seen: list[set[str]] = []

    def record(counts: pd.Series) -> tuple[float, float]:
        seen.append(set(counts.index))
        return 0.0, 1.0

    monkeypatch.setattr(molecule_features, "calculate_noise_bound", record)
    molecule_features.scaled_noise_threshold(pd.Series(names), len(names), prefixes)
    assert seen == [image_controls]


@pytest.mark.parametrize("prefixes", [(), ("",), ("NegControl", "")])
def test_an_empty_prefix_list_or_prefix_raises(prefixes: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        feature_names.prefix_tuple(prefixes)


def test_one_string_is_one_prefix() -> None:
    assert feature_names.prefix_tuple("NegControl") == ("NegControl",)
