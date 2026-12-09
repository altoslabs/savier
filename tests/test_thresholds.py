"""Tests for threshold loading."""

from __future__ import annotations

import ast
import copy
import hashlib
import re
from collections.abc import Callable, Iterator
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest

from savier.exceptions import ThresholdConfigError
from savier.thresholds import (
    IMAGEQC_THRESHOLDS_RESOURCE,
    MOLECULEQC_THRESHOLDS_RESOURCE,
    SPATIALQM_METRICS,
    Thresholds,
    channel_config,
    read_imageqc_thresholds,
    read_moleculeqc_thresholds,
    spatialqm_metric,
)
from tests.helpers_thresholds import write_threshold_file
from tests.reference_thresholds import IMAGEQC_LEAVES, MOLECULEQC_LEAVES

Loader = Callable[..., Thresholds]


LOADERS = [
    pytest.param(read_imageqc_thresholds, "imageqc", id="imageqc"),
    pytest.param(read_moleculeqc_thresholds, "moleculeqc", id="moleculeqc"),
]


#: One leaf of each packaged file.
SAMPLE_LEAF = {"imageqc": "channels/DAPI/focus_warn", "moleculeqc": "fov_density/z_warn"}


def _leaves(tree: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    for key, value in tree.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from _leaves(value, f"{path}/")
        else:
            yield path, value


def _parent(tree: dict[str, Any], path: str) -> tuple[dict[str, Any], str]:
    *parents, leaf = path.split("/")
    for key in parents:
        tree = tree[key]
    return tree, leaf


def _set(tree: dict[str, Any], path: str, value: Any) -> None:
    parent, leaf = _parent(tree, path)
    parent[leaf] = value


def _delete(tree: dict[str, Any], path: str) -> None:
    parent, leaf = _parent(tree, path)
    del parent[leaf]


@pytest.fixture
def imageqc_copy() -> dict[str, Any]:
    return copy.deepcopy(read_imageqc_thresholds().config)


@pytest.mark.parametrize(
    ("loader", "expected"),
    [(read_imageqc_thresholds, IMAGEQC_LEAVES), (read_moleculeqc_thresholds, MOLECULEQC_LEAVES)],
    ids=["imageqc", "moleculeqc"],
)
def test_packaged_leaves_equal_the_expected_leaves(
    loader: Loader, expected: dict[str, Any]
) -> None:
    assert dict(_leaves(loader().config)) == expected


@pytest.mark.parametrize(("loader", "section"), LOADERS)
def test_explicit_path_replaces_the_packaged_file(
    loader: Loader, section: str, tmp_path: Path
) -> None:
    tree = copy.deepcopy(loader().config)
    _set(tree, SAMPLE_LEAF[section], 0.25)  # below its fail cut, so the pair stays ordered
    assert loader(write_threshold_file(tmp_path, section, tree)).config == tree


@pytest.mark.parametrize(("loader", "section"), LOADERS)
def test_explicit_path_accepts_a_string(loader: Loader, section: str, tmp_path: Path) -> None:
    tree = loader().config
    assert loader(str(write_threshold_file(tmp_path, section, tree))).config == tree


@pytest.mark.parametrize(("loader", "section"), LOADERS)
def test_missing_leaf_raises_and_names_the_path(
    loader: Loader, section: str, tmp_path: Path
) -> None:
    tree = copy.deepcopy(loader().config)
    _delete(tree, SAMPLE_LEAF[section])
    with pytest.raises(ThresholdConfigError, match=f"missing leaves: {SAMPLE_LEAF[section]}$"):
        loader(write_threshold_file(tmp_path, section, tree))


def test_every_missing_leaf_is_named(tmp_path: Path) -> None:
    with pytest.raises(ThresholdConfigError) as info:
        read_imageqc_thresholds(write_threshold_file(tmp_path, "imageqc", {"lap_sigma": 1.0}))
    required = [path for path in IMAGEQC_LEAVES if "intensity_critical_v" not in path]
    named = str(info.value).split("missing leaves: ", 1)[1].split(", ")
    assert named == required[1:]


@pytest.mark.parametrize(("loader", "section"), LOADERS)
def test_unknown_leaf_raises_and_names_the_path(
    loader: Loader, section: str, tmp_path: Path
) -> None:
    tree = copy.deepcopy(loader().config)
    typo = f"{SAMPLE_LEAF[section]}_typo"
    _set(tree, typo, 1.0)
    with pytest.raises(ThresholdConfigError, match=f"unknown leaves: {typo}$"):
        loader(write_threshold_file(tmp_path, section, tree))


def test_leaf_replaced_by_a_mapping_raises(imageqc_copy: dict[str, Any], tmp_path: Path) -> None:
    imageqc_copy["lap_sigma"] = {"value": 1.0}
    with pytest.raises(
        ThresholdConfigError, match="missing leaves: lap_sigma; unknown leaves: lap_sigma/value$"
    ):
        read_imageqc_thresholds(write_threshold_file(tmp_path, "imageqc", imageqc_copy))


def test_null_channel_section_raises(imageqc_copy: dict[str, Any], tmp_path: Path) -> None:
    imageqc_copy["channels"]["DAPI"] = None
    with pytest.raises(ThresholdConfigError, match="unknown leaves: channels/DAPI$"):
        read_imageqc_thresholds(write_threshold_file(tmp_path, "imageqc", imageqc_copy))


def test_versioned_floors_can_be_left_out(imageqc_copy: dict[str, Any], tmp_path: Path) -> None:
    for channel in imageqc_copy["channels"].values():
        del channel["intensity_critical_v3"], channel["intensity_critical_v4"]
    path = write_threshold_file(tmp_path, "imageqc", imageqc_copy)
    assert read_imageqc_thresholds(path).config == imageqc_copy


@pytest.mark.parametrize("channel", ["DAPI", "boundary", "intRNA"])
def test_a_new_versioned_floor_loads(
    imageqc_copy: dict[str, Any], channel: str, tmp_path: Path
) -> None:
    imageqc_copy["channels"][channel]["intensity_critical_v15"] = 70
    path = write_threshold_file(tmp_path, "imageqc", imageqc_copy)
    assert read_imageqc_thresholds(path).config["channels"][channel]["intensity_critical_v15"] == 70


@pytest.mark.parametrize(
    "path",
    [
        "channels/DAPI/intensity_critical_vX",
        "channels/DAPI/intensity_critical_v",
        "channels/other/intensity_critical_v3",
        "snr/image_snr_db/intensity_critical_v3",
        "intensity_critical_v3",
    ],
)
def test_a_versioned_floor_outside_the_pattern_raises(
    imageqc_copy: dict[str, Any], path: str, tmp_path: Path
) -> None:
    if path.startswith("channels/other/"):
        imageqc_copy["channels"]["other"] = {}
    _set(imageqc_copy, path, 70)
    with pytest.raises(ThresholdConfigError, match=f"unknown leaves: {path}$"):
        read_imageqc_thresholds(write_threshold_file(tmp_path, "imageqc", imageqc_copy))


def test_channel_names_load_in_any_case(imageqc_copy: dict[str, Any], tmp_path: Path) -> None:
    channels = imageqc_copy["channels"]
    imageqc_copy["channels"] = {name.upper(): value for name, value in channels.items()}
    loaded = read_imageqc_thresholds(write_threshold_file(tmp_path, "imageqc", imageqc_copy)).config
    assert channel_config(loaded["channels"], "intRNA") == channels["intRNA"]


def test_a_channel_given_twice_raises(imageqc_copy: dict[str, Any], tmp_path: Path) -> None:
    imageqc_copy["channels"]["dapi"] = copy.deepcopy(imageqc_copy["channels"]["DAPI"])
    with pytest.raises(ThresholdConfigError, match="channels/dapi/.* repeats channels/DAPI/"):
        read_imageqc_thresholds(write_threshold_file(tmp_path, "imageqc", imageqc_copy))


def test_a_key_holding_a_slash_is_not_a_nested_path(
    imageqc_copy: dict[str, Any], tmp_path: Path
) -> None:
    del imageqc_copy["snr"]["roi_tx"]["ratio_warn"]
    imageqc_copy["snr/roi_tx/ratio_warn"] = 60.0
    with pytest.raises(ThresholdConfigError, match="unknown leaves: snr/roi_tx/ratio_warn$"):
        read_imageqc_thresholds(write_threshold_file(tmp_path, "imageqc", imageqc_copy))


def test_a_flat_versioned_floor_key_raises(imageqc_copy: dict[str, Any], tmp_path: Path) -> None:
    imageqc_copy["channels/DAPI/intensity_critical_v5"] = 70
    with pytest.raises(
        ThresholdConfigError, match="unknown leaves: channels/DAPI/intensity_critical_v5$"
    ):
        read_imageqc_thresholds(write_threshold_file(tmp_path, "imageqc", imageqc_copy))


def test_an_unknown_spatialqm_metric_raises_and_names_it(
    imageqc_copy: dict[str, Any], tmp_path: Path
) -> None:
    imageqc_copy["snr"]["slide_spatialqm"]["metric"] = "pct_genes_above_negs"
    path = write_threshold_file(tmp_path, "imageqc", imageqc_copy)
    with pytest.raises(ThresholdConfigError) as raised:
        read_imageqc_thresholds(path)
    message = str(raised.value)
    assert str(path) in message
    assert "'pct_genes_above_negs'" in message
    assert all(f"'{name}'" in message for name in SPATIALQM_METRICS), message


@pytest.mark.parametrize("metric", SPATIALQM_METRICS)
def test_each_spatialqm_metric_loads(
    metric: str, imageqc_copy: dict[str, Any], tmp_path: Path
) -> None:
    imageqc_copy["snr"]["slide_spatialqm"]["metric"] = metric
    path = write_threshold_file(tmp_path, "imageqc", imageqc_copy)
    assert read_imageqc_thresholds(path).config["snr"]["slide_spatialqm"]["metric"] == metric


@pytest.mark.parametrize(("loader", "section"), LOADERS)
def test_missing_file_raises(loader: Loader, section: str, tmp_path: Path) -> None:
    with pytest.raises(ThresholdConfigError, match="cannot read"):
        loader(tmp_path / "absent.yaml")


@pytest.mark.parametrize(("loader", "section"), LOADERS)
def test_non_utf8_file_raises(loader: Loader, section: str, tmp_path: Path) -> None:
    latin1 = tmp_path / "latin1.yaml"
    latin1.write_bytes(f"{section}:\n  name: caf\xe9\n".encode("latin-1"))
    with pytest.raises(ThresholdConfigError, match="cannot read"):
        loader(latin1)


@pytest.mark.parametrize(("loader", "section"), LOADERS)
def test_invalid_yaml_raises(loader: Loader, section: str, tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(f"{section}: [unclosed\n", encoding="utf-8")
    with pytest.raises(ThresholdConfigError, match="not valid YAML"):
        loader(bad)


@pytest.mark.parametrize(("loader", "section"), LOADERS)
def test_non_mapping_yaml_raises(loader: Loader, section: str, tmp_path: Path) -> None:
    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("just a string\n", encoding="utf-8")
    with pytest.raises(ThresholdConfigError, match="not a mapping"):
        loader(scalar)


@pytest.mark.parametrize(
    "text",
    ["something_else:\n  a: 1\n", "{section}:\n", "image_qc:\n  a: 1\n", "molecule_qc:\n  a: 1\n"],
    ids=["other-section", "empty-section", "image-qc-name", "molecule-qc-name"],
)
@pytest.mark.parametrize(("loader", "section"), LOADERS)
def test_missing_section_raises(loader: Loader, section: str, text: str, tmp_path: Path) -> None:
    other = tmp_path / "other.yaml"
    other.write_text(text.format(section=section), encoding="utf-8")
    with pytest.raises(ThresholdConfigError, match=f"no '{section}' section"):
        loader(other)


@pytest.mark.parametrize("requested", ["DAPI", "dapi", "DaPi"])
def test_channel_lookup_is_case_insensitive(requested: str) -> None:
    assert channel_config({"DAPI": {"critical": 500}}, requested) == {"critical": 500}


def test_missing_channel_raises() -> None:
    with pytest.raises(KeyError, match="intRNA"):
        channel_config({"DAPI": {}, "boundary": {}}, "intRNA")


def test_null_channel_entry_raises() -> None:
    with pytest.raises(ThresholdConfigError, match="'DAPI'"):
        channel_config({"DAPI": None}, "DAPI")


def test_packaged_imageqc_file_has_the_channel_sections_the_code_reads() -> None:
    thresholds = read_imageqc_thresholds().config
    assert set(thresholds["channels"]) == {"DAPI", "boundary", "intRNA"}


@pytest.mark.parametrize(
    ("reader", "resource"),
    [
        (read_imageqc_thresholds, IMAGEQC_THRESHOLDS_RESOURCE),
        (read_moleculeqc_thresholds, MOLECULEQC_THRESHOLDS_RESOURCE),
    ],
)
def test_record_of_the_packaged_file_hashes_its_bytes(
    reader: Callable[..., Thresholds], resource: str
) -> None:
    record = reader().record
    data = (files("savier") / "data" / resource).read_bytes()
    assert record == {
        "source": "packaged",
        "resource": f"savier/data/{resource}",
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _packaged_copy(path: Path) -> bytes:
    data = (files("savier") / "data" / IMAGEQC_THRESHOLDS_RESOURCE).read_bytes() + b"# copy\n"
    path.write_bytes(data)
    return data


def test_record_of_a_given_file_names_that_file(tmp_path: Path) -> None:
    path = tmp_path / "t.yaml"
    data = _packaged_copy(path)
    record = read_imageqc_thresholds(str(path)).record
    assert record == {
        "source": "file",
        "path": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def test_record_keeps_a_relative_path_as_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _packaged_copy(Path("t.yaml"))
    assert read_imageqc_thresholds("./t.yaml").record["path"] == "./t.yaml"


#: Each ordered pair with two numbers in the packaged file, as (low, high): low must not
#: exceed high. The DAPI pairs use the file's own channel key.
IMAGEQC_PAIRS = [
    ("channels/DAPI/focus_warn", "channels/DAPI/focus_fail"),
    ("channels/DAPI/lap_focus_corr_fail", "channels/DAPI/lap_focus_corr_warn"),
    ("focus/low_texture_cell_warn", "focus/low_texture_cell_fail"),
    (
        "focus/gmm_2d_laplacian_component_separation_fail",
        "focus/gmm_2d_laplacian_component_separation_warn",
    ),
    ("snr/image_snr_db/fail", "snr/image_snr_db/warn"),
    ("snr/roi_tx/ratio_fail", "snr/roi_tx/ratio_warn"),
    ("snr/roi_tx/neg_pct_warn", "snr/roi_tx/neg_pct_fail"),
    ("snr/neg_spatial/quadrant_spread_warn", "snr/neg_spatial/quadrant_spread_fail"),
    ("snr/neg_spatial/moran_warn", "snr/neg_spatial/moran_fail"),
    ("snr/slide_plummer/fail_below", "snr/slide_plummer/pass_min"),
    ("snr/slide_spatialqm/fail", "snr/slide_spatialqm/warn"),
]
MOLECULEQC_PAIRS = [
    (
        "codeword_categories/decoded_gene_combined/warn_min",
        "codeword_categories/decoded_gene_combined/pass_min",
    ),
    (
        "codeword_categories/unassigned_codeword/pass_max",
        "codeword_categories/unassigned_codeword/warn_max",
    ),
    (
        "codeword_categories/negative_control_probe/pass_max",
        "codeword_categories/negative_control_probe/warn_max",
    ),
    ("noise_filter/pct_filtered_pass_max", "noise_filter/pct_filtered_warn_max"),
    ("yield/total_molecules_warn_min", "yield/total_molecules_pass_min"),
    ("qv/pct_above_qv20_warn_min", "qv/pct_above_qv20_pass_min"),
    ("fov_consistency/z_warn", "fov_consistency/z_fail"),
    ("fov_consistency/sample_pct_fail_warn", "fov_consistency/sample_pct_fail_fail"),
    ("fov_density/z_warn", "fov_density/z_fail"),
    ("cell_size/median_pass_min", "cell_size/median_pass_max"),
    ("nucleus_molecule_fraction/median_pass_min", "nucleus_molecule_fraction/median_pass_max"),
    (
        "segmentation/nucleus_to_cell_median_pass_min",
        "segmentation/nucleus_to_cell_median_pass_max",
    ),
    (
        "nucleus_coverage/pct_cells_no_nucleus_pass_max",
        "nucleus_coverage/pct_cells_no_nucleus_warn_max",
    ),
    ("nuclear_density/per_100um2_warn_min", "nuclear_density/per_100um2_pass_min"),
    ("empty_cells/pct_pass_max", "empty_cells/pct_warn_max"),
]
INVERTIBLE_PAIRS = [
    (read_imageqc_thresholds, "imageqc", low, high) for low, high in IMAGEQC_PAIRS
] + [(read_moleculeqc_thresholds, "moleculeqc", low, high) for low, high in MOLECULEQC_PAIRS]


@pytest.mark.parametrize(("loader", "section", "low", "high"), INVERTIBLE_PAIRS)
def test_an_inverted_pair_raises_naming_both_leaves(
    tmp_path: Path, loader: Loader, section: str, low: str, high: str
) -> None:
    tree = copy.deepcopy(loader().config)
    parent_low, leaf_low = _parent(tree, low)
    parent_high, leaf_high = _parent(tree, high)
    parent_low[leaf_low], parent_high[leaf_high] = parent_high[leaf_high] + 1, parent_low[leaf_low]
    path = write_threshold_file(tmp_path, section, tree)
    with pytest.raises(ThresholdConfigError, match=f"{low} .* > {high}"):
        loader(path)


@pytest.mark.parametrize(("loader", "section", "low", "high"), INVERTIBLE_PAIRS)
def test_an_equal_pair_loads(
    tmp_path: Path, loader: Loader, section: str, low: str, high: str
) -> None:
    tree = copy.deepcopy(loader().config)
    _set(tree, low, _parent(tree, high)[0][_parent(tree, high)[1]])
    assert loader(write_threshold_file(tmp_path, section, tree)).config == tree


@pytest.mark.parametrize(
    ("pass_leaf", "null_leaf"),
    [
        (
            "transcript_assignment/pct_unassigned_pass_max",
            "transcript_assignment/pct_unassigned_warn_max",
        ),
        ("fov_density/sample_pct_dropout_pass_max", "fov_density/sample_pct_dropout_warn_max"),
        ("segmentation_stain/stain_frac_pass_min", "segmentation_stain/stain_frac_warn_min"),
    ],
)
def test_a_pair_with_a_null_side_loads_with_any_value(
    tmp_path: Path, pass_leaf: str, null_leaf: str
) -> None:
    tree = copy.deepcopy(read_moleculeqc_thresholds().config)
    assert _parent(tree, null_leaf)[0][_parent(tree, null_leaf)[1]] is None
    for value in (-1e9, 1e9):
        _set(tree, pass_leaf, value)
        assert (
            read_moleculeqc_thresholds(write_threshold_file(tmp_path, "moleculeqc", tree)).config
            == tree
        )


def test_an_inverted_pair_raises_under_a_lower_case_channel_key(tmp_path: Path) -> None:
    tree = copy.deepcopy(read_imageqc_thresholds().config)
    tree["channels"]["dapi"] = tree["channels"].pop("DAPI")
    tree["channels"]["dapi"]["focus_warn"] = 0.9
    path = write_threshold_file(tmp_path, "imageqc", tree)
    with pytest.raises(
        ThresholdConfigError, match="channels/dapi/focus_warn .* > channels/dapi/focus_fail"
    ):
        read_imageqc_thresholds(path)


@pytest.mark.parametrize("metric", SPATIALQM_METRICS)
def test_spatialqm_metric_accepts_the_known_values(metric: str) -> None:
    assert spatialqm_metric({"metric": metric}) == metric


def test_spatialqm_metric_rejects_an_unknown_value() -> None:
    with pytest.raises(ValueError, match="'snr_median'"):
        spatialqm_metric({"metric": "snr_median"})


def test_the_grading_record_puts_the_schema_and_the_file_record_first() -> None:
    from savier.thresholds import grading_record

    graded = {"schema_version": 1, "metrics": {"m": {"verdict": "PASS"}}}
    block = grading_record(graded, read_moleculeqc_thresholds())
    assert list(block) == ["schema_version", "thresholds", "metrics"]
    assert block["thresholds"]["source"] == "packaged"
    assert block["metrics"] == graded["metrics"]


#: Keys that the code builds, by a regex of the key and a regex of the source that builds it.
_BUILT_KEYS = {
    r"intensity_critical_v\d+": r'f"intensity_critical_v\{xoa_major\}"',
    r"(total_molecules|pct_above_qv20)_(pass|warn)_min": (
        r'cfg\[f"\{prefix\}_pass_min"\], cfg\[f"\{prefix\}_warn_min"\]'
    ),
}
#: Sections that the code reads as a whole mapping, by the source that reads them.
_WHOLE_SECTIONS = {"category_display_labels": r'dict\(thresholds\["category_display_labels"\]\)'}


def _source() -> tuple[set[str], str]:
    """The string literals of the savier source, and its text."""
    literals: set[str] = set()
    text = ""
    for path in sorted((Path(__file__).parents[1] / "src" / "savier").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        text += source
        literals |= {
            node.value
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
    return literals, text


def _leaf_paths(tree: dict[str, Any], prefix: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    for key, value in tree.items():
        path = (*prefix, str(key))
        if isinstance(value, dict):
            yield from _leaf_paths(value, path)
        else:
            yield path


@pytest.mark.parametrize("loader", [read_imageqc_thresholds, read_moleculeqc_thresholds])
def test_every_packaged_threshold_key_is_read_by_the_code(loader: Loader) -> None:
    # A key counts as read when its name and the names of its parents are string literals
    # of the source (channel names excepted: the lookup ignores their case), when the
    # code builds it (_BUILT_KEYS), or when the code reads its section whole.
    literals, text = _source()
    unread = []
    for path in _leaf_paths(loader().config):
        names = [name for i, name in enumerate(path) if not (i == 1 and path[0] == "channels")]
        if names[0] in _WHOLE_SECTIONS and re.search(_WHOLE_SECTIONS[names[0]], text):
            continue
        *parents, leaf = names
        builders = [src for key, src in _BUILT_KEYS.items() if re.fullmatch(key, leaf)]
        leaf_read = leaf in literals or any(re.search(src, text) for src in builders)
        if not leaf_read or any(parent not in literals for parent in parents):
            unread.append("/".join(path))
    assert unread == [], f"packaged threshold keys that no code reads: {unread}"
