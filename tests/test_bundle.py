"""Tests for Xenium bundle metadata and segmentation provenance."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from savier.bundle import (
    CellPaths,
    bundle_dir,
    cell_paths,
    parse_xenium_version,
    read_bundle_metrics,
    read_parquet_columns,
    read_xenium_analysis_sw_version,
    read_xenium_major_version,
    read_xenium_pixel_size_um,
    require_xenium_pixel_size_um,
    resolve_segmentation_software,
)
from savier.exceptions import BundleError


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    """A minimal Xenium bundle carrying only experiment.xenium."""
    (tmp_path / "experiment.xenium").write_text(
        json.dumps({"analysis_sw_version": "xenium-4.0.1.0", "pixel_size": 0.2125}),
        encoding="utf-8",
    )
    return tmp_path


def test_reads_the_analysis_software_version(bundle: Path) -> None:
    assert read_xenium_analysis_sw_version(bundle) == "xenium-4.0.1.0"


def test_missing_bundle_file_yields_none(tmp_path: Path) -> None:
    assert read_xenium_analysis_sw_version(tmp_path) is None


def test_malformed_json_raises(tmp_path: Path) -> None:
    (tmp_path / "experiment.xenium").write_text("{not json", encoding="utf-8")
    with pytest.raises(BundleError, match="not valid JSON"):
        read_xenium_analysis_sw_version(tmp_path)


def test_missing_key_yields_none(tmp_path: Path) -> None:
    (tmp_path / "experiment.xenium").write_text('{"other": 1}', encoding="utf-8")
    assert read_xenium_analysis_sw_version(tmp_path) is None


@pytest.mark.parametrize("value", ["4", '""'])
def test_version_that_is_not_a_non_empty_string_raises(tmp_path: Path, value: str) -> None:
    (tmp_path / "experiment.xenium").write_text(
        f'{{"analysis_sw_version": {value}}}', encoding="utf-8"
    )
    with pytest.raises(BundleError, match=r"experiment\.xenium: analysis_sw_version"):
        read_xenium_analysis_sw_version(tmp_path)


def test_null_version_yields_none(tmp_path: Path) -> None:
    (tmp_path / "experiment.xenium").write_text('{"analysis_sw_version": null}', encoding="utf-8")
    assert read_xenium_analysis_sw_version(tmp_path) is None


def test_top_level_json_array_raises(tmp_path: Path) -> None:
    (tmp_path / "experiment.xenium").write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(BundleError, match="JSON object"):
        read_xenium_analysis_sw_version(tmp_path)


def test_accepts_a_string_path(bundle: Path) -> None:
    assert read_xenium_analysis_sw_version(str(bundle)) == "xenium-4.0.1.0"


def test_reads_the_pixel_size(bundle: Path) -> None:
    assert read_xenium_pixel_size_um(bundle) == 0.2125


def test_accepts_the_pixel_size_um_spelling(tmp_path: Path) -> None:
    (tmp_path / "experiment.xenium").write_text('{"pixel_size_um": 0.4250}', encoding="utf-8")
    assert read_xenium_pixel_size_um(tmp_path) == 0.4250


@pytest.mark.parametrize("value", ["0", "-1", '"abc"'])
def test_non_positive_or_non_numeric_pixel_size_raises(tmp_path: Path, value: str) -> None:
    (tmp_path / "experiment.xenium").write_text(f'{{"pixel_size": {value}}}', encoding="utf-8")
    with pytest.raises(BundleError, match=r"experiment\.xenium: pixel_size "):
        read_xenium_pixel_size_um(tmp_path)


def test_malformed_pixel_size_um_names_its_key(tmp_path: Path) -> None:
    (tmp_path / "experiment.xenium").write_text('{"pixel_size_um": "abc"}', encoding="utf-8")
    with pytest.raises(BundleError, match="pixel_size_um 'abc' is not a number"):
        read_xenium_pixel_size_um(tmp_path)


def test_null_pixel_size_yields_none(tmp_path: Path) -> None:
    (tmp_path / "experiment.xenium").write_text('{"pixel_size": null}', encoding="utf-8")
    assert read_xenium_pixel_size_um(tmp_path) is None


def test_absent_pixel_size_yields_none(tmp_path: Path) -> None:
    (tmp_path / "experiment.xenium").write_text('{"other": 1}', encoding="utf-8")
    assert read_xenium_pixel_size_um(tmp_path) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("xenium-4.0.1.0", "4.0.1"),  # four components truncate to three
        ("xenium-3.2", "3.2"),
        ("xenium-4", "4"),
        ("4.0.1", "4.0.1"),  # no prefix
        # A build suffix leaves "1-rc1" attached to the patch component, so the patch level is lost.
        ("xenium-4.0.1-rc1", "4.0"),
        ("xenium-abc", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_xenium_version(raw: str | None, expected: str | None) -> None:
    assert parse_xenium_version(raw) == expected


def test_parse_xenium_version_keeps_four_components_when_asked() -> None:
    assert parse_xenium_version("xenium-4.0.1.1", max_components=4) == "4.0.1.1"


def test_major_version(bundle: Path) -> None:
    assert read_xenium_major_version(bundle) == 4


def test_major_version_is_none_without_a_bundle(tmp_path: Path) -> None:
    assert read_xenium_major_version(tmp_path) is None


_RESEGMENT_COMMAND = "xeniumranger resegment --id=demo2 --xenium-bundle=data/output-X"


def _write_experiment(bundle_dir: Path, **metadata: object) -> Path:
    (bundle_dir / "experiment.xenium").write_text(json.dumps(metadata), encoding="utf-8")
    return bundle_dir


def test_onboard_bundle_reports_its_analysis_version(bundle: Path) -> None:
    assert resolve_segmentation_software(bundle) == "Xenium Onboard Analysis v4.0.1"


def test_onboard_bundle_without_a_version_says_unknown(tmp_path: Path) -> None:
    _write_experiment(tmp_path, pixel_size=0.2125)
    assert resolve_segmentation_software(tmp_path) == "Xenium Onboard Analysis (version unknown)"


def test_missing_experiment_file_says_unknown(tmp_path: Path) -> None:
    assert resolve_segmentation_software(tmp_path) == "Xenium Onboard Analysis (version unknown)"


def test_resegmented_bundle_reports_xenium_ranger(tmp_path: Path) -> None:
    _write_experiment(
        tmp_path,
        analysis_sw_version="xenium-3.0.0.15",
        xenium_ranger={
            "version": "xenium-4.0.1.1",
            "command_line": _RESEGMENT_COMMAND,
            "run_id": "demo2",
        },
    )
    assert resolve_segmentation_software(tmp_path) == "Xenium Ranger v4.0.1.1 (resegment)"


def test_import_segmentation_bundle_reports_its_subcommand(tmp_path: Path) -> None:
    _write_experiment(
        tmp_path,
        analysis_sw_version="xenium-3.0.0.15",
        xenium_ranger={
            "version": "xenium-4.0.1.1",
            "command_line": "xeniumranger import-segmentation --id=x --xenium-bundle=b",
        },
    )
    label = resolve_segmentation_software(tmp_path)
    assert label == "Xenium Ranger v4.0.1.1 (import-segmentation)"


def test_xenium_ranger_block_without_command_line_omits_the_subcommand(tmp_path: Path) -> None:
    _write_experiment(
        tmp_path,
        analysis_sw_version="xenium-3.0.0.15",
        xenium_ranger={"version": "xenium-4.0.1.1"},
    )
    assert resolve_segmentation_software(tmp_path) == "Xenium Ranger v4.0.1.1"


def test_xenium_ranger_block_with_unparseable_version_has_no_version(tmp_path: Path) -> None:
    _write_experiment(
        tmp_path,
        xenium_ranger={"version": "xenium-dev", "command_line": _RESEGMENT_COMMAND},
    )
    assert resolve_segmentation_software(tmp_path) == "Xenium Ranger (resegment)"


def test_xenium_ranger_block_without_version_is_still_xenium_ranger(tmp_path: Path) -> None:
    _write_experiment(
        tmp_path,
        analysis_sw_version="xenium-3.0.0.15",
        xenium_ranger={"command_line": _RESEGMENT_COMMAND},
    )
    assert resolve_segmentation_software(tmp_path) == "Xenium Ranger (resegment)"


@pytest.mark.parametrize(
    "version, expected",
    [
        ("xenium-3.2.0.7", 3),
        ("xenium-4.0.1.0", 4),
        ("xenium-2.0.0", 2),
        (None, None),  # key absent
        ("garbage", None),  # unparseable
    ],
)
def test_read_xenium_major_version(
    tmp_path: Path, version: str | None, expected: int | None
) -> None:
    metadata = {} if version is None else {"analysis_sw_version": version}
    assert read_xenium_major_version(_write_experiment(tmp_path, **metadata)) == expected


def test_read_xenium_major_version_missing_file(tmp_path: Path) -> None:
    assert read_xenium_major_version(tmp_path) is None


def _write_metrics_csv(tmp_path: Path, **cols: object) -> Path:
    pd.DataFrame([cols]).to_csv(tmp_path / "metrics_summary.csv", index=False)
    return tmp_path


def test_read_bundle_metrics_stain_segmentation_run(tmp_path: Path) -> None:
    d = _write_metrics_csv(
        tmp_path,
        nuclear_transcripts_per_100um2=180.5,
        fraction_empty_cells=0.00163,
        segmented_cell_stain_frac=0.987,
        stain_definition="xenium_cell_segmentation_stains_v1",
    )
    out = read_bundle_metrics(d)
    assert out["nuclear_transcripts_per_100um2"] == pytest.approx(180.5)
    assert out["fraction_empty_cells"] == pytest.approx(0.00163)
    assert out["segmented_cell_stain_frac"] == pytest.approx(0.987)
    assert out["stain_definition"] == "xenium_cell_segmentation_stains_v1"
    assert out["source"] == "metrics_summary.csv"


def test_read_bundle_metrics_nuc_expansion_stain_def_blank(tmp_path: Path) -> None:
    # Nucleus-expansion run: stain_frac is a real 0.0, stain_definition blank.
    d = _write_metrics_csv(
        tmp_path,
        nuclear_transcripts_per_100um2=35.2,
        fraction_empty_cells=0.0056,
        segmented_cell_stain_frac=0.0,
        stain_definition="",
    )
    out = read_bundle_metrics(d)
    assert out["segmented_cell_stain_frac"] == 0.0
    assert out["stain_definition"] is None


def test_read_bundle_metrics_reads_a_xenium_ranger_bundle(tmp_path: Path) -> None:
    (tmp_path / "experiment.xenium").write_text(
        json.dumps(
            {
                "analysis_sw_version": "xenium-3.0.0.15",
                "xenium_ranger": {
                    "version": "xenium-4.0.1.1",
                    "command_line": "xeniumranger resegment --id=demo2",
                },
            }
        ),
        encoding="utf-8",
    )
    _write_metrics_csv(
        tmp_path,
        nuclear_transcripts_per_100um2=180.5,
        fraction_empty_cells=0.0016,
        segmented_cell_stain_frac=0.99,
        stain_definition="stains_v1",
    )
    out = read_bundle_metrics(tmp_path)
    assert out["nuclear_transcripts_per_100um2"] == pytest.approx(180.5)
    assert out["fraction_empty_cells"] == pytest.approx(0.0016)
    assert out["segmented_cell_stain_frac"] == pytest.approx(0.99)
    assert out["stain_definition"] == "stains_v1"
    assert out["source"] == "metrics_summary.csv"


def test_read_bundle_metrics_missing_csv(tmp_path: Path) -> None:
    out = read_bundle_metrics(tmp_path)
    assert out["nuclear_transcripts_per_100um2"] is None
    assert out["source"] is None


def test_read_bundle_metrics_missing_column(tmp_path: Path) -> None:
    d = _write_metrics_csv(tmp_path, some_other_col=1.0)
    out = read_bundle_metrics(d)
    assert out["nuclear_transcripts_per_100um2"] is None
    assert out["source"] == "metrics_summary.csv"


def test_read_bundle_metrics_without_a_data_row_raises(tmp_path: Path) -> None:
    (tmp_path / "metrics_summary.csv").write_text("fraction_empty_cells\n")
    with pytest.raises(BundleError, match="no data row"):
        read_bundle_metrics(tmp_path)


@pytest.mark.parametrize("blank", ["", "nan"])
def test_read_bundle_metrics_blank_cell_is_none(tmp_path: Path, blank: str) -> None:
    (tmp_path / "metrics_summary.csv").write_text(
        f"fraction_empty_cells,stain_definition\n{blank},{blank}\n"
    )
    out = read_bundle_metrics(tmp_path)
    assert out["fraction_empty_cells"] is None
    assert out["stain_definition"] is None


def test_read_bundle_metrics_zero_is_not_blank(tmp_path: Path) -> None:
    (tmp_path / "metrics_summary.csv").write_text("segmented_cell_stain_frac\n0\n")
    assert read_bundle_metrics(tmp_path)["segmented_cell_stain_frac"] == 0.0


def test_read_bundle_metrics_text_in_a_float_column_raises(tmp_path: Path) -> None:
    (tmp_path / "metrics_summary.csv").write_text("fraction_empty_cells\nabc\n")
    with pytest.raises(
        BundleError, match=r"metrics_summary\.csv: fraction_empty_cells 'abc' is not a number"
    ):
        read_bundle_metrics(tmp_path)


def test_read_bundle_metrics_empty_file_raises(tmp_path: Path) -> None:
    (tmp_path / "metrics_summary.csv").write_text("")
    with pytest.raises(BundleError, match=r"metrics_summary\.csv is not a CSV file"):
        read_bundle_metrics(tmp_path)


def test_non_utf8_experiment_file_raises(tmp_path: Path) -> None:
    (tmp_path / "experiment.xenium").write_bytes(b'{"pixel_size": "\xff"}')
    with pytest.raises(BundleError, match=r"experiment\.xenium is not valid JSON"):
        read_xenium_pixel_size_um(tmp_path)


def test_boolean_pixel_size_raises(tmp_path: Path) -> None:
    (tmp_path / "experiment.xenium").write_text('{"pixel_size": true}', encoding="utf-8")
    with pytest.raises(BundleError, match="pixel_size True is not a number"):
        read_xenium_pixel_size_um(tmp_path)


def test_read_bundle_metrics_non_utf8_file_raises(tmp_path: Path) -> None:
    (tmp_path / "metrics_summary.csv").write_bytes(b"stain_definition\n\xff\xfe\n")
    with pytest.raises(BundleError, match=r"metrics_summary\.csv is not a CSV file"):
        read_bundle_metrics(tmp_path)


@pytest.mark.parametrize("text", ["inf", "-inf"])
def test_read_bundle_metrics_infinite_value_raises(tmp_path: Path, text: str) -> None:
    (tmp_path / "metrics_summary.csv").write_text(f"fraction_empty_cells\n{text}\n")
    with pytest.raises(BundleError, match="fraction_empty_cells .* is not finite"):
        read_bundle_metrics(tmp_path)


def test_bundle_dir_returns_the_directory_as_a_path(tmp_path: Path) -> None:
    assert bundle_dir(str(tmp_path)) == tmp_path


@pytest.mark.parametrize("name", ["absent", "file.txt"])
def test_bundle_dir_raises_naming_a_path_that_is_not_a_directory(tmp_path: Path, name: str) -> None:
    (tmp_path / "file.txt").write_text("")
    with pytest.raises(BundleError, match=f"directory not found: {tmp_path / name}$"):
        bundle_dir(tmp_path / name)


def test_require_pixel_size_returns_the_value(bundle: Path) -> None:
    assert require_xenium_pixel_size_um(bundle) == 0.2125


@pytest.mark.parametrize("content", [None, '{"other": 1}', '{"pixel_size": null}'])
def test_require_pixel_size_raises_without_one(tmp_path: Path, content: str | None) -> None:
    if content is not None:
        (tmp_path / "experiment.xenium").write_text(content, encoding="utf-8")
    with pytest.raises(BundleError, match=r"experiment\.xenium has no pixel_size or pixel_size_um"):
        require_xenium_pixel_size_um(tmp_path)


class TestParquetColumns:
    @pytest.fixture
    def table(self, tmp_path: Path) -> Path:
        path = tmp_path / "cells.parquet"
        pd.DataFrame({"cell_id": ["a", "b"], "cell_area": [1.0, 2.0]}).to_parquet(path)
        return path

    def test_reads_the_columns_asked_for(self, table: Path) -> None:
        df = read_parquet_columns(table, ["cell_area"])
        assert df.to_dict("list") == {"cell_area": [1.0, 2.0]}

    def test_a_missing_column_raises_naming_the_file_and_the_columns(self, table: Path) -> None:
        with pytest.raises(
            BundleError, match=rf"{table} has no column\(s\) \['nucleus_area', 'x'\]"
        ):
            read_parquet_columns(table, ["cell_area", "nucleus_area", "x"])


def test_cell_paths_name_the_cell_table_and_the_mask_archive(tmp_path: Path) -> None:
    assert cell_paths(str(tmp_path)) == CellPaths(
        tmp_path / "cells.parquet", tmp_path / "cells.zarr.zip"
    )
