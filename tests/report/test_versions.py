"""Tests of savier.report.versions: the versions evaluate records and the reports show."""

from __future__ import annotations

import platform
from importlib.metadata import version
from pathlib import Path

import pytest

import savier
from savier.exceptions import SavierError
from savier.layout import VERSIONS_FILE
from savier.report.versions import (
    NON_GENE_PREFIXES,
    distributions_of,
    environment_versions,
    read_versions,
    versions_line,
    write_versions,
)

STEP = "savier imageqc evaluate"


class TestEnvironmentVersions:
    def test_savier_and_python_come_first(self) -> None:
        assert environment_versions(()) == {
            "savier": savier.__version__,
            "python": platform.python_version(),
        }

    def test_installed_distribution_shows_its_version(self) -> None:
        assert environment_versions(["numpy"])["numpy"] == version("numpy")

    def test_missing_distribution_is_marked_not_installed(self) -> None:
        assert environment_versions(["no-such-distribution-xyz"])["no-such-distribution-xyz"] == (
            "not installed"
        )


class TestDistributionsOf:
    def test_the_installed_provider_of_a_module_is_named(self) -> None:
        assert distributions_of("yaml") == ("PyYAML",)

    def test_a_module_that_no_distribution_provides_gives_none(self) -> None:
        assert distributions_of("no_such_module_xyz") == ()


class TestVersionsFile:
    def test_what_is_written_is_read_back_in_order(self, tmp_path: Path) -> None:
        path = write_versions(tmp_path, STEP, ["numpy"])
        assert path == tmp_path / VERSIONS_FILE
        assert read_versions(tmp_path, STEP) == environment_versions(["numpy"])

    def test_the_run_choices_follow_the_versions(self, tmp_path: Path) -> None:
        write_versions(tmp_path, STEP, ["numpy"], {"device": "gpu", "gpus": 2})
        recorded = read_versions(tmp_path, STEP)
        assert list(recorded)[-2:] == ["device", "gpus"]
        assert (recorded["device"], recorded["gpus"]) == ("gpu", 2)

    def test_the_gpu_count_is_an_integer_in_the_file(self, tmp_path: Path) -> None:
        write_versions(tmp_path, STEP, [], {"device": "cpu", "gpus": 0})
        assert (tmp_path / VERSIONS_FILE).read_text().splitlines()[-1] == "  gpus: 0"

    def test_a_list_of_prefixes_reads_back_as_a_list(self, tmp_path: Path) -> None:
        write_versions(tmp_path, STEP, [], {NON_GENE_PREFIXES: ["Neg_", "Blank-"]})
        assert read_versions(tmp_path, STEP)[NON_GENE_PREFIXES] == ["Neg_", "Blank-"]

    def test_the_line_leaves_out_the_prefixes(self) -> None:
        line = versions_line({"device": "cpu", NON_GENE_PREFIXES: ["Neg_"], "gpus": 0})
        assert line == "device=cpu; gpus=0"

    def test_the_line_shows_an_integer_as_written(self) -> None:
        assert versions_line({"device": "cpu", "gpus": 0}) == "device=cpu; gpus=0"

    def test_the_file_has_the_shape_of_a_versions_yml(self, tmp_path: Path) -> None:
        write_versions(tmp_path, STEP, [])
        lines = (tmp_path / VERSIONS_FILE).read_text().splitlines()
        assert lines[0] == f"{STEP}:"
        assert lines[1] == f"  savier: {savier.__version__}"

    def test_a_version_that_looks_like_a_number_stays_a_string(self, tmp_path: Path) -> None:
        (tmp_path / VERSIONS_FILE).write_text(f"{STEP}:\n  numpy: '2.0'\n")
        assert read_versions(tmp_path, STEP) == {"numpy": "2.0"}

    def test_a_missing_file_raises_with_its_path(self, tmp_path: Path) -> None:
        with pytest.raises(SavierError, match=f"{VERSIONS_FILE} is missing"):
            read_versions(tmp_path, STEP)

    @pytest.mark.parametrize(
        "text",
        [
            "XENIUM_IMAGE_QC:\n  numpy: 2.2.6\n",
            f"{STEP}:\n  numpy: 2.2.6\nother:\n  numpy: 1\n",
            f"{STEP}:\n  numpy: 2.0\n",
            f"{STEP}:\n  gpus: true\n",
            f"{STEP}:\n  non_gene_prefixes: [1, 2]\n",
            "[]\n",
        ],
    )
    def test_another_step_or_shape_raises(self, tmp_path: Path, text: str) -> None:
        (tmp_path / VERSIONS_FILE).write_text(text)
        with pytest.raises(SavierError, match="expected one 'savier imageqc evaluate' block"):
            read_versions(tmp_path, STEP)


def test_versions_line_joins_the_mapping_in_its_order() -> None:
    assert versions_line({"savier": "1", "python": "3.11.0"}) == "savier=1; python=3.11.0"
