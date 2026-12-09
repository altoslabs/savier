"""The ``savier`` command line calls the evaluate functions with their own defaults."""

from __future__ import annotations

import functools
import inspect
import subprocess
import sys
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
from types import ModuleType
from typing import Any

import click
import pytest
from click.testing import CliRunner

import savier.imageqc.evaluate as imageqc_evaluate
import savier.moleculeqc.evaluate as moleculeqc_evaluate
from savier.cli import main
from savier.exceptions import BundleError, ThresholdConfigError
from savier.imageqc import backend
from savier.imageqc import report as imageqc_report
from savier.moleculeqc import report as moleculeqc_report
from savier.thresholds import IMAGEQC_THRESHOLDS_RESOURCE, Thresholds, read_imageqc_thresholds
from tests.helpers_fake_cupy import FakeOom, fake_cupy

BUNDLE = "bundle"


OUTDIR = "out"


REQUIRED = ["--xenium-bundle-dir", BUNDLE, "--outdir", OUTDIR]


Call = tuple[str, dict[str, Any]]


def _defaults(module: ModuleType) -> dict[str, Any]:
    return {n: p.default for n, p in inspect.signature(module.evaluate).parameters.items()}


def _report_defaults(module: ModuleType) -> dict[str, Any]:
    return {n: p.default for n, p in inspect.signature(module.report).parameters.items()}


def _subcommand(group: str, name: str) -> click.Command:
    """The *name* subcommand of the *group* subcommand of ``savier``."""
    parent = main.get_command(click.Context(main), group)
    assert isinstance(parent, click.Group)
    command = parent.get_command(click.Context(parent), name)
    assert isinstance(command, click.Command)
    return command


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[Call]:
    """Replace the evaluate and report functions with recorders that keep the real signatures."""
    recorded: list[Call] = []
    for module, name in (
        (imageqc_evaluate, "evaluate"),
        (moleculeqc_evaluate, "evaluate"),
        (imageqc_report, "report"),
        (moleculeqc_report, "report"),
    ):
        real = getattr(module, name)

        @functools.wraps(real)
        def record(
            *args: Any, _real: Any = real, _name: str = module.__name__, **kwargs: Any
        ) -> None:
            bound = inspect.signature(_real).bind(*args, **kwargs)
            bound.apply_defaults()
            recorded.append((_name, dict(bound.arguments)))

        monkeypatch.setattr(module, name, record)
    return recorded


@pytest.fixture
def threshold_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in *tmp_path*, which holds custom.yaml and t.yaml, copies of the packaged file."""
    data = (files("savier") / "data" / IMAGEQC_THRESHOLDS_RESOURCE).read_bytes()
    for name in ("custom.yaml", "t.yaml"):
        (tmp_path / name).write_bytes(data)
    monkeypatch.chdir(tmp_path)


def _path_of(thresholds: Any) -> Any:
    """The path that *thresholds* names: run_cli passes image QC a Thresholds read."""
    return thresholds.record.get("path") if isinstance(thresholds, Thresholds) else thresholds


def _invoke(args: list[str]) -> str:
    result = CliRunner().invoke(main, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.output


@pytest.mark.parametrize("args", [["imageqc", "evaluate"], ["imageqc", "run"], ["imageqc"]])
def test_imageqc_passes_the_signature_defaults(args: list[str], calls: list[Call]) -> None:
    _invoke([*args, *REQUIRED])
    expected = {
        **_defaults(imageqc_evaluate),
        "xenium_bundle_dir": Path(BUNDLE),
        "outdir": Path(OUTDIR),
        "thresholds": read_imageqc_thresholds(None),
    }
    assert calls[0] == ("savier.imageqc.evaluate", expected)


@pytest.mark.parametrize(
    "args", [["moleculeqc", "evaluate"], ["moleculeqc", "run"], ["moleculeqc"]]
)
def test_moleculeqc_passes_the_signature_defaults(args: list[str], calls: list[Call]) -> None:
    _invoke([*args, *REQUIRED])
    expected = {
        **_defaults(moleculeqc_evaluate),
        "xenium_bundle_dir": Path(BUNDLE),
        "outdir": Path(OUTDIR),
    }
    assert calls[0] == ("savier.moleculeqc.evaluate", expected)


@pytest.mark.parametrize(
    ("group", "evaluate"),
    [("imageqc", "savier.imageqc.evaluate"), ("moleculeqc", "savier.moleculeqc.evaluate")],
)
def test_evaluate_alone_writes_no_report(group: str, evaluate: str, calls: list[Call]) -> None:
    _invoke([group, "evaluate", *REQUIRED])
    assert [name for name, _ in calls] == [evaluate]


@pytest.mark.parametrize(
    ("group", "module"), [("imageqc", imageqc_report), ("moleculeqc", moleculeqc_report)]
)
def test_group_without_subcommand_reports_after_evaluate(
    group: str, module: ModuleType, calls: list[Call], threshold_files: None
) -> None:
    _invoke([group, *REQUIRED, "--sample-id", "s1", "--thresholds", "t.yaml"])
    expected = {
        "outdir": Path(OUTDIR),
        "xenium_bundle_dir": Path(BUNDLE),
        "sample_id": "s1",
        "full_outputs": False,
    }
    assert _path_of(calls[0][1]["thresholds"]) == "t.yaml"
    assert calls[1] == (module.__name__, expected)


@pytest.mark.parametrize(
    ("group", "module"), [("imageqc", imageqc_report), ("moleculeqc", moleculeqc_report)]
)
def test_report_passes_the_signature_defaults(
    group: str, module: ModuleType, calls: list[Call]
) -> None:
    _invoke([group, "report", "--outdir", OUTDIR])
    assert calls == [(module.__name__, {**_report_defaults(module), "outdir": Path(OUTDIR)})]


@pytest.mark.parametrize(
    ("group", "module"), [("imageqc", imageqc_report), ("moleculeqc", moleculeqc_report)]
)
def test_report_options_match_the_report_parameters(group: str, module: ModuleType) -> None:
    command = _subcommand(group, "report")
    names = [p.name for p in command.params]
    assert len(names) == len(set(names))
    assert set(names) == set(inspect.signature(module.report).parameters)


def test_moleculeqc_run_options_are_evaluate_and_report_parameters() -> None:
    command = _subcommand("moleculeqc", "run")
    names = [p.name for p in command.params]
    assert len(names) == len(set(names))
    assert set(names) == set(inspect.signature(moleculeqc_evaluate.evaluate).parameters) | set(
        inspect.signature(moleculeqc_report.report).parameters
    )


def test_imageqc_options_reach_evaluate(calls: list[Call]) -> None:
    _invoke(["imageqc", *REQUIRED, "--roi-size", "50", "--full-outputs", "--device", "cpu"])
    arguments = calls[0][1]
    assert (arguments["roi_size"], arguments["full_outputs"], arguments["device"]) == (
        50,
        True,
        "cpu",
    )


def test_imageqc_thresholds_option_reaches_evaluate(
    calls: list[Call], threshold_files: None
) -> None:
    _invoke(["imageqc", *REQUIRED, "--thresholds", "custom.yaml"])
    assert _path_of(calls[0][1]["thresholds"]) == "custom.yaml"


def test_run_passes_thresholds_to_imageqc(calls: list[Call], threshold_files: None) -> None:
    _invoke(["run", *REQUIRED, "--thresholds", "custom.yaml"])
    assert (calls[0][0], _path_of(calls[0][1]["thresholds"])) == (
        "savier.imageqc.evaluate",
        "custom.yaml",
    )


def test_run_passes_the_imageqc_signature_defaults(calls: list[Call]) -> None:
    _invoke(["run", *REQUIRED])
    expected = {
        **_defaults(imageqc_evaluate),
        "xenium_bundle_dir": Path(BUNDLE),
        "outdir": Path(OUTDIR) / "imageqc",
        "thresholds": read_imageqc_thresholds(None),
    }
    assert calls[0] == ("savier.imageqc.evaluate", expected)


@pytest.mark.parametrize("group", ["imageqc", "moleculeqc"])
def test_non_gene_prefix_repeats(group: str, calls: list[Call]) -> None:
    _invoke([group, *REQUIRED, "--non-gene-prefix", "A", "--non-gene-prefix", "B"])
    assert calls[0][1]["non_gene_prefix"] == ("A", "B")


def test_run_passes_the_non_gene_prefix_to_both_analyses(calls: list[Call]) -> None:
    _invoke(["run", *REQUIRED, "--non-gene-prefix", "MyControl_"])
    evaluated = {
        name: arguments["non_gene_prefix"] for name, arguments in calls if "evaluate" in name
    }
    assert evaluated == {
        "savier.imageqc.evaluate": ("MyControl_",),
        "savier.moleculeqc.evaluate": ("MyControl_",),
    }


def test_run_passes_imageqc_options(calls: list[Call]) -> None:
    _invoke(
        [
            "run",
            *REQUIRED,
            "--sample-id",
            "s1",
            "--roi-size",
            "35",
            "--snr-with-moran",
            "--max-gpus",
            "4",
        ]
    )
    arguments = calls[0][1]
    assert (
        arguments["sample_id"],
        arguments["roi_size"],
        arguments["snr_with_moran"],
        arguments["max_gpus"],
    ) == ("s1", 35, True, 4)


def test_run_options_match_the_imageqc_evaluate_parameters() -> None:
    command = main.get_command(click.Context(main), "run")
    assert isinstance(command, click.Command)
    names = [p.name for p in command.params]
    assert len(names) == len(set(names))
    assert set(names) == set(inspect.signature(imageqc_evaluate.evaluate).parameters)


def test_moleculeqc_thresholds_option_reaches_evaluate(calls: list[Call]) -> None:
    _invoke(["moleculeqc", "evaluate", *REQUIRED, "--thresholds", "custom.yaml"])
    assert calls[0][1]["thresholds"] == "custom.yaml"


def test_moleculeqc_run_passes_its_thresholds_file_to_evaluate(calls: list[Call]) -> None:
    _invoke(["moleculeqc", "run", *REQUIRED, "--thresholds", "custom.yaml"])
    assert calls[0][1]["thresholds"] == "custom.yaml"
    assert "thresholds" not in calls[1][1]


def test_run_keeps_the_packaged_moleculeqc_thresholds(
    calls: list[Call], threshold_files: None
) -> None:
    _invoke(["run", *REQUIRED, "--thresholds", "custom.yaml"])
    molecule = [args for name, args in calls if name == "savier.moleculeqc.evaluate"]
    assert molecule[0]["thresholds"] is None


@pytest.mark.parametrize("group", ["imageqc", "moleculeqc"])
def test_report_has_no_thresholds_option(group: str) -> None:
    result = CliRunner().invoke(main, [group, "report", "--outdir", OUTDIR, "--thresholds", "x"])
    assert result.exit_code == 2
    assert "No such option" in result.output and "--thresholds" in result.output


def test_run_writes_each_analysis_and_its_report_to_its_own_subdirectory(calls: list[Call]) -> None:
    _invoke(["run", *REQUIRED, "--device", "cpu"])
    assert [(name, args["outdir"]) for name, args in calls] == [
        ("savier.imageqc.evaluate", Path(OUTDIR) / "imageqc"),
        ("savier.imageqc.report", Path(OUTDIR) / "imageqc"),
        ("savier.moleculeqc.evaluate", Path(OUTDIR) / "moleculeqc"),
        ("savier.moleculeqc.report", Path(OUTDIR) / "moleculeqc"),
    ]
    assert calls[0][1]["device"] == "cpu"
    assert {args["xenium_bundle_dir"] for _, args in calls} == {Path(BUNDLE)}


def test_run_passes_the_sample_to_both_reports(calls: list[Call]) -> None:
    _invoke(["run", *REQUIRED, "--sample-id", "s1"])
    reports = {name: args for name, args in calls if "report" in name}
    assert {name: args["sample_id"] for name, args in reports.items()} == {
        "savier.imageqc.report": "s1",
        "savier.moleculeqc.report": "s1",
    }


@pytest.mark.parametrize(
    ("group", "module"), [("imageqc", imageqc_evaluate), ("moleculeqc", moleculeqc_evaluate)]
)
def test_evaluate_options_match_the_evaluate_parameters(group: str, module: ModuleType) -> None:
    command = _subcommand(group, "evaluate")
    names = [p.name for p in command.params]
    assert len(names) == len(set(names))
    assert set(names) == set(inspect.signature(module.evaluate).parameters)


@pytest.mark.parametrize("group", ["imageqc", "moleculeqc"])
def test_group_help_lists_its_commands(group: str) -> None:
    output = _invoke([group, "--help"])
    assert all(name in output for name in ("evaluate", "report", "run"))
    assert "--xenium-bundle-dir" not in output


def test_top_level_help_lists_every_command() -> None:
    output = _invoke(["--help"])
    assert all(name in output for name in ("imageqc", "moleculeqc", "run"))


@pytest.mark.parametrize(
    ("args", "absent"),
    [
        (["--help"], ("scanpy", "skimage")),
        (["imageqc", "evaluate", "--help"], ("scanpy",)),
        (["moleculeqc", "evaluate", "--help"], ("skimage",)),
        (["imageqc", "report", "--help"], ("scanpy", "skimage")),
        (["moleculeqc", "report", "--help"], ("skimage",)),
    ],
)
def test_help_imports_only_the_analysis_it_shows(args: list[str], absent: tuple[str, ...]) -> None:
    code = (
        "import sys\n"
        "from savier.cli import main\n"
        "try:\n"
        f"    main({args!r})\n"
        "except SystemExit as exit:\n"
        "    assert exit.code == 0, exit.code\n"
        f"print('IMPORTED=' + ','.join(m for m in {absent!r} if m in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.splitlines()[-1] == "IMPORTED=", out.stdout


def test_python_dash_m_runs_the_cli() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "savier", "--help"], capture_output=True, text=True, check=True
    )
    assert out.stdout.startswith("Usage: savier ")


@pytest.fixture
def raising_imageqc(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[Exception], None]:
    """Make the image QC evaluate function raise a given error, with CuPy faked present.

    The failure status goes to the output directory, here under *tmp_path*.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(backend, "HAS_CUPY", True)
    monkeypatch.setattr(backend, "cp", fake_cupy(), raising=False)

    def install(error: Exception) -> None:
        @functools.wraps(imageqc_evaluate.evaluate)
        def boom(*args: Any, **kwargs: Any) -> None:
            raise error

        monkeypatch.setattr(imageqc_evaluate, "evaluate", boom)

    return install


@pytest.mark.parametrize("command", [["imageqc", "evaluate"], ["run"]])
def test_gpu_oom_exits_with_the_gpu_oom_code(
    command: list[str], raising_imageqc: Callable[[Exception], None]
) -> None:
    raising_imageqc(FakeOom("Out of memory"))
    result = CliRunner().invoke(main, [*command, *REQUIRED])
    assert result.exit_code == imageqc_evaluate.EXIT_GPU_OOM, result.output


@pytest.mark.parametrize("command", [["imageqc", "evaluate"], ["run"]])
def test_other_errors_propagate_from_the_cli(
    command: list[str], raising_imageqc: Callable[[Exception], None]
) -> None:
    raising_imageqc(ValueError("no tissue tiles"))
    with pytest.raises(ValueError, match="no tissue tiles"):
        CliRunner().invoke(main, [*command, *REQUIRED], catch_exceptions=False)


@pytest.mark.parametrize(
    "error", [BundleError("b has no cells.parquet"), ThresholdConfigError("t.yaml")]
)
def test_an_input_error_exits_with_its_message_and_no_traceback(
    error: Exception, raising_imageqc: Callable[[Exception], None]
) -> None:
    raising_imageqc(error)
    result = CliRunner().invoke(main, ["imageqc", "evaluate", *REQUIRED])
    assert (result.exit_code, result.output) == (1, f"Error: {error}\n")


@pytest.mark.parametrize("group", ["imageqc", "moleculeqc"])
def test_a_missing_bundle_directory_exits_naming_it(
    group: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(main, [group, "evaluate", *REQUIRED])
    assert (result.exit_code, result.output) == (
        1,
        f"Error: Xenium bundle directory not found: {BUNDLE}\n",
    )


@pytest.mark.parametrize(
    "command",
    [
        ["imageqc", "evaluate"],
        ["imageqc", "run"],
        ["moleculeqc", "run"],
        ["run"],
        ["imageqc", "report"],
        ["moleculeqc", "report"],
    ],
)
@pytest.mark.parametrize("sample_id", ["a\tb", "a\nb", "a\rb"])
def test_a_sample_id_with_a_tab_or_a_line_break_is_rejected(
    tmp_path: Path, command: list[str], sample_id: str, calls: list[Call]
) -> None:
    bundle, outdir = tmp_path / "bundle", tmp_path / "out"
    bundle.mkdir()
    outdir.mkdir()
    paths = ["--outdir", str(outdir)]
    if command[-1] != "report":
        paths = ["--xenium-bundle-dir", str(bundle), *paths]
    result = CliRunner().invoke(main, [*command, *paths, "--sample-id", sample_id])
    assert result.exit_code == 2, result.output
    assert "--sample-id" in result.output and "tab or a line break" in result.output
    assert calls == []


@pytest.mark.parametrize(
    ("args", "blocked", "extra"),
    [
        (["imageqc", "evaluate", "--help"], "skimage", "imageqc"),
        (["imageqc", "run", "--help"], "skimage", "imageqc"),
        (["moleculeqc", "evaluate", "--help"], "scanpy", "moleculeqc"),
        (["moleculeqc", "run", "--help"], "scanpy", "moleculeqc"),
        (["run", "--help"], "skimage", "all"),
    ],
)
def test_a_missing_extra_names_the_install_command(
    args: list[str], blocked: str, extra: str
) -> None:
    code = (
        "import sys\n"
        f"sys.modules[{blocked!r}] = None\n"
        "from savier.cli import main\n"
        f"main({args!r})\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 2, out.stderr
    assert f"pip install 'savier[{extra}]'" in out.stderr, out.stderr
    assert "Traceback" not in out.stderr


@pytest.mark.parametrize(
    ("command", "module", "name"),
    [
        (["moleculeqc", "evaluate", *REQUIRED], moleculeqc_evaluate, "evaluate"),
        (["moleculeqc", "run", *REQUIRED], moleculeqc_evaluate, "evaluate"),
        (["imageqc", "report", "--outdir", OUTDIR], imageqc_report, "report"),
        (["moleculeqc", "report", "--outdir", OUTDIR], moleculeqc_report, "report"),
        (["run", *REQUIRED], imageqc_report, "report"),
        (["run", *REQUIRED], moleculeqc_evaluate, "evaluate"),
        (["run", *REQUIRED], moleculeqc_report, "report"),
    ],
)
def test_every_command_ends_a_savier_error_with_one_line(
    command: list[str],
    module: ModuleType,
    name: str,
    calls: list[Call],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = BundleError("b has no cells.parquet")

    def boom(*args: Any, **kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(module, name, functools.wraps(getattr(module, name))(boom))
    result = CliRunner().invoke(main, command)
    assert (result.exit_code, result.output) == (1, f"Error: {error}\n")


def test_the_cli_sends_the_log_of_a_module_logger_to_stderr(tmp_path: Path) -> None:
    bundle, outdir = tmp_path / "bundle", tmp_path / "out"
    bundle.mkdir()
    code = (
        "import functools, logging\n"
        "import savier.moleculeqc.evaluate as m\n"
        "@functools.wraps(m.evaluate)\n"
        "def evaluate(**kwargs):\n"
        "    logging.getLogger('savier.moleculeqc.evaluate').info('hello from evaluate')\n"
        "m.evaluate = evaluate\n"
        "from savier.cli import main\n"
        f"main(['moleculeqc', 'evaluate', '--xenium-bundle-dir', {str(bundle)!r},"
        f" '--outdir', {str(outdir)!r}])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "[INFO] hello from evaluate" in out.stderr


@pytest.mark.parametrize(
    ("command", "names_multiqc"),
    [
        (["run"], True),
        (["imageqc", "run"], True),
        (["moleculeqc", "run"], True),
        (["imageqc", "evaluate"], False),
        (["moleculeqc", "evaluate"], False),
    ],
)
def test_the_full_outputs_help_names_the_multiqc_files_where_a_report_runs(
    command: list[str], names_multiqc: bool
) -> None:
    result = CliRunner().invoke(main, [*command, "--help"], terminal_width=1000)
    line = next(x for x in result.output.splitlines() if x.lstrip().startswith("--full-outputs"))
    assert ("MultiQC custom-content files" in line) is names_multiqc
