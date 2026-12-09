"""The ``savier`` command line.

``savier imageqc evaluate`` and ``savier moleculeqc evaluate`` run one analysis;
``savier imageqc report`` and ``savier moleculeqc report`` write the HTML report of
the verdicts that ``evaluate`` recorded. ``savier imageqc`` and ``savier moleculeqc`` without a
subcommand run ``evaluate`` and then ``report``. ``savier run`` does both for
both analyses on one bundle.

A command imports its analysis only when it is built, so each command needs only
the extras of its own analysis. Option defaults come from the signature of the
function that the command calls.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

import click

from savier.exceptions import SavierError
from savier.logs import configure_logging
from savier.multiqc import check_sample_id

Decorator = Callable[[Callable[..., Any]], Callable[..., Any]]
CommandFactory = Callable[[], click.Command]


def _defaults(function: Callable[..., Any]) -> dict[str, Any]:
    """Map each parameter of *function* to its default value."""
    return {name: p.default for name, p in inspect.signature(function).parameters.items()}


def _command(
    name: str, help: str, options: list[Decorator], function: Callable[..., Any]
) -> click.Command:
    """Make a command from *function*, with *options* in the order given."""
    for option in reversed(options):
        function = option(function)
    return click.command(name, help=help)(function)


class _LazyGroup(click.Group):
    """A group that builds each subcommand on first use.

    *subcommands* maps a subcommand name to ``(short help, factory)``. When
    *default* names a subcommand, the group runs it for arguments that do not
    start with a subcommand name or a help option. *extra* is the install extra
    that the subcommands import.
    """

    def __init__(
        self,
        *args: Any,
        subcommands: dict[str, tuple[str, CommandFactory]],
        extra: str,
        default: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.subcommands = subcommands
        self.extra = extra
        self.default = default

    def list_commands(self, ctx: click.Context) -> list[str]:
        return list(self.subcommands)

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        if cmd_name not in self.subcommands:
            return None
        try:
            return self.subcommands[cmd_name][1]()
        except ModuleNotFoundError as exc:
            raise click.UsageError(
                f"`{ctx.command_path} {cmd_name}` needs the {self.extra} extra "
                f"({exc.name} is not installed): pip install 'savier[{self.extra}]'",
                ctx,
            ) from exc

    def format_commands(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        with formatter.section("Commands"):
            formatter.write_dl([(name, short) for name, (short, _) in self.subcommands.items()])

    def invoke(self, ctx: click.Context) -> Any:
        """Run the subcommand; a :class:`SavierError` exits with its message, not a traceback.

        The log goes to stderr (:func:`savier.logs.configure_logging`).
        """
        configure_logging()
        try:
            return super().invoke(ctx)
        except SavierError as exc:
            raise click.ClickException(str(exc)) from exc

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        starts_known = bool(args) and (
            args[0] in self.subcommands or args[0] in self.get_help_option_names(ctx)
        )
        if self.default is not None and not starts_known:
            args = [self.default, *args]
        return super().parse_args(ctx, args)


_DIRECTORY = click.Path(file_okay=False, path_type=Path)

_XENIUM_BUNDLE_DIR = click.option(
    "--xenium-bundle-dir", required=True, type=_DIRECTORY, help="Xenium bundle directory"
)
_OUTDIR = click.option("--outdir", required=True, type=_DIRECTORY, help="Output directory")


def _device_option(default: str) -> Decorator:
    return click.option(
        "--device",
        type=click.Choice(["auto", "cpu", "gpu"]),
        default=default,
        show_default=True,
        help=(
            "Compute backend. 'cpu' uses the CPU even where a GPU is visible; 'gpu' "
            "requires a usable CUDA device and fails if none is found; 'auto' uses "
            "the GPU when one is present."
        ),
    )


def _thresholds_option(default: str | None, analysis: str = "imageqc") -> Decorator:
    label = {"imageqc": "Image QC", "moleculeqc": "Molecule QC"}[analysis]
    return click.option(
        "--thresholds",
        default=default,
        type=click.Path(dir_okay=False),
        help=f"{label} thresholds YAML. Default: the packaged {analysis}_thresholds.yaml.",
    )


def _check_sample_id(ctx: click.Context, param: click.Parameter, value: str | None) -> str | None:
    """Reject a sample id that :func:`savier.multiqc.check_sample_id` rejects."""
    if value is None:
        return None
    try:
        return check_sample_id(value)
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc


def _sample_id_option(defaults: dict[str, Any]) -> Decorator:
    """The ``--sample-id`` option of the report commands and of ``savier moleculeqc run``."""
    return click.option(
        "--sample-id",
        default=defaults["sample_id"],
        callback=_check_sample_id,
        help=(
            "Sample identifier shown in the report. Default: the id that evaluate recorded "
            "(image QC only), else the bundle directory name."
        ),
    )


#: The help of --full-outputs on evaluate, on report and on the run commands.
_EVALUATE_FULL_HELP = (
    "Write every output file: the tables, the PDF figures, the figures that the report "
    "does not embed and the figure source tables. Without it, only the files that the "
    "report reads."
)
_RUN_FULL_HELP = (
    f"{_EVALUATE_FULL_HELP} With it, each report also writes the MultiQC custom-content "
    "files next to the HTML."
)
_REPORT_FULL_HELP = (
    "Also write the MultiQC custom-content files next to the HTML. Without it, the "
    "report removes the ones an earlier run left."
)


def _full_outputs_option(default: bool, help_text: str = _EVALUATE_FULL_HELP) -> Decorator:
    return click.option("--full-outputs", is_flag=True, default=default, help=help_text)


def _non_gene_prefix_option(default: tuple[str, ...]) -> Decorator:
    return click.option(
        "--non-gene-prefix",
        multiple=True,
        default=default,
        show_default=True,
        help=(
            "Name prefix of the negative-control probes, matched in any case; repeat it "
            "for more than one. Image QC and molecule QC use the same prefixes."
        ),
    )


def _image_options(
    defaults: dict[str, Any], full_help: str = _EVALUATE_FULL_HELP
) -> list[Decorator]:
    """The options of ``savier imageqc evaluate`` after the bundle and output directories."""
    return [
        click.option(
            "--roi-size",
            default=defaults["roi_size"],
            type=int,
            show_default=True,
            help="Tile size in pixels",
        ),
        click.option(
            "--max-scatter-points",
            default=defaults["max_scatter_points"],
            type=int,
            show_default=True,
            help=(
                "Most points that a scatter figure plots; 0 plots every point. The map "
                "of the high and low nuclear texture cells caps each class on its own, "
                "so it can plot twice this number."
            ),
        ),
        click.option(
            "--sample-id",
            default=defaults["sample_id"],
            callback=_check_sample_id,
            help=(
                "Sample identifier, written to the log and recorded in the outputs; "
                "the report shows it."
            ),
        ),
        click.option(
            "--no-snr",
            is_flag=True,
            default=defaults["no_snr"],
            help=(
                "Do not compute the SNR metrics (image Otsu and quartiles, transcripts, "
                "slide matrix, negative-probe spatial)."
            ),
        ),
        click.option(
            "--snr-with-moran",
            is_flag=True,
            default=defaults["snr_with_moran"],
            help="Add Moran's I to the negative-probe spatial SNR (needs the spatial-stats extra).",
        ),
        click.option(
            "--max-gpus",
            "max_gpus",
            default=defaults["max_gpus"],
            type=int,
            show_default=True,
            help="Most CUDA devices to use; 0 uses every device.",
        ),
        _thresholds_option(defaults["thresholds"]),
        _device_option(defaults["device"]),
        _full_outputs_option(defaults["full_outputs"], full_help),
        _non_gene_prefix_option(defaults["non_gene_prefix"]),
    ]


def _molecule_options(
    defaults: dict[str, Any], full_help: str = _EVALUATE_FULL_HELP
) -> list[Decorator]:
    """The options of ``savier moleculeqc evaluate`` after the bundle and output directories."""
    return [
        _non_gene_prefix_option(defaults["non_gene_prefix"]),
        _thresholds_option(defaults["thresholds"], "moleculeqc"),
        _full_outputs_option(defaults["full_outputs"], full_help),
    ]


def _imageqc_evaluate() -> click.Command:
    from savier.imageqc.evaluate import evaluate, run_cli

    def command(**kwargs: Any) -> None:
        run_cli(**kwargs)

    return _command(
        "evaluate",
        "Evaluate the morphology images of a Xenium bundle.",
        [_XENIUM_BUNDLE_DIR, _OUTDIR, *_image_options(_defaults(evaluate))],
        command,
    )


def _moleculeqc_evaluate() -> click.Command:
    from savier.moleculeqc.evaluate import evaluate

    def command(**kwargs: Any) -> None:
        evaluate(**kwargs)

    return _command(
        "evaluate",
        "Evaluate the decoded transcripts of a Xenium bundle.",
        [_XENIUM_BUNDLE_DIR, _OUTDIR, *_molecule_options(_defaults(evaluate))],
        command,
    )


_REPORT_BUNDLE = click.option(
    "--xenium-bundle-dir",
    default=None,
    type=_DIRECTORY,
    help=(
        "Xenium bundle directory. The report shows its name; the image QC report also "
        "reads its pixel size from experiment.xenium."
    ),
)


def _report_command(analysis: str, report: Callable[..., Any], html: str) -> click.Command:
    def command(**kwargs: Any) -> None:
        report(**kwargs)

    label = {"imageqc": "image QC", "moleculeqc": "molecule QC"}[analysis]
    return _command(
        "report",
        f"Write {html} into OUTDIR from the {label} outputs and their verdicts.",
        [
            _OUTDIR,
            _REPORT_BUNDLE,
            _sample_id_option(_defaults(report)),
            _full_outputs_option(_defaults(report)["full_outputs"], _REPORT_FULL_HELP),
        ],
        command,
    )


def _imageqc_report() -> click.Command:
    from savier.imageqc.report import REPORT_FILE, report

    return _report_command("imageqc", report, REPORT_FILE)


def _moleculeqc_report() -> click.Command:
    from savier.moleculeqc.report import REPORT_FILE, report

    return _report_command("moleculeqc", report, REPORT_FILE)


def _imageqc_run() -> click.Command:
    from savier.imageqc.evaluate import evaluate, run_cli
    from savier.imageqc.report import report

    def command(**kwargs: Any) -> None:
        run_cli(**kwargs)
        report(
            kwargs["outdir"],
            kwargs["xenium_bundle_dir"],
            kwargs["sample_id"],
            full_outputs=kwargs["full_outputs"],
        )

    return _command(
        "run",
        "Evaluate the morphology images, then write the report.",
        [_XENIUM_BUNDLE_DIR, _OUTDIR, *_image_options(_defaults(evaluate), _RUN_FULL_HELP)],
        command,
    )


def _moleculeqc_run() -> click.Command:
    from savier.moleculeqc.evaluate import evaluate
    from savier.moleculeqc.report import report

    def command(sample_id: str | None, **kwargs: Any) -> None:
        evaluate(**kwargs)
        report(
            kwargs["outdir"],
            kwargs["xenium_bundle_dir"],
            sample_id,
            full_outputs=kwargs["full_outputs"],
        )

    options: list[Decorator] = [
        _XENIUM_BUNDLE_DIR,
        _OUTDIR,
        *_molecule_options(_defaults(evaluate), _RUN_FULL_HELP),
        _sample_id_option(_defaults(report)),
    ]
    return _command(
        "run", "Evaluate the decoded transcripts, then write the report.", options, command
    )


def _run() -> click.Command:
    from savier.imageqc.evaluate import evaluate as image_evaluate
    from savier.imageqc.evaluate import run_cli
    from savier.imageqc.report import report as image_report
    from savier.moleculeqc.evaluate import evaluate as molecule_evaluate
    from savier.moleculeqc.report import report as molecule_report

    def command(xenium_bundle_dir: Path, outdir: Path, **image_kwargs: Any) -> None:
        image_out, molecule_out = outdir / "imageqc", outdir / "moleculeqc"
        run_cli(xenium_bundle_dir, image_out, **image_kwargs)
        sample_id, full = image_kwargs["sample_id"], image_kwargs["full_outputs"]
        image_report(image_out, xenium_bundle_dir, sample_id, full_outputs=full)
        molecule_evaluate(
            xenium_bundle_dir,
            molecule_out,
            non_gene_prefix=image_kwargs["non_gene_prefix"],
            full_outputs=full,
        )
        molecule_report(molecule_out, xenium_bundle_dir, sample_id, full_outputs=full)

    return _command(
        "run",
        "Run image QC, then molecule QC, on one Xenium bundle, each with its report. "
        "The outputs go to OUTDIR/imageqc and OUTDIR/moleculeqc. "
        "The options are those of `savier imageqc evaluate`; molecule QC takes "
        "--full-outputs and --non-gene-prefix from them.",
        [_XENIUM_BUNDLE_DIR, _OUTDIR, *_image_options(_defaults(image_evaluate), _RUN_FULL_HELP)],
        command,
    )


imageqc = _LazyGroup(
    "imageqc",
    help="Image QC of the morphology images. Without a subcommand, runs `savier imageqc run`.",
    subcommands={
        "evaluate": ("Evaluate the morphology images.", _imageqc_evaluate),
        "report": ("Write the HTML report of the outputs.", _imageqc_report),
        "run": ("Evaluate, then report.", _imageqc_run),
    },
    extra="imageqc",
    default="run",
)

moleculeqc = _LazyGroup(
    "moleculeqc",
    help=(
        "Molecule QC of the decoded transcripts. "
        "Without a subcommand, runs `savier moleculeqc run`."
    ),
    subcommands={
        "evaluate": ("Evaluate the decoded transcripts.", _moleculeqc_evaluate),
        "report": ("Write the HTML report of the outputs.", _moleculeqc_report),
        "run": ("Evaluate, then report.", _moleculeqc_run),
    },
    extra="moleculeqc",
    default="run",
)

main = _LazyGroup(
    "savier",
    help="Quality control for 10x Genomics Xenium and Atera bundles.",
    context_settings={"help_option_names": ["-h", "--help"]},
    subcommands={
        "imageqc": ("Image QC of the morphology images.", lambda: imageqc),
        "moleculeqc": ("Molecule QC of the decoded transcripts.", lambda: moleculeqc),
        "run": ("Run image QC and molecule QC, with reports, on one bundle.", _run),
    },
    extra="all",
)
