"""Command-line interface for npx_gfn."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence

import typer
from hydra import compose, initialize_config_dir
from hydra.errors import HydraException
from omegaconf import DictConfig
from rich.console import Console


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
app = typer.Typer(help="NPX-GFN multi-stage pipeline runner.")
data_app = typer.Typer(help="Data preprocessing entry-points.")
viz_app = typer.Typer(help="Visualization utilities.")
app.add_typer(data_app, name="data")
app.add_typer(viz_app, name="viz")
console = Console()


def _load_config(config_name: str, overrides: Sequence[str] | None = None) -> DictConfig:
    """Load a Hydra configuration from the local configs directory.

    Args:
        config_name: Name of the configuration file (without suffix).
        overrides: Optional override strings in Hydra syntax.

    Returns:
        DictConfig: Parsed Hydra configuration tree.
    """
    if not CONFIG_DIR.exists():
        msg = f"Config directory {CONFIG_DIR} is missing."
        raise FileNotFoundError(msg)
    override_list: List[str] = list(overrides or [])
    try:
        with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
            return compose(config_name=config_name, overrides=override_list)
    except HydraException as exc:
        raise RuntimeError(f"Failed to load config '{config_name}': {exc}") from exc


def _typer_overrides(overrides: Iterable[str] | None) -> List[str]:
    """Convert Typer iterable option into a list of override strings."""
    return list(overrides or [])


@app.command("train_prior")
def train_prior(
    config_name: str = typer.Option("config", "--config-name", "-c", help="Hydra config name."),
    override: List[str] | None = typer.Option(
        None, "--override", "-o", help="Hydra override strings.", show_default=False
    ),
) -> None:
    """Entry-point for prior pretraining."""
    from npx_gfn.priors.train import train_prior_model

    cfg = _load_config(config_name, _typer_overrides(override))
    summary = train_prior_model(cfg)
    console.print(f"[bold green]Saved prior checkpoint to {summary.checkpoint_path}[/bold green]")


@app.command("train_gfn")
def train_gfn(
    config_name: str = typer.Option("config", "--config-name", "-c", help="Hydra config name."),
    override: List[str] | None = typer.Option(
        None, "--override", "-o", help="Hydra override strings.", show_default=False
    ),
) -> None:
    """Entry-point for online GFlowNet training."""
    cfg = _load_config(config_name, _typer_overrides(override))
    console.print(f"[bold]TODO: hook[/bold] train_gfn with config: {cfg.pretty()}")


@app.command("sample")
def sample(
    config_name: str = typer.Option("config", "--config-name", "-c", help="Hydra config name."),
    override: List[str] | None = typer.Option(
        None, "--override", "-o", help="Hydra override strings.", show_default=False
    ),
    num: int = typer.Option(100, "--num", help="Number of samples to draw."),
    output: Path = typer.Option(Path("outputs/samples.smi"), "--output", help="Output SMILES path."),
) -> None:
    """Entry-point for inference sampling."""
    from npx_gfn.sampling.sample import sample_smiles

    cfg = _load_config(config_name, _typer_overrides(override))
    path = sample_smiles(num_samples=num, output_path=output)
    console.print(f"[bold green]Saved {num} samples to {path}[/bold green]")


@app.command("eval")
def evaluate(
    config_name: str = typer.Option("config", "--config-name", "-c", help="Hydra config name."),
    override: List[str] | None = typer.Option(
        None, "--override", "-o", help="Hydra override strings.", show_default=False
    ),
    input_path: Path = typer.Option(Path("outputs/samples.smi"), "--input", help="Input SMILES file."),
    report_path: Path = typer.Option(Path("outputs/eval/report.md"), "--report", help="Report path."),
) -> None:
    """Entry-point for evaluation routines."""
    from npx_gfn.evals.distribution import compute_property_stats
    from npx_gfn.evals.diversity import pairwise_tanimoto
    from npx_gfn.evals.report import build_markdown_report, save_report
    from npx_gfn.utils.io import read_smiles_file

    cfg = _load_config(config_name, _typer_overrides(override))
    smiles = read_smiles_file(input_path)
    props = compute_property_stats(smiles)
    diversity = pairwise_tanimoto(smiles)
    markdown = build_markdown_report(props, diversity)
    path = save_report(markdown, report_path)
    console.print(f"[bold green]Report saved to {path}[/bold green]")


@viz_app.command("board")
def viz_board(
    metrics: Path = typer.Option(..., "--metrics", help="Path to metrics JSONL file."),
    output: Path = typer.Option(Path("outputs/viz/board.html"), "--output", help="HTML report path."),
) -> None:
    """Generate HTML dashboard from metrics JSONL."""
    from npx_gfn.viz.board import build_board

    build_board(metrics, output)
    console.print(f"[bold green]Visualization saved to {output}[/bold green]")
 

@data_app.command("prepare")
def data_prepare(
    input_path: Path = typer.Option(..., "--in", "--input", help="Input CSV with smiles column."),
    output_path: Path = typer.Option(..., "--out", "--output", help="Output parquet path."),
) -> None:
    """Prepare reference datasets with scaffold annotations."""
    from npx_gfn.data.prepare import prepare_dataset

    df = prepare_dataset(input_path, output_path)
    console.print(f"[bold green]Prepared {len(df)} molecules[/bold green] -> {output_path}")


def run_cli() -> None:
    """Invoke the Typer application."""
    app()


if __name__ == "__main__":
    run_cli()
