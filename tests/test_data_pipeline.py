"""Data preparation pipeline tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from npx_gfn.cli import app
from npx_gfn.data.prepare import prepare_dataset


runner = CliRunner()


def test_prepare_dataset_generates_expected_payload(tmp_path: Path) -> None:
    """Ensure dataset preparation emits structured payloads."""
    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "ref.parquet"
    log_dir = tmp_path / "logs"
    pd.DataFrame({"smiles": ["c1ccccc1O", "CC(=O)[O-].[Na+]", "invalid"]}).to_csv(
        input_path, index=False
    )

    result = prepare_dataset(input_path, output_path, log_dir=log_dir)
    assert output_path.exists()
    assert len(result) == 2

    loaded = pd.read_parquet(output_path)
    for column in ("smiles", "core_smiles", "atom_context", "csk_map"):
        assert column in loaded.columns

    for _, row in loaded.iterrows():
        json.loads(row["atom_context"])
        json.loads(row["csk_map"])

    failed_log = log_dir / "failed_smiles.csv"
    assert failed_log.exists()
    assert "invalid" in failed_log.read_text(encoding="utf-8")


def test_cli_data_prepare_runs(tmp_path: Path) -> None:
    """CLI route for data preparation should succeed."""
    with runner.isolated_filesystem():
        input_path = Path("input.csv")
        pd.DataFrame({"smiles": ["c1ccccc1O"]}).to_csv(input_path, index=False)
        result = runner.invoke(
            app, ["data", "prepare", "--in", str(input_path), "--out", "ref.parquet"]
        )
        assert result.exit_code == 0, result.stderr
        assert Path("ref.parquet").exists()
