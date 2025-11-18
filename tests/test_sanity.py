"""Repository smoke tests."""

from __future__ import annotations

from typer.testing import CliRunner

from npx_gfn.cli import app
from npx_gfn.utils.chem import standardize_smiles


runner = CliRunner()


def test_cli_help_runs() -> None:
    """CLI --help should exit successfully."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "train_prior" in result.stdout


def test_standardize_smiles_removes_salts() -> None:
    """Standardization should drop salts and neutralize."""
    assert standardize_smiles("C[NH+](C)C.Cl") == "CN(C)C"


def test_standardize_smiles_canonicalizes() -> None:
    """Standardization should return canonical SMILES."""
    assert standardize_smiles("c1ccccc1O") == "Oc1ccccc1"


def test_standardize_smiles_handles_charged_fragments() -> None:
    """Standardization should canonicalize charged fragments."""
    assert standardize_smiles("CC(=O)[O-].[Na+]") == "CC(=O)O"
