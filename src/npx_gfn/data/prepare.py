"""Dataset preparation script."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
from rdkit import Chem

from npx_gfn.data import features
from npx_gfn.data.csk import build_csk_map
from npx_gfn.utils.chem import standardize_smiles


PathLike = str | Path


def _ensure_mol(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles, sanitize=True)
    if mol is None:
        msg = f"Failed to parse SMILES '{smiles}'"
        raise ValueError(msg)
    Chem.SanitizeMol(mol)
    return mol


def prepare_dataset(input_path: PathLike, output_path: PathLike, log_dir: Path | None = None) -> pd.DataFrame:
    """Prepare a reference dataset with context and scaffold annotations.

    Args:
        input_path: CSV file containing at least a ``smiles`` column.
        output_path: Destination parquet file.
        log_dir: Directory for logging failed SMILES (defaults to ``logs``).

    Returns:
        pandas.DataFrame: Processed rows.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    log_dir = Path("logs") if log_dir is None else log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    if "smiles" not in df.columns:
        raise ValueError("Input CSV must contain a 'smiles' column.")

    rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for smiles in df["smiles"]:
        if not isinstance(smiles, str) or not smiles.strip():
            continue
        try:
            standardized = standardize_smiles(smiles.strip())
            mol = _ensure_mol(standardized)
            atom_ctx = features.build_context(mol)
            csk_payload = build_csk_map(mol)
            rows.append(
                {
                    "smiles": standardized,
                    "core_smiles": csk_payload.core_smiles,
                    "atom_context": atom_ctx,
                    "csk_map": csk_payload.as_dict(),
                }
            )
        except Exception as exc:  # noqa: BLE001 - log for later review
            failures.append({"smiles": smiles, "reason": str(exc)})

    result = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    persist_df = result.copy()
    persist_df["atom_context"] = persist_df["atom_context"].apply(json.dumps)
    persist_df["csk_map"] = persist_df["csk_map"].apply(json.dumps)
    persist_df.to_parquet(output_path, index=False)

    if failures:
        fail_path = log_dir / "failed_smiles.csv"
        fail_df = pd.DataFrame(failures)
        fail_df.to_csv(fail_path, index=False)

    return result
