"""I/O helpers for SMILES, CSV, and JSON files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, MutableMapping, Sequence

import pandas as pd


PathLike = str | Path


def ensure_directory(path: PathLike) -> Path:
    """Ensure a directory exists and return the resolved path.

    Args:
        path: Target directory.

    Returns:
        Path: Created or existing directory.
    """
    resolved = Path(path).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def read_smiles_file(path: PathLike) -> list[str]:
    """Read SMILES strings from a line-delimited text file.

    Args:
        path: Target `.smi`/`.txt` path.

    Returns:
        list[str]: Filtered SMILES strings.
    """
    resolved = Path(path).expanduser().resolve()
    with resolved.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def write_smiles_file(smiles: Sequence[str], path: PathLike) -> Path:
    """Write a sequence of SMILES strings to disk.

    Args:
        smiles: Iterable of SMILES strings.
        path: Destination file path.

    Returns:
        Path: Resolved path pointing to the written file.
    """
    resolved = Path(path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as handle:
        for item in smiles:
            handle.write(f"{item}\n")
    return resolved


def read_csv_with_schema(path: PathLike, required_columns: Sequence[str]) -> pd.DataFrame:
    """Load CSV data and validate that required columns exist.

    Args:
        path: Input CSV path.
        required_columns: Column names that must be present.

    Returns:
        pandas.DataFrame: Loaded dataframe.

    Raises:
        ValueError: If a required column is missing.
    """
    df = pd.read_csv(Path(path).expanduser().resolve())
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df


def write_json(data: Iterable[Mapping[str, object]], path: PathLike) -> Path:
    """Write an iterable of mappings as a JSON list.

    Args:
        data: Iterable payload.
        path: Destination JSON path.

    Returns:
        Path: Resolved output path.
    """
    resolved = Path(path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as handle:
        json.dump(list(data), handle, indent=2, ensure_ascii=False)
    return resolved


def read_json_with_schema(
    path: PathLike, required_keys: Sequence[str]
) -> list[MutableMapping[str, object]]:
    """Read JSON list and validate that required keys exist in each object.

    Args:
        path: Input JSON file path.
        required_keys: Keys that must be found in each record.

    Returns:
        list[MutableMapping[str, object]]: Validated list of dictionaries.

    Raises:
        ValueError: If the JSON root is not a list or keys are missing.
    """
    resolved = Path(path).expanduser().resolve()
    with resolved.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError("JSON root must be a list.")
    validated: list[MutableMapping[str, object]] = []
    for idx, row in enumerate(payload):
        if not isinstance(row, MutableMapping):
            raise ValueError(f"Entry {idx} is not an object.")
        missing = [key for key in required_keys if key not in row]
        if missing:
            raise ValueError(f"Entry {idx} missing keys: {missing}")
        validated.append(row)
    return validated
