#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convertit les scripts à cellules (# %%) en notebooks Jupyter exécutables.

Les scripts restent la source de vérité ; les notebooks sont générés puis
exécutés avec nbconvert pour conserver les sorties et les figures.
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = {
    "01_eda_and_cleaning.py": "01_eda_and_cleaning.ipynb",
    "02_preprocessing_and_baselines.py": "02_preprocessing_and_baselines.ipynb",
}


def split_cells(text: str) -> list[tuple[str, str]]:
    """Découpe un script en cellules (type, contenu) sur les marqueurs # %%.

    Le premier bloc, avant tout marqueur, est ignoré s'il ne contient que
    l'en-tête de fichier (coding, docstring de module). Les cellules markdown
    sont des lignes commentées après ``# %% [markdown]``.
    """
    lines = text.splitlines()
    cells: list[tuple[str, list[str]]] = []
    current_type: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_lines
        if current_type is not None and current_lines:
            content = "\n".join(current_lines).strip("\n")
            if content.strip():
                cells.append((current_type, current_lines.copy()))
        current_lines = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# %%"):
            flush()
            current_type = "markdown" if "[markdown]" in stripped else "code"
            continue
        if current_type is not None:
            current_lines.append(line)
    flush()

    result: list[tuple[str, str]] = []
    for cell_type, cell_lines in cells:
        if cell_type == "markdown":
            cleaned = []
            for line in cell_lines:
                if line.startswith("# "):
                    cleaned.append(line[2:])
                elif line.strip() == "#":
                    cleaned.append("")
                else:
                    cleaned.append(line)
            result.append(("markdown", "\n".join(cleaned).strip()))
        else:
            result.append(("code", "\n".join(cell_lines).rstrip()))
    return result


def build_notebook(script_path: Path) -> nbf.NotebookNode:
    text = script_path.read_text(encoding="utf-8")
    nb = nbf.v4.new_notebook()
    nb.metadata.update(
        {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        }
    )
    for cell_type, content in split_cells(text):
        if cell_type == "markdown":
            nb.cells.append(nbf.v4.new_markdown_cell(content))
        else:
            nb.cells.append(nbf.v4.new_code_cell(content))
    return nb


def main() -> None:
    notebooks_dir = ROOT / "notebooks"
    notebooks_dir.mkdir(exist_ok=True)
    for script_name, notebook_name in SCRIPTS.items():
        script_path = ROOT / "scripts" / script_name
        notebook_path = notebooks_dir / notebook_name
        nb = build_notebook(script_path)
        nbf.write(nb, str(notebook_path))
        print(f"✔ {notebook_path.relative_to(ROOT)} ({len(nb.cells)} cellules)")


if __name__ == "__main__":
    main()
