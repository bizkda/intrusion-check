#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Génère le rapport PDF à partir du Markdown `report/RAPPORT_TECHNIQUE.md`.

Dépendances : `markdown` et `weasyprint` (voir requirements-report.txt).
Le rendu conserve les figures du dossier `figures/` et ajoute une pagination.
"""

from __future__ import annotations

import re
from pathlib import Path

import markdown
from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
SOURCE = REPORT_DIR / "RAPPORT_TECHNIQUE.md"
OUTPUT = REPORT_DIR / "Rapport_DataMining_NIDS.pdf"

CSS = """
@page {
  size: A4;
  margin: 20mm 18mm 18mm 18mm;
  @top-center {
    content: "Détection d'intrusions réseau sur NSL-KDD";
    font-family: "DejaVu Sans", sans-serif;
    font-size: 8pt;
    color: #777;
  }
  @bottom-right {
    content: "Page " counter(page) " / " counter(pages);
    font-family: "DejaVu Sans", sans-serif;
    font-size: 8pt;
    color: #777;
  }
}
@page :first {
  @top-center { content: none; }
  @bottom-right { content: none; }
}
html { font-family: "DejaVu Serif", Georgia, serif; font-size: 10.5pt; color: #1d1d1f; }
body { line-height: 1.45; }
h1 {
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 18pt;
  color: #17365d;
  border-bottom: 2px solid #17365d;
  padding-bottom: 4px;
  margin-top: 0;
  page-break-before: always;
}
body > h1:first-of-type { page-break-before: avoid; }
h2 {
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 14pt;
  color: #17365d;
  margin-top: 18px;
  page-break-after: avoid;
}
h3 {
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 11.5pt;
  color: #2b5c8f;
  margin-top: 14px;
  page-break-after: avoid;
}
p { text-align: justify; margin: 6px 0; }
ul, ol { margin: 6px 0 6px 18px; }
li { margin: 3px 0; text-align: justify; }
table {
  border-collapse: collapse;
  width: 100%;
  margin: 10px 0 14px 0;
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 7.6pt;
  page-break-inside: auto;
}
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th, td {
  border: 0.5pt solid #b8c6d9;
  padding: 3px 4px;
  vertical-align: top;
}
th { background: #dbe5f1; color: #17365d; font-weight: bold; }
tbody tr:nth-child(even) { background: #f5f8fc; }
code {
  font-family: "DejaVu Sans Mono", monospace;
  font-size: 8.2pt;
  background: #eef2f7;
  padding: 1px 2px;
  border-radius: 2px;
}
pre {
  background: #f4f6f9;
  border-left: 3px solid #2b5c8f;
  padding: 8px;
  overflow-x: auto;
  font-size: 8.2pt;
  page-break-inside: avoid;
}
img {
  display: block;
  max-width: 100%;
  max-height: 190mm;
  margin: 10px auto 4px auto;
  page-break-inside: avoid;
}
em { color: #333; }
blockquote {
  border-left: 3px solid #c9d6e5;
  margin: 8px 0;
  padding: 2px 10px;
  color: #444;
  background: #f8fafc;
}
a { color: #1f4e79; text-decoration: none; }
hr { border: none; border-top: 0.5pt solid #c9d6e5; margin: 14px 0; }
"""


def build_html(markdown_text: str) -> str:
    body = markdown.markdown(
        markdown_text,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list"],
        output_format="html5",
    )
    # Première page : titre, sous-titre et auteurs, sans passer par le markdown.
    title_match = re.search(r"^#\s+(.+)$", markdown_text, flags=re.MULTILINE)
    title = title_match.group(1).strip() if title_match else "Rapport de projet"
    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="author" content="MANSOUR Abderezak, MAMOUNI Badreddine">
<meta name="description" content="Détection d'intrusions réseau sur NSL-KDD et optimisation d'hyperparamètres">
<title>{title}</title>
<style>{CSS}</style>
</head>
<body>
{body}
</body>
</html>"""


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source introuvable : {SOURCE}")
    text = SOURCE.read_text(encoding="utf-8")
    html = build_html(text)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    HTML(string=html, base_url=str(REPORT_DIR)).write_pdf(str(OUTPUT))
    print(f"✔ Rapport PDF généré : {OUTPUT}")
    print(f"  Taille : {OUTPUT.stat().st_size / 1024:.1f} Ko")


if __name__ == "__main__":
    main()
