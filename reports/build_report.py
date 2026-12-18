#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Génère le rapport PDF NSL-KDD à partir de `reports/RAPPORT.md`.

Dépendances : `markdown` et `weasyprint` (voir requirements-report.txt).
Le rendu ajoute une page de garde, un en-tête, un pied de page paginé et
conserve les figures du dossier `figures/`.
"""

from __future__ import annotations

import re
from pathlib import Path

import markdown
from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
SOURCE = REPORT_DIR / "RAPPORT.md"
OUTPUT = REPORT_DIR / "Rapport_DataMining_NIDS_NSL-KDD.pdf"

CSS = """
@page {
  size: A4;
  margin: 22mm 18mm 20mm 18mm;
  @top-left {
    content: "Rapport de projet, Data Mining";
    font-family: "DejaVu Sans", sans-serif;
    font-size: 8pt;
    color: #666;
  }
  @top-right {
    content: "Optimisation des hyperparamètres (NIDS)";
    font-family: "DejaVu Sans", sans-serif;
    font-size: 8pt;
    color: #666;
  }
  @bottom-left {
    content: "Université de Béjaïa, Département d'Informatique";
    font-family: "DejaVu Sans", sans-serif;
    font-size: 8pt;
    color: #666;
  }
  @bottom-right {
    content: "Page " counter(page) " / " counter(pages);
    font-family: "DejaVu Sans", sans-serif;
    font-size: 8pt;
    color: #666;
  }
}
@page :first {
  margin: 20mm 20mm 20mm 20mm;
  @top-left { content: none; }
  @top-right { content: none; }
  @bottom-left { content: none; }
  @bottom-right { content: none; }
}
html {
  font-family: "DejaVu Serif", Georgia, serif;
  font-size: 10.3pt;
  color: #1d1d1f;
}
body { line-height: 1.45; margin: 0; }
.cover {
  height: 250mm;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: space-between;
  text-align: center;
  font-family: "DejaVu Sans", Arial, sans-serif;
  page-break-after: always;
}
.cover p { text-align: center; }
.cover .top p { margin: 2px 0; font-size: 10.5pt; }
.cover .faculty { margin-top: 28px; }
.cover .faculty p { margin: 3px 0; font-size: 12pt; }
.cover .report-type {
  margin-top: 58px;
  font-size: 20pt;
  font-weight: bold;
  letter-spacing: 1px;
  color: #17365d;
}
.cover .module { margin-top: 8px; font-size: 14pt; }
.cover .title-block { margin-top: 34px; padding: 0 12mm; }
.cover .title-main {
  font-size: 18pt;
  font-weight: bold;
  color: #17365d;
  margin: 0 0 10px 0;
}
.cover .title-sub {
  font-size: 11.5pt;
  line-height: 1.5;
  margin: 0;
  color: #222;
}
.cover .authors { margin-top: 46px; font-size: 11pt; }
.cover .authors .label { font-weight: bold; margin-bottom: 6px; }
.cover .authors .name { font-size: 13pt; margin: 4px 0; }
.cover .authors .program { margin-top: 10px; font-size: 11pt; }
.cover .bottom { margin-top: 40px; }
.cover .bottom p { margin: 4px 0; font-size: 11pt; }
.cover .year { margin-top: 16px; font-size: 12pt; font-weight: bold; }

h2 {
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 14pt;
  color: #17365d;
  border-bottom: 1.4pt solid #17365d;
  padding-bottom: 3px;
  margin-top: 20px;
  margin-bottom: 8px;
  page-break-after: avoid;
}
h3 {
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 11.2pt;
  color: #2b5c8f;
  margin-top: 14px;
  margin-bottom: 5px;
  page-break-after: avoid;
}
p { text-align: justify; margin: 6px 0; }
ul, ol { margin: 6px 0 6px 0; padding-left: 0; }
ul { list-style: none; padding-left: 16px; }
ol { list-style: none; counter-reset: item; padding-left: 4px; }
li { margin: 3px 0; text-align: justify; }
ul > li::before { content: "•\\00a0\\00a0"; color: #17365d; }
ol > li { counter-increment: item; }
ol > li::before { content: counter(item) ".\\00a0\\00a0"; }
table {
  border-collapse: collapse;
  width: 100%;
  margin: 10px 0 14px 0;
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 7.3pt;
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
  font-size: 8pt;
  background: #eef2f7;
  padding: 1px 2px;
  border-radius: 2px;
}
figure {
  margin: 12px 0 14px 0;
  text-align: center;
  page-break-inside: avoid;
}
figure img {
  display: block;
  max-width: 100%;
  max-height: 126mm;
  margin: 0 auto 4px auto;
}
figcaption {
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 8.2pt;
  color: #444;
  text-align: center;
  line-height: 1.35;
}
em { color: #333; }
a { color: #1f4e79; text-decoration: none; }
hr { border: none; border-top: 0.5pt solid #c9d6e5; margin: 12px 0; }
"""

COVER = """
<section class="cover">
  <div class="top">
    <p>République Algérienne Démocratique et Populaire</p>
    <p>Ministère de l'Enseignement Supérieur et de la Recherche Scientifique</p>
    <div class="faculty">
      <p>Université de Béjaïa</p>
      <p>Faculté des Sciences Exactes</p>
      <p>Département d'Informatique</p>
    </div>
  </div>

  <div>
    <div class="report-type">RAPPORT DE PROJET</div>
    <div class="module">Module : Data Mining</div>
    <div class="title-block">
      <div class="title-main">Optimisation des hyperparamètres</div>
      <p class="title-sub">
        Détection d'intrusions réseau :<br>
        comparaison de méthodes d'optimisation<br>
        sur le jeu de données NSL-KDD
      </p>
    </div>
  </div>

  <div class="bottom">
    <div class="authors">
      <div class="label">Réalisé par</div>
      <div class="name">MANSOUR Abderezak</div>
      <div class="name">MAMOUNI Badreddine</div>
      <div class="program">4e année d'ingéniorat, Génie Logiciel</div>
    </div>
    <div class="year">Décembre 2026</div>
  </div>
</section>
"""


def strip_front_matter(markdown_text: str) -> str:
    """Retire le bloc de titre Markdown (remplacé par la page de garde HTML)."""
    marker = re.search(r"\n---\s*\n", markdown_text)
    if not marker:
        return markdown_text
    return markdown_text[marker.end():]


def build_html(markdown_text: str) -> str:
    body_md = strip_front_matter(markdown_text)
    body = markdown.markdown(
        body_md,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list"],
        output_format="html5",
    )
    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="author" content="MANSOUR Abderezak, MAMOUNI Badreddine">
<meta name="description" content="Optimisation des hyperparamètres pour la détection d'intrusions réseau sur NSL-KDD">
<title>Optimisation des hyperparamètres — Détection d'intrusions réseau (NSL-KDD)</title>
<style>{CSS}</style>
</head>
<body>
{COVER}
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
