# -*- coding: utf-8 -*-
"""Insère les figures réelles dans reports/rapport.pdf à la place des cadres
« image à placer ici » laissés par la compilation LaTeX.

Le script repère chaque cadre à partir du nom de fichier affiché dans le PDF,
efface le texte et le cadre du placeholder, puis insère l'image correspondante
en conservant son ratio d'aspect.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = ROOT / "reports" / "rapport.pdf"
FIG_DIR = ROOT / "figures"

# Nom du placeholder affiché dans le PDF -> fichier de figure réel.
PLACEHOLDER_TO_FIGURE = {
    "figures/fig1apercu.png": "figure1_dataset_overview.png",
    "figures/fig2comparaison.png": "figure2_f1_scores.png",
    "figures/fig3optuna.png": "figure3_optuna_progression.png",
    "figures/fig4temps.png": "figure4_search_time_vs_f1.png",
    "figures/fig5confusion.png": "figure5_confusion_matrix.png",
    "figures/fig6roc.png": "figure6_roc_curve.png",
    "figures/fig7famille.png": "figure8_detection_by_category.png",
    "figures/fig8vuesnouvelles.png": "figure9_seen_vs_novel.png",
    "figures/fig9cvgroupee.png": "figure10_grouped_cv.png",
}


def find_frame(page: pymupdf.Page, text_rect: pymupdf.Rect) -> pymupdf.Rect:
    """Retrouve le cadre rectangulaire entourant le texte du placeholder."""
    ys = []
    xs = []
    for drawing in page.get_drawings():
        r = drawing["rect"]
        # Le cadre est constitué de 4 segments (2 horizontaux, 2 verticaux)
        # de largeur ~370 pt, centré au milieu de la page.
        if r.height < 1 and r.width > 300 and r.x0 < 120 and r.x1 > 475:
            if abs((r.y0 + r.y1) / 2 - (text_rect.y0 + text_rect.y1) / 2) < 90:
                ys.append(r.y0)
        if r.width < 1 and r.height > 100 and 105 < r.x0 < 120:
            if r.y0 < text_rect.y1 and r.y1 > text_rect.y0:
                xs.append(r.x0)
    if len(ys) < 2 or not xs:
        raise RuntimeError(f"Cadre introuvable autour de {text_rect}")
    top, bottom = min(ys), max(ys)
    left = min(xs)
    # La verticale droite est symétrique par rapport au centre de la page.
    right = page.rect.width - left
    return pymupdf.Rect(left, top, right, bottom)


def insert_fitted_image(page: pymupdf.Page, box: pymupdf.Rect, image_path: Path) -> None:
    """Insère l'image centrée dans le cadre en respectant son ratio d'aspect."""
    with Image.open(image_path) as im:
        width_px, height_px = im.size
    aspect = width_px / height_px
    padding = 2.0
    avail_w = (box.x1 - box.x0) - 2 * padding
    avail_h = (box.y1 - box.y0) - 2 * padding
    if avail_w / avail_h > aspect:
        h = avail_h
        w = h * aspect
    else:
        w = avail_w
        h = w / aspect
    x0 = box.x0 + ((box.x1 - box.x0) - w) / 2
    y0 = box.y0 + ((box.y1 - box.y0) - h) / 2
    rect = pymupdf.Rect(x0, y0, x0 + w, y0 + h)
    page.insert_image(rect, filename=str(image_path), keep_proportion=True)


def main() -> None:
    doc = pymupdf.open(PDF_PATH)
    replaced = 0
    for page in doc:
        text = page.get_text()
        if "image à placer ici" not in text:
            continue
        for block in page.get_text("blocks"):
            block_text = block[4].strip()
            placeholder = next(
                (name for name in PLACEHOLDER_TO_FIGURE if name in block_text), None
            )
            if placeholder is None:
                continue
            figure_path = FIG_DIR / PLACEHOLDER_TO_FIGURE[placeholder]
            if not figure_path.exists():
                raise FileNotFoundError(figure_path)
            text_rect = pymupdf.Rect(block[:4])
            box = find_frame(page, text_rect)
            # Supprime le texte et le cadre du placeholder.
            page.add_redact_annot(box + (-0.5, -0.5, 0.5, 0.5))
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_NONE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
                text=pymupdf.PDF_REDACT_TEXT_REMOVE,
            )
            insert_fitted_image(page, box, figure_path)
            replaced += 1
            print(f"Page {page.number + 1}: {placeholder} -> {figure_path.name}")
    if replaced != len(PLACEHOLDER_TO_FIGURE):
        raise RuntimeError(f"{replaced} figures remplacées sur {len(PLACEHOLDER_TO_FIGURE)}")
    tmp_path = PDF_PATH.with_suffix(".tmp.pdf")
    doc.save(tmp_path, garbage=3, deflate=True)
    doc.close()
    tmp_path.replace(PDF_PATH)
    print(f"PDF mis à jour : {PDF_PATH} ({replaced} figures)")


if __name__ == "__main__":
    main()
