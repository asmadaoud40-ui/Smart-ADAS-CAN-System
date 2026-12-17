"""Genere les modeles de panneaux dans dataset/templates.

    python tools/generate_signs.py              # tous les modeles
    python tools/generate_signs.py _INTERDIT    # seulement ceux cites

Un nom qui commence par "_" est un modele de rejet : le classifieur ne le
renvoie jamais, il sert a refuser les panneaux ronds rouges hors perimetre.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOUS = ["STOP", "30", "50", "70", "_INTERDIT"]


def dessine(label):
    img = np.full((240, 240, 3), 255, np.uint8)
    if label == "STOP":
        pts = np.array([[70, 0], [169, 0], [239, 70], [239, 169], [169, 239], [70, 239],
                        [0, 169], [0, 70]], np.int32)
        cv2.fillPoly(img, [pts], (0, 0, 220))
        cv2.polylines(img, [np.round((pts - 120) * .9 + 120).astype(np.int32)], True,
                      (255, 255, 255), 4)
        color, scale, thick = (255, 255, 255), 1.8, 5
    elif label == "_INTERDIT":
        cv2.circle(img, (120, 120), 119, (0, 0, 220), -1)
        cv2.rectangle(img, (36, 100), (204, 140), (255, 255, 255), -1)
        return img
    else:
        cv2.circle(img, (120, 120), 119, (0, 0, 220), -1)
        cv2.circle(img, (120, 120), 94, (255, 255, 255), -1)
        color, scale, thick = (0, 0, 0), 3, 7
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.putText(img, label, ((240 - w) // 2, (240 + h) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick, cv2.LINE_AA)
    return img


def generate(labels=TOUS):
    dest = ROOT / "dataset" / "templates"
    dest.mkdir(parents=True, exist_ok=True)
    for label in labels:
        cv2.imwrite(str(dest / (label + ".png")), dessine(label))


if __name__ == "__main__":
    generate(sys.argv[1:] or TOUS)
