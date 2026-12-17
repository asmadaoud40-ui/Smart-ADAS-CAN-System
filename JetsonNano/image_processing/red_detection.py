"""Detection du rouge seul, gardee pour la compatibilite et les outils de mesure.

Le programme utilise image_processing/detection.py (rouge, bleu, clair, formes).
"""
from image_processing.detection import (MARGE, TAILLE_MIN, hsv_egalise, masque,  # noqa: F401
                                        recouvrement, zones_couleur)


def detect_red(frame):
    return masque(hsv_egalise(frame), "rouge")


def candidates(frame, maximum=3):
    mask = detect_red(frame)
    gardees = []
    sures, _ = zones_couleur(mask, "rouge")          # contours directs seulement
    for z in sorted(sures, key=lambda z: z.w * z.h, reverse=True):
        if all(recouvrement(z[:4], g) < 0.5 for g in gardees):
            gardees.append(tuple(z[:4]))
    return mask, gardees[:maximum]
