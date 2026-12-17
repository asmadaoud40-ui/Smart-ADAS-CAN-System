"""Compare plusieurs reseaux ONNX sur les memes images de test.

Pourquoi cet outil : chaque entrainement ecrit son propre rapport_test.txt, mais les
jeux de test peuvent changer entre deux essais (par exemple quand on relance
tools/preparer_panoramax.py). Ici tous les reseaux voient exactement les memes
decoupes, et passent par OpenCV comme sur la Jetson (cv2.dnn), pas par PyTorch.

Utilisation (depuis le dossier JetsonNano) :
    python tools\\comparer_reseaux.py models\\essai3_petit_fr\\panneaux_cnn.onnx ^
                                      models\\essai9_petit_autre10\\panneaux_cnn.onnx

Jeux de test (aucun n'a servi a l'entrainement ni au choix de l'epoque) :
  - GTSRB test officiel (12 630 images, Allemagne)
  - Panoramax "val" (photos francaises decoupees par notre detection)
  - BelgiumTSC Testing (photos belges decoupees par notre detection)
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from road_sign_recognition.classes import CLASSES, VITESSES, classe_gtsrb  # noqa: E402

TAILLE, MARGE = 48, 56
SEUIL = 0.80
AUTRE = CLASSES.index("AUTRE")


def jeux_de_test():
    """Renvoie {nom: (images uint8 N x 56 x 56 x 3 en RVB, classes)}."""
    jeux = {}
    d = np.load(ROOT / "dataset" / "gtsrb" / "cache_{}_numeros.npz".format(MARGE))
    jeux["GTSRB test"] = (d["xt"], np.array([CLASSES.index(classe_gtsrb(int(c))) for c in d["yt"]]))
    d = np.load(ROOT / "dataset" / "panoramax_fr" / "cache_56_val.npz")
    jeux["France (Panoramax val)"] = (d["x"], d["y"].astype(int))
    d = np.load(ROOT / "dataset" / "belgiumts" / "cache_56_Testing.npz")
    jeux["Belgique (BelgiumTSC test)"] = (d["x"], d["y"].astype(int))
    return jeux


def probabilites(reseau, images, lot=512):
    """Meme preparation que le programme : recadrage central 56 -> 48, (p - 127,5) / 127,5."""
    d = (MARGE - TAILLE) // 2
    sorties = []
    for i in range(0, len(images), lot):
        x = images[i:i + lot, d:d + TAILLE, d:d + TAILLE].astype(np.float32)
        x = (x - 127.5) / 127.5
        reseau.setInput(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
        z = reseau.forward()
        z = np.exp(z - z.max(1, keepdims=True))          # softmax
        sorties.append(z / z.sum(1, keepdims=True))
    return np.concatenate(sorties)


def mesures(p, y):
    pred, conf = p.argmax(1), p.max(1)
    panneau = y != AUTRE
    accepte = conf >= SEUIL
    vitesse = np.isin(y, [CLASSES.index(v) for v in VITESSES])
    pred_vitesse = np.isin(pred, [CLASSES.index(v) for v in VITESSES])
    critique = vitesse & pred_vitesse & (pred != y)
    return {
        "precision": 100 * np.mean(pred == y),
        "panneaux lus": 100 * np.mean((pred == y)[panneau]),
        "panneaux lus au seuil": 100 * np.mean(((pred == y) & accepte)[panneau]),
        "faux panneaux acceptes": int(((pred != AUTRE) & accepte & ~panneau).sum()),
        "erreurs critiques acceptees": int((critique & accepte).sum()),
    }


def main():
    fichiers = sys.argv[1:]
    if not fichiers:
        sys.exit(__doc__)
    reseaux = {f: cv2.dnn.readNetFromONNX(f) for f in fichiers}
    for nom, (x, y) in jeux_de_test().items():
        print("\n=== {} : {} decoupes dont {} panneaux ===".format(nom, len(y), int((y != AUTRE).sum())))
        print("{:58} {:>9} {:>9} {:>9} {:>7} {:>7}".format(
            "reseau", "precision", "lus", "lus>=0.8", "faux", "crit."))
        for f, reseau in reseaux.items():
            m = mesures(probabilites(reseau, x), y)
            print("{:58} {:8.2f}% {:8.2f}% {:8.2f}% {:7d} {:7d}".format(
                f[-58:], m["precision"], m["panneaux lus"], m["panneaux lus au seuil"],
                m["faux panneaux acceptes"], m["erreurs critiques acceptees"]))


if __name__ == "__main__":
    main()
