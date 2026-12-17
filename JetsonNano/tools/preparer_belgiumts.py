"""Prepare les photos belges BelgiumTSC pour l'entrainement et la mesure.

    python tools/preparer_belgiumts.py

Jeu : https://btsd.ethz.ch/shareddata/ (BelgiumTSC_Training.zip 171 Mo et
BelgiumTSC_Testing.zip 77 Mo), extrait dans dataset/belgiumts/Training et Testing.
62 dossiers numerotes, un par sorte de panneau ; correspondance avec nos classes :
road_sign_recognition/classes.py, BELGIQUE. A citer si on l'utilise dans le rapport :
Timofte, Zimmermann, Van Gool, "Multi-view traffic sign detection, recognition, and 3D
localisation", Machine Vision and Applications, 2014.

Comme pour Panoramax, chaque photo est agrandie, entouree de bord prolonge, puis passe
par NOTRE detection : le reseau apprend exactement le cadrage du programme.
Sortie : dataset/belgiumts/cache_56_<Training|Testing>.npz et le taux de detection.
"""
import csv
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from image_processing.detection import recouvrement, zones
from road_sign_recognition.classes import CLASSES, ZONE_ATTENDUE, classe_belge
from road_sign_recognition.classifier import coherent
from preparer_panoramax import SORTIE, decoupe
from test_detection_gtsrb import mise_en_scene

DOSSIER = ROOT / "dataset" / "belgiumts"


def photos(split):
    """(chemin, boite du panneau, classe) pour chaque photo gardee du split."""
    for fichier in sorted((DOSSIER / split).glob("*/GT-*.csv")):
        for ligne in csv.DictReader(open(str(fichier)), delimiter=";"):
            classe = classe_belge(int(ligne["ClassId"]))
            if classe is None:
                continue
            roi = [int(ligne[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2")]
            yield fichier.parent / ligne["Filename"], roi, classe


def traite(tache):
    chemin, roi, classe = tache
    scene, boite = mise_en_scene(cv2.imread(str(chemin)), roi)
    proches = [z for z in zones(scene) if recouvrement(z[:4], boite) > 0.4]
    if classe == "AUTRE":
        gardees = proches[:1]
        return classe, bool(gardees), [decoupe(scene, z) for z in gardees], ["AUTRE"] * len(gardees)
    bonnes = [z for z in proches if coherent(z, ZONE_ATTENDUE[classe])]
    if not bonnes:
        return classe, False, [], []
    return classe, True, [decoupe(scene, bonnes[0])], [classe]


def prepare(split):
    taches = list(photos(split))
    t0 = time.time()
    with Pool(8) as pool:
        resultats = pool.map(traite, taches, chunksize=32)
    x, y = [], []
    bilan = defaultdict(Counter)
    for classe, trouvee, decoupes, classes in resultats:
        bilan[classe]["trouvee" if trouvee else "ratee"] += 1
        x += decoupes
        y += [CLASSES.index(c) for c in classes]
    sortie = DOSSIER / "cache_{}_{}.npz".format(SORTIE, split)
    np.savez_compressed(sortie, x=np.stack(x), y=np.array(y, np.int16))
    print("{} : {} photos, {} decoupes en {:.0f} s -> {}".format(split, len(taches), len(x),
                                                                 time.time() - t0, sortie.name))
    for c in CLASSES:
        n = sum(bilan[c].values())
        if n:
            print("  {:26}{:6d}  detectees {:5.1f} %".format(c, n, 100.0 * bilan[c]["trouvee"] / n))


if __name__ == "__main__":
    for split in ("Training", "Testing"):
        prepare(split)
