"""Decoupes des scenes de rue GTSDB pour l'entrainement du reseau.

    python tools/preparer_gtsdb_cnn.py

Jeu : https://benchmark.ini.rub.de/gtsdb_dataset.html, dans dataset/gtsdb/FullIJCNN2013
(900 scenes 1360 x 800, chaque panneau repere dans gt.txt).

Seules les scenes 00000 a 00599 servent : les scenes 00600 a 00899 restent le test
(tools/test_scenes_gtsdb.py --debut 600), jamais vues par le reseau.

Chaque scene est ramenee a 640 px de large, comme la camera, puis passe par NOTRE
detection (image_processing/detection.py) :
    zone qui recouvre un vrai panneau  exemple de la classe de ce panneau (cadrage exact
                                       du programme) ;
    zone sur le fond de rue            exemple AUTRE : ce sont les fausses alertes que la
                                       detection propose vraiment (feux arriere, enseignes,
                                       vetements...), les plus utiles a apprendre.
Sortie : dataset/gtsdb/cache_56_gtsdb.npz (decoupes 56 x 56 RVB, classes, numero de scene).
"""
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from image_processing.detection import recouvrement, zones
from road_sign_recognition.classes import CLASSES
from preparer_panoramax import SORTIE, decoupe
from test_scenes_gtsdb import DOSSIER, LARGEUR, verite

DERNIERE_SCENE = 600    # scenes 0 a 599 : entrainement ; 600 a 899 : test
MAX_FOND = 3            # decoupes du fond gardees par scene


def main():
    t0 = time.time()
    panneaux = verite()
    x, y, scene_no = [], [], []
    compte = Counter()
    for numero in range(DERNIERE_SCENE):
        nom = "{:05d}.ppm".format(numero)
        img = cv2.imread(str(DOSSIER / nom))
        if img is None:
            continue
        frame = cv2.resize(img, (LARGEUR, int(img.shape[0] * LARGEUR / img.shape[1])),
                           interpolation=cv2.INTER_AREA)
        vrais = panneaux.get(nom, [])
        fond = 0
        for z in zones(frame):
            dessous = [v for v in vrais if recouvrement(z[:4], v[:4]) > 0.4]
            if dessous:
                classe = dessous[0][4]
            elif not any(recouvrement(z[:4], v[:4]) > 0.1 for v in vrais) and fond < MAX_FOND:
                classe, fond = "AUTRE", fond + 1   # vrai fond, pas un morceau de panneau
            else:
                continue
            x.append(decoupe(frame, z))
            y.append(CLASSES.index(classe))
            scene_no.append(numero)
            compte["fond" if not dessous else classe] += 1
    sortie = DOSSIER.parent / "cache_{}_gtsdb.npz".format(SORTIE)
    np.savez_compressed(sortie, x=np.stack(x), y=np.array(y, np.int16), scene=np.array(scene_no, np.int32))
    print("{} decoupes de {} scenes en {:.0f} s -> {}".format(len(x), DERNIERE_SCENE, time.time() - t0, sortie))
    print("  panneaux :", dict(sorted((k, v) for k, v in compte.items() if k != "fond")))
    print("  fond de rue (AUTRE) :", compte["fond"])


if __name__ == "__main__":
    main()
