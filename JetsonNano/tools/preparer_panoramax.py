"""Prepare les photos francaises Panoramax pour l'entrainement et la mesure.

    python tools/preparer_panoramax.py            # train et val
    python tools/preparer_panoramax.py --split val

Jeu : https://huggingface.co/datasets/Panoramax/classified_fr_road_signs (licence
etalab-2.0), extrait dans dataset/panoramax_fr/<split>/<code officiel>/*.jpg.

Les photos Panoramax sont cadrees large (poteau, panonceau, panneau decentre). Pour que
le reseau apprenne exactement ce que le programme lui montrera, chaque photo passe par
NOTRE detection (image_processing/detection.py) :
    classe du projet  la plus grande zone de la bonne couleur et de la bonne forme,
                      proche du centre de la photo, devient un exemple de la classe ;
    autre panneau     les zones trouvees pres du centre deviennent des exemples AUTRE :
                      de vrais refus a apprendre (40 km/h, interdit de tourner...).
Sortie : dataset/panoramax_fr/cache_56_<split>.npz (decoupes 56 x 56 RVB, classes,
numero de photo) et le taux de detection par classe sur ces photos.
"""
import argparse
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from image_processing.detection import zones
from road_sign_recognition.classes import CLASSES, ZONE_ATTENDUE, classe_panoramax
from road_sign_recognition.classifier import coherent

DOSSIER = ROOT / "dataset" / "panoramax_fr"
COTE = 110        # plus grand cote de la photo une fois mise en scene, en pixels
BORD = 60         # bord prolonge autour, comme une scene camera
CENTRE = 0.35     # le centre de la zone doit etre a moins de 35 % du centre de la photo
MAX_AUTRE = 2     # decoupes AUTRE gardees par photo
SORTIE = 56


def mise_en_scene(img):
    k = COTE / float(max(img.shape[:2]))
    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    return cv2.copyMakeBorder(img, BORD, BORD, BORD, BORD, cv2.BORDER_REPLICATE), (BORD, BORD, w, h)


def pres_du_centre(z, photo):
    x, y, w, h = photo
    cx, cy = z.x + z.w / 2.0, z.y + z.h / 2.0
    return abs(cx - (x + w / 2.0)) < CENTRE * w and abs(cy - (y + h / 2.0)) < CENTRE * h


def decoupe(scene, z):
    roi = cv2.resize(scene[z.y:z.y + z.h, z.x:z.x + z.w], (SORTIE, SORTIE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)


def traite(tache):
    """Une photo -> (classe, trouvee, [decoupes], [classes des decoupes])."""
    chemin, code = tache
    img = cv2.imread(str(chemin))
    classe = classe_panoramax(code)
    if img is None or min(img.shape[:2]) < 16:
        return classe, False, [], []
    scene, photo = mise_en_scene(img)
    proches = [z for z in zones(scene) if pres_du_centre(z, photo)]
    if classe == "AUTRE":
        gardees = proches[:MAX_AUTRE]
        return classe, bool(gardees), [decoupe(scene, z) for z in gardees], ["AUTRE"] * len(gardees)
    bonnes = [z for z in proches if coherent(z, ZONE_ATTENDUE[classe])]
    if not bonnes:
        return classe, False, [], []
    return classe, True, [decoupe(scene, bonnes[0])], [classe]


def prepare(split, processus):
    taches = [(f, f.parent.name) for f in sorted((DOSSIER / split).glob("*/*.jpg"))]
    if not taches:
        raise SystemExit("Aucune photo dans {} : extraire d'abord {}.zip".format(DOSSIER / split, split))
    t0 = time.time()
    with Pool(processus) as pool:
        resultats = pool.map(traite, taches, chunksize=64)
    x, y, numero = [], [], []
    bilan = defaultdict(Counter)
    for i, (classe, trouvee, decoupes, classes) in enumerate(resultats):
        bilan[classe]["trouvee" if trouvee else "ratee"] += 1
        x += decoupes
        y += [CLASSES.index(c) for c in classes]
        numero += [i] * len(decoupes)
    sortie = DOSSIER / "cache_{}_{}.npz".format(SORTIE, split)
    np.savez_compressed(sortie, x=np.stack(x), y=np.array(y, np.int16), photo=np.array(numero, np.int32),
                        codes=np.array([c for _, c in taches]))
    print("{} : {} photos, {} decoupes en {:.0f} s -> {}".format(
        split, len(taches), len(x), time.time() - t0, sortie.name))
    print("{:26}{:>8}{:>12}".format("classe", "photos", "detectees"))
    for c in CLASSES:
        n = sum(bilan[c].values())
        if n:
            print("{:26}{:8d}{:11.1f}%".format(c, n, 100.0 * bilan[c]["trouvee"] / n))
    projet = [c for c in CLASSES if c != "AUTRE"]
    n = sum(sum(bilan[c].values()) for c in projet)
    print("{:26}{:8d}{:11.1f}%".format("TOTAL (classes du projet)", n,
                                        100.0 * sum(bilan[c]["trouvee"] for c in projet) / max(1, n)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "val"], nargs="*", default=["train", "val"])
    p.add_argument("--processus", type=int, default=8)
    args = p.parse_args()
    for split in args.split:
        prepare(split, args.processus)


if __name__ == "__main__":
    main()
