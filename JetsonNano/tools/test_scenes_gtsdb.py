"""Mesure de la chaine complete sur de vraies scenes de rue : GTSDB, 900 images 1360 x 800
ou chaque panneau est repere (https://benchmark.ini.rub.de/gtsdb_dataset.html).

    python tools/test_scenes_gtsdb.py
    python tools/test_scenes_gtsdb.py --debut 600          # 300 scenes de test seulement
    python tools/test_scenes_gtsdb.py --reseau models/essai3_petit_fr/panneaux_cnn.onnx

Chaque image est ramenee a 640 px de large, la taille de la camera du programme.
Toutes les zones de la detection sont lues par le reseau, avec le controle couleur/forme :
    panneau trouve   une zone de la bonne couleur et de la bonne forme le recouvre
    panneau lu       une zone qui le recouvre est lue avec la bonne classe
    fausse alerte    une zone lue comme panneau du projet ne recouvre aucun panneau
                     (fond de rue), ou recouvre un panneau d'une autre classe
Les panneaux de moins de 24 px de haut apres reduction sont comptes a part : la
detection les ignore volontairement (TAILLE_MIN), ils sont trop loin.
"""
import argparse
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from image_processing.detection import TAILLE_MIN, recouvrement, zones
from road_sign_recognition.classes import CLASSES, ZONE_ATTENDUE, classe_gtsrb
from road_sign_recognition.classifier import coherent
from road_sign_recognition.cnn_classifier import CnnClassifier

DOSSIER = ROOT / "dataset" / "gtsdb" / "FullIJCNN2013"
LARGEUR = 640


def verite():
    """{image: [(x, y, w, h, classe du projet)]} a la taille 640 px."""
    panneaux = defaultdict(list)
    k = LARGEUR / 1360.0
    for ligne in open(str(DOSSIER / "gt.txt")):
        nom, x1, y1, x2, y2, num = ligne.strip().split(";")
        x1, y1, x2, y2 = (int(round(int(v) * k)) for v in (x1, y1, x2, y2))
        panneaux[nom].append((x1, y1, x2 - x1, y2 - y1, classe_gtsrb(int(num))))
    return panneaux


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reseau", help="fichier ONNX (par defaut models/panneaux_cnn.onnx)")
    p.add_argument("--max", type=int, default=0, help="nombre d'images (0 = toutes)")
    p.add_argument("--debut", type=int, default=0,
                   help="premiere scene ; 600 = les 300 scenes de test, jamais vues par le "
                        "reseau (tools/preparer_gtsdb_cnn.py n'apprend que 0 a 599)")
    args = p.parse_args()
    reseau = CnnClassifier(args.reseau) if args.reseau else CnnClassifier()
    panneaux = verite()
    images = sorted(DOSSIER.glob("*.ppm"))[args.debut:][:args.max or None]

    bilan = defaultdict(Counter)       # par taille : proche / loin
    fausses = Counter()
    duree = 0.0
    for chemin in images:
        img = cv2.imread(str(chemin))
        frame = cv2.resize(img, (LARGEUR, int(img.shape[0] * LARGEUR / img.shape[1])),
                           interpolation=cv2.INTER_AREA)
        t = time.time()
        lues = []
        toutes = zones(frame)
        for z in toutes:
            label, _ = reseau.predict(frame[z.y:z.y + z.h, z.x:z.x + z.w])
            if label != "UNKNOWN" and coherent(z, ZONE_ATTENDUE[label]):
                lues.append((z, label))
        duree += time.time() - t
        vrais = panneaux.get(chemin.name, [])
        for x, y, w, h, classe in vrais:
            if classe == "AUTRE":
                continue
            taille = "proche" if h >= TAILLE_MIN else "loin"
            boite = (x, y, w, h)
            bilan[taille]["panneaux"] += 1
            if any(recouvrement(z[:4], boite) > 0.4 and coherent(z, ZONE_ATTENDUE[classe])
                   for z in toutes):
                bilan[taille]["trouves"] += 1
            if any(recouvrement(z[:4], boite) > 0.4 and lab == classe for z, lab in lues):
                bilan[taille]["lus"] += 1
        for z, label in lues:
            dessous = [v for v in vrais if recouvrement(z[:4], v[:4]) > 0.4]
            if not dessous:
                fausses["sur le fond"] += 1
            elif all(v[4] != label for v in dessous):
                fausses["autre panneau"] += 1

    print("{} scenes, {:.1f} ms par image (detection + reseau)".format(len(images), 1000 * duree / len(images)))
    for taille in ("proche", "loin"):
        b = bilan[taille]
        if b["panneaux"]:
            print("Panneaux du projet {:6} : {:4d}   trouves {:5.1f} %   lus {:5.1f} %".format(
                taille, b["panneaux"], 100.0 * b["trouves"] / b["panneaux"], 100.0 * b["lus"] / b["panneaux"]))
    print("Fausses alertes : {} sur le fond de rue, {} sur un panneau d'une autre classe "
          "({:.3f} par image)".format(fausses["sur le fond"], fausses["autre panneau"],
                                     sum(fausses.values()) / float(len(images))))


if __name__ == "__main__":
    main()
