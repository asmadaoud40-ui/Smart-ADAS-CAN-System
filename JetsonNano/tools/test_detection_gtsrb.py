"""Mesures sur les vraies photos du test officiel GTSRB (12 630 photos) ou sur les
photos francaises Panoramax de validation (13 884 photos, --jeu fr).

    python tools/test_detection_gtsrb.py                     # detection seule
    python tools/test_detection_gtsrb.py --exemples diag     # + photos ratees avec masque
    python tools/test_detection_gtsrb.py --lecture           # detection + reseau
    python tools/test_detection_gtsrb.py --lecture --modeles # detection + modeles
    python tools/test_detection_gtsrb.py --lecture --jeu fr --reseau models/autre.onnx

Chaque photo est agrandie (panneau d'environ 100 px) et entouree de bord prolonge,
pour ressembler a une scene. Puis :

Detection seule (image_processing/detection.py), par classe du projet :
    trouvee      une zone recouvre le panneau, avec la bonne couleur et la bonne forme
                 (ou une zone de Hough de la bonne couleur)
    forme_fausse une zone recouvre le panneau, mais couleur ou forme ne correspond pas
    pas_couleur  moins de 5 % du panneau dans le masque de sa couleur (rouge, bleu)
    non_trouvee  autre cas (forme refusee, anneau colle a un autre objet, cercle clair
                 non vu par Hough...)

Lecture (--lecture) : bonnes lectures, refus, confusions par classe, et fausses
alertes sur les photos des panneaux hors projet (classe AUTRE).
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from image_processing.detection import hsv_egalise, masque, recouvrement, zones
from road_sign_recognition.classes import CLASSES, ZONE_ATTENDUE, classe_gtsrb, classe_panoramax
from road_sign_recognition.classifier import coherent

DOSSIER = ROOT / "dataset" / "gtsrb" / "gtsrb"
DOSSIER_FR = ROOT / "dataset" / "panoramax_fr" / "val"
CAUSES = ["trouvee", "forme_fausse", "pas_couleur", "non_trouvee"]


def photos_fr(par_classe=0):
    """Photos francaises : (scene, boite de la photo, classe). La photo Panoramax est
    cadree large : la boite est celle de la photo entiere, une zone la recouvre donc
    moins ; la detection compte une zone dont le centre est proche du centre."""
    sys.path.insert(0, str(ROOT / "tools"))
    from preparer_panoramax import mise_en_scene
    compte = Counter()
    for f in sorted(DOSSIER_FR.glob("*/*.jpg")):
        classe = classe_panoramax(f.parent.name)
        if par_classe and compte[classe] >= par_classe:
            continue
        compte[classe] += 1
        scene, photo = mise_en_scene(cv2.imread(str(f)))
        yield scene, photo, classe


def photos(par_classe=0, jeu="gtsrb"):
    """(image, boite du panneau, classe du projet) pour chaque photo du test."""
    if jeu == "fr":
        for p in photos_fr(par_classe):
            yield p
        return
    images = DOSSIER / "GTSRB" / "Final_Test" / "Images"
    compte = Counter()
    for ligne in csv.DictReader(open(str(DOSSIER / "GT-final_test.csv")), delimiter=";"):
        classe = classe_gtsrb(int(ligne["ClassId"]))
        if par_classe and compte[classe] >= par_classe:
            continue
        compte[classe] += 1
        img = cv2.imread(str(images / ligne["Filename"]))
        roi = [int(ligne[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2")]
        scene, boite = mise_en_scene(img, roi)
        yield scene, boite, classe


def mise_en_scene(img, roi, cote=100):
    """Agrandit pour que le panneau fasse ~cote px et l'entoure de bord prolonge."""
    x1, y1, x2, y2 = roi
    k = cote / float(max(x2 - x1, y2 - y1))
    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    m = 60
    img = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_REPLICATE)
    boite = (int(x1 * k) + m, int(y1 * k) + m, int((x2 - x1) * k), int((y2 - y1) * k))
    return img, boite


def verdict(scene, boite, classe):
    couleur, forme = ZONE_ATTENDUE[classe]
    proches = [z for z in zones(scene) if recouvrement(z[:4], boite) > 0.4]
    if any(coherent(z, (couleur, forme)) for z in proches):
        return "trouvee"
    if proches:
        return "forme_fausse"
    if couleur != "clair":
        x, y, w, h = boite
        if (masque(hsv_egalise(scene), couleur)[y:y + h, x:x + w] > 0).mean() < 0.05:
            return "pas_couleur"
    return "non_trouvee"


def tableau(bilan, colonnes, ordre):
    print("{:24}{:>7}".format("classe", "photos") + "".join("{:>14}".format(c) for c in colonnes))
    total = Counter()
    for classe in ordre:
        b = bilan[classe]
        n = sum(b.values())
        if not n:
            continue
        total.update(b)
        print("{:24}{:7d}".format(classe, n) +
              "".join("{:13.1f}%".format(100.0 * b[c] / n) for c in colonnes))
    n = sum(total.values())
    print("{:24}{:7d}".format("TOTAL", n) +
          "".join("{:13.1f}%".format(100.0 * total[c] / n) for c in colonnes))


def detection(args):
    bilan = defaultdict(Counter)
    if args.exemples:
        Path(args.exemples).mkdir(parents=True, exist_ok=True)
    for scene, boite, classe in photos(args.max):
        if classe == "AUTRE":
            continue
        v = verdict(scene, boite, classe)
        bilan[classe][v] += 1
        if args.exemples and v != "trouvee" and bilan[classe][v] <= 5:
            couleur = ZONE_ATTENDUE[classe][0]
            m = masque(hsv_egalise(scene), couleur if couleur != "clair" else "rouge")
            vue = np.hstack([scene, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)])
            cv2.imwrite(str(Path(args.exemples) / "{}_{}_{}.png".format(
                classe, v, sum(bilan[classe].values()))), vue)
    tableau(bilan, CAUSES, CLASSES)


def lecture(args):
    from road_sign_recognition.classifier import Classifier, recognize
    if args.modeles:
        classifieur = Classifier(ROOT / "dataset" / "templates")
    else:
        from road_sign_recognition.cnn_classifier import CnnClassifier
        classifieur = CnnClassifier(args.reseau) if args.reseau else CnnClassifier()
    bilan = defaultdict(Counter)
    confusions = Counter()
    for scene, _, classe in photos(args.max, args.jeu):
        lu = recognize(scene, classifieur)[0]
        if classe == "AUTRE":
            bilan[classe]["fausse_alerte" if lu != "UNKNOWN" else "refusee"] += 1
        elif lu == classe:
            bilan[classe]["lue"] += 1
        elif lu == "UNKNOWN":
            bilan[classe]["refusee"] += 1
        else:
            bilan[classe]["confondue"] += 1
            confusions[(classe, lu)] += 1
    tableau(bilan, ["lue", "refusee", "confondue"], [c for c in CLASSES if c != "AUTRE"])
    a = bilan["AUTRE"]
    print("Panneaux hors projet : {} photos, fausses alertes {:.2f} %".format(
        sum(a.values()), 100.0 * a["fausse_alerte"] / max(1, sum(a.values()))))
    if confusions:
        print("Confusions les plus frequentes :", ", ".join(
            "{} lu {} ({})".format(v, l, n) for (v, l), n in confusions.most_common(8)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max", type=int, default=0, help="photos par classe (0 = toutes)")
    p.add_argument("--exemples", help="dossier ou enregistrer les photos ratees")
    p.add_argument("--lecture", action="store_true", help="mesurer detection + lecture")
    p.add_argument("--modeles", action="store_true", help="avec --lecture : methode par modeles")
    p.add_argument("--jeu", choices=["gtsrb", "fr"], default="gtsrb",
                   help="photos allemandes GTSRB ou francaises Panoramax")
    p.add_argument("--reseau", help="fichier ONNX a mesurer (par defaut models/panneaux_cnn.onnx)")
    args = p.parse_args()
    if args.jeu == "fr" and not args.lecture:
        p.error("--jeu fr : seulement avec --lecture (tools/preparer_panoramax.py mesure la detection)")
    lecture(args) if args.lecture else detection(args)


if __name__ == "__main__":
    main()
