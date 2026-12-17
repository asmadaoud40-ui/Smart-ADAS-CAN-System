"""Banc d'essai de la reconnaissance sur des scenes synthetiques perturbees.

Chaque scene contient un panneau dessine avec une police, une couleur, une taille,
une rotation et un eclairage tires au hasard, sur un fond lui aussi aleatoire.
Les panneaux du banc ne sont PAS les modeles du dossier dataset/templates :
la police et les proportions changent, comme pour un vrai panneau imprime.

Usage :
    python tools/evaluate.py                       # code de ce dossier
    python tools/evaluate.py --root ../autre/JetsonNano --n 150

Les resultats restent indicatifs : des images de synthese ne remplacent pas
une campagne avec la camera du prototype et des panneaux imprimes.
"""
import argparse
import importlib
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
POLICES = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX]

# Polices TrueType si Pillow est installe (sinon repli sur les polices OpenCV).
# Bahnschrift (Windows) est derivee de la DIN 1451, la police des panneaux routiers.
try:
    from PIL import Image, ImageDraw, ImageFont
    _CANDIDATES = ["C:/Windows/Fonts/bahnschrift.ttf", "C:/Windows/Fonts/arial.ttf",
                   "C:/Windows/Fonts/arialbd.ttf",
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    POLICES_TTF = [p for p in _CANDIDATES if Path(p).exists()]
except ImportError:
    POLICES_TTF = []


def dessiner_panneau(label, rng):
    """Panneau 200x200 sur fond transparent (canal alpha)."""
    taille = 200
    img = np.zeros((taille, taille, 4), np.uint8)
    rouge = (int(rng.randint(20, 70)), int(rng.randint(20, 70)), int(rng.randint(160, 235)), 255)
    blanc = (int(rng.randint(225, 256)),) * 3 + (255,)
    c, r = taille // 2, taille // 2 - 2
    police = POLICES[rng.randint(len(POLICES))]

    if label == "STOP":
        angles = np.deg2rad(np.arange(8) * 45 + 22.5)
        pts = np.stack([c + r * np.cos(angles), c + r * np.sin(angles)], 1).astype(np.int32)
        cv2.fillPoly(img, [pts], rouge)
        bord = np.round((pts - c) * 0.9 + c).astype(np.int32)
        cv2.polylines(img, [bord], True, blanc, 3)
        texte, couleur, echelle, epais = "STOP", blanc, 1.5, int(rng.randint(4, 7))
    elif label == "INTERDIT":
        cv2.circle(img, (c, c), r, rouge, -1)
        cv2.rectangle(img, (c - int(r * 0.7), c - int(r * 0.17)),
                      (c + int(r * 0.7), c + int(r * 0.17)), blanc, -1)
        return img
    elif label in ("CEDEZ", "DANGER"):
        # triangle a bord rouge ; pointe en bas pour cedez le passage
        haut = label == "DANGER"
        h = int(r * 1.6)
        sommets = [(c, c - h // 2 - 8), (c - r, c + h // 2 - 8), (c + r, c + h // 2 - 8)] if haut else             [(c - r, c - h // 2 + 8), (c + r, c - h // 2 + 8), (c, c + h // 2 + 8)]
        pts = np.array(sommets, np.int32)
        cv2.fillPoly(img, [pts], rouge)
        centre = pts.mean(0)
        cv2.fillPoly(img, [np.round((pts - centre) * 0.68 + centre).astype(np.int32)], blanc)
        if haut:   # point d'exclamation
            cx, cy = int(centre[0]), int(centre[1])
            cv2.rectangle(img, (cx - 5, cy - 22), (cx + 5, cy + 8), (20, 20, 20, 255), -1)
            cv2.circle(img, (cx, cy + 20), 6, (20, 20, 20, 255), -1)
        return img
    elif label == "OBLIG_TOUT_DROIT":
        bleu = (int(rng.randint(150, 220)), int(rng.randint(60, 110)), int(rng.randint(10, 50)), 255)
        cv2.circle(img, (c, c), r, bleu, -1)
        cv2.rectangle(img, (c - 9, c - 20), (c + 9, c + 55), blanc, -1)
        cv2.fillPoly(img, [np.array([(c, c - 60), (c - 35, c - 15), (c + 35, c - 15)], np.int32)], blanc)
        return img
    elif label == "FIN":
        # disque blanc, liseré gris, bandes diagonales noires (fin de toutes les interdictions)
        cv2.circle(img, (c, c), r, (150, 150, 150, 255), -1)
        cv2.circle(img, (c, c), r - 5, blanc, -1)
        bandes = np.zeros(img.shape[:2], np.uint8)
        for d in range(-60, 61, 24):
            cv2.line(bandes, (c - 90 + d, c + 90 + d), (c + 90 + d, c - 90 + d), 255, 7)
        disque = np.zeros(img.shape[:2], np.uint8)
        cv2.circle(disque, (c, c), r - 10, 255, -1)
        img[(bandes > 0) & (disque > 0)] = (30, 30, 30, 255)
        return img
    elif label == "BLOC":
        cv2.rectangle(img, (20, 60), (180, 140), rouge, -1)
        return img
    else:
        cv2.circle(img, (c, c), r, rouge, -1)
        cv2.circle(img, (c, c), int(r * rng.uniform(0.76, 0.84)), blanc, -1)
        texte, couleur, echelle, epais = label, (20, 20, 20, 255), 2.6, int(rng.randint(6, 10))

    if POLICES_TTF:
        return ecrire_ttf(img, texte, couleur, r, rng)
    (w, h), _ = cv2.getTextSize(texte, police, echelle, epais)
    echelle *= min(1.0, (r * 1.35) / w)
    (w, h), _ = cv2.getTextSize(texte, police, echelle, epais)
    cv2.putText(img, texte, (c - w // 2, c + h // 2), police, echelle, couleur, epais, cv2.LINE_AA)
    return img


def ecrire_ttf(img, texte, couleur, r, rng):
    """Texte avec une vraie police (Bahnschrift est derivee de la DIN des panneaux)."""
    chemin = POLICES_TTF[rng.randint(len(POLICES_TTF))]
    largeur_visee = r * (rng.uniform(1.0, 1.2) if texte == "STOP" else rng.uniform(0.95, 1.2))
    police = ImageFont.truetype(chemin, 100)
    x0, y0, x1, y1 = police.getbbox(texte)
    police = ImageFont.truetype(chemin, max(8, int(100 * largeur_visee / (x1 - x0))))
    x0, y0, x1, y1 = police.getbbox(texte)
    calque = Image.fromarray(img, "RGBA")
    dessin = ImageDraw.Draw(calque)
    c = img.shape[0] // 2
    rgba = (couleur[2], couleur[1], couleur[0], 255)        # BGR -> RGB
    dessin.text((c - (x0 + x1) / 2, c - (y0 + y1) / 2), texte, font=police, fill=rgba)
    return np.array(calque)


def fond(rng, largeur=320, hauteur=240):
    choix = rng.randint(3)
    if choix == 0:
        x = np.linspace(rng.randint(40, 200), rng.randint(40, 200), largeur)
        img = np.tile(x, (hauteur, 1))[..., None].repeat(3, 2)
    elif choix == 1:
        img = rng.normal(rng.randint(80, 180), 25, (hauteur, largeur, 3))
        img = cv2.GaussianBlur(img, (0, 0), 3)
    else:
        img = np.full((hauteur, largeur, 3), rng.randint(60, 200), np.float64)
        for _ in range(6):   # taches de couleur, dont des tons chauds trompeurs
            x, y = rng.randint(0, largeur - 40), rng.randint(0, hauteur - 40)
            teinte = rng.randint(0, 256, 3)
            img[y:y + rng.randint(15, 60), x:x + rng.randint(15, 60)] = teinte
    return np.clip(img, 0, 255).astype(np.uint8)


def scene(label, rng, cote_impose=None, rng_bruit=None):
    """Une image de test. cote_impose et rng_bruit servent aux sequences :
    meme panneau et meme eclairage, seule la taille et le bruit changent."""
    rng_bruit = rng_bruit or rng
    img = fond(rng)
    if label != "VIDE":
        panneau = dessiner_panneau(label, rng)
        cote = int(rng.randint(55, 150))
        if cote_impose:
            cote = cote_impose
        angle = rng.uniform(-10, 10)
        m = cv2.getRotationMatrix2D((100, 100), angle, cote / 200)
        m[:, 2] += (cote / 2 - 100, cote / 2 - 100)
        # legere perspective : on compresse un cote
        petit = cv2.warpAffine(panneau, m, (cote, cote))
        ecrase = rng.uniform(0.85, 1.0)
        petit = cv2.resize(petit, (max(1, int(cote * ecrase)), cote))
        h, w = petit.shape[:2]
        x, y = rng.randint(0, img.shape[1] - w), rng.randint(0, img.shape[0] - h)
        alpha = petit[..., 3:4] / 255.0
        zone = img[y:y + h, x:x + w].astype(np.float64)
        img[y:y + h, x:x + w] = (alpha * petit[..., :3] + (1 - alpha) * zone).astype(np.uint8)

    # eclairage, flou, bruit, compression
    img = img.astype(np.float64) * rng.uniform(0.45, 1.3) + rng.uniform(-20, 20)
    img = np.clip(img, 0, 255).astype(np.uint8)
    sigma = rng.uniform(0, 1.4)
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    img = np.clip(img + rng_bruit.normal(0, rng.uniform(0, 8), img.shape), 0, 255).astype(np.uint8)
    ok, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.randint(45, 92))])
    return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)


def charger(root, cnn=False):
    sys.path.insert(0, str(root))
    for nom in list(sys.modules):
        if nom.split(".")[0] in ("image_processing", "road_sign_recognition"):
            del sys.modules[nom]
    detection = importlib.import_module("image_processing.red_detection")
    classifieur = importlib.import_module("road_sign_recognition.classifier")
    if cnn:
        modele = importlib.import_module("road_sign_recognition.cnn_classifier").CnnClassifier()
    else:
        modele = classifieur.Classifier(root / "dataset" / "templates")
    if (root / "image_processing" / "detection.py").exists():   # toutes les familles
        return lambda img: classifieur.recognize(img, modele)
    if hasattr(classifieur, "recognize"):
        return lambda img: classifieur.recognize(img, modele, detection.candidates)

    def ancien(img):      # logique du main.py d'origine : seule la plus grande zone
        _, boites = detection.candidates(img)
        if not boites:
            return "UNKNOWN", 0.0, None
        x, y, w, h = boites[0]
        label, score = modele.predict(img[y:y + h, x:x + w])
        return label, score, boites[0]
    return ancien


def sequences(reconnaitre, positives, n, seed):
    """Panneau qui s'approche : 10 images de 50 a 140 px, puis vote 3 sur 5.

    Le panneau, le fond et l'eclairage restent les memes pendant une sequence
    (comme dans la realite) ; seuls la taille et le bruit du capteur changent.
    """
    try:
        from road_sign_recognition.vote import Vote
        regle = "vote 3 sur 5"
    except ImportError:          # version d'origine : 3 images identiques de suite
        regle = "3 images consecutives"

        class Vote(object):
            def __init__(self, *_):
                self.precedent, self.compte = None, 0

            def ajoute(self, label, score):
                self.compte = self.compte + 1 if label == self.precedent else 1
                self.precedent = label
                ok = label != "UNKNOWN" and self.compte >= 3
                return (label, score) if ok else ("NONE", 0.0)
    print()
    print("Sequences de 10 images ({})".format(regle))
    print("classe      validees  fausses  images avant validation")
    for label in positives:
        ok = faux = 0
        delais = []
        for k in range(n):
            vote = Vote(5, 3)
            bruit = np.random.RandomState(seed * 1000 + k)
            valide_une_fois = None
            for i, cote in enumerate(np.linspace(50, 140, 10).astype(int)):
                rng = np.random.RandomState(seed * 7919 + k)     # meme scene a chaque image
                predit, score = reconnaitre(scene(label, rng, int(cote), bruit))[:2]
                v, _ = vote.ajoute(predit, score)
                if v != "NONE" and valide_une_fois is None:
                    valide_une_fois = v
                    delais.append(i + 1)
                if v not in ("NONE", label):
                    faux += 1
                    break
            ok += valide_une_fois == label
        moyenne = sum(delais) / len(delais) if delais else float("nan")
        print("{:10} {:6.1f} % {:7d}   {:.1f}".format(label, 100 * ok / n, faux, moyenne))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(HERE))
    p.add_argument("--n", type=int, default=120, help="scenes par classe")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--classes", default="STOP,30,50,70")
    p.add_argument("--sequences", type=int, default=0, help="nombre de sequences par classe")
    p.add_argument("--cnn", action="store_true", help="evaluer le reseau models/panneaux_cnn.onnx")
    args = p.parse_args()

    reconnaitre = charger(Path(args.root).resolve(), args.cnn)
    t0 = time.perf_counter()
    positives = args.classes.split(",")
    negatives = [n for n in ["INTERDIT", "BLOC", "VIDE"] if n not in positives]
    rng = np.random.RandomState(args.seed)
    confusion = defaultdict(Counter)

    for label in positives + negatives:
        for _ in range(args.n):
            predit = reconnaitre(scene(label, rng))[0]
            confusion[label][predit] += 1

    print("classe      bonnes   manquees  fausses   detail")
    total_ok = total = mauvaise_vitesse = 0
    for label in positives:
        c = confusion[label]
        ok, manque = c[label], c["UNKNOWN"]
        faux = args.n - ok - manque
        total_ok += ok
        total += args.n
        mauvaise_vitesse += sum(v for k, v in c.items() if k not in (label, "UNKNOWN"))
        print("{:10} {:6.1f} % {:7.1f} % {:7.1f} %   {}".format(
            label, 100 * ok / args.n, 100 * manque / args.n, 100 * faux / args.n, dict(c)))
    fausses_alertes = 0
    for label in negatives:
        c = confusion[label]
        # le reseau connait le sens interdit : le lire n'est pas une fausse alerte
        fa = args.n - c["UNKNOWN"] - c[label]
        fausses_alertes += fa
        print("{:10} fausses alertes {:5.1f} %   {}".format(label, 100 * fa / args.n, dict(c)))
    duree = (time.perf_counter() - t0) / ((len(positives) + len(negatives)) * args.n)
    print("-" * 60)
    print("Reconnaissance correcte (une image) : {:.1f} %".format(100 * total_ok / total))
    print("Panneau confondu avec un autre      : {}".format(mauvaise_vitesse))
    print("Fausses alertes sur scenes negatives: {:.1f} %".format(
        100 * fausses_alertes / (len(negatives) * args.n)))
    print("Temps moyen par scene (dessin compris): {:.1f} ms".format(1000 * duree))
    if args.sequences:
        sequences(reconnaitre, positives, args.sequences, args.seed)


if __name__ == "__main__":
    main()
