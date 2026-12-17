"""Images du Guide 19 : une vraie scene de rue suivie a travers chaque etape du traitement.

    python tools/figures_traitement.py

Sortie : Guide/images/19_*.jpg. Chaque image est calculee par les fonctions du
programme (image_processing/detection.py, road_sign_recognition/), pas redessinee :
ce que montre le guide est exactement ce que fait le code.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import image_processing.detection as det
from road_sign_recognition.classes import VITESSES, ZONE_ATTENDUE
from road_sign_recognition.classifier import coherent, recognize
from road_sign_recognition.cnn_classifier import CADRAGE, TAILLE, CnnClassifier
from test_scenes_gtsdb import DOSSIER, LARGEUR, verite

SORTIE = ROOT.parent / "Guide" / "images"
POLICE = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 15)
POLICE_TITRE = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 17) \
    if Path("C:/Windows/Fonts/segoeuib.ttf").exists() else POLICE


def vignette(img, legende, largeur=300):
    """Image (BGR ou gris) mise a la largeur voulue, legende en dessous."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h = int(img.shape[0] * largeur / img.shape[1])
    img = cv2.resize(img, (largeur, h), interpolation=cv2.INTER_NEAREST if h > img.shape[0] else cv2.INTER_AREA)
    lignes = legende.split("\n")
    fond = Image.new("RGB", (largeur, h + 8 + 20 * len(lignes)), "white")
    fond.paste(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), (0, 0))
    d = ImageDraw.Draw(fond)
    for i, ligne in enumerate(lignes):
        d.text((4, h + 4 + 20 * i), ligne, fill=(30, 30, 30), font=POLICE_TITRE if i == 0 else POLICE)
    return fond


def planche(vignettes, nom, colonnes=3):
    larg = max(v.width for v in vignettes)
    lignes = [vignettes[i:i + colonnes] for i in range(0, len(vignettes), colonnes)]
    hauts = [max(v.height for v in l) for l in lignes]
    img = Image.new("RGB", (colonnes * (larg + 12) + 12, sum(hauts) + 12 * (len(lignes) + 1)), "white")
    y = 12
    for l, hl in zip(lignes, hauts):
        for i, v in enumerate(l):
            img.paste(v, (12 + i * (larg + 12), y))
        y += hl + 12
    img.save(str(SORTIE / nom), quality=90)
    print("ecrit", nom)


def choisit_scene(reseau):
    """Premiere scene de test (00600 et plus) avec une limitation proche lue juste."""
    panneaux = verite()
    for numero in range(600, 900):
        nom = "{:05d}.ppm".format(numero)
        vrais = [v for v in panneaux.get(nom, []) if v[4] in VITESSES and v[3] >= 40]
        if not vrais:
            continue
        img = cv2.imread(str(DOSSIER / nom))
        frame = cv2.resize(img, (LARGEUR, int(img.shape[0] * LARGEUR / img.shape[1])), interpolation=cv2.INTER_AREA)
        label, _, boite = recognize(frame, reseau)
        if label == vrais[0][4] and boite and det.recouvrement(boite, vrais[0][:4]) > 0.4:
            return nom, frame, vrais[0]
    raise SystemExit("aucune scene trouvee")


def autour(img, boite, k=2.2):
    """Morceau d'image centre sur la boite, k fois plus grand (pour bien voir)."""
    x, y, w, h = boite
    cx, cy, c = x + w / 2.0, y + h / 2.0, k * max(w, h) / 2.0
    x0, y0 = int(max(0, cx - c)), int(max(0, cy - c))
    return img[y0:int(min(img.shape[0], cy + c)), x0:int(min(img.shape[1], cx + c))], (x0, y0)


def main():
    SORTIE.mkdir(parents=True, exist_ok=True)
    reseau = CnnClassifier()
    nom, frame, vrai = choisit_scene(reseau)
    print("scene :", nom, "panneau :", vrai)
    bx = vrai[:4]

    # 1. image, flou, canaux TSV, CLAHE
    flou = cv2.GaussianBlur(frame, (5, 5), 0)
    hsv = cv2.cvtColor(flou, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v_eq = det.CLAHE.apply(v)
    teinte = cv2.applyColorMap((h.astype(np.float32) * 255 / 179).astype(np.uint8), cv2.COLORMAP_HSV)
    cadre = frame.copy()
    cv2.rectangle(cadre, (bx[0], bx[1]), (bx[0] + bx[2], bx[1] + bx[3]), (0, 255, 255), 2)
    planche([vignette(cadre, "1. Image de la caméra (640 px)\nscène GTSDB {} ; cadre jaune : le panneau".format(nom[:5])),
             vignette(autour(flou, bx)[0], "2. Flou gaussien 5 × 5 (zoom)\nle bruit des pixels est lissé"),
             vignette(teinte, "3. Teinte H (fausses couleurs)\nle rouge est aux deux bouts : 0 et 179"),
             vignette(s, "4. Saturation S\nclair = couleur vive, sombre = gris"),
             vignette(v, "5. Valeur V avant CLAHE\nluminosité"),
             vignette(v_eq, "6. V après CLAHE\nzones sombres éclaircies, carreau par carreau")],
            "19_etape1_couleurs.jpg")

    # 2. masques : fort, faible, croissance, ouverture, fermeture
    hsv_eq = det.hsv_egalise(frame)
    fort = det.plage(hsv_eq, det.PLAGES["rouge"])
    faible = det.plage(hsv_eq, det.PLAGES_FAIBLES["rouge"])
    pousse = det.croissance(fort, faible, det.CROISSANCE)
    ouvert = cv2.morphologyEx(pousse, cv2.MORPH_OPEN, det.NOYAU_OUVERTURE)
    ferme = cv2.morphologyEx(ouvert, cv2.MORPH_CLOSE, det.NOYAU)
    z = lambda m: autour(m, bx)[0]
    planche([vignette(z(fort), "1. Seuils francs (germes)\nH rouge, S ≥ 60, V ≥ 25"),
             vignette(z(faible), "2. Seuils faibles\nS ≥ 35, V ≥ 15 : trop large seul"),
             vignette(z(pousse), "3. Croissance de régions ({} pas)\nfaible ET relié à un germe".format(det.CROISSANCE)),
             vignette(z(ouvert), "4. Ouverture 3 × 3\npoints isolés effacés"),
             vignette(z(ferme), "5. Fermeture 5 × 5\npetits trous de l'anneau bouchés"),
             vignette(z(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)[..., ::-1]), "6. Même morceau de l'image\npour comparer")],
            "19_etape2_masque.jpg")

    # 3. contours, trous, test de forme
    contours, hier = cv2.findContours(ferme, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[-2:]
    morceau, (x0, y0) = autour(frame, bx)
    dessin = morceau.copy()
    texte = []
    for c, lien in zip(contours, hier[0]):
        xc, yc, wc, hc = cv2.boundingRect(c)
        if det.recouvrement((xc, yc, wc, hc), bx) < 0.2:
            continue
        exterieur = lien[3] < 0
        env = cv2.convexHull(c)
        aire = cv2.contourArea(env)
        (cx, cy), r = cv2.minEnclosingCircle(env)
        cv2.drawContours(dessin, [c - (x0, y0)], -1, (0, 200, 0) if exterieur else (255, 120, 0), 1)
        cv2.circle(dessin, (int(cx - x0), int(cy - y0)), int(r), (0, 220, 255), 1)
        texte.append("{} : remplissage {:.2f} -> {}".format(
            "extérieur" if exterieur else "trou", aire / (np.pi * r * r), det.forme(c)))
    planche([vignette(dessin, "Contours (zoom)\nvert : extérieur ; bleu : trou ; jaune : cercle englobant", 420),
             vignette(np.full((60, 420, 3), 255, np.uint8), "Test de forme\n" + "\n".join(texte[:4]), 420)],
            "19_etape3_formes.jpg", colonnes=2)

    # 4. zones candidates et lecture
    toutes = det.zones(frame)
    vue = frame.copy()
    for i, zz in enumerate(toutes):
        couleur = {"rouge": (0, 0, 255), "bleu": (255, 0, 0), "clair": (200, 200, 200)}[zz.couleur]
        cv2.rectangle(vue, (zz.x, zz.y), (zz.x + zz.w, zz.y + zz.h), couleur, 2)
        cv2.putText(vue, str(i + 1), (zz.x, max(12, zz.y - 4)), 0, 0.5, couleur, 2)
    lignes = []
    for i, zz in enumerate(toutes):
        roi = frame[zz.y:zz.y + zz.h, zz.x:zz.x + zz.w]
        p = reseau.probabilites(roi)
        k = int(p.argmax())
        label = reseau.labels[k]
        ok = label != "AUTRE" and p[k] >= reseau.seuil and coherent(zz, ZONE_ATTENDUE.get(label, ("?", "?")))
        lignes.append("zone {} {} {} : {} {:.2f} -> {}".format(
            i + 1, zz.couleur, zz.forme, label, p[k], "acceptee" if ok else "refusee"))
    planche([vignette(vue, "Zones candidates (numéro = ordre d'essai)\nrouge / bleu / gris : couleur de la zone", 640)],
            "19_etape4_zones.jpg", colonnes=1)

    roi = frame[bx[1]:bx[1] + bx[3], bx[0]:bx[0] + bx[2]]
    zz = [t for t in toutes if det.recouvrement(t[:4], bx) > 0.4][0]
    roi = frame[zz.y:zz.y + zz.h, zz.x:zz.x + zz.w]
    hh, ww = roi.shape[:2]
    dy, dx = int(hh * (1 - CADRAGE) / 2), int(ww * (1 - CADRAGE) / 2)
    entree = cv2.resize(roi[dy:hh - dy, dx:ww - dx], (TAILLE, TAILLE), interpolation=cv2.INTER_AREA)
    p = reseau.probabilites(roi)
    ordre = np.argsort(p)[::-1][:5]
    barres = np.full((40 * 5 + 10, 420, 3), 255, np.uint8)
    for i, k in enumerate(ordre):
        y = 10 + 40 * i
        cv2.rectangle(barres, (110, y), (110 + int(290 * p[k]), y + 26), (60, 140, 60) if i == 0 else (170, 170, 170), -1)
        cv2.putText(barres, reseau.labels[k], (4, y + 19), 0, 0.55, (30, 30, 30), 1)
        cv2.putText(barres, "{:.3f}".format(p[k]), (330, y + 19), 0, 0.5, (30, 30, 30), 1)
    planche([vignette(roi, "1. Zone découpée\n{} × {} pixels".format(ww, hh), 260),
             vignette(entree, "2. Entrée du réseau\npartie centrale, {} × {}".format(TAILLE, TAILLE), 260),
             vignette(barres, "3. Sortie : softmax, 5 meilleures\nacceptée si ≥ {:.2f} et cohérente".format(reseau.seuil), 420)],
            "19_etape5_lecture.jpg")
    print("\n".join(lignes))
    exemples_cours()


def _regle(croissance, ouvertures):
    det.CROISSANCE, det.OUVERTURES = croissance, ouvertures


def exemples_cours(n=3):
    """Vraies photos GTSRB trouvees grace a la croissance de regions, puis grace a la
    granulometrie : masques avant / apres, calcules par le programme."""
    import test_detection_gtsrb as t
    regle = (det.CROISSANCE, det.OUVERTURES)
    croissance, granulo = [], []
    for scene, boite, classe in t.photos(40):
        if classe == "AUTRE" or ZONE_ATTENDUE[classe][0] != "rouge":
            continue
        _regle(0, ())
        sans = t.verdict(scene, boite, classe)
        _regle(regle[0], ())
        avec_c = t.verdict(scene, boite, classe)
        _regle(*regle)
        avec_tout = t.verdict(scene, boite, classe)
        if len(croissance) < n and sans != "trouvee" and avec_c == "trouvee":
            croissance.append((scene, boite, classe))
        elif len(granulo) < n and avec_c != "trouvee" and avec_tout == "trouvee":
            granulo.append((scene, boite, classe))
        if len(croissance) >= n and len(granulo) >= n:
            break
    _regle(*regle)
    hsv_eq = None
    vignettes = []
    for scene, boite, classe in croissance:
        hsv_eq = det.hsv_egalise(scene)
        fort = det.plage(hsv_eq, det.PLAGES["rouge"])
        faible = det.plage(hsv_eq, det.PLAGES_FAIBLES["rouge"])
        nettoie = lambda m: cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, det.NOYAU_OUVERTURE),
                                             cv2.MORPH_CLOSE, det.NOYAU)
        vignettes += [vignette(scene, "Photo ({})".format(classe), 260),
                      vignette(nettoie(fort), "Seuils francs seuls" + "\n" + "bord rouge en morceaux : refusé", 260),
                      vignette(nettoie(det.croissance(fort, faible, det.CROISSANCE)),
                               "Avec croissance de régions" + "\n" + "bord refermé : trouvé", 260)]
    planche(vignettes, "19_cours_croissance.jpg")
    vignettes = []
    for scene, boite, classe in granulo:
        m = det.masque(det.hsv_egalise(scene), "rouge")
        contours = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        c = max(contours, key=lambda c: det.recouvrement(cv2.boundingRect(c), boite) * cv2.contourArea(c))
        x, y, w, h = cv2.boundingRect(c)
        pleine = np.zeros(m.shape, np.uint8)
        cv2.drawContours(pleine, [c], -1, 255, -1)
        k = max(3, int(det.OUVERTURES[0] * min(w, h)) | 1)
        ouverte = cv2.morphologyEx(pleine, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        vignettes += [vignette(scene, "Photo ({})".format(classe), 260),
                      vignette(pleine, "Tache pleine, trous bouchés" + "\n" + "collée au poteau ou au fond : refusée", 260),
                      vignette(ouverte, "Ouverture, disque de {} px".format(k) + "\n" + "ce qui est collé disparaît : trouvé", 260)]
    planche(vignettes, "19_cours_granulometrie.jpg")


if __name__ == "__main__":
    main()
