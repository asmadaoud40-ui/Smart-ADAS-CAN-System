import cv2
import numpy as np
from pathlib import Path

from image_processing.detection import Zone, zones
from image_processing.red_detection import candidates as trouver_zones, detect_red
from road_sign_recognition.classes import ZONE_ATTENDUE

COTE = 96                 # la zone est ramenee a 96 x 96 pixels
GLYPHE = (40, 24)         # taille normalisee du contenu (largeur, hauteur)
DECALAGE = 2              # tolerance de position du contenu : +/- 2 pixels
FLOU = 1.5                # flou du contenu (pixels), absorbe les differences de police
ROTATIONS = (-8, -4, 0, 4, 8)
SEUIL = 0.55              # correlation minimale pour accepter
ECART = 0.05             # avance minimale sur la deuxieme classe

_RETRAIT = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))   # ~6 px vers l'interieur
_NOYAU = np.ones((2, 2), np.uint8)


def interieur(zone):
    """Masque de l'interieur du panneau, mesure sur sa forme rouge reelle.

    L'enveloppe convexe du rouge donne le contour exterieur (cercle ou octogone).
    On la retrecit de quelques pixels pour exclure l'anneau rouge et le lisere
    blanc du STOP. Si le rouge n'est pas trouve, on prend un disque central.
    """
    rouge = detect_red(zone)
    contours = cv2.findContours(rouge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    masque = np.zeros(rouge.shape, np.uint8)
    if contours:
        enveloppe = cv2.convexHull(max(contours, key=cv2.contourArea))
        cv2.fillPoly(masque, [enveloppe], 255)
        masque = cv2.erode(masque, _RETRAIT)
    if cv2.countNonZero(masque) < 0.15 * masque.size:
        masque[:] = 0
        cv2.circle(masque, (COTE // 2, COTE // 2), int(COTE * 0.33), 255, -1)
    return masque > 0, rouge > 0


def nettoie(contenu, utile, fond_rouge):
    """Ne garde que les vrais caracteres.

    - Sur fond rouge (STOP), le lisere blanc longe le bord de l'octogone : tout
      morceau qui touche le bord de l'interieur est efface.
    - Les petits morceaux (moins de 20 % du plus gros) sont des restes de lisere,
      de reflets ou de bruit : ils fausseraient le cadrage.
    """
    bord = utile.astype(np.uint8) - cv2.erode(utile.astype(np.uint8), np.ones((3, 3), np.uint8))
    n, etiquettes, stats, _ = cv2.connectedComponentsWithStats(contenu)
    gardes = []
    for i in range(1, n):
        morceau = etiquettes == i
        if fond_rouge and np.any(morceau & (bord > 0)):
            continue
        gardes.append((stats[i, cv2.CC_STAT_AREA], morceau))
    propre = np.zeros_like(contenu)
    if gardes:
        plus_gros = max(aire for aire, _ in gardes)
        for aire, morceau in gardes:
            if aire >= 0.2 * plus_gros:
                propre[morceau] = 1
    return propre


def signature(roi):
    """Renvoie (fond_rouge, glyphe) ou None si la zone ne contient rien de lisible.

    1. Seul l'interieur du panneau compte : l'anneau rouge et le decor sont ignores.
    2. Fond blanc (limitation) : le contenu est ce qui est sombre et non rouge.
       Fond rouge (STOP, sens interdit) : le contenu est ce qui est clair.
       Le seuil d'Otsu est calcule a l'interieur, donc independant de l'eclairage.
    3. Le contenu est recadre puis mis a une taille fixe : la signature ne depend
       plus ni de la distance ni de la position exacte de la boite.
    """
    zone = cv2.resize(roi, (COTE, COTE))
    gray = cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY)
    dedans, rouge = interieur(zone)

    fond_rouge = np.mean(rouge[dedans]) > 0.5
    if fond_rouge:
        utile = dedans
    else:
        utile = dedans & ~rouge
    if np.count_nonzero(utile) < 50:
        return None
    seuil, _ = cv2.threshold(gray[utile], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contenu = (gray > seuil) if fond_rouge else (gray <= seuil)
    contenu = (contenu & utile).astype(np.uint8)
    contenu = cv2.morphologyEx(contenu, cv2.MORPH_OPEN, _NOYAU)
    contenu = nettoie(contenu, utile, fond_rouge)

    points = cv2.findNonZero(contenu)
    if points is None or len(points) < 20:
        return None
    x, y, w, h = cv2.boundingRect(points)
    # cadre de 15 % autour du contenu : une barre pleine (sens interdit) garde ses bords
    mx, my = max(1, int(0.15 * w)), max(1, int(0.15 * h))
    cadre = cv2.copyMakeBorder(contenu[y:y + h, x:x + w], my, my, mx, mx,
                               cv2.BORDER_CONSTANT, value=0)
    glyphe = cv2.resize(cadre.astype(np.float32), GLYPHE, interpolation=cv2.INTER_AREA)
    # leger flou : tolere une police ou une epaisseur de trait differente
    glyphe = cv2.GaussianBlur(glyphe, (0, 0), FLOU)
    return bool(fond_rouge), glyphe


class Classifier:
    """Compare le contenu d'un panneau (chiffres ou lettres) a celui des modeles.

    Les modeles dont le nom commence par "_" (par exemple _INTERDIT) servent de rejet :
    s'ils gagnent, la zone est declaree UNKNOWN.
    """

    accepte_hough = False      # voir recognize()

    def __init__(self, directory):
        self.templates = []
        for path in sorted(Path(directory).glob("*.png")):
            img = cv2.imread(str(path))
            if img is None:
                continue
            zone = self._zone_du_modele(img)
            for angle in ROTATIONS:
                sig = signature(self._tourne(zone, angle))
                if sig is None:
                    continue
                fond_rouge, glyphe = sig
                centre = glyphe[DECALAGE:-DECALAGE, DECALAGE:-DECALAGE]
                self.templates.append((path.stem, fond_rouge, centre))
        if not self.templates:
            raise RuntimeError("Generer les panneaux avec tools/generate_signs.py")

    @staticmethod
    def _zone_du_modele(img):
        """Decoupe le modele exactement comme une image camera (meme marge)."""
        bord = img.shape[0] // 8
        img = cv2.copyMakeBorder(img, bord, bord, bord, bord, cv2.BORDER_CONSTANT,
                                 value=(255, 255, 255))
        _, boxes = trouver_zones(img)
        if not boxes:
            return img
        x, y, w, h = boxes[0]
        return img[y:y + h, x:x + w]

    @staticmethod
    def _tourne(img, angle):
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return cv2.warpAffine(img, m, (w, h), borderValue=(255, 255, 255))

    def scores(self, roi):
        """Meilleure correlation par classe, de la meilleure a la moins bonne."""
        sig = signature(roi)
        if sig is None:
            return []
        fond_rouge, glyphe = sig
        meilleur = {}
        for label, rouge, t in self.templates:
            if rouge != fond_rouge:
                continue                 # un STOP ne se compare pas a une limitation
            s = float(cv2.matchTemplate(glyphe, t, cv2.TM_CCOEFF_NORMED).max())
            if s > meilleur.get(label, -1.0):
                meilleur[label] = s
        return sorted(((s, label) for label, s in meilleur.items()), reverse=True)

    def predict(self, roi):
        classement = self.scores(roi)
        if not classement:
            return "UNKNOWN", 0.0
        score, label = classement[0]
        second = classement[1][0] if len(classement) > 1 else 0.0
        if label.startswith("_") or score < SEUIL or score - second < ECART:
            return "UNKNOWN", max(score, 0.0)
        return label, score


def coherent(zone, attendu):
    """La zone peut-elle contenir ce panneau ? (forme "hough" : couleur seule)"""
    couleur, forme = attendu
    return zone.couleur == couleur and zone.forme in (forme, "hough")


def recognize(frame, classifier, candidates=None, hough=True):
    """Essaie chaque zone (la plus grande d'abord) et garde la premiere reconnue.

    Chaque zone a une couleur et une forme (image_processing/detection.py). Une lecture
    incoherente avec la zone est refusee : un STOP dans un cercle bleu, une vitesse
    dans un triangle. C'est la fusion du traitement d'image et du classifieur.
    candidates : ancienne fonction (image -> masque, boites), sans controle de forme.
    Renvoie (label, score, boite) ; boite vaut None si aucune zone n'existe.
    """
    if candidates is None:
        # la methode par modeles n'a pas de classe de rejet : un cadrage approximatif
        # (zone de Hough) peut lui faire lire un 30 comme un 70. Elle n'utilise donc
        # que les zones de contours ; le reseau, lui, rejette les mauvais cadrages (AUTRE).
        hough = hough and getattr(classifier, "accepte_hough", True)
        liste = zones(frame, hough=hough)
    else:
        liste = [Zone(*(tuple(b) + ("?", "?"))) for b in candidates(frame)[1]]
    for z in liste:
        label, score = classifier.predict(frame[z.y:z.y + z.h, z.x:z.x + z.w])
        attendu = ZONE_ATTENDUE.get(label)
        if label == "UNKNOWN":
            continue
        if attendu and z.couleur != "?" and not coherent(z, attendu):
            continue
        return label, score, tuple(z[:4])
    return "UNKNOWN", 0.0, (tuple(liste[0][:4]) if liste else None)
