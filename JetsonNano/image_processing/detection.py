"""Zones candidates pour toutes les familles de panneaux du cahier des charges.

Trois sources, chacune donnant des zones avec leur couleur et leur forme :
    rouge  limitations, STOP, sens interdit (rond) ; cedez le passage (triangle pointe
           en bas) ; danger (triangle pointe en haut)
    bleu   obligations de direction, giratoire (rond)
    clair  fin de limitation : disque blanc ou gris sans couleur, trouve par la
           transformee de Hough sur l'image en niveaux de gris
La couleur et la forme servent ensuite a verifier la reponse du classifieur
(road_sign_recognition/classes.py, ZONE_ATTENDUE). Forme "hough" : zone trouvee par la
transformee de Hough sur un masque de couleur, dont seule la couleur est sure.
"""
from collections import namedtuple

import cv2
import numpy as np

Zone = namedtuple("Zone", "x y w h couleur forme")

# Plages HSV d'OpenCV (H de 0 a 179). Rouge : reglages mesures sur 4 440 vraies photos GTSRB.
PLAGES = {
    "rouge": [((0, 60, 25), (12, 255, 255)), ((160, 60, 25), (179, 255, 255))],
    "bleu": [((100, 70, 20), (125, 255, 255))],
}
# Seuils faibles de la croissance de regions (cours P2 diapos 110 et 122) : un pixel
# faiblement colore n'est garde que s'il touche, de proche en proche, un pixel franc.
# Rouge seulement : sur le bleu, la croissance colle le panneau au ciel (giratoire
# GTSRB 87 % -> 67 %) et double les fausses alertes dans les scenes de rue.
PLAGES_FAIBLES = {
    "rouge": [((0, 35, 15), (12, 255, 255)), ((160, 35, 15), (179, 255, 255))],
}
CROISSANCE = 2           # pas de croissance (dilatations conditionnelles 3 x 3) ; 0 = sans
# Reglages choisis sur 1 040 photos GTSRB (40 par classe), detection trouvee :
# sans rien 82,0 % ; croissance 2 pas 83,7 % ; 4 pas 82,2 % ; ouverture 0,25 seule 83,3 % ;
# croissance 2 pas + ouverture 0,25 : 85,0 %. Verification sur les jeux complets : Guide 19.
CROIX = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
# Granulometrie (cours P2 diapos 137 et 143) : une tache refusee est ouverte par un disque
# de cette fraction de sa largeur, pour detacher un poteau ou un fond colle au panneau.
OUVERTURES = (0.25,)
MAX_REESSAIS = 6         # taches refusees reessayees par couleur (les plus grandes)
NOYAU = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
# Ouverture plus petite que la fermeture : une ouverture 5x5 effacait le bord rouge
# fin (2 a 3 px) des triangles francais vus de loin. Mesure sur 4 088 photos francaises :
# triangles trouves 34,6 % -> 54,5 %, sans perte sur les ronds ni sur GTSRB.
NOYAU_OUVERTURE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
TAILLE_MIN = 24
REMPLISSAGE_MIN = 0.70   # enveloppe / cercle englobant : disque 1, octogone 0,90, carre 0,64
TRIANGLE_MIN = 0.80      # enveloppe / triangle englobant
MARGE = 0.08
AGRANDIR_TROU = {"rond": 1.45, "triangle_haut": 1.6, "triangle_bas": 1.6}
MAX_COULEUR = 3          # zones rouges ou bleues gardees
MAX_CLAIRES = 1          # disques clairs gardes (Hough), en plus


def hsv_egalise(frame):
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return cv2.merge((h, s, CLAHE.apply(v)))


def plage(hsv, intervalles):
    m = None
    for bas, haut in intervalles:
        un = cv2.inRange(hsv, bas, haut)
        m = un if m is None else m | un
    return m


def croissance(fort, faible, pas):
    """Croissance de regions a partir des germes `fort`, limitee au masque `faible`.

    A chaque pas, la region grandit d'un pixel (dilatation par une croix 3 x 3) mais
    seulement sur des pixels du masque faible : c'est une dilatation conditionnelle.
    Les trous d'un anneau en pointilles se referment s'ils sont faiblement colores ;
    un fond faiblement colore, lui, n'est atteint que pres d'un vrai morceau rouge.
    """
    m = fort
    for _ in range(pas):
        m = cv2.dilate(m, CROIX) & faible
    return m | fort


def masque(hsv, couleur):
    m = plage(hsv, PLAGES[couleur])
    if CROISSANCE and couleur in PLAGES_FAIBLES:
        m = croissance(m, plage(hsv, PLAGES_FAIBLES[couleur]), CROISSANCE)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, NOYAU_OUVERTURE)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, NOYAU)


def forme(contour):
    """'rond', 'triangle_haut', 'triangle_bas' ou None.

    Tout se juge sur l'enveloppe convexe, insensible au bord dentele d'une vraie photo :
    - rond si elle remplit au moins 70 % de son cercle englobant (octogone compris) ;
    - triangle si elle remplit au moins 80 % de son triangle englobant ; la pointe est
      en bas si le sommet isole est le plus bas des trois.
    """
    enveloppe = cv2.convexHull(contour)
    aire = cv2.contourArea(enveloppe)
    _, rayon = cv2.minEnclosingCircle(enveloppe)
    if aire >= REMPLISSAGE_MIN * np.pi * rayon * rayon:
        return "rond"
    aire_triangle, triangle = cv2.minEnclosingTriangle(enveloppe.astype(np.float32))
    if aire_triangle > 0 and aire >= TRIANGLE_MIN * aire_triangle:
        y = np.sort(triangle.reshape(-1, 2)[:, 1])     # forme (3,1,2) ou (3,2) selon OpenCV
        return "triangle_bas" if y[2] - y[1] > y[1] - y[0] else "triangle_haut"
    return None


def recouvrement(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / float(a[2] * a[3] + b[2] * b[3] - inter)


def _agrandie(contour, k, largeur, hauteur):
    """Boite du contour agrandie k fois autour de son centre de gravite.

    Pour un trou (disque ou triangle blanc), le panneau entier est la meme forme en
    plus grand, avec le meme centre de gravite : c'est exact pour un cercle comme
    pour un triangle.
    """
    x, y, w, h = cv2.boundingRect(contour)
    m = cv2.moments(contour)
    cx = m["m10"] / m["m00"] if m["m00"] else x + w / 2.0
    cy = m["m01"] / m["m00"] if m["m00"] else y + h / 2.0
    x0, x1 = cx + (x - cx) * k, cx + (x + w - cx) * k
    y0, y1 = cy + (y - cy) * k, cy + (y + h - cy) * k
    x0, y0 = int(max(0, x0)), int(max(0, y0))
    return x0, y0, int(min(largeur, x1)) - x0, int(min(hauteur, y1)) - y0


def _zone_contour(c, exterieur, couleur, largeur, hauteur):
    """Zone du contour c s'il a la taille, les proportions et la forme d'un panneau."""
    x, y, w, h = cv2.boundingRect(c)
    if not 0.7 < w / float(h) < 1.4:
        return None
    if min(w, h) < (TAILLE_MIN if exterieur else 0.6 * TAILLE_MIN):
        return None
    f = forme(c)
    if f is None:
        return None
    if exterieur:
        boite = _agrandie(c, 1 + 2 * MARGE, largeur, hauteur) if f == "rond" else \
            _agrandie(cv2.convexHull(c), 1 + 2 * MARGE, largeur, hauteur)
    elif couleur == "rouge":   # seuls les panneaux rouges ont un fond blanc a l'interieur
        boite = _agrandie(c, AGRANDIR_TROU[f], largeur, hauteur)
    else:
        return None
    if boite[2] > 0 and boite[3] > 0:
        return Zone(*(boite + (couleur, f)))
    return None


def granulometrie(m, c, couleur):
    """Ouvre la tache c par des disques de plus en plus grands (une fraction de sa
    largeur) et cherche un panneau dans ce qui reste : l'ouverture efface tout ce qui
    est plus etroit que le disque (poteau, branche, bord de fond colle au panneau) et
    garde les parties larges (le disque du panneau)."""
    hauteur, largeur = m.shape
    x, y, w, h = cv2.boundingRect(c)
    # tache pleine : le contour exterieur rempli, trous bouches. Le pictogramme blanc
    # (fleche, chiffres) ne coupe plus le disque en bandes minces que l'ouverture effacerait.
    tache = np.zeros((h, w), np.uint8)
    cv2.drawContours(tache, [c - (x, y)], -1, 255, -1)
    trouvees = []
    for fraction in OUVERTURES:
        k = max(3, int(fraction * min(w, h)) | 1)
        ouverte = cv2.morphologyEx(tache, cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        for morceau in cv2.findContours(ouverte, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)[-2]:
            z = _zone_contour(morceau + (x, y), True, couleur, largeur, hauteur)
            if z is not None:
                trouvees.append(z)
        if trouvees:
            break
    return trouvees


def zones_couleur(m, couleur):
    """Contours exterieurs (panneau entier) et trous (fond blanc entoure de couleur).

    Une tache exterieure refusee (proportions ou forme) est reessayee apres ouverture
    (granulometrie) : c'est souvent un panneau colle a son poteau ou a un fond colore.
    """
    hauteur, largeur = m.shape
    trouvees, refusees = [], []
    contours, hierarchie = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[-2:]
    for c, lien in zip(contours, hierarchie[0] if hierarchie is not None else []):
        exterieur = lien[3] < 0
        z = _zone_contour(c, exterieur, couleur, largeur, hauteur)
        if z is not None:
            trouvees.append(z)
        elif exterieur and OUVERTURES:
            _, _, w, h = cv2.boundingRect(c)
            if min(w, h) >= TAILLE_MIN:
                refusees.append(c)
    refusees.sort(key=cv2.contourArea, reverse=True)
    reessayees = []
    for c in refusees[:MAX_REESSAIS]:
        reessayees += granulometrie(m, c, couleur)
    return trouvees, reessayees


def cercles_hough(image, k, seuil):
    """Cercles (cx, cy, r) en pixels de l'image d'origine, cherches sur une copie
    reduite d'un facteur k (rapide, y compris sur la Jetson)."""
    petite = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    petite = cv2.GaussianBlur(petite, (5, 5), 1.5)
    cercles = cv2.HoughCircles(petite, cv2.HOUGH_GRADIENT, dp=1.2, minDist=20, param1=100,
                               param2=seuil, minRadius=max(6, int(TAILLE_MIN * k / 2)),
                               maxRadius=int(min(petite.shape[:2]) / 2))
    return [] if cercles is None else [(x / k, y / k, r / k) for x, y, r in cercles[0]]


def _disque(forme_image, cx, cy, r):
    d = np.zeros(forme_image, np.uint8)
    cv2.circle(d, (int(cx), int(cy)), max(1, int(r)), 255, -1)
    return d > 0


def _boite_cercle(cx, cy, r, largeur, hauteur):
    cote = 2 * r * (1 + MARGE)
    x0, y0 = int(max(0, cx - cote / 2)), int(max(0, cy - cote / 2))
    return x0, y0, int(min(largeur, cx + cote / 2)) - x0, int(min(hauteur, cy + cote / 2)) - y0


def zones_hough_couleur(m, couleur, k):
    """Cercles trouves par Hough sur le masque d'une couleur.

    Rattrape ce que l'analyse des contours rate : sens interdit coupe en deux par sa
    barre blanche, anneau colle a un poteau ou a un fond de meme couleur. On garde un
    cercle si au moins 25 % du disque est de la couleur (un anneau en remplit ~35 %).
    """
    hauteur, largeur = m.shape
    trouvees = []
    for cx, cy, r in cercles_hough(m, k, 22):
        if (m[_disque(m.shape, cx, cy, r)] > 0).mean() >= 0.25:
            # forme "hough" : cercle approximatif, la forme exacte n'est pas verifiee
            # (Hough trouve aussi un cercle dans un triangle)
            trouvees.append(Zone(*(_boite_cercle(cx, cy, r, largeur, hauteur) + (couleur, "hough"))))
    return trouvees


def zones_claires(frame, hsv, deja, k):
    """Disques clairs sans couleur (fin de limitation) : Hough sur l'image en gris.

    Un cercle est garde si son interieur est peu sature, plus clair que ce qui
    l'entoure (contraste relatif, valable de nuit comme de jour) et non uni (bandes,
    chiffres), et s'il ne recouvre pas une zone rouge deja trouvee.
    """
    hauteur, largeur = frame.shape[:2]
    gris = CLAHE.apply(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    trouvees = []
    for cx, cy, r in cercles_hough(gris, k, 30):
        dedans = _disque(gris.shape, cx, cy, 0.8 * r)
        autour = _disque(gris.shape, cx, cy, 1.4 * r) & ~_disque(gris.shape, cx, cy, 1.1 * r)
        s, v = hsv[..., 1][dedans], hsv[..., 2][dedans]
        if len(v) == 0 or not autour.any():
            continue
        if s.mean() > 90 or v.std() < 12 or v.mean() < hsv[..., 2][autour].mean() + 10:
            continue
        boite = _boite_cercle(cx, cy, r, largeur, hauteur)
        # pas de doublon avec une zone rouge (le disque blanc d'une limitation) ; une
        # zone bleue peut coexister : de nuit, une fin de limitation grise parait bleutee
        rouges = [z for z in deja if z.couleur == "rouge"]
        if all(recouvrement(boite, z[:4]) < 0.3 for z in rouges + trouvees):
            trouvees.append(Zone(*(boite + ("clair", "rond"))))
        if len(trouvees) >= MAX_CLAIRES:
            break
    return trouvees


def zones(frame, clair=True, hough=True):
    """Toutes les zones candidates, les plus grandes d'abord, sans doublon.

    Les zones issues des contours passent avant celles de Hough (forme plus sure).
    hough=False : sans transformee de Hough (environ 2 fois plus rapide, mais ni fin de
    limitation, ni rattrapage des contours coupes ou colles).
    """
    hsv = hsv_egalise(frame)
    k = min(1.0, 320.0 / frame.shape[1])
    contours, reessayees, hough_zones = [], [], []
    for couleur in ("rouge", "bleu"):
        m = masque(hsv, couleur)
        sures, apres_ouverture = zones_couleur(m, couleur)
        contours += sures
        reessayees += apres_ouverture
        if hough:
            hough_zones += zones_hough_couleur(m, couleur, k)

    def par_taille(liste):
        return sorted(liste, key=lambda z: z.w * z.h, reverse=True)

    gardees = []
    # ordre de confiance : contours directs, puis taches ouvertes, puis cercles de Hough
    for z in par_taille(contours) + par_taille(reessayees) + par_taille(hough_zones):
        if all(recouvrement(z[:4], g[:4]) < 0.5 for g in gardees):
            gardees.append(z)
    gardees = gardees[:MAX_COULEUR]
    if clair and hough:
        gardees += zones_claires(frame, hsv, gardees, k)
    return gardees
