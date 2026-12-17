"""Classes de panneaux du projet (cahier des charges ADAS V0.1, § 3).

Une seule liste, utilisee par l'entrainement, la reconnaissance et les outils de mesure.
"""

VITESSES = ["20", "30", "50", "60", "70", "80", "90", "100", "110", "120"]

# Ordre des sorties du reseau : ne pas changer sans reentrainer.
CLASSES = VITESSES + [
    "FIN", "STOP",                                          # obligatoires (EXG-30 a 32)
    "CEDEZ", "INTERDIT",                                    # optionnels (EXG-33)
    "VIRAGE_GAUCHE", "VIRAGE_DROITE", "DOUBLE_VIRAGE", "PIETONS", "ECOLE", "DANGER",
    "OBLIG_DROITE", "OBLIG_GAUCHE", "OBLIG_TOUT_DROIT", "OBLIG_TOUT_DROIT_DROITE",
    "OBLIG_TOUT_DROIT_GAUCHE", "CONTOURNER_DROITE", "CONTOURNER_GAUCHE", "GIRATOIRE",
    "AUTRE",                                                # tout le reste : refuse
]

# Numeros GTSRB -> classe du projet. Les numeros absents deviennent AUTRE.
# Il n'y a ni 90 ni 110 dans GTSRB : ils viennent uniquement de panneaux dessines.
GTSRB = {
    0: "20", 1: "30", 2: "50", 3: "60", 4: "70", 5: "80", 7: "100", 8: "120",
    6: "FIN", 32: "FIN", 14: "STOP", 13: "CEDEZ", 17: "INTERDIT",
    19: "VIRAGE_GAUCHE", 20: "VIRAGE_DROITE", 21: "DOUBLE_VIRAGE",
    27: "PIETONS", 28: "ECOLE",
    11: "DANGER", 18: "DANGER", 22: "DANGER", 23: "DANGER", 24: "DANGER", 25: "DANGER",
    26: "DANGER", 29: "DANGER", 30: "DANGER", 31: "DANGER",
    33: "OBLIG_DROITE", 34: "OBLIG_GAUCHE", 35: "OBLIG_TOUT_DROIT",
    36: "OBLIG_TOUT_DROIT_DROITE", 37: "OBLIG_TOUT_DROIT_GAUCHE",
    38: "CONTOURNER_DROITE", 39: "CONTOURNER_GAUCHE", 40: "GIRATOIRE",
}

# Couleur et forme de la zone ou chaque panneau peut se trouver (image_processing/detection.py).
# Une lecture dans une zone incoherente est refusee : un STOP ne peut pas etre bleu.
TRIANGLES_HAUT = ["VIRAGE_GAUCHE", "VIRAGE_DROITE", "DOUBLE_VIRAGE", "PIETONS", "ECOLE", "DANGER"]
OBLIGATIONS = ["OBLIG_DROITE", "OBLIG_GAUCHE", "OBLIG_TOUT_DROIT", "OBLIG_TOUT_DROIT_DROITE",
               "OBLIG_TOUT_DROIT_GAUCHE", "CONTOURNER_DROITE", "CONTOURNER_GAUCHE", "GIRATOIRE"]
ZONE_ATTENDUE = dict(
    [(v, ("rouge", "rond")) for v in VITESSES] +
    [("STOP", ("rouge", "rond")), ("INTERDIT", ("rouge", "rond")),
     ("CEDEZ", ("rouge", "triangle_bas")), ("FIN", ("clair", "rond"))] +
    [(t, ("rouge", "triangle_haut")) for t in TRIANGLES_HAUT] +
    [(o, ("bleu", "rond")) for o in OBLIGATIONS])


def classe_gtsrb(numero):
    return GTSRB.get(numero, "AUTRE")


# Codes officiels francais (jeu Panoramax, dossiers nommes par code) -> classe du projet.
# B14-N : limitation a N km/h ; B33-N : fin de limitation ; B31 : fin de toutes les
# interdictions (meme dessin que GTSRB 32). Les codes absents deviennent AUTRE.
PANORAMAX = dict(
    [("B14-" + v, v) for v in VITESSES] +
    [("B33-" + v, "FIN") for v in ("30", "50", "70", "90")] + [("B31", "FIN")] +
    [("AB4", "STOP"), ("AB3", "CEDEZ"), ("B1", "INTERDIT"),
     ("A1a", "VIRAGE_DROITE"), ("A1b", "VIRAGE_GAUCHE"), ("A1c", "DOUBLE_VIRAGE"),
     ("A1d", "DOUBLE_VIRAGE"), ("A13a", "ECOLE"), ("A13b", "PIETONS"),
     ("B21-1", "OBLIG_DROITE"), ("B21c1", "OBLIG_DROITE"),
     ("B21-2", "OBLIG_GAUCHE"), ("B21c2", "OBLIG_GAUCHE"),
     ("B21b", "OBLIG_TOUT_DROIT"), ("B21d1", "OBLIG_TOUT_DROIT_DROITE"),
     ("B21d2", "OBLIG_TOUT_DROIT_GAUCHE"),
     ("B21a1", "CONTOURNER_DROITE"), ("B21a2", "CONTOURNER_GAUCHE")] +
    # autres triangles rouges pointe en haut : danger general (comme GTSRB 11, 18, 22 a 31)
    [(c, "DANGER") for c in ("A2a", "A2b", "A3", "A3a", "A3b", "A4", "A6", "A7", "A8", "A9",
                             "A14", "A15a1", "A15a2", "A15b", "A15c", "A16", "A17", "A18",
                             "A19", "A20", "A21", "A23", "A23b", "A24",
                             "AB1", "AB2", "AB25")])


def classe_panoramax(code):
    return PANORAMAX.get(code, "AUTRE")


# Numeros BelgiumTSC (dossiers 00000 a 00061) -> classe du projet, attribues en regardant
# les photos de chaque dossier (Guide 19). Classes ECARTEES (None) : elles melangent
# plusieurs classes du projet et fausseraient l'apprentissage :
#   32 toutes les limitations de vitesse dans un seul dossier (30, 50, 70...) ;
#   35 fleches obligatoires a gauche ET a droite ;
#   3, 4 virages dont le sens n'est pas sur sur les petites photos.
# Les autres numeros (interdictions diverses, stationnement, panneaux carres) sont AUTRE.
BELGIQUE = dict(
    [(n, "DANGER") for n in (0, 1, 2, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18)] +
    [(5, "DOUBLE_VIRAGE"), (6, "DOUBLE_VIRAGE"), (7, "ECOLE"), (19, "CEDEZ"), (21, "STOP"),
     (22, "INTERDIT"), (34, "OBLIG_TOUT_DROIT"), (36, "OBLIG_TOUT_DROIT_DROITE"),
     (37, "GIRATOIRE")] +
    [(n, None) for n in (3, 4, 32, 35)])


def classe_belge(numero):
    """Classe du projet, ou None pour un dossier ecarte."""
    return BELGIQUE.get(numero, "AUTRE")
