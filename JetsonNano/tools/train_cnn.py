"""Entraine le CNN de reconnaissance de panneaux sur GTSRB, avec une carte NVIDIA.

    python tools/train_cnn.py                 # 20 epoques, ~ quelques minutes sur RTX 3050
    python tools/train_cnn.py --epochs 30

Au premier lancement, torchvision telecharge GTSRB (~350 Mo) dans dataset/gtsrb.
Sorties dans models/ :
    panneaux_cnn.onnx       le reseau, lisible par OpenCV (PC et Jetson)
    panneaux_cnn.txt        les noms des classes, dans l'ordre des sorties
    entrainement.csv        perte et precision a chaque epoque
    confusion_test.png      matrice de confusion sur le jeu de test officiel
    rapport_test.txt        precision par classe et erreurs critiques

Ce script ne tourne que sur PC (PyTorch). La Jetson n'utilise que le fichier ONNX.
"""
import argparse
import csv
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import GTSRB

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import evaluate  # fonds et panneaux dessines
from image_processing.red_detection import candidates

# Polices des panneaux dessines pour l'entrainement. Volontairement DIFFERENTES de celles
# du banc d'essai (Bahnschrift, Arial) : le banc mesure donc des polices jamais vues.
POLICES_ENTRAINEMENT = ["verdanab", "tahomabd", "calibrib", "segoeuib", "trebucbd",
                        "framd", "corbelb", "Candarab"]

# Classes du cahier des charges (road_sign_recognition/classes.py). Tout autre panneau
# GTSRB devient AUTRE.
from road_sign_recognition.classes import CLASSES, VITESSES, classe_gtsrb
AUTRE = CLASSES.index("AUTRE")
# 90 et 110 n'existent pas dans GTSRB : plus de panneaux dessines pour eux
DESSINS_PAR_CLASSE = dict([(v, 300) for v in VITESSES] + [("STOP", 300), ("90", 700), ("110", 700)])

TAILLE = 48          # entree du reseau : 48 x 48 pixels, RVB
MARGE_CHARGE = 56    # images chargees un peu plus grandes pour les recadrages aleatoires


# ---------------------------------------------------------------- donnees
def classe_de(cible_gtsrb):
    return CLASSES.index(classe_gtsrb(int(cible_gtsrb)))


def charge(dataset, taille):
    """Toutes les images en memoire (RVB, taille x taille) + numero GTSRB + numero de piste.

    GTSRB range les photos par "piste" : 30 images du meme panneau physique.
    Le numero de piste sert a separer entrainement et validation sans fuite.
    """
    images, classes, pistes = [], [], []
    for chemin, cible in dataset._samples:
        img = cv2.imread(str(chemin))
        images.append(cv2.cvtColor(cv2.resize(img, (taille, taille), interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_BGR2RGB))
        classes.append(cible)
        nom = Path(chemin).stem            # ex. 00012_00029 : piste 12, image 29
        pistes.append(cible * 10000 + int(nom.split("_")[0]) if "_" in nom else -1)
    return np.stack(images), np.array(classes), np.array(pistes)


def exemples_autre(n, rng, images_sources):
    """Exemples negatifs : ce qu'une mauvaise detection peut donner au reseau.

    - un quart : tache rouge sur fond aleatoire (objet rouge qui n'est pas un panneau)
    - un quart : tache bleue (ciel, vetement, objet bleu)
    - un quart : disque clair, uni ou tache (assiette, horloge, lampe...)
    - un quart : vrai panneau mal cadre (decale de 40 a 60 %), donc illisible
    """
    sortie = []
    for i in range(n):
        if i % 4 == 2:
            img = evaluate.fond(rng, 96, 96)
            gris = int(rng.randint(150, 250))
            cv2.circle(img, (48, 48), int(rng.randint(25, 46)), (gris, gris, gris), -1)
            if rng.rand() < 0.5:
                cv2.circle(img, (int(rng.randint(30, 66)), int(rng.randint(30, 66))),
                           int(rng.randint(4, 14)), tuple(int(c) for c in rng.randint(0, 120, 3)), -1)
            sortie.append(cv2.resize(img, (MARGE_CHARGE, MARGE_CHARGE)))
        elif i % 2 == 0:
            img = evaluate.fond(rng, 96, 96)
            rouge = (int(rng.randint(160, 235)), int(rng.randint(20, 70)), int(rng.randint(20, 70)))
            bleu = (int(rng.randint(20, 70)), int(rng.randint(50, 110)), int(rng.randint(140, 220)))
            couleur = rouge if i % 4 == 0 else bleu
            if rng.rand() < 0.5:
                cv2.rectangle(img, (int(rng.randint(0, 40)), int(rng.randint(0, 40))),
                              (int(rng.randint(56, 96)), int(rng.randint(56, 96))), couleur, -1)
            else:
                cv2.ellipse(img, (48, 48), (int(rng.randint(15, 48)), int(rng.randint(15, 48))),
                            0, 0, int(rng.randint(90, 360)), couleur, int(rng.randint(4, 20)))
            sortie.append(cv2.resize(img, (MARGE_CHARGE, MARGE_CHARGE)))
        else:
            src = images_sources[rng.randint(len(images_sources))]
            dx, dy = [s * MARGE_CHARGE * rng.uniform(0.4, 0.6) for s in rng.choice([-1, 1], 2)]
            m = np.float32([[1, 0, dx], [0, 1, dy]])
            sortie.append(cv2.warpAffine(src, m, (MARGE_CHARGE, MARGE_CHARGE),
                                         borderMode=cv2.BORDER_REFLECT))
    return np.stack(sortie)


def panneaux_dessines(rng):
    """Limitations et STOP dessines dans des scenes completes, puis trouves par la detection rouge.

    Pourquoi : GTSRB ne contient que des photos. Sans ces exemples, le reseau apprend
    qu'un aplat de rouge (comme nos exemples negatifs) veut dire AUTRE, et il refuse
    les panneaux imprimes ou dessines. Le cadrage est exactement celui du programme.
    """
    polices = [str(f) for nom in POLICES_ENTRAINEMENT
               for f in Path("C:/Windows/Fonts").glob(nom + ".ttf")]
    if not polices:
        print("Polices d'entrainement introuvables : pas de panneaux dessines")
        return np.zeros((0, MARGE_CHARGE, MARGE_CHARGE, 3), np.uint8), np.zeros(0, int)
    origine, evaluate.POLICES_TTF = evaluate.POLICES_TTF, polices
    images, classes = [], []
    for label, nombre in sorted(DESSINS_PAR_CLASSE.items()):
        while classes.count(CLASSES.index(label)) < nombre:
            img = evaluate.scene(label, rng)
            _, zones = candidates(img)
            if not zones:
                continue
            x, y, w, h = zones[0]
            roi = cv2.resize(img[y:y + h, x:x + w], (MARGE_CHARGE, MARGE_CHARGE),
                             interpolation=cv2.INTER_AREA)
            images.append(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
            classes.append(CLASSES.index(label))
    evaluate.POLICES_TTF = origine
    return np.stack(images), np.array(classes)


# ---------------------------------------------------------------- augmentation (sur GPU)
def augmente(x):
    """x : lot (N, 3, 56, 56) dans [0, 1] sur GPU -> (N, 3, 48, 48) degrade aleatoirement.

    Geometrie : rotation +/-10 deg, echelle 0.80-1.15, decalage +/-8 %.
    Photometrie : luminosite, contraste, saturation, flou, bruit.
    Jamais de miroir : il inverserait les chiffres.
    """
    n, dev = x.shape[0], x.device
    angle = (torch.rand(n, device=dev) * 2 - 1) * np.deg2rad(10)
    echelle = 1 / (0.80 + 0.35 * torch.rand(n, device=dev))
    decal = (torch.rand(n, 2, device=dev) * 2 - 1) * 0.08
    cos, sin = torch.cos(angle) * echelle, torch.sin(angle) * echelle
    theta = torch.stack([torch.stack([cos, -sin, decal[:, 0]], 1),
                         torch.stack([sin, cos, decal[:, 1]], 1)], 1)
    theta[:, :, :2] *= TAILLE / MARGE_CHARGE         # recadre 56 -> 48 au centre
    grille = F.affine_grid(theta, (n, 3, TAILLE, TAILLE), align_corners=False)
    x = F.grid_sample(x, grille, padding_mode="border", align_corners=False)

    lum = 0.5 + torch.rand(n, 1, 1, 1, device=dev)
    contraste = 0.6 + 0.8 * torch.rand(n, 1, 1, 1, device=dev)
    moyenne = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - moyenne) * contraste + moyenne * lum
    gris = x.mean(dim=1, keepdim=True)
    saturation = 0.6 + 0.8 * torch.rand(n, 1, 1, 1, device=dev)
    x = gris + (x - gris) * saturation
    flou = torch.rand(n, device=dev) < 0.3
    if flou.any():
        x[flou] = F.avg_pool2d(x[flou], 3, stride=1, padding=1, count_include_pad=False)
    x = x + torch.randn_like(x) * 0.04 * torch.rand(n, 1, 1, 1, device=dev)
    return x.clamp(0, 1)


def centre(x):
    """Sans augmentation : simple recadrage central 56 -> 48 (validation, test)."""
    d = (MARGE_CHARGE - TAILLE) // 2
    return x[:, :, d:d + TAILLE, d:d + TAILLE]


def normalise(x):
    return (x - 0.5) / 0.5     # meme formule que blobFromImage(1/127.5, mean 127.5)


# ---------------------------------------------------------------- reseau
class PetitCNN(nn.Module):
    """3 blocs de 2 convolutions 3x3, ~1,5 million de parametres.

    Volontairement simple : seulement Conv, BatchNorm, ReLU, MaxPool, Flatten, Linear,
    que l'importeur ONNX d'OpenCV 4.1 (Jetson) sait lire.
    """
    def __init__(self, n_classes):
        super().__init__()

        def bloc(entree, sortie):
            return nn.Sequential(nn.Conv2d(entree, sortie, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(sortie), nn.ReLU(inplace=True))
        self.features = nn.Sequential(
            bloc(3, 32), bloc(32, 32), nn.MaxPool2d(2),        # 48 -> 24
            bloc(32, 64), bloc(64, 64), nn.MaxPool2d(2),       # 24 -> 12
            bloc(64, 128), bloc(128, 128), nn.MaxPool2d(2))    # 12 -> 6
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4), nn.Linear(128 * 6 * 6, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.4), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


class BlocResiduel(nn.Module):
    """Bloc de base de ResNet : deux convolutions 3x3 et un raccourci y = F(x) + x.

    Le raccourci laisse passer le gradient directement : un reseau plus profond
    s'entraine aussi facilement qu'un reseau court.
    """
    def __init__(self, entree, sortie, pas):
        super().__init__()
        self.c1 = nn.Conv2d(entree, sortie, 3, stride=pas, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(sortie)
        self.c2 = nn.Conv2d(sortie, sortie, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(sortie)
        self.raccourci = nn.Sequential()
        if pas != 1 or entree != sortie:       # changement de taille : raccourci 1x1
            self.raccourci = nn.Sequential(nn.Conv2d(entree, sortie, 1, stride=pas, bias=False),
                                           nn.BatchNorm2d(sortie))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + self.raccourci(x))


class ResNetReduit(nn.Module):
    """ResNet-18 adapte aux images 48 x 48 : 4 etages de 2 blocs residuels (8 blocs,
    16 convolutions 3x3 + entree + sortie = 18 couches), largeurs 32-64-128-256.

    Operations exportees : Conv, BatchNorm, Relu, Add, GlobalAveragePool, Flatten, Gemm,
    toutes lues par l'importeur ONNX d'OpenCV 4.1.
    """
    def __init__(self, n_classes):
        super().__init__()
        self.entree = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        etages, largeur = [], 32
        for sortie, pas in ((32, 1), (64, 2), (128, 2), (256, 2)):      # 48 -> 48, 24, 12, 6
            etages += [BlocResiduel(largeur, sortie, pas), BlocResiduel(sortie, sortie, 1)]
            largeur = sortie
        self.etages = nn.Sequential(*etages)
        self.sortie = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                    nn.Linear(256, n_classes))

    def forward(self, x):
        return self.sortie(self.etages(self.entree(x)))


MODELES = {"petit": PetitCNN, "resnet": ResNetReduit}


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def predit(model, images_u8, dev, lot=1024):
    model.eval()
    sorties = []
    for i in range(0, len(images_u8), lot):
        x = torch.from_numpy(images_u8[i:i + lot]).to(dev).permute(0, 3, 1, 2).float() / 255
        sorties.append(F.softmax(model(normalise(centre(x))), 1).cpu())
    return torch.cat(sorties).numpy()


def rapport(probas, classes, seuil):
    """Precision par classe, erreurs critiques (mauvaise vitesse), effet du seuil."""
    pred = probas.argmax(1)
    conf = probas.max(1)
    lignes = []
    lignes.append("Precision globale (sans seuil) : {:.2f} %".format(100 * np.mean(pred == classes)))
    lignes.append("")
    lignes.append("classe   images  rappel   (part lue correctement)")
    for k, nom in enumerate(CLASSES):
        m = classes == k
        if m.any():
            lignes.append("{:6} {:8d} {:7.2f} %".format(nom, m.sum(), 100 * np.mean(pred[m] == k)))
    vitesse = np.array([CLASSES[c] in VITESSES for c in classes])
    critique = vitesse & (pred != classes) & np.array([CLASSES[p] in VITESSES for p in pred])
    lignes.append("")
    lignes.append("Erreurs critiques (une vitesse lue a la place d'une autre) : {} sur {}".format(
        critique.sum(), vitesse.sum()))
    accepte = conf >= seuil
    lignes.append("Avec un seuil de confiance de {:.2f} : {:.2f} % des images acceptees, "
                  "{:.2f} % justes parmi elles, {} erreurs critiques acceptees".format(
                      seuil, 100 * accepte.mean(), 100 * np.mean(pred[accepte] == classes[accepte]),
                      (critique & accepte).sum()))
    return "\n".join(lignes)


def image_confusion(probas, classes, chemin):
    n = len(CLASSES)
    mat = np.zeros((n, n))
    for c, p in zip(classes, probas.argmax(1)):
        mat[c, p] += 1
    mat = mat / np.maximum(mat.sum(1, keepdims=True), 1)
    case, marge, gauche = 34, 50, 230
    img = np.full((marge + n * case + 10, gauche + n * case + 10, 3), 255, np.uint8)
    for i in range(n):
        for j in range(n):
            v = mat[i, j]
            couleur = tuple(int(255 - v * c) for c in (40, 140, 220))
            x, y = gauche + j * case, marge + i * case
            cv2.rectangle(img, (x, y), (x + case - 2, y + case - 2), couleur, -1)
            if v >= 0.005:
                cv2.putText(img, "{:.0f}".format(100 * v), (x + 3, y + 21), 0, 0.36,
                            (255, 255, 255) if v > 0.5 else (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, "{:2d} {}".format(i, CLASSES[i]), (4, marge + i * case + 21), 0, 0.42,
                    (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, str(i), (gauche + i * case + 8, marge - 10), 0, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "vrai (ligne) / predit (colonne), %", (4, 20), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(chemin), img)


# ---------------------------------------------------------------- programme
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lot", type=int, default=256)
    p.add_argument("--seuil", type=float, default=0.80)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--modele", choices=sorted(MODELES), default="petit",
                   help="petit : PetitCNN ; resnet : ResNet-18 reduit")
    p.add_argument("--francais", action="store_true",
                   help="ajoute les photos francaises Panoramax (tools/preparer_panoramax.py)")
    p.add_argument("--belge", action="store_true",
                   help="ajoute les photos belges BelgiumTSC (tools/preparer_belgiumts.py)")
    p.add_argument("--scenes", action="store_true",
                   help="ajoute les decoupes des scenes GTSDB 0 a 599, panneaux et faux "
                        "panneaux du fond de rue (tools/preparer_gtsdb_cnn.py)")
    p.add_argument("--part-autre", type=float, default=0,
                   help="part des tirages reservee a la classe AUTRE, ex. 0.25 "
                        "(0 = autant que chaque autre classe, soit 1/29)")
    p.add_argument("--dossier", default=str(ROOT / "models"),
                   help="dossier de sortie (models/ = reseau utilise par le programme)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    rng = np.random.RandomState(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Calcul sur :", torch.cuda.get_device_name(0) if dev.type == "cuda" else "processeur")

    dossier = ROOT / "dataset" / "gtsrb"
    sortie = Path(args.dossier)
    sortie.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cache = dossier / "cache_{}_numeros.npz".format(MARGE_CHARGE)
    if cache.exists():           # relance : on evite de relire 39 000 petits fichiers
        d = np.load(cache)
        x_tout, y_tout, pistes, x_test, y_test = (d[k] for k in ("xa", "ya", "pa", "xt", "yt"))
    else:
        train_ds = GTSRB(str(dossier), split="train", download=True)
        test_ds = GTSRB(str(dossier), split="test", download=True)
        x_tout, y_tout, pistes = charge(train_ds, MARGE_CHARGE)
        x_test, y_test, _ = charge(test_ds, MARGE_CHARGE)
        np.savez(cache, xa=x_tout, ya=y_tout, pa=pistes, xt=x_test, yt=y_test)
    y_tout = np.array([classe_de(c) for c in y_tout])         # numeros GTSRB -> classes
    y_test = np.array([classe_de(c) for c in y_test])
    print("GTSRB charge : {} images d'entrainement, {} de test ({:.0f} s)".format(
        len(x_tout), len(x_test), time.time() - t0))

    # validation = 1 piste sur 10 (jamais le meme panneau physique des deux cotes)
    val = (pistes % 10) == 0
    x_train, y_train = x_tout[~val], y_tout[~val]
    x_val, y_val = x_tout[val], y_tout[val]
    negatifs = exemples_autre(3000, rng, x_train)
    x_dessin, y_dessin = panneaux_dessines(rng)
    x_train = np.concatenate([x_train, negatifs, x_dessin])
    y_train = np.concatenate([y_train, np.full(len(negatifs), AUTRE), y_dessin])
    print("Panneaux dessines ajoutes :", len(y_dessin))

    # photos francaises : decoupees par notre detection (tools/preparer_panoramax.py).
    # Validation = 1 photo sur 10 du jeu "train" ; le jeu "val" de Panoramax reste le
    # test final, jamais vu ni pour l'entrainement ni pour choisir l'epoque.
    dossier_fr = ROOT / "dataset" / "panoramax_fr"
    x_val_fr = y_val_fr = None
    if args.francais:
        d = np.load(dossier_fr / "cache_56_train.npz")
        garde = (d["photo"] % 10) == 0
        x_val_fr, y_val_fr = d["x"][garde], d["y"][garde].astype(int)
        x_train = np.concatenate([x_train, d["x"][~garde]])
        y_train = np.concatenate([y_train, d["y"][~garde].astype(int)])
        print("Photos francaises : {} pour l'entrainement, {} pour la validation".format(
            (~garde).sum(), garde.sum()))
    # autres jeux, tous decoupes par notre detection : le cadrage est celui du programme
    if args.belge:
        d = np.load(ROOT / "dataset" / "belgiumts" / "cache_56_Training.npz")
        x_train = np.concatenate([x_train, d["x"]])
        y_train = np.concatenate([y_train, d["y"].astype(int)])
        print("Photos belges ajoutees :", len(d["y"]))
    if args.scenes:
        d = np.load(ROOT / "dataset" / "gtsdb" / "cache_56_gtsdb.npz")
        x_train = np.concatenate([x_train, d["x"]])
        y_train = np.concatenate([y_train, d["y"].astype(int)])
        print("Decoupes de scenes GTSDB ajoutees :", len(d["y"]),
              "dont fond de rue (AUTRE) :", int((d["y"] == AUTRE).sum()))
    print("Entrainement :", dict(sorted(Counter(CLASSES[c] for c in y_train).items())))

    # tirage equilibre : chaque classe est vue aussi souvent que les autres
    poids_classe = 1.0 / np.bincount(y_train, minlength=len(CLASSES))
    if args.part_autre:
        # AUTRE regroupe tous les "pas un panneau du projet" : fond de rue, feux,
        # panneaux etrangers... Une seule classe sur 29 ne suffit pas a voir assez
        # de ces cas difficiles. Ici on fixe directement sa part des tirages.
        n_classes = np.count_nonzero(np.bincount(y_train, minlength=len(CLASSES)))
        poids_classe[AUTRE] *= args.part_autre / (1 - args.part_autre) * (n_classes - 1)
    poids = torch.tensor(poids_classe[y_train], dtype=torch.double)
    x_gpu = torch.from_numpy(x_train).to(dev).permute(0, 3, 1, 2).contiguous()   # uint8
    y_gpu = torch.from_numpy(y_train).to(dev)

    model = MODELES[args.modele](len(CLASSES)).to(dev)
    print("Reseau {} : {} parametres".format(args.modele, sum(p.numel() for p in model.parameters())))
    pas_par_epoque = len(x_train) // args.lot
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, epochs=args.epochs,
                                                steps_per_epoch=pas_par_epoque)
    perte_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    journal = open(sortie / "entrainement.csv", "w", newline="")
    ecrit = csv.writer(journal)
    ecrit.writerow(["epoque", "perte", "precision_entrainement", "precision_validation",
                    "precision_validation_fr"])

    meilleur, meilleur_etat = -1, None
    for epoque in range(1, args.epochs + 1):
        model.train()
        t = time.time()
        tirage = torch.multinomial(poids, pas_par_epoque * args.lot, replacement=True).to(dev)
        total_perte = justes = 0
        for k in range(pas_par_epoque):
            idx = tirage[k * args.lot:(k + 1) * args.lot]
            x = normalise(augmente(x_gpu[idx].float() / 255))
            y = y_gpu[idx]
            sortie_reseau = model(x)
            perte = perte_fn(sortie_reseau, y)
            opt.zero_grad(set_to_none=True)
            perte.backward()
            opt.step()
            sched.step()
            total_perte += perte.item()
            justes += (sortie_reseau.argmax(1) == y).sum().item()
        precision_val = np.mean(predit(model, x_val, dev).argmax(1) == y_val)
        precision_fr = np.nan
        if x_val_fr is not None:
            precision_fr = np.mean(predit(model, x_val_fr, dev).argmax(1) == y_val_fr)
        precision_train = justes / (pas_par_epoque * args.lot)
        ecrit.writerow([epoque, round(total_perte / pas_par_epoque, 4),
                        round(precision_train, 4), round(precision_val, 4), round(precision_fr, 4)])
        print("epoque {:2d}  perte {:.3f}  entrainement {:.2f} %  validation {:.2f} %  "
              "validation FR {:.2f} %  ({:.0f} s)".format(
                  epoque, total_perte / pas_par_epoque, 100 * precision_train, 100 * precision_val,
                  100 * precision_fr, time.time() - t))
        # choix de l'epoque : moyenne des validations allemande et francaise
        score = precision_val if x_val_fr is None else (precision_val + precision_fr) / 2
        if score > meilleur:
            meilleur = score
            meilleur_etat = {k: v.detach().clone() for k, v in model.state_dict().items()}
    journal.close()
    model.load_state_dict(meilleur_etat)

    # test officiel GTSRB : jamais vu pendant l'entrainement ni le choix du modele
    probas = predit(model, x_test, dev)
    texte = "=== Jeu de test officiel GTSRB ({} images) ===\n{}".format(
        len(y_test), rapport(probas, y_test, args.seuil))
    image_confusion(probas, y_test, sortie / "confusion_test.png")
    cache_fr = dossier_fr / "cache_56_val.npz"
    if cache_fr.exists():        # photos francaises jamais vues (Panoramax "val")
        d = np.load(cache_fr)
        probas_fr = predit(model, d["x"], dev)
        texte += "\n\n=== Photos francaises Panoramax, jamais vues ({} decoupes) ===\n{}".format(
            len(d["y"]), rapport(probas_fr, d["y"].astype(int), args.seuil))
        image_confusion(probas_fr, d["y"].astype(int), sortie / "confusion_fr.png")
    cache_be = ROOT / "dataset" / "belgiumts" / "cache_56_Testing.npz"
    if cache_be.exists():        # photos belges du jeu de test, jamais vues
        d = np.load(cache_be)
        texte += "\n\n=== Photos belges BelgiumTSC Testing, jamais vues ({} decoupes) ===\n{}".format(
            len(d["y"]), rapport(predit(model, d["x"], dev), d["y"].astype(int), args.seuil))
    print("\n" + texte)
    (sortie / "rapport_test.txt").write_text(texte + "\n", encoding="utf-8")

    # export ONNX (opset 11 : lisible par OpenCV 4.1 de la Jetson)
    model.eval().cpu()
    chemin_onnx = sortie / "panneaux_cnn.onnx"
    torch.onnx.export(model, torch.zeros(1, 3, TAILLE, TAILLE), str(chemin_onnx),
                      input_names=["image"], output_names=["logits"], opset_version=11,
                      dynamo=False)
    (sortie / "panneaux_cnn.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")

    # verification : OpenCV doit donner les memes sorties que PyTorch
    net = cv2.dnn.readNetFromONNX(str(chemin_onnx))
    essai = x_test[:64, 4:52, 4:52]
    blob = cv2.dnn.blobFromImages([cv2.cvtColor(i, cv2.COLOR_RGB2BGR) for i in essai],
                                  1 / 127.5, (TAILLE, TAILLE), (127.5, 127.5, 127.5), swapRB=True)
    net.setInput(blob)
    sortie_cv = net.forward()
    with torch.no_grad():
        sortie_torch = model(normalise(torch.from_numpy(essai).permute(0, 3, 1, 2).float() / 255)).numpy()
    print("\nONNX ecrit : {} ({:.1f} Mo). Ecart OpenCV / PyTorch : {:.2e}".format(
        chemin_onnx.name, chemin_onnx.stat().st_size / 1e6, np.abs(sortie_cv - sortie_torch).max()))


if __name__ == "__main__":
    main()
