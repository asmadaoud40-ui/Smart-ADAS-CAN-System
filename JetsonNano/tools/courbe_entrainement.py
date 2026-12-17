"""Trace la courbe d'entrainement d'un essai (fichier entrainement.csv de train_cnn.py).

Utilisation (depuis le dossier JetsonNano) :
    python tools\\courbe_entrainement.py models\\essai9_petit_autre10 ..\\Guide\\images\\19_courbe_entrainement.png

A gauche la perte (l'erreur moyenne), a droite les trois precisions :
entrainement, validation GTSRB et validation francaise.
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    dossier, image = sys.argv[1], sys.argv[2]
    with open(dossier + "/entrainement.csv", newline="") as f:
        lignes = list(csv.DictReader(f))
    ep = [int(l["epoque"]) for l in lignes]
    col = lambda nom: [float(l[nom]) for l in lignes]          # noqa: E731

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    a.plot(ep, col("perte"), "o-", color="#c0392b")
    a.set_title("Perte (erreur moyenne) : elle doit descendre")
    a.set_xlabel("epoque")
    a.grid(alpha=0.3)

    b.plot(ep, [100 * v for v in col("precision_entrainement")], "o-", label="entrainement")
    b.plot(ep, [100 * v for v in col("precision_validation")], "s-", label="validation GTSRB")
    b.plot(ep, [100 * v for v in col("precision_validation_fr")], "^-", label="validation France")
    b.set_title("Precision (%) : elle doit monter")
    b.set_xlabel("epoque")
    b.set_ylim(80, 100)
    b.grid(alpha=0.3)
    b.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(image, dpi=110)
    print("Image ecrite :", image)


if __name__ == "__main__":
    main()
