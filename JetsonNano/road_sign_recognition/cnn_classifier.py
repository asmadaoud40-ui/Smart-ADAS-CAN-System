"""Reconnaissance du contenu d'un panneau par le CNN entraine (tools/train_cnn.py).

Meme interface que Classifier : predict(roi) -> (label, score).
Le reseau est lu par OpenCV (cv2.dnn), sans PyTorch : ce fichier tourne tel quel
sur PC et sur la Jetson Nano (OpenCV 4.1.1 de JetPack).
"""
from pathlib import Path

import cv2
import numpy as np

DOSSIER = Path(__file__).resolve().parents[1] / "models"
TAILLE = 48
SEUIL = 0.80        # probabilite minimale pour accepter une lecture
CADRAGE = 48 / 56   # part centrale de la zone gardee, comme a l'entrainement


class CnnClassifier:
    def __init__(self, modele=DOSSIER / "panneaux_cnn.onnx", seuil=SEUIL):
        modele = Path(modele)
        if not modele.exists():
            raise FileNotFoundError("{} introuvable : lancer d'abord tools/train_cnn.py".format(modele))
        self.net = cv2.dnn.readNetFromONNX(str(modele))
        self.labels = modele.with_suffix(".txt").read_text(encoding="utf-8").split()
        self.seuil = seuil

    def probabilites(self, roi):
        h, w = roi.shape[:2]
        dy, dx = int(h * (1 - CADRAGE) / 2), int(w * (1 - CADRAGE) / 2)
        roi = roi[dy:h - dy, dx:w - dx]
        # meme normalisation qu'a l'entrainement : RVB, (pixel - 127.5) / 127.5
        blob = cv2.dnn.blobFromImage(roi, 1 / 127.5, (TAILLE, TAILLE),
                                     (127.5, 127.5, 127.5), swapRB=True)
        self.net.setInput(blob)
        logits = self.net.forward()[0]
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def predict(self, roi):
        if roi is None or roi.size == 0 or min(roi.shape[:2]) < 8:
            return "UNKNOWN", 0.0
        p = self.probabilites(roi)
        k = int(p.argmax())
        label, score = self.labels[k], float(p[k])
        if label == "AUTRE" or score < self.seuil:
            return "UNKNOWN", score
        return label, score
