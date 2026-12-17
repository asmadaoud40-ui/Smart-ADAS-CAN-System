# models/

Réseaux utilisés par `main.py`. Entraînement : `tools/train_cnn.py` (Guides 08 et 19).

| Fichier | Rôle | À copier sur la Jetson |
|---|---|---|
| `panneaux_cnn.onnx` | Notre petit CNN qui lit le panneau (opset 11, lu par `cv2.dnn`), appris sur GTSRB + photos françaises Panoramax + photos belges BelgiumTSC + découpes des scènes GTSDB 0 à 599 ; copie de `essai9_petit_autre10/` | oui |
| `panneaux_cnn.txt` | Noms des 29 classes, dans l'ordre des sorties | oui |
| `rapport_test.txt`, `confusion_test.png`, `confusion_fr.png` | Résultats du CNN : test officiel GTSRB et photos françaises jamais vues | non |
| `entrainement.csv`, `entrainement_log.txt` | Courbe et journal d'entraînement du CNN | non |
| `essai3_petit_fr/` | Petit CNN + photos françaises, en service jusqu'au 07/12/2026 ; pour y revenir, recopier ses `panneaux_cnn.*` dans `models/` | non |
| `essai9_petit_autre10/` | AUTRE = 10 % des tirages : **le réseau en service** (Guide 19 § 15.8 et 15.9) | non |

Commande du réseau en service :

```powershell
.venv\Scripts\python.exe tools\train_cnn.py --modele petit --francais --belge --scenes --part-autre 0.10 --dossier models\essai9_petit_autre10
```

Comparaison de tous les essais sur les mêmes images : `tools/comparer_reseaux.py`, résultat dans `essais/comparaison_reseaux_decoupes.txt`.

Ce dossier ne garde que ce qui sert : le réseau en service, son essai d'origine (`essai9_petit_autre10/`) et l'ancien réseau pour revenir en arrière (`essai3_petit_fr/`). Les autres essais (1, 2, 2b, 4 à 8) et YOLO ont été supprimés le 07/12/2026 ; leurs résultats restent dans `essais/comparaison_reseaux_decoupes.txt` et le Guide 19.
