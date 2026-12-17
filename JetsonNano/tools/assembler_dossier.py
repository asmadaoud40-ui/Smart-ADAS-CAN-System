"""Assemble Guide/DOSSIER_COMPLET.md : resume, guides 00-19, code et mesures."""
import re
import sys
from pathlib import Path

ADAS = Path(sys.argv[1])
REPO = ADAS / "ADAS-Miniature-Embedded-System"
GUIDE = REPO / "Guide"
JN = REPO / "JetsonNano"
CENTRAL = ADAS / "central-node" / "Node_central_ADAS" / "Core"
SORTIE = GUIDE / "DOSSIER_COMPLET.md"

GUIDES = sorted(p for p in GUIDE.glob("[0-9][0-9]_*.md"))
NOMS = {p.name: p.name[:2] for p in GUIDES}
NOMS["RESUME_DU_TRAVAIL.md"] = "resume"

LANGUE = {".py": "python", ".c": "c", ".h": "c", ".txt": "text", ".md": "markdown"}

CODE_JETSON = [
    "main.py", "requirements.txt",
    "camera/acquisition.py", "camera/camera_test.py",
    "image_processing/detection.py", "image_processing/red_detection.py",
    "road_sign_recognition/classes.py", "road_sign_recognition/classifier.py",
    "road_sign_recognition/cnn_classifier.py",
    "road_sign_recognition/vote.py", "uart_communication/link.py",
    "tests/test_pipeline.py",
    "tools/generate_signs.py", "tools/evaluate.py", "tools/test_detection_gtsrb.py",
    "tools/train_cnn.py", "tools/preparer_panoramax.py",
    "tools/test_scenes_gtsdb.py",
    "tools/preparer_belgiumts.py", "tools/preparer_gtsdb_cnn.py",
    "tools/figures_traitement.py", "tools/comparer_reseaux.py", "tools/courbe_entrainement.py",
    "tools/assembler_dossier.py",
    "models/README.md", "models/panneaux_cnn.txt",
]
CODE_CENTRAL = [
    "Inc/config_adas.h", "Inc/etat.h", "Inc/uart.h", "Inc/can.h", "Inc/decision.h",
    "Inc/esp32_at.h", "Inc/taches.h",
    "Src/main.c", "Src/etat.c", "Src/uart.c", "Src/can.c", "Src/decision.c",
    "Src/esp32_at.c", "Src/taches.c",
]
MESURES = sorted((JN / "essais").glob("*.txt")) + [JN / "models" / "rapport_test.txt"]


def liens(texte):
    """Les liens vers un autre guide deviennent des liens internes au dossier."""
    def remplace(m):
        nom = m.group(1)
        return "](#guide-{})".format(NOMS[nom]) if nom in NOMS else m.group(0)
    return re.sub(r"\]\(([0-9A-Za-z_]+\.md)(?:#[^)]*)?\)", remplace, texte)


def descend(texte):
    """Chaque titre descend d'un niveau (# -> ##), sauf dans les blocs de code."""
    lignes, dans_code = [], False
    for ligne in texte.split("\n"):
        if ligne.lstrip().startswith("```"):
            dans_code = not dans_code
        elif not dans_code and re.match(r"#{1,5} ", ligne):
            ligne = "#" + ligne
        lignes.append(ligne)
    return "\n".join(lignes)


def bloc(chemin, titre):
    texte = chemin.read_text(encoding="utf-8").rstrip("\n")
    n = texte.count("\n") + 1
    langue = LANGUE.get(chemin.suffix, "text")
    return "### `{}` ({} lignes)\n\n````{}\n{}\n````\n".format(titre, n, langue, texte)


morceaux = []
morceaux.append("""# ADAS miniature — dossier complet de la partie vision (Jetson Nano)

Version du 07/12/2026. Ce fichier rassemble **tout** le travail en un seul document : le résumé, les 19 guides détaillés, tout le code source et les mesures brutes. Il est généré à partir des fichiers du dossier `Guide/` et du code ; en cas de doute, ce sont ces fichiers qui font foi. **Ouvrir avec l'aperçu Markdown de VS Code (`Ctrl+Maj+V`)** : formules, tableaux et images s'affichent, et la table des matières est cliquable.

## Table des matières

- [Partie 1 — Résumé du travail](#guide-resume)
- [Partie 2 — Les guides détaillés](#partie-2)
""")
for p in GUIDES:
    titre = p.read_text(encoding="utf-8").split("\n", 1)[0].lstrip("# ").strip()
    morceaux.append("  - [{}](#guide-{})\n".format(titre, NOMS[p.name]))
morceaux.append("""- [Partie 3 — Code de la Jetson Nano (Python)](#partie-3)
- [Partie 4 — Code du nœud central STM32 (C)](#partie-4)
- [Partie 5 — Mesures brutes](#partie-5)
- [Ce qui n'est pas dans ce fichier](#non-inclus)

""")

morceaux.append('<a id="guide-resume"></a>\n\n# Partie 1 — Résumé du travail\n\n')
morceaux.append(liens(descend((GUIDE / "RESUME_DU_TRAVAIL.md").read_text(encoding="utf-8"))))

morceaux.append('\n\n<a id="partie-2"></a>\n\n# Partie 2 — Les guides détaillés\n\n')
for p in GUIDES:
    morceaux.append('\n<a id="guide-{}"></a>\n\n'.format(NOMS[p.name]))
    morceaux.append(liens(descend(p.read_text(encoding="utf-8"))))
    morceaux.append("\n\n---\n")

morceaux.append('\n<a id="partie-3"></a>\n\n# Partie 3 — Code de la Jetson Nano (Python)\n\n'
                "Dossier `ADAS-Miniature-Embedded-System/JetsonNano/`. Les explications ligne par ligne "
                "sont au [guide 13](#guide-13). Compatible Python 3.6 (Jetson) à 3.12 (PC).\n\n")
for rel in CODE_JETSON:
    morceaux.append(bloc(JN / rel, "JetsonNano/" + rel) + "\n")

morceaux.append('\n<a id="partie-4"></a>\n\n# Partie 4 — Code du nœud central STM32 (C)\n\n'
                "Dossier `projet/ADAS/central-node/Node_central_ADAS/Core/` (STM32F407, FreeRTOS). "
                "Explications au [guide 14](#guide-14). Seuls les fichiers écrits pour le projet sont "
                "repris ; les pilotes du fabricant et FreeRTOS ne le sont pas.\n\n")
for rel in CODE_CENTRAL:
    morceaux.append(bloc(CENTRAL / rel, "Core/" + rel) + "\n")

morceaux.append('\n<a id="partie-5"></a>\n\n# Partie 5 — Mesures brutes\n\n'
                "Fichiers produits par les outils de mesure (`JetsonNano/essais/` et `JetsonNano/models/`). "
                "Ce sont les sources des chiffres cités dans les guides.\n\n")
for p in MESURES:
    morceaux.append(bloc(p, p.relative_to(JN).as_posix()) + "\n")

morceaux.append("""
<a id="non-inclus"></a>

# Ce qui n'est pas dans ce fichier

| Élément | Raison | Où le trouver |
|---|---|---|
| `Core/Inc/wifi_identifiants.h` | Contient le nom et le mot de passe du Wi-Fi : à ne pas diffuser | Sur le PC seulement |
| Pilotes STM32 (HAL, CMSIS) et FreeRTOS | Code du fabricant, non modifié | `central-node/Node_central_ADAS/Drivers/`, `FreeRTOS/` |
| Réseaux entraînés (`.onnx`) | Fichiers binaires | `JetsonNano/models/` |
| Journaux webcam (`essais/webcam_essai*.csv`, ~28 000 lignes) | Trop longs ; les résultats utiles sont dans les guides | `JetsonNano/essais/` |
| Journaux et rapports des anciens essais de réseau | Résultats repris dans les guides 08, 10 et 17 | `JetsonNano/models/essai*/` |
| Jeux de données (GTSRB, GTSDB, Panoramax) | Plusieurs Go | `JetsonNano/dataset/` |
""")

SORTIE.write_text("".join(morceaux), encoding="utf-8")
texte = SORTIE.read_text(encoding="utf-8")
print("lignes", texte.count("\n"), "octets", SORTIE.stat().st_size)
