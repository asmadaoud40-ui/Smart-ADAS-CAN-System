import argparse
import csv
import time
from pathlib import Path

import cv2

from camera.acquisition import open_camera
from image_processing.detection import zones
from road_sign_recognition.classifier import Classifier, recognize
from road_sign_recognition.vote import Vote
from uart_communication.link import Link

ROOT = Path(__file__).resolve().parent


def meilleur_choix(classifier, roi):
    """Classe preferee et score, meme sous le seuil : sert a comprendre un refus."""
    if hasattr(classifier, "probabilites"):                 # reseau
        p = classifier.probabilites(roi)
        return classifier.labels[int(p.argmax())], float(p.max())
    classement = classifier.scores(roi)                     # modeles
    return (classement[0][1], classement[0][0]) if classement else ("-", 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0, help="numero de la webcam USB")
    parser.add_argument("--csi", action="store_true", help="camera CSI de la Jetson")
    parser.add_argument("--image", help="tester une image sans camera")
    parser.add_argument("--port", help="port UART (COM3, /dev/ttyTHS1...) ; absent = simulation")
    parser.add_argument("--log", help="fichier CSV des temps et resultats par image")
    parser.add_argument("--sans-ecran", action="store_true", help="pas de fenetre (Jetson en SSH)")
    parser.add_argument("--zones", help="dossier ou enregistrer les zones candidates (2 par seconde)")
    parser.add_argument("--rapide", action="store_true",
                        help="sans transformee de Hough (Jetson trop lente)")
    parser.add_argument("--modeles", action="store_true",
                        help="lire le panneau par correlation avec les modeles dessines "
                             "(STOP, 30, 50, 70) au lieu du reseau")
    parser.add_argument("--cnn", action="store_true",
                        help="reseau models/panneaux_cnn.onnx : c'est deja le choix par defaut, "
                             "option gardee pour les anciennes commandes")
    args = parser.parse_args()

    classifier = None
    if not args.modeles:
        try:
            from road_sign_recognition.cnn_classifier import CnnClassifier
            classifier = CnnClassifier()
        except Exception as erreur:      # reseau absent ou illisible : modeles dessines
            print("Reseau indisponible ({}) : modeles dessines a la place".format(erreur))
    if classifier is None:
        classifier = Classifier(ROOT / "dataset" / "templates")
    link = Link(args.port)
    vote = Vote(taille=5, minimum=3)
    cap = None
    fichier_log = journal = None
    fps = 0.0
    derniere_zone = 0.0
    images_plates = 0
    if args.zones:
        Path(args.zones).mkdir(parents=True, exist_ok=True)
    try:
        if args.image:
            image = cv2.imread(args.image)
            if image is None:
                raise RuntimeError("Image introuvable")
        else:
            cap = open_camera(args.camera, args.csi)
        if args.log:
            fichier_log = open(args.log, "w", newline="")
            journal = csv.writer(fichier_log)
            journal.writerow(["t_s", "capture_ms", "reconnaissance_ms", "label_image",
                              "score", "label_valide", "fps", "zones", "choix_zone1",
                              "score_zone1"])

        while True:
            t0 = time.monotonic()
            if cap is None:
                frame = image.copy()
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                # image uniforme pendant 2 s : cache, touche camera ou confidentialite Windows
                images_plates = images_plates + 1 if frame.std() < 4 else 0
                if images_plates == 60:
                    print("ATTENTION : image uniforme depuis 2 s, camera bloquee ou masquee ?")
            t1 = time.monotonic()
            label, score, box = recognize(frame, classifier, hough=not args.rapide)
            t2 = time.monotonic()

            if args.image:                       # une seule image : pas de vote
                valide, moyenne = (label, score) if label != "UNKNOWN" else ("NONE", 0.0)
                link.send(valide, moyenne)
            else:
                valide, moyenne = vote.ajoute(label, score)
                link.send_periodique(valide, moyenne, t2)

            fps = 0.9 * fps + 0.1 / max(t2 - t0, 1e-3) if fps else 1 / max(t2 - t0, 1e-3)
            if journal:
                # diagnostic hors mesure de temps : combien de zones, et que pense
                # le classifieur de la plus grande, meme quand il la refuse
                boites = [tuple(z[:4]) for z in zones(frame, hough=not args.rapide)]
                choix, score_choix = ("-", 0.0)
                if boites:
                    x, y, w, h = boites[0]
                    choix, score_choix = meilleur_choix(classifier, frame[y:y + h, x:x + w])
                journal.writerow([round(t2, 3), round(1000 * (t1 - t0), 1),
                                  round(1000 * (t2 - t1), 1), label, round(score, 3),
                                  valide, round(fps, 1), len(boites), choix,
                                  round(score_choix, 3)])

            if args.zones and box is not None and t2 - derniere_zone >= 0.5:
                derniere_zone = t2
                x, y, w, h = box
                nom = "{}_{:03d}_{:.0f}.png".format(label, int(100 * score), 1000 * t2)
                cv2.imwrite(str(Path(args.zones) / nom), frame[y:y + h, x:x + w])

            if not args.sans_ecran:
                if box is not None:
                    x, y, w, h = box
                    couleur = (0, 255, 0) if label != "UNKNOWN" else (0, 165, 255)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), couleur, 2)
                    cv2.putText(frame, "{} {:.2f}".format(label, score), (x, max(20, y - 8)),
                                0, .6, couleur, 2)
                cv2.putText(frame, "valide: {}  {:.0f} FPS".format(valide, fps), (10, 25),
                            0, .7, (255, 255, 255), 2)
                cv2.imshow("ADAS", frame)
                touche = cv2.waitKey(0 if args.image else 1) & 255
                if touche == ord("q"):
                    break
            if args.image:
                break
    finally:
        if cap is not None:
            cap.release()
        link.close()
        if fichier_log:
            fichier_log.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
