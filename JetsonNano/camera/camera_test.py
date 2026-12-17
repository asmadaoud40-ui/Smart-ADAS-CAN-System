"""Test de la camera seule.  python camera/camera_test.py [--csi]"""
import sys

import cv2

from acquisition import open_camera

cap = open_camera(csi="--csi" in sys.argv)
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("Camera", frame)
        if cv2.waitKey(1) & 255 == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
