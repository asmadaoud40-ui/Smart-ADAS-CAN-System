import cv2


def pipeline_csi(largeur=640, hauteur=480, fps=30):
    """Chaine GStreamer de la camera CSI (IMX219) sur Jetson Nano."""
    return ("nvarguscamerasrc ! video/x-raw(memory:NVMM), width=1280, height=720, "
            "framerate={}/1 ! nvvidconv ! video/x-raw, width={}, height={}, format=BGRx ! "
            "videoconvert ! video/x-raw, format=BGR ! appsink drop=1 max-buffers=1"
            .format(fps, largeur, hauteur))


def open_camera(index=0, csi=False):
    """Ouvre la webcam USB `index`, ou la camera CSI de la Jetson si csi=True."""
    if csi:
        cap = cv2.VideoCapture(pipeline_csi(), cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Camera inaccessible")
    if not csi:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap
