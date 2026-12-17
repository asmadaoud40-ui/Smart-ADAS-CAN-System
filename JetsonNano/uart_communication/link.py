"""Liaison serie vers le STM32 central.

Format attendu par le noeud central (central-node, decision.c, jetson_lit_ligne) :
    SIGN,30,97\n      limitation 30 km/h, confiance 97 %
    SIGN,STOP,95\n    panneau STOP
    SIGN,NONE,0\n     rien de valide ; sert aussi de heartbeat
La confiance est un entier de 0 a 100. Le central considere la Jetson perdue
s'il ne recoit rien pendant 1 s : la ligne est donc envoyee periodiquement,
meme quand aucun panneau n'est vu.
"""

PERIODE_S = 0.2       # une ligne toutes les 200 ms (le central tolere 1 s)


def ligne(label, score):
    """Construit la ligne ASCII pour un label valide ou NONE."""
    if label == "STOP" or label.isdigit():
        confiance = int(round(100 * min(max(score, 0.0), 1.0)))
        return "SIGN,{},{}\n".format(label, confiance)
    return "SIGN,NONE,0\n"


class Link:
    def __init__(self, port=None, baud=115200):
        self.serial = None
        self.dernier_envoi = None
        if port:
            import serial
            self.serial = serial.Serial(port, baud, timeout=1, write_timeout=0.1)

    def send(self, label, score):
        msg = ligne(label, score)
        if self.serial:
            self.serial.write(msg.encode("ascii"))
        print("UART:", msg.strip(), flush=True)

    def send_periodique(self, label, score, maintenant):
        """Envoie au plus une ligne par PERIODE_S. Renvoie True si une ligne est partie."""
        if self.dernier_envoi is not None and maintenant - self.dernier_envoi < PERIODE_S:
            return False
        self.send(label, score)
        self.dernier_envoi = maintenant
        return True

    def close(self):
        if self.serial:
            self.serial.close()
