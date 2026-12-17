from collections import Counter, deque


class Vote:
    """Valide un panneau seulement s'il gagne sur plusieurs images recentes.

    Avec taille=5 et minimum=3, il faut que la meme classe sorte au moins 3 fois
    sur les 5 dernieres images. Une image ratee au milieu ne remet rien a zero,
    contrairement a un compteur d'images consecutives.
    """
    def __init__(self, taille=5, minimum=3):
        self.minimum = minimum
        self.historique = deque(maxlen=taille)

    def ajoute(self, label, score):
        """Ajoute le resultat d'une image et renvoie (label valide, score moyen).

        Le label vaut "NONE" tant qu'aucune classe n'a assez de voix.
        """
        self.historique.append((label, score))
        voix = Counter(l for l, _ in self.historique if l != "UNKNOWN")
        if not voix:
            return "NONE", 0.0
        gagnant, nombre = voix.most_common(1)[0]
        if nombre < self.minimum:
            return "NONE", 0.0
        scores = [s for l, s in self.historique if l == gagnant]
        return gagnant, sum(scores) / len(scores)
