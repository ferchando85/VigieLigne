"""Décision : que faire d'une fenêtre de vigilance ? Rien, prévenir, revenir à la version précédente ou demander
un réentraînement. Aucune dépendance : le Gardien ne connaît ni MLflow ni les images, seulement des constats.

Règles (les nombres de fenêtres viennent de configs/cycle_mlops.toml) :
  - condition de retour arrière : une dégradation mesurée avec étiquettes, OU une dérive forte accompagnée d'un
    saut de « non concluant ». Une dérive seule ne suffit pas : l'éclairage peut changer sans que le modèle se
    trompe, et revenir à l'ancienne version n'y changerait rien;
  - il faut `fenetres_alarme` fenêtres DE SUITE dans cette condition pour agir : une seule fenêtre peut être un
    hasard;
  - s'il existe une version précédente, l'alias « champion » y revient; sinon, ou si la dérive forte dure
    `fenetres_derive_persistante` fenêtres, une demande de réentraînement est ouverte (une seule par épisode).
Hystérésis, pour ne pas osciller :
  - l'état d'alarme ne se lève qu'après `fenetres_calme` fenêtres sans aucun avertissement, pas dès que les
    mesures repassent sous le niveau d'alarme;
  - après un changement de version, aucune promotion automatique pendant `fenetres_gel` fenêtres;
  - la version quittée par un retour arrière est écartée par le registre : il n'y a plus de version précédente,
    donc pas d'aller-retour possible entre deux versions.
Second scénario (configs/cycle_reentrainement.toml), deux règles écrites avant de le lancer :
  - une version réentraînée en réponse à une demande ouverte peut être promue pendant l'alarme, si la porte de
    qualité l'accepte : c'est le remède que la demande attend. Le gel s'applique toujours;
  - pendant qu'une nouvelle référence se constitue (nouveau rodage), une fenêtre ne compte pas comme calme : ses
    signaux sans étiquette ne sont comparés à rien, et on ne lève pas une alarme sur des mesures qui manquent.
"""
from dataclasses import dataclass

from .derive import ALARME, AVERTISSEMENT, NORMAL

AVIS, ALERTE, RETOUR_AU_CALME = "avis", "alerte", "retour_au_calme"
RETOUR_ARRIERE, DEMANDE_REENTRAINEMENT = "retour_arriere", "demande_reentrainement"


@dataclass
class Gardien:
    fenetres_alarme: int = 2
    fenetres_calme: int = 2
    fenetres_gel: int = 3
    fenetres_derive_persistante: int = 3
    etat: str = NORMAL
    alarmes: int = 0                # fenêtres de suite où la condition de retour arrière est remplie
    derives: int = 0                # fenêtres de suite avec une dérive forte
    calmes: int = 0                 # fenêtres de suite sans aucun avertissement
    gel: int = 0                    # fenêtres pendant lesquelles aucune promotion automatique n'est permise
    demande_ouverte: bool = False

    def changement_de_version(self):
        """À appeler après toute promotion et tout retour arrière : les compteurs repartent de zéro (les fenêtres
        d'avant jugeaient une autre version) et le gel commence."""
        self.alarmes, self.derives, self.calmes, self.gel = 0, 0, 0, self.fenetres_gel

    def promotion_permise(self, reponse_a_la_demande=False):
        """Pas de promotion automatique pendant un gel, ni tant que la ligne n'est pas revenue au calme.
        reponse_a_la_demande=True : la version a été réentraînée parce qu'une demande est ouverte; elle peut alors
        être promue pendant l'alarme, mais pas pendant un gel. Sans demande ouverte, la règle ordinaire s'applique."""
        if reponse_a_la_demande and self.demande_ouverte:
            return self.gel == 0
        return self.gel == 0 and self.etat == NORMAL

    def examiner(self, constat, precedent_disponible):
        """Un constat de fenêtre (vigilance.constater) -> liste d'actions {"action": ..., "motif": ...}."""
        condition = constat["etiquettes_en_alarme"] or (constat["derive_forte"] and constat["saut_non_concluant"])
        derive = condition or constat["derive_forte"]
        self.alarmes = self.alarmes + 1 if condition else 0
        self.derives = self.derives + 1 if derive else 0
        # une fenêtre de rodage (nouvelle référence en cours) n'est pas une fenêtre calme : rien n'y est comparé
        self.calmes = 0 if constat["avertissement"] or constat.get("rodage") else self.calmes + 1
        self.gel = max(0, self.gel - 1)
        actions = []

        # état de la ligne, avec hystérésis
        if derive and self.derives >= self.fenetres_alarme and self.etat != ALARME:
            self.etat = ALARME
            actions.append({"action": ALERTE, "motif": f"alarme pendant {self.derives} fenêtres de suite : "
                                                        + ", ".join(constat["en_alarme"])})
        elif constat["avertissement"] and self.etat == NORMAL:
            self.etat = AVERTISSEMENT
            actions.append({"action": AVIS, "motif": "signaux hors de la référence : "
                                                      + ", ".join(constat["en_alarme"] + constat["en_avertissement"])})
        elif self.calmes >= self.fenetres_calme and self.etat != NORMAL:
            self.etat, self.demande_ouverte = NORMAL, False
            actions.append({"action": RETOUR_AU_CALME, "motif": f"aucun avertissement pendant {self.calmes} fenêtres de suite"})

        # action sur les versions
        if self.alarmes >= self.fenetres_alarme:
            cause = ("dégradation mesurée avec étiquettes" if constat["etiquettes_en_alarme"]
                     else "dérive forte et saut de « non concluant »")
            if precedent_disponible:
                actions.append({"action": RETOUR_ARRIERE, "motif": f"{cause} pendant {self.alarmes} fenêtres de suite"})
                self.changement_de_version()
            elif not self.demande_ouverte:
                self.demande_ouverte = True
                actions.append({"action": DEMANDE_REENTRAINEMENT,
                                "motif": f"{cause} pendant {self.alarmes} fenêtres de suite, sans version précédente "
                                         "vers laquelle revenir"})
        elif self.derives >= self.fenetres_derive_persistante and not self.demande_ouverte:
            self.demande_ouverte = True
            actions.append({"action": DEMANDE_REENTRAINEMENT,
                            "motif": f"dérive forte pendant {self.derives} fenêtres de suite : revenir à une version "
                                     "précédente ne corrigerait pas les images"})
        return actions
