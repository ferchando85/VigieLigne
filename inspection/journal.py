"""Journal des pièces inspectées en ligne : une base SQLite (bibliothèque standard, aucun serveur à installer).

Une ligne par pièce (verdict, score, caméra décisive, type de défaut, délais) et une ligne par caméra. La colonne
`verdict_inspecteur` reçoit la décision de la personne qui contrôle les pièces signalées : c'est le début d'une
boucle de retour, où les corrections de l'inspecteur peuvent devenir des exemples d'entraînement.
"""
import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS pieces (
    numero INTEGER PRIMARY KEY, horodatage TEXT NOT NULL, verdict TEXT NOT NULL, score REAL,
    camera_decisive TEXT, type_defaut TEXT, duree_ms REAL, alerte_apres_ms REAL, delai_verdict_ms REAL,
    dossier_a_revoir TEXT, verdict_inspecteur TEXT, note_inspecteur TEXT);
CREATE TABLE IF NOT EXISTS vues (
    piece INTEGER NOT NULL REFERENCES pieces(numero), camera TEXT NOT NULL, score REAL,
    images_recues INTEGER, images_suivies INTEGER, PRIMARY KEY (piece, camera));
"""


class Journal:
    def __init__(self, fichier):
        Path(fichier).parent.mkdir(parents=True, exist_ok=True)
        self._base = sqlite3.connect(str(fichier), check_same_thread=False)
        self._base.row_factory = sqlite3.Row
        self._verrou = threading.Lock()         # écrit par le fil d'inférence, lu par le serveur d'affichage
        with self._verrou, self._base:
            self._base.executescript(SCHEMA)

    def noter(self, piece, dossier_a_revoir=None):
        with self._verrou, self._base:
            self._base.execute(
                "INSERT OR REPLACE INTO pieces (numero, horodatage, verdict, score, camera_decisive, type_defaut,"
                " duree_ms, alerte_apres_ms, delai_verdict_ms, dossier_a_revoir) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (piece["numero"], time.strftime("%Y-%m-%d %H:%M:%S"), piece["verdict"], piece["score"],
                 piece["camera_decisive"], piece["type_defaut"], piece["duree_ms"], piece["alerte_apres_ms"],
                 piece["delai_verdict_ms"], dossier_a_revoir))
            self._base.executemany(
                "INSERT OR REPLACE INTO vues (piece, camera, score, images_recues, images_suivies) VALUES (?,?,?,?,?)",
                [(piece["numero"], camera, score, piece["images_recues"][camera], piece["images_suivies"][camera])
                 for camera, score in piece["scores"].items()])

    def corriger(self, numero, verdict, note=""):
        """Décision de l'inspecteur sur une pièce (« OK » ou « NOK »). Renvoie False si la pièce n'existe pas."""
        with self._verrou, self._base:
            curseur = self._base.execute("UPDATE pieces SET verdict_inspecteur = ?, note_inspecteur = ? WHERE numero = ?",
                                         (verdict, note, numero))
            return curseur.rowcount == 1

    def pieces(self, limite=20, a_revoir=False):
        """Dernières pièces, la plus récente d'abord. a_revoir=True : seulement celles qui attendent l'inspecteur
        (verdict NOK ou non concluant, pas encore de décision)."""
        filtre = "WHERE verdict != 'OK' AND verdict_inspecteur IS NULL " if a_revoir else ""
        with self._verrou:
            lignes = self._base.execute(f"SELECT * FROM pieces {filtre}ORDER BY numero DESC LIMIT ?", (limite,)).fetchall()
            return [dict(ligne) for ligne in lignes]

    def vues(self, numero):
        with self._verrou:
            return [dict(l) for l in self._base.execute("SELECT * FROM vues WHERE piece = ? ORDER BY camera", (numero,))]

    def bilan(self):
        with self._verrou:
            return {l["verdict"]: l["nombre"] for l in
                    self._base.execute("SELECT verdict, COUNT(*) AS nombre FROM pieces GROUP BY verdict")}

    def fermer(self):
        with self._verrou:
            self._base.close()


SCHEMA_CYCLE = """
CREATE TABLE IF NOT EXISTS cycle (
    piece INTEGER PRIMARY KEY REFERENCES pieces(numero), fenetre INTEGER NOT NULL, phase TEXT NOT NULL,
    version INTEGER NOT NULL, variante TEXT NOT NULL, passage TEXT NOT NULL, etiquetee_a INTEGER);
"""


class JournalCycle(Journal):
    """Le journal des pièces, plus ce que le cycle MLOps doit retrouver : quelle version de la chaîne a jugé la
    pièce, dans quelle fenêtre, et à quel moment la décision de l'inspecteur est arrivée (étiquette tardive)."""

    def __init__(self, fichier):
        super().__init__(fichier)
        with self._verrou, self._base:
            self._base.executescript(SCHEMA_CYCLE)

    def noter_piece(self, numero, mesure, fenetre, phase, version, variante, passage):
        """Une pièce jugée par la version en service; `mesure` vient de vigilance.mesurer_piece."""
        self.noter({"numero": numero, "verdict": mesure["verdict"], "score": mesure["score"],
                    "camera_decisive": mesure["camera_decisive"], "type_defaut": None, "duree_ms": None,
                    "alerte_apres_ms": None, "delai_verdict_ms": None, "scores": mesure["scores"],
                    "images_recues": mesure["images_recues"], "images_suivies": mesure["images_suivies"]})
        with self._verrou, self._base:
            self._base.execute("INSERT OR REPLACE INTO cycle (piece, fenetre, phase, version, variante, passage)"
                               " VALUES (?,?,?,?,?,?)", (numero, fenetre, phase, version, variante, passage))

    def etiqueter(self, numero, verdict_inspecteur, a_la_piece):
        """L'étiquette tardive : la décision de l'inspecteur (« OK » ou « NOK ») confirme ou corrige le verdict.
        `a_la_piece` : numéro de la pièce en cours quand la décision arrive. Renvoie « confirmé » ou « corrigé »."""
        with self._verrou:
            ligne = self._base.execute("SELECT verdict FROM pieces WHERE numero = ?", (numero,)).fetchone()
        if ligne is None:
            raise KeyError(f"pièce {numero} absente du journal")
        note = "confirmé" if ligne["verdict"] == verdict_inspecteur else "corrigé"
        self.corriger(numero, verdict_inspecteur, note)
        with self._verrou, self._base:
            self._base.execute("UPDATE cycle SET etiquetee_a = ? WHERE piece = ?", (a_la_piece, numero))
        return note

    def etiquetees(self, version, depuis=1, limite=30):
        """Fenêtre mobile : les `limite` dernières pièces étiquetées que `version` a jugées depuis la pièce
        `depuis` -> [(verdict du système, décision de l'inspecteur)], la plus récente d'abord."""
        with self._verrou:
            lignes = self._base.execute(
                "SELECT p.verdict, p.verdict_inspecteur FROM pieces p JOIN cycle c ON c.piece = p.numero"
                " WHERE c.version = ? AND p.numero >= ? AND p.verdict_inspecteur IS NOT NULL"
                " ORDER BY p.numero DESC LIMIT ?", (version, depuis, limite)).fetchall()
        return [(l["verdict"], l["verdict_inspecteur"]) for l in lignes]

    def corrections(self, depuis=1):
        """Les pièces où l'inspecteur a contredit le système (ou tranché une pièce non concluante) depuis la
        pièce `depuis` : ce sont les exemples à ajouter au prochain réentraînement."""
        with self._verrou:
            lignes = self._base.execute(
                "SELECT p.numero AS piece, c.fenetre, c.version, c.variante, c.passage, p.verdict, p.verdict_inspecteur"
                " FROM pieces p JOIN cycle c ON c.piece = p.numero"
                " WHERE p.numero >= ? AND p.verdict_inspecteur IS NOT NULL AND p.verdict != p.verdict_inspecteur"
                " ORDER BY p.numero", (depuis,)).fetchall()
        return [dict(l) for l in lignes]

    def en_attente(self, depuis=1):
        """Nombre de pièces jugées depuis la pièce `depuis` dont l'étiquette n'est pas encore arrivée."""
        with self._verrou:
            return self._base.execute("SELECT COUNT(*) FROM pieces WHERE numero >= ? AND verdict_inspecteur IS NULL",
                                      (depuis,)).fetchone()[0]


def enregistrer_a_revoir(dossier, piece, vues, analyses, echelle=1.25, taille=640, conf_min=0.25):
    """Pièce signalée (NOK ou non concluante) : pour chaque caméra, les images les plus suspectes sont
    enregistrées telles que l'étape 2 les a vues (recadrage carré), avec les défauts détectés en pré-annotation
    YOLO. L'inspecteur corrige au lieu d'annoter à partir de rien, et l'exemple peut rejoindre l'entraînement.
    Renvoie le dossier de la pièce."""
    import cv2

    from .recadrage import ligne_yolo, recadrer
    sortie = Path(dossier) / f"piece_{piece['numero']:05d}"
    sortie.mkdir(parents=True, exist_ok=True)
    for camera, vue in vues.items():
        boites = dict(zip(analyses[camera]["images_suivies"], analyses[camera]["boites_suivies"]))
        for _, numero, pixels in vue.images_retenues(analyses[camera]):
            carre, (x0, y0, cote) = recadrer(pixels, boites[numero], echelle, taille)
            nom = f"{camera}_{numero:07d}"
            cv2.imwrite(str(sortie / f"{nom}.jpg"), carre, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rang = next(r for p in analyses[camera]["pistes"] if p["id"] == analyses[camera]["id_principale"]
                        for n, r in zip(p["images"], p["indices"]) if n == numero)
            lignes = [ligne_yolo(d["classe"], d["boite"], x0, y0, taille, taille, taille / cote, taille / cote)
                      for d in vue.par_numero[numero]["detections"][rang].get("defauts", []) if d["conf"] >= conf_min]
            (sortie / f"{nom}.txt").write_text("".join(l + "\n" for l in lignes if l))
    (sortie / "piece.json").write_text(json.dumps(piece, indent=1, ensure_ascii=False))
    return sortie
