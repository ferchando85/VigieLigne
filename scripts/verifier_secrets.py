"""Cherche ce qui ne doit jamais entrer dans un dépôt public : jetons, clés, mots de passe, courriels, adresses IP,
chemins personnels, noms de machine.

  python scripts/verifier_secrets.py                 # fichiers suivis ou à suivre par git
  python scripts/verifier_secrets.py --historique    # en plus, tout l'historique git (toutes les branches)
  python scripts/verifier_secrets.py --message F     # seulement le fichier F : le message d'un commit

Code de sortie 1 s'il y a une alerte : le script sert de crochets « pre-commit » et « commit-msg », et de test.
Une liste de termes privés (un par ligne) peut être fournie par la variable d'environnement
VIGIELIGNE_LISTE_INTERDITE; elle reste hors du dépôt, puisqu'elle contient justement ce qu'on ne veut pas publier.
Les fichiers .gz sont décompressés avant d'être lus. Dans une image ou une vidéo, les termes courts ne sont
cherchés que hors des pixels compressés (voir `hors_pixels`).
"""
import argparse
import gzip
import os
import re
import subprocess
import sys
import zlib
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]

MOTIFS = {
    "clé privée": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "jeton Hugging Face": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "jeton GitHub": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b"),
    "clé d'API (préfixe sk-)": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "clé AWS": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "clé Google": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "jeton Slack": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    "jeton Kaggle": re.compile(r"\bKGAT_[A-Za-z0-9]{20,}\b"),
    "secret en clair": re.compile(
        r"(?i)\b(?:api[_-]?key|secret|token|jeton|password|passwd|mot[_ ]de[_ ]passe)\b\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']"),
    "courriel": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"),
    "adresse IP": re.compile(r"(?<![\w.=])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\w.])"),
    "chemin personnel": re.compile(r"(?:/Users/|/home/|[A-Za-z]:\\Users\\)[A-Za-z0-9._-]+"),
    "nom de machine": re.compile(r"\b[A-Za-z0-9-]+\.(?:local|lan|internal|corp|intranet)\b"),
}
# Ce qui ressemble à une alerte mais n'en est pas une : numéros de version, exemples génériques de la documentation.
TOLERES = {
    "adresse IP": re.compile(r"(?i)(?:==|version|opencv|tensorrt|cuda|\bv)[\"']?\s*:?\s*[\"']?\d+\.\d+\.\d+\.\d+"
                             r"|127\.0\.0\.1|0\.0\.0\.0"),
    "chemin personnel": re.compile(r"/home/(?:user|utilisateur|vigie)\b|/Users/(?:vous|utilisateur)\b"),
    "courriel": re.compile(r"(?i)\b[\w.+-]+@(?:exemple|example)\.(?:com|org|ca)\b"),
}
BINAIRES = {".gif", ".mp4", ".png", ".jpg", ".jpeg", ".webp", ".pdf", ".ico"}
TERME_LONG = 6      # en dessous, un terme se retrouve par hasard dans des mégaoctets de pixels compressés


def termes_prives():
    fichier = os.environ.get("VIGIELIGNE_LISTE_INTERDITE")
    if not fichier or not Path(fichier).is_file():
        return []
    return [t.strip().lower() for t in Path(fichier).read_text().splitlines() if t.strip() and not t.startswith("#")]


def _texte(donnees):
    return donnees.decode("utf-8", errors="replace")


def lire(chemin):
    donnees = chemin.read_bytes()
    if chemin.suffix == ".gz":
        donnees = gzip.decompress(donnees)
    return _texte(donnees)


def _png_hors_pixels(d):
    morceaux, i = [], 8
    while i + 8 <= len(d):
        taille, genre = int.from_bytes(d[i:i + 4], "big"), d[i + 4:i + 8]
        corps = d[i + 8:i + 8 + taille]
        if genre != b"IDAT":
            morceaux.append(genre + b" " + corps)
            for debut in range(len(corps)):          # texte compressé (zTXt, iTXt, iCCP) : on le déplie
                if corps[debut:debut + 1] == b"\x78":
                    try:
                        morceaux.append(zlib.decompress(corps[debut:]))
                        break
                    except zlib.error:
                        pass
        i += 12 + taille
    return b"\n".join(morceaux)


def _gif_hors_pixels(d):
    def sous_blocs(i):                               # suite de (taille, octets) terminée par une taille nulle
        contenu = b""
        while i < len(d) and d[i]:
            contenu += d[i + 1:i + 1 + d[i]]
            i += 1 + d[i]
        return contenu, i + 1

    def table(drapeaux):
        return 3 * 2 ** ((drapeaux & 7) + 1) if drapeaux & 0x80 else 0

    morceaux, i = [d[:6]], 13 + table(d[10])
    while i < len(d):
        if d[i] == 0x2C:                             # image : descripteur, table locale, puis pixels (ignorés)
            i += 10 + table(d[i + 9]) + 1
            _, i = sous_blocs(i)
        elif d[i] == 0x21:                           # extension : commentaire, application, texte
            contenu, i = sous_blocs(i + 2)
            morceaux.append(contenu)
        else:                                        # fin du GIF : ce qui suit n'est pas une image
            morceaux.append(d[i + 1:])
            break
    return b"\n".join(morceaux)


def _webp_hors_pixels(d):
    def morceaux(i, fin):                            # suite de (nom, taille, contenu complété à un octet pair)
        while i + 8 <= fin:
            nom, taille = d[i:i + 4], int.from_bytes(d[i + 4:i + 8], "little")
            if i + 8 + taille > fin:
                raise IndexError("morceau WebP tronqué")
            if nom == b"ANMF":                       # une image d'animation : 16 octets de réglages, puis ses morceaux
                yield from morceaux(i + 24, i + 8 + taille)
            elif nom not in (b"VP8 ", b"VP8L", b"ALPH"):     # tout sauf les pixels : Exif, XMP, profil, inconnus
                yield d[i + 8:i + 8 + taille]
            i += 8 + taille + taille % 2
    fin = min(len(d), 8 + int.from_bytes(d[4:8], "little"))
    return b"\n".join([d[:4], *morceaux(12, fin), d[fin:]])      # ce qui suit le fichier n'est pas une image


def _mp4_hors_pixels(d):
    morceaux, i = [], 0
    while i + 8 <= len(d):
        taille, genre, entete = int.from_bytes(d[i:i + 4], "big"), d[i + 4:i + 8], 8
        if taille == 1:
            taille, entete = int.from_bytes(d[i + 8:i + 16], "big"), 16
        elif taille == 0:
            taille = len(d) - i
        if taille < entete:
            morceaux.append(d[i:])
            break
        if genre != b"mdat":
            morceaux.append(d[i:i + taille])
        i += taille
    return b"\n".join(morceaux)


def _jpeg_hors_pixels(d):
    morceaux, i = [], 2
    while i + 2 <= len(d):
        if d[i] != 0xFF:                             # données d'un balayage : on saute au prochain marqueur
            i = d.find(b"\xff", i)
            if i < 0:
                break
            continue
        marqueur = d[i + 1]
        if marqueur == 0xD9:                         # fin de l'image : ce qui suit n'en fait pas partie
            morceaux.append(d[i + 2:])
            break
        if marqueur == 0xFF:                         # octet de remplissage
            i += 1
            continue
        if marqueur in (0x00, 0x01) or 0xD0 <= marqueur <= 0xD8:     # octet protégé ou marqueur sans contenu
            i += 2
            continue
        taille = int.from_bytes(d[i + 2:i + 4], "big")
        if taille < 2:
            raise IndexError("segment JPEG tronqué")
        if 0xE0 <= marqueur <= 0xEF or marqueur == 0xFE:             # APPn (JFIF, Exif, XMP, profil), commentaire
            morceaux.append(d[i + 4:i + 2 + taille])
        i += 2 + taille
    return b"\n".join(morceaux)


def hors_pixels(chemin):
    """Ce qui peut porter du texte lisible dans une image ou une vidéo : commentaires, auteur, logiciel, chemin
    d'origine. Les pixels compressés sont écartés, car trois lettres s'y retrouvent par hasard. Un format que le
    script ne sait pas découper est rendu en entier."""
    donnees = chemin.read_bytes()
    try:
        if donnees[:8] == b"\x89PNG\r\n\x1a\n":
            return _texte(_png_hors_pixels(donnees))
        if donnees[:6] in (b"GIF87a", b"GIF89a"):
            return _texte(_gif_hors_pixels(donnees))
        if donnees[:2] == b"\xff\xd8":
            return _texte(_jpeg_hors_pixels(donnees))
        if donnees[:4] == b"RIFF" and donnees[8:12] == b"WEBP":
            return _texte(_webp_hors_pixels(donnees))
        if donnees[4:8] == b"ftyp":
            return _texte(_mp4_hors_pixels(donnees))
    except IndexError:                               # fichier tronqué : on ne se fie pas au découpage
        pass
    return _texte(donnees)


def examiner(texte, origine, prives, binaire=False, metadonnees=None):
    """`metadonnees` : pour un binaire, le texte hors pixels, où l'on cherche aussi les termes courts."""
    alertes = []
    bas, bas_meta = texte.lower(), (metadonnees or "").lower()
    for terme in prives:
        position = bas.find(terme) if metadonnees is None or len(terme) >= TERME_LONG else -1
        if position >= 0 or terme in bas_meta:
            alertes.append((origine, texte.count("\n", 0, max(position, 0)) + 1, "terme privé",
                            "(terme de la liste privée)"))
    if binaire:                      # dans un binaire, les motifs génériques ne donnent que du bruit
        return alertes
    for numero, ligne in enumerate(texte.splitlines(), 1):
        for nom, motif in MOTIFS.items():
            for trouve in motif.finditer(ligne):
                tolere = TOLERES.get(nom)
                if tolere and tolere.search(ligne):
                    continue
                alertes.append((origine, numero, nom, trouve.group(0)[:60]))
    return alertes


def examiner_message(texte, prives):
    """Le message d'un commit est aussi public que les fichiers. Les lignes d'aide que git y laisse (elles
    commencent par #) ne font pas partie du message."""
    return examiner("\n".join(ligne for ligne in texte.splitlines() if not ligne.startswith("#")),
                    "message du commit", prives)


def conclure(alertes, bilan):
    for origine, numero, nom, extrait in alertes:
        print(f"ALERTE {origine}:{numero} : {nom} : {extrait}")
    print(f"{bilan}; {len(alertes)} alerte(s)")
    sys.exit(1 if alertes else 0)


def fichiers_du_depot():
    sortie = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=RACINE, capture_output=True,
                            check=True).stdout.decode()
    return [RACINE / f for f in sortie.split("\0") if f and (RACINE / f).is_file()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--historique", action="store_true", help="examiner aussi tout l'historique git")
    ap.add_argument("--message", help="n'examiner que ce fichier : le message d'un commit (crochet « commit-msg »)")
    a = ap.parse_args()
    prives, alertes = termes_prives(), []
    if a.message:
        conclure(examiner_message(Path(a.message).read_text(errors="replace"), prives),
                 f"message du commit examiné; {len(prives)} termes privés")
    fichiers = fichiers_du_depot()
    for chemin in fichiers:
        relatif = str(chemin.relative_to(RACINE))
        alertes += examiner(relatif, f"(nom de fichier) {relatif}", prives)
        if chemin.name == "verifier_secrets.py" or relatif == "LICENSE":
            alertes += examiner(lire(chemin), relatif, prives, binaire=True)   # motifs décrits ici, pas des secrets
            continue
        binaire = chemin.suffix.lower() in BINAIRES
        alertes += examiner(lire(chemin), relatif, prives, binaire=binaire,
                            metadonnees=hors_pixels(chemin) if binaire else None)
    if a.historique:
        journal = subprocess.run(["git", "log", "--all", "-p", "--no-color", "--format=commit %H%n%an <%ae>%n%cn <%ce>%n%B"],
                                 cwd=RACINE, capture_output=True, check=True).stdout.decode("utf-8", errors="replace")
        # le fichier du script lui-même contient les motifs : on ne garde de l'historique que les termes privés,
        # les clés et les chemins personnels, qui n'ont aucune raison d'y être
        for origine, numero, nom, extrait in examiner(journal, "historique git", prives):
            if nom in ("terme privé", "clé privée", "chemin personnel", "jeton Hugging Face", "jeton GitHub", "clé AWS"):
                alertes.append((origine, numero, nom, extrait))
    conclure(alertes, f"{len(fichiers)} fichiers examinés{', historique compris' if a.historique else ''}; "
                      f"{len(prives)} termes privés")


if __name__ == "__main__":
    main()
