"""Poste d'inspection dans le navigateur : l'écran annoté en direct (flux MJPEG), les dernières pièces du journal
et, pour chaque pièce signalée, la décision de l'inspecteur. Bibliothèque standard seulement.

Le serveur n'écoute que sur la machine locale. C'est une démonstration : pas d'authentification, pas de chiffrement.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><title>VigieLigne · poste d'inspection</title>
<style>
 body{margin:0;background:#101218;color:#e8eaee;font:15px/1.4 system-ui,sans-serif}
 main{display:grid;grid-template-columns:minmax(0,3fr) minmax(320px,1fr);gap:16px;padding:16px}
 img{width:100%;border:1px solid #3a3e48}
 h1{font-size:18px;margin:0 0 8px} table{border-collapse:collapse;width:100%}
 td,th{padding:6px 8px;border-bottom:1px solid #3a3e48;text-align:left;font-variant-numeric:tabular-nums}
 .OK{color:#2ecc71}.NOK{color:#ff5a5a}.NON_CONCLUANT{color:#ffaa00}
 button{background:#2a2e38;color:#e8eaee;border:1px solid #5a606c;border-radius:4px;padding:3px 8px;cursor:pointer}
 button:hover{background:#3a3e48} small{color:#969ca8}
 @media (max-width:900px){main{grid-template-columns:1fr}}
</style></head><body><main>
<section><h1>Flux annoté</h1><img src="/flux.mjpg" alt="Écran du poste d'inspection, mis à jour en direct"></section>
<section><h1>Dernières pièces</h1><p id="bilan"><small>en attente…</small></p>
<table><thead><tr><th>Nº</th><th>Verdict</th><th>Score</th><th>Défaut</th><th>Inspecteur</th></tr></thead>
<tbody id="pieces"></tbody></table></section></main>
<script>
const libelles = {OK: "OK", NOK: "NOK", NON_CONCLUANT: "non concluant"};
const types = {fente_brisee: "fente brisée", vis_manquante: "vis manquante", marque_encre: "marque d'encre"};
async function corriger(numero, verdict) {
  await fetch("/corriger", {method: "POST", headers: {"Content-Type": "application/json"},
                            body: JSON.stringify({numero, verdict})});
  rafraichir();
}
function cellule(texte, classe) {
  const td = document.createElement("td"); td.textContent = texte; if (classe) td.className = classe; return td;
}
let dernier = "";
async function rafraichir() {
  const texte = await (await fetch("/pieces.json")).text();
  if (texte === dernier) return;            // rien de neuf : on ne redessine pas (un bouton redessiné perd son clic)
  dernier = texte;
  const r = JSON.parse(texte);
  document.getElementById("bilan").textContent =
    Object.entries(r.bilan).map(([v, n]) => `${libelles[v] || v} : ${n}`).join(" · ") || "aucune pièce pour l'instant";
  const corps = document.getElementById("pieces"); corps.replaceChildren();
  for (const p of r.pieces) {
    const tr = document.createElement("tr");
    tr.append(cellule(p.numero), cellule(libelles[p.verdict] || p.verdict, p.verdict),
              cellule(p.score == null ? "—" : p.score.toFixed(2).replace(".", ",")),
              cellule(types[p.type_defaut] || p.type_defaut || "—"));
    const td = document.createElement("td");
    if (p.verdict_inspecteur) td.textContent = "confirmé " + (libelles[p.verdict_inspecteur] || p.verdict_inspecteur);
    else if (p.verdict !== "OK") for (const v of ["NOK", "OK"]) {
      const b = document.createElement("button"); b.textContent = v === "NOK" ? "défaut confirmé" : "fausse alerte";
      b.onclick = () => corriger(p.numero, v); td.append(b, " ");
    }
    tr.append(td); corps.append(tr);
  }
}
setInterval(rafraichir, 1000); rafraichir();
</script></body></html>
"""


class Diffuseur:
    """La dernière image JPEG de l'écran, partagée entre le fil qui dessine et les navigateurs qui regardent."""

    def __init__(self):
        self._etat, self.jpeg, self.rang = threading.Condition(), None, 0

    def publier(self, jpeg):
        with self._etat:
            self.jpeg, self.rang = jpeg, self.rang + 1
            self._etat.notify_all()

    def attendre(self, rang_vu, attente=1.0):
        with self._etat:
            if self.rang == rang_vu:
                self._etat.wait(attente)
            return self.rang, self.jpeg


def demarrer_serveur(diffuseur, journal, port=8765, hote="127.0.0.1"):
    """Lance le serveur dans un fil démon et le renvoie (serveur.shutdown() pour l'arrêter)."""

    class Requetes(BaseHTTPRequestHandler):
        def _repondre(self, code, type_contenu, corps):
            self.send_response(code)
            self.send_header("Content-Type", type_contenu)
            self.send_header("Content-Length", str(len(corps)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(corps)

        def do_GET(self):
            if self.path == "/":
                self._repondre(200, "text/html; charset=utf-8", PAGE.encode())
            elif self.path == "/pieces.json":
                donnees = {"pieces": journal.pieces(15), "bilan": journal.bilan()} if journal else {"pieces": [], "bilan": {}}
                self._repondre(200, "application/json", json.dumps(donnees).encode())
            elif self.path == "/flux.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=image")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                rang = -1
                try:
                    while True:
                        rang, jpeg = diffuseur.attendre(rang)
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--image\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self._repondre(404, "text/plain; charset=utf-8", "introuvable".encode())

        def do_POST(self):
            if self.path != "/corriger" or journal is None:
                return self._repondre(404, "text/plain; charset=utf-8", "introuvable".encode())
            try:
                demande = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 1000)))
                numero, verdict = int(demande["numero"]), str(demande["verdict"])
            except (ValueError, KeyError, TypeError):
                return self._repondre(400, "text/plain; charset=utf-8", "demande invalide".encode())
            if verdict not in ("OK", "NOK") or not journal.corriger(numero, verdict):
                return self._repondre(400, "text/plain; charset=utf-8", "demande invalide".encode())
            self._repondre(200, "application/json", b"{}")

        def log_message(self, *arguments):      # pas de journal d'accès dans le terminal
            pass

    serveur = ThreadingHTTPServer((hote, port), Requetes)
    serveur.daemon_threads = True
    threading.Thread(target=serveur.serve_forever, daemon=True).start()
    return serveur
