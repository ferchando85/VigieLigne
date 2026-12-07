"""Dinomaly : reconstruire les descriptions d'un encodeur gelé à travers un goulot bruité.

Méthode de Guo et al., « Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection »
(CVPR 2025), écrite pour le projet d'après le code publié par ses auteurs (github.com/guojiajeremy/Dinomaly,
Copyright 2025 Jia Guo, licence Apache-2.0) : mêmes couches, même perte, même optimiseur, mêmes réglages que leur
script pour une classe apprise à part (dinomaly_mvtec_sep.py). Les réglages sont lus dans le protocole, pas écrits
ici. Ce fichier est une œuvre dérivée de ce code, récrite et modifiée par Fernando Suárez Arce en 2026; il reste
sous Apache-2.0 (voir AVIS.md).

Le principe. Un encodeur gelé (DINOv2) décrit chaque zone de l'image. Un décodeur apprend à redonner ces
descriptions, sur des pièces conformes seulement, à partir d'une version brouillée par un abandon (dropout). Devant
une zone qu'il n'a jamais apprise, il redonne mal : l'écart entre la description et sa reconstruction est le score
d'anomalie de la zone.

Deux différences avec le code des auteurs, dites dans le protocole (configs/branche_anomalies_dinomaly.toml) :
l'encodeur vient de timm (les mêmes poids publiés par Meta), ses couches intermédiaires étant lues par l'interface
publique de timm; et ses sorties sont calculées une fois par image, puis gardées (`condenser`), au lieu d'être
recalculées à chaque itération. L'encodeur est gelé et aucune augmentation n'est appliquée : le décodeur reçoit
les mêmes valeurs.

La première partie est la méthode. La seconde l'applique à la branche d'anomalies : apprendre le décodeur d'une
caméra, puis noter la pièce d'une image. La commande qui mesure est scripts/branche_anomalies_dinomaly.py.
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Goulot(nn.Module):
    """Le goulot bruité : deux couches denses, avec un abandon avant, entre et après."""

    def __init__(self, dimension, abandon, rapport=4):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dimension, dimension * rapport), nn.Linear(dimension * rapport, dimension)
        self.abandon = nn.Dropout(abandon)

    def forward(self, x):
        return self.abandon(self.fc2(self.abandon(F.gelu(self.fc1(self.abandon(x))))))


class AttentionLineaire(nn.Module):
    """Attention linéaire : son coût croît comme le nombre de zones, et elle ne peut pas se concentrer sur une seule
    zone, ce qui empêche le décodeur de recopier son entrée."""

    def __init__(self, dimension, tetes):
        super().__init__()
        self.tetes = tetes
        self.qkv, self.proj = nn.Linear(dimension, dimension * 3), nn.Linear(dimension, dimension)

    def forward(self, x):
        lot, n, c = x.shape
        q, k, v = self.qkv(x).reshape(lot, n, 3, self.tetes, c // self.tetes).permute(2, 0, 3, 1, 4)
        q, k = F.elu(q) + 1.0, F.elu(k) + 1.0
        kv = torch.einsum("...sd,...se->...de", k, v)
        z = 1.0 / torch.einsum("...sd,...d->...s", q, k.sum(dim=-2))
        x = torch.einsum("...de,...sd,...s->...se", kv, q, z)
        return self.proj(x.transpose(1, 2).reshape(lot, n, c))


class Bloc(nn.Module):
    """Un bloc du décodeur : attention linéaire, puis deux couches denses, chacune avec sa normalisation."""

    def __init__(self, dimension, tetes, rapport=4):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dimension, eps=1e-8), AttentionLineaire(dimension, tetes)
        self.norm2 = nn.LayerNorm(dimension, eps=1e-8)
        self.fc1, self.fc2 = nn.Linear(dimension, dimension * rapport), nn.Linear(dimension * rapport, dimension)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


def moyenne(tenseurs):
    return torch.stack(tenseurs, dim=1).mean(dim=1)


class Dinomaly(nn.Module):
    """L'encodeur gelé, le goulot et le décodeur. Seuls le goulot et le décodeur apprennent.

    `encodeur` : un ViT de timm. `couches` : les couches de l'encodeur que le décodeur doit redonner. `groupes` :
    les couches sont comparées par groupes (moyenne des couches du groupe), pas une à une."""

    def __init__(self, encodeur, couches, groupes, blocs, abandon):
        super().__init__()
        self.encodeur, self.couches, self.groupes = encodeur, list(couches), [list(g) for g in groupes]
        for parametre in encodeur.parameters():
            parametre.requires_grad_(False)
        dimension, tetes = encodeur.embed_dim, encodeur.blocks[0].attn.num_heads
        self.prefixe = encodeur.num_prefix_tokens          # jeton de classe et registres, en tête de la suite
        self.goulot = Goulot(dimension, abandon)
        self.decodeur = nn.ModuleList(Bloc(dimension, tetes) for _ in range(blocs))
        for module in self.appris().modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.01, a=-0.03, b=0.03)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        self.eval()

    def appris(self):
        """Ce qui apprend : le goulot et le décodeur."""
        return nn.ModuleList([self.goulot, self.decodeur])

    def train(self, mode=True):
        super().train(mode)
        self.encodeur.eval()                               # l'encodeur reste gelé, quoi qu'il arrive
        return self

    @torch.no_grad()
    def decrire(self, images):
        """Sorties des couches retenues de l'encodeur, une par couche : [lot, jetons, dimension], préfixe en tête."""
        sorties = self.encodeur.forward_intermediates(images, indices=self.couches, return_prefix_tokens=True,
                                                      norm=False, stop_early=True, output_fmt="NLC",
                                                      intermediates_only=True)
        return [torch.cat([prefixe, zones], dim=1) for zones, prefixe in sorties]

    def en_carte(self, jetons):
        """[lot, jetons, dimension] -> [lot, dimension, côté, côté], sans le préfixe."""
        zones = jetons[:, self.prefixe:, :]
        cote = math.isqrt(zones.shape[1])
        return zones.permute(0, 2, 1).reshape(zones.shape[0], -1, cote, cote).contiguous()

    def condenser(self, descriptions):
        """Tout ce que le décodeur et la perte lisent de l'encodeur : la moyenne de toutes les couches (l'entrée du
        goulot), puis la moyenne de chaque groupe (ce qu'il faut redonner). C'est ce qui est gardé par image."""
        return [moyenne(descriptions)] + [moyenne([descriptions[i] for i in g]) for g in self.groupes]

    def reconstruire(self, condense):
        """(cartes de l'encodeur, cartes du décodeur), une par groupe de couches."""
        x, sorties = self.goulot(condense[0]), []
        for bloc in self.decodeur:
            x = bloc(x)
            sorties.append(x)
        sorties = sorties[::-1]                            # le dernier bloc redonne la première couche
        return ([self.en_carte(c) for c in condense[1:]],
                [self.en_carte(moyenne([sorties[i] for i in g])) for g in self.groupes])

    def forward(self, images):
        return self.reconstruire(self.condenser(self.decrire(images)))


def part_des_zones_faciles(iteration, part_finale, montee):
    """Part des zones dont le gradient est atténué : elle monte de 0 à `part_finale` en `montee` itérations."""
    return min(part_finale * iteration / montee, part_finale)


def perte(encodeur, decodeur, part, facteur):
    """Distance cosinus entre les cartes de l'encodeur et celles du décodeur, moyenne des groupes. Les zones déjà
    bien redonnées (la part `part` la plus facile) voient leur gradient multiplié par `facteur` : le décodeur ne
    s'acharne pas sur elles, ce qui retient sa tendance à tout recopier, anomalies comprises."""
    total = 0.0
    for a, b in zip(encodeur, decodeur):
        a = a.detach()
        with torch.no_grad():
            distance = 1 - F.cosine_similarity(a, b).unsqueeze(1)
            gardees = int(distance.numel() * (1 - part))
            seuil = torch.sort(distance.reshape(-1), descending=True).values[gardees - 1]
            faciles = (distance < seuil).expand_as(b)
        total = total + torch.mean(1 - F.cosine_similarity(a.reshape(a.shape[0], -1), b.reshape(b.shape[0], -1)))
        b.register_hook(lambda gradient, faciles=faciles: torch.where(faciles, gradient * facteur, gradient))
    return total / len(encodeur)


class AdamWStable(torch.optim.Optimizer):
    """AdamW (variante AMSGrad) dont le pas est réduit quand la mise à jour d'un tenseur dépasse 1 en valeur
    quadratique moyenne : l'optimiseur du code des auteurs."""

    def __init__(self, parametres, pas, betas, recul_des_poids, epsilon):
        super().__init__(parametres, dict(lr=pas, betas=betas, weight_decay=recul_des_poids, eps=epsilon))

    @torch.no_grad()
    def step(self):
        for groupe in self.param_groups:
            beta1, beta2 = groupe["betas"]
            for p in groupe["params"]:
                if p.grad is None:
                    continue
                p.mul_(1 - groupe["lr"] * groupe["weight_decay"])
                etat = self.state[p]
                if not etat:
                    etat.update(pas=0, moyenne=torch.zeros_like(p), carres=torch.zeros_like(p),
                                carres_max=torch.zeros_like(p))
                etat["pas"] += 1
                etat["moyenne"].mul_(beta1).add_(p.grad, alpha=1 - beta1)
                etat["carres"].mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
                torch.maximum(etat["carres_max"], etat["carres"], out=etat["carres_max"])
                diviseur = (etat["carres_max"].sqrt() / math.sqrt(1 - beta2 ** etat["pas"])).add_(groupe["eps"])
                mise_a_jour = p.grad / diviseur
                echelle = max(1.0, float(mise_a_jour.norm(2)) / mise_a_jour.numel() ** 0.5)
                p.addcdiv_(etat["moyenne"], diviseur, value=-groupe["lr"] / (1 - beta1 ** etat["pas"]) / echelle)


def pas_d_apprentissage(iteration, iterations, depart, fin, echauffement):
    """Le pas à l'itération donnée (comptée de 0) : montée linéaire depuis 0, puis descente en cosinus."""
    if iteration < echauffement:
        return depart * iteration / (echauffement - 1) if echauffement > 1 else depart
    if iteration >= iterations:
        return fin
    avance = (iteration - echauffement) / (iterations - echauffement)
    return fin + 0.5 * (depart - fin) * (1 + math.cos(math.pi * avance))


def noyau_gaussien(cote, ecart_type):
    axe = torch.arange(cote, dtype=torch.float32) - (cote - 1) / 2
    noyau = torch.exp(-(axe[:, None] ** 2 + axe[None, :] ** 2) / (2 * ecart_type ** 2))
    return (noyau / noyau.sum()).view(1, 1, cote, cote)


def carte_d_anomalie(encodeur, decodeur, cote_entree, cote_carte, lissage):
    """Carte d'anomalie [lot, côté, côté] : 1 − similarité cosinus entre description et reconstruction, moyenne des
    groupes, agrandie à la taille de l'entrée, ramenée à `cote_carte`, puis lissée (noyau gaussien)."""
    cartes = [F.interpolate((1 - F.cosine_similarity(a, b)).unsqueeze(1), size=(cote_entree, cote_entree),
                            mode="bilinear", align_corners=True) for a, b in zip(encodeur, decodeur)]
    carte = torch.cat(cartes, dim=1).mean(dim=1, keepdim=True)
    carte = F.interpolate(carte, size=(cote_carte, cote_carte), mode="bilinear", align_corners=False)
    noyau = noyau_gaussien(lissage["noyau"], lissage["ecart_type"]).to(carte)
    return F.conv2d(carte, noyau, padding=lissage["noyau"] // 2)[:, 0]


# ---------------------------------------------------------------- la méthode dans la branche d'anomalies
def charger_encodeur(reglages, cote):
    """L'encodeur du protocole, avec ses poids publiés, à la taille d'entrée `cote`. timm télécharge les poids à la
    première mesure, dans le cache de Hugging Face."""
    import timm
    return timm.create_model(reglages["modele"], pretrained=True, img_size=cote, num_classes=0)


def preparer(carres, reglages):
    """Fenêtres BGR (uint8, carrées, déjà à la taille d'entrée) -> tenseur [lot, 3, côté, côté] normalisé."""
    lot = torch.from_numpy(np.stack([carre[..., ::-1] for carre in carres]).copy()).permute(0, 3, 1, 2).float() / 255
    moyenne_, ecart = (torch.tensor(reglages[cle]).view(1, 3, 1, 1) for cle in ("moyenne", "ecart_type"))
    return (lot - moyenne_) / ecart


def apprendre(modele, condenses, reglages, graine, appareil, suivre=None):
    """Apprend le goulot et le décodeur de `modele` avec les réglages du protocole (section « apprentissage »).

    `condenses` : les sorties de l'encodeur pour toutes les images conformes d'une caméra, telles que `condenser`
    les rend ([images, jetons, dimension] chacune), gardées sur le processeur. À chaque passe, les images sont
    tirées dans un ordre nouveau et le dernier lot, incomplet, est écarté, comme dans le script des auteurs.
    Renvoie le résumé de l'apprentissage. `suivre(itération, perte)` est appelée toutes les 100 itérations."""
    a, debut = reglages, time.time()
    hasard = torch.Generator().manual_seed(graine)
    torch.manual_seed(graine)                              # l'abandon du goulot
    optimiseur = AdamWStable(modele.appris().parameters(), pas=a["pas"], betas=tuple(a["betas"]),
                             recul_des_poids=a["recul_des_poids"], epsilon=a["epsilon"])
    images, lot = len(condenses[0]), min(a["lot"], len(condenses[0]))
    modele.train()
    iteration, pertes = 0, []
    while iteration < a["iterations"]:
        ordre = torch.randperm(images, generator=hasard)
        for depart in range(0, images - lot + 1, lot):
            choisies = ordre[depart:depart + lot]
            for groupe in optimiseur.param_groups:
                groupe["lr"] = pas_d_apprentissage(iteration, a["iterations"], a["pas"], a["pas_final"], a["echauffement"])
            encodeur, decodeur = modele.reconstruire([c[choisies].to(appareil) for c in condenses])
            valeur = perte(encodeur, decodeur, part_des_zones_faciles(iteration, a["part_des_zones_faciles"], a["montee"]),
                           a["facteur_des_zones_faciles"])
            optimiseur.zero_grad()
            valeur.backward()
            torch.nn.utils.clip_grad_norm_(modele.appris().parameters(), max_norm=a["norme_maximale_du_gradient"])
            optimiseur.step()
            pertes.append(valeur.item())
            iteration += 1
            if suivre and iteration % 100 == 0:
                suivre(iteration, sum(pertes[-100:]) / 100)
            if iteration >= a["iterations"]:
                break
    modele.eval()
    return {"images": images, "lot": lot, "iterations": iteration,
            "perte_des_100_premieres": round(sum(pertes[:100]) / len(pertes[:100]), 4),
            "perte_des_100_dernieres": round(sum(pertes[-100:]) / len(pertes[-100:]), 4),
            "duree_min": round((time.time() - debut) / 60, 1)}


def noter_la_piece(carte, masque, part, grille):
    """Une image : la carte d'anomalie de la fenêtre (côté, côté) et le masque de ses points situés dans la boîte de
    la pièce -> ce que la branche en retient.

    score : la moyenne de la part `part` des points les plus anormaux de la pièce (au moins un point), la règle des
    auteurs de la méthode, restreinte à la pièce. zone : la case (ligne, colonne) de la grille de l'encodeur où
    se trouve le point le plus anormal. carte_des_zones : (grille, grille), le point le plus anormal de chaque
    case, NaN hors de la pièce : la zone la plus anormale y est la même. points_du_score : (grille, grille), le
    nombre de points qui font le score dans chaque case."""
    cote = carte.shape[0]
    lignes, colonnes = np.nonzero(masque)
    valeurs = carte[lignes, colonnes]
    retenus = np.argsort(-valeurs, kind="stable")[:max(1, int(len(valeurs) * part))]
    cases = (lignes * grille // cote, colonnes * grille // cote)
    carte_des_zones = np.full((grille, grille), -np.inf, np.float32)
    np.maximum.at(carte_des_zones, cases, valeurs)
    carte_des_zones[np.isinf(carte_des_zones)] = np.nan
    points_du_score = np.zeros((grille, grille), np.int64)
    np.add.at(points_du_score, (cases[0][retenus], cases[1][retenus]), 1)
    premier = retenus[0]
    return {"score": float(valeurs[retenus].mean()), "zone": (int(cases[0][premier]), int(cases[1][premier])),
            "carte_des_zones": carte_des_zones, "points_du_score": points_du_score}
