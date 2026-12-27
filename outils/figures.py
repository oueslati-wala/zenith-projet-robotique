"""Figures du rapport : schemas (architecture, cablage, deroulement d'un tri) et graphiques de resultats.
Appele par pipeline.py. Les valeurs viennent de model_card.json, du notebook et des mesures du pipeline."""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.patches import FancyBboxPatch            # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENCRE, GRIS, GRILLE, AXE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLEU, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
MARINE, FOND = "#1F4E79", "#EDF3F8"
NOMS = ["plastique", "papier", "métal", "organique"]
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": ENCRE,
                     "axes.labelcolor": GRIS, "xtick.color": GRIS, "ytick.color": GRIS, "axes.edgecolor": AXE,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
                     "axes.titlelocation": "left", "axes.axisbelow": True})


def _enregistrer(fig, dossier, nom):
    fig.savefig(os.path.join(dossier, nom), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------ schemas
def _toile(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    return fig, ax


def _bloc(ax, x, y, w, h, titre, texte="", bord=MARINE, fond=FOND):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fond, ec=bord, lw=1.4))
    if texte:
        ax.text(x + w / 2, y + h - 0.2, titre, ha="center", va="center", weight="bold", color=bord, size=9.5)
        ax.text(x + w / 2, y + (h - 0.3) / 2, texte, ha="center", va="center", size=8, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, titre, ha="center", va="center", weight="bold", color=bord, size=9.5)


def _fleche(ax, a, b, texte="", dx=0, dy=0.12, couleur=GRIS, style="-", ha="center"):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=couleur, lw=1.3, ls=style, shrinkA=0, shrinkB=0))
    if texte:
        ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, texte, ha=ha, va="center", size=7.5, color=GRIS)


def architecture(d):
    fig, ax = _toile(10, 5.3)
    ax.text(0.1, 5.1, "SUR LA CARTE (aucun réseau)", size=8.5, color="#00736a", weight="bold")
    ax.add_patch(FancyBboxPatch((2.35, 2.75), 5.2, 2.15, boxstyle="round,pad=0,rounding_size=0.1", fc="none",
                                ec="#00736a", lw=1.2, ls="--"))
    ax.text(4.95, 4.72, "ESP32-S3 (PSRAM) – firmware esp32s3_ecosort", ha="center", size=8, color="#00736a")
    _bloc(ax, 0.1, 3.95, 1.75, 0.85, "HC-SR04", "présence < 15 cm\n3 mesures stables")
    _bloc(ax, 0.1, 2.85, 1.75, 0.85, "OV2640", "image 96×96\nRGB565")
    _bloc(ax, 2.5, 3.0, 1.45, 1.5, "Prétraitement", "RGB565 → RGB\n→ int8\n(table de 256)")
    _bloc(ax, 4.2, 3.0, 1.55, 1.5, "Modèle int8", "MobileNetV2 α=0,5\nTFLite Micro\n4 classes")
    _bloc(ax, 6.0, 3.0, 1.4, 1.5, "Décision", "confiance ≥ 0,70\nsinon\n« Inconnu »", "#B4501A", "#FDF1EA")
    _bloc(ax, 8.05, 3.95, 1.85, 0.85, "4 servos SG90", "un couvercle\npar poubelle", "#2E7D32", "#EDF6EE")
    _bloc(ax, 8.05, 2.85, 1.85, 0.85, "5 LED + port série", "EVT, HEALTH\n(surveillance)", "#2E7D32", "#EDF6EE")
    _fleche(ax, (1.85, 4.35), (2.5, 4.0)); _fleche(ax, (1.85, 3.3), (2.5, 3.5))
    _fleche(ax, (3.95, 3.75), (4.2, 3.75)); _fleche(ax, (5.75, 3.75), (6.0, 3.75))
    _fleche(ax, (7.4, 4.0), (8.05, 4.35)); _fleche(ax, (7.4, 3.5), (8.05, 3.3))
    ax.plot([0.1, 9.9], [2.42, 2.42], color=AXE, lw=0.8)
    ax.text(0.1, 2.18, "SUR LE PC (préparation, simulation, démonstration)", size=8.5, color=MARINE, weight="bold")
    _bloc(ax, 0.1, 0.55, 2.1, 1.3, "Entraînement", "notebook Kaggle\n3 jeux publics\nfloat → int8")
    _bloc(ax, 2.75, 0.55, 2.0, 1.3, "Export C", "model_data.h\ntest_images.h\nmodel_card.json")
    _bloc(ax, 5.3, 0.55, 2.0, 1.3, "Simulation Pygame", "même .tflite int8\nPC ou téléphone\ncomme caméra")
    _bloc(ax, 7.9, 0.55, 2.0, 1.3, "Arduino Uno", "4 servos par USB\n(démo sans\nESP32-S3)", "#2E7D32", "#EDF6EE")
    _fleche(ax, (2.2, 1.2), (2.75, 1.2)); _fleche(ax, (4.75, 1.2), (5.3, 1.2)); _fleche(ax, (7.3, 1.2), (7.9, 1.2))
    _fleche(ax, (3.75, 1.85), (4.9, 3.0), "modèle embarqué", dx=-0.75, dy=0)
    _enregistrer(fig, d, "fig1_architecture.png")


def cablage(d):
    """Lu dans config.h : le schema suit toujours les broches du firmware."""
    with open(os.path.join(ROOT, "esp32s3_ecosort", "config.h"), encoding="utf-8") as f:
        bloc = f.read().split("#if defined(BOARD_ESP32S3_EYE_OR_FREENOVE)")[1].split("#elif")[0]
    b = dict(re.findall(r"#define PIN_(\w+)\s+(\d+)", bloc))
    fig, ax = _toile(10, 6)
    _bloc(ax, 4.0, 0.5, 2.0, 5.0, "ESP32-S3", "carte caméra\nESP32-S3-EYE /\nFreenove WROOM CAM\n\nOV2640 intégrée\n(nappe)", "#00736a", "#E6F4F2")
    coul = ["#D9A300", "#2F6FC4", "#75808C", "#5B8E32"]
    for i, (n, c) in enumerate(zip(NOMS, coul)):
        y, cle = 4.75 - i * 0.95, ["PLASTIQUE", "PAPIER", "METAL", "ORGANIQUE"][i]
        _bloc(ax, 7.9, y, 2.0, 0.65, f"Servo {n}", "SG90 – signal PWM", c, "white")
        ax.plot([6.0, 7.9], [y + 0.32] * 2, color="#E08A00", lw=1.5)
        ax.text(6.08, y + 0.44, f"GPIO {b['SERVO_' + cle]}", size=8)
    _bloc(ax, 7.9, 0.45, 2.0, 1.05, "Alimentation 5 V", "externe, ≥ 2 A\n5 V → V+ des 4 servos", "#C62828", "#FDECEC")
    ax.plot([6.0, 7.9], [0.9, 0.9], color=ENCRE, lw=1.5)
    ax.text(6.95, 1.02, "GND commun", size=8, ha="center")
    _bloc(ax, 0.1, 4.3, 1.9, 1.2, "HC-SR04", "VCC = 5 V\nGND commun")
    ax.plot([2.0, 4.0], [5.2, 5.2], color="#E08A00", lw=1.5)
    ax.text(3.92, 5.3, f"TRIG  GPIO {b['TRIG']}", size=8, ha="right")
    ax.plot([2.0, 4.0], [4.6, 4.6], color="#7B4FB5", lw=1.5)
    ax.text(3.92, 4.7, f"ECHO  GPIO {b['ECHO']}", size=8, ha="right")
    ax.add_patch(FancyBboxPatch((2.12, 4.5), 0.42, 0.2, boxstyle="square,pad=0", fc="white", ec=ENCRE, lw=1.1, zorder=3))
    ax.text(2.33, 4.6, "1 kΩ", size=7, ha="center", va="center", zorder=4)
    ax.plot([2.72, 2.72], [4.6, 3.6], color="#7B4FB5", lw=1.3)
    ax.add_patch(FancyBboxPatch((2.5, 3.95), 0.44, 0.2, boxstyle="square,pad=0", fc="white", ec=ENCRE, lw=1.1, zorder=3))
    ax.text(2.72, 4.05, "2 kΩ", size=7, ha="center", va="center", zorder=4)
    ax.text(2.72, 3.48, "GND", size=7.5, ha="center", va="center")
    ax.text(3.02, 3.95, "pont diviseur\n5 V → 3,3 V", size=7.5, color="#C62828", va="center")
    for i, n in enumerate(["PLASTIQUE", "PAPIER", "METAL", "ORGANIQUE", "INCONNU"]):
        y = 2.75 - i * 0.5
        nom, c = (["plastique", "papier", "métal", "organique", "inconnu"][i], (coul + ["#C62828"])[i])
        ax.plot([1.35, 4.0], [y, y], color="#2E7D32", lw=1.3)
        ax.add_patch(plt.Circle((1.35, y), 0.12, fc=c, ec=ENCRE, lw=0.8, zorder=3))
        ax.add_patch(FancyBboxPatch((1.95, y - 0.09), 0.5, 0.18, boxstyle="square,pad=0", fc="white", ec=ENCRE, lw=1, zorder=3))
        ax.text(2.2, y, "220 Ω", size=6.5, ha="center", va="center", zorder=4)
        ax.text(1.12, y, f"LED {nom}", size=8, ha="right", va="center")
        ax.text(3.92, y + 0.12, f"GPIO {b['LED_' + n]}", size=8, ha="right")
    ax.text(1.35, 0.42, "cathodes → GND", size=7.5, color=GRIS, ha="center")
    _enregistrer(fig, d, "fig2_cablage.png")


def deroulement(d):
    fig, ax = _toile(10, 3.9)
    R, V = ("#B4501A", "#FDF1EA"), ("#2E7D32", "#EDF6EE")
    _bloc(ax, 0.1, 2.4, 1.6, 1.0, "1. Attente", "ultrason toutes\nles 60 ms")
    _bloc(ax, 2.35, 2.4, 1.65, 1.0, "2. Capture", "stabilisation\n150 ms, 2 images")
    _bloc(ax, 4.65, 2.4, 1.6, 1.0, "3. Inférence", "modèle int8\n4 scores")
    _bloc(ax, 6.9, 2.4, 1.3, 1.0, "4. Rejet ?", "confiance\n≥ 0,70 ?", *R)
    _bloc(ax, 8.6, 2.4, 1.3, 1.0, "5a. Tri", "un couvercle\nouvert 3 s", *V)
    _bloc(ax, 6.75, 0.55, 1.6, 1.0, "5b. Inconnu", "LED rouge,\nrien ne s'ouvre", *R)
    _bloc(ax, 2.35, 0.55, 2.6, 1.0, "6. Réarmement", "attendre que la zone soit libre\n(> 20 cm) : pas de double tri")
    _fleche(ax, (1.7, 2.9), (2.35, 2.9), "< 15 cm\n×3", dy=0.32)
    _fleche(ax, (4.0, 2.9), (4.65, 2.9)); _fleche(ax, (6.25, 2.9), (6.9, 2.9))
    _fleche(ax, (8.2, 2.9), (8.6, 2.9), "oui"); _fleche(ax, (7.55, 2.4), (7.55, 1.55), "non", dx=0.2, dy=0)
    _fleche(ax, (6.75, 1.05), (4.95, 1.05))
    ax.plot([9.25, 9.25, 5.6, 5.6], [2.4, 0.25, 0.25, 1.05], color=GRIS, lw=1.3)
    ax.plot([2.35, 0.9], [1.05, 1.05], color=GRIS, lw=1.3)
    _fleche(ax, (0.9, 1.05), (0.9, 2.4))
    _enregistrer(fig, d, "fig3_deroulement.png")


# ------------------------------------------------------------ resultats
def _sorties_notebook():
    with open(os.path.join(ROOT, "robotique (9).ipynb"), encoding="utf-8") as f:
        return "".join("".join(o.get("text", [])) for c in json.load(f)["cells"] for o in c.get("outputs", []))


def apprentissage(d):
    """Journal d'entrainement du notebook : justesse par epoque, 3 phases a la suite."""
    L = re.findall(r"époque\s+(\d+)/\d+ \| perte [\d.]+ \| justesse\s+([\d.]+) % \| val perte [\d.]+ \| val justesse\s+([\d.]+) %",
                   _sorties_notebook())
    debuts = [i for i, l in enumerate(L) if l[0] == "1"] + [len(L)]
    x = range(1, len(L) + 1)
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    ax.plot(x, [float(l[1]) for l in L], color=BLEU, lw=2, label="Entraînement (images augmentées)")
    ax.plot(x, [float(l[2]) for l in L], color=ORANGE, lw=2, label="Validation")
    for a, b, n in zip(debuts, debuts[1:], ["tête", "dernier tiers", "réseau complet"]):
        ax.text((a + b) / 2 + 0.5, 57, n, ha="center", size=8.5, color=GRIS)
        if a:
            ax.axvline(a + 0.5, color=GRIS, lw=1, ls=":")
    ax.set(ylim=(55, 95), xlim=(0, len(L) + 1), xlabel="Époque (cumulée)", ylabel="Justesse (%)")
    ax.grid(axis="y", color=GRILLE, lw=0.8)
    ax.tick_params(length=0)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    _enregistrer(fig, d, "fig4_apprentissage.png")


def confusion(m, d):
    cm = m["notebook"]["confusion"]
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    pct = [[v / sum(l) * 100 for v in l] for l in cm]
    ax.imshow(pct, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#84b9f3", "#0f4a96"]), vmin=0, vmax=100)
    for i, l in enumerate(cm):
        for j, v in enumerate(l):
            ax.text(j, i, f"{v}\n{pct[i][j]:.1f} %".replace(".", ","), ha="center", va="center", size=9, color="white" if pct[i][j] > 55 else ENCRE)
    ax.set_xticks(range(4), NOMS); ax.set_yticks(range(4), NOMS)
    ax.set(xlabel="Classe prédite", ylabel="Vraie classe")
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    _enregistrer(fig, d, "fig7_confusion.png")


def rappel(m, d):
    r = m["notebook"]["rappel"]
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    for k, (n, c, l) in enumerate([("photos réelles", BLEU, "Photos réelles (703)"), ("images web", ORANGE, "Images web (1 668)")]):
        x = [i + (k - 0.5) * 0.34 for i in range(4)]
        ax.bar(x, r[n], 0.32, color=c, label=l)
        for a, v in zip(x, r[n]):
            ax.text(a, v + 1.2, f"{v:.1f}".replace(".", ","), ha="center", size=8.5)
    ax.set_xticks(range(4), NOMS); ax.set(ylim=(0, 108), ylabel="Rappel (%)")
    ax.grid(axis="y", color=GRILLE, lw=0.8); ax.tick_params(length=0)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    _enregistrer(fig, d, "fig8_rappel.png")


def seuil(d):
    t = _sorties_notebook()
    L = [[float(v) for v in x] for x in re.findall(r"^\s+(0\.\d0) \|\s+([\d.]+) % \|\s+([\d.]+) % \|\s+([\d.]+) %", t, re.M)]
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    for k, (n, c, x, dy, ha) in enumerate([("Déchets connus bien triés", BLEU, 0.705, 5, "left"),
                                           ("Mauvaise poubelle (connus)", ORANGE, 0.705, 5, "left"),
                                           ("Inconnus rejetés", AQUA, 0.705, -5, "left")], 1):
        ys = [l[k] for l in L]
        ax.plot([l[0] for l in L], ys, color=c, lw=2, marker="o", ms=6, mec="white", mew=1, label=n)
        ax.text(x, ys[2] + dy, f"{ys[2]:.1f} %".replace(".", ","), size=8.5, ha=ha, va="center")
    ax.axvline(0.7, color=GRIS, lw=1, ls=":")
    ax.text(0.705, 96, "seuil retenu", size=8.5, color=GRIS)
    ax.set(ylim=(0, 100), xlabel="Seuil de confiance", ylabel="% des objets")
    ax.set_xticks([l[0] for l in L], [f"{l[0]:.2f}".replace(".", ",") for l in L])
    ax.grid(axis="y", color=GRILLE, lw=0.8); ax.tick_params(length=0)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    _enregistrer(fig, d, "fig9_seuil.png")


def robustesse(carte, d):
    n = carte["split"]["photos_reelles_test"]                # justesse exacte (la carte arrondit a 4 decimales)
    r = sorted(((k, round(v * n) / n) for k, v in carte["robustness"].items()), key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    ax.barh([k for k, _ in r], [v * 100 for _, v in r], 0.6, color=BLEU)
    for i, (_, v) in enumerate(r):
        ax.text(80.5, i, f"{v * 100:.1f} %".replace(".", ","), va="center", ha="right", size=8.5, color="white")
    ax.axvline(85, color=ENCRE, lw=1, ls=":")
    ax.text(85, len(r) - 0.35, "cible O1 : 85 %", ha="center", size=8.5)
    ax.set(xlim=(0, 100), xlabel="Justesse int8, photos réelles de test (%)")
    ax.grid(axis="x", color=GRILLE, lw=0.8); ax.tick_params(length=0)
    _enregistrer(fig, d, "fig10_robustesse.png")


def tout(m, carte, d):
    architecture(d); cablage(d); deroulement(d)
    apprentissage(d); confusion(m, d); rappel(m, d); seuil(d); robustesse(carte, d)
