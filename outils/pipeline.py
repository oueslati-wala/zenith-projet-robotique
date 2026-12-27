"""Pipeline de verification EcoSort en une commande (depuis la racine du depot) :

  python outils/pipeline.py              tests + evaluation + test en flux + figures  (environ 1 min)
  python outils/pipeline.py --compiler   + compilation des sketches (Flash / RAM), si arduino-cli est installe

Resultats : docs/mesures.json et docs/figures/*.png. Ce sont les valeurs reprises dans le cahier des charges et
le rapport. Un code de sortie non nul signale un test en echec.

A savoir : les 400 images de simulation_pygame/images viennent des jeux publics ayant servi au modele (certaines
ont pu etre vues a l'entrainement). La justesse officielle (O1) reste celle du notebook, sur le jeu de test separe.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM, DOCS = os.path.join(ROOT, "simulation_pygame"), os.path.join(ROOT, "docs")
sys.path[:0] = [SIM, os.path.join(ROOT, "outils")]
import ecosort_sim as sim          # noqa: E402

SEUIL = sim.DEFAULT_THRESHOLD
OBJETS_10_MIN = 60                 # hypothese d'usage : un dechet toutes les 10 s


# ------------------------------------------------------------ modele dans la chaine simulee
def bilan(verite, probs, seuil):
    """Memes definitions que le panneau « Mesures » du simulateur."""
    conf, pred = probs.max(1), probs.argmax(1)
    dec = np.where(conf >= seuil, pred, sim.UNK)
    connu = verite != sim.UNK
    return {"bien_tries": float((dec == verite)[connu].mean()),
            "connus_mauvaise_poubelle": float(((dec != verite) & (dec != sim.UNK))[connu].mean()),
            "connus_rejetes": float((dec == sim.UNK)[connu].mean()),
            "inconnus_rejetes": float((dec == sim.UNK)[~connu].mean())}


def evaluer(modele):
    """Les 400 images du dossier images/, une fois chacune."""
    connus, inconnus = sim.load_images(os.path.join(SIM, "images"))
    objets, rng = connus + inconnus, np.random.default_rng(0)
    entrees = [sim.make_frames(p, False, False, False, rng)[0] for p, _, _ in objets]
    verite = np.array([v for _, v, _ in objets])
    sorties = [modele.predict(x) for x in entrees]
    probs, t = np.array([p for p, _ in sorties]), np.array([d for _, d in sorties])
    m = verite != sim.UNK
    res = {"images_connues": int(m.sum()), "images_inconnues": int((~m).sum()),
           "justesse_sans_rejet": float((probs[m].argmax(1) == verite[m]).mean()),
           "seuil": SEUIL, "avec_rejet": bilan(verite, probs, SEUIL),
           "par_seuil": {f"{s:.2f}": bilan(verite, probs, s) for s in (0.5, 0.6, 0.7, 0.8, 0.9)},
           "inference_pc_ms": {"moyenne": float(t.mean()), "p95": float(np.percentile(t, 95))}}
    return res, entrees, verite, probs


def baseline(entrees, verite):
    """Reference simple : histogramme de couleurs (3 x 16 cases) + regression logistique, validation croisee 5 plis."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = verite != sim.UNK
    X = np.array([np.concatenate([np.histogram(x[..., c], 16, (0, 256))[0] for c in range(3)]) / 9216
                  for x, ok in zip(entrees, m) if ok])
    s = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1)), X, verite[m],
                        cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="balanced_accuracy")
    return {"methode": "histogramme RGB 3x16 + regression logistique", "images": int(m.sum()), "parametres": 48 * 4 + 4,
            "justesse_equilibree_cv5": float(s.mean()), "ecart_type": float(s.std())}


# ------------------------------------------------------------ fausses actions en continu
def flux_zone_vide(minutes=10, fps=15):
    """10 min de camera devant une zone vide (bruit du capteur, lumiere qui varie de +-15 %) :
    nombre de fois ou le capteur de presence de la simulation declencherait un tri."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:96, 0:96]
    fond = np.stack([150 + 30 * x / 96, 145 + 25 * y / 96, np.full((96, 96), 140.0)], axis=-1)
    p, n, dedans = sim.PresenceSensor(), 0, False
    total = minutes * 60 * fps
    for i in range(total):
        lum = 1 + 0.15 * np.sin(2 * np.pi * i / (total / 3))
        img = np.clip(fond * lum + rng.normal(0, 6, fond.shape), 0, 255).astype(np.uint8)
        d, _ = p.update(img)
        proche = d is not None and d < sim.TRIGGER_CM
        n += proche and not dedans
        dedans = proche
    return {"minutes": minutes, "images": total, "declenchements": int(n)}


def flux_objets(verite, probs, repetitions=2000):
    """10 min d'usage : 60 objets dont 25 % hors categories ; couvercles ouverts a tort (moyenne et p95)."""
    rng, res = np.random.default_rng(0), {}
    c, i = np.flatnonzero(verite != sim.UNK), np.flatnonzero(verite == sim.UNK)
    for s in (0.70, 0.80, 0.90):
        dec = np.where(probs.max(1) >= s, probs.argmax(1), sim.UNK)
        faux = (dec != sim.UNK) & (dec != verite)
        inc = rng.random((repetitions, OBJETS_10_MIN)) < 0.25
        tir = np.where(inc, rng.choice(i, inc.shape), rng.choice(c, inc.shape))
        n = faux[tir].sum(1)
        res[f"{s:.2f}"] = {"moyenne": float(n.mean()), "p95": float(np.percentile(n, 95)),
                           "dont_dechets_connus": float((faux[tir] & ~inc).sum(1).mean())}
    return {"objets": OBJETS_10_MIN, "part_inconnus": 0.25, "ouvertures_a_tort_par_seuil": res}


# ------------------------------------------------------------ jeu de test du notebook
def resultats_notebook():
    """Matrice de confusion et rappels affiches par « robotique (9).ipynb » (2 371 images de test separees)."""
    with open(os.path.join(ROOT, "robotique (9).ipynb"), encoding="utf-8") as f:
        t = "".join("".join(o.get("text", [])) for c in json.load(f)["cells"] for o in c.get("outputs", []))
    cm = [[int(v) for v in re.search(rf"^vrai {c}\s+([\d ]+)$", t, re.M).group(1).split()] for c in sim.CLASSES]
    rap = {n: [float(v) for v in re.findall(r"([\d.]+) %", re.search(rf"Rappel \({n}\) : (.*)", t).group(1))]
           for n in ("photos réelles", "images web")}
    return {"confusion": cm, "rappel": rap}


# ------------------------------------------------------------ compilation
def compiler():
    cli = os.environ.get("ARDUINO_CLI") or shutil.which("arduino-cli") or \
        r"C:\Program Files\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe"
    if not os.path.exists(cli):
        return {"erreur": "arduino-cli introuvable (variable ARDUINO_CLI)"}
    # ARDUINO_CONFIG : configuration arduino-cli a part, facultative, pour l'ESP32 seulement
    conf = ["--config-file", os.environ["ARDUINO_CONFIG"]] if os.environ.get("ARDUINO_CONFIG") else []
    # Servo.h : bibliotheque integree de l'IDE Arduino, que arduino-cli ne cherche pas tout seul
    ide = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Arduino15", "libraries")
    integrees = ["--libraries", ide] if os.path.isdir(ide) else []
    s3 = "esp32:esp32:esp32s3:PSRAM=opi,PartitionScheme=huge_app,FlashSize=16M"
    res = {}
    for nom, fqbn, options in [("esp32s3_ecosort", s3, conf),
                               ("uno_servo_controller", "arduino:avr:uno", integrees)]:
        r = subprocess.run([cli, "compile", *options, "-b", fqbn, "--json", os.path.join(ROOT, nom)],
                           capture_output=True, encoding="utf-8", errors="replace")
        try:
            tailles = json.loads(r.stdout)["builder_result"]["executable_sections_size"]
            res[nom] = {x["name"]: {"octets": x["size"], "max": x["max_size"]} for x in tailles}
        except (ValueError, KeyError, TypeError):
            res[nom] = {"erreur": (r.stderr or r.stdout)[-600:]}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compiler", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(os.path.join(DOCS, "figures"), exist_ok=True)

    print("1/4 Tests automatiques", flush=True)
    code = subprocess.run([sys.executable, "-m", "pytest", os.path.join(ROOT, "tests"), "-q"], cwd=ROOT).returncode

    print("2/4 Evaluation et test en flux", flush=True)
    chemin = os.path.join(DOCS, "mesures.json")
    ancien = {}
    if os.path.exists(chemin):
        with open(chemin, encoding="utf-8") as f:
            ancien = json.load(f)
    with open(os.path.join(ROOT, "esp32s3_ecosort", "model_card.json"), encoding="utf-8") as f:
        carte = json.load(f)
    ev, entrees, verite, probs = evaluer(sim.Model(os.path.join(SIM, "ecosort_int8.tflite")))
    m = {"modele": carte["version"], "tests_ok": code == 0, "simulation": ev, "baseline": baseline(entrees, verite),
         "flux_zone_vide": flux_zone_vide(), "flux_objets": flux_objets(verite, probs), "notebook": resultats_notebook()}

    print("3/4 Compilation" + ("" if a.compiler else " : ignoree (option --compiler), mesures precedentes gardees"), flush=True)
    m["compilation"] = compiler() if a.compiler else ancien.get("compilation")
    with open(chemin, "w", encoding="utf-8", newline="\n") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)

    print("4/4 Figures", flush=True)
    import figures
    figures.tout(m, carte, os.path.join(DOCS, "figures"))
    print(json.dumps({k: v for k, v in m.items() if k != "notebook"}, ensure_ascii=False, indent=1))
    if a.compiler and any("erreur" in v for v in ([m["compilation"]] + list(m["compilation"].values()))):
        code = code or 1
    sys.exit(code)


if __name__ == "__main__":
    main()
