"""Export C du modele : ecosort_int8.tflite -> model_data.h + test_images.h (vecteurs de l'auto-test).

  python outils/export_c.py                  verifier que les en-tetes correspondent au .tflite
  python outils/export_c.py --ecrire FICHIER.tflite --version 4.1.0    deployer un nouveau modele

Le mode --ecrire recalcule les sorties attendues par Python (test « C = Python » du firmware) et copie les memes
fichiers dans esp32s3_ecosort/ et simulation_pygame/. Mettre ensuite model_card.json a jour (notebook).
"""
import argparse
import hashlib
import os
import re
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FW, SIM = os.path.join(ROOT, "esp32s3_ecosort"), os.path.join(ROOT, "simulation_pygame")
sys.path.insert(0, SIM)


def _texte(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _valeurs(bloc, dtype):
    return np.array(bloc.replace("\n", "").strip(", ").split(","), dtype=np.int16).astype(dtype)


def lire_modele(path):
    """Octets du tableau g_model de model_data.h."""
    return _valeurs(_texte(path).split("g_model[] = {", 1)[1].split("}", 1)[0], np.uint8).tobytes()


def lire_vecteurs(path):
    """(images int8 96x96x3, classes, sorties int8 attendues) de test_images.h."""
    t = _texte(path)
    images = [_valeurs(b, np.int8).reshape(96, 96, 3) for b in re.findall(r"test_img_\d+\[\] = \{(.*?)\}", t, re.S)]
    labels = [int(v) for v in re.search(r"TEST_LABELS\[\] = \{(.*?)\}", t).group(1).split(",")]
    lignes = re.findall(r"\{([-\d, ]+)\}", t.split("TEST_EXPECTED", 1)[1])
    return images, labels, np.array([[int(v) for v in l.split(",")] for l in lignes])


def executer_int8(modele, img):
    """Sortie int8 brute du modele pour une image deja quantifiee."""
    modele.it.set_tensor(modele.inp["index"], img[None])
    modele.it.invoke()
    return modele.it.get_tensor(modele.out["index"])[0].copy()


def ecrire(tflite, version):
    from ecosort_sim import Model
    with open(tflite, "rb") as f:
        blob = f.read()
    m = Model(tflite)
    entete, vecteurs = os.path.join(FW, "model_data.h"), os.path.join(FW, "test_images.h")
    t = _texte(entete)
    for motif, valeur in [(r'(MODEL_VERSION )".*?"', f'"{version}-{hashlib.sha256(blob).hexdigest()[:12]}"'),
                          (r"(MODEL_IN_SCALE )\S+", f"{m.in_s:.8f}f"), (r"(MODEL_IN_ZP )\S+", str(m.in_zp)),
                          (r"(MODEL_OUT_SCALE )\S+", f"{m.out_s:.8f}f"), (r"(MODEL_OUT_ZP )\S+", str(m.out_zp)),
                          (r"(g_model_len = )\d+", str(len(blob)))]:
        t = re.sub(motif, lambda x: x.group(1) + valeur, t, count=1)
    v = [str(b) for b in blob]
    lignes = ",\n".join(",".join(v[i:i + 24]) for i in range(0, len(v), 24))
    t = t.split("g_model[] = {", 1)[0] + "g_model[] = {\n" + lignes + "\n};\n"
    images, _, _ = lire_vecteurs(vecteurs)
    attendu = ", ".join("{" + ", ".join(map(str, executer_int8(m, i))) + "}" for i in images)
    tv = _texte(vecteurs).split("const int8_t TEST_EXPECTED", 1)[0]
    with open(vecteurs, "w", encoding="utf-8", newline="\n") as f:
        f.write(tv + f"const int8_t TEST_EXPECTED[][4] = {{{attendu}}};\n")
    with open(entete, "w", encoding="utf-8", newline="\n") as f:
        f.write(t)
    for dossier in (FW, SIM):
        cible = os.path.join(dossier, "ecosort_int8.tflite")
        if os.path.abspath(tflite) != cible:
            shutil.copyfile(tflite, cible)
    shutil.copyfile(entete, os.path.join(SIM, "model_data.h"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ecrire", metavar="TFLITE")
    ap.add_argument("--version")
    a = ap.parse_args()
    if a.ecrire:
        if not a.version:
            ap.error("--version est obligatoire avec --ecrire")
        ecrire(a.ecrire, a.version)
        print("En-tetes C ecrits. Verifier avec : python outils/pipeline.py")
    else:
        with open(os.path.join(FW, "ecosort_int8.tflite"), "rb") as f:
            ok = lire_modele(os.path.join(FW, "model_data.h")) == f.read()
        print("model_data.h =", "ecosort_int8.tflite : OK" if ok else "DIFFERENT du .tflite")
        sys.exit(not ok)
