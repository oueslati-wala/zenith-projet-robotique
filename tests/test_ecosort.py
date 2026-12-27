"""Tests automatiques EcoSort.   Lancement, depuis la racine du depot :  python -m pytest tests -q

Ils verifient, sans carte ni camera, que :
  - le modele embarque (model_data.h) est bien le .tflite evalue en Python ;
  - les vecteurs de l'auto-test du firmware sont ceux que Python calcule (reference du test « C = Python ») ;
  - les constantes sont les memes partout (classes, seuil de rejet, versions, distance) ;
  - les cas limites et le comportement de securite du simulateur sont corrects.
"""
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "simulation_pygame")
FW = os.path.join(ROOT, "esp32s3_ecosort")
sys.path[:0] = [SIM, os.path.join(ROOT, "outils")]

import ecosort_sim as sim          # noqa: E402
import export_c                    # noqa: E402


def lire(*chemin):
    with open(os.path.join(ROOT, *chemin), encoding="utf-8") as f:
        return f.read()


@pytest.fixture(scope="module")
def modele():
    return sim.Model(os.path.join(SIM, "ecosort_int8.tflite"))


@pytest.fixture(scope="module")
def carte():
    return json.loads(lire("esp32s3_ecosort", "model_card.json"))


# ------------------------------------------------------------ modele embarque = modele Python
def test_entete_c_identique_au_tflite():
    with open(os.path.join(FW, "ecosort_int8.tflite"), "rb") as f:
        blob = f.read()
    assert export_c.lire_modele(os.path.join(FW, "model_data.h")) == blob


@pytest.mark.parametrize("nom", ["ecosort_int8.tflite", "model_data.h", "model_card.json"])
def test_simulation_et_firmware_ont_les_memes_fichiers(nom):
    with open(os.path.join(FW, nom), "rb") as a, open(os.path.join(SIM, nom), "rb") as b:
        assert a.read() == b.read()


def test_vecteurs_auto_test(modele):
    """Reference de l'auto-test du firmware : meme tolerance (+-1 pas int8) que autoTest() dans le .ino."""
    images, labels, attendu = export_c.lire_vecteurs(os.path.join(FW, "test_images.h"))
    for img, label, att in zip(images, labels, attendu):
        sortie = export_c.executer_int8(modele, img)
        assert np.abs(sortie.astype(int) - att).max() <= 1
        assert int(sortie.argmax()) == label


def test_modele_entierement_int8(modele, carte):
    assert modele.inp["dtype"] == np.int8 and modele.out["dtype"] == np.int8
    assert round(modele.size_kb, 1) == carte["int8_kb"]


# ------------------------------------------------------------ constantes coherentes
def test_classes_et_seuil_identiques_partout(carte):
    entete, uno = lire("esp32s3_ecosort", "model_data.h")[:1500], lire("arduino_uno_simulation", "wokwi", "sketch.ino")
    assert sim.CLASSES == carte["classes"]
    assert re.search(r"MODEL_LABELS\[\] = \{(.*?)\}", entete).group(1).replace('"', "").split(", ") == sim.CLASSES
    seuils = {float(re.search(r"REJECT_THRESHOLD ([\d.]+)f", entete).group(1)),
              float(re.search(r"SEUIL_CONFIANCE = ([\d.]+)", uno).group(1)),
              carte["reject_threshold"], sim.DEFAULT_THRESHOLD}
    assert seuils == {0.70}


def test_version_du_modele(carte):
    assert carte["version"] in lire("esp32s3_ecosort", "model_data.h")[:1500]


def test_broches_wokwi_esp32_conformes_au_firmware():
    """Le schema Wokwi et config.h doivent utiliser les memes GPIO."""
    bloc = lire("esp32s3_ecosort", "config.h").split("#elif defined(BOARD_WOKWI_SIMULATION)")[1].split("#endif")[0]
    broche = {k: v for k, v in re.findall(r"#define PIN_(\w+)\s+(\d+)", bloc)}
    fils = json.loads(lire("simulation_wokwi_esp32s3", "diagram.json"))["connections"]
    relie = {(a, b) for a, b, *_ in fils} | {(b, a) for a, b, *_ in fils}
    for m in sim.CLASSES:
        assert (f"couvercle_{m}:PWM", f"esp:{broche['SERVO_' + m.upper()]}") in relie
    for m in sim.LABELS:
        assert (f"r_{m}:1", f"esp:{broche['LED_' + m.upper()]}") in relie
    assert ("ultrason:TRIG", f"esp:{broche['TRIG']}") in relie and ("ultrason:ECHO", f"esp:{broche['ECHO']}") in relie


# ------------------------------------------------------------ budgets (cahier des charges, section 5)
def test_budgets(carte):
    assert carte["acc_int8_reel"] >= 0.85                       # O1
    assert carte["acc_float_reel"] - carte["acc_int8_reel"] <= 0.02
    assert carte["test_with_reject"]["wrong_bin"] <= 0.05
    arene = eval(re.search(r"TENSOR_ARENA_SIZE\s+\(([\d* ]+)\)", lire("esp32s3_ecosort", "config.h")).group(1))
    assert carte["carte"]["arene_estimee_kb"] * 1024 <= arene


# ------------------------------------------------------------ cas limites et securite
@pytest.mark.parametrize("conf, attendu", [(0.6999, sim.UNK), (0.70, 0), (0.95, 0), (0.25, sim.UNK)])
def test_regle_de_rejet(conf, attendu):
    p = np.full(4, (1 - conf) / 3)
    p[0] = conf
    assert sim.decide(p, 0.70)[2] == attendu


def test_images_vides_rejetees(modele):
    """Camera masquee (noir) et zone vide unie (gris) : aucune poubelle ne doit s'ouvrir."""
    for valeur in (0, 128):
        p, _ = modele.predict(np.full((96, 96, 3), valeur, np.uint8))
        assert sim.decide(p, 0.70)[2] == sim.UNK, f"image unie {valeur} acceptee : {p}"


def test_visage_dans_le_cadre():
    assert sim.FaceGuard().cascade is not None
    assert sim.FaceGuard.inside([(0.4, 0.4, 0.2, 0.2)], sim.roi_box())
    assert not sim.FaceGuard.inside([(0.0, 0.0, 0.1, 0.1)], sim.roi_box())


def test_capteur_de_presence():
    """Zone vide -> loin ; objet -> sous 15 cm ; objet retire -> de nouveau loin."""
    rng = np.random.default_rng(0)
    fond = np.full((120, 120, 3), 170, np.uint8)
    objet = fond.copy()
    objet[20:100, 20:100] = (40, 60, 90)
    vue = lambda im: np.clip(im + rng.normal(0, 4, im.shape), 0, 255).astype(np.uint8)
    p = sim.PresenceSensor()
    for _ in range(25):
        p.update(vue(fond))
    assert p.update(vue(fond))[0] > 30
    assert p.update(vue(objet))[0] < sim.TRIGGER_CM
    assert p.update(vue(fond))[0] > 30


def test_uno_refuse_une_prediction_absente():
    """Sans reponse du modele, l'Uno conclut « inconnu » apres 3 s (aucun couvercle ne s'ouvre)."""
    uno = lire("arduino_uno_simulation", "wokwi", "sketch.ino")
    assert "TIMEOUT_PREDICTION_MS = 3000" in uno and "executerTri(INCONNU, 0.0)" in uno


# ------------------------------------------------------------ scenario complet, fenetre comprise
def test_scenario_complet_interface(tmp_path):
    """La vraie interface tourne sans ecran : approche, detection, inference, ouverture ou rejet, fermeture."""
    log, img = tmp_path / "log.csv", tmp_path / "scene.png"
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    r = subprocess.run([sys.executable, "ecosort_sim.py", "--auto", "--max-objects", "3", "--delai", "0", "--seed", "3",
                        "--log", str(log), "--screenshot", str(img)], cwd=SIM, env=env, capture_output=True, timeout=90)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    lignes = log.read_text(encoding="utf-8").strip().splitlines()
    assert len(lignes) == 4 and img.exists()
    assert all(float(l.split(",")[15]) < 2000 for l in lignes[1:])          # O2 : latence <= 2 s
