# EcoSort – Smart AI Waste Sorting System (groupe Zenith, 4IA2)

```
EcoSort/
├── robotique (9).ipynb                 # ★ notebook du modèle actuel (v4) : données -> MobileNetV2 α=0,5 -> int8 -> rejet -> export C
├── notebook/                           # anciens notebooks
├── simulation_pygame/                  # ★ simulation principale : le vrai modèle int8 dans la boucle (Pygame)
├── simulation_wokwi_esp32s3/           # simulation Wokwi ESP32-S3 : le modèle tourne, la bonne poubelle s'ouvre
├── arduino_uno_simulation/wokwi/       # simulation Wokwi (Arduino Uno) : prédiction tapée à la main
├── esp32s3_ecosort/                    # firmware final ESP32-S3 (caméra + modèle int8 embarqué)
└── pc_bridge/pc_bridge.py              # option : webcam PC + modèle int8 -> Uno par câble USB
```

## 1. Entraîner le modèle (Kaggle, ~15 min)
1. Kaggle → *New Notebook* → *File → Import Notebook* → `robotique (9).ipynb`.
2. *Add Input* → **zlatan599/garbage-dataset-classification** et **sumn2u/garbage-classification-v2** (fusionnés, doublons retirés), plus **joebeachcapital/realwaste** (photos réelles) ; *Accelerator* → **GPU T4**.
3. *Run All*. Récupérer `/kaggle/working/export/` :
   - `model_data.h`, `test_images.h` → à copier dans `esp32s3_ecosort/`
   - `ecosort_int8.tflite` → pour `pc_bridge.py`
   - `model_card.json`, `confusion_matrix.png` → chiffres pour les sections 4 et 5 du cahier des charges
   - le seuil de rejet calculé (`REJECT_THRESHOLD`) → à reporter aussi dans `SEUIL_CONFIANCE` du sketch Uno

Classes : `plastic` → plastique, `paper` + `cardboard` → papier, `metal` → metal, `biological` → organique.
Les autres dossiers (verre, piles, vêtements…) ne servent **qu'à** régler et tester la règle « Inconnu ».

## 2. Simulation
**Principale : Pygame** → `simulation_pygame/LISEZMOI.md` (modèle int8 réel, couvercles, capteur, mesures).

**Hybride (circuit réel simulé + modèle)** : Wokwi pour VS Code + `pc_bridge.py --port rfc2217://localhost:4000` (voir `arduino_uno_simulation/wokwi/wokwi.toml`).

**Recommandé : ESP32-S3** → voir `simulation_wokwi_esp32s3/LISEZMOI.md` (le modèle IA tourne dans la simulation).

Variante Arduino Uno (sans IA, prédiction tapée à la main) :
1. https://wokwi.com → *New project* → **Arduino Uno**.
2. Remplacer `sketch.ino` et `diagram.json` par ceux du dossier, ajouter `libraries.txt` (onglet « + » → *New file*).
3. ▶ Lancer. Cliquer sur le capteur HC-SR04 et descendre la distance sous **15 cm** → le moniteur série affiche `CAPTURE`.
4. Taper la prédiction dans le moniteur série : `plastique,0.93`, `papier,0.81`, `metal,0.77`, `organique,0.90`, ou `plastique,0.40` (→ rejet « Inconnu »).
5. Le couvercle de la bonne poubelle s'ouvre pendant 3 s (un servo par poubelle ; « Inconnu » : rien ne s'ouvre), la LED et l'écran LCD affichent le résultat, la latence est imprimée.
6. Remonter la distance au-dessus de 20 cm pour réarmer.

## 3. Firmware ESP32-S3 (cible du cahier des charges)
- Arduino IDE → cartes **esp32 (Espressif)** ; bibliothèques **Chirale_TensorFlowLite** et **ESP32Servo**.
- Carte « ESP32S3 Dev Module », **PSRAM activée**, partition avec grande application (≥ 3 Mo).
- Choisir la carte et les broches dans `config.h` (4 servos, 5 LEDs ; broches de l'organique : servo 40, LED 48 sur Freenove / ESP32-S3-EYE).
- `USE_CAMERA 0` = mode simulation sans caméra (les images de test défilent) : utile avant le câblage.
- Au démarrage : **auto-test « C = Python »** (sorties int8 comparées à celles du notebook), taille de l'arène, version du modèle.
- Sur le port série : lignes `EVT,...` (décision, confiance, temps d'inférence en µs, latence en ms) et `HEALTH,...` toutes les 60 s
  (taux d'« Inconnu » et confiance moyenne → indicateurs de dérive).

## 4. Option Uno + PC (si l'ESP32-S3 n'est pas encore disponible)
`python pc_bridge.py --port COM3 --model ecosort_int8.tflite` : le PC répond automatiquement à chaque `CAPTURE` de l'Uno.

## Câblage – points d'attention
- Servo SG90/MG90S : alimentation 5 V **séparée** (masses communes), jamais depuis la broche 3,3 V.
- HC-SR04 sur ESP32-S3 : ECHO sort en 5 V → pont diviseur 1 kΩ / 2 kΩ.
