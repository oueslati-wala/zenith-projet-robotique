# Simulation Wokwi – ESP32-S3 (le modèle IA tourne vraiment dans la simulation)

Wokwi n'a pas de caméra : les **images de test** (vraies photos du jeu de test) jouent le rôle de la caméra.
Quand le capteur ultrason détecte un objet, l'ESP32-S3 prend l'image suivante, exécute le modèle int8,
et **le couvercle de la poubelle de la classe détectée s'ouvre tout seul** pendant 3 s (« Inconnu » : rien ne s'ouvre, LED rouge).

1. wokwi.com → *New project* → **ESP32-S3** (ESP32-S3-DevKitC-1).
2. Fichiers à mettre dans le projet :
   - `diagram.json` et `libraries.txt` de ce dossier ;
   - `esp32s3_ecosort.ino` (renommé `sketch.ino`) et `config.h` du dossier `esp32s3_ecosort/` ;
   - `model_data.h` et `test_images.h` exportés par le notebook (MobileNetV2, ~2 Mo de texte).
     Si l'éditeur Wokwi refuse un fichier aussi gros, utilisez la simulation Arduino Uno (prédiction tapée à la main).
3. Dans `config.h` : `#define USE_CAMERA 0`, commenter `BOARD_ESP32S3_EYE_OR_FREENOVE`, décommenter `BOARD_WOKWI_SIMULATION`.
4. ▶ Lancer. Moniteur série : auto-test « C = Python », puis cliquer sur le HC-SR04 et mettre la distance < 15 cm.
5. Remettre la distance > 20 cm pour réarmer, puis recommencer : l'image suivante est analysée.
