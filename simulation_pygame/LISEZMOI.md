# Simulation EcoSort (Pygame) – le vrai modèle IA dans la boucle

Jumeau numérique de la poubelle intelligente : capteur ultrason, caméra, **modèle int8 réel**
(`ecosort_int8.tflite`, le même fichier que celui converti pour l'ESP32-S3), règle de rejet,
4 couvercles motorisés (servos) et une LED rouge « inconnu ».

---

## 1. Lancer la simulation (aide-mémoire)

Ouvrir **PowerShell** (menu Démarrer → « PowerShell »), puis :

```powershell
cd "C:\Users\Atallah\OneDrive\Bureau\EcoSort\EcoSort\simulation_pygame"
python ecosort_sim.py
```

| Commande | Ce qu'elle fait |
|---|---|
| `python ecosort_sim.py` | fenêtre interactive (ESPACE = objet suivant) |
| `python ecosort_sim.py --live` | démarre directement avec la **caméra en direct** |
| `python ecosort_sim.py --image "C:\chemin\photo.jpg"` | trie une image au démarrage |
| `python ecosort_sim.py --auto` | démo automatique avec les images du jeu de données |
| `python ecosort_sim.py --headless 100` | traite 100 images **sans fenêtre** et affiche les mesures |
| `python ecosort_sim.py --threshold 0.90` | change le seuil de rejet de départ (défaut 0.70) |
| `python ecosort_sim.py --delai 3` | 3 s entre deux tris (temps pour déposer le déchet ; défaut 2 s) |
| `python ecosort_sim.py --live --camera tel` | démarre avec la **caméra du téléphone** (`pc` par défaut, ou un numéro, ou `video.mp4`) |
| `python ecosort_sim.py --arduino-port COM3` | envoie chaque décision acceptée au servo Arduino correspondant (115200 bauds) |
| `python cameras.py` | affiche les caméras détectées |

Les options se combinent : `python ecosort_sim.py --live --delai 3 --threshold 0.85`.
Pour fermer : **Échap** ou la croix de la fenêtre ; le résumé des mesures s'affiche alors dans PowerShell.

### Commander les servos Arduino depuis Pygame

1. Téléverser le sketch racine `robotics_trash.ino` sur l'Arduino Uno. Il commande les servos aux broches
  7–10 et écoute à **115200 bauds**.
2. Fermer le Moniteur série et tout autre programme qui utilise le port de la carte.
3. Depuis ce dossier, lancer `python ecosort_sim.py --arduino-port COM3` (remplacer `COM3` par le port
  visible dans l'IDE Arduino). Utiliser `--arduino-baud` si le sketch a été configuré à une autre vitesse.
4. Traiter une image dans Pygame (ESPACE, caméra, import ou mode auto). Une décision plastique/papier/métal/
  organique envoie le nom correspondant au sketch et ouvre le servo; « inconnu » ne déclenche aucun moteur.
  L'état du port et la dernière commande apparaissent sous le titre de la fenêtre.

Pygame commande le servo au moment de la décision du modèle; le capteur simulé dans la scène ne contrôle pas
le capteur physique. Vérifier le câblage et l'alimentation séparée des servos avant de brancher les moteurs.

### Touches dans la fenêtre

| Touche | Action |
|---|---|
| **ESPACE** | objet suivant du jeu de données (en mode caméra : capturer et trier tout de suite) |
| **O** ou bouton « Importer une image » | choisir une photo de déchet sur le PC (on peut aussi **glisser-déposer** le fichier sur la fenêtre) |
| **C** ou bouton « Caméra PC » | allumer / éteindre la webcam du PC |
| **T** ou bouton « Caméra téléphone » | allumer / éteindre la caméra du téléphone |
| **F** | recalibrer le fond de la caméra (zone vide devant l'objectif) |
| **+ / −** | allonger / raccourcir le délai entre deux tris (pas de 0,5 s) |
| **A** | mode automatique |
| **U** | objet inconnu (verre, vêtement, pile…) : aucune poubelle ne doit s'ouvrir |
| **N / D / B** | cas limites : bruit / image sombre / flou |
| **↑ / ↓** | seuil de rejet ±0,05 — **← / →** : ±0,01 |
| **1 / 2 / 3 / 4 / 5** | **corriger** le dernier objet trié : 1 plastique · 2 papier · 3 métal · 4 organique · 5 inconnu (marche aussi en AZERTY sans Maj, ou au pavé numérique) |
| **X** (deux fois) | effacer la mémoire de corrections |
| **R** | remise à zéro des mesures |
| **Échap** | quitter |

### Si quelque chose ne marche pas

- **« No module named … »** : réinstaller les dépendances
  `pip install pygame pillow numpy opencv-python ai-edge-litert`
  (si `ai-edge-litert` refuse de s'installer : `pip install tensorflow`, le script l'utilise automatiquement).
- **« Pas d'images de démonstration »** : le dossier `images\` à côté du script est absent. ESPACE, A, U et
  `--headless` en ont besoin ; la caméra (C, T) et l'import (O) marchent sans. Autre dossier : `--images "C:\..."`.
- **« En attente du téléphone »** : Mobile connecté n'envoie pas encore la vidéo. Déverrouiller le téléphone et
  accepter la demande de partage de la caméra.
- **« Téléphone non détecté »** : sur le PC, Paramètres → Bluetooth et appareils → Appareils mobiles → Gérer les
  appareils, activer l'utilisation du téléphone comme caméra connectée, puis appuyer sur **T**.
- **Image de la caméra noire** : ouvrir le cache de la webcam (sur le PC HP : petit volet ou touche F avec
  une caméra barrée) et fermer Teams / Zoom / l'appli Caméra qui peuvent l'occuper.
- **Le mode caméra déclenche tout seul ou plus du tout** : appuyer sur **F** en laissant le cadre vert
  vide (le fond enregistré n'est plus à jour, par exemple après avoir bougé l'ordinateur ou allumé la lumière).
- **Le cadre est rouge / « Visage dans le cadre »** : c'est voulu, un visage n'est pas un déchet. Approcher
  le déchet de la caméra pour qu'il remplisse le cadre (il cache alors le visage) et le tri se déclenche.
- **Un objet est mal reconnu** (ex. papier en boule → plastique) : le laisser trier, puis appuyer sur la
  bonne touche (**2** pour papier). Refaire 2-3 fois sous des angles différents ; ensuite il est reconnu.

---

## 2. Ce que fait la simulation, en détail

### Le modèle
- Fichier `ecosort_int8.tflite` (961 Ko, version 4.0.0, notebook `robotique (9).ipynb`) : MobileNetV2 α=0,5 entièrement quantifié en **int8**.
  Chargé avec `ai_edge_litert` (sinon `tensorflow`).
- **Entrée** : image int8 96×96×3. L'image est **recadrée au carré (au centre)**, puis redimensionnée en 96×96 RGB (valeurs 0-255,
  redimensionnement bilinéaire avec anti-crénelage, comme à l'entraînement), puis quantifiée avec le
  `scale` et le `zero_point` de l'entrée (ici 1,0 et −128), **sans autre normalisation**
  (la normalisation [−1, 1] est déjà à l'intérieur du modèle).
- **Sortie** : int8, 4 classes dans l'ordre **[plastique, papier, metal, organique]**, déquantifiée avec le scale
  et le zero_point de la sortie pour obtenir des probabilités.

### La règle de rejet
- Si la confiance maximale est **sous le seuil**, la décision est **« inconnu »** : aucune poubelle ne
  s'ouvre et la **LED rouge** s'allume.
- Seuil de départ **0,70**, celui choisi dans le notebook (`model_card.json`, `REJECT_THRESHOLD` du
  firmware). Plus haut (0,80), moins d'objets inconnus passent, mais plus de déchets valides sont rejetés. Le seuil se règle en direct avec les flèches ; la ligne rouge sur les
  barres de probabilité montre où il se trouve.

### Les images du jeu de données
Dossier `images/<classe>/` : 400 photos (40 par dossier), tirées des données publiques ayant servi au modèle :
`plastic` → plastique, `paper` et `cardboard` → papier, `metal` → metal, `biological` → organique,
**tous les autres dossiers** (battery, clothes, glass, shoes, trash) → inconnu.
Par défaut, 1 objet sur 4 tiré est un objet inconnu (`--unknown-ratio` pour changer).

### Le déroulement d'un tri (scène)
1. L'objet s'approche ; le **capteur ultrason HC-SR04** mesure la distance toutes les 60 ms.
2. Sous **15 cm**, l'objet est détecté : l'image caméra et l'**entrée 96×96** du modèle s'affichent.
3. Le modèle tourne, les **barres de probabilité** apparaissent avec la décision.
4. Le **couvercle** de la bonne poubelle (sur 4) s'ouvre en ≈ **150 ms** (temps d'un servo SG90 pour 90°),
   l'objet tombe dedans, le couvercle se referme.
   Si la décision est « inconnu » : rien ne s'ouvre, la LED rouge s'allume et l'objet est repris.

### Les 3 sources d'objets
| Source | Comment | Vérité connue ? |
|---|---|---|
| Jeu de données | ESPACE, A, U | oui → compte dans la justesse |
| Image importée | bouton / O / glisser-déposer | oui si l'image vient d'un dossier du jeu (`plastic\`, `glass\`…), sinon « ? » |
| Caméra du PC ou du téléphone | boutons / C, T | non (« ? ») : la décision est affichée et journalisée, mais ne compte pas dans la justesse |

Les photos de téléphone sont remises à l'endroit (orientation EXIF) avant d'être redimensionnées.

### Le mode caméra en direct
- La webcam est lue dans un fil séparé (l'interface reste fluide) ; l'image est recadrée au carré et
  affichée en miroir.
- **Webcam du PC (C) ou téléphone (T)** : le téléphone doit être vu par Windows comme une caméra (Mobile
  connecté, DroidCam, Iriun…). Le reste est identique : même cadre, même modèle, même tri. L'image du téléphone
  n'est pas en miroir. Une caméra est toujours fermée avant d'ouvrir l'autre. **Poser le téléphone sur un support** :
  tenu à la main, le fond bouge et le tri automatique se déclenche mal (ESPACE capture quand même).
  Dans `simulation_log.csv`, la colonne `dossier` vaut `camera` (PC) ou `telephone`, pour comparer les deux essais.
- **Cadre de détection** (carré vert au centre, 70 % du champ) : **seul ce cadre est donné au modèle**.
  Le modèle a appris sur des photos où le déchet remplit l'image ; avec l'image entière, le visage, le
  bureau et la pièce autour faussaient la décision. Il faut donc présenter le déchet **dans le cadre,
  assez près pour qu'il le remplisse**.
- **La caméra remplace le capteur ultrason** : au démarrage, elle enregistre l'image du fond dans le
  cadre (≈ 1 s). Ensuite, plus le cadre s'écarte du fond, plus l'objet est considéré comme proche
  (« distance équivalente »). Quand l'objet est **proche (< 15 cm équivalent) et immobile ≈ 0,5 s**, le cadre
  est capturé et trié exactement comme ci-dessus.
- **Aperçu en direct** : le modèle tourne sur chaque image (barres de probabilité). Pendant que l'objet est
  tenu immobile, les probabilités des dernières images (jusqu'à 6) sont **moyennées** : une image isolée
  floue ou mal éclairée ne décide pas seule.
- **Tri en continu** : après chaque tri, une barre verte décompte le **délai** (défaut **2 s**, touches
  **+ / −**, option `--delai`), le temps de déposer le déchet. Ensuite la poubelle se réarme dès que :
  le cadre est vide, **ou** son contenu a changé (un autre déchet, même sans vider la zone entre les deux),
  **ou** le modèle voit une autre classe. Le même déchet laissé immobile n'est pas trié deux fois
  (ESPACE pour le retrier volontairement). Le premier essai ne regardait l'écart que sur l'image
  entière : avec une personne devant la webcam, il ne se réarmait presque jamais. Il compare maintenant
  le cadre seulement.
- **Garde « visage »** : le modèle ne connaît que 4 classes, il est obligé de choisir l'une d'elles. Un
  visage sort souvent « metal » à 99 %. Un détecteur de visage (Haar, fourni avec OpenCV) tourne en
  parallèle : si un visage est dans le cadre, le cadre devient rouge, l'aperçu affiche « inconnu » et
  aucun tri ne se déclenche. Une image importée contenant un visage est elle aussi rejetée.
- **Mémoire de corrections (touches 1 à 5)** : quand le modèle se trompe sur un objet réel (ex. papier
  froissé en boule → plastique), on appuie sur la bonne classe. Le programme enregistre l'**empreinte** de
  l'image calculée par le modèle lui-même (vecteur de 1 280 valeurs juste avant la dernière couche) et
  celles de 3 variantes (miroir, 2 recadrages). Un objet qui ressemble fortement à un exemple mémorisé
  (similarité cosinus ≥ 0,78) reçoit la classe corrigée ; l'écran indique « décidé par la mémoire ».
  - Le modèle int8 n'est **pas** modifié : la mémoire est un fichier à part, `memoire_corrections_v4.npz`,
    gardé d'une séance à l'autre (X deux fois pour l'effacer).
  - Elle ne sert qu'aux objets réels (caméra, images importées), pas aux images du jeu de données : la
    justesse mesurée reste celle du modèle seul.
  - Test (fait avec le modèle v1.3) : 15 images mal classées puis corrigées ont été reconnues sous un autre angle (recadrage, rotation,
    lumière) dans **85 %** des cas. Sur 1 000 autres images, la mémoire n'a changé la décision qu'une fois,
    à juste titre.
  - On peut aussi apprendre « 5 = inconnu » à des objets qui ne sont pas des déchets (main, t-shirt, fond).
- Chaque cadre capturé est enregistré dans `captures/` (utile pour vérifier les erreurs ou pour
  enrichir le jeu de données lors d'un futur ré-entraînement).
- Conseils : fond simple et bien éclairé, déchet qui remplit le cadre, tenu immobile une demi-seconde.

### Les mesures
Affichées en direct dans le panneau « Mesures » et dans PowerShell à la fermeture :

| Mesure | Définition |
|---|---|
| Justesse | % de décisions justes (déchet connu → bonne poubelle, inconnu → rejeté), sur les objets dont la vérité est connue |
| Connus bien triés | % de plastique / papier / metal / organique mis dans la bonne poubelle |
| Mauvaise poubelle | objets mis dans une mauvaise poubelle (déchet connu dans la mauvaise + inconnu accepté) |
| Inconnus rejetés | % d'objets hors catégories pour lesquels rien ne s'est ouvert |
| Connus rejetés à tort | déchets valides refusés parce que la confiance était sous le seuil |
| Inférence | temps d'exécution du modèle (moyenne / 95ᵉ percentile) |
| Latence détection → couvercle | du déclenchement du capteur jusqu'au couvercle complètement ouvert (moyenne / p95) |

Chaque objet est ajouté à **`simulation_log.csv`** : horodatage, mode (`gui`, `import`, `camera`,
`headless`), image, dossier, vérité, prédiction, confiance, les 4 probabilités, seuil, décision, résultat,
temps d'inférence, latence, perturbations. Un ancien journal (3 classes) est renommé
`simulation_log_avant_<date>.csv` au premier lancement, rien n'est effacé.

### Résultats de référence (modèle v4, `--headless 1000`, dossier `images/`)
| Mesure | Seuil 0,70 (défaut) | Seuil 0,80 |
|---|---|---|
| Justesse | 73,0 % | 73,9 % |
| Connus bien triés | 79,9 % | 75,6 % |
| Mauvaise poubelle | 124 / 1000 (7 déchets connus, 117 inconnus acceptés) | 77 / 1000 (2 connus, 75 inconnus) |
| Inconnus rejetés | 50,6 % | 68,4 % |
| Connus rejetés à tort | 146 | 184 |
| Inférence (PC) | ≈ 1,1 ms | ≈ 1,0 ms |
| Latence détection → couvercle | ≈ 151 ms (servo simulé 150 ms + calcul) | ≈ 151 ms |

À noter : les images tirées comprennent celles de l'entraînement, ces chiffres sont donc un peu
optimistes. Le temps d'inférence est celui du PC ; sur l'ESP32-S3 il sera plus long (mesuré par
`micros()` dans le firmware).

---

## 3. Pour la démo (fiche S5 : « modèle intégré et mesuré », « cas limites »)
- **Scénario normal** : quelques objets (ESPACE) → la bonne poubelle s'ouvre, latence affichée.
- **Objet réel** : bouton « Caméra PC » ou « Caméra téléphone », montrer une canette, une bouteille, une feuille dans le
  cadre vert ; montrer son visage (rien ne s'ouvre).
- **Apprentissage** : froisser la feuille en boule. Si elle part en plastique, appuyer sur **2** et la
  remontrer : elle va maintenant dans papier.
- **Cas limites** : **U** (objet hors catégories → rien ne s'ouvre, LED rouge), **N / D / B** (image
  dégradée), **↑ / ↓** (effet du seuil sur les rejets).
- **Mesures** : `python ecosort_sim.py --headless 100` puis reporter le résumé dans le cahier des charges
  (section 5) ; le détail est dans `simulation_log.csv`.
