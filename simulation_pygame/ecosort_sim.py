"""
EcoSort - simulation Pygame de la poubelle intelligente (jumeau numerique)

Le VRAI modele int8 (ecosort_int8.tflite, le meme que celui embarque sur l'ESP32-S3) tourne dans la boucle :
  objet presente -> capteur ultrason (< 15 cm) -> camera -> entree 96x96 int8 -> modele -> regle de rejet
  -> le couvercle de la bonne poubelle s'ouvre (~150 ms, servo SG90) -> l'objet tombe -> le couvercle se referme.
  Confiance max < seuil -> decision "inconnu" : aucune poubelle ne s'ouvre, la LED rouge s'allume.

Trois sources d'objets :
  - images du jeu de donnees (verite connue -> justesse mesuree)
  - IMPORTER une image (bouton, touche O, ou glisser-deposer un fichier sur la fenetre)
  - CAMERA en direct (bouton ou touche C) : montrez le dechet dans le cadre vert (seul ce cadre est vu par
    le modele). L'ecart avec l'image du fond remplace le capteur ultrason ; quand l'objet est proche et
    immobile, le cadre est capture et trie, puis la poubelle se rearme apres le delai (tri en continu).
    C = webcam du PC, T = camera du telephone (Mobile connecte, DroidCam...).
    Un visage dans le cadre n'est jamais trie. Touches 1-5 : corriger une erreur (memoire de corrections).

Installation :  pip install pygame pillow numpy opencv-python ai-edge-litert   (ou : pip install tensorflow)
Images      :  images/<classe>/   plastic -> plastique, paper + cardboard -> papier, metal -> metal,
               biological (ou organic) -> organique, tout autre dossier -> inconnu.  (--images DOSSIER, sinon ./images ;
               facultatif : sans images, la camera et l'import marchent quand meme)
Lancement   :  python ecosort_sim.py                  fenetre interactive
               python ecosort_sim.py --live           demarrer directement avec la camera
               python ecosort_sim.py --live --camera tel   demarrer avec la camera du telephone
               python ecosort_sim.py --image photo.jpg   trier une image au demarrage
               python ecosort_sim.py --auto           demo automatique
               python ecosort_sim.py --arduino-port COM3  commander les servos Arduino
               python ecosort_sim.py --headless 100   N images sans fenetre, puis les mesures

Touches : ESPACE objet suivant (ou capture en mode camera) | O importer une image | C camera du PC | T camera du telephone
          F recalibrer le fond | +/- delai entre deux tris | 1 2 3 4 5 corriger (memoire) | X oublier | A mode auto | U objet inconnu | N bruit | D sombre | B flou
          fleches haut/bas seuil +-0.05, gauche/droite +-0.01 | R remise a zero | Echap quitter
"""
import argparse
import csv
import os
import random
import sys
import threading
import time

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from cameras import is_blank, list_cameras

CLASSES = ["plastique", "papier", "metal", "organique"]   # ordre de la sortie du modele (v4)
N_CLS = len(CLASSES)           # une poubelle par classe
UNK = N_CLS                    # decision "inconnu" : aucune poubelle
LABELS = CLASSES + ["inconnu"]
FOLDER_MAP = {"plastic": 0, "paper": 1, "cardboard": 1, "metal": 2, "biological": 3, "organic": 3,
              "food waste": 3, "food organics": 3, "vegetation": 3}    # tout autre dossier -> inconnu
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
IMG = 96
SERVO_MS = 150                 # SG90 : ~0,1 s / 60 deg -> 90 deg ~ 150 ms
TRIGGER_CM = 15.0
SENSOR_PERIOD_MS = 60          # HC-SR04 : une mesure toutes les 60 ms
DEFAULT_THRESHOLD = 0.70       # seuil choisi dans le notebook (model_card.json, REJECT_THRESHOLD du firmware)
HERE = os.path.dirname(os.path.abspath(__file__))
CAPTURE_DIR = os.path.join(HERE, "captures")       # images prises par la camera (pour le journal)
MEMORY_PATH = os.path.join(HERE, "memoire_corrections_v4.npz")   # propre au modele v4 (empreintes et classes)
ROI_FRAC = 0.70                # camera : seul le cadre central (70 % du champ) est donne au modele


def center_square(pil):
    w, h = pil.size
    s = min(w, h)
    x, y = (w - s) // 2, (h - s) // 2
    return pil.crop((x, y, x + s, y + s))


# ----------------------------------------------------------------- modele int8
def load_interpreter(path):
    """experimental_preserve_all_tensors : garde les tenseurs intermediaires lisibles, pour recuperer
    l'empreinte (vecteur de 1280 valeurs avant la derniere couche) qu'utilise la memoire de corrections."""
    import warnings
    warnings.filterwarnings("ignore", message=".*preserve_all_tensors.*")
    try:
        from ai_edge_litert.interpreter import Interpreter
        backend = "ai_edge_litert"
    except ImportError:
        import tensorflow as tf
        Interpreter, backend = tf.lite.Interpreter, "tensorflow"
    try:
        return Interpreter(model_path=path, experimental_preserve_all_tensors=True), backend
    except TypeError:                                   # tres vieille version : pas d'empreinte
        return Interpreter(model_path=path), backend


class Model:
    def __init__(self, path):
        self.it, self.backend = load_interpreter(path)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        assert self.inp["dtype"] == np.int8 and tuple(self.inp["shape"][1:]) == (IMG, IMG, 3), self.inp
        assert self.out["dtype"] == np.int8 and self.out["shape"][-1] == len(CLASSES), self.out
        self.in_s, self.in_zp = self.inp["quantization"]
        self.out_s, self.out_zp = self.out["quantization"]
        self.size_kb = os.path.getsize(path) / 1024
        # empreinte = sortie du global average pooling (dernier tenseur [1, N>4] avant la couche dense)
        feats = [t for t in self.it.get_tensor_details()
                 if len(t["shape"]) == 2 and t["shape"][1] > len(CLASSES) and t["index"] != self.inp["index"]]
        self.emb_t = max(feats, key=lambda t: t["index"]) if feats else None

    @staticmethod
    def to_input(pil):
        """Recadrage carre central -> 96x96 RGB 0-255 (bilineaire + antialias), comme load_square() du notebook."""
        return np.asarray(center_square(pil.convert("RGB")).resize((IMG, IMG), Image.BILINEAR), dtype=np.uint8)

    def predict(self, rgb96):
        """rgb96 : uint8 96x96x3. Quantification avec scale/zero_point de l'entree, sans autre normalisation.
        Retourne (probabilites dans l'ordre de CLASSES, temps d'inference en ms)."""
        q = np.clip(np.round(rgb96.astype(np.float32) / self.in_s + self.in_zp), -128, 127).astype(np.int8)
        t0 = time.perf_counter()
        self.it.set_tensor(self.inp["index"], q[None])
        self.it.invoke()
        raw = self.it.get_tensor(self.out["index"])[0].astype(np.float32)
        t_inf = (time.perf_counter() - t0) * 1000
        return (raw - self.out_zp) * self.out_s, t_inf

    def embedding(self):
        """Empreinte normalisee de la derniere image passee dans predict() (None si indisponible)."""
        if self.emb_t is None:
            return None
        try:
            q = self.it.get_tensor(self.emb_t["index"])[0].astype(np.float32)
        except ValueError:
            return None
        s, zp = self.emb_t["quantization"]
        e = (q - zp) * (s or 1.0)
        n = float(np.linalg.norm(e))
        return e / n if n > 0 else None


class Memory:
    """Memoire de corrections (k plus proches voisins sur l'empreinte du modele).
    Quand le modele se trompe sur un objet reel (ex. papier en boule -> plastique, visage -> metal), on appuie
    sur 1/2/3/4/5 : l'empreinte de l'image est memorisee avec la bonne classe. Un objet qui ressemble fortement
    (similarite cosinus >= SIM) a des exemples memorises prend la classe de ces exemples.
    Le modele int8 lui-meme n'est pas modifie ; la memoire est enregistree dans memoire_corrections_v4.npz."""

    SIM = 0.78

    def __init__(self, path):
        self.path = path
        self.E, self.y = np.zeros((0, 0), np.float32), np.zeros(0, np.int64)
        if os.path.exists(path):
            try:
                d = np.load(path)
                self.E, self.y = d["E"].astype(np.float32), d["y"].astype(np.int64)
            except Exception:
                pass

    def __len__(self):
        return len(self.y)

    def counts(self):
        return [int((self.y == k).sum()) for k in range(len(LABELS))]

    def add(self, embs, label):
        embs = np.asarray([e for e in embs if e is not None], np.float32)
        if not len(embs):
            return
        self.E = embs if not len(self.y) else np.vstack([self.E, embs])
        self.y = np.concatenate([self.y, np.full(len(embs), label)])
        np.savez(self.path, E=self.E, y=self.y)

    def clear(self):
        self.E, self.y = np.zeros((0, 0), np.float32), np.zeros(0, np.int64)
        if os.path.exists(self.path):
            os.remove(self.path)

    def match(self, e):
        """-> (classe, similarite max, nb d'exemples proches) ou None si rien d'assez ressemblant."""
        if e is None or not len(self.y) or self.E.shape[1] != len(e):
            return None
        sims = self.E @ e
        near = sims >= self.SIM
        if not near.any():
            return None
        votes = np.bincount(self.y[near], weights=sims[near], minlength=len(LABELS))
        k = int(np.argmax(votes))
        return k, float(sims[near & (self.y == k)].max()), int((near & (self.y == k)).sum())


class FaceGuard:
    """Detecteur de visage (Haar, fourni avec OpenCV). Le modele ne connait que 4 classes : un visage
    finirait dans une poubelle (souvent 'metal'). Un visage dans le cadre -> pas de tri."""

    def __init__(self):
        self.cascade = None
        try:
            import cv2
            c = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
            if not c.empty():
                self.cv2, self.cascade = cv2, c
        except Exception:
            pass

    def faces(self, rgb):
        """Visages (x, y, w, h) en fractions de l'image (0-1)."""
        if self.cascade is None:
            return []
        h, w = rgb.shape[:2]
        k = 240 / max(h, w)
        g = self.cv2.cvtColor(self.cv2.resize(np.ascontiguousarray(rgb), (int(w * k), int(h * k))),
                              self.cv2.COLOR_RGB2GRAY)
        g = self.cv2.equalizeHist(g)
        found = self.cascade.detectMultiScale(g, 1.15, 6, minSize=(int(min(g.shape) * 0.16),) * 2)
        return [(x / g.shape[1], y / g.shape[0], fw / g.shape[1], fh / g.shape[0]) for x, y, fw, fh in found]

    @staticmethod
    def inside(faces, box=(0.0, 0.0, 1.0, 1.0)):
        """Vrai si le centre d'un visage est dans box (x, y, w, h en fractions)."""
        bx, by, bw, bh = box
        return any(bx <= x + fw / 2 <= bx + bw and by <= y + fh / 2 <= by + bh for x, y, fw, fh in faces)


def mem_examples(model, rgb96):
    """Empreintes de l'image et de 3 variantes (miroir, deux recadrages) : la correction reste valable
    si l'objet est un peu deplace ou tourne devant la camera."""
    pil = Image.fromarray(rgb96)
    variants = [pil, ImageOps.mirror(pil), pil.crop((8, 8, 88, 88)), pil.crop((0, 4, 84, 92))]
    out = []
    for v in variants:
        model.predict(Model.to_input(v))
        out.append(model.embedding())
    return out


def decide(probs, threshold):
    pred, conf = int(np.argmax(probs)), float(np.max(probs))
    return pred, conf, (pred if conf >= threshold else UNK)


class ArduinoLink:
    """Send accepted Pygame/model decisions to the Arduino over USB serial."""

    def __init__(self, port, baud):
        import serial

        self.serial = serial.Serial(port, baudrate=baud, timeout=0.2, write_timeout=1)
        time.sleep(2.0)  # Opening an Uno serial port normally resets the board.
        self.serial.reset_input_buffer()

    def send(self, label):
        if label not in CLASSES:
            raise ValueError(f"Unknown Arduino motor category: {label}")
        self.serial.write((label.upper() + "\n").encode("ascii"))
        self.serial.flush()

    def close(self):
        self.serial.close()


# ----------------------------------------------------------------- images
def _has_classes(d):
    try:
        subs = {x.lower() for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))}
    except OSError:
        return False
    return {"plastic", "paper", "metal"} <= subs


def find_image_root(arg):
    if arg:
        if not _has_classes(arg):
            sys.exit(f"{arg} ne contient pas les sous-dossiers plastic/ paper/ metal/")
        return arg
    for d in (os.path.join(HERE, "images"), os.path.join(HERE, "original")):
        if _has_classes(d):
            return d
    return None                                                # pas d'images : camera et import seulement


def load_images(root):
    known, unknown = [], []
    for d in sorted(os.listdir(root)):
        full = os.path.join(root, d)
        if not os.path.isdir(full):
            continue
        truth = FOLDER_MAP.get(d.lower(), UNK)
        files = [(os.path.join(full, f), truth, d) for f in sorted(os.listdir(full)) if f.lower().endswith(EXTS)]
        (unknown if truth == UNK else known).extend(files)
    if not known:
        sys.exit(f"Aucune image plastique/papier/metal/organique dans {root}")
    return known, unknown


def truth_from_path(path, unknown_folders):
    """Verite d'une image importee, deduite de son dossier (plastic/, glass/...) ; None si on ne sait pas."""
    folder = os.path.basename(os.path.dirname(os.path.abspath(path)))
    if folder.lower() in FOLDER_MAP:
        return FOLDER_MAP[folder.lower()], folder
    if folder.lower() in unknown_folders:
        return UNK, folder
    return None, "import"


class Picker:
    """Tirage des objets : une part `unknown_ratio` d'objets hors categories, le reste parmi les 4 classes."""

    def __init__(self, known, unknown, unknown_ratio, rng):
        self.known, self.unknown, self.ratio, self.rng = known, unknown, unknown_ratio, rng
        self.unknown_folders = {f.lower() for _, _, f in unknown}

    def next(self, force_unknown=False):
        if self.unknown and (force_unknown or self.rng.random() < self.ratio):
            return self.rng.choice(self.unknown)
        return self.rng.choice(self.known)


def degrade(img, noise, dark, blur, rng):
    """Cas limites, appliques a l'echelle de l'image : flou (1 px a 96x96), sombre (x0,6), bruit (sigma 15)."""
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(img.width / IMG))
    if not (noise or dark):
        return img
    a = np.asarray(img, dtype=np.float32)
    if dark:
        a = a * 0.6
    if noise:
        a = a + rng.normal(0, 15, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def frames_from_pil(pil, noise, dark, blur, rng, cam_size=None):
    """Image camera (affichage) et entree du modele 96x96, avec les memes perturbations."""
    pil = center_square(pil.convert("RGB"))                    # l'ecran montre ce que voit le modele
    rgb96 = np.asarray(degrade(Image.fromarray(Model.to_input(pil)), noise, dark, blur, rng), dtype=np.uint8)
    cam = degrade(pil.resize((cam_size, cam_size), Image.BILINEAR), noise, dark, blur, rng) if cam_size else None
    return rgb96, cam


def make_frames(path, noise, dark, blur, rng, cam_size=None):
    pil = ImageOps.exif_transpose(Image.open(path))            # photos de telephone : bonne orientation
    return frames_from_pil(pil, noise, dark, blur, rng, cam_size)


# ----------------------------------------------------------------- camera en direct
def square_crop(rgb):
    h, w = rgb.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return rgb[y:y + s, x:x + s]


def roi_box(frac=ROI_FRAC):
    """Cadre de detection centre (x, y, w, h en fractions de l'image)."""
    m = (1 - frac) / 2
    return (m, m, frac, frac)


def roi_crop(rgb, frac=ROI_FRAC):
    """Comme dans le jeu de donnees, le dechet doit remplir l'image : on ne garde que le cadre central
    (le visage, la piece, le bureau autour ne sont plus vus par le modele)."""
    h, w = rgb.shape[:2]
    x, y, bw, bh = roi_box(frac)
    return np.ascontiguousarray(rgb[int(y * h):int((y + bh) * h), int(x * w):int((x + bw) * w)])


class LiveCamera:
    """Lit une camera (ou une video) dans un fil separe et garde la derniere image (RGB, carree)."""

    LOST_S = 4.0                                                    # sans image pendant ce temps -> camera perdue

    def __init__(self, source, mirror=True):
        self.mirror = mirror
        self.source = int(source) if str(source).isdigit() else source
        self.is_file = not isinstance(self.source, int)
        self.frame, self.error, self.count = None, None, 0
        self.lock, self.running = threading.Lock(), True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        try:
            import cv2
        except ImportError:
            self.error = "OpenCV absent : pip install opencv-python"
            return
        backend = cv2.CAP_DSHOW if (os.name == "nt" and not self.is_file) else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.source, backend)
        if not cap.isOpened():
            cap.release()
            self.error = f"Caméra indisponible ({self.source}) : débranchée ou utilisée par une autre application"
            return
        delay = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30) if self.is_file else 0
        fails, last_ok = 0, time.monotonic()
        while self.running:
            try:
                ok, f = cap.read()
            except cv2.error:
                ok = False
            if not ok:
                fails += 1
                if self.is_file and fails < 3:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)            # video de test : on boucle
                elif time.monotonic() - last_ok > self.LOST_S:
                    self.error = "La caméra ne renvoie plus d'image (déconnectée ?) – C : caméra PC  ·  T : caméra téléphone"
                    break
                time.sleep(0.03)
                continue
            fails, last_ok = 0, time.monotonic()
            f = square_crop(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            if self.mirror and not self.is_file:
                f = f[:, ::-1]                                      # webcam : effet miroir, plus naturel devant l'ecran
            with self.lock:
                self.frame, self.count = np.ascontiguousarray(f), self.count + 1
            if delay:
                time.sleep(delay)
        cap.release()

    def read(self):
        with self.lock:
            return self.frame, self.count

    def close(self):
        self.running = False
        self.thread.join(timeout=5)                                 # la camera est liberee avant d'en ouvrir une autre


class PresenceSensor:
    """En mode camera, remplace l'ultrason : un objet devant l'objectif ecarte l'image de celle du fond.
    L'ecart est converti en distance equivalente : ecart = seuil  <->  15 cm."""

    WARMUP, CALIB = 8, 12                                          # images ignorees puis moyennees

    def __init__(self, thresh=14.0):
        self.thresh = thresh
        self.reset()

    def reset(self):
        self.bg, self.calib, self.prev, self.seen = None, [], None, 0
        self.last_cap, self.diff_last = None, 99.0

    @property
    def calibrating(self):
        return self.bg is None

    def mark_capture(self):
        """Memorise l'image qui vient d'etre triee : on ne retrie pas le meme objet tant qu'il n'a pas change."""
        self.last_cap = self.prev

    def update(self, rgb):
        """Retourne (distance equivalente en cm ou None pendant le calibrage, mouvement entre 2 images).
        self.diff_last = ecart avec la derniere image triee (grand -> nouvel objet devant la camera)."""
        g = np.asarray(Image.fromarray(rgb).convert("L").resize((48, 48), Image.BILINEAR), dtype=np.float32)
        motion = float(np.abs(g - self.prev).mean()) if self.prev is not None else 99.0
        self.diff_last = float(np.abs(g - self.last_cap).mean()) if self.last_cap is not None else 99.0
        self.prev = g
        if self.bg is None:
            self.seen += 1
            if self.seen > self.WARMUP:
                self.calib.append(g)
            if len(self.calib) >= self.CALIB:
                self.bg = np.mean(self.calib, axis=0)
            return None, motion
        diff = float(np.abs(g - self.bg).mean())
        if diff < self.thresh * 0.6:                                # zone vide : le fond suit la lumiere
            self.bg = 0.95 * self.bg + 0.05 * g
        return float(np.clip(TRIGGER_CM * self.thresh / max(diff, 1e-3), 5, 100)), motion


# ----------------------------------------------------------------- mesures
class Stats:
    FIELDS = ["horodatage", "mode", "image", "dossier", "verite", "prediction", "confiance", "p_plastique",
              "p_papier", "p_metal", "p_organique", "seuil", "decision", "resultat", "t_inference_ms", "latence_ms", "perturbations"]

    def __init__(self, log_path):
        self.log_path = log_path
        if os.path.exists(log_path) and os.path.getsize(log_path):  # journal du modele a 3 classes : mis de cote
            with open(log_path, encoding="utf-8") as f:
                old = f.readline().strip().split(",") != self.FIELDS
            if old:
                os.replace(log_path, os.path.splitext(log_path)[0] + time.strftime("_avant_%Y%m%d_%H%M%S.csv"))
        new = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
        self.f = open(log_path, "a", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(self.FIELDS)
        self.reset()

    def reset(self):
        self.n = self.correct = self.free = 0
        self.known = self.known_ok = self.known_wrong = self.known_rejected = 0
        self.unk = self.unk_rejected = self.unk_in_bin = 0
        self.t_inf, self.lat_lid = [], []

    @staticmethod
    def outcome(truth, decision):
        if truth is None:
            return "?"
        if truth == UNK:
            return "inconnu_rejete" if decision == UNK else "mauvaise_poubelle"
        if decision == truth:
            return "correct"
        return "connu_rejete" if decision == UNK else "mauvaise_poubelle"

    def add(self, mode, path, folder, truth, probs, pred, conf, decision, th, t_inf, lat, pert):
        res = self.outcome(truth, decision)
        self.n += 1
        self.t_inf.append(t_inf)
        if decision != UNK:
            self.lat_lid.append(lat)
        if truth is None:                                           # camera / image importee sans verite
            self.free += 1
        elif truth == UNK:
            self.unk += 1
            self.unk_rejected += res == "inconnu_rejete"
            self.unk_in_bin += res == "mauvaise_poubelle"
        else:
            self.known += 1
            self.known_ok += res == "correct"
            self.known_wrong += res == "mauvaise_poubelle"
            self.known_rejected += res == "connu_rejete"
        self.correct += res in ("correct", "inconnu_rejete")
        self.w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), mode, os.path.basename(path), folder,
                         LABELS[truth] if truth is not None else "?", CLASSES[pred], f"{conf:.4f}",
                         *[f"{p:.4f}" for p in probs], f"{th:.2f}", LABELS[decision], res,
                         f"{t_inf:.3f}", f"{lat:.1f}", pert])
        self.f.flush()
        return res

    def rows(self):
        """Mesures sous forme de paires (libelle, valeur), pour l'ecran et la console.
        La justesse ne compte que les objets dont la verite est connue."""
        pct = lambda a, b: f"{a / b * 100:.1f} % ({a}/{b})" if b else "-"
        ms = lambda v, d: f"{np.mean(v):.{d}f} / {np.percentile(v, 95):.{d}f} ms" if len(v) else "-"
        n_txt = (f"{self.n} (dont {self.free} sans vérité)" if self.free
                 else f"{self.n} ({self.known} connus, {self.unk} inconnus)")
        return [
            ("Objets traités", n_txt),
            ("Justesse", pct(self.correct, self.known + self.unk)),
            ("Connus bien triés", pct(self.known_ok, self.known)),
            ("Mauvaise poubelle", f"{self.known_wrong + self.unk_in_bin} "
                                  f"(connus {self.known_wrong}, inconnus {self.unk_in_bin})"),
            ("Inconnus rejetés", pct(self.unk_rejected, self.unk)),
            ("Connus rejetés à tort", str(self.known_rejected)),
            ("Inférence moy / p95", ms(self.t_inf, 2)),
            ("Latence détection→couvercle", ms(self.lat_lid, 0)),
        ]

    def report(self):
        return "\n".join(f"{k:<29}{v}" for k, v in self.rows())


# ----------------------------------------------------------------- mode sans fenetre
def run_headless(model, picker, n, th, stats, rng_np):
    print(f"Traitement de {n} objets (seuil {th:.2f})...")
    for _ in range(n):
        path, truth, folder = picker.next()
        rgb96, _ = make_frames(path, False, False, False, rng_np)
        t_det = time.perf_counter()                      # le capteur vient de passer sous 15 cm
        probs, t_inf = model.predict(rgb96)
        pred, conf, decision = decide(probs, th)
        compute_ms = (time.perf_counter() - t_det) * 1000
        lat = compute_ms + (SERVO_MS if decision != UNK else 0)   # + ouverture simulee du couvercle
        stats.add("headless", path, folder, truth, probs, pred, conf, decision, th, t_inf, lat, "")
    print("\n=== MESURES SIMULATION ===")
    print(stats.report())
    print(f"Journal : {stats.log_path}")


def ask_image_file():
    """Boite de dialogue Windows/Linux/macOS pour choisir une image (tkinter, fourni avec Python)."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        parent=root, title="Choisir l'image d'un déchet",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tous les fichiers", "*.*")])
    root.destroy()
    return path or None


# ----------------------------------------------------------------- interface Pygame
def run_gui(model, picker, th, stats, opts, rng_np):
    import pygame
    pygame.init()
    arduino, arduino_status = None, "désactivé"
    if opts.arduino_port:
        try:
            arduino = ArduinoLink(opts.arduino_port, opts.arduino_baud)
            arduino_status = f"connecté · {opts.arduino_port}"
            print(f"Arduino connecté sur {opts.arduino_port} ({opts.arduino_baud} bauds)")
        except Exception as e:
            arduino_status = f"erreur · {e}"
            print(f"Arduino indisponible : {e}")
    W, H = 1280, 760
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("EcoSort – simulation (modèle int8 réel)")
    clock = pygame.time.Clock()
    font = lambda s, b=False: pygame.font.SysFont("segoeui,dejavusans,arial", s, bold=b)
    f_title, f_big, f_mid, f_small, f_val = font(24, True), font(30, True), font(17, True), font(15), font(15, True)
    f_help = font(14)

    BG, PANEL, INK, MUTED, LINE = (240, 243, 246), (255, 255, 255), (28, 34, 42), (105, 115, 128), (222, 227, 233)
    COL = [(229, 165, 20), (52, 120, 212), (118, 132, 148), (104, 159, 56), (214, 50, 50)]
    RED = COL[UNK]
    GREEN, OFF = (30, 135, 90), (200, 206, 213)
    CAM = pygame.Rect(30, 98, 320, 320)
    BIN_W, BIN_H, BIN_Y = 170, 112, 572
    BIN_X = [400, 592, 784, 976]
    TRACK_Y = 455                                         # hauteur de l'objet presente
    SENSOR_X = 1130                                       # capteur ultrason (pointe vers la gauche)
    PX_CM = 6.0                                           # echelle : 6 px par cm
    START_CM, STOP_CM = 100.0, 10.0
    HOLD_MS, MOTION_MAX = 450, 4.0                        # camera : objet proche et immobile -> capture
    REARM_DIFF = 9.0                                      # ecart (cadre) avec l'image triee -> nouvel objet
    BTN_TEL = pygame.Rect(W - 18 - 240, 14, 240, 38)
    BTN_CAM = pygame.Rect(BTN_TEL.x - 12 - 200, 14, 200, 38)
    BTN_UP = pygame.Rect(BTN_CAM.x - 12 - 240, 14, 240, 38)

    st = dict(phase="attente", t=0, obj=None, surf=None, cam=None, in96=None, x=0.0, y=float(TRACK_Y),
              lid=[0.0] * N_CLS, probs=None, decision=None, pred=None, conf=0.0, t_inf=0.0, lat=None,
              res=None, dist=None, next_ping=0, t_det=0.0, auto=opts.auto, noise=False, dark=False, blur=False,
              msg="ESPACE : objet du jeu de données  ·  O : importer une image  ·  C : caméra PC  ·  T : téléphone",
              processed=0, shot_done=False, bar_t=0,
              # camera en direct
              phone=False, live_blank=False,              # camera du telephone (sinon PC) ; image noire/attente
              live=None, live_count=-1, live_frame=None, live_probs=None, live_cam=None, live_in96=None,
              live_thumb=None, motion=99.0, near_since=0, armed=True, live_hist=[], live_dec=None,
              live_why=None, faces=[], face=False, last_dec=None, why=None, hit=None, confirm_x=0,
              delay=opts.delay)                     # delai entre deux tris (temps de deposer le dechet)
    use_video = os.path.isfile(str(opts.camera))          # --camera video.mp4
    presence = PresenceSensor()
    memory = Memory(MEMORY_PATH)                          # corrections apprises (touches 1-5)
    guard = FaceGuard()                                   # un visage n'est pas un dechet

    now_ms = pygame.time.get_ticks

    def actuate_arduino(decision):
        nonlocal arduino, arduino_status
        if arduino is None or decision == UNK:
            return
        label = CLASSES[decision]
        try:
            arduino.send(label)
            arduino_status = f"{opts.arduino_port} → {label.upper()}"
            print(f"PC → Arduino : {label.upper()}")
        except Exception as e:
            arduino_status = f"erreur · {e}"
            print(f"Envoi Arduino échoué : {e}")
            try:
                arduino.close()
            except Exception:
                pass
            arduino = None

    def x_for(cm):
        return SENSOR_X - 40 - cm * PX_CM

    def to_surf(pil):
        return pygame.image.fromstring(pil.tobytes(), pil.size, "RGB")

    def pert():
        return st["noise"], st["dark"], st["blur"]

    def pert_str():
        return "+".join(n for n, k in (("bruit", "noise"), ("sombre", "dark"), ("flou", "blur")) if st[k])

    def set_object(path, truth, folder, source, rgb96, cam, approach=True):
        st.update(obj=dict(path=path, truth=truth, folder=folder, source=source, rgb96=rgb96),
                  surf=to_surf(cam.resize((84, 84))), cam=to_surf(cam),
                  in96=pygame.transform.scale(to_surf(Image.fromarray(rgb96)), (144, 144)),
                  probs=None, decision=None, res=None, lat=None, y=float(TRACK_Y), t=pygame.time.get_ticks())
        if approach:                                      # l'objet arrive de loin vers le capteur
            st.update(x=x_for(START_CM), phase="approche", dist=START_CM, next_ping=0, msg="Objet en approche…")

    def new_object(force_unknown=False):
        if not picker.known:
            st.update(auto=False, msg="Pas d'images de démonstration (dossier images/) – O : importer  ·  C : caméra PC  ·  T : téléphone")
            return
        path, truth, folder = picker.next(force_unknown)
        rgb96, cam = make_frames(path, *pert(), rng_np, CAM.w)
        set_object(path, truth, folder, "jeu", rgb96, cam)

    def import_image(path):
        if not path:
            return
        if st["phase"] != "attente":
            st["msg"] = "Attendez la fin du tri en cours avant d'importer une image"
            return
        try:
            rgb96, cam = make_frames(path, *pert(), rng_np, CAM.w)
        except Exception as e:                            # fichier illisible ou pas une image
            st["msg"] = f"Image illisible : {os.path.basename(path)} ({e.__class__.__name__})"
            return
        if st["live"]:
            stop_live()
        truth, folder = truth_from_path(path, picker.unknown_folders)
        set_object(path, truth, folder, "import", rgb96, cam)
        st["obj"]["face"] = bool(guard.faces(np.asarray(cam)))
        st["msg"] = f"Image importée : {os.path.basename(path)} – en approche…"

    # --------------------------------------------------------- camera en direct
    def find_camera(phone):
        """Camera a ouvrir, cherchee a chaque demarrage (son numero peut changer) ; None si elle est absente."""
        cams, want = list_cameras(), str(opts.camera)
        if phone:
            return next((c for c in cams if c.kind == "TEL"), None)
        return (next((c for c in cams if want == str(c.index)), None) or next((c for c in cams if c.kind == "PC"), None)
                or next((c for c in cams if c.kind != "TEL"), None))

    def cam_label():
        return "téléphone" if st["phone"] else "vidéo" if use_video else "PC"

    def toggle_camera(phone):
        """C / T ou boutons : demarre la camera du PC / du telephone, ou l'arrete si c'est elle qui tourne.
        L'autre camera est toujours fermee avant."""
        if st["live"]:
            same = st["phone"] == phone
            if not same and st["phase"] != "attente":
                st["msg"] = "Attendez la fin du tri en cours avant de changer de caméra"
                return
            stop_live()
            if same:
                return
        if st["phase"] == "attente":
            start_live(phone)

    def start_live(phone):
        st["phone"] = phone
        source = opts.camera
        if phone or not use_video:
            cam = find_camera(phone)
            if cam is None:
                st["msg"] = ("Téléphone non détecté : activez-le comme caméra dans Mobile connecté (ou DroidCam, Iriun…), puis T"
                             if phone else "Aucune webcam détectée – branchez-la puis C, ou T pour le téléphone")
                return
            source = cam.index
        # telephone : camera arriere, pas d'effet miroir
        st.update(live=LiveCamera(source, mirror=not phone), live_blank=False, live_count=-1, live_frame=None, live_probs=None, live_cam=None,
                  live_in96=None, live_thumb=None, armed=True, near_since=0, dist=None, auto=False,
                  live_hist=[], live_dec=None, live_why=None, faces=[], face=False, last_dec=None,
                  probs=None, decision=None, msg=f"Ouverture de la caméra ({cam_label()})…")
        presence.reset()

    def stop_live():
        if st["live"]:
            st["live"].close()
        st.update(live=None, live_frame=None, live_probs=None, dist=None, faces=[], face=False,
                  msg="Caméra arrêtée – ESPACE : objet du jeu de données  ·  O : importer  ·  C : PC  ·  T : téléphone")

    def capture_live(now):
        """Le 'capteur' a declenche : on fige le cadre de detection et on le classe."""
        frame = st["live_frame"]
        if frame is None:
            return
        t_det = time.perf_counter()
        pil = Image.fromarray(roi_crop(frame))            # le modele ne voit que le cadre vert
        os.makedirs(CAPTURE_DIR, exist_ok=True)
        origin = "telephone" if st["phone"] else "camera"       # nom de fichier et colonne `dossier` du journal
        path = os.path.join(CAPTURE_DIR, origin + time.strftime("_%Y%m%d_%H%M%S.jpg"))
        pil.save(path, quality=92)
        rgb96, cam = frames_from_pil(pil, *pert(), rng_np, CAM.w)
        hist = st["live_hist"]
        set_object(path, None, origin, "camera", rgb96, cam, approach=False)
        st["obj"]["face"] = st["face"]
        presence.mark_capture()
        st.update(x=x_for(STOP_CM), armed=False, near_since=0, live_hist=[])
        detect(now, t_det, hist)
        st["last_dec"] = st["decision"]

    def update_live(now):
        cam = st["live"]
        if cam.error:
            err = cam.error
            stop_live()
            st["msg"] = err
            return
        frame, count = cam.read()
        if frame is None or count == st["live_count"]:
            return
        st["live_count"], st["live_frame"] = count, frame
        phone = st["phone"]
        st["live_blank"] = is_blank(frame) if phone else frame.max() < 12
        if st["live_blank"]:                              # cache ferme / camera occupee / telephone pas encore pret
            presence.reset()
            st["live_frame"] = None                       # rien a capturer avec ESPACE
            if st["phase"] == "attente":
                st.update(dist=None, live_probs=None, live_cam=to_surf(Image.fromarray(frame).resize(CAM.size)),
                          live_in96=None, live_thumb=None,
                          msg=("En attente du téléphone : déverrouillez-le et acceptez le partage de la caméra" if phone else
                               "Image noire : ouvrez le cache de la webcam (ou touche caméra) / fermez Teams, Zoom…"))
            return
        roi = roi_crop(frame)
        dist, st["motion"] = presence.update(roi)         # presence calculee dans le cadre seulement
        if st["phase"] != "attente":
            return
        st["dist"] = dist
        st["faces"] = guard.faces(frame)
        face = st["face"] = FaceGuard.inside(st["faces"], roi_box())
        near = dist is not None and dist < TRIGGER_CM

        # apercu continu : le modele tourne sur chaque image ; moyenne des dernieres images quand l'objet
        # est tenu immobile (une image isolee floue ou mal eclairee ne decide pas seule)
        rgb96, _ = frames_from_pil(Image.fromarray(roi), *pert(), rng_np, None)
        probs, _ = model.predict(rgb96)
        hit = memory.match(model.embedding())
        st["live_hist"] = (st["live_hist"] + [probs])[-6:] if near and st["motion"] <= MOTION_MAX else []
        st["live_probs"] = np.mean(st["live_hist"], axis=0) if st["live_hist"] else probs
        d = decide(st["live_probs"], th[0])[2]
        st["live_dec"], st["live_why"] = ((UNK, "visage") if face else (hit[0], "mémoire") if hit else (d, None))
        view = degrade(Image.fromarray(frame).resize(CAM.size, Image.BILINEAR), *pert(), rng_np)
        st.update(live_cam=to_surf(view), live_thumb=to_surf(Image.fromarray(roi).resize((84, 84))),
                  live_in96=pygame.transform.scale(to_surf(Image.fromarray(rgb96)), (144, 144)))

        if dist is None:
            st["msg"] = "Calibrage du fond… laissez le cadre vert vide quelques instants"
            return
        if not st["armed"]:
            # apres un tri : `delay` secondes pour deposer le dechet, puis on se rearme des que le cadre est
            # vide, que son contenu a change (autre dechet) ou que le modele voit une autre classe
            left = st["delay"] * 1000 - (now - st["t"])
            if left > 0:
                st["msg"] = f"Déposez le déchet – prochain tri possible dans {left / 1000:.1f} s"
                return
            other = near and st["live_dec"] not in (UNK, st["last_dec"])
            if not near or presence.diff_last > REARM_DIFF or other:
                st.update(armed=True, near_since=0)
            else:
                st["msg"] = "Même déchet toujours dans le cadre : retirez-le ou montrez-en un autre (ESPACE : retrier)"
                return
        if face:
            st.update(near_since=0, msg="Visage dans le cadre : pas un déchet – approchez le déchet de la caméra")
        elif near:
            st["near_since"] = st["near_since"] or now
            if st["motion"] > MOTION_MAX:                 # l'objet bouge encore : image floue
                st["near_since"] = now
            if now - st["near_since"] >= HOLD_MS:
                capture_live(now)
            else:
                st["msg"] = "Déchet détecté – tenez-le immobile…"
        else:
            st.update(near_since=0, msg="Prêt – présentez un déchet dans le cadre vert (ESPACE : capturer)")

    def correct(label):
        """Touches 1-5 : le dernier objet trie etait en fait `label` -> memorise (voir Memory)."""
        if st["obj"] is None or st["probs"] is None:
            st["msg"] = "Rien à corriger : triez d'abord un objet, puis 1 plastique · 2 papier · 3 métal · 4 organique · 5 inconnu"
            return
        memory.add(mem_examples(model, st["obj"]["rgb96"]), label)
        st["msg"] = (f"Mémorisé : « {LABELS[label]} » ({memory.counts()[label]} exemples) – "
                     f"reconnu la prochaine fois (ESPACE : retrier)")

    def record(lat):
        o = st["obj"]
        st["lat"] = lat
        st["res"] = stats.add({"jeu": "gui"}.get(o["source"], o["source"]), o["path"], o["folder"], o["truth"],
                              st["probs"], st["pred"], st["conf"], st["decision"], th[0], st["t_inf"], lat,
                              pert_str())
        st["processed"] += 1

    def ready_msg():
        return ("Déposez le déchet…" if st["live"]
                else "Prêt – ESPACE : objet suivant  ·  O : importer  ·  C : caméra")

    # --------------------------------------------------------- logique (machine a etats)
    def step(now, dt):
        if st["live"]:
            update_live(now)
        ph, el = st["phase"], now - st["t"]
        if ph == "attente":
            if not st["live"]:
                st["dist"] = None
                if st["auto"] and el > max(700, st["delay"] * 1000):
                    new_object()
        elif ph == "approche":
            # l'objet avance vers le capteur ; le HC-SR04 mesure toutes les 60 ms
            cm = max(STOP_CM, START_CM - el * 0.09)
            st["x"] = x_for(cm)
            if now >= st["next_ping"]:
                st["dist"] = cm
                st["next_ping"] = now + SENSOR_PERIOD_MS
                if cm < TRIGGER_CM:
                    detect(now)
        elif ph == "ouverture":                           # servo : 0 -> 90 deg en ~150 ms
            i = st["decision"]
            st["lid"][i] = min(1.0, el / SERVO_MS)
            if st["lid"][i] >= 1.0:
                record((time.perf_counter() - st["t_det"]) * 1000)
                st.update(phase="chute", t=now, msg=f"Couvercle {LABELS[i]} ouvert – l'objet tombe")
        elif ph == "chute":
            i = st["decision"]
            x0, tx = x_for(STOP_CM), BIN_X[i] + BIN_W / 2
            k = min(1.0, el / 650)
            st["x"] = x0 + (tx - x0) * min(1.0, k * 1.6)
            st["y"] = TRACK_Y + (BIN_Y + 40 - TRACK_Y) * k * k
            if k >= 1:
                st.update(phase="ouvert", t=now, surf=None, msg=f"Déchet déposé dans la poubelle {LABELS[i]}")
        elif ph == "ouvert":
            if el > 450:
                st.update(phase="fermeture", t=now)
        elif ph == "fermeture":
            i = st["decision"]
            st["lid"][i] = max(0.0, 1 - el / 300)
            if st["lid"][i] <= 0:
                st.update(phase="attente", t=now, msg=ready_msg())
        elif ph == "rejet":                               # LED rouge, l'objet est repris
            st["x"] -= dt * 0.25
            if el > 1500:
                st.update(phase="attente", t=now, surf=None, msg=ready_msg())

    def detect(now, t_det=None, hist=None):
        st["t_det"] = t_det or time.perf_counter()        # instant ou le capteur a declenche
        o = st["obj"]
        probs, t_inf = model.predict(o["rgb96"])
        real = o["source"] in ("camera", "import")        # objets reels : memoire + garde visage
        hit = memory.match(model.embedding()) if real else None
        if hist:                                          # camera : moyenne avec les images tenues immobiles
            probs = np.mean(list(hist) + [probs], axis=0)
        pred, conf, decision = decide(probs, th[0])
        why = None
        if real and o.get("face"):
            decision, why = UNK, "visage"
        elif hit:
            decision, why = hit[0], "mémoire"
        now = pygame.time.get_ticks()                     # le servo demarre apres l'inference
        st.update(probs=probs, pred=pred, conf=conf, decision=decision, t_inf=t_inf, bar_t=now, why=why, hit=hit)
        if decision == UNK:
            record((time.perf_counter() - st["t_det"]) * 1000)      # detection -> LED rouge
            reason = ("visage détecté : ce n'est pas un déchet" if why == "visage" else
                      "mémoire : objet appris comme inconnu" if why == "mémoire" else
                      f"Inconnu (confiance {conf:.2f} < seuil {th[0]:.2f})")
            st.update(phase="rejet", t=now, msg=f"{reason} : aucune poubelle ne s'ouvre, LED rouge")
        else:
            actuate_arduino(decision)
            st.update(phase="ouverture", t=now, msg=f"Ouverture du couvercle {LABELS[decision]}…"
                      + (f"  (mémoire : {hit[2]} exemple(s) proche(s))" if why == "mémoire" else ""))

    # --------------------------------------------------------- dessin
    def panel(rect, title=None):
        pygame.draw.rect(screen, PANEL, rect, border_radius=10)
        pygame.draw.rect(screen, LINE, rect, 1, border_radius=10)
        if title:
            screen.blit(f_mid.render(title, True, INK), (rect.x + 16, rect.y + 10))

    def text(s, pos, f=None, c=INK, anchor="topleft"):
        surf = (f or f_small).render(s, True, c)
        r = surf.get_rect(**{anchor: pos})
        screen.blit(surf, r)
        return r

    def button(rect, label, active=False):
        hover = rect.collidepoint(pygame.mouse.get_pos())
        bg = RED if active else ((38, 98, 180) if hover else COL[1])
        pygame.draw.rect(screen, bg, rect, border_radius=8)
        text(label, rect.center, f_mid, (255, 255, 255), "center")

    def led(pos, color, on, label):
        if on:
            pygame.draw.circle(screen, tuple(min(255, int(v * 0.5 + 128)) for v in color), pos, 17)
        pygame.draw.circle(screen, color if on else OFF, pos, 11)
        pygame.draw.circle(screen, INK, pos, 11, 1)
        text(label, (pos[0], pos[1] + 16), c=MUTED, anchor="midtop")

    def draw_bin(i):
        x, y = BIN_X[i], BIN_Y
        body = [(x, y), (x + BIN_W, y), (x + BIN_W - 14, y + BIN_H), (x + 14, y + BIN_H)]
        pygame.draw.polygon(screen, COL[i], body)
        pygame.draw.polygon(screen, INK, body, 2)
        text(LABELS[i].upper(), (x + BIN_W / 2, y + BIN_H / 2), f_mid, (255, 255, 255), "center")
        a = np.radians(st["lid"][i] * 90)                 # couvercle articule a gauche
        p0, L = np.array([x - 4.0, y]), BIN_W + 8
        d, nrm = np.array([np.cos(a), -np.sin(a)]), np.array([-np.sin(a), -np.cos(a)]) * 11
        pts = [tuple(p) for p in (p0, p0 + d * L, p0 + d * L + nrm, p0 + nrm)]
        pygame.draw.polygon(screen, tuple(int(v * 0.72) for v in COL[i]), pts)
        pygame.draw.polygon(screen, INK, pts, 2)
        text(f"servo {int(round(st['lid'][i] * 90))}°", (x + BIN_W / 2, y + BIN_H + 6), c=MUTED,
             anchor="midtop")

    def bars(r, probs, grow):
        bx, bw = r.x + 110, 260
        for i, c in enumerate(CLASSES):
            yy = r.y + 48 + i * 26
            text(c, (r.x + 16, yy))
            pygame.draw.rect(screen, (232, 235, 239), (bx, yy + 2, bw, 18), border_radius=4)
            pygame.draw.rect(screen, COL[i], (bx, yy + 2, bw * float(probs[i]) * grow, 18), border_radius=4)
            text(f"{probs[i] * 100:5.1f} %", (bx + bw + 10, yy))
        sx = bx + bw * th[0]
        pygame.draw.line(screen, RED, (sx, r.y + 46), (sx, r.y + 150), 2)
        text(f"seuil {th[0]:.2f}", (sx, r.y + 152), c=RED, anchor="midtop")

    def draw():
        screen.fill(BG)
        live, idle = st["live"] is not None, st["phase"] == "attente"
        text("EcoSort – poubelle intelligente", (30, 20), f_title)
        text(f"Arduino : {arduino_status}", (30, 47), f_help, GREEN if arduino else MUTED)
        button(BTN_UP, "Importer une image  (O)")
        on_pc, on_tel = live and not st["phone"], live and st["phone"]
        button(BTN_CAM, "Arrêter PC  (C)" if on_pc else "Caméra PC  (C)", active=on_pc)
        button(BTN_TEL, "Arrêter téléphone  (T)" if on_tel else "Caméra téléphone  (T)", active=on_tel)

        # camera
        cr = pygame.Rect(18, 62, 344, 380)
        panel(cr, f"Caméra {cam_label()}" if live else "Caméra")
        view = CAM.move(0, 2)
        if live and idle:
            if st["live_cam"] is not None:
                screen.blit(st["live_cam"], view)
                bx, by, bw, bh = roi_box()
                roi_r = pygame.Rect(view.x + bx * view.w, view.y + by * view.h, bw * view.w, bh * view.h)
                c_roi = (RED if st["face"] else GREEN if st["armed"] else (250, 250, 250))
                pygame.draw.rect(screen, c_roi, roi_r, 3)
                text("cadre de détection", (roi_r.x + 4, roi_r.y + 2), f_help, c_roi)
                for fx, fy, fw, fh in st["faces"]:
                    fr = pygame.Rect(view.x + fx * view.w, view.y + fy * view.h, fw * view.w, fh * view.h)
                    pygame.draw.rect(screen, RED, fr, 2)
                    text("visage", (fr.x, fr.bottom + 1), f_help, RED)
            else:
                pygame.draw.rect(screen, (226, 230, 235), view)
                text("ouverture de la caméra…", view.center, c=MUTED, anchor="center")
        elif st["phase"] not in ("attente", "approche") and st["cam"] is not None:
            screen.blit(st["cam"], view)
        else:
            pygame.draw.rect(screen, (226, 230, 235), view)
            text("en attente de détection" if st["phase"] == "approche" else "aucun objet",
                 view.center, c=MUTED, anchor="center")
        pygame.draw.rect(screen, INK, view, 2)
        if live:
            waiting = st["live_blank"] or st["live_cam"] is None
            blink = not waiting and (pygame.time.get_ticks() // 500) % 2 == 0
            pygame.draw.circle(screen, RED if blink else OFF, (cr.right - 96, cr.y + 21), 6)
            text("ATTENTE" if waiting else "EN DIRECT", (cr.right - 84, cr.y + 12), f_val, MUTED if waiting else RED)
        elif st["obj"] is not None and st["obj"]["source"] == "import" and not idle:
            text("image importée", (cr.right - 16, cr.y + 13), c=MUTED, anchor="topright")
        if pert_str():
            text("perturbation : " + pert_str().replace("+", ", "), (CAM.x, view.bottom + 4), c=RED)

        # capteur ultrason (en mode camera : presence calculee sur l'image)
        r = pygame.Rect(18, 452, 344, 92)
        panel(r, "Présence (caméra, remplace l'ultrason)" if live else "Capteur ultrason HC-SR04")
        bar = pygame.Rect(r.x + 16, r.y + 40, r.w - 32, 14)
        pygame.draw.rect(screen, (226, 230, 235), bar, border_radius=7)
        if st["dist"] is not None:
            frac = 1 - min(START_CM, st["dist"]) / START_CM
            pygame.draw.rect(screen, GREEN if st["dist"] < TRIGGER_CM else COL[1],
                             (bar.x, bar.y, bar.w * frac, bar.h), border_radius=7)
        tx = bar.x + bar.w * (1 - TRIGGER_CM / START_CM)
        pygame.draw.line(screen, RED, (tx, bar.y - 5), (tx, bar.bottom + 5), 2)
        dist_s = f"{st['dist']:.1f} cm" if st["dist"] is not None else "-- cm"
        if live and presence.calibrating:
            text("calibrage du fond…", (bar.x, bar.bottom + 8), c=MUTED)
        else:
            text(f"distance{' équiv.' if live else ''} {dist_s}   (détection < {TRIGGER_CM:.0f} cm)",
                 (bar.x, bar.bottom + 8))

        # entree du modele
        r = pygame.Rect(18, 554, 344, 162)
        panel(r)
        text("Entrée du modèle", (r.x + 16, r.y + 12), f_mid)
        text("96×96 RGB → int8", (r.x + 16, r.y + 36), c=MUTED)
        cnt = memory.counts()
        text(f"Mémoire : {len(memory)} exemples", (r.x + 16, r.y + 62), f_val)
        text(f"plast. {cnt[0]} · papier {cnt[1]}", (r.x + 16, r.y + 82), c=MUTED)
        text(f"métal {cnt[2]} · orga. {cnt[3]}", (r.x + 16, r.y + 100), c=MUTED)
        text(f"inconnu {cnt[4]}", (r.x + 16, r.y + 118), c=MUTED)
        text("corriger : touches 1 à 5", (r.x + 16, r.y + 138), f_help, c=MUTED)
        box = pygame.Rect(r.right - 160, r.y + 9, 144, 144)
        in96 = (st["live_in96"] if live and idle else
                st["in96"] if st["phase"] not in ("attente", "approche") else None)
        if in96 is not None:
            screen.blit(in96, box)
        else:
            pygame.draw.rect(screen, (226, 230, 235), box)
        pygame.draw.rect(screen, INK, box, 1)

        # decision du modele
        r = pygame.Rect(380, 62, 520, 262)
        panel(r, "Décision du modèle")
        text(f"{model.backend} · {model.size_kb:.0f} Ko · seuil {th[0]:.2f}", (r.right - 16, r.y + 13),
             c=MUTED, anchor="topright")
        if live and idle and st["live_probs"] is not None:            # apercu continu, pas de tri
            bars(r, st["live_probs"], 1.0)
            d = st["live_dec"] if st["live_dec"] is not None else decide(st["live_probs"], th[0])[2]
            text("aperçu en direct :", (r.x + 16, r.y + 186), c=MUTED)
            text(LABELS[d], (r.x + 150, r.y + 180), f_mid, COL[d])
            if st["live_why"]:
                text({"visage": "(visage : pas un déchet)", "mémoire": "(d'après la mémoire)"}[st["live_why"]],
                     (r.x + 260, r.y + 186), c=MUTED)
            text("déchet dans le cadre vert, proche et immobile → tri automatique", (r.x + 16, r.y + 236),
                 c=MUTED)
        elif st["probs"] is not None:
            bars(r, st["probs"], min(1.0, (pygame.time.get_ticks() - st["bar_t"]) / 150))
            d = st["decision"]
            text(LABELS[d].upper(), (r.x + 16, r.y + 180), f_big, COL[d])
            truth = st["obj"]["truth"]
            if truth is not None and st["res"] is not None:
                good = st["res"] in ("correct", "inconnu_rejete")
                text(f"vérité : {LABELS[truth]} ({st['obj']['folder']})", (r.x + 230, r.y + 182), c=MUTED)
                text({"correct": "correct", "inconnu_rejete": "inconnu rejeté : correct",
                      "connu_rejete": "rejeté à tort", "mauvaise_poubelle": "MAUVAISE POUBELLE"}[st["res"]],
                     (r.x + 230, r.y + 202), f_mid, GREEN if good else RED)
            elif truth is None:
                text(f"confiance {st['conf']:.2f} · vérité non connue", (r.x + 230, r.y + 180), c=MUTED)
                if st["why"] == "visage":
                    text("visage détecté → rejeté", (r.x + 230, r.y + 200), f_val, RED)
                elif st["why"] == "mémoire":
                    text(f"décidé par la mémoire (similarité {st['hit'][1]:.2f})", (r.x + 230, r.y + 200),
                         f_val, GREEN)
                else:
                    text("erreur ? touche 1 2 3 4 5 pour corriger", (r.x + 230, r.y + 200), c=MUTED)
            lat_s = f"{st['lat']:.0f} ms" if st["lat"] is not None else "..."
            text(f"inférence {st['t_inf']:.2f} ms  ·  latence détection → "
                 f"{'LED' if d == UNK else 'couvercle'} {lat_s}", (r.x + 16, r.y + 236), c=INK)
        else:
            text("en attente d'une image…", (r.x + 16, r.y + 56), c=MUTED)

        # mesures
        r = pygame.Rect(916, 62, 346, 262)
        panel(r, "Mesures")
        for k, (lab, val) in enumerate(stats.rows()):
            yy = r.y + 44 + k * 26
            text(lab, (r.x + 14, yy), c=MUTED)
            text(val, (r.right - 14, yy), f_val, INK, "topright")

        # scene : capteur, objet, poubelles, LED
        r = pygame.Rect(380, 340, 882, 376)
        panel(r)
        pygame.draw.line(screen, LINE, (r.x + 20, TRACK_Y + 46), (SENSOR_X - 20, TRACK_Y + 46), 3)
        sens = pygame.Rect(SENSOR_X - 24, TRACK_Y - 34, 30, 68)
        pygame.draw.rect(screen, (40, 90, 160), sens, border_radius=4)
        for dy in (-16, 16):
            pygame.draw.circle(screen, (210, 215, 222), (sens.x + 6, sens.centery + dy), 11)
            pygame.draw.circle(screen, INK, (sens.x + 6, sens.centery + dy), 11, 1)
        text("HC-SR04 + caméra", (sens.centerx, sens.y - 8), c=MUTED, anchor="midbottom")
        sensing = st["phase"] == "approche" or (live and idle and st["dist"] is not None)
        if sensing:                                                    # ondes ultrason
            ph = (pygame.time.get_ticks() // 80) % 4
            for k in range(3):
                rad = 22 + ((k * 14 + ph * 5) % 42)
                pygame.draw.arc(screen, COL[1], (sens.x - rad, sens.centery - rad, 2 * rad, 2 * rad),
                                np.radians(140), np.radians(220), 2)
        tx = x_for(TRIGGER_CM)
        pygame.draw.line(screen, RED, (tx, TRACK_Y - 50), (tx, TRACK_Y + 50), 1)
        text("15 cm", (tx, TRACK_Y + 52), c=RED, anchor="midtop")
        for i in range(N_CLS):
            draw_bin(i)
        led((1205, BIN_Y + 40), RED, st["phase"] == "rejet", "inconnu")
        if live and idle and st["live_thumb"] is not None and st["dist"] is not None and st["dist"] < 60:
            xo = x_for(max(STOP_CM, st["dist"]))                       # l'objet tenu devant la camera
            screen.blit(st["live_thumb"], st["live_thumb"].get_rect(center=(int(xo), TRACK_Y)))
        elif st["surf"] is not None and st["phase"] != "attente":
            screen.blit(st["surf"], st["surf"].get_rect(center=(int(st["x"]), int(st["y"]))))
        text(st["msg"], (r.x + 20, r.y + 14), f_mid)
        text(f"délai entre deux tris : {st['delay']:.1f} s  (+/−)", (r.x + 336, r.y + 38), c=MUTED)
        if live and idle and not st["armed"] and not presence.calibrating:   # compte a rebours du delai
            frac = min(1.0, (now_ms() - st["t"]) / max(1, st["delay"] * 1000))
            pygame.draw.rect(screen, LINE, (r.x + 20, r.y + 46, 300, 8), border_radius=4)
            pygame.draw.rect(screen, GREEN, (r.x + 20, r.y + 46, 300 * frac, 8), border_radius=4)

        # aide
        pygame.draw.rect(screen, (226, 230, 235), (0, H - 34, W, 34))
        on = lambda k: "[x]" if st[k] else "[ ]"
        text(f"ESPACE objet/capture · O importer · C caméra PC · T téléphone · F fond · A auto {on('auto')} · U inconnu · "
             f"N/D/B bruit/sombre/flou · ↑↓←→ seuil · +/− délai · 1-5 corriger · "
             f"X oublier · R reset · Échap", (16, H - 26), f_help)

    def open_dialog():
        if st["phase"] != "attente":
            st["msg"] = "Attendez la fin du tri en cours avant d'importer une image"
            return
        try:
            import_image(ask_image_file())
        except Exception as e:                            # tkinter absent ou bloque
            st["msg"] = f"Boîte de dialogue indisponible ({e.__class__.__name__}) : glissez l'image sur la fenêtre"

    if opts.live:
        wanted = next((c for c in list_cameras() if str(opts.camera) == str(c.index)), None)
        start_live(str(opts.camera).lower() in ("tel", "telephone", "téléphone") or bool(wanted and wanted.kind == "TEL"))
    if opts.image:
        import_image(opts.image)

    # 1 plastique, 2 papier, 3 metal, 4 organique, 5 (ou 0) inconnu ; scancodes : rangee du haut meme en AZERTY (& e " ')
    DIGITS = {pygame.K_1: 0, pygame.K_KP1: 0, pygame.K_2: 1, pygame.K_KP2: 1, pygame.K_3: 2, pygame.K_KP3: 2,
              pygame.K_4: 3, pygame.K_KP4: 3, pygame.K_5: UNK, pygame.K_KP5: UNK, pygame.K_0: UNK, pygame.K_KP0: UNK}
    SCANS = {30: 0, 31: 1, 32: 2, 33: 3, 34: UNK, 39: UNK}
    running, last = True, pygame.time.get_ticks()
    while running:
        now = pygame.time.get_ticks()
        dt, last = now - last, now
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.DROPFILE:
                import_image(e.file)
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if BTN_UP.collidepoint(e.pos):
                    open_dialog()
                elif BTN_CAM.collidepoint(e.pos):
                    toggle_camera(phone=False)
                elif BTN_TEL.collidepoint(e.pos):
                    toggle_camera(phone=True)
            elif e.type == pygame.KEYDOWN:
                k, idle = e.key, st["phase"] == "attente"
                if k == pygame.K_ESCAPE:
                    running = False
                elif k == pygame.K_SPACE and idle:
                    capture_live(now) if st["live"] else new_object()
                elif k == pygame.K_u and idle and not st["live"]:
                    new_object(force_unknown=True)
                elif k == pygame.K_o:
                    open_dialog()
                elif k == pygame.K_c:
                    toggle_camera(phone=False)
                elif k == pygame.K_t:
                    toggle_camera(phone=True)
                elif k == pygame.K_f and st["live"]:
                    presence.reset()
                    st["armed"] = True
                elif k == pygame.K_a and not st["live"]:
                    st["auto"] = not st["auto"]
                elif k in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT):
                    step_th = {pygame.K_UP: 0.05, pygame.K_DOWN: -0.05, pygame.K_RIGHT: 0.01, pygame.K_LEFT: -0.01}[k]
                    th[0] = round(min(0.99, max(0.34, th[0] + step_th)), 2)
                elif k == pygame.K_n:
                    st["noise"] = not st["noise"]
                elif k == pygame.K_d:
                    st["dark"] = not st["dark"]
                elif k == pygame.K_b:
                    st["blur"] = not st["blur"]
                elif k in (pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_EQUALS):
                    st["delay"] = min(10.0, st["delay"] + 0.5)
                elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    st["delay"] = max(0.0, st["delay"] - 0.5)
                elif k == pygame.K_r:
                    stats.reset()
                elif k == pygame.K_x:                     # deux appuis pour vider la memoire
                    if now - st["confirm_x"] < 3000:
                        memory.clear()
                        st.update(confirm_x=0, msg="Mémoire de corrections effacée")
                    else:
                        st.update(confirm_x=now, msg="Appuyez encore sur X pour effacer la mémoire de corrections")
                elif DIGITS.get(k, SCANS.get(getattr(e, "scancode", -1))) is not None:
                    correct(DIGITS.get(k, SCANS.get(getattr(e, "scancode", -1))))
        step(now, dt)
        draw()
        pygame.display.flip()
        if opts.screenshot and not st["shot_done"] and st["phase"] in ("chute", "rejet"):
            pygame.image.save(screen, opts.screenshot)
            st["shot_done"] = True
        if opts.max_objects and st["processed"] >= opts.max_objects and st["phase"] == "attente":
            running = False
        clock.tick(60)
    if st["live"]:
        st["live"].close()
    if arduino is not None:
        arduino.close()
    pygame.quit()
    print("\n=== MESURES SIMULATION ===")
    print(stats.report())
    print(f"Journal : {stats.log_path}")


def main():
    ap = argparse.ArgumentParser(description="Simulation EcoSort avec le modele int8 reel")
    ap.add_argument("--model", default=os.path.join(HERE, "ecosort_int8.tflite"))
    ap.add_argument("--images", help="dossier contenant plastic/ paper/ cardboard/ metal/ biological/ ... (defaut : ./images)")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="seuil de rejet (defaut 0.70)")
    ap.add_argument("--unknown-ratio", type=float, default=0.25, help="part d'objets inconnus tires (defaut 0.25)")
    ap.add_argument("--auto", action="store_true", help="demarrer en mode automatique")
    ap.add_argument("--live", action="store_true", help="demarrer avec la camera en direct")
    ap.add_argument("--camera", default="pc",
                    help="pc (defaut), tel (telephone), numero de camera, ou chemin d'une video")
    ap.add_argument("--arduino-port", help="port série Arduino (ex. COM3) : envoie les décisions Pygame aux servos")
    ap.add_argument("--arduino-baud", type=int, default=115200, help="vitesse série Arduino (defaut 115200)")
    ap.add_argument("--delai", dest="delay", type=float, default=2.0,
                    help="secondes entre deux tris, le temps de deposer le dechet (defaut 2.0 ; touches +/-)")
    ap.add_argument("--image", help="trier cette image au demarrage (comme le bouton Importer)")
    ap.add_argument("--headless", type=int, metavar="N", help="traiter N images sans fenetre et afficher les mesures")
    ap.add_argument("--max-objects", type=int, default=0, help="fermer la fenetre apres N objets")
    ap.add_argument("--screenshot", help="enregistrer une capture d'ecran (PNG) du premier tri ou rejet")
    ap.add_argument("--log", default=os.path.join(HERE, "simulation_log.csv"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rng, rng_np = random.Random(a.seed), np.random.default_rng(a.seed)
    model = Model(a.model)
    root = find_image_root(a.images)
    if root is None and a.headless:
        sys.exit("--headless a besoin d'images : dossier images/<classe>/ a cote du script, ou --images DOSSIER")
    known, unknown = load_images(root) if root else ([], [])
    picker = Picker(known, unknown, a.unknown_ratio, rng)
    stats = Stats(a.log)
    print(f"Modele : {a.model} ({model.size_kb:.0f} Ko, {model.backend}) | entree scale={model.in_s:.5f} "
          f"zp={model.in_zp} | sortie scale={model.out_s:.5f} zp={model.out_zp}")
    print(f"Images : {root or 'aucune'} | {len(known)} connues, {len(unknown)} inconnues | seuil {a.threshold:.2f}")
    if a.headless:
        run_headless(model, picker, a.headless, a.threshold, stats, rng_np)
    else:
        run_gui(model, picker, [a.threshold], stats, a, rng_np)


if __name__ == "__main__":
    main()
