"""
EcoSort – pont PC <-> Arduino Uno (option si vous n'avez pas encore l'ESP32-S3).

Le PC fait la vision (webcam + modèle int8 ecosort_int8.tflite), l'Uno fait la décision et les actionneurs.
  - L'Uno envoie "CAPTURE,..." quand le capteur ultrason détecte un objet.
  - Ce script capture une image, exécute le modèle int8 et renvoie "<classe>,<confiance>".

Utilisation :
  pip install tensorflow opencv-python pyserial numpy
  python pc_bridge.py --port COM3                 # Windows   (Linux : /dev/ttyUSB0, macOS : /dev/cu.usbmodem*)
  python pc_bridge.py --image bouteille.jpg       # tester une image sans Arduino
  python pc_bridge.py --webcam                    # tester la webcam en continu sans Arduino

Avec la simulation Wokwi pour VS Code (circuit simulé + vrai modèle sur le PC) :
  python pc_bridge.py --port rfc2217://localhost:4000 --images ../simulation_pygame/images
  -> à chaque "CAPTURE" de l'Uno simulé, une image de test est classée et le résultat renvoyé au circuit.
"""
import argparse, os, random, time
import numpy as np
import cv2
import tensorflow as tf

CLASSES = ["plastique", "papier", "metal", "organique"]   # ordre des sorties du modèle v4
IMG = 96


class Model:
    def __init__(self, path):
        self.it = tf.lite.Interpreter(model_path=path)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.in_s, self.in_zp = self.inp["quantization"]
        self.out_s, self.out_zp = self.out["quantization"]

    def predict(self, bgr):
        # recadrage carré central pour toutes les images, comme à l'entraînement (modèle v4)
        h, w = bgr.shape[:2]
        s = min(h, w)
        bgr = bgr[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
        rgb = cv2.cvtColor(cv2.resize(bgr, (IMG, IMG), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        q = np.clip(np.round(rgb.astype(np.float32) / self.in_s + self.in_zp), -128, 127).astype(np.int8)
        t0 = time.perf_counter()
        self.it.set_tensor(self.inp["index"], q[None])
        self.it.invoke()
        raw = self.it.get_tensor(self.out["index"])[0].astype(np.float32)
        probs = (raw - self.out_zp) * self.out_s
        return int(probs.argmax()), float(probs.max()), (time.perf_counter() - t0) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ecosort_int8.tflite")
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--image")
    ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--images", help="dossier d'images (sous-dossiers par classe) à la place de la webcam")
    a = ap.parse_args()
    m = Model(a.model)

    if a.image:
        c, p, ms = m.predict(cv2.imread(a.image))
        print(f"{CLASSES[c]},{p:.2f}   (inférence {ms:.1f} ms)")
        return

    files = []
    if a.images:
        for r, _, fs in os.walk(a.images):
            files += [os.path.join(r, f) for f in fs if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    cam = None if files else cv2.VideoCapture(a.cam)
    if a.webcam:
        while True:
            ok, frame = cam.read()
            if not ok:
                break
            c, p, ms = m.predict(frame)
            cv2.putText(frame, f"{CLASSES[c]} {p*100:.0f}%", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("EcoSort", frame)
            if cv2.waitKey(1) == 27:
                break
        return

    import serial
    # serial_for_url accepte un vrai port (COM3, /dev/ttyUSB0) ou la simulation Wokwi (rfc2217://localhost:4000)
    ser = serial.serial_for_url(a.port, baudrate=a.baud, timeout=0.1)
    time.sleep(2)  # reset de l'Uno à l'ouverture du port
    print("En attente de CAPTURE ...")
    while True:
        if cam is not None:
            cam.grab()  # garde le flux à jour
        line = ser.readline().decode(errors="ignore").strip()
        if not line:
            continue
        print("UNO>", line)
        if line.startswith("CAPTURE"):
            if files:
                path = random.choice(files)
                frame = cv2.imread(path)
                print("     image :", os.path.relpath(path, a.images))
            else:
                ok, frame = cam.read()
                if not ok:
                    ser.write(b"inconnu,0\n")
                    continue
            c, p, ms = m.predict(frame)
            msg = f"{CLASSES[c]},{p:.2f}\n"
            ser.write(msg.encode())
            print(f"PC > {msg.strip()}   (inférence {ms:.1f} ms)")


if __name__ == "__main__":
    main()
