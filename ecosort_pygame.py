"""EcoSort - Pygame webcam -> exported INT8 TFLite model -> reject rule -> servo trap -> LED/OLED
Run: py -3.12 ecosort_pygame.py
Keys: C toggle webcam | SPACE capture/classify | 1-5 choose expected class
      UP/DOWN rejection threshold | A automatic capture | B batch test | ESC quit
The app loads build/model_int8.tflite and falls back to synthetic objects if no webcam is available."""
import math, random, sys, os
import pygame
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "build"))
if not os.path.isdir(BUILD_DIR):
    BUILD_DIR = os.path.join(SCRIPT_DIR, "build")
MODEL_ROOT = BUILD_DIR
MODEL_PATH = os.path.join(MODEL_ROOT, "model_int8.tflite")
REPORT_PATH = os.path.join(MODEL_ROOT, "report.json")
MODEL_CLASSES = ["metal", "organic", "paper", "plastic"]
model_report = {}
model_interpreter = None
model_input_details = None
model_output_details = None

if os.path.exists(REPORT_PATH):
    import json
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        model_report = json.load(f)
    MODEL_CLASSES = [str(c).upper() for c in model_report.get("classes", MODEL_CLASSES)]

try:
    import tensorflow as tf
    if os.path.exists(MODEL_PATH):
        model_interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        model_interpreter.allocate_tensors()
        model_input_details = model_interpreter.get_input_details()[0]
        model_output_details = model_interpreter.get_output_details()[0]
        print("Loaded trained EcoSort model:", MODEL_PATH)
    else:
        print("EcoSort model not found:", MODEL_PATH)
except Exception as exc:
    print("TFLite model unavailable; using synthetic classifier:", exc)

# Keep class names aligned with the notebook/report export order.
NAMES = MODEL_CLASSES + ["UNKNOWN"]
COLS = [(154, 165, 177), (86, 170, 90), (217, 201, 160), (59, 143, 217), (192, 57, 43)]
ANG = [40, 150, 70, 110, 10]
HOME, NCLS = 90, len(MODEL_CLASSES)

# Start at the report's 0.70 reject threshold, matching the notebook sweep.
if model_report:
    thr = max(0.3, min(0.95, 0.7))

SELFTEST = "--selftest" in sys.argv
if SELFTEST: os.environ["SDL_VIDEODRIVER"] = "dummy"
pygame.init()
W, H = 960, 620
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("EcoSort - pygame simulation")
clock = pygame.time.Clock()
F = lambda s, b=False: pygame.font.SysFont("consolas,menlo,dejavusansmono,monospace", s, bold=b)
f16, f13, f24 = F(16), F(13), F(24, True)

PROTO = [(.8, .6, .2), (.1, .05, .7), (0, .95, .3), (.4, .15, 1.0)][:NCLS]
QPROTO = [tuple(round(x * 127) / 127 for x in p) for p in PROTO]
T = 0.05

def infer_int8_model(surface):
    """Run the notebook-exported 96x96 RGB INT8 TFLite model."""
    if model_interpreter is None:
        return None

    # The exported model expects raw RGB pixels 0-255 as its INT8 input.
    image96 = pygame.transform.scale(surface, (96, 96))
    rgb = np.transpose(pygame.surfarray.array3d(image96), (1, 0, 2)).astype(np.float32)
    i_scale, i_zero = model_input_details["quantization"]
    quantized = np.clip(np.rint(rgb / i_scale + i_zero), -128, 127).astype(np.int8)

    model_interpreter.set_tensor(model_input_details["index"], quantized[None, ...])
    model_interpreter.invoke()
    output = np.asarray(model_interpreter.get_tensor(model_output_details["index"])[0], dtype=np.float32)
    if output.size != NCLS:
        raise RuntimeError(f"Model output has {output.size} values, expected {NCLS}")

    o_scale, o_zero = model_output_details["quantization"]
    probs = (output - o_zero) * o_scale
    probs = np.clip(probs, 0.0, None)
    total = float(probs.sum())
    if total <= 0:
        return None
    return (probs / total).tolist()

def softmax(z):
    m = max(z); e = [math.exp(v - m) for v in z]; s = sum(e); return [v / s for v in e]

def classify(k, sigma, use_real_image=False):
    """Return float and INT8 probabilities. use_real_image enables the exported TFLite model."""
    if use_real_image:
        real_probs = infer_int8_model(cam)
        if real_probs is not None:
            total = sum(real_probs)
            probs = [v / total for v in real_probs] if total > 0 else real_probs
            return probs, probs

    if k == NCLS:
        zf = [random.gauss(0, .5) for _ in range(NCLS)]
    else:
        f = [x + random.gauss(0, sigma) for x in PROTO[k]]
        zf = [-sum((a - b) ** 2 for a, b in zip(p, f)) / T for p in PROTO]
        zq = [-sum((a - b) ** 2 for a, b in zip(p, f)) / T for p in QPROTO]
    if k == NCLS:
        zq = zf[:]
    sc = max(max(abs(v) for v in zq), 1e-9) / 127
    zq = [round(v / sc) * sc for v in zq]
    return softmax(zf), softmax(zq)

def draw_object(k, noise):
    s = pygame.Surface((96, 96)); s.fill((125, 135, 148))
    if k == 0:  # metal
        pygame.draw.rect(s, (170, 179, 189), (32, 24, 32, 52)); pygame.draw.rect(s, (232, 238, 244), (36, 24, 6, 52)); pygame.draw.rect(s, (100, 100, 115), (32, 24, 32, 4)); pygame.draw.rect(s, (100, 100, 115), (32, 72, 32, 4))
    if k == 1:  # organic
        pygame.draw.ellipse(s, (200, 40, 40), (28, 30, 40, 40)); pygame.draw.rect(s, (80, 130, 50), (46, 24, 4, 10)); pygame.draw.ellipse(s, (80, 160, 60), (50, 22, 14, 7))
    if k == 2:  # paper
        pygame.draw.rect(s, (241, 236, 223), (18, 20, 60, 56))
        for y in range(30, 70, 7): pygame.draw.line(s, (184, 178, 160), (24, y), (72, y))
    if k == 3:  # plastic
        pygame.draw.rect(s, (90, 160, 230), (36, 22, 24, 60)); pygame.draw.rect(s, (90, 160, 230), (42, 10, 12, 14)); pygame.draw.rect(s, (255, 255, 255), (44, 8, 8, 4))
    if k == 4:
        pygame.draw.ellipse(s, (233, 162, 59), (22, 34, 52, 30)); pygame.draw.rect(s, (90, 90, 90), (66, 30, 6, 8))
    for _ in range(int(noise * 3000)):
        v = random.randint(60, 200); s.set_at((random.randrange(96), random.randrange(96)), (v, v, v))
    return pygame.transform.scale(s, (192, 192))

# ---------------- state ----------------
sel, thr, noise, auto = 0, min(0.95, max(0.3, 0.70)), 0.12, False
state, tstate, cur, target = "idle", 0.0, float(HOME), HOME
cam = draw_object(0, noise)
truth = out = 0; pf = pq = [0] * NCLS; conf = 0.0; lat = {}
stats = dict(n=0, ok=0, wrong=0, rej=0); log = []; batch = None
STAGES = ["Capture", "Preprocess", "Inference int8", "Decision", "Servo"]
DUR = {"capture": .4, "pre": .3, "infer": .6, "decide": .2, "hold": 1.0}
NEXT = {"capture": "pre", "pre": "infer", "infer": "decide"}

# A 0.70 trained-report threshold is the default; users can adjust it at runtime.
oled = ["EcoSort v0.1", "READY"]; led = -1; auto_t = 0.0
live_probs = [0.0] * NCLS
live_out = NCLS
live_conf = 0.0
live_t = 0.0
live_status = "MODEL WAITING"

def drop(k=None):
    global state, tstate, truth, cam
    if state != "idle": return
    truth = sel if k is None else k
    if webcam_enabled:
        if not read_webcam_frame():
            oled = ["WEBCAM", "NO FRAME"]
            return
    else:
        cam = draw_object(truth, noise)
    state, tstate = "capture", 0.0

def decide():
    global pf, pq, out, conf, lat, led, oled, target
    pf, pq = classify(truth, noise, use_real_image=True)
    best = max(range(NCLS), key=lambda i: pq[i]); conf = pq[best]
    out = best if conf >= thr else NCLS
    target = ANG[out]; led = out
    travel = abs(target - HOME) / 60 * 100
    lat = {"Capture": 58, "Preprocess": 23, "Inference": 350, "Decision": 8, "Servo": travel}
    oled = [f"conf {conf*100:.0f}%", NAMES[out]]

def finish():
    good = (truth == out)
    stats["n"] += 1; stats["ok"] += good
    if out == NCLS: stats["rej"] += 1
    elif not good: stats["wrong"] += 1
    log.insert(0, f"#{stats['n']} {NAMES[truth]} -> {NAMES[out]} {conf*100:.0f}% {'OK' if good else 'ERR'} {sum(lat.values()):.0f} ms")
    del log[6:]

def run_batch():
    global batch
    n = 300; af = aq = 0; M = [[0] * (NCLS + 1) for _ in range(NCLS)]
    for i in range(n):
        k = i % NCLS; a, b = classify(k, noise, use_real_image=False)
        af += a.index(max(a)) == k
        o = b.index(max(b)) if max(b) >= thr else NCLS
        M[k][o] += 1; aq += o == k
    batch = (af / n * 100, aq / n * 100, M)

def txt(s, x, y, f=f16, c=(230, 233, 238)): screen.blit(f.render(s, True, c), (x, y))
def panel(r, title): pygame.draw.rect(screen, (26, 32, 41), r, border_radius=8); pygame.draw.rect(screen, (60, 70, 85), r, 1, border_radius=8); txt(title, r[0] + 10, r[1] + 6, f13, (140, 150, 165))

def draw():
    screen.fill((18, 22, 28))
    panel((15, 15, 230, 250), "1 CAMERA 96x96"); screen.blit(cam, (34, 45))
    names = [name.lower() for name in NAMES]
    txt(f"object: {names[sel]}", 25, 245, f13)
    txt(camera_status, 25, 265, f13, (100, 255, 255) if webcam_enabled else (240, 160, 100))
    panel((15, 275, 230, 170), "2 PIPELINE")
    cur_stage = {"capture": 0, "pre": 1, "infer": 2, "decide": 3, "move": 4, "hold": 4, "back": 4}.get(state, -1)
    for i, s in enumerate(STAGES):
        c = (255, 190, 60) if i == cur_stage else (90, 100, 115)
        pygame.draw.rect(screen, c, (28, 305 + i * 27, 14, 14), border_radius=3); txt(s, 52, 303 + i * 27, f16, c)
        if lat: txt(f"{list(lat.values())[i]:.0f} ms", 170, 303 + i * 27, f13, (140, 150, 165))
    txt(live_status if webcam_enabled else "MODEL READY (synthetic)", 28, 425, f13,
        (100, 255, 255) if webcam_enabled and live_status.startswith("MODEL LIVE") else (240, 160, 100))
    # bin + servo
    panel((260, 15, 440, 290), "3 BIN + SERVO TRAP"); px, py = 480, 60
    for i, a in enumerate(ANG):
        r = math.radians(a); bx, by = px + 170 * math.cos(math.pi - r), py + 170 * math.sin(r)
        rect = pygame.Rect(0, 0, 80, 34); rect.center = (bx, by)
        pygame.draw.rect(screen, COLS[i], rect, 0 if i == led else 2, border_radius=6)
        t = f13.render(NAMES[i], True, (20, 20, 20) if i == led else COLS[i]); screen.blit(t, t.get_rect(center=rect.center))
    r = math.radians(cur); ex, ey = px + 120 * math.cos(math.pi - r), py + 120 * math.sin(r)
    pygame.draw.line(screen, (240, 150, 50), (px, py), (ex, ey), 8); pygame.draw.circle(screen, (90, 160, 230), (px, py), 11)
    txt(f"servo {cur:.0f} deg", 380, 270, f13, (140, 150, 165))
    # right: OLED + LEDs + bars
    panel((715, 15, 230, 120), "4 OLED + LEDS"); pygame.draw.rect(screen, (0, 0, 0), (728, 40, 204, 50))
    txt(oled[0], 735, 44, f13, (100, 255, 255)); txt(oled[1], 735, 62, f24, (100, 255, 255))
    for i in range(5): pygame.draw.circle(screen, COLS[i] if i == led else (55, 62, 75), (745 + i * 38, 112), 9)
    panel((715, 145, 230, 160), "5 MODEL OUTPUT (int8)")
    for i in range(NCLS):
        p = pq[i] if (state not in ("idle", "capture", "pre") or webcam_enabled) else 0
        txt(NAMES[i][:7], 725, 172 + i * 26, f13); pygame.draw.rect(screen, (50, 58, 70), (800, 174 + i * 26, 130, 12), border_radius=5)
        pygame.draw.rect(screen, COLS[i], (800, 174 + i * 26, int(130 * p), 12), border_radius=5)
    thr_x = 800 + int(130 * thr); pygame.draw.line(screen, (255, 255, 255), (thr_x, 168), (thr_x, 280))
    # budgets / stats
    panel((15, 455, 460, 150), "6 BUDGETS (hypotheses until measured on board)")
    acc = stats["ok"] / stats["n"] * 100 if stats["n"] else 0; tot = sum(lat.values()) if lat else 0
    rows = [("Accuracy >= 85%", f"{acc:.0f}% ({stats['n']} drops)" if stats["n"] else "-", acc >= 85 or not stats["n"]),
            ("Latency <= 2000 ms", f"{tot:.0f} ms" if lat else "-", tot <= 2000),
            ("Flash <= 80%", "17% (hyp.)", True), ("RAM <= 75%", "33% (hyp.)", True),
            ("Wrong / rejected", f"{stats['wrong']} / {stats['rej']}", True)]
    for i, (a, b, ok) in enumerate(rows):
        txt(a, 28, 485 + i * 22, f13); txt(b, 250, 485 + i * 22, f13, (90, 200, 130) if ok else (240, 110, 100))
    panel((485, 455, 460, 150), "7 LOG / BATCH TEST")
    if batch: txt(f"batch: float {batch[0]:.1f}%  int8+reject {batch[1]:.1f}%  gap {batch[0]-batch[1]:.1f} pts", 498, 480, f13, (255, 190, 60))
    for i, l in enumerate(log): txt(l, 498, 500 + i * 16, f13, (160, 170, 185))
    txt(f"[C] webcam [1-5] class [SPACE] capture [A] auto {'ON' if auto else 'off'} [UP/DN] thr {thr:.2f} [B] batch", 260, 285, f13, (140, 150, 165))

# webcam helpers moved here
webcam = None
webcam_enabled = False
camera_status = "WEBCAM OFF"

def open_webcam(index=0):
    global webcam, webcam_enabled, camera_status
    if SELFTEST or cv2 is None:
        webcam_enabled = False
        camera_status = "WEBCAM UNAVAILABLE" if cv2 is None else "WEBCAM SELFTEST"
        return False
    candidate = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not candidate.isOpened():
        candidate.release(); webcam = None
        webcam_enabled = False; camera_status = "WEBCAM NOT FOUND"
        return False
    webcam = candidate
    webcam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    webcam_enabled = True; camera_status = "WEBCAM LIVE"
    return True

def cvframe_to_surface(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    size = min(h, w)
    y0 = max(0, (h - size) // 2); x0 = max(0, (w - size) // 2)
    square = cv2.resize(rgb[y0:y0 + size, x0:x0 + size], (192, 192), interpolation=cv2.INTER_AREA)
    return pygame.image.frombuffer(square.tobytes(), (192, 192), "RGB")

def read_webcam_frame():
    global cam, camera_status
    if not webcam_enabled or webcam is None:
        return False
    ok, frame = webcam.read()
    if not ok:
        camera_status = "WEBCAM LOST"; return False
    cam = cvframe_to_surface(frame)
    camera_status = "WEBCAM LIVE"
    return True

open_webcam()

frames = 0

if __name__ == "__main__":
    while True:
        dt = 1 / 60 if SELFTEST else clock.tick(60) / 1000
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                if webcam is not None: webcam.release()
                pygame.quit(); sys.exit()
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    if webcam is not None: webcam.release()
                    pygame.quit(); sys.exit()
                if pygame.K_1 <= e.key <= pygame.K_5: sel = e.key - pygame.K_1
                if e.key == pygame.K_SPACE: drop()
                if e.key == pygame.K_c:
                    if webcam_enabled:
                        webcam.release(); webcam = None; webcam_enabled = False
                        camera_status = "WEBCAM OFF"; cam = draw_object(sel, noise)
                    else:
                        open_webcam()
                if e.key == pygame.K_a: auto = not auto
                if e.key == pygame.K_b: run_batch()
                if e.key == pygame.K_UP: thr = min(.95, thr + .05)
                if e.key == pygame.K_DOWN: thr = max(.3, thr - .05)
                if e.key == pygame.K_RIGHT: noise = min(.4, noise + .02)
                if e.key == pygame.K_LEFT: noise = max(0, noise - .02)

        read_webcam_frame()

        if webcam_enabled and state == "idle":
            live_t += dt
            if live_t >= 0.25:
                live_t = 0.0
                try:
                    live_result = infer_int8_model(cam)
                except Exception as exc:
                    live_result = None
                    live_status = f"MODEL ERROR: {exc.__class__.__name__}"
                if live_result is not None:
                    total = sum(live_result)
                    live_probs[:] = [v / total for v in live_result] if total else live_result
                    live_out = max(range(NCLS), key=lambda i: live_probs[i])
                    live_conf = live_probs[live_out]
                    predicted = live_out if live_conf >= thr else NCLS
                    led = predicted
                    target = ANG[predicted]
                    oled = [f"live {live_conf*100:.0f}%", NAMES[predicted]]
                    pq[:] = live_probs
                    live_status = f"MODEL LIVE • {NAMES[predicted]} {live_conf*100:.0f}%"

        # Ease the simulated servo toward the latest live/rejected prediction.
        if state == "idle" and webcam_enabled:
            d = target - cur
            step = 220 * dt
            cur = target if abs(d) <= step else cur + math.copysign(step, d)

        tstate += dt
        if state in NEXT and tstate >= DUR[state]:
            state, tstate = NEXT[state], 0.0
        elif state == "decide" and tstate >= DUR["decide"]:
            decide(); state, tstate = "move", 0.0
        elif state in ("move", "back"):
            goal = target if state == "move" else HOME
            d = goal - cur; step = 220 * dt
            cur = goal if abs(d) <= step else cur + math.copysign(step, d)
            if cur == goal:
                state, tstate = ("hold", 0.0) if state == "move" else ("idle", 0.0)
            if state == "idle": led = live_out if live_conf >= thr else NCLS
        elif state == "hold" and tstate >= DUR["hold"]:
            finish(); state, tstate = "back", 0.0
        if auto and state == "idle":
            auto_t += dt
            if auto_t > .8:
                auto_t = 0; drop(random.randrange(5))

        draw(); pygame.display.flip()
        frames += 1
        if SELFTEST:
            auto = True; run_batch() if frames == 5 else None
            if frames > 2400:
                print("selftest ok", stats, "batch", [round(x, 1) for x in batch[:2]])
                break
