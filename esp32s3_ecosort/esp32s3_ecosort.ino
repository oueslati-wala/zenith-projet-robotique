/*
 * EcoSort – Smart AI Waste Sorting System – firmware ESP32-S3
 * Projet TinyMLOps 4IA2 – groupe Zenith
 *
 * Caméra OV2640 (96x96) -> MobileNetV2 int8 (TensorFlow Lite Micro) -> règle de rejet
 * -> ouverture du couvercle de la bonne poubelle (1 servo par poubelle) + LEDs. Auto-test « C = Python » au démarrage, mesures de
 * temps (micros()) et rapport de surveillance périodique sur le port série.
 *
 * Bibliothèques (Gestionnaire de bibliothèques Arduino) :
 *   - Chirale_TensorFlowLite   - ESP32Servo
 * Carte : "ESP32S3 Dev Module" (ou XIAO_ESP32S3), PSRAM : "OPI PSRAM" (ou QSPI selon la carte),
 *         Partition scheme : "Huge APP (3MB No OTA)" ou 8M/16M avec grande app.
 *
 * Fichiers générés par le notebook à copier dans ce dossier : model_data.h, test_images.h
 */
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include <ESP32Servo.h>
#include "esp_heap_caps.h"
#include "config.h"
#if USE_CAMERA
  #include "esp_camera.h"
#endif
#include "model_data.h"
#include "test_images.h"

#define FW_VERSION "fw-2.0.0"
#define N_CLASSES 4            // une poubelle par classe, dans l'ordre des sorties du modèle
#define INCONNU   N_CLASSES
#define N_OUT     (N_CLASSES + 1)   // classes + inconnu
static_assert(MODEL_NUM_CLASSES == N_CLASSES, "model_data.h ne correspond pas a ce firmware (4 classes attendues)");
static const char* NOMS[N_OUT] = {"plastique", "papier", "metal", "organique", "inconnu"};
static const int LEDS[N_OUT] = {PIN_LED_PLASTIQUE, PIN_LED_PAPIER, PIN_LED_METAL, PIN_LED_ORGANIQUE, PIN_LED_INCONNU};

// ---------- TFLite Micro ----------
static uint8_t* tensor_arena = nullptr;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input = nullptr;
static TfLiteTensor* output = nullptr;
static int8_t quant_lut[256];   // pixel 0..255 -> int8 (pré-calculé)

// Un servomoteur par poubelle : couvercle plastique, papier, métal, organique
Servo couvercles[N_CLASSES];
static const int PINS_SERVO[N_CLASSES] = {PIN_SERVO_PLASTIQUE, PIN_SERVO_PAPIER, PIN_SERVO_METAL, PIN_SERVO_ORGANIQUE};

// ---------- Surveillance ----------
static uint32_t nb_decisions[N_OUT] = {0};
static float somme_conf = 0;
static uint32_t nb_inferences = 0, somme_t_inf_us = 0, max_t_inf_us = 0;
static unsigned long t_health = 0;

struct Resultat { int classe; float conf; int decision; uint32_t t_inf_us; };

// ======================================================================
bool initModele() {
  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("ERREUR schéma TFLite %lu != %d\n", (unsigned long)model->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }
  // Uniquement les opérations du modèle -> moins de Flash qu'AllOpsResolver
  static tflite::MicroMutableOpResolver<13> resolver;
  resolver.AddConv2D(); resolver.AddDepthwiseConv2D(); resolver.AddAdd(); resolver.AddMul();
  resolver.AddMean(); resolver.AddFullyConnected(); resolver.AddSoftmax(); resolver.AddReshape();
  resolver.AddPad(); resolver.AddQuantize(); resolver.AddDequantize();
  resolver.AddAveragePool2D(); resolver.AddMaxPool2D();

  size_t arena_size = TENSOR_ARENA_SIZE;
  tensor_arena = (uint8_t*)heap_caps_aligned_alloc(16, arena_size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  // Sans PSRAM (ex. Wokwi) : on essaie des arènes plus petites en RAM interne (suffisant pour le petit modèle)
  while (!tensor_arena && arena_size > 64 * 1024) {
    arena_size /= 2;
    tensor_arena = (uint8_t*)heap_caps_aligned_alloc(16, arena_size, MALLOC_CAP_8BIT);
  }
  if (!tensor_arena) { Serial.println("ERREUR allocation arène"); return false; }
  Serial.printf("Arène : %u octets\n", (unsigned)arena_size);

  static tflite::MicroInterpreter interp(model, resolver, tensor_arena, arena_size);
  interpreter = &interp;
  if (interpreter->AllocateTensors() != kTfLiteOk) { Serial.println("ERREUR AllocateTensors"); return false; }
  input = interpreter->input(0);
  output = interpreter->output(0);

  for (int v = 0; v < 256; v++) {
    int q = (int)lroundf(v / MODEL_IN_SCALE) + MODEL_IN_ZP;
    quant_lut[v] = (int8_t)constrain(q, -128, 127);
  }
  Serial.printf("Modèle %s : %u octets Flash, arène utilisée %u octets, entrée %dx%dx%d int8\n",
                MODEL_VERSION, g_model_len, (unsigned)interpreter->arena_used_bytes(),
                input->dims->data[1], input->dims->data[2], input->dims->data[3]);
  return true;
}

Resultat inferer() {
  Resultat r;
  uint32_t t0 = micros();
  interpreter->Invoke();
  r.t_inf_us = micros() - t0;
  float best = -1; r.classe = 0;
  for (int i = 0; i < MODEL_NUM_CLASSES; i++) {
    float p = (output->data.int8[i] - MODEL_OUT_ZP) * MODEL_OUT_SCALE;
    if (p > best) { best = p; r.classe = i; }
  }
  r.conf = best;
  r.decision = (r.conf >= REJECT_THRESHOLD) ? r.classe : INCONNU;   // règle de rejet « Inconnu »
  nb_inferences++; somme_t_inf_us += r.t_inf_us; if (r.t_inf_us > max_t_inf_us) max_t_inf_us = r.t_inf_us;
  return r;
}

// Auto-test au démarrage : la sortie int8 du C doit être égale (±1) à celle calculée par Python
bool autoTest() {
  int ok = 0;
  for (int n = 0; n < N_TEST_IMAGES; n++) {
    memcpy(input->data.int8, TEST_IMAGES[n], MODEL_INPUT_W * MODEL_INPUT_H * 3);
    Resultat r = inferer();
    bool same = true;
    for (int i = 0; i < MODEL_NUM_CLASSES; i++)
      if (abs(output->data.int8[i] - TEST_EXPECTED[n][i]) > 1) same = false;
    ok += same;
    Serial.printf("  test %d : attendu %-9s | C=%-9s conf=%.2f | %s | %lu us\n", n, NOMS[TEST_LABELS[n]],
                  NOMS[r.classe], r.conf, same ? "C = Python" : "ECART", (unsigned long)r.t_inf_us);
  }
  Serial.printf("AUTO-TEST %s (%d/%d)\n", ok == N_TEST_IMAGES ? "OK" : "ECHEC", ok, N_TEST_IMAGES);
  return ok == N_TEST_IMAGES;
}

// ======================================================================
#if USE_CAMERA
bool initCamera() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0; c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM; c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM; c.pin_d6 = Y8_GPIO_NUM; c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM; c.pin_pclk = PCLK_GPIO_NUM; c.pin_vsync = VSYNC_GPIO_NUM;
  c.pin_href = HREF_GPIO_NUM; c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM; c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_RGB565;
  c.frame_size = FRAMESIZE_96X96;          // = taille d'entrée du modèle, pas de redimensionnement
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  if (esp_camera_init(&c) != ESP_OK) return false;
  sensor_t* s = esp_camera_sensor_get();
  s->set_whitebal(s, 1); s->set_exposure_ctrl(s, 1); s->set_gain_ctrl(s, 1);
  return true;
}

// Capture RGB565 96x96 -> tenseur d'entrée int8 RGB
bool capturerImage() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) return false;
  if (fb->width != MODEL_INPUT_W || fb->height != MODEL_INPUT_H) { esp_camera_fb_return(fb); return false; }
  int8_t* dst = input->data.int8;
  const uint8_t* src = fb->buf;
  for (int i = 0; i < MODEL_INPUT_W * MODEL_INPUT_H; i++) {
    uint16_t p = (src[2 * i] << 8) | src[2 * i + 1];     // RGB565 big-endian
    uint8_t r = (p >> 11) & 0x1F, g = (p >> 5) & 0x3F, b = p & 0x1F;
    *dst++ = quant_lut[(r << 3) | (r >> 2)];
    *dst++ = quant_lut[(g << 2) | (g >> 4)];
    *dst++ = quant_lut[(b << 3) | (b >> 2)];
  }
  esp_camera_fb_return(fb);
  return true;
}
#else
// Mode simulation : on fait défiler les images de test comme si elles venaient de la caméra
static int img_sim = 0;
bool capturerImage() {
  memcpy(input->data.int8, TEST_IMAGES[img_sim], MODEL_INPUT_W * MODEL_INPUT_H * 3);
  Serial.printf("[SIM] image de test %d (vérité : %s)\n", img_sim, NOMS[TEST_LABELS[img_sim]]);
  img_sim = (img_sim + 1) % N_TEST_IMAGES;
  return true;
}
#endif

float distanceCm() {
  digitalWrite(PIN_TRIG, LOW); delayMicroseconds(2);
  digitalWrite(PIN_TRIG, HIGH); delayMicroseconds(10);
  digitalWrite(PIN_TRIG, LOW);
  unsigned long d = pulseIn(PIN_ECHO, HIGH, 30000UL);
  return d == 0 ? 999.0f : d / 58.0f;
}

void agir(const Resultat& r, unsigned long t_detection) {
  for (int i = 0; i < N_OUT; i++) digitalWrite(LEDS[i], i == r.decision);
  if (r.decision != INCONNU) couvercles[r.decision].write(ANGLE_OUVERT);   // seule la bonne poubelle s'ouvre
  else Serial.println("INCONNU : aucune poubelle ne s'ouvre, reprenez l'objet");
  unsigned long latence = millis() - t_detection;
  nb_decisions[r.decision]++; somme_conf += r.conf;
  // Journal d'événement (CSV) : exploité pour les budgets et la détection de dérive
  Serial.printf("EVT,%lu,%s,%s,%.3f,%lu,%lu\n", millis(), MODEL_VERSION, NOMS[r.decision], r.conf,
                (unsigned long)r.t_inf_us, latence);
  delay(DUREE_OUVERTURE_MS);                       // temps pour jeter le déchet
  if (r.decision != INCONNU) couvercles[r.decision].write(ANGLE_FERME);
  for (int i = 0; i < N_OUT; i++) digitalWrite(LEDS[i], LOW);
}

void rapportSante() {
  uint32_t total = 0;
  for (int i = 0; i < N_OUT; i++) total += nb_decisions[i];
  Serial.printf("HEALTH,%lu,%s,%s,decisions=%lu,plastique=%lu,papier=%lu,metal=%lu,organique=%lu,inconnu=%lu,"
                "conf_moy=%.3f,taux_inconnu=%.2f,t_inf_moy_us=%lu,t_inf_max_us=%lu,heap_libre=%u,psram_libre=%u\n",
                millis(), FW_VERSION, MODEL_VERSION, (unsigned long)total,
                (unsigned long)nb_decisions[0], (unsigned long)nb_decisions[1], (unsigned long)nb_decisions[2],
                (unsigned long)nb_decisions[3], (unsigned long)nb_decisions[INCONNU], total ? somme_conf / total : 0.0f,
                total ? (float)nb_decisions[INCONNU] / total : 0.0f,
                (unsigned long)(nb_inferences ? somme_t_inf_us / nb_inferences : 0), (unsigned long)max_t_inf_us,
                (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getFreePsram());
}

// ======================================================================
void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.printf("\n=== EcoSort %s | modèle %s | seuil rejet %.2f ===\n", FW_VERSION, MODEL_VERSION, REJECT_THRESHOLD);
  for (int i = 0; i < N_OUT; i++) { pinMode(LEDS[i], OUTPUT); digitalWrite(LEDS[i], LOW); }
  pinMode(PIN_TRIG, OUTPUT); pinMode(PIN_ECHO, INPUT);
  for (int i = 0; i < N_CLASSES; i++) {
    couvercles[i].setPeriodHertz(50);
    couvercles[i].attach(PINS_SERVO[i], 500, 2400);
    couvercles[i].write(ANGLE_FERME);
  }

  if (!initModele()) { while (true) { digitalWrite(PIN_LED_INCONNU, !digitalRead(PIN_LED_INCONNU)); delay(200); } }
  if (!autoTest()) Serial.println("ATTENTION : le modèle embarqué ne correspond pas au modèle Python !");
#if USE_CAMERA
  if (!initCamera()) { Serial.println("ERREUR caméra"); while (true) delay(1000); }
  Serial.println("Caméra OK (RGB565 96x96)");
#else
  Serial.println("MODE SIMULATION : pas de caméra, images de test_images.h");
#endif
  Serial.printf("Flash sketch libre : %u o | PSRAM libre : %u o\n", (unsigned)ESP.getFreeSketchSpace(), (unsigned)ESP.getFreePsram());
  Serial.println("Format EVT : EVT,ms,version_modele,decision,confiance,t_inference_us,latence_ms");
  t_health = millis();
}

void loop() {
  if (millis() - t_health > HEALTH_PERIOD_MS) { rapportSante(); t_health = millis(); }

#if USE_ULTRASONIC
  // 1) attendre un objet dans la zone (3 mesures stables)
  static int presence = 0;
  float d = distanceCm();
  presence = d < DISTANCE_DETECTION_CM ? presence + 1 : 0;
  if (presence < 3) { delay(60); return; }
  unsigned long t_det = millis();
  delay(150);   // laisser l'objet se stabiliser devant la caméra
  if (!capturerImage()) { Serial.println("ERREUR capture"); return; }
#if USE_CAMERA
  if (!capturerImage()) return;          // 2e image : la première peut dater d'avant l'objet
#endif
  Resultat r = inferer();
  agir(r, t_det);
  // attendre que la zone se libère (évite un double tri du même objet)
  while (distanceCm() < DISTANCE_DETECTION_CM + 5) delay(100);
  presence = 0;
#else
  // Inférence en continu : on n'agit que si la même classe (hors inconnu) sort STABLE_FRAMES fois
  static int derniere = -1, compte = 0;
  static unsigned long t_premiere = 0;
  unsigned long t0 = millis();
  if (!capturerImage()) return;
  Resultat r = inferer();
  if (r.decision != INCONNU && r.decision == derniere) compte++;
  else { derniere = r.decision; compte = (r.decision != INCONNU); t_premiere = t0; }
  const int requis = USE_CAMERA ? STABLE_FRAMES : 1;   // en simulation, chaque image est un objet
  if (compte >= requis) { agir(r, t_premiere); derniere = -1; compte = 0; }
  #if !USE_CAMERA
    delay(1000);
  #endif
#endif
}
