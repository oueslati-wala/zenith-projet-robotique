/*
 * EcoSort – Smart AI Waste Sorting System  (version Arduino Uno / simulation)
 * Projet TinyMLOps 4IA2 – groupe Zenith
 *
 * ATTENTION : l'Arduino Uno (2 Ko de RAM) ne peut PAS exécuter le modèle de vision.
 * Ce programme gère toute la partie "actionneurs + décision" :
 *   1. le capteur ultrason détecte un déchet dans la zone ;
 *   2. l'Uno envoie "CAPTURE" sur le port série ;
 *   3. il reçoit la prédiction  "<classe>,<confiance>"  (ex : "plastique,0.93" ou "0,0.93")
 *      - en simulation Wokwi : tapez-la dans le moniteur série ;
 *      - en réel : envoyée par pc_bridge.py (webcam + modèle int8) ;
 *   4. règle de rejet : confiance < SEUIL  ->  "Inconnu" ;
 *   5. le couvercle de la bonne poubelle s'ouvre tout seul (1 servo par poubelle), LEDs + écran LCD affichent le résultat,
 *      la latence détection -> trappe est mesurée (objectif O2 : <= 2 s).
 */
#include <Servo.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>

// ---------- Brochage ----------
const uint8_t PIN_TRIG = 9;
const uint8_t PIN_ECHO = 10;
const uint8_t PIN_SERVO_PLASTIQUE = 6;
const uint8_t PIN_SERVO_PAPIER = 7;
const uint8_t PIN_SERVO_METAL = 11;
const uint8_t PIN_SERVO_ORGANIQUE = 12;
const uint8_t PIN_LED_PLASTIQUE = 2;   // jaune
const uint8_t PIN_LED_PAPIER = 3;      // bleu
const uint8_t PIN_LED_METAL = 4;       // blanc
const uint8_t PIN_LED_ORGANIQUE = 13; // vert
const uint8_t PIN_LED_INCONNU = 5;     // rouge
const uint8_t PIN_BUZZER = 8;

// ---------- Paramètres ----------
const float SEUIL_CONFIANCE = 0.70;    // = REJECT_THRESHOLD du modèle v4 (model_data.h)
const float DISTANCE_DETECTION_CM = 15.0;
const uint8_t LECTURES_STABLES = 3;    // anti-rebond : 3 mesures consécutives < seuil
const unsigned long TIMEOUT_PREDICTION_MS = 3000;
const unsigned long DUREE_OUVERTURE_MS = 3000;   // couvercle ouvert pendant 3 s

// Couvercles : 0° = fermé, 90° = ouvert
const uint8_t ANGLE_FERME = 0;
const uint8_t ANGLE_OUVERT = 90;
const char* NOMS[] = {"plastique", "papier", "metal", "organique", "inconnu"};
const uint8_t N_CLASSES = 4;            // une poubelle par classe
const uint8_t INCONNU = N_CLASSES;
const uint8_t N_OUT = N_CLASSES + 1;    // classes + inconnu
const uint8_t LEDS[] = {PIN_LED_PLASTIQUE, PIN_LED_PAPIER, PIN_LED_METAL, PIN_LED_ORGANIQUE, PIN_LED_INCONNU};

Servo couvercles[N_CLASSES];   // plastique, papier, métal, organique
const uint8_t PINS_SERVO[N_CLASSES] = {PIN_SERVO_PLASTIQUE, PIN_SERVO_PAPIER, PIN_SERVO_METAL, PIN_SERVO_ORGANIQUE};
int8_t couvercleOuvert = -1;
LiquidCrystal_I2C lcd(0x27, 16, 2);

enum Etat { ATTENTE, ATTENTE_PREDICTION, TRI, RETRAIT };
Etat etat = ATTENTE;
uint8_t compteurPresence = 0;
unsigned long tDetection = 0, tEtat = 0;
char ligne[32];
uint8_t lgLigne = 0;

// Statistiques (surveillance)
unsigned long nbTri[N_OUT] = {0};

float mesurerDistanceCm() {
  digitalWrite(PIN_TRIG, LOW);  delayMicroseconds(2);
  digitalWrite(PIN_TRIG, HIGH); delayMicroseconds(10);
  digitalWrite(PIN_TRIG, LOW);
  unsigned long d = pulseIn(PIN_ECHO, HIGH, 30000UL);   // 30 ms max (~5 m)
  if (d == 0) return 999.0;
  return d / 58.0;
}

void eteindreLeds() { for (uint8_t i = 0; i < N_OUT; i++) digitalWrite(LEDS[i], LOW); }

void afficher(const char* l1, const char* l2) {
  lcd.clear(); lcd.setCursor(0, 0); lcd.print(l1); lcd.setCursor(0, 1); lcd.print(l2);
}


// Analyse "plastique,0.93" | "0,0.93" | "metal 0.8"  -> classe (0..3, 4 = inconnu), confiance. Retourne false si invalide.
bool analyserPrediction(char* s, int8_t& classe, float& conf) {
  char* sep = strpbrk(s, ",; ");
  if (!sep) return false;
  *sep = '\0';
  conf = atof(sep + 1);
  if (conf > 1.0 && conf <= 100.0) conf /= 100.0;      // accepte aussi "93"
  for (char* p = s; *p; p++) *p = tolower(*p);
  classe = -1;
  if (isdigit(s[0])) classe = atoi(s);
  else if (strncmp(s, "plast", 5) == 0) classe = 0;
  else if (strncmp(s, "pap", 3) == 0 || strncmp(s, "card", 4) == 0) classe = 1;
  else if (strncmp(s, "met", 3) == 0) classe = 2;
  else if (strncmp(s, "org", 3) == 0 || strncmp(s, "bio", 3) == 0) classe = 3;
  else if (strncmp(s, "inc", 3) == 0 || strncmp(s, "unk", 3) == 0) { classe = INCONNU; }
  return classe >= 0 && classe <= INCONNU && conf >= 0.0 && conf <= 1.0;
}

void executerTri(int8_t classe, float conf) {
  uint8_t decision = (classe < N_CLASSES && conf >= SEUIL_CONFIANCE) ? classe : INCONNU;   // règle de rejet
  eteindreLeds();
  digitalWrite(LEDS[decision], HIGH);
  if (decision != INCONNU) {                       // seule la poubelle de la bonne classe s'ouvre
    couvercles[decision].write(ANGLE_OUVERT);
    couvercleOuvert = decision;
  }
  unsigned long latence = millis() - tDetection;
  nbTri[decision]++;

  char l2[17];
  char confTxt[8];
  dtostrf(conf * 100, 3, 0, confTxt);
  snprintf(l2, sizeof(l2), "conf %s%%", confTxt);
  afficher(decision == INCONNU ? "INCONNU: reprendre" : NOMS[decision], l2);
  if (decision == INCONNU) tone(PIN_BUZZER, 400, 300); else tone(PIN_BUZZER, 1200, 100);

  Serial.print(F("DECISION,")); Serial.print(NOMS[decision]);
  Serial.print(F(",conf=")); Serial.print(conf, 2);
  Serial.print(F(",latence_ms=")); Serial.println(latence);
  Serial.print(F("STATS,plastique=")); Serial.print(nbTri[0]);
  Serial.print(F(",papier=")); Serial.print(nbTri[1]);
  Serial.print(F(",metal=")); Serial.print(nbTri[2]);
  Serial.print(F(",organique=")); Serial.print(nbTri[3]);
  Serial.print(F(",inconnu=")); Serial.println(nbTri[INCONNU]);
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_TRIG, OUTPUT); pinMode(PIN_ECHO, INPUT); pinMode(PIN_BUZZER, OUTPUT);
  for (uint8_t i = 0; i < N_OUT; i++) pinMode(LEDS[i], OUTPUT);
  for (uint8_t i = 0; i < N_CLASSES; i++) { couvercles[i].attach(PINS_SERVO[i]); couvercles[i].write(ANGLE_FERME); }
  lcd.init(); lcd.backlight();

  // Auto-test au démarrage : LEDs + servo
  for (uint8_t i = 0; i < N_OUT; i++) { digitalWrite(LEDS[i], HIGH); delay(120); digitalWrite(LEDS[i], LOW); }
  afficher("EcoSort v1.0", "pret");
  Serial.println(F("EcoSort Uno v1.0 - pret. Format attendu : <classe>,<confiance>  ex: plastique,0.93"));
}

void loop() {
  // Lecture non bloquante du port série
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      ligne[lgLigne] = '\0';
      if (lgLigne > 0 && etat == ATTENTE_PREDICTION) {
        int8_t classe; float conf;
        if (analyserPrediction(ligne, classe, conf)) {
          executerTri(classe, conf);
          etat = TRI; tEtat = millis();
        } else {
          Serial.println(F("ERREUR format. Ex: plastique,0.93 | papier,0.81 | metal,0.77 | organique,0.90 | 2,0.95"));
        }
      }
      lgLigne = 0;
    } else if (lgLigne < sizeof(ligne) - 1) {
      ligne[lgLigne++] = c;
    }
  }

  switch (etat) {
    case ATTENTE: {
      float d = mesurerDistanceCm();
      compteurPresence = (d < DISTANCE_DETECTION_CM) ? compteurPresence + 1 : 0;
      if (compteurPresence >= LECTURES_STABLES) {
        tDetection = millis();
        Serial.print(F("CAPTURE,distance_cm=")); Serial.println(d, 1);
        afficher("Objet detecte", "analyse...");
        etat = ATTENTE_PREDICTION; tEtat = millis();
      }
      delay(60);
      break;
    }
    case ATTENTE_PREDICTION:
      if (millis() - tEtat > TIMEOUT_PREDICTION_MS) {
        Serial.println(F("TIMEOUT prediction -> inconnu"));
        executerTri(INCONNU, 0.0);
        etat = TRI; tEtat = millis();
      }
      break;
    case TRI:
      if (millis() - tEtat > DUREE_OUVERTURE_MS) {
        if (couvercleOuvert >= 0) couvercles[couvercleOuvert].write(ANGLE_FERME);
        couvercleOuvert = -1;
        eteindreLeds();
        afficher("Retirez la main", "");
        etat = RETRAIT;
      }
      break;
    case RETRAIT:   // attendre que la zone soit libre avant un nouveau tri (évite les doubles tris)
      if (mesurerDistanceCm() > DISTANCE_DETECTION_CM + 5) {
        compteurPresence = 0;
        afficher("EcoSort v1.0", "pret");
        etat = ATTENTE;
      }
      delay(60);
      break;
  }
}
