// EcoSort – configuration matérielle (ESP32-S3)
#pragma once

// ===== Modes =====
#define USE_CAMERA     1   // 0 = mode simulation : les images de test_images.h remplacent la caméra
#define USE_ULTRASONIC 1   // 0 = inférence en continu (décision après STABLE_FRAMES images identiques)

// ===== Choix de la carte (une seule ligne active) =====
#define BOARD_ESP32S3_EYE_OR_FREENOVE   // ESP32-S3-EYE, Freenove ESP32-S3 WROOM CAM, "ESP32-S3 N16R8 CAM"
// #define BOARD_XIAO_ESP32S3_SENSE
// #define BOARD_WOKWI_SIMULATION       // simulation Wokwi (mettre aussi USE_CAMERA 0)

#if defined(BOARD_ESP32S3_EYE_OR_FREENOVE)
  // Caméra OV2640 (brochage ESP32-S3-EYE, identique sur Freenove)
  #define PWDN_GPIO_NUM  -1
  #define RESET_GPIO_NUM -1
  #define XCLK_GPIO_NUM  15
  #define SIOD_GPIO_NUM   4
  #define SIOC_GPIO_NUM   5
  #define Y9_GPIO_NUM    16
  #define Y8_GPIO_NUM    17
  #define Y7_GPIO_NUM    18
  #define Y6_GPIO_NUM    12
  #define Y5_GPIO_NUM    10
  #define Y4_GPIO_NUM     8
  #define Y3_GPIO_NUM     9
  #define Y2_GPIO_NUM    11
  #define VSYNC_GPIO_NUM  6
  #define HREF_GPIO_NUM   7
  #define PCLK_GPIO_NUM  13
  // Actionneurs / capteurs (broches libres – à vérifier sur votre carte)
  #define PIN_SERVO_PLASTIQUE 14
  #define PIN_SERVO_PAPIER   38
  #define PIN_SERVO_METAL    39
  #define PIN_SERVO_ORGANIQUE 40
  #define PIN_LED_PLASTIQUE  21
  #define PIN_LED_PAPIER     47
  #define PIN_LED_METAL       1
  #define PIN_LED_ORGANIQUE  48   // relié aussi à la LED RGB intégrée sur certaines cartes (sans effet)
  #define PIN_LED_INCONNU     2
  #define PIN_TRIG           42
  #define PIN_ECHO           41   // ECHO du HC-SR04 = 5 V -> pont diviseur (1 kΩ / 2 kΩ) vers 3,3 V !
#elif defined(BOARD_XIAO_ESP32S3_SENSE)
  #define PWDN_GPIO_NUM  -1
  #define RESET_GPIO_NUM -1
  #define XCLK_GPIO_NUM  10
  #define SIOD_GPIO_NUM  40
  #define SIOC_GPIO_NUM  39
  #define Y9_GPIO_NUM    48
  #define Y8_GPIO_NUM    11
  #define Y7_GPIO_NUM    12
  #define Y6_GPIO_NUM    14
  #define Y5_GPIO_NUM    16
  #define Y4_GPIO_NUM    18
  #define Y3_GPIO_NUM    17
  #define Y2_GPIO_NUM    15
  #define VSYNC_GPIO_NUM 38
  #define HREF_GPIO_NUM  47
  #define PCLK_GPIO_NUM  13
  #define PIN_SERVO_PLASTIQUE 1   // D0
  #define PIN_SERVO_PAPIER    2   // D1
  #define PIN_SERVO_METAL     3   // D2
  #define PIN_SERVO_ORGANIQUE 43  // D6 (TX : libre si le port série passe par l'USB)
  #define PIN_LED_PLASTIQUE   4   // D3
  #define PIN_LED_PAPIER      5   // D4
  #define PIN_LED_METAL       6   // D5
  #define PIN_LED_ORGANIQUE  44   // D7 (RX : idem)
  #define PIN_LED_INCONNU     7   // D8
  #define PIN_TRIG            8   // D9
  #define PIN_ECHO            9   // D10 (pont diviseur 5 V -> 3,3 V !)
#elif defined(BOARD_WOKWI_SIMULATION)
  #define PIN_SERVO_PLASTIQUE 4
  #define PIN_SERVO_PAPIER    5
  #define PIN_SERVO_METAL     6
  #define PIN_SERVO_ORGANIQUE 7
  #define PIN_LED_PLASTIQUE  15
  #define PIN_LED_PAPIER     16
  #define PIN_LED_METAL      17
  #define PIN_LED_ORGANIQUE   8
  #define PIN_LED_INCONNU    18
  #define PIN_TRIG            9
  #define PIN_ECHO           10
#endif

// ===== Décision =====
#define DISTANCE_DETECTION_CM  15.0f
#define STABLE_FRAMES          3      // mode continu : nb d'images consécutives identiques avant d'agir
#define DUREE_OUVERTURE_MS     3000   // durée d'ouverture du couvercle
#define ANGLE_FERME            0      // couvercle fermé
#define ANGLE_OUVERT           90     // couvercle ouvert
#define HEALTH_PERIOD_MS       60000  // rapport de surveillance toutes les 60 s
#define TENSOR_ARENA_SIZE      (400 * 1024)   // en PSRAM ; la valeur réellement utilisée est affichée au démarrage
