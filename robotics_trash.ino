#include <Arduino.h>
#include <Servo.h>

// Four category servos: connect their signal wires to Arduino pins 7-10.
Servo categoryServos[4];
const uint8_t SERVO_PINS[4] = {7, 8, 9, 10};
const char* CATEGORY_NAMES[4] = {"METAL", "ORGANIC", "PAPER", "PLASTIC"};

const uint8_t CLOSED_ANGLE = 0;
const uint8_t OPEN_ANGLE = 90;
const uint16_t OPEN_TIME_MS = 1000;

String serialCommand = "";

void closeAllServos() {
  for (uint8_t i = 0; i < 4; i++) {
    categoryServos[i].write(CLOSED_ANGLE);
  }
}

void openCategory(uint8_t categoryIndex) {
  if (categoryIndex >= 4) return;

  closeAllServos();
  categoryServos[categoryIndex].write(OPEN_ANGLE);
  Serial.print(CATEGORY_NAMES[categoryIndex]);
  Serial.println(" servo open");
  delay(OPEN_TIME_MS);
  closeAllServos();
  Serial.println("Servos closed; ready");
}

void runServoTest() {
  Serial.println("Testing all four servos...");
  for (uint8_t i = 0; i < 4; i++) {
    openCategory(i);
  }
  Serial.println("Test complete");
}

void processCommand(String command) {
  command.trim();
  command.toUpperCase();

  if (command == "METAL" || command == "1") {
    openCategory(0);
  } else if (command == "ORGANIC" || command == "ORGANIQUE" || command == "2") {
    openCategory(1);
  } else if (command == "PAPER" || command == "PAPIER" || command == "3") {
    openCategory(2);
  } else if (command == "PLASTIC" || command == "PLASTIQUE" || command == "4") {
    openCategory(3);
  } else if (command == "TEST") {
    runServoTest();
  } else if (command == "HOME") {
    closeAllServos();
    Serial.println("All servos closed");
  } else if (command.length() > 0) {
    Serial.println("Unknown command. Send METAL, ORGANIC, PAPER, PLASTIC, TEST, or HOME.");
  }
}

void setup() {
  for (uint8_t i = 0; i < 4; i++) {
    categoryServos[i].attach(SERVO_PINS[i]);
  }
  closeAllServos();

  Serial.begin(115200);
  Serial.println("EcoSort servo controller ready (115200 baud)");
  Serial.println("Send METAL, ORGANIC/ORGANIQUE, PAPER/PAPIER, PLASTIC/PLASTIQUE, TEST, or HOME");
}

void loop() {
  while (Serial.available() > 0) {
    char received = (char)Serial.read();

    if (received == '\n' || received == '\r') {
      processCommand(serialCommand);
      serialCommand = "";
    } else {
      serialCommand += received;

      if (serialCommand.length() > 32) {
        serialCommand = "";
        Serial.println("Command too long; cleared");
      }
    }
  }
}
