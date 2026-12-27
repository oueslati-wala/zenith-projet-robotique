# EcoSort — AI-Assisted Waste Sorting System

**Zenith · 4IA2 · Introduction to Robotics**

EcoSort is a smart waste-sorting prototype that classifies an item from an image and routes supported waste to one of four bins using servo-driven lids. Low-confidence predictions and items outside the supported categories are rejected as **Unknown** instead of opening a bin.

The project includes a desktop simulation, Arduino Uno and Wokwi demonstrations, an optional PC-to-Uno bridge, an ESP32-S3 firmware target, and notebooks for model training/export.

> **Hardware note:** Test the software and actuator movement without a person or fragile object in the mechanism. Power servos from a suitable separate 5 V supply, share ground with the controller, and level-shift the HC-SR04 ECHO signal before connecting it to an ESP32-S3.

## Contents

| Path | Purpose |
|---|---|
| `simulation_pygame/` | Main desktop simulation; runs the quantized model, supports images and cameras, records metrics, and can command an Arduino over USB. See [its detailed guide](simulation_pygame/LISEZMOI.md). |
| `esp32s3_ecosort/` | ESP32-S3 firmware, board/pin configuration, and model headers. |
| `simulation_wokwi_esp32s3/` | Wokwi wiring and instructions for simulating the ESP32-S3 flow. See [its guide](simulation_wokwi_esp32s3/LISEZMOI.md). |
| `arduino_uno_simulation/wokwi/` | Wokwi Arduino Uno circuit for a serial-input demonstration. |
| `pc_bridge/` | Optional PC inference bridge for an Uno or Wokwi serial connection. |
| `robotics_trash.ino` | Root Arduino sketch used by the Pygame-to-Uno servo option. |
| `uno_servo_controller/` | Standalone Uno servo-controller sketch. |
| `robotique (9).ipynb` | Current model-training/export notebook. |
| `notebook/` | Additional training and experimentation notebooks. |
| `requirements.txt` | Python dependencies for the Pygame simulation. |
| `requirements-dev.txt` | Same, plus the tools used by the tests and the pipeline. |
| `tests/` | Automatic tests: embedded model = Python model, consistent constants, edge cases, full scenario. |
| `outils/` | `pipeline.py` (one-command verification), `export_c.py` (`.tflite` → C headers), `figures.py`. |
| `docs/` | Specification (*cahier des charges*) and technical report (Word and PDF, in French), figures, `mesures.json`. |

## How it works

The current model is a fully quantized **int8 MobileNetV2** classifier. Its supported output classes are:

| Model output | Sorting destination |
|---|---|
| `plastic` | Plastic |
| `paper` or `cardboard` | Paper |
| `metal` | Metal |
| `biological` | Organic waste |
| Other classes or confidence below the rejection threshold | Unknown; do not open a bin |

The model uses a 96 × 96 RGB image input. The desktop simulator uses a default rejection threshold of 0.70; the value can be adjusted for experiments. A higher threshold rejects more uncertain items, but may also reject valid waste.

## Quick start: Pygame simulation

### Requirements

- Python 3.12 is the version documented/tested for this project.
- Windows, macOS, or Linux; a webcam is optional.
- The model file `simulation_pygame/ecosort_int8.tflite` and the image folders under `simulation_pygame/images/` are included project assets and are expected by the default simulation modes.

### Install and launch (PowerShell)

Open PowerShell in the project directory and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Set-Location simulation_pygame
python ecosort_sim.py
```

If PowerShell blocks virtual-environment activation, use the Python executable directly instead: `..\.venv\Scripts\python.exe ecosort_sim.py` from `simulation_pygame/`.

Useful modes (run from `simulation_pygame/`):

| Command | Description |
|---|---|
| `python ecosort_sim.py` | Open the interactive simulation. |
| `python ecosort_sim.py --auto` | Start an automatic dataset demonstration. |
| `python ecosort_sim.py --live` | Start with the PC camera. |
| `python ecosort_sim.py --live --camera tel` | Start with a phone camera exposed to Windows as a camera. |
| `python ecosort_sim.py --image "C:\path\to\photo.jpg"` | Classify an image at startup. |
| `python ecosort_sim.py --headless 100` | Process 100 dataset images without opening a window and print measurements. |
| `python ecosort_sim.py --threshold 0.80` | Start with a different rejection threshold. |
| `python ecosort_sim.py --arduino-port COM3` | Send accepted classifications to a connected Uno. Replace `COM3` with the actual port. |
| `python cameras.py` | List available cameras. |

See [simulation_pygame/LISEZMOI.md](simulation_pygame/LISEZMOI.md) for keyboard controls, camera setup, metrics, troubleshooting, and further options. The simulator writes its run history to `simulation_log.csv` and may create capture/correction files alongside the simulator; generated captures are ignored by Git.

## Verify everything with one command

From the project root:

```powershell
python -m pip install -r requirements-dev.txt
python outils/pipeline.py              # tests, evaluation, 10-minute stream test, figures (about 1 min)
python outils/pipeline.py --compiler   # also compiles the sketches and records Flash / RAM
```

Results are written to `docs/mesures.json` and `docs/figures/`; the exit code is non-zero if a test fails. `--compiler`
needs `arduino-cli` (bundled with Arduino IDE 2, or set `ARDUINO_CLI`), the `esp32` core and the two ESP32 libraries.

To deploy a new model, regenerate the C headers and the self-test vectors, then verify:

```powershell
python outils/export_c.py --ecrire path\to\model.tflite --version 4.1.0
python outils/pipeline.py --compiler
```

## Architecture and wiring

![Architecture](docs/figures/fig1_architecture.png)

![ESP32-S3 wiring](docs/figures/fig2_cablage.png)

The wiring figure is generated from `esp32s3_ecosort/config.h`, so it follows the firmware pins.

## Arduino Uno: Pygame inference and physical servos

This option runs the model on the PC; the Uno only receives the selected bin command and moves its servo.

1. Upload the root `robotics_trash.ino` sketch to the Uno.
2. Connect the board and identify its serial port in the Arduino IDE.
3. Close the Arduino Serial Monitor and any other application using that port.
4. From `simulation_pygame/`, run `python ecosort_sim.py --arduino-port COM3`, substituting the correct port.
5. Use the simulator to classify an item. The accepted classes command the corresponding servo; Unknown sends no bin-opening command.

The documented default serial speed is **115200 baud**. Check the sketch and simulator options together if changing it. Verify servo power and movement with the mechanism unloaded before a live demonstration.

## Arduino Uno: optional PC bridge

The separate `pc_bridge/pc_bridge.py` script responds to `CAPTURE` messages from an Uno by classifying a webcam frame or a selected image. It requires TensorFlow, OpenCV, NumPy, and PySerial; TensorFlow is intentionally not installed by the main requirements file. Install those packages separately if using this optional path. From `pc_bridge/`, provide the model path explicitly if it is not in the current directory:

```powershell
python pc_bridge.py --port COM3 --model ..\simulation_pygame\ecosort_int8.tflite
```

For Wokwi's RFC2217 serial bridge, see `arduino_uno_simulation/wokwi/wokwi.toml` and the usage notes at the top of `pc_bridge/pc_bridge.py`.

## ESP32-S3 firmware

The firmware and model headers are under `esp32s3_ecosort/`. Configure the target board and pins in `config.h`; the checked-in default selects the ESP32-S3-EYE/Freenove-style camera pinout. The Wokwi-specific pinout and no-camera mode are alternatives, not settings to combine blindly.

1. Install Espressif's **esp32** board support in Arduino IDE.
2. Install the **Chirale_TensorFlowLite** and **ESP32Servo** libraries.
3. Select the matching ESP32-S3 board, enable PSRAM, and select an application partition of at least 3 MB.
4. Check `config.h` against the exact board revision, camera, sensor, and actuator wiring before uploading.
5. For a no-camera test, set `USE_CAMERA` to `0` and use the exported test images/model assets. For Wokwi, follow [simulation_wokwi_esp32s3/LISEZMOI.md](simulation_wokwi_esp32s3/LISEZMOI.md) and select the Wokwi board configuration.

The firmware includes a startup model consistency check and prints inference/decision events plus periodic health summaries over serial. See the code comments in `esp32s3_ecosort/` for configuration details.

### Electrical precautions

- Do **not** power SG90/MG90S servos from the ESP32's 3.3 V pin. Use a suitable separate 5 V supply and connect grounds together.
- The HC-SR04 ECHO output is 5 V. Use a resistor divider (the project notes specify 1 kΩ / 2 kΩ) to bring it down to a safe ESP32 input level.
- Confirm that every selected GPIO is available and safe for the particular board before connecting hardware; development-board pinouts can differ.

## Wokwi demonstrations

- **ESP32-S3:** the model executes in the simulated firmware, using test images in place of a camera. Follow [the ESP32-S3 Wokwi guide](simulation_wokwi_esp32s3/LISEZMOI.md).
- **Arduino Uno:** the serial prediction is typed manually after the simulated ultrasonic sensor detects an object. Open `arduino_uno_simulation/wokwi/` in Wokwi and use its `diagram.json`, `libraries.txt`, and sketch. The detailed sequence is documented in the sketch and circuit files.

## Train or export the model

The current workflow is documented in `robotique (9).ipynb` and is intended to run in Kaggle:

1. Import the notebook into Kaggle and attach the datasets referenced in its cells.
2. Select a GPU accelerator if available, then run the notebook.
3. Exported artifacts include the int8 `.tflite` model, C header(s) for embedded inference, test images, and model metadata.
4. Copy generated artifacts into the target folders only when intentionally updating the model. Keep the class ordering, quantization details, rejection threshold, and firmware/simulator assets consistent.

The notebook is the source of truth for dataset preparation and model-export steps. Review its dataset licenses and terms before redistribution of any source data or derived images.

## Results and limitations

| Measure | Target | Result |
|---|---|---|
| int8 accuracy, 703 real test photos | ≥ 85 % | 86.6 % |
| Known waste in the wrong bin (threshold 0.70) | ≤ 5 % | 2.8 % |
| Out-of-category items rejected | ≥ 50 % | 55.1 % |
| Detection-to-lid latency | ≤ 2 s | 152 ms (simulation; not measured on the board yet) |

Full analysis: [technical report](docs/Rapport_EcoSort_S5.pdf).

The simulator's measurement output is useful for demonstrations and comparisons, but it is not a substitute for evaluating on a separate, representative test set. Dataset images may overlap with training data, and PC inference timings do not predict ESP32-S3 performance. A four-class classifier must choose among its known classes unless the rejection rule or another unknown-detection mechanism rejects the input. Validate thresholds and real-world performance before relying on any sorting decision.

## Troubleshooting

- **Missing Python module:** activate the virtual environment and reinstall with `python -m pip install -r requirements.txt`.
- **Model or sample images not found:** run commands from `simulation_pygame/`, confirm the corresponding assets exist, or pass the model/image-folder options supported by the script.
- **Camera is unavailable or black:** close other camera applications, check Windows camera permissions, and verify the camera index/source.
- **Serial port is busy:** close Arduino Serial Monitor and other serial clients, then retry with the correct port.
- **ESP32-S3 build or memory issue:** verify PSRAM, partition size, selected board, installed libraries, and model header files.

## License and attribution

No project license is specified in this repository. Unless a license is added, do not assume that the source code or bundled assets may be redistributed or reused. Dataset and dependency terms remain those of their respective authors.
