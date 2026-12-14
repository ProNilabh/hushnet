# HushNet

**Semantic TinyML acoustic sensing over LoRa for low-power environmental monitoring**

HushNet is a small sensor node that listens to its surroundings, recognises a sound on the device itself (for example a chainsaw, fire or birds) and sends only the result, a few bytes, over a LoRa radio link. No audio leaves the node.

This repository holds the firmware, training notebook and tools of my master's dissertation. It is work in progress.

Repository: https://github.com/ProNilabh/hushnet

## About

| | |
|---|---|
| Author | Nilabh Pandey |
| Degree | Master's dissertation, Computer and Telematics Engineering (MECT), Universidade de Aveiro, Portugal. Double degree with the Master's in IT, Digitalization and Sustainability, Lucerne University of Applied Sciences and Arts (HSLU), Switzerland |
| Host institution | Instituto de Telecomunicações (IT), Aveiro |
| Supervisors | Dr. Arnaldo S. R. Oliveira (Universidade de Aveiro, IT) |
| | Dr. Fábio D. L. Coutinho (Universidade de Aveiro, IT) |
| | Dr. Christian Schucan (HSLU) |
| Period | 2026 to 2027 |

## Why

Forests are large and remote. Sending recorded sound from many battery-powered nodes is not possible over LoRa, because the link carries very little data and the 868 MHz band limits how long a device may transmit. If the node classifies the sound itself, one short message is enough.

The dissertation asks how small that message can be, and how much energy and airtime the approach saves, while the detection stays reliable. It also looks at the sustainability of such a network and at its responsible use.

## How it works

```
sound -> 1 s window (16 kHz) -> log-Mel features (49 x 40) -> small CNN (8-bit)
      -> class + confidence -> 6-byte LoRa packet -> receiver shows the result
```

- **Node:** Heltec WiFi LoRa 32 V4 (ESP32-S3 with an SX1262 radio).
- **Receiver:** Arduino Nesso N1 (ESP32-C6 with an SX1262 radio), which shows the class, confidence, signal strength and packet counters on its screen.
- **Packet:** 6 bytes (marker, node, sequence number, class, confidence), plain LoRa at 868.1 MHz, spreading factor 7, 125 kHz. Time on air about 36 ms. The firmware keeps the node inside the 1 % duty cycle.

## Project phases

| Phase | Content | Status |
|---|---|---|
| 1 | Literature review and research questions | Done, being finalised |
| 2 | Proof of concept: on-device classification of stored clips and a LoRa link between two boards | Done |
| 3 | Move of the firmware from the Arduino IDE to VS Code (pioarduino) | Done |
| 4 | Model benchmarking: several models and class counts, on the PC and on the microcontroller (accuracy, time, memory, number format, energy) | Next |
| 5 | Node hardware: microphone, battery, solar panel, enclosure | Parts on order |
| 6 | Several nodes and combining their reports at the receiver | Planned |
| 7 | Field tests and the sustainability and responsible-use assessment | Planned |

## Current state (December 2026)

Firmware version 0.1 (proof of concept).

- The proof-of-concept model has 4 classes (background, chainsaw, fire, birds), 4,036 parameters and a size of 14,864 bytes as an 8-bit TensorFlow Lite model.
- On the test part of the data (ESC-50, fold 5, 40 clips) the 8-bit model reaches 0.869 per window and 0.900 per clip on the PC. This is a laboratory figure on a public dataset, not a field result.
- On the Heltec board the features and scores are identical to the PC for all 8 stored test clips.
- One 1 s window takes about 88 ms on the ESP32-S3 with the VS Code build (features about 35 ms, model about 54 ms). The earlier Arduino IDE build measured about 78 ms.
- The receiver gets the 6-byte packets and displays them.

**Limits today:** no microphone on the node yet, a very small model, 4 classes only, no energy measurement and no range test with measured distances.

## Repository layout

```
platformio.ini        build settings for both boards (VS Code, pioarduino)
boards/               board definition for the Heltec WiFi LoRa 32 V4
src/                  firmware: main.cpp and the hn_*.h modules
                      (board, config, features, inference, model data, radio, display)
lib/                  libraries for the Arduino Nesso N1
firmware/             the first version as Arduino IDE sketches (kept for reference)
notebook/             training notebook for Google Colab (hushnet_train.ipynb)
docs/                 block diagram, feature examples, trained 8-bit model, training log
tools/pc/             PC scripts: serial logger, benchmark, LoRa sweep
tools/host_test/      runs the firmware's feature and inference code on a PC for comparison
```

## Build and run

1. Install VS Code and the **pioarduino IDE** extension.
2. Open this folder in VS Code.
3. Choose the environment `heltec_v4` (node) or `nesso_n1` (receiver), then Build and Upload.
4. Open the serial monitor at 115200 baud.

Serial commands on the node:

| Command | What it does |
|---|---|
| `INFO` | Shows board, radio and model information |
| `INFER` | Classifies the stored test clips and compares with the PC reference |
| `SEND n` | Sends the result for clip n once |
| `PING n` | Link test with n pings |
| `MODE NODE` | Classifies and sends one packet every 10 s |
| `MODE IDLE` | Stops sending |
| `HELP` | Lists all commands |

Main dependencies: pioarduino platform release 55.03.313 (Arduino core 3.3.13), RadioLib 8.0.0, Chirale_TensorFlowLite 2.0.0, M5GFX 0.3.1.

## Data

The proof-of-concept model was trained on ESC-50 (K. J. Piczak, "ESC: Dataset for Environmental Sound Classification", ACM Multimedia 2015, https://github.com/karolpiczak/ESC-50). ESC-50 is licensed CC BY-NC, so its audio is for non-commercial use only. The 8 short test clips stored in the firmware (`hn_replay_clips.h`) are taken from ESC-50 and fall under the same licence.

## Next steps

- Train and compare several models with more sound classes on the PC.
- Run the same models on the microcontroller and measure accuracy, time, memory and energy.
- Compare number formats (32-bit floating point, 16-bit and 8-bit) on the device.
- Add live audio: first from a laptop microphone over USB (a local test version exists), then from a microphone on the node.

## Contact

Nilabh Pandey, Universidade de Aveiro.
