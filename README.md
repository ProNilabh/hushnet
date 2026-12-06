# HushNet proof of concept, VS Code (pioarduino) project

Same source code as the Arduino IDE sketch `hushnet_poc` v0.1. One project, two boards.

| Environment | Board | Role in the demo |
|---|---|---|
| `heltec_v4` | Heltec WiFi LoRa 32 V4 (ESP32-S3 + SX1262) | node: classifies and sends |
| `nesso_n1`  | Arduino Nesso N1 (ESP32-C6 + SX1262) | receiver |

## Folders
- `src/` firmware: `main.cpp` (was `hushnet_poc.ino`) and the `hn_*.h` headers
- `boards/` board definition for the Heltec V4 (not yet part of PlatformIO)
- `lib/` libraries for the Nesso N1: Arduino_Nesso_N1 1.0.0 and Arduino_BMI270_BMM150 1.2.4 (M5GFX 0.3.1, RadioLib 8.0.0 and Chirale_TensorFLowLite 2.0.0 are downloaded on the first build)
- `platformio.ini` build settings

## Use
1. Open this folder in VS Code (File > Open Folder).
2. Pick the environment in the blue bar at the bottom (`env:heltec_v4` or `env:nesso_n1`).
3. Build (tick), Upload (arrow), Monitor (plug). Serial speed 115200.
4. Plug in only the board you are uploading to.

## Check after upload
Send `INFO`, then `INFER`. Expected: 8 of 8 clips agree with the PC, about 78 ms per window on the Heltec.

Both environments were compile-tested on 6 Dec 2026 (Linux, pioarduino core 6.2.0.post1). Not yet tested on hardware.
