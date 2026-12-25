# T-Dongle-S3-Dual Swarm Probe — working notes

Campaign plan: claim-by-claim feasibility probe (C1 on-chip LLM, C2
ESP-NOW/BLE/WiFi mesh, C3 MSC bootable media for llm.asm, C4 mass
storage, C5 mediator bridging, C6 "AI-DMA" reinterpretation). Deliverable:
`REPORT.md` with per-claim verdicts.

Build mirror on ostf-digit: `~/t-dongle-s3-probe/` (vendor tree rsync'd;
GVFS too slow for arduino-cli builds). Canonical sources sync back here.

## Phase 0 — inventory (DONE 2026-12-25, ostf-digit)

All 4 ESP32-S3 chips verified with esptool v5.3.1
(`~/.arduino15/packages/esp32/tools/esptool_py/5.3.1/esptool`, native
binary — works, auto-reset via RTS/DTR confirmed):

| tty | dongle | role | MAC | flash |
|---|---|---|---|---|
| /dev/ttyACM0 | 5B4A067907 if00 | core1 (SDMMC) | 10:20:ba:35:1c:ec | 16 MB |
| /dev/ttyACM1 | 5B4A067907 if02 | core2 | 10:20:ba:34:a4:8c | 16 MB |
| /dev/ttyACM2 | 5B4A067875 if00 | core1 (SDMMC) | 10:20:ba:35:1b:70 | 16 MB |
| /dev/ttyACM3 | 5B4A067875 if02 | core2 | 10:20:ba:34:a2:e8 | 16 MB |

- All: ESP32-S3 QFN56 rev v0.2, WiFi + BT5, dual-core LX7 @240 MHz,
  512 KB SRAM, **no PSRAM**, 16 MB flash.
- All four sit in UART download mode; **no BOOT button hold needed** —
  opening the port resets into download mode (auto-reset circuit works).
- udev labels `/dev/dongle-{digit,sheraton}-core{1,2}` are stale seat
  names from 2026-11-09: **both dongles are physically on digit now**
  (907 behind the camera hub on bus 3). Re-verify seat bindings before
  any multi-host flashing.

### Topology correction (vs original plan)

- CH343 (`1a86:55d2`) = **debug UART only**, one per dongle, wired to both
  chips' UART0. Console + flashing live here (`/dev/ttyACM*`, 115200).
- Each chip's **USB-C port is native USB-OTG** (ESP32-S3 USB_SERIAL_JTAG /
  TinyUSB) — a *separate* host lane. MSC device mode and fast CDC appear
  there, not on the CH343. Plan host scripts accordingly: UART for
  control/flashing, USB-C for MSC + bulk CDC.
- Vendor MSC example (`examples/usb_mass_storage`) uses `USBMSC` +
  `SD_MMC` on Core1 pins D0=14 D1=17 D2=21 D3=18 CLK=12 CMD=16; requires
  arduino-esp32 ≥ 3.3.0 (`ARDUINO_USB_MODE=0` USB-OTG/TinyUSB). Core2 has
  no SD — RAM-disk only (~128–256 KB budget).
- Toolchain: `arduino-cli` 1.5.1 + `esp32:esp32 3.3.11` on digit.
  PlatformIO platforms pin arduino-esp32 2.0.17 → **no USBMSC**; use
  arduino-cli for USB phases.

## Phase 1+ — pending

See campaign plan for C1–C6 probes. Known hardware budget: USB-OTG is
Full-Speed 12 Mbps (~1 MB/s) on the USB-C lanes; ESP-NOW is the only
chip-to-chip fabric (no wire between the two chips of a dongle);
512 KB SRAM caps any on-chip model at ~30M params int4/int8 from 16 MB
flash.
