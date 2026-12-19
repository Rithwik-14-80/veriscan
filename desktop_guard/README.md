# VeriScan Desktop Guard

Accuracy-first floating HUD for Windows that monitors video call windows (**WhatsApp Desktop**, **Zoom**, **Microsoft Teams**, **Discord**, **Telegram Desktop**, and browsers) using VeriScan's `v3.3.0` neural detection engine.

## Features

- **DPI-Aware & Invisible to Screen Capture:** Uses Win32 `SetProcessDpiAwareness(2)` and `SetWindowDisplayAffinity(..., WDA_EXCLUDEFROMCAPTURE)` so 125%/150% scaling stays pixel-accurate and the floating HUD never captures itself.
- **Smart Target Detection:** Automatically finds visible call windows (`WhatsApp`, `Zoom`, `Teams`, `Discord`, `Telegram`, `Meet`) and lets you pick any visible desktop window manually when a call window uses a contact's name. Automatically pauses when the target window is minimized.
- **Caller-Only Crop & PiP Mask:** Trims window chrome (title bar, call controls, side margins) and optionally masks the top-right self-view PiP (`26% x 26%`) so only the caller is scanned. Skips dark, covered, or frozen frames locally before sending any network request.
- **Live Call Guard Mode:** Opt-in `2.0s` monitoring via `POST /api/v1/stream/analyze-frame` with 5-frame rolling consensus, 30-second no-face auto-pause, 10-minute session cap, and zero disk writes.
- **1-Click Deep Scan Mode:** Captures a clean lossless PNG (`<= 1280px`) and sends it to `POST /api/v1/extension/analyze` for full `v3.3.0` Stage 1 + Stage 2 + Dual Face + RAIW parity with the web app and Chrome extension.
- **System Tray:** Minimize to tray with `Show/Hide HUD`, `Switch Target Window`, and `Quit`.

## Run Locally (Python)

```powershell
cd desktop_guard
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python veriscan_guard.py
```

Inside the HUD, click the **Settings** button to switch between the live cloud backend (`https://rithwik-14-80--veriscan-backend-fastapi-app.us-east.modal.run`) and a local backend (`http://127.0.0.1:8001`).

## Build Standalone `VeriScanGuard.exe`

Run the one-click build script on Windows:

```cmd
cd desktop_guard
build_exe.bat
```

Output executable:

```text
desktop_guard\dist\VeriScanGuard.exe
```

## Publish to GitHub Releases

1. Build `desktop_guard\dist\VeriScanGuard.exe` via `build_exe.bat`.
2. Create a new Release (or update the latest release tag) in your GitHub repository (`Rithwik-14-80/veriscan`).
3. Upload `VeriScanGuard.exe` as a release asset with the exact filename `VeriScanGuard.exe` so the website download button (`.../releases/latest/download/VeriScanGuard.exe`) resolves directly.
4. Note for testers: Unsigned `.exe` builds may show a Windows SmartScreen prompt on first launch; click **More info** -> **Run anyway**.
