# ClearMic

A lightweight, macOS-first menu-bar microphone cleaner and low-latency self-monitor built with **Tauri v2**, **Rust** (`cpal` + `ringbuf` + `rubato` + `nnnoiseless`), a clean-room MIT **CoreAudio HAL `AudioServerPlugIn`** virtual mic (**`ClearMic`**), and minimal vanilla TypeScript/HTML/CSS.

- **v0.3.0 Living Hybrid DSP chain (48 kHz, zero-alloc RT loop):**
  - `Input Gain → 80 Hz HPF + 14 kHz LPF → 481-bin Adaptive STFT Spectral MMSE → Exclusive Neural Core (Fast · RNNoise OR Studio · DeepFilterNet3) → Living Dual ATK Expander + ClickGuard → Speech-Only Auto-Leveler → Soft Limiter (≤ 0 dBFS)`
- **Mutually exclusive neural engines (toggle live mid-call, click-free):**
  - **`Fast · RNNoise` *(default)*:** ~20 ms latency, `<2%` CPU, strongest during-speech HF hiss reduction paired with 72–95% spectral MMSE.
  - **`Studio · DFNet3` *(DeepFilterNet3, pure-Rust `tract`)*:** ~40 ms lookahead, lazily initialized off the RT thread via a lock-free SPSC ring buffer. Crushes non-stationary noise (mechanical keyboards, background voices, TV) — measured **`146.30 dB`** vs **`7.44 dB`** clutter attenuation on our benchmark suite — while gently dialing spectral pre-de-hiss to `20%` on standard presets.
- **Natural presets (zero comb-filtering / zero VAD wet-dry pumping):**
  - **Light:** 100% natural voice — bypasses both neural engines (`80 Hz HPF` + smooth downward expander).
  - **Balanced *(default)*:** Full Living Hybrid chain (`72%` spectral in `Fast` / `20%` in `Studio`) + Living Dual ATK + speech-only AGC.
  - **Strong:** Aggressive noise suppression (`95%` spectral in `Fast` / `20%` in `Studio`) for loud fans / heavy white noise.
  - **ATK:** Native 1:1 BSD-3-Clause port of Audio ToolKit's `ATKExpander` (two stackable stages: Fast Gate `-32 dB / slope 100` → Smooth Gate `-30 dB / slope 21`) paired with either neural engine. Chain order and all quadratic `SetShape(2.0)` sliders are customizable in **Fine-Tune**.
- **macOS-native experience:**
  - **Menu-bar-only popover (`LSUIElement` / `ActivationPolicy::Accessory`):** No Dock icon; left-click the menu-bar icon to toggle the anchored popover; click outside or press `Esc` to dismiss.
  - **Apple Liquid Glass:** Uses `NSGlassEffectView` on macOS 26+ via `window-vibrancy`, falling back cleanly to `NSVisualEffectMaterial::Popover` vibrancy on macOS 11–15, with layered frosted CSS cards.
  - **Built-in `ClearMic` virtual mic (`drivers/ClearMic/`):** Clean-room MIT CoreAudio HAL driver exposing a fixed 48 kHz stereo Float32 loopback microphone (`DeviceCanBeDefaultDevice = 1` for Input, `0` for Output so it never steals system audio). BlackHole 2ch remains supported as a fallback.
  - **Launch at Login:** Toggle in **Fine-Tune** powered by `tauri-plugin-autostart`.
- **Windows local test harness:** Keeps a standard dark utility window (launched safely via `dev-win.bat`) with virtual output selection tucked inside **Fine-Tune → Dev Output (Windows Test)**.
- **Friend setup guide (macOS):** see [`docs/FRIEND_MAC_SETUP.md`](docs/FRIEND_MAC_SETUP.md).

---

## Local Development & Testing (Windows)

Run inside `C:\Users\caedes\Downloads\mac cheese`:

```powershell
# Launch ClearMic safely (prevents vcvarsall PATH overflow and os error 1455)
.\dev-win.bat
```

Or run verification directly:
```powershell
cmd /c 'call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 -vcvars_ver=14.44 && set "RUSTUP_TOOLCHAIN=stable-x86_64-pc-windows-msvc" && set "CARGO_BUILD_JOBS=1" && set "CARGO_PROFILE_DEV_DEBUG=0" && cargo test --workspace --locked && cargo build -p clearmic --locked'
npm run build
```

---

## Building the macOS `.pkg` Installer via GitHub Actions

No Mac or paid Apple Developer account required. See [`.github/workflows/build-macos.yml`](.github/workflows/build-macos.yml):

1. **Manual test build (artifact only):**
   - **Actions → Build macOS (.pkg) → Run workflow**
   - Leave `include_intel` unchecked for Apple Silicon (`arm64`), or check it to also build Intel (`x86_64`).
   - Download `ClearMic-0.3.0-arm64.pkg` (plus `Uninstall ClearMic.command` and `.app.zip` fallback) from **Artifacts**.
2. **Release build (creates a GitHub Release with `.pkg` + uninstaller):**
   ```bash
   git tag v0.3.0
   git push origin v0.3.0
   ```
   Send `ClearMic-0.3.0-arm64.pkg` and [`docs/FRIEND_MAC_SETUP.md`](docs/FRIEND_MAC_SETUP.md) to your friend.
