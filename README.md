# ClearMic

A lightweight, macOS-first menu-bar microphone cleaner and low-latency self-monitor built with **Tauri v2**, **Rust** (`cpal` + `ringbuf` + `rubato` + `nnnoiseless`), a clean-room MIT **CoreAudio HAL `AudioServerPlugIn`** virtual mic (**`ClearMic`**), and minimal vanilla TypeScript/HTML/CSS.

- **v0.3.1 Transparent Studio-First DSP chain (48 kHz, zero-alloc RT loop):**
  - Default `Balanced`: `80 Hz HPF → Studio · DFNet3 (full-band 48 kHz, post-filter OFF, lossless bypass > 25 dB SNR, 28 dB cap) → Gentle Smooth Expander (2.5:1, 260 ms hold) → Soft Limiter (≤ 0 dBFS)` — zero spectral hollowing, zero LPF air loss, zero forced AGC.
- **Mutually exclusive neural engines (toggle live mid-call, click-free):**
  - **`Studio · DFNet3` *(default — DeepFilterNet3, pure-Rust `tract`)*:** Full-band 48 kHz complex-phase processing, lazily initialized off the RT thread via a lock-free SPSC ring buffer and zero-alloc 8-frame silent flush (zero split-band double-voice echo). Crushes keyboards & room clutter (`27.53 dB` vs `14.32 dB` Fast on the `28 dB` natural cap).
  - **`Fast · RNNoise`:** ~20 ms latency, `<2%` CPU, phase-aligned `90%` wet / `10%` matched dry air (`-0.21 dB` speech, `+0.15 dB` upper formants).
- **Natural presets (zero comb-filtering / zero VAD wet-dry pumping):**
  - **Light:** Pure raw-like voice — bypasses both neural engines (`80 Hz HPF` + gentle `2.0:1` silence gate).
  - **Balanced *(default)*:** Transparent studio clarity (`0%` spectral, LPF/AGC off, `28 dB` DFNet3 / `90%` Fast).
  - **Strong:** Heavy fans & loud room noise (`48 dB` DFNet3; `30%` musical spectral + `14 kHz` LPF in `Fast`).
  - **ATK:** Broadcast dual AudioTK `AtkExpander` gate paired with either neural engine (`35 dB` DFNet3; `20%` spectral + `92%` Fast). Chain order and all quadratic `SetShape(2.0)` sliders are customizable in **Fine-Tune**.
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
   - Download `ClearMic-0.3.1-arm64.pkg` (plus `Uninstall ClearMic.command` and `.app.zip` fallback) from **Artifacts**.
2. **Release build (creates a GitHub Release with `.pkg` + uninstaller):**
   ```bash
   git tag v0.3.1
   git push origin v0.3.1
   ```
   Send `ClearMic-0.3.1-arm64.pkg` and [`docs/FRIEND_MAC_SETUP.md`](docs/FRIEND_MAC_SETUP.md) to your friend.
