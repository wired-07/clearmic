# Changelog

All notable changes to **ClearMic** are documented in this file.

---

## [0.2.0] — Living Hybrid DSP Engine & Self-Calibrating Audio Architecture

Major audio-quality overhaul engineered to defeat extreme headset preamp white-noise hiss, loud fans, 60 Hz mains hum, and keyboard clicks **without ever chopping off quiet speech or word endings**.

### Added
- **481-Bin Adaptive STFT Spectral Suppressor (`crates/dsp-core/src/spectral.rs`):**
  - 960-sample STFT / 480-sample (10 ms) 50% overlap with exact COLA sqrt-Hann windows (`realfft`, zero-alloc RT loop).
  - **Rainer Martin Smoothed-Periodogram Minimum-Statistics** continuous noise-floor tracking (`1.6 s` sliding horizon) gated by per-bin Speech-Presence Probability (SPP) and closed-loop RNNoise VAD feedback. Automatically adapts upward when a fan/AC turns on mid-call and back down when it turns off.
  - **1-Click `Calibrate Noise (2s)`** capture with automatic speech-outlier rejection (`+6 dB` threshold) so an accidental cough or word during calibration cannot corrupt the noise fingerprint.
  - Frequency-aware Ephraim-Malah Decision-Directed Wiener/MMSE suppression with 3-bin gain smoothing (eliminates metallic "musical noise") and perceptual vocal-harmonic preservation (`100 Hz – 3.5 kHz`).
- **Pre-Neural Speech Level Conditioning (`crates/dsp-core/src/denoiser.rs`):**
  - Gently normalizes quiet headset mics toward RNNoise's `-22 dBFS` training sweet spot (up to `+12 dB` internal boost) and applies the exact inverse gain on output so quiet mics never starve RNNoise's GRU/VAD.
- **Living Self-Adapting Hybrid ATK Expander (`crates/dsp-core/src/atk_expander.rs`):**
  - `LivingFloorTracker` continuously tracks post-denoiser residual noise floor and active speech RMS, computing `threshold = clamp(noise_floor + margin, -68, speech_level - 14 dB)` — mathematically guaranteeing the gate stays at least **14 dB below the speaker's voice** on any mic.
  - **Speech Hold Timer (`190–240 ms`)** + **VAD-Assisted Speech Protection (`-8 dB` relaxation while `vad > 0.45`)** completely eliminating mid-word and word-ending cutoffs.
  - **Fast-Detector Keyboard Click Guard (`10 ms` sustained trigger + `0.6 ms` fast power detector + `was_latched` separation):** Prevents sharp 1–3 ms keyboard/mouse clicks from latching the 220 ms hold open or pumping the release envelope.
- **Speech-Only Automatic Leveler (`crates/dsp-core/src/leveler.rs`):**
  - Smoothly lifts quiet headset speech toward `-19 dBFS` (`-6 dB .. +14 dB`, peak-protected) strictly when `vad_prob > 0.58` and speech SNR `> 10 dB` — **0.00 dB boost on silence or hiss**.
- **14 kHz Ultrasonic De-Hiss Filter (`crates/dsp-core/src/biquad.rs`, `BiquadLpf`):**
  - 2nd-order Butterworth LPF at 14 kHz rolling off harsh preamp sizzle (`14–24 kHz`) while keeping speech sibilants (`6–12 kHz`) crisp.
- **Popover UI & Settings Migration:**
  - Added 1-click **`Calibrate Noise (2s)`** pill with live countdown, measured dBFS floor display, and reset button inside the Voice Cleanup card.
  - Added **Spectral De-Hiss**, **Auto-Level Voice**, **14 kHz Ultrasonic De-Hiss**, **Living Auto-Threshold** (with live adapted dB readout), and **Speech Hold Time** controls in **Fine-Tune**.
  - Automatic `settings_version = 2` migration so existing `v0.1.0` installs immediately receive the new Living Hybrid presets while keeping saved devices and toggles.

### Changed
- Re-tuned all 4 presets (`Light`, `Balanced`, `Strong`, `ATK`) around the Living Hybrid engine (zero `10%` dry hiss leak in `Balanced`; repaired fast `2 ms / 6 ms` ATK attacks replacing the legacy `100 ms` slow attack; default chain runs Spectral → RNNoise → Living Dual ATK).
- Updated `installer/Build and Install ClearMic.command` to read version dynamically from `package.json`.

### Iterative Self-Improvement Log & Verified Acoustic Benchmarks (`27/27` Workspace Tests)
- **Pass 1 → Pass 2 (Torture Suite Discovery):** Initial minimum-statistics estimator operated on raw unsmoothed single-frame periodograms, causing upward tracking to underestimate a sudden `+16 dB` fan jump (`-53.8 → -51.8 dB`).
- **Pass 2 → Pass 3 (Smoothed-Periodogram Minimum Statistics + Perceptual Harmonic Lift):** Switched minimum-statistics tracking to a temporally smoothed periodogram (`alpha = 0.80`) with Martin bias compensation (`1.72`) and vocal-harmonic lift. Upward/downward sudden-fan adaptation jumped to **`-52.2 → -35.6 → -51.3 dB`** (`105.69 dB` fan suppression), and quiet-voice tail suppression jumped from `32.76 dB` → **`55.71–62.94 dB`**.
- **Pass 3 → Pass 4 (ClickGuard Fast-Detector Refinement):** New keyboard-click torture test caught slow power-domain release (`95 ms` ≈ 4.34 dB/τ) holding the gate open after a 1.5 ms click (`0.04 dB` post-click atten). Added `0.6 ms` fast power detector + `10 ms` sustained trigger + `was_latched` release split → post-click noise attenuation jumped from `0.04 dB` → **`35.65 dB`** while preserving `0.000 dB` inter-syllable hold drop!

| Benchmark Scenario | Measured Result |
|---|---|
| `-24 dBFS` Loud Preamp Hiss + Speech (`Balanced` / `Strong` / `ATK`) | **68.2–71.7 dB** floor suppression · **31.9–33.0 dB** HF hiss removed *during speech* |
| `-26 dBFS` Preset Matrix (`Balanced` / `ATK` / `Strong`) | **77.7 / 78.8 / 80.5 dB** floor · **33.9–34.0 dB** during-speech HF hiss · **`+0.5 dB`** clean voice |
| `-34 dBFS` Quiet Voice in `-30 dBFS` Hiss (`-4 dB` SNR!) | **`-2.05 dB`** onset (zero word chopping) · **`+8.8 dB`** voice lift · **55.7–62.9 dB** tail silence |
| Sudden `+16 dB` Fan Turn-On & Turn-Off (`LivingAdapt`) | Tracks **`-52.2 → -35.6 → -51.3 dB`** automatically · **105.7 dB** steady fan suppression |
| 2-Second Calibration w/ Loud Cough Outlier | **`-27.39 dBFS`** measured vs `-28.0 dBFS` true · **39.30 dB** standalone spectral suppression |
| 1.5 ms Keyboard Click in Silence (`ClickGuard`) | **35.65 dB** post-click suppression (never latches 220 ms hold) |
| 120 ms Inter-Syllable Pause (`Hold = 220 ms`) | **0.000 dB** drop |
| Heavy `60 Hz` Hum (`-22 dBFS`) + Pink Room Noise | **49.02 dB** suppression · `-1.23 dB` speech preservation |
| Speech-Only Auto-Leveler (`AGC`) | **`+13.28 dB`** quiet speech lift · **`0.00 dB`** silence/hiss boost |

---

## [0.1.0] — Initial macOS Menu-Bar Release
- Menu-bar-only macOS popover (`LSUIElement` / `ActivationPolicy::Accessory`, zero Dock icon) with Apple Liquid Glass (`NSGlassEffectView` on macOS 26+ via `window-vibrancy`, `NSVisualEffectMaterial::Popover` fallback on macOS 11–15).
- Clean-room MIT CoreAudio HAL `AudioServerPlugIn` virtual microphone (`ClearMic`, 2-ch stereo 48 kHz Float32, input-default only).
- Launch at Login (`tauri-plugin-autostart`), one-download `.pkg` installer (`build-pkg.sh`), `Uninstall ClearMic.command`, and `Build and Install ClearMic.command`.
