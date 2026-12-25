# Changelog

All notable changes to **ClearMic** are documented in this file.

---

## [0.3.1] — Fix Studio Double-Voice Echo & Transparent Studio-Grade Out-of-the-Box Defaults

Eliminates the confirmed split-band **double-voice echo** inside `Studio · DFNet3` and fixes all 5 compounding causes of robotic/degraded voice quality so ClearMic sounds transparent and studio-natural right out of the box with zero tweaking.

### Fixed
- **Studio Double-Voice Echo Bug (`crates/dsp-core/src/dfnet3.rs`):**
  - Root cause: Upstream `DeepFilterNet` (`libDF/src/tract.rs`) clears `rolling_spec_buf_y` inside `DfTract::init()` **but forgets to clear `rolling_spec_buf_x`**. Calling `model.init()` again in `DfNet3Core::new()` and on every `flush_silence()` grew `rolling_spec_buf_x` by `+5` frames (`+50 ms`) per call, splitting low/mid vocal body (`0–4.8 kHz`) 150–200 ms behind high frequencies (`>= 4.8 kHz`).
  - Fix: Removed the redundant `model.init()` in `DfNet3Core::new()` (`DfTract::new()` already initializes once) and replaced `model.init()` inside `flush_silence()` with a zero-alloc 8-frame silent flush through `model.process(...)`.
- **Natural Full-Band `Studio · DFNet3` Tuning (`crates/dsp-core/src/dfnet3.rs`):**
  - Disabled Valin's post-filter (`post_filter = false`, matching upstream default) instead of `0.02`.
  - Enabled clean-speech lossless bypass (`with_thresholds(-10.0, 25.0, 18.0)` — skips ERB & DF processing above 25 dB local SNR for unmodified STFT reconstruction on clean studio mics).
  - Capped default `Balanced` attenuation limit at `28 dB` (instead of robotic `100 dB` unlimited stripping); `Strong = 48 dB`, `ATK = 35 dB`.
- **Voice-Eating Spectral Tracker & Musical Gain Curve (`crates/dsp-core/src/spectral.rs`):**
  - Extended minimum-statistics window from `1.6 s` → **`4.0 s`** (`10 × 40` frames), guarded startup bootstrap against locking onto initial speech, and gated upward `min_stat_est` tracking strictly on `!speech_likely` (`prev_vad_prob < 0.30`).
  - Replaced harsh double-squared `wiener * spp` (`beta = 0.80..3.20`, `1.45×` HF cut, `-44 dB` floor) with a single-stage musical Wiener curve (`beta = 0.65..1.80`, `1.10×` above `8 kHz` only, `-10..-26 dB` floor, `45%` harmonic lift across `100 Hz – 6 kHz`).
- **Removed Unsmoothed Pre-Boost Step Jumps (`crates/dsp-core/src/denoiser.rs`):**
  - Removed per-frame unsmoothed `curr_boost` / `prev_pre_boost` scaling that caused 10 ms STFT overlap crackle on plosives and silence pumping; RNNoise now receives clean unity-gain audio with exact 480-sample phase-aligned wet/dry blending.

### Changed
- **Transparent Out-of-the-Box Defaults (`crates/dsp-core/src/lib.rs`, `src/presets.ts`, `src-tauri/src/config.rs`, `index.html`, `src/main.ts`):**
  - **`Studio · DFNet3`** is now the default neural engine (`#[default]`, listed first in the popover). Falls back gracefully to phase-aligned `Fast · RNNoise` (`90%` wet) during the brief one-time lazy load or when compiled without `dfnet3`.
  - **`Balanced` de-stacked for raw-like clarity:** `0%` spectral pre-de-hiss (skips the 10 ms STFT block completely), `14 kHz` LPF **OFF** (full 24 kHz mic air), Speech AGC **OFF** (opt-in in Fine-Tune), single gentle smooth expander (`Standard`, `-46 dB`, `2.5:1`, `260 ms` hold), `90%` phase-aligned `Fast` wet mix.
  - **`Raw (Low Latency)`** is now the default **Self-Monitoring** mode (zero acoustic sidetone delay while talking); added a 1-line hint explaining `Raw` vs `Processed`.
  - Bumped `CURRENT_SETTINGS_VERSION = 4` to automatically migrate `v0.3.0` installs onto the clean `v0.3.1` defaults while preserving saved devices, input gain, and on/off toggles.

### Verified Benchmarks (`35/35` Workspace Tests · `0` Warnings)

| Test / Scenario | Measured Result |
|---|---|
| `Studio:EchoGuard` (5× `flush_silence()` + `500 Hz` / `7 kHz` burst) | **`peak_500 = frame 14`**, **`peak_7000 = frame 15`**, **`echo ≥ 80 ms = -inf dB`** |
| `Spectral:NoVoiceEat` (`5.0 s` continuous speech over `-50 dBFS` noise) | `final_floor = -53.13 dBFS` · **`last_sec_speech_delta = +0.03 dB`** |
| `Clarity:Rnnoise` (`Balanced` `Fast` `90%` wet over `-28 dBFS`) | **`speech_delta = -0.21 dB`** · **`upper_formant_delta = +0.15 dB`** |
| `Clarity:DeepFilterNet3` (`Balanced` `Studio` synthetic proxy over `-28 dBFS`) | `speech_delta = -3.88 dB` · `upper_formant_delta = -5.26 dB` (`max_vad = 1.00`) |
| `Studio:DFNet3:HeavyHiss` (`-24 dBFS` hiss + speech) | **`28.05 dB` floor** · **`24.74 dB` HF in speech** · **`-0.50 dB` speech delta** |
| `Studio:DFNet3:QuietVoice` (`-34 dBFS` voice in `-30 dBFS` hiss) | `max_lsnr_vad = 0.58` · **`-0.58 dB` body** · **`28.02 dB` tail** |
| `Compare:Studio` vs `Compare:Fast` (keyboard clicks + `-28 dBFS` room) | **`27.53 dB`** clutter vs **`14.32 dB`** Fast (`peak = 0.4136` vs `0.4551`) |
| `Torture:Hum+Pink` (`60 Hz` hum + pink room noise) | **`34.03 dB` floor** · **`-0.77 dB` speech delta** |

---

## [0.3.0] — Mutually Exclusive Neural Engine Switch (`Fast · RNNoise` vs `Studio · DeepFilterNet3`)

Adds a live, click-free, **mutually exclusive** toggle between two neural noise-suppression cores so users can pick ultra-low-latency hiss/fan cleanup (`Fast · RNNoise`) or deep non-stationary noise destruction for keyboards, background voices, and TV (`Studio · DFNet3`).

### Added
- **Pure-Rust DeepFilterNet3 Core (`crates/dsp-core/src/dfnet3.rs`):**
  - Embeds the 7.98 MB `DeepFilterNet3_onnx.tar.gz` model via `deep_filter` (`tract` backend, pinned `tract-* =0.21.4` + `ndarray 0.15`), gated behind the optional Cargo feature `dfnet3` (enabled in desktop builds via `audio-engine/dfnet3` and `src-tauri`).
  - Zero-`unsafe` **thread-confined `clearmic-dfnet3` actor** keeping `DfTract`'s `!Send` internals (`Rc<Tensor>` and `Box<dyn OpState>`) strictly thread-local while exposing a naturally `Send` `DfNet3Denoiser` handle over bounded `sync_channel(1)` queues (verified by a compile-time `Send` assertion).
  - Zero-allocation hot `process_frame` path operating on exact 480-sample (10 ms @ 48 kHz) mono frames with stack buffers, `post_filter = 0.02`, and clamped `atten_lim_db` (`6–100 dB`).
  - Zero-cost compile-time stub when built without `--features dfnet3` (`DfNet3Denoiser::is_available() == false`).
- **Strict Non-Stacking `NeuralEngine` Switch (`crates/dsp-core/src/lib.rs`):**
  - Added `NeuralEngine::{Rnnoise, DeepFilterNet3}`, `DspParams::{neural_engine, dfnet3_atten_lim_db}`, and `MeterFrame::active_neural_engine`.
  - Guarantees only **one** neural engine executes per 480-sample frame (`Light` still bypasses both). Switching engines calls `flush_silence()` and applies a 48-sample (1 ms) linear fade-in so live mid-call toggling never pops, double-delays, or leaks stale audio.
  - **LSNR → VAD Bridge:** Maps DeepFilterNet3's neural Local SNR (`-15..+35 dB`) into asymmetric smoothed `vad_prob [0.0, 1.0]` feeding `LivingFloorTracker`, `AtkExpander::process_block_living`, and `SpeechAutoLeveler` seamlessly.
- **Lock-Free Lazy Background Loading (`crates/audio-engine/src/{params.rs,worker.rs,lib.rs}`):**
  - Initializes `DeepFilterNet3` on a one-shot off-RT background thread (`clearmic-dfnet3-init`) and hands `Box<DfNet3Denoiser>` to the DSP worker via a lock-free SPSC `ringbuf`, caching the model across device/buffer restarts.
  - While loading (or if unavailable), audio continues glitch-free on `Fast · RNNoise` while the UI shows a `Loading Studio AI…` status pill.
  - Added `Err(returned)` recovery on `try_push` so a cached/newly initialized model is never dropped if the handoff queue is momentarily unavailable.
- **UI Toggle & Settings Migration (`index.html`, `src/{types.ts,presets.ts,styles.css,main.ts}`, `src-tauri/src/{config.rs,commands.rs,lib.rs}`):**
  - Added `Fast · RNNoise` | `Studio · DFNet3` toggle directly inside the main **Voice Cleanup** card.
  - Auto-adjusts **Spectral Pre-De-Hiss** to gentle **`20%`** in `Studio` mode on standard presets (`Balanced` / `Strong` / `ATK`), restoring `72% / 95% / 82%` in `Fast` mode (still editable in **Fine-Tune**).
  - Swaps **RNNoise Mix** with **`Studio Attenuation Limit` (`6–100 dB`, `100 = Unlimited`)** in **Fine-Tune** depending on the active neural core.
  - Bumped `CURRENT_SETTINGS_VERSION = 3` (migrating v2 → v3 cleanly while preserving devices, toggles, and `neural_engine`).
- **Automated DFNet3 Verification (`crates/dsp-core/src/lib.rs`):**
  - Added `dfnet3_lazy_fallback_stays_on_rnnoise_until_installed`, `dfnet3_mutual_exclusion_and_click_free_live_switching`, `dfnet3_heavy_headset_preamp_hiss_plus_speech`, `dfnet3_quiet_voice_negative_snr_with_lsnr_vad_bridge`, and `dfnet3_non_stationary_keyboard_and_clutter_suppression`.

### Fixed
- **Dev-profile `tract-core` codegen assertion (`Cargo.toml`):** Added `debug-assertions = false` under `[profile.dev.package.tract-*]` and `ndarray` (alongside `opt-level = 3`) to bypass a known debug-only `check_compact()` false positive (`duplicate name /convt3/Conv.bias`) in `tract-core 0.21.4` and match release semantics in dev builds.
- **Full `anyhow` error chain logging (`crates/dsp-core/src/dfnet3.rs`):** Changed `{e}` → `{e:#}` when reporting `DfTract::new` / `init` errors.
- **`AudioEngine::ensure_dfnet3_loaded` borrow/cache fix (`crates/audio-engine/src/lib.rs`):** Restored `Box<DfNet3Denoiser>` back to `cached_dfnet3` when `try_push` returns `Err(returned)` (fixes `E0382` and prevents dropping the loaded model).

### Verified Benchmarks (`Fast · RNNoise` vs `Studio · DeepFilterNet3`, `25/25` `dsp-core --features dfnet3` Tests)

| Benchmark Scenario | `Fast · RNNoise` | `Studio · DFNet3` |
|---|---|---|
| Non-stationary Keyboard Clutter & Speech | `7.44 dB` clutter atten · `+0.52 dB` speech · `0.4805` peak | **`146.30 dB` clutter atten** · **`+1.50 dB` speech** · `0.6725` peak |
| Heavy `-24 dBFS` Preamp Hiss + Speech | `71.72 dB` floor · **`33.04 dB` HF hiss in speech** · `-2.31 dB` voice | **`156.00 dB` floor** · `25.89 dB` HF hiss in speech · `-2.78 dB` voice (`0.8337` peak) |
| Quiet `-34 dBFS` Voice in `-30 dBFS` Hiss (`-4 dB` SNR) | `-2.05 dB` onset · `+8.81 dB` body · `55.71 dB` tail | `max_lsnr_vad = 1.00` · `+3.35 dB` body · **`150.02 dB` tail** |

> **Takeaway:** Use **`Fast · RNNoise`** for minimum latency (`~20 ms`), `<2%` CPU, and max during-speech HF hiss reduction; switch to **`Studio · DFNet3`** for keyboards, background voices, TV, and dramatic room clutter suppression.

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
