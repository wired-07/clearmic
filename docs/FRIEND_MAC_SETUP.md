# ClearMic — Quick Mac Setup (3 Steps)

Takes about 30 seconds, **no BlackHole download and no reboot required**. ClearMic lives quietly in your **top menu bar** (no Dock icon) and automatically creates its own **`ClearMic`** virtual microphone.

---

### 1. Download & Open `ClearMic-0.3.1-arm64.pkg`
1. Download **`ClearMic-0.3.1-arm64.pkg`** from the latest Release (or GitHub Actions artifact) and double-click it.
2. Because ClearMic is free and ad-hoc signed (no paid Apple Developer certificate), macOS blocks it once.
   - Click **Done**.
   - Open **System Settings → Privacy & Security**, scroll down, and click **Open Anyway** next to ClearMic.
   - Confirm with your Mac password or Touch ID.

---

### 2. Finish the Installer
Click **Continue → Install**. The installer automatically:
- Places **ClearMic** in `/Applications/ClearMic.app`
- Installs the **`ClearMic`** virtual microphone (48 kHz stereo) into `/Library/Audio/Plug-Ins/HAL/ClearMic.driver`
- Reloads CoreAudio (no reboot needed) and starts ClearMic in your **top menu bar**

*(It never hijacks your speakers or music output.)*

---

### 3. Allow Mic Access & Pick `ClearMic` in Discord
1. Click the **ClearMic icon** in your top menu bar to open the Liquid Glass popover *(click anywhere outside or press `Esc` to hide it)*.
2. Click **Allow** when macOS asks for **Microphone** permission. *(If missed, enable it under **System Settings → Privacy & Security → Microphone**.)*
3. Confirm your **real microphone** is selected (never `ClearMic`).
4. Leave **Voice Cleanup** ON with **Balanced** *(full-band, transparent studio clarity out of the box — zero tweaking needed!)* and **`Studio · DFNet3`** *(default)*:
   - **`Studio · DFNet3` *(default)*:** Full-band 48 kHz complex-phase clarity with automatic clean-speech lossless bypass (`25 dB+` SNR). Best sound quality and defeats mechanical keyboards, background voices, and TV clutter.
   - **`Fast · RNNoise`:** ~20 ms latency, `<2%` CPU — lightweight option for steady preamp hiss & fans.
   - **Headphone Self-Monitoring tip:** Keep **`Raw (Low Latency)`** selected while talking for zero acoustic sidetone delay; switch to **`Processed`** briefly when checking how you sound to Discord.
   - **Pro Tip for Noisy Headsets:** Stay silent for 2 seconds and click **`Calibrate Noise (2s)`** right below the presets to lock an exact fingerprint of your mic's hiss. Even without clicking it, ClearMic automatically learns and adapts to your room noise continuously!
5. Open **Discord → Settings → Voice & Video**:
   - Set **Input Device** to **`ClearMic`**.
   - Turn **OFF** Discord's built-in **Krisp / Noise Suppression**, **Echo Cancellation**, and **Automatic Gain Control**.

*(Tip: You can toggle **Launch at Login** inside **Fine-Tune** so ClearMic starts automatically in the menu bar.)*

---

### If macOS Asks to Approve ClearMic Again
On newer macOS versions, if opening `/Applications/ClearMic.app` prompts a second warning, either click **Open Anyway** once more in **System Settings → Privacy & Security**, or run this once in Terminal:
```bash
xattr -cr /Applications/ClearMic.app
```

---

### Uninstalling ClearMic
Double-click **`Uninstall ClearMic.command`** (included alongside the `.pkg`), enter your Mac password once, and it removes both the app and the `ClearMic` virtual mic driver cleanly.

Or manually in Terminal:
```bash
sudo rm -rf /Applications/ClearMic.app /Library/Audio/Plug-Ins/HAL/ClearMic.driver
sudo launchctl kickstart -kp system/com.apple.audio.coreaudiod
```
