#!/bin/sh
set -u

echo "====================================="
echo "       ClearMic Uninstaller"
echo "====================================="
echo ""
echo "This will remove:"
echo "  - /Applications/ClearMic.app"
echo "  - /Library/Audio/Plug-Ins/HAL/ClearMic.driver"
echo "  - ClearMic LaunchAgent (Launch at Login)"
echo ""

# Quit running app and clean up Launch at Login agents.
pkill -x ClearMic >/dev/null 2>&1 || true
rm -f "$HOME"/Library/LaunchAgents/*clearmic*.plist >/dev/null 2>&1 || true
rm -f "$HOME"/Library/LaunchAgents/*ClearMic*.plist >/dev/null 2>&1 || true

echo "Enter your Mac password to remove the app and virtual microphone driver:"
sudo rm -rf "/Applications/ClearMic.app" "/Library/Audio/Plug-Ins/HAL/ClearMic.driver"
sudo launchctl kickstart -kp system/com.apple.audio.coreaudiod >/dev/null 2>&1 \
    || sudo killall coreaudiod >/dev/null 2>&1 \
    || true

echo ""
echo "Done! ClearMic and its virtual microphone have been removed."
echo "Remember to switch your Discord Input Device back to your normal mic."
echo ""
