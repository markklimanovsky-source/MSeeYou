# MSeeYou

Superpowers for your Discord video calls. Discord itself isn't modified.

**The snap:** snap your fingers, turn to dust, and leave the call. More characters can follow.

    webcam -> MSeeYou -> OBS Virtual Camera -> Discord

Made for Windows 10 and 11. A fan project, not connected to or endorsed by Marvel, Discord or OBS.

## Set up once

1. Install [OBS Studio](https://obsproject.com). MSeeYou uses its virtual camera. OBS stays closed.
2. Download `MSeeYou.exe` from this page's **Releases** and put it where it can stay.
3. Open it. It takes a few seconds. Windows may say the publisher is unknown, because it isn't signed.
4. In Discord, open User Settings > Voice & Video and set Camera to **OBS Virtual Camera**.
5. In User Settings > Keybinds, set **Disconnect from Voice Channel** to Ctrl+Shift+Alt+L.
6. In MSeeYou, press **3** and step out of the picture until it says the background is saved.
   Leave your chair where it normally is. Do it again if the camera moves or the light changes a lot.
7. Press **4** so that "start with Discord" says ON.

## Use it

With "start with Discord" on, there's nothing to open. MSeeYou starts and stops with Discord and
never shows a window by itself. Turn your video on, snap, and you're gone.

To see its window, open `MSeeYou.exe` again. Closing the window only hides it again.

Your webcam and microphone stay off until Discord shows your video, and snaps only count during
that time. To have a call without snapping, pick your normal webcam in Discord.

| Key | What it does |
|---|---|
| 1 | Practice mode on or off. Uses the webcam without Discord, so you can play with it. If Discord video is on, a snap still leaves the call |
| 2 | Play the effect without snapping. Never leaves the call, but the call can see and hear it |
| 3 | Save the empty background |
| Space | With this window in front, stop the effect and come back. During a real snap, you stay in the call |
| 4 | Start with Discord, on or off |
| 5 | Play the snap and dust only into the call, to test VB-CABLE with Discord's mic test |
| Esc | Hide the window. If "start with Discord" is off, quit |
| 0 | Turn off until Discord is restarted. Only when it was started with Discord |

Don't run OBS's own virtual camera at the same time. Only one program can use it.

If leaving fails, you hear a Windows warning sound: you're still in the call and your microphone is
back on. Check the keybind in Discord. It also happens when a program that runs as administrator is in
front, because Windows doesn't let MSeeYou press keys there.

## Getting snaps to register

- Keep your hand in view and snap so that it can be heard. The click has to match the movement.
- While you're typing or talking, the app also needs to see your thumb and middle finger touch
  first. That works best with your palm facing the camera.

## Sound

- A snap plays the moment yours is recognised, then the dust starts after `pause_seconds`.
- To use your own snap sound, save it in `C:\Users\<you>\.mseeyou` as `snap.mp3`, `snap.wav` or `snap.m4a`. The
  first 6 seconds are used. Restart Discord afterwards.
- Your voice breaks up and dies away in the call. Windows has one level per microphone, so this
  turns it down for every program for a few seconds, then puts it back. If MSeeYou is cut off in
  the middle, the level is put back the next time it starts.

### Letting the call hear it

Without VB-CABLE, only you hear the snap and the dust. With it, Windows passes your microphone into
the cable, MSeeYou adds its sounds, and Discord listens to the other end. Your voice doesn't go
through MSeeYou, so the call still hears you when MSeeYou is closed.

1. Download [VB-CABLE](https://vb-audio.com/Cable/), extract it, run `VBCABLE_Setup_x64.exe` as
   administrator, then restart the PC.
2. In Windows' Sound settings, check that your output and input are still your speakers and your own
   microphone. Neither may be the cable.
3. Press Win+R and run `mmsys.cpl`. Under Recording, open your microphone's Properties. On the Listen
   tab, tick "Listen to this device" and choose "CABLE Input" for playback.
4. In Discord's Voice & Video settings, choose "CABLE Output" as the input device.
5. Start Discord's mic test and speak. You should hear yourself, even with MSeeYou off.
6. With the mic test still on, stay quiet and press 5 in MSeeYou's window. That plays the sounds only
   into the call, so if you hear them, so will the others. If you don't, turn off Noise Suppression in
   Discord. If that isn't enough, try Echo Cancellation too, but without headphones the others may
   then hear themselves.

To undo it, choose your own microphone in Discord again and untick "Listen to this device". The same
setup program removes the cable.

## Settings

Edit `C:\Users\<you>\.mseeyou\config.toml` for the hotkey, camera, timing, sounds, and whether a snap must also be heard. Restart
Discord afterwards.

## Privacy

Everything runs on this PC, and no video or sound is recorded. The background picture and a small
log are kept in `C:\Users\<you>\.mseeyou`.

## Files

- `main.py`: starts the app or the background part
- `app.py`: the app
- `background.py`: waits for Discord, then runs the app without a window
- `snap.py`: recognises a snap by sight and sound
- `effect.py`: the dust and the background
- `sound.py`, `voice.py`: the snap and dust sounds, and your voice breaking up
- `winbits.py`: camera list, hotkey, and noticing when Discord is showing your video
- `tests.py`: checks that need no webcam or Discord

## Running from the code

Install [Python 3.11](https://www.python.org/downloads/windows/) (64-bit) and open `MSeeYou.bat`. The
first time, it downloads what it needs. Settings and `snap.mp3` are then read from this folder.
`build.bat` makes `dist\MSeeYou.exe`.

To start over with a clean setup, delete the `.venv` folder and open `MSeeYou.bat` again.

Turning on "start with Discord" adds MSeeYou to Windows' sign-in programs. It's listed in Task
Manager under Startup apps, where it may be called Python.

MSeeYou also creates `%APPDATA%\obs-virtualcam.txt` if it's missing. It's OBS's own note of its
virtual camera's size. Without it, Discord can't open the camera unless MSeeYou is already running.

The two files in `models` are Google's MediaPipe hand and person models.
