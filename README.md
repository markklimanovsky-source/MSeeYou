# MSeeYou

Superpowers for your Discord video calls. Discord itself isn't modified.

Make a character's gesture, disappear the way they would, and leave the call:

| Character | Gesture | What happens |
|---|---|---|
| **Thanos** | Snap your fingers | You turn to dust |
| **Loki** | Hold up an open hand, then turn it around | Green light passes through you. You were only an illusion |

One character is active at a time. Press **6** in MSeeYou's window to switch.

    webcam -> MSeeYou -> OBS Virtual Camera -> Discord

Made for Windows 10 and 11. A fan project, not connected to or endorsed by Marvel, Discord or OBS.

## What you need

| | Needed? | Where | What it's for |
|---|---|---|---|
| Windows 10 or 11, a webcam and the Discord desktop app | Yes | | |
| OBS Studio | **Yes** | [obsproject.com](https://obsproject.com) | Its virtual camera carries the picture to Discord. You never have to open OBS |
| MSeeYou.exe | **Yes** | **Releases** on this page | The effect. You don't need Python |
| VB-CABLE | Optional | [vb-audio.com/Cable](https://vb-audio.com/Cable/) | Lets the others hear the sounds |

Without VB-CABLE, the others still see you disappear and hear your voice break up. Only you hear the
sounds. It's the fiddliest part, so it's the [last step](#4-optional-let-the-others-hear-the-sounds).

## Set up once

### 1. Install

1. Install OBS Studio with its normal settings. You can close it afterwards.
2. Download `MSeeYou.exe` and put it in a folder where it can stay.
3. Open it. It takes a few seconds. Windows may say the publisher is unknown, because it isn't signed.

### 2. Change these in Discord

Open User Settings (the gear beside your name).

| Where | Setting | Set it to |
|---|---|---|
| Voice & Video | Camera | **OBS Virtual Camera** |
| Keybinds | Add a keybind with the action **Disconnect from Voice Channel** | **Ctrl+Shift+Alt+L** |

Without the keybind, you disappear but stay in the call.

Discord sometimes moves or renames settings, so the names may differ a little.

### 3. Set up MSeeYou

Click its window first, so that it gets your key presses.

1. Press **3** and step out of the picture until it says the background is saved. Leave your chair
   where it normally is. Do it again if the camera moves or the light changes a lot.
2. Press **6** to choose a character, then **1** for practice mode, and try the gesture a few times. Press **1** again to stop.
3. Press **4** so that "start with Discord" says ON.
4. Press **7** to find MSeeYou in the Start menu like any other app.
5. Join an empty voice channel, turn your video on and make the gesture. You should disappear and leave.

### 4. Optional: let the others hear the sounds

Skip this if you don't mind being the only one who hears the sounds.

Without VB-CABLE, only you hear the sounds. With it, Windows passes your microphone into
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

## Use it

With "start with Discord" on, there's nothing to open. MSeeYou starts and stops with Discord and
never shows a window by itself. Turn your video on, make the gesture, and you're gone.

To see its window, open MSeeYou again, for example from the Start menu. Closing the window only hides it again.

Your webcam and microphone stay off until Discord shows your video, and gestures only count during
that time. To have a call without them, pick your normal webcam in Discord.

| Key | What it does |
|---|---|
| 1 | Practice mode on or off. Uses the webcam without Discord, so you can play with it. If Discord video is on, the gesture still leaves the call |
| 2 | Play the effect without snapping. Never leaves the call, but the call can see and hear it |
| 3 | Save the empty background |
| Space | With this window in front, stop the effect and come back. During a real snap, you stay in the call |
| 4 | Start with Discord, on or off |
| 5 | Play the sounds only into the call, to test VB-CABLE with Discord's mic test |
| 6 | Switch character. Your choice is remembered |
| 7 | Add MSeeYou to the Start menu, or take it out |
| Esc | Hide the window. If "start with Discord" is off, quit |
| 0 | Turn off until Discord is restarted. Only when it was started with Discord |

Don't run OBS's own virtual camera at the same time. Only one program can use it.

If leaving fails, you hear a Windows warning sound: you're still in the call and your microphone is
back on. Check the keybind in Discord. It also happens when a program that runs as administrator is in
front, because Windows doesn't let MSeeYou press keys there.

## If something doesn't work

| Problem | Try this |
|---|---|
| It says it needs OBS Studio's virtual camera | Install OBS Studio, then open MSeeYou again |
| It can't start the virtual camera | Stop the virtual camera in OBS, and close any other copy of MSeeYou |
| No picture from the webcam | Close other programs that use the webcam, and choose OBS Virtual Camera in Discord |
| It uses the wrong webcam | Put part of the right one's name after `camera` in [the settings](#settings) |
| You disappear but stay in the call | Check the Disconnect from Voice Channel keybind in Discord |
| A smudge stays behind | Press **3** to save the background again |
| The gesture is missed | See the next section. Check with **6** that you have the right character |
| The others can't hear the sounds | You need VB-CABLE, which is [step 4](#4-optional-let-the-others-hear-the-sounds). If you have it, press **5** during Discord's mic test |

## Getting your gesture to register

**Loki**

- Hold your open hand up, fingers pointing up and palm to the camera. Keep it still for half a second.
- Then turn it around quickly, so that the back faces the camera. Keep your fingers open.
- Waving, or turning your hand slowly, doesn't count.

**Thanos**

- Keep your hand in view and snap so that it can be heard. The click has to match the movement.
- While you're typing or talking, the app also needs to see your thumb and middle finger touch
  first. That works best with your palm facing the camera.

## Sound

- The character's sound starts the moment your gesture is recognised. Thanos' dust follows after
  `pause_seconds`.
- To use your own sound, save it in `C:\Users\<you>\.mseeyou` as `snap.mp3` for Thanos or `loki.mp3`
  for Loki. WAV and M4A work too. The first 6 seconds are used. Restart Discord afterwards.
- Your voice breaks up and dies away in the call. Windows has one level per microphone, so this
  turns it down for every program for a few seconds, then puts it back. If MSeeYou is cut off in
  the middle, the level is put back the next time it starts.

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
- `characters.py`: the characters. Add new ones here
- `snap.py`, `flip.py`: recognise a snap by sight and sound, and a hand turning around by sight
- `effect.py`: the background, and the ways to disappear
- `sound.py`, `voice.py`: the sounds, and your voice breaking up
- `sounds`: sounds from other people, with [credits](sounds/CREDITS.md)
- `winbits.py`: camera list, hotkey, and noticing when Discord is showing your video
- `tests.py`: checks that need no webcam or Discord

## Running from the code

Install [Python 3.11](https://www.python.org/downloads/windows/) (64-bit) and open `MSeeYou.bat`. The
first time, it downloads what it needs. Settings and `snap.mp3` are then read from this folder.
`build.bat` makes `dist\MSeeYou.exe`. If that copy is open, use `build.bat --distpath dist\new`.

To start over with a clean setup, delete the `.venv` folder and open `MSeeYou.bat` again.

To remove MSeeYou, press **4** and **7** so that both say off, close it, and delete `MSeeYou.exe` and
`C:\Users\<you>\.mseeyou`.

Turning on "start with Discord" adds MSeeYou to Windows' sign-in programs. It's listed in Task
Manager under Startup apps, where it may be called Python.

MSeeYou also creates `%APPDATA%\obs-virtualcam.txt` if it's missing. It's OBS's own note of its
virtual camera's size. Without it, Discord can't open the camera unless MSeeYou is already running.

The two files in `models` are Google's MediaPipe hand and person models.
