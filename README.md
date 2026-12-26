# MSeeYou

Superpowers for your video calls in Discord and Zoom. Neither of them is modified.

Make a character's gesture, disappear the way they would, and leave the call:

| Character | Gesture | What happens |
|---|---|---|
| **Thanos** | Snap your fingers | You turn to dust |
| **Loki** | Hold up an open hand, then turn it around | Green light passes through you. You were only an illusion |
| **Thor** | Hold up an open hand, then make a fist, as if you catch your hammer | The Bifrost slams down and takes you |
| **Cyclops** | Hold two fingers beside your eye | A red beam bursts out of your eyes, then swings up into the camera and blinds it |
| **Ant-Man** | Hold your thumb and index finger apart, as if to show how small something is, then pinch | You shrink out of the picture and leave a trail of outlines behind |
| **Human Torch** | Hold up a fist, then burst it open | Flame on! Fire spreads from that hand over your whole body, then goes out, and nobody's there |
| **Mr. Fantastic** | Pinch with both hands, then pull them apart, as if you stretch a rubber band | You stretch all the way across the picture, let go, and snap out of it |
| **Invisible Woman** | Hold both open palms up to the camera, like her force field | You turn to glass that bends the room behind you. A faint blue outline stays for a moment, then fades |
| **The Thing** | Punch your fist into your open palm | Orange rock spreads over you from your hands. Then it cracks, and all of it comes crashing down |
| **Spider-Man** | Make his web sign: index and little finger up, and the two between them folded onto your palm | A web shoots at the camera and sticks to it. When it falls off, nobody's there |
| **Hulk** | Tear your shirt open, then slam both fists down | Your eyes light up, green creeps over your skin, and the camera comes closer. You stay like that until you slam your fists down. Then cracks race across the whole camera at once, it falls to pieces, and nobody's behind them |
| **Black Panther** | Cross your arms on your chest, with both fists up | Purple light rushes into your arms, faster and faster. Then a shock wave bursts out, carries you off, and leaves an empty room |
| **Vision** | Hold a fingertip to the middle of your forehead | An Infinity Stone lights up there and shines from behind your finger. Its yellow beam bursts out, swings up into the camera and covers it. When it's gone, so are you |
| **Captain America** | Salute, with a flat hand at your eyebrow | A shield flies in from the side and past behind you. Then it comes back, slows down as it spins past the camera and flies on. Nobody's there behind it |
| **Doctor Strange** | Hold up two fingers, as if you wear his sling ring, and draw a circle with two fingers of your other hand | A ring of orange sparks opens where you drew it and grows until it's behind you. You leave through it, to one of ten real places or into your own picture, and it closes |
| **Doctor Strange**, his other spell | Hold up an open hand, then twist it, as if you turn a doorknob | A green glyph spins with your hand and grows over the whole picture. The Time Stone turns back time to before you came in, slower and slower, like a clock that's about to stop. You film that once with **Record yourself coming in** |
| **Deadpool** | Make a heart with both hands | Two quick cuts go right through the picture, but nothing happens. A second later it falls apart like a cut-up photo, and nobody's behind it |
| **Wolverine** | Hold up a fist, then swipe it in front of the camera | You hear his claws, and three slashes tear through the picture, the way your fist went. Its strips fly apart at once, and only the empty room is left |
| **Gambit** | Hold up two fingers close together, as if there's a card between them, then throw it at the camera | A playing card appears at your fingertips and gets charged with pink light. You throw it, it spins through the air into the camera and explodes, and when the light fades, nobody's there |
| **Groot** | Hold up a fist, then open it slowly, like a bud | A little flower grows out of your hand while you open it. Then branches grow in from all sides and weave a nest around you, with little glowing seeds in it. They pull back, and your chair is empty |

One character is active at a time. Choose it in MSeeYou's window.

    webcam -> MSeeYou -> OBS Virtual Camera -> Discord or Zoom

Made for Windows 10 and 11. A fan project, not connected to or endorsed by Marvel, Discord, Zoom or OBS.

## What you need

| | Needed? | Where | What it's for |
|---|---|---|---|
| Windows 10 or 11, a webcam, and the desktop app of Discord or Zoom | Yes | | |
| OBS Studio | **Yes** | [obsproject.com](https://obsproject.com) | Its virtual camera carries the picture into the call. You never have to open OBS |
| MSeeYou.exe | **Yes** | **Releases** on this page | The effect. You don't need Python |
| VB-CABLE | Optional | [vb-audio.com/Cable](https://vb-audio.com/Cable/) | Lets the others hear the sounds |

Without VB-CABLE, the others still see you disappear and hear your voice break up. Only you hear the
sounds. It's the fiddliest part, so it's the [last step](#4-optional-let-the-others-hear-the-sounds).

## Set up once

### 1. Install

1. Install OBS Studio with its normal settings. You can close it afterwards.
2. Download `MSeeYou.exe` and put it in a folder where it can stay.
3. Open it. It takes a few seconds. Windows may say the publisher is unknown, because it isn't signed.

### 2. Change these in Discord, in Zoom, or in both

**Discord:** open User Settings (the gear beside your name).

| Where | Setting | Set it to |
|---|---|---|
| Voice & Video | Camera | **OBS Virtual Camera** |
| Keybinds | Add a keybind with the action **Disconnect from Voice Channel** | **Ctrl+Shift+Alt+L** |

Without the keybind, you disappear but stay in the call.

**Zoom:** open Settings (the gear at the bottom left). This needs the Zoom app, not Zoom in a browser.

| Where | Setting | Set it to |
|---|---|---|
| Video & effects | Camera | **OBS Virtual Camera** |
| Video & effects | Backgrounds | **None**. The others, also Blur, cut pieces out of the effects |
| Meetings & webinars, at the bottom | Ask me to confirm when leaving | **Off** |

If you leave that question on, you still have to click Leave yourself after you've disappeared. A host is always asked,
because a host can also end the meeting for everyone. MSeeYou never answers that for you.

Both programs sometimes move or rename settings, so the names may differ a little.

### 3. Set up MSeeYou

1. Press **Save background** and step out of the picture until it says the background is saved. Leave
   your chair where it normally is. Do it again if the camera moves or the light changes a lot.
2. Choose a character, press **Practice**, and try the gesture a few times. Press it again to stop.
3. Open **Settings** and turn on **Start by itself**. Turn on **In the Start menu** too, to find
   MSeeYou like any other app.
4. Join an empty voice channel in Discord, or Zoom's [test meeting](https://zoom.us/test). Turn your video on and make
   the gesture. You should disappear and leave.

### 4. Optional: let the others hear the sounds

Skip this if you don't mind being the only one who hears the sounds.

Without VB-CABLE, only you hear the sounds. With it, Windows passes your microphone into
the cable, MSeeYou adds its sounds, and the call listens to the other end. Your voice doesn't go
through MSeeYou, so the call still hears you when MSeeYou is closed.

1. Download [VB-CABLE](https://vb-audio.com/Cable/), extract it, run `VBCABLE_Setup_x64.exe` as
   administrator, then restart the PC.
2. In Windows' Sound settings, check that your output and input are still your speakers and your own
   microphone. Neither may be the cable.
3. Press Win+R and run `mmsys.cpl`. Under Recording, open your microphone's Properties. On the Listen
   tab, tick "Listen to this device" and choose "CABLE Input" for playback.
4. Choose "CABLE Output" as the input device in Discord's Voice & Video settings, or as the microphone in Zoom's
   Audio settings.
5. Start the mic test there and speak. You should hear yourself, even with MSeeYou off.
6. With the mic test still on, stay quiet and press **Test** next to **Sound in the call** in
   MSeeYou's Settings. That plays the sounds only
   into the call, so if you hear them, so will the others. If you don't, turn off Noise Suppression in
   Discord. If that isn't enough, try Echo Cancellation too, but without headphones the others may
   then hear themselves. In Zoom, set Background noise suppression to Low, and if that isn't enough, choose
   Original sound for musicians.

To undo it, choose your own microphone there again and untick "Listen to this device". The same
setup program removes the cable.

## Use it

With **Start by itself** on, there's nothing to open. MSeeYou starts and stops with Discord and Zoom and
never shows a window by itself. Turn your video on, make the gesture, and you're gone.

While it runs, MSeeYou has an icon by the clock, usually behind the **^** arrow. Click it to see the
window, or right-click it to turn gestures off or quit. **Ctrl+Shift+Alt+M** and the Start menu show the
window too. **Hide** or Esc hides it again. **Quit** and the red X close MSeeYou, and with **Start by
itself** on it opens again the next time you open Discord or Zoom.

Your webcam and microphone stay off until Discord or Zoom shows your video, and gestures only count during
that time. You only leave the call that shows your video, so you can stay in a Discord call without video while you
leave a Zoom meeting. To have a call without gestures, pick your normal webcam there.

| In the window | What it does |
|---|---|
| Change character | Shows the characters, twelve at a time. Scroll down for the others. Your choice is remembered |
| Practice | Uses the webcam without a call, so you can play with it. If your video is on in a call, the gesture still leaves it |
| Try the effect | Plays it without the gesture. Never leaves the call, but the call can see and hear it |
| Record yourself coming in | Only for Doctor Strange: films you for his other spell. The window says what to do |
| Choose the portal's picture | Only for Doctor Strange: pick any picture on your PC, and the portal always leads there. **Remove it** brings the ten places back |
| Stop, or Space | Stops the effect and brings you back. If you were leaving, you stay in the call |
| Hide, or Esc | MSeeYou keeps running without its window until Discord and Zoom are closed |
| Quit, or the red X | Closes MSeeYou. With Start by itself on, it opens again the next time you open Discord or Zoom |

| In Settings | What it does |
|---|---|
| Enabled | When it's off, gestures do nothing and the others just see your webcam. It stays off until you turn it on again |
| Empty background | Saves it again |
| Start by itself | Runs without a window whenever Discord or Zoom is open |
| Key to show MSeeYou | Click it and press the keys you want: an F-key, or a letter or number with at least two of Ctrl, Shift and Alt. Backspace removes it, and Esc cancels |
| In the Start menu | Adds MSeeYou there, or takes it out |
| Sound in the call | Plays the sounds only into the call, to test VB-CABLE with the mic test in Discord or Zoom |

Don't run OBS's own virtual camera at the same time. Only one program can use it.

If leaving fails, you hear a Windows warning sound: you're still in the call and your microphone is
back on. In Discord, check the keybind. It also happens when a program that runs as administrator is in
front, because Windows doesn't let MSeeYou press keys there. In Zoom, see whether it asks you something.

## Updating

Download the new `MSeeYou.exe`, put it where it can stay, and open it. From version 0.6.0 on, it closes the
version that's open and takes its place, also in the Start menu and when it starts by itself. Your settings and the
saved background stay. Then you can delete the old file. The window shows which version you have, at the bottom
right.

Versions up to 0.5.0 can't do that. To change to one of those, turn off **Start by itself** in Settings,
press **Quit**, open the other `MSeeYou.exe` and turn **Start with Discord** back on.

## If something doesn't work

| Problem | Try this |
|---|---|
| It says it needs OBS Studio's virtual camera | Install OBS Studio, then open MSeeYou again |
| Discord or Zoom doesn't list OBS Virtual Camera | Quit it completely and open it again. If OBS has no **Start Virtual Camera** button either, install OBS again with the installer from [obsproject.com](https://obsproject.com) |
| Discord only shows a loading circle instead of you | Check that MSeeYou is open. If it is, turn off **Hardware Acceleration** in Discord's Advanced settings and let Discord restart. If you never see that circle, leave it on |
| It can't start the virtual camera | Stop the virtual camera in OBS, and close any other copy of MSeeYou |
| No picture from the webcam | Close other programs that use the webcam, and choose OBS Virtual Camera in Discord and Zoom |
| It uses the wrong webcam | Put part of the right one's name after `camera` in [the settings](#settings) |
| You disappear but stay in the call | In Discord, check the Disconnect from Voice Channel keybind. In Zoom, turn off **Ask me to confirm when leaving** |
| Parts of the effect are missing in Zoom | Choose **None** under Backgrounds in Zoom's Video & effects settings |
| Zoom shows a reaction when you hold up your hand | Turn off **Use hand gestures to activate reactions** in Zoom's settings |
| A smudge stays behind | Save the background again in Settings |
| The gesture is missed | See the next section, and check that the right character is chosen |
| The keys don't show the window | MSeeYou only runs while Discord or Zoom is open. If it does run, choose other keys in Settings |
| The others can't hear the sounds | You need VB-CABLE, which is [step 4](#4-optional-let-the-others-hear-the-sounds). If you have it, use **Test** in Settings during the mic test in Discord or Zoom |

## Getting your gesture to register

**Loki**

- Hold your open hand up, fingers pointing up and palm to the camera. Keep it still for a moment.
- Then turn it around quickly, so that the back faces the camera. Keep your fingers open.
- Waving, or turning your hand slowly, doesn't count.

**Thor**

- Hold your open hand up in the same way, for half a second.
- Then close it into a fist and keep it closed for a moment. Keep your hand in the same place.
- Waving with your fingers, or just raising a fist, doesn't count.

**Cyclops**

- Put your index and middle finger against the side of your head, beside your eye, and bend the other
  two. Hold them there for half a second.
- Your eyes and those fingers must be in the picture. The beam leans to where you look.
- Resting your head on your whole hand, a fist or both hands doesn't count.

**Ant-Man**

- Hold your thumb and index finger apart, with the index finger straight and the other three bent.
- Then pinch, and keep the tips together for a moment. Both must be in the picture.
- An OK sign, or only showing how small something is, doesn't count.

**Human Torch**

- Hold up a fist with your knuckles up, and keep it still for a moment.
- Then open your hand quickly, palm or back to the camera, and keep it open until you burn.
- Waving with your fingers, or opening your hand slowly, doesn't count.

**Mr. Fantastic**

- Pinch with both hands right beside each other, as if you hold a rubber band, and stay there for a moment.
- Then pull them apart sideways and keep pinching. You go to the side of the hand that moves furthest, and
  the other one holds on.
- Pulling slowly, or only a little as if you open a bag, doesn't count.

**Invisible Woman**

- Hold up both open hands, fingers up and palms to the camera, and keep them still for half a second.
- Both must be in the picture. To do it again, put your hands down first.
- One hand, the backs of your hands, or waving doesn't count.

**The Thing**

- Hold up a fist and an open hand, well apart. Both must be in the picture, also if you sit close.
- Then punch your fist into your palm, and leave it there for a moment. Keep that hand open.
- Clapping, folding your hands, or putting your fist in your palm slowly doesn't count.

**Spider-Man**

- Fold your middle and ring finger all the way onto your palm. Your thumb can be anywhere, and it doesn't matter
  which side of your hand faces the camera.
- Hold the sign still for almost half a second. To do it again, put your hand down first.

**Hulk**

- First pretend to tear your shirt open. Grab it in the middle of your chest with both fists, hold them there for a
  moment, and pull them quickly apart. Both must be in the picture, so if you sit close, grab it a little higher.
- You turn green, but you stay in the call. When you want to leave, raise both fists beside your head, and slam them
  down together, fast, as if onto a table. They may leave the picture.
- If you don't slam them down within 20 seconds, you calm down and look like yourself again.
- Pulling slowly, opening your hands on the way, one fist, or letting your arms sink doesn't count.
- When you only try him with the button, he slams by himself after two seconds.
- Your own face teaches it your skin's colour. So it works best when your face is in the picture, and with
  some light on it. Your eyes only light up if MSeeYou finds them, and not while they're closed.

**Black Panther**

- Cross your forearms in front of your chest, like an X, with a fist beside each shoulder. Hold still for half a second.
- Both fists must be in the picture. If you sit close to the camera, hold them up a little higher.
- To do it again, put your arms down first.
- Folding your arms, or crossing them with open hands, doesn't count.

**Vision**

- Touch the middle of your forehead, above your eyebrows, with one or two fingertips. Bend your other fingers.
- Your eyes should stay visible, so let your hand come from the side. Keep your finger still for a good half second.
- To do it again, take your hand away first.
- Scratching or wiping your forehead, resting your head on your hand or touching your temple doesn't count.

**Captain America**

- Put the fingertips of one flat hand to the outer end of your eyebrow and hold still for half a second. A hand right
  beside your head is fine too.
- Your elbow should be out to the side, and lower than your hand. The camera often misses a level arm.
- Keep your fingers straight. Your hand may bend at the knuckles. Your eyes and that whole hand must be in the picture.
- To do it again, take your hand down first.
- Resting your head on your hand, or a hand at your headphones or in your hair, doesn't count.

**Doctor Strange**

- Hold up one hand with only your index and middle finger, like a hand that wears his sling ring, and keep it still.
  With the same two fingers of your other hand, draw a circle beside it until the sparks fly. That's after one round,
  or a bit more.
- Make the circle about as large as your face. Which hand does what, and which way round you draw, doesn't matter.
- The ring opens right where you draw, so do it beside your head. Both hands have to be in the picture, and they
  shouldn't cover each other.
- Two fingers alone do nothing, and neither do circles with only one hand.
- To turn back time, hold up an open hand with your palm to the camera and your fingers a bit bent,
  as if there's a doorknob in it. Then twist it by a quarter turn, in either direction, slowly or fast. If you're fast,
  hold still for a moment first. Don't move it to the side while you do, and keep it in the picture.
- The glyph appears while you twist. If you stop halfway, it goes away again and nothing happens.
- His two spells don't get in each other's way. Just do the one you want.
- **Try the effect** shows one spell after the other.

**Deadpool**

- Bend your index fingers down to each other at the top, let your thumbs meet at the bottom, and hold still for half a
  second. Your other fingers can do what they like.
- Both hands must be in the picture. Show the camera your palms or the sides of your hands, not their backs.
- To do it again, take your hands apart first.
- A heart for a friend counts too, so choose another character before you make one.
- Folding your hands, or putting only your fingertips together, doesn't count.

**Wolverine**

- Hold up a fist beside your face for a moment. Then swipe it quickly to your other side, straight or diagonally.
  It may leave the picture.
- Both hands work, and both directions. The slashes go the same way.
- Keep your other hand still meanwhile, or out of the picture.
- Swiping with an open hand, slowly, or only up or down doesn't count, and neither does just lowering your fist. If it
  only goes out to its own side, it has to be really fast and far.

**Gambit**

- Hold up your index and middle finger with their tips together, and fold the others. Show the camera your palm or the
  back of your hand. After a moment there's a card at your fingertips, and it glows more and more.
- The card turns with your hand in every direction, so you can show its back too, or turn it upside down. That never
  counts as a throw.
- Then throw it at the camera, quickly, like a real card. Your hand should come closer to the camera, or at least your
  two fingers should point at it in the end.
- You can wait with it for as long as you like. If you lower your hand, open it or make a fist, the card goes away and
  nothing happens.
- There's no card if your fingers look like a V, or if you only hold up one.

**Groot**

- Hold up a fist for a moment. Then open it slowly, all fingers together, until your hand is wide open. One to three
  seconds are right. Show the camera your palm or the back of your hand. If you'd rather hold your palm up, tilt it
  towards the camera a bit.
- The flower shows you that it works: it grows as far as your hand is open, and wilts if you close it again. When it's
  in full bloom, hold still for a moment, and the branches come.
- If you open your hand quickly, keep it open: then the flower only comes a moment later.
- Opening one finger after the other doesn't count, or you'd leave while you count on your fingers. Opening both hands
  at once doesn't either.

**Thanos**

- Keep your hand in view and in one place, and snap so that it can be heard. The click has to match
  the movement.
- While you're typing or talking, the app also needs to see your thumb and middle finger touch
  first. That works best with your palm facing the camera.
- He does nothing while no microphone works, and MSeeYou's window tells you so. Windows can block it: check
  Settings > Privacy & security > Microphone > "Let desktop apps access your microphone". You can also set
  `microphone = false` in `config.toml`, but then you can leave by accident when you move your hands a lot.

## Sound

- The character's sound starts the moment your gesture is recognised. Thanos' dust follows after
  `pause_seconds`.
- To use your own sound, save it in `C:\Users\<you>\.mseeyou` as `snap.mp3` for Thanos, `loki.mp3`
  for Loki, `thor.mp3` for Thor, `cyclops.mp3` for Cyclops, `antman.mp3` for Ant-Man, `torch.mp3` for the Human
  Torch, `fantastic.mp3` for Mr. Fantastic, `invisible.mp3` for the Invisible Woman, `thing.mp3` for the
  Thing, `spiderman.mp3` for Spider-Man, `hulk.mp3` for the Hulk when he gets angry, `smash.mp3` for his slam,
  `panther.mp3` for Black Panther, `vision.mp3` for Vision, `captain.mp3` for Captain America, `strange.mp3` for Doctor
  Strange's ring, `rewind.mp3` for turning back time, `deadpool.mp3` for Deadpool, `wolverine.mp3` for
  Wolverine, `gambit.mp3` for Gambit or `groot.mp3` for Groot. WAV and M4A work too. The first 6 seconds are used. Then
  quit MSeeYou and open it again.
- Thor's, Cyclops' and Vision's beams start when their sound gets loud, and end when it stops being loud.
- Ant-Man starts to shrink when his sound gets loud, and is gone about half a second later.
- The Human Torch burns for as long as his sound is loud, between 1.7 and 3 seconds.
- Mr. Fantastic lets go when his sound is loudest, at most 1.5 seconds after he starts to stretch.
- The Invisible Woman is glass for as long as her sound is loud, between 1 and 2.5 seconds.
- The Thing breaks when his sound is loudest, between 0.6 and 2 seconds after the punch.
- Spider-Man's web is shot when his sound gets loud, at most 1.5 seconds after the sign.
- The Hulk has two sounds: one when you tear your shirt open, and one that starts with the slam. The camera falls to
  pieces when the second one is loudest, between 0.3 and 1 second after the slam.
- Black Panther's shock wave bursts out when his sound is loudest, between 0.8 and 2.5 seconds after you've
  crossed your arms.
- Captain America's shield hits the camera when his sound is loudest, between 0.8 and 2.5 seconds after the salute. It
  passes behind you after a third of that time, and it's gone a second after it hit the camera.
- Doctor Strange's ring has closed when his sound is loudest, between 1.8 and 5 seconds after you've drawn it.
- When he turns back time, everything gets slower and slower, and you're out of the picture at the last tick of the
  clock. In your own sound, MSeeYou looks for short noises like that. If there are too few, it takes 5.2 seconds.
- Deadpool's picture falls apart when his sound is loudest, between 1.2 and 3 seconds after the heart. The two cuts
  come after 0.4 and 0.7 seconds.
- Wolverine's slashes come right after the swipe. The strips fly apart when his sound is loudest, between 0.2 and 1
  second after it.
- Gambit's card hits the camera when his sound is loudest, between 0.3 and 2 seconds after the throw.
- Groot's nest is closed when his sound is loudest, between 1.2 and 3.2 seconds after the gesture. It opens again half a
  second later.
- Your voice breaks up and dies away in the call. Windows has one level per microphone, so this
  turns it down for every program for a few seconds, then puts it back. If MSeeYou is cut off in
  the middle, the level is put back the next time it starts.

## Settings

Edit `C:\Users\<you>\.mseeyou\config.toml` for the hotkey, camera, timing, sounds, and whether a snap must also be heard. Then quit
MSeeYou and open it again.

## Privacy

Everything runs on this PC. Nothing is recorded, except if you film yourself coming in for Doctor Strange. That film
(`entrance.zip`, without sound), a copy of your picture for his portal (`portal.jpg`), the background picture and a
small log are kept in `C:\Users\<you>\.mseeyou`, and MSeeYou never sends them anywhere. You can delete the film whenever
MSeeYou is closed.

## Files

- `main.py`: starts the app or the background part
- `app.py`: the app
- `background.py`: waits for Discord or Zoom, then runs the app without a window
- `characters.py`: the characters. Add new ones here
- `snap.py`, `hands.py`: recognise a snap by sight and sound, and all other gestures
- `effect.py`: the background, and the ways to disappear
- `entrance.py`: films how you come in, for Doctor Strange
- `place.py`: your own picture for his portal
- `sound.py`, `voice.py`: the sounds, and your voice breaking up
- `sounds`: sounds from other people, with [credits](sounds/CREDITS.md). Part of Doctor Strange's was made with
  [elevenlabs.io](https://elevenlabs.io)
- `pictures`: photos of the places behind Doctor Strange's ring, with [credits](pictures/CREDITS.md)
- `window.py`: the window
- `winbits.py`: camera list, hotkeys, Start menu, noticing who's showing your video, and leaving
- `version.py`: this version's number
- `tests.py`: checks that need no webcam and no call

## Running from the code

Install [Python 3.11](https://www.python.org/downloads/windows/) (64-bit) and open `MSeeYou.bat`. The
first time, it downloads what it needs. Settings and `snap.mp3` are then read from this folder.
`build.bat` makes `dist\MSeeYou.exe`. If that copy is open, use `build.bat --distpath dist\new`.

To publish a version, put its number in `version.py`, give its changes a heading in `CHANGELOG.md`, such as
`## 0.6.0`, and push the tag `v0.6.0`. GitHub then builds `MSeeYou.exe` and puts it under Releases.

To start over with a clean setup, delete the `.venv` folder and open `MSeeYou.bat` again.

To remove MSeeYou, turn off **Start by itself** and **In the Start menu**, choose **Quit**, and
delete `MSeeYou.exe` and `C:\Users\<you>\.mseeyou`.

**Start by itself** adds MSeeYou to Windows' sign-in programs. It's listed in Task
Manager under Startup apps, where it may be called Python.

MSeeYou also creates `%APPDATA%\obs-virtualcam.txt` if it's missing. It's OBS's own note of its
virtual camera's size. Without it, no call can open the camera unless MSeeYou is already running.

The files in `models` are Google's MediaPipe models for hands, people and faces.
