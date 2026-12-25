"""MSeeYou: make a gesture on a video call in Discord or Zoom, disappear like in the films, and leave the call.

Webcam -> this program -> OBS Virtual Camera -> Discord or Zoom. See README.md.
"""
import argparse
import csv
import ctypes
import logging
import logging.handlers
import os
import shutil
import subprocess
import sys
import threading
import time
import tomllib
import winsound
from collections import deque
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # else NumPy reserves over 600 MB

import cv2
import mediapipe as mp
import numpy as np
import pyvirtualcam
from mediapipe.tasks import python as tasks
from mediapipe.tasks.python import vision

import entrance
import place
import sound
import winbits
from characters import CHARACTERS, SECRET
from effect import Room
from hands import look_at, same_hand, with_hands
from snap import ClickDetector, measure
from version import VERSION
from voice import VoiceDust, put_back
from window import Window

HERE = Path(__file__).resolve().parent
DATA = Path.home() / ".mseeyou"  # not in this folder, which may be synced or shared
WIDTH, HEIGHT, FPS = 1280, 720, 30
DARK = 100  # a picture that's darker than this on average, from 0 to 255, makes it hard to find hands and faces
SHOW_KEY = "ctrl+shift+alt+m"  # until you choose another one
# Your settings and sounds: beside the code, or with the other data when it's a single .exe
YOURS = DATA if winbits.PACKED else HERE
log = logging.getLogger("mseeyou")


def fill(frame):
    """A webcam's picture as large as ours. If it has another shape, parts are cut off, because stretching
    it would make you look wide."""
    h, w = frame.shape[:2]
    high, wide = min(h, round(w * HEIGHT / WIDTH)), min(w, round(h * WIDTH / HEIGHT))
    top, left = (h - high) // 3, (w - wide) // 2  # there's more to spare below you than above your head
    return cv2.resize(frame[top:top + high, left:left + wide], (WIDTH, HEIGHT))


def brighter(frame):
    """A picture of a dark room as hands and faces are found in it most often: brighter, and half as large and
    blurred, because it's full of noise. Other pictures stay as they are."""
    bright = frame[::8, ::8].mean()
    if bright >= DARK:
        return frame
    half = cv2.GaussianBlur(cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), (0, 0), 2)
    power = np.log(DARK / 255) / np.log(max(bright, 4) / 255)
    return cv2.LUT(half, np.uint8(255 * (np.arange(256) / 255) ** power))


class Webcam(threading.Thread):
    """Reads the real camera in the background and keeps only the newest frame."""

    def __init__(self, wanted):
        super().__init__(daemon=True)
        self.wanted = wanted
        self.latest = (0, 0.0, None)  # number, time, picture
        self.error = None
        self.stopping = threading.Event()

    def run(self):
        capture = None
        try:
            names = winbits.list_cameras()
            real = [n for n in names if n != winbits.VCAM_NAME]
            match = [n for n in real if self.wanted.lower() in n.lower()]
            if not match:
                raise RuntimeError(f"No webcam matching '{self.wanted}'. Found: {real}" if real
                                   else "No webcam found")
            capture = cv2.VideoCapture(names.index(match[0]), cv2.CAP_DSHOW)
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
            capture.set(cv2.CAP_PROP_FPS, FPS)
            number, last_good = 0, time.perf_counter()
            while not self.stopping.is_set():
                ok, frame = capture.read()
                now = time.perf_counter()
                if ok:
                    if frame.shape[:2] != (HEIGHT, WIDTH):
                        frame = fill(frame)
                    number, last_good = number + 1, now
                    self.latest = (number, now, frame)
                elif now - last_good > 3:
                    raise RuntimeError(f"No picture from {match[0]}. Is another app, such as "
                                       "Discord or Zoom, using it directly?")
                else:
                    time.sleep(0.01)
        except Exception as problem:
            self.error = str(problem)
        finally:
            if capture is not None:
                capture.release()

    def stop(self):
        self.stopping.set()
        self.join(timeout=3)


class Microphone:
    """Listens for the click of a snap. Sound is measured and thrown away, never stored."""

    def __init__(self):
        self.clicks, self.stream = None, None

    def start(self):
        try:
            import sounddevice as sd
            device = sound.microphone()
            rate = int(sd.query_devices(device)["default_samplerate"])
            self.clicks = ClickDetector(rate)
            self.stream = sd.InputStream(
                device=device, samplerate=rate, channels=1, dtype="float32", blocksize=rate // 50,
                callback=lambda data, *_: self.clicks.feed(data[:, 0], time.perf_counter()))
            self.stream.start()
        except Exception as problem:
            log.warning("No microphone (%s). Snaps can't be heard", problem)
            self.stream = None

    def stop(self):
        if self.stream:
            self.stream.close()
        self.stream = None

    @property
    def heard(self):
        return list(self.clicks.clicks) if self.stream else []


class Eyes:
    """The MediaPipe models: where the person, the hands and the face are."""

    KEEP = 0.2  # seconds that a hand stays part of you when it's lost, because it can blur as it moves

    def __init__(self):
        self.hand_model = self.sure = self.touching = None
        self.look_for_hands()
        self.person_model = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=self._model("selfie_segmenter_landscape.tflite"),
            running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True))
        self.face_model = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=self._model("blaze_face_short_range.tflite"),
            running_mode=vision.RunningMode.VIDEO, min_detection_confidence=0.5))
        self.stamp = 0
        self.lately, self.look = [], 0.0  # (when it was last seen, hand), and when to look for them again

    @staticmethod
    def _model(name):
        # Loaded as bytes, because MediaPipe can fail on non-English folder names
        return tasks.BaseOptions(model_asset_buffer=(HERE / "models" / name).read_bytes())

    def look_for_hands(self, sure=0.5, touching=False):
        """From now on it has to be this sure that something is a hand, from 0 to 1. If yours will be `touching` each
        other, it takes a bit longer to tell them apart."""
        if (sure, touching) == (self.sure, self.touching):
            return
        if self.hand_model:
            self.hand_model.close()
        self.sure, self.touching = sure, touching
        self.hand_model = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=self._model("hand_landmarker.task"), running_mode=vision.RunningMode.VIDEO,
            num_hands=3 if touching else 2, min_hand_detection_confidence=sure, min_hand_presence_confidence=sure,
            # Despite its name, two hands count as the same one if they overlap by more than this. If that's a lot, one
            # hand is often found twice, so there has to be room for a third one
            min_tracking_confidence=0.7 if touching else min(0.4, sure)))

    def _image(self, frame):
        self.stamp = max(self.stamp + 1, int(time.perf_counter() * 1000))
        return mp.Image(image_format=mp.ImageFormat.SRGB,
                        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), self.stamp

    def you(self, frame, hands=None):
        """Where you are in the picture, from 0 to 1, with your hands filled in. Pass them if you've
        already looked for them."""
        person, now = self.person(frame), time.perf_counter()
        if hands is None and now >= self.look:
            hands = self.hands(frame)
        if hands is not None:  # that's what takes longest, above all on a slow computer
            self.look = now + max(0.05, 3 * (time.perf_counter() - now))
        seen = [(now, hand) for hand in (hands or {}).values()]
        lost = [(when, hand) for when, hand in self.lately if now - when < self.KEEP]
        for _, hand in seen:  # each of these is the one that was nearest to it
            if lost:
                lost.pop(np.argmin([np.linalg.norm(old[3][9] - hand[3][9]) for _, old in lost]))
        self.lately = seen + lost
        return with_hands(person, frame, [hand for _, hand in self.lately])

    def person(self, frame):
        """The same without the hands, which is quicker."""
        mask = self.person_model.segment_for_video(*self._image(frame)).confidence_masks[0]
        return np.array(mask.numpy_view(), np.float32).reshape(frame.shape[:2])

    def hands(self, frame):
        """{name: (21x3 landmarks in metres, wrist x and y as 0..1 of the picture, 21x2 pixels)}"""
        found = self.hand_model.detect_for_video(*self._image(brighter(frame)))
        result = {}
        for i, (label, world, flat) in enumerate(zip(
                found.handedness, found.hand_world_landmarks, found.hand_landmarks)):
            name = label[0].category_name
            name = name if name not in result else f"{name}{i}"
            points = np.array([(p.x, p.y) for p in flat], np.float32) * frame.shape[1::-1]
            if self.touching and (len(result) == 2 or any(same_hand(points, other[3]) for other in result.values())):
                continue
            result[name] = np.array([(p.x, p.y, p.z) for p in world], np.float32), flat[0].x, flat[0].y, points
        return result

    def face(self, frame):
        """Pixels of the right and left eye, nose, mouth, right and left ear of the nearest face."""
        found = self.face_model.detect_for_video(*self._image(brighter(frame))).detections
        if not found:
            return None
        nearest = max(found, key=lambda face: face.bounding_box.width)
        return np.array([(p.x, p.y) for p in nearest.keypoints], np.float32) * frame.shape[1::-1]


class MSeeYou:
    def __init__(self, config, args, output):
        self.config, self.args, self.output = config, args, output
        self.eyes = Eyes()
        self.watcher = winbits.CallWatcher()
        self.webcam, self.mic = None, Microphone()
        self.room = Room(WIDTH, HEIGHT)
        self.room_file = DATA / "background.png"
        # A saved background is checked first, in case the camera has moved since
        self.room_checked = not (self.room_file.exists() and self.room.load(self.room_file))
        self.looks = []
        self.mic_record = DATA / "microphone-level.json"
        put_back(self.mic_record)
        self.voice = None
        self.characters = {name: kind(config) for name, kind in {**CHARACTERS, **SECRET}.items()}
        self.all_sounds = {name: c.sounds(YOURS) if config["sound"] else {}
                           for name, c in self.characters.items()}
        self.film_file = DATA / "entrance.zip"
        self.load_film()
        self.place_file = DATA / "portal.jpg"
        yours = place.load(self.place_file)
        if yours is not None:
            self.lead_to(yours)
        self.choice_file = DATA / "character.txt"
        choice = self.choice_file.read_text().strip() if self.choice_file.exists() else ""
        self.choose(choice if choice in self.characters else next(iter(self.characters)))
        self.state, self.since = "idle", 0.0
        self.message, self.message_until = "", 0.0
        self.practice_until = 0.0
        self.frame_number = 0
        self.effect = None
        self.for_real = False
        self.presses = 0
        self.window = self.instance = self.listener = None
        self.trying = False
        self.done = False
        self.with_calls = args.background  # close when Discord and Zoom do
        self.seen_calls = False
        self.off_file = DATA / "disabled.txt"  # exists while gestures are turned off
        self.enabled = not self.off_file.exists()
        self.show_key_file = DATA / "show_key.txt"
        self.show_key = self.show_key_file.read_text().strip() if self.show_key_file.exists() \
            else SHOW_KEY
        self.automatic = winbits.starts_with_windows()
        self.in_start_menu = winbits.in_start_menu()
        self.capture_at, self.captured = None, []
        self.filming = self.shown = None  # you coming in, and the last picture that others saw
        self.choosing = False  # a picture for the portal
        self.asked = deque()  # by other threads, for the main one
        self.trace = None
        if args.trace:
            self.trace = csv.writer(open(args.trace, "w", newline=""))
            self.trace.writerow(["t", "hand", "gap", "palm", "x", "y", "side", "straight", "up", "gap",
                                 "click", "character", "event"])

    # -- helpers

    def say(self, text, seconds=5.0):
        log.info(text)
        self.message, self.message_until = text, time.perf_counter() + seconds

    @property
    def must_hear(self):
        """Whether a snap has to be heard too. It's the same when the microphone fails, or you could leave just by
        moving your hands."""
        return self.config["microphone"] and not self.args.no_mic

    def choose(self, name):
        """Switch to another character."""
        self.choice, self.character, self.sounds = name, self.characters[name], self.all_sounds[name]
        self.character.reset()
        self.eyes.look_for_hands(getattr(self.character, "sure", 0.5), getattr(self.character, "touching", False))

    def enter(self, state, now):
        log.info("%s -> %s", self.state, state)
        self.state, self.since = state, now

    def wake(self, now):
        winbits.full_speed(True)
        self.webcam = Webcam(self.config["camera"])
        self.webcam.start()
        listen = self.enabled and self.must_hear
        if self.sounds or listen:
            sound.refresh()  # you may have plugged in headphones since
        if listen:
            self.mic.start()
        self.character.reset()
        self.frame_number = 0
        self.enter("live", now)

    def sleep(self, now):
        self.webcam.stop()
        self.mic.stop()
        self.webcam = self.effect = self.capture_at = self.filming = None
        self.trying = False
        self.end_sounds()
        winbits.full_speed(False)
        self.enter("idle", now)

    def end_sounds(self):
        """Stop the sounds and give the microphone back."""
        if self.sounds:
            sound.stop()
        if self.voice:
            self.voice.restore()
        self.voice = None

    def come_back(self, now):
        """Return to the live picture."""
        self.end_sounds()
        self.character.reset()
        self.enter("live", now)

    # -- states

    def tick(self, now):
        """Returns the picture that the others see."""
        practice = now < self.practice_until or self.args.practice
        active = self.watcher.video_on or practice
        if self.state == "idle":
            if not active:
                return None
            self.wake(now)
        elif not active and self.capture_at is None and not self.filming:
            self.sleep(now)
            return None

        number, when, frame = self.webcam.latest
        if self.webcam.error:
            self.say(self.webcam.error, 10)
            self.sleep(now)
            self.practice_until = 0
            time.sleep(1)
            return None
        if frame is None:
            return None
        fresh, self.frame_number = number != self.frame_number, number

        if self.state == "live":
            return self.live(now, when, frame, fresh)
        if self.state == "leaving":
            return self.vanish(now, when, frame, fresh)
        return self.gone(now)

    def live(self, now, when, frame, fresh):
        if fresh:
            self.shown = frame
            if self.capture_at is not None:
                self.capture_room(now, frame)
            elif self.filming:
                self.film_you(now, frame)
            elif self.trying and self.frame_number > 20:
                self.begin(now, frame, test=True)
            else:
                self.watch(now, when, frame)
        return self.shown

    def watch(self, now, when, frame):
        """Wait for the gesture."""
        hands = self.eyes.hands(frame) if self.enabled else None
        if self.frame_number % 5 == 0:
            self.learn_room(frame, hands)
        self.check_camera(frame, hands)
        if not self.enabled:
            return
        heard = self.mic.heard
        more = self.eyes.face(frame) if hands and self.character.uses_face else None
        if getattr(self.character, "uses_frame", False):
            more = (frame, more) if self.character.uses_face else frame
        hand = self.character.look(when, hands, heard, self.must_hear, more)
        if self.trace:
            self.write_trace(when, hands, heard, "GO" if hand else "")
        if hasattr(self.character, "draw"):
            self.shown = self.character.draw(frame, when)
        if hand:
            self.begin(now, frame, hands, hand)
        elif getattr(self.character, "no_film", False):
            self.say("To turn back time, record yourself coming in first")

    def write_trace(self, when, hands, heard, event):
        for name, hand in (hands or {"-": None}).items():
            numbers = [0] * 8
            if hand:
                look = look_at(when, *hand)
                numbers = [*measure(hand[0]), look.x, look.y, look.side, look.straight, look.up,
                           look.gap]
            self.trace.writerow([f"{when:.3f}", name, *(f"{n:.3f}" for n in numbers),
                                 f"{heard[-1]:.3f}" if heard else "", self.choice, event])

    def learn_room(self, frame, hands):
        if not self.room.saved and self.frame_number > 10:  # skip the first, badly lit frames
            self.room.learn(frame, self.eyes.you(frame, hands))

    def check_camera(self, frame, hands):
        """Once each time that the app runs: is the camera still where it was when you saved the background, and when
        you filmed yourself? It takes the mean of ten pictures, because they're full of noise in the dark."""
        film = getattr(self.character, "film", None)
        if self.frame_number <= 20 or self.room_checked and (not film or film.checked):
            return
        self.looks.append(frame)
        if len(self.looks) < 10:
            return
        total = np.zeros(frame.shape, np.float32)
        for look in self.looks:
            cv2.accumulate(look, total)
        now, person, self.looks = (total / 10).astype(np.uint8), self.eyes.you(frame, hands), []
        if not self.room_checked:
            self.room_checked = True
            if self.room.moved(now, person):
                self.say("The camera has been moved. Save the background again in Settings", 15)
        if film and not film.checked:
            film.checked, before = True, Room(WIDTH, HEIGHT)
            before.set([film.room])
            if before.moved(now, person):
                self.say("The camera has been moved. Record yourself coming in again", 15)

    def capture_room(self, now, frame):
        left = self.capture_at - now
        if left > 0:
            self.message, self.message_until = f"Step out of the picture: {left:.0f}", now + 1
            return
        self.captured.append(frame)
        if len(self.captured) < 30:
            return
        occupied = max(np.mean(self.eyes.person(f) > 0.5) for f in self.captured[::7])
        if occupied > 0.02:
            self.say("I could still see someone. Save the background again")
        else:
            self.room.set(self.captured)
            self.room_checked = True
            self.room.save(self.room_file)
            self.say("Background saved. You can come back")
        self.capture_at, self.captured = None, []

    def load_film(self, checked=False):
        """How you came in, for the characters that use it. A new film doesn't have to be `checked` any more."""
        for character in self.characters.values():
            if hasattr(character, "film"):
                film = entrance.load(self.film_file, WIDTH, HEIGHT, self.eyes.person)
                if film:
                    film.checked = checked
                character.filmed(film)

    def film_you(self, now, frame):
        """Film how you come in, until you sit still."""
        if self.frame_number <= 20:  # these are badly lit
            return
        self.filming.look(now, frame, self.eyes.person(frame))
        self.message, self.message_until = self.filming.text, now + 1
        if self.filming.beeps:  # you can't see the window from there
            winsound.MessageBeep(winsound.MB_ICONASTERISK)
        if self.filming.state == "over":
            self.end_filming(now)

    def end_filming(self, now):
        """Keep the film, if there is one."""
        filming, self.filming = self.filming, None
        self.practice_until = max(self.practice_before, now + 10)
        if filming.problem:
            self.say(filming.problem)
            return
        try:
            for character in self.characters.values():
                if getattr(character, "film", None):
                    character.film.close()  # or its file couldn't be replaced
            entrance.save(self.film_file, filming.pictures)
            self.load_film(checked=True)
            winsound.MessageBeep(winsound.MB_OK)
            self.say("Got it. Now twist your hand like a doorknob, and time turns back to before you came in", 12)
        except OSError as problem:
            log.warning("The film: %s", problem)
            self.say("Couldn't save the film. Try it again")
            self.load_film()

    def begin(self, now, frame, hands=None, name=None, test=False):
        """Start to disappear. `hands` are those in the picture, if you know them, and `name` is the one that
        made the gesture."""
        hand = hands.get(name) if hands else None
        self.you = person = self.eyes.you(frame, hands)
        columns = person.sum(axis=0)
        middle = float((columns * np.arange(WIDTH)).sum() / max(1e-6, columns.sum())) / WIDTH
        side = 1 if hand is None or hand[1] >= middle else -1
        self.presses, self.test = 0, test
        self.started = self.trying = False
        self.check_call()
        if test and hasattr(self.character, "another"):
            self.character.another()
        if self.sounds:
            self.play(self.sounds.get(getattr(self.character, "spell", None), self.sounds[side]))
        face = self.eyes.face(frame)
        self.effect = self.character.effect(self.room.render(frame, person), person, side, face)
        if hand is not None:
            both = hand, *(hands[other] for other in hands if other != name)
            self.effect.hands = [one[3].mean(axis=0) if len(one) > 3 else (one[1] * WIDTH, one[2] * HEIGHT)
                                 for one in both]
            self.effect.fingers = [one[3] for one in both if len(one) > 3]
        log.info("%s (%s, background %.0f%% known)", self.character.name,
                 "leaving the call afterwards" if self.for_real else "practice",
                 100 * self.room.coverage)
        self.enter("leaving", now)
        self.last_step = now + self.character.pause

    def check_call(self):
        """Whether you're on video, and leave the call in the end."""
        self.on_air = bool(self.watcher.video_on) and not self.test
        self.for_real = self.on_air and not self.args.no_disconnect

    def play(self, samples):
        sound.play(samples, self.config["sound_volume"], to_call=bool(self.watcher.video_on) or self.test)

    def goes_on(self, when, frame, hands):
        """Whether you make the second gesture now, for a character that has two."""
        if self.test:  # you've clicked a button, so your hand is on the mouse
            return self.effect.clock >= self.effect.SOON
        return self.enabled and hands is not None \
            and self.character.look(when, hands, self.mic.heard, self.must_hear, frame)

    def vanish(self, now, when, frame, fresh):
        if now < self.last_step:
            return frame
        if not self.started and not self.effect.waiting:
            self.started = True
            if self.on_air and self.config["voice_dust"]:
                self.voice = VoiceDust(self.watcher.video_on, self.character.seconds, self.mic_record)
                self.voice.start()
        dt, self.last_step = min(0.1, now - self.last_step), now
        person = None
        if self.effect.clock < self.effect.seconds:
            hands = None
            if fresh and (self.effect.needs_hands or self.effect.waiting):  # the webcam is often slower than this
                hands = self.eyes.hands(frame)
                self.effect.behind(hands)
            if self.effect.needs_person:
                if fresh:
                    self.you = self.eyes.you(frame, hands)
                    if self.effect.wants_hands:
                        self.effect.behind(dict(enumerate(hand for _, hand in self.eyes.lately)))
                person = self.you
            if self.effect.needs_face:
                self.effect.aim(self.eyes.face(frame))
            if self.effect.waiting and self.goes_on(when, frame, hands):
                self.check_call()  # you may have turned your video on or off since
                log.info("%s goes on (%s)", self.character.name,
                         "leaving the call afterwards" if self.for_real else "practice")
                self.effect.room = self.room.render(frame, person)  # the light may have changed too
                self.effect.go_on()
                if self.sounds:
                    self.play(self.sounds["then"])
        picture = self.effect.step(frame, person, dt)
        if self.effect.calm:
            self.come_back(now)
        elif self.effect.finished:
            self.enter("gone", now)
        return picture

    def gone(self, now):
        """The empty room. Stays up until the camera is off, so you never pop back in."""
        waited = now - self.since - self.config["empty_seconds"]
        if self.for_real:
            if not self.watcher.video_on:  # left the call; only gets here in practice mode
                self.come_back(now)
            elif self.presses < 3 and waited > 2 * self.presses:  # again if it was missed
                self.presses += 1
                self.leave()
            elif waited > 7 and now > self.message_until:
                self.end_sounds()  # still in the call, so you need your microphone
                winsound.MessageBeep(winsound.MB_ICONHAND)  # the window is usually hidden
                self.say("Still in the call? Discord's Disconnect keybind must be "
                         + winbits.spell(self.config["leave_hotkey"]) if "Discord" in self.watcher.video_on else
                         "Still in the meeting? Leave it in Zoom. You can turn off its question in Zoom's settings")
        elif waited > 0.2:
            self.come_back(now)
        return self.effect.room

    def leave(self):
        """Leave the calls that show your video. Other calls stay."""
        for call in self.watcher.video_on:
            log.info("Leaving %s (try %d)", call, self.presses)
            if call == "Zoom":
                winbits.leave_zoom()
            else:
                winbits.press_hotkey(self.config["leave_hotkey"])

    # -- what the window shows and does

    def status(self, now):
        if now < self.message_until:
            return self.message
        if self.state in ("leaving", "gone"):
            return self.character.farewell
        if not self.enabled:
            return "Gestures are off. The others just see your webcam"
        if not self.room.saved:
            return "Save your empty background first, or you'll leave a smudge behind"
        if self.state == "idle":
            return "Your webcam is off until you turn on your video in Discord or Zoom"
        if self.must_hear and not self.mic.stream and getattr(self.character, "hears", False):
            return f"No microphone works, so {self.character.name} can't hear you. Connect one, then turn your " \
                   "video off and on"
        gesture = self.character.gesture
        return f"{' and '.join(self.watcher.video_on)} video is on. {gesture} to leave" if self.watcher.video_on \
            else f"Practice, you won't leave. {gesture}"

    def pick(self, name):
        """Switch to another character and remember it."""
        if name != self.choice:
            self.stop_waiting()
        if self.state in ("idle", "live") and name != self.choice:
            if self.filming:
                self.filming, self.practice_until = None, self.practice_before
            self.choose(name)
            self.choice_file.write_text(name)
            log.info("Character: %s", self.character.name)

    def stop_waiting(self):
        """Show you as you are again, if you've only made the first of two gestures."""
        if self.state == "leaving" and self.effect.waiting:
            self.come_back(self.since)

    def toggle_enabled(self):
        """Turn gestures off or on. The webcam keeps working, because the others see it through here."""
        self.enabled = not self.enabled
        self.stop_waiting()
        if self.enabled:
            self.off_file.unlink(missing_ok=True)
            if self.state != "idle" and self.must_hear:
                self.mic.start()
        else:
            self.off_file.touch()
            self.mic.stop()
        self.character.reset()
        log.info("Gestures are %s", "on" if self.enabled else "off")

    def practice(self, now):
        self.practice_until = 0 if now < self.practice_until else float("inf")

    def try_effect(self, now):
        """Play the effect without leaving the call."""
        if not self.watcher.video_on:  # or the webcam could go off in the middle of it
            self.practice_until = max(self.practice_until, now + 20)
        if self.state == "idle":
            self.say("Starting the webcam...", 3)
        self.trying = self.state in ("idle", "live")

    def save_background(self, now):
        if self.state in ("idle", "live"):
            self.practice_until = max(self.practice_until, now + 15)
            self.capture_at, self.captured = now + 6, []

    def film_entrance(self, now):
        """Film how you come in, so that time can turn back to before that."""
        if self.state in ("idle", "live") and not self.filming:
            self.practice_before, self.practice_until = self.practice_until, float("inf")  # or the webcam goes off
            self.filming = entrance.Entrance(now)
            self.say("Starting the webcam...", 3)

    def choose_place(self):
        """Ask for your own picture for the portal. Another thread waits for you, or the call would see you freeze."""
        def ask(window):
            picture, problem = place.choose(window, self.place_file)
            self.asked.append(lambda: self.chosen_place(picture, problem))
        if not self.choosing:
            self.choosing = True
            threading.Thread(target=ask, args=(self.window.handle,), daemon=True).start()

    def chosen_place(self, picture, problem):
        self.choosing = False
        if picture is not None:
            self.lead_to(picture)
            self.say("The portal always leads there now. To see it, press Try the effect", 8)
        elif problem:
            self.say(problem, 8)

    def forget_place(self):
        """Without your picture, it leads somewhere else each time."""
        if not self.choosing:
            self.lead_to(None)
            self.place_file.unlink(missing_ok=True)
            self.say("The portal leads somewhere else each time again")

    def lead_to(self, picture):
        for character in self.characters.values():
            if hasattr(character, "own"):
                character.leads_to(picture)

    def stop(self, now):
        """Cancel the effect, and stay in the call if you were leaving. Or finish filming yourself."""
        if self.filming:
            self.filming.stop(now)
            self.end_filming(now)
        elif self.state in ("leaving", "gone"):
            self.say("Stopped" if not self.for_real or self.presses else "Stopped. You're staying", 2)
            self.come_back(now)

    def toggle_automatic(self):
        self.automatic = not self.automatic
        winbits.start_with_windows(self.automatic)
        if self.automatic:
            start_watcher()
        self.say("MSeeYou will run by itself whenever Discord or Zoom is open" if self.automatic
                 else "MSeeYou will only run when you open it")

    def toggle_start_menu(self):
        try:
            winbits.put_in_start_menu(not self.in_start_menu)
        except OSError as problem:
            log.warning("Start menu: %s", problem)
            self.say("Couldn't change the Start menu")
        self.in_start_menu = winbits.in_start_menu()

    def listen(self):
        """Wait for the key that shows the window. Returns what's wrong with the key, if anything."""
        self.stop_listening()
        if not self.show_key or self.instance is None:
            return ""
        problem = winbits.show_key_problem(self.show_key, self.config["leave_hotkey"])
        if not problem:
            self.listener = winbits.Listener(self.show_key, self.instance.ask_to_show)
            if not self.listener.works:
                self.listener = None
                problem = f"Another program already uses {winbits.spell(self.show_key)}"
        return problem

    def stop_listening(self):
        if self.listener:
            self.listener.stop()
        self.listener = None

    def set_show_key(self, keys):
        """Use this key combination from now on. Says why and returns False if that can't be."""
        before, self.show_key = self.show_key, keys
        problem = self.listen()
        if problem:
            self.show_key = before
            self.say(problem)
            return False
        self.show_key_file.write_text(keys)
        self.say(f"{winbits.spell(keys)} now shows MSeeYou" if keys else "No key shows MSeeYou now")
        return True

    def hide(self):
        """Keep running without a window, until Discord and Zoom are closed."""
        self.with_calls = True
        self.practice_until, self.filming = 0, None  # or the webcam would stay on
        self.window.hide()
        log.info("Hidden")

    def quit(self):
        log.info("Quit%s", ", until Discord or Zoom is opened again" if self.automatic else "")
        winbits.stay_off()
        self.done = True

    def test_call_sound(self):
        """Play only into the cable: if the mic test in Discord or Zoom plays it back, the call can hear it."""
        if not self.sounds:
            self.say("The sounds are turned off in config.toml")
            return
        if self.state == "idle":
            sound.refresh()
        if sound.cable() is None:
            self.say("VB-CABLE isn't installed, so only you hear the sounds")
            return
        sound.play(self.sounds[1], self.config["sound_volume"], to_call=True, to_you=False)
        self.say("Playing to the call only. The mic test in Discord or Zoom should play it back", 7)

    def run(self, instance):
        self.instance = instance
        icon = HERE / "icon.ico"
        self.window = Window(self, icon if icon.exists() else None)
        problem = self.listen()
        if problem:
            self.say(f"{problem}. Choose another key in Settings", 15)
        self.watcher.start()
        tray = winbits.Tray(icon if icon.exists() else None, instance.ask_to_show, lambda: [
            ("Open MSeeYou", False, instance.ask_to_show),
            ("Enabled", self.enabled, lambda: self.asked.append(self.toggle_enabled)),
            ("Quit", False, lambda: self.asked.append(self.quit))])
        blank = np.full((HEIGHT, WIDTH, 3), 24, np.uint8)
        ends = time.perf_counter() + self.args.seconds if self.args.seconds else float("inf")
        look, slow = 0.0, deque(maxlen=20000)
        if not self.args.background:
            self.window.open()
        try:
            while time.perf_counter() < ends and not self.done:
                now = time.perf_counter()
                picture = self.tick(now)
                self.output.send(blank if picture is None else picture)
                while self.asked:
                    self.asked.popleft()()
                if instance.asked_to_show():
                    self.window.open()
                    self.with_calls = self.args.background
                self.window.show(picture, now)
                if self.state != "idle":
                    slow.append(time.perf_counter() - now)
                elif not self.window.visible:
                    time.sleep(0.15)
                if self.with_calls and now > look:
                    look = now + 3
                    if winbits.open_for_calls():
                        self.seen_calls = True
                    elif self.seen_calls or self.args.background:
                        log.info("Discord and Zoom are closed")
                        break
                self.output.sleep_until_next_frame()
        finally:
            tray.stop()
            self.stop_listening()
            if self.webcam:
                self.sleep(time.perf_counter())
            if slow:
                log.info("Work per frame: typical %.1f ms, slowest 1%% %.1f ms (limit %.0f)",
                         1000 * np.median(slow), 1000 * np.percentile(slow, 99), 1000 / FPS)
            self.window.destroy()


def start_watcher():
    """Start the small program that waits for Discord and Zoom, unless it's running already. Another version's would
    keep starting that version, so this one takes its place."""
    if winbits.is_open(f"MSeeYouBackground {VERSION}" if winbits.PACKED else "MSeeYouBackground"):
        return
    if winbits.PACKED:
        winbits.end_helpers()
    subprocess.Popen(winbits.command("--watch"), env=winbits.fresh())


def load_config(standard, yours):
    """Your settings, with the standard ones for any that yours doesn't have yet."""
    return {**tomllib.loads(standard.read_text(encoding="utf-8")),
            **tomllib.loads(yours.read_text(encoding="utf-8"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice", action="store_true", help="webcam on even without a call")
    parser.add_argument("--background", action="store_true",
                        help="no window, and close with Discord and Zoom (background.py uses this)")
    parser.add_argument("--no-disconnect", action="store_true", help="never leave the call")
    parser.add_argument("--no-mic", action="store_true", help="don't listen for the click")
    parser.add_argument("--seconds", type=float, help="quit after this long")
    parser.add_argument("--trace", nargs="?", const=str(DATA / time.strftime("trace-%H%M%S.csv")), help="write hand measurements to this CSV, for tuning")
    args = parser.parse_args()

    newcomer = winbits.Instance(f"MSeeYou {VERSION}").first  # before the other one, in case you double-click twice
    instance, news = winbits.Instance("MSeeYou"), ""
    if not instance.first and newcomer and winbits.PACKED and not args.background:
        instance = winbits.take_over(instance)
        news = f"This is version {VERSION} now. The other one is closed, and you can delete its file"
    if not instance.first:
        if not args.background:
            instance.ask_to_show()
            if len(sys.argv) > 1:
                ctypes.windll.user32.MessageBoxW(
                    None, "MSeeYou is already running, so these options were ignored:\n"
                    f"{' '.join(sys.argv[1:])}\n\nYour gesture will leave the call if your video is on. "
                    "To use the options, quit it first.", "MSeeYou", 0x30)
        sys.exit(winbits.ALREADY_OPEN)

    DATA.mkdir(exist_ok=True)
    handlers = [logging.handlers.RotatingFileHandler(DATA / "mseeyou.log", maxBytes=500_000,
                                                     backupCount=1, encoding="utf-8")]
    if sys.stderr:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(message)s", datefmt="%d %b %H:%M:%S")
    try:
        if not (YOURS / "config.toml").exists():
            shutil.copyfile(HERE / "config.toml", YOURS / "config.toml")
        if not (args.practice or args.no_disconnect):  # in case the program was moved
            if winbits.starts_with_windows():
                winbits.start_with_windows(True)
                if not args.background:
                    start_watcher()
            try:
                if winbits.in_start_menu():
                    winbits.put_in_start_menu(True)
            except OSError as problem:
                log.warning("Start menu: %s", problem)
        config = load_config(HERE / "config.toml", YOURS / "config.toml")
        winbits.parse_hotkey(config["leave_hotkey"])
        winbits.fix_vcam_formats(WIDTH, HEIGHT, FPS)
        log.info("Started %s", " ".join([VERSION, *sys.argv[1:]]))
        if winbits.VCAM_NAME not in winbits.list_cameras():
            raise RuntimeError("MSeeYou needs OBS Studio's virtual camera. Install OBS Studio from "
                               "obsproject.com, then start MSeeYou again.")
        try:
            output = pyvirtualcam.Camera(WIDTH, HEIGHT, FPS, fmt=pyvirtualcam.PixelFormat.BGR,
                                         device=winbits.VCAM_NAME)
        except RuntimeError as problem:
            raise RuntimeError("Couldn't start the OBS Virtual Camera. Close MSeeYou if it's "
                               "already open, and stop the virtual camera in OBS.\n\n"
                               f"Details: {problem}") from problem
        with output:
            app = MSeeYou(config, args, output)
            if news:
                app.say(news, 15)
            app.run(instance)
    except Exception as problem:
        log.exception("Stopped by an error")
        if not args.background:
            ctypes.windll.user32.MessageBoxW(None, str(problem), "MSeeYou", 0x10)
        sys.exit(1)
