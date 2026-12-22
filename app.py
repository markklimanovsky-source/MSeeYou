"""MSeeYou: make a gesture on a Discord video call, disappear like in the films, and leave the call.

Webcam -> this program -> OBS Virtual Camera -> Discord. See README.md.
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

import sound
import winbits
from characters import CHARACTERS
from effect import Room
from flip import look_at
from snap import ClickDetector, measure
from voice import VoiceDust, put_back

HERE = Path(__file__).resolve().parent
DATA = Path.home() / ".mseeyou"  # not in this folder, which may be synced or shared
WIDTH, HEIGHT, FPS = 1280, 720, 30
WINDOW = "MSeeYou"
# Your settings and sounds: beside the code, or with the other data when it's a single .exe
YOURS = DATA if winbits.PACKED else HERE
log = logging.getLogger("mseeyou")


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
                        frame = cv2.resize(frame, (WIDTH, HEIGHT))
                    number, last_good = number + 1, now
                    self.latest = (number, now, frame)
                elif now - last_good > 3:
                    raise RuntimeError(f"No picture from {match[0]}. Is another app, such as "
                                       "Discord, using it directly?")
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
            log.warning("No microphone (%s). Going by sight alone.", problem)
            self.stream = None

    def stop(self):
        if self.stream:
            self.stream.close()
        self.stream = None

    @property
    def heard(self):
        return list(self.clicks.clicks) if self.stream else []


class Eyes:
    """The two MediaPipe models: where the person is, and where the hands are."""

    def __init__(self):
        def model(name):
            # Loaded as bytes, because MediaPipe can fail on non-English folder names
            return tasks.BaseOptions(model_asset_buffer=(HERE / "models" / name).read_bytes())

        self.hand_model = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=model("hand_landmarker.task"), running_mode=vision.RunningMode.VIDEO,
            num_hands=2, min_tracking_confidence=0.4))
        self.person_model = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=model("selfie_segmenter_landscape.tflite"),
            running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True))
        self.stamp = 0

    def _image(self, frame):
        self.stamp = max(self.stamp + 1, int(time.perf_counter() * 1000))
        return mp.Image(image_format=mp.ImageFormat.SRGB,
                        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), self.stamp

    def person(self, frame):
        mask = self.person_model.segment_for_video(*self._image(frame)).confidence_masks[0]
        return np.array(mask.numpy_view(), np.float32).reshape(frame.shape[:2])

    def hands(self, frame):
        """{name: (21x3 landmarks in metres, wrist x and y as 0..1 of the picture)}"""
        found = self.hand_model.detect_for_video(*self._image(frame))
        result = {}
        for i, (label, world, flat) in enumerate(zip(
                found.handedness, found.hand_world_landmarks, found.hand_landmarks)):
            name = label[0].category_name
            name = name if name not in result else f"{name}{i}"
            result[name] = (np.array([(p.x, p.y, p.z) for p in world], np.float32),
                            flat[0].x, flat[0].y)
        return result


class MSeeYou:
    def __init__(self, config, args, output):
        self.config, self.args, self.output = config, args, output
        self.eyes = Eyes()
        self.watcher = winbits.DiscordWatcher()
        self.webcam, self.mic = None, Microphone()
        self.room = Room(WIDTH, HEIGHT)
        self.room_file = DATA / "background.png"
        # A saved background is checked first, in case the camera has moved since
        self.room_checked = not (self.room_file.exists() and self.room.load(self.room_file))
        self.mic_record = DATA / "microphone-level.json"
        put_back(self.mic_record)
        self.voice = None
        self.characters = {name: kind(config) for name, kind in CHARACTERS.items()}
        self.all_sounds = {name: c.sounds(YOURS) if config["sound"] else {}
                           for name, c in self.characters.items()}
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
        self.window = False
        self.turned_off = False
        self.automatic = winbits.starts_with_windows()
        self.in_start_menu = winbits.in_start_menu()
        self.capture_at, self.captured = None, []
        self.trace = None
        if args.trace:
            self.trace = csv.writer(open(args.trace, "w", newline=""))
            self.trace.writerow(["t", "hand", "gap", "palm", "x", "y", "side", "straight", "up", "click",
                                 "character", "event"])

    # -- helpers

    def say(self, text, seconds=5.0):
        log.info(text)
        self.message, self.message_until = text, time.perf_counter() + seconds

    def choose(self, name):
        """Switch to another character."""
        self.choice, self.character, self.sounds = name, self.characters[name], self.all_sounds[name]
        self.character.reset()

    def enter(self, state, now):
        log.info("%s -> %s", self.state, state)
        self.state, self.since = state, now

    def wake(self, now):
        self.webcam = Webcam(self.config["camera"])
        self.webcam.start()
        listen = self.config["microphone"] and not self.args.no_mic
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
        self.webcam = self.effect = self.capture_at = None
        self.end_sounds()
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
        """Returns the picture to send to Discord."""
        practice = now < self.practice_until or self.args.practice
        active = self.watcher.video_on or practice
        if self.state == "idle":
            if not active:
                return None
            self.wake(now)
        elif not active and self.capture_at is None:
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
            return self.vanish(now, frame)
        return self.gone(now)

    def live(self, now, when, frame, fresh):
        if not fresh:
            return frame
        if self.capture_at is not None:
            self.capture_room(now, frame)
            return frame
        if self.frame_number % 5 == 0:
            self.learn_room(frame)
        hands = self.eyes.hands(frame)
        heard = self.mic.heard
        hand = self.character.look(when, hands, heard, self.mic.stream is not None)
        if self.trace:
            self.write_trace(when, hands, heard, "GO" if hand else "")
        if hand:
            self.begin(now, frame, hands[hand][1] if hand in hands else None)
        return frame

    def write_trace(self, when, hands, heard, event):
        for name, hand in (hands or {"-": None}).items():
            numbers = [0] * 7
            if hand:
                look = look_at(when, *hand)
                numbers = [*measure(hand[0]), look.x, look.y, look.side, look.straight, look.up]
            self.trace.writerow([f"{when:.3f}", name, *(f"{n:.3f}" for n in numbers),
                                 f"{heard[-1]:.3f}" if heard else "", self.choice, event])

    def learn_room(self, frame):
        if self.room.saved and self.room_checked:
            return
        person = self.eyes.person(frame)
        if not self.room_checked and self.frame_number > 20:
            if self.room.mismatch(frame, person) > 5:  # measured: 1.5 unmoved, 7 when 20 px off
                self.say("The camera or the room has changed. Press 3 to save it again", 15)
            self.room_checked = True
        if self.room_checked and self.frame_number > 10:  # skip the first, badly lit frames
            self.room.learn(frame, person)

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
            self.say("I could still see someone. Press 3 to try again")
        else:
            self.room.set(self.captured)
            self.room_checked = True
            self.room.save(self.room_file)
            self.say("Background saved. You can come back")
        self.capture_at, self.captured = None, []

    def begin(self, now, frame, hand_x, test=False):
        person = self.eyes.person(frame)
        columns = person.sum(axis=0)
        middle = float((columns * np.arange(WIDTH)).sum() / max(1e-6, columns.sum())) / WIDTH
        side = 1 if hand_x is None or hand_x >= middle else -1
        self.on_air = self.watcher.video_on and not test
        self.for_real = self.on_air and not self.args.no_disconnect
        self.presses = 0
        self.started = False
        if self.sounds:
            sound.play(self.sounds[side], self.config["sound_volume"],
                       to_call=self.watcher.video_on or test)
        self.effect = self.character.effect(self.room.render(frame, person), person, side)
        log.info("%s (%s, background %.0f%% known)", self.character.name,
                 "leaving the call afterwards" if self.for_real else "practice",
                 100 * self.room.coverage)
        self.enter("leaving", now)
        self.last_step = now + self.character.pause

    def vanish(self, now, frame):
        if now < self.last_step:
            return frame
        if not self.started:
            self.started = True
            if self.on_air and self.config["voice_dust"]:
                self.voice = VoiceDust(self.character.seconds, self.mic_record)
                self.voice.start()
        dt, self.last_step = min(0.1, now - self.last_step), now
        person = self.eyes.person(frame) if self.effect.clock < self.effect.seconds else None
        picture = self.effect.step(frame, person, dt)
        if self.effect.finished:
            self.enter("gone", now)
        return picture

    def gone(self, now):
        """The empty room. Stays up until the camera is off, so you never pop back in."""
        waited = now - self.since - self.config["empty_seconds"]
        if self.for_real:
            if not self.watcher.video_on:  # left the call; only gets here in practice mode
                self.come_back(now)
            elif self.presses < 3 and waited > 2 * self.presses:  # again if Discord missed it
                self.presses += 1
                log.info("Pressing %s to leave (try %d)", self.config["leave_hotkey"], self.presses)
                winbits.press_hotkey(self.config["leave_hotkey"])
            elif waited > 7 and now > self.message_until:
                self.end_sounds()  # still in the call, so you need your microphone
                winsound.MessageBeep(winsound.MB_ICONHAND)  # the window is usually hidden
                self.say("Still in the call? Check that Discord's 'Disconnect from Voice Channel' "
                         f"keybind is {self.config['leave_hotkey']}")
        elif waited > 0.2:
            self.come_back(now)
        return self.effect.room

    # -- window

    def show(self, picture, now):
        view = np.full((360, 640, 3), 32, np.uint8) if picture is None \
            else cv2.flip(cv2.resize(picture, (640, 360), interpolation=cv2.INTER_AREA), 1)
        if now < self.message_until:
            status = self.message
        elif not self.room.saved and self.state in ("idle", "live"):
            status = "Press 3 to save your background, or you'll leave a smudge behind"
        elif self.state == "idle":
            status = "Waiting for Discord video (webcam is off)"
        elif self.state == "live":
            status = (f"Discord video is on. {self.character.gesture} to leave" if self.watcher.video_on
                      else f"Practice, you won't leave: {self.character.gesture.lower()}")
        else:
            status = self.character.farewell
        bar = np.full((104, 640, 3), 20, np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = min(0.55, 0.55 * 616 / cv2.getTextSize(status, font, 0.55, 1)[0][0])
        cv2.putText(bar, status, (12, 24), font, scale, (240, 240, 240), 1, cv2.LINE_AA)
        hidden = self.args.background
        for y, text in (
                (50, "1 practice    2 test effect    3 save background"
                     f"{' (saved)' if self.room.saved else ''}    Space stop effect"),
                (70, f"4 start with Discord: {'ON' if self.automatic else 'off'}    5 test call sound    "
                     + ("Esc hide    0 turn off" if hidden else "Esc quit")),
                (90, f"6 character: {self.character.name}    "
                     f"7 in the Start menu: {'ON' if self.in_start_menu else 'off'}")):
            cv2.putText(bar, text, (12, y), font, 0.42, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, np.vstack([view, bar]))

    def key(self, code, now):
        # Digits and Esc, because letters change with the keyboard language
        key = chr(code) if 0 < code < 128 else ""
        if key == "1":
            self.practice_until = 0 if now < self.practice_until else float("inf")
        elif key == "3" and self.state in ("idle", "live"):
            self.practice_until = max(self.practice_until, now + 15)
            self.capture_at, self.captured = now + 6, []
        elif key == "2":
            if self.state == "idle":
                self.practice_until = now + 20
                self.say("Webcam starting. Press 2 again once you can see yourself")
            elif self.state == "live" and self.webcam.latest[2] is not None:
                self.begin(now, self.webcam.latest[2], None, test=True)
        elif key == " " and self.state in ("leaving", "gone"):
            self.say("Stopped" if not self.for_real or self.presses else "Stopped. You're staying", 2)
            self.come_back(now)
        elif key == "4":
            self.automatic = not self.automatic
            winbits.start_with_windows(self.automatic)
            if self.automatic:
                subprocess.Popen(winbits.command("--watch"), env=winbits.fresh())
            self.say("MSeeYou will run by itself whenever Discord is open" if self.automatic
                     else "MSeeYou will only run when you open it")
        elif key == "5" and self.state in ("idle", "live"):
            self.test_call_sound()
        elif key == "6" and self.state in ("idle", "live"):
            names = list(self.characters)
            self.choose(names[(names.index(self.choice) + 1) % len(names)])
            self.choice_file.write_text(self.choice)
            self.say(f"{self.character.name}: {self.character.gesture.lower()} to leave")
        elif key == "7":
            try:
                winbits.put_in_start_menu(not self.in_start_menu)
                self.say("Search for MSeeYou in the Start menu to open it" if not self.in_start_menu
                         else "MSeeYou is no longer in the Start menu")
            except OSError as problem:
                log.warning("Start menu: %s", problem)
                self.say("Couldn't change the Start menu")
            self.in_start_menu = winbits.in_start_menu()
        elif key == "0" and self.args.background:
            self.turned_off = True
        return code != 27

    def test_call_sound(self):
        """Play only into the cable: if Discord's mic test plays it back, the call can hear it."""
        if not self.sounds:
            self.say("The sounds are turned off in config.toml")
            return
        if self.state == "idle":
            sound.refresh()
        if sound.cable() is None:
            self.say("VB-CABLE isn't installed, so only you hear the sounds")
            return
        sound.play(self.sounds[1], self.config["sound_volume"], to_call=True, to_you=False)
        self.say("Playing to the call only. Discord's mic test should play it back", 7)

    def open_window(self):
        cv2.namedWindow(WINDOW)
        self.window = True
        user32 = ctypes.WinDLL("user32")
        user32.FindWindowW.restype = ctypes.c_void_p
        user32.SetForegroundWindow(ctypes.c_void_p(user32.FindWindowW(None, WINDOW)))

    def close_window(self):
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        self.window = False

    def run(self, instance):
        self.watcher.start()
        blank = np.full((HEIGHT, WIDTH, 3), 24, np.uint8)
        ends = time.perf_counter() + self.args.seconds if self.args.seconds else float("inf")
        look, slow = 0.0, deque(maxlen=20000)
        if not self.args.background:
            self.open_window()
        try:
            while time.perf_counter() < ends and not self.turned_off:
                now = time.perf_counter()
                picture = self.tick(now)
                self.output.send(blank if picture is None else picture)
                if instance.asked_to_show():
                    self.close_window()
                    self.open_window()
                if self.window:
                    self.show(picture, now)
                if self.state != "idle":
                    slow.append(time.perf_counter() - now)
                if self.window:
                    code = cv2.waitKey(1 if self.state != "idle" else 150)
                    if not self.key(code, now) or \
                            cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        if not self.args.background:
                            break
                        self.close_window()
                elif self.state == "idle":
                    time.sleep(0.15)
                if self.args.background and now > look:
                    look = now + 3
                    if not winbits.discord_running():
                        log.info("Discord was closed")
                        break
                self.output.sleep_until_next_frame()
        finally:
            if self.webcam:
                self.sleep(time.perf_counter())
            if slow:
                log.info("Work per frame: typical %.1f ms, slowest 1%% %.1f ms (limit %.0f)",
                         1000 * np.median(slow), 1000 * np.percentile(slow, 99), 1000 / FPS)
            cv2.destroyAllWindows()


def load_config(standard, yours):
    """Your settings, with the standard ones for any that yours doesn't have yet."""
    return {**tomllib.loads(standard.read_text(encoding="utf-8")),
            **tomllib.loads(yours.read_text(encoding="utf-8"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice", action="store_true", help="webcam on even without Discord")
    parser.add_argument("--background", action="store_true",
                        help="no window, and close with Discord (background.py uses this)")
    parser.add_argument("--no-disconnect", action="store_true", help="never leave the call")
    parser.add_argument("--no-mic", action="store_true", help="don't listen for the click")
    parser.add_argument("--seconds", type=float, help="quit after this long")
    parser.add_argument("--trace", nargs="?", const=str(DATA / time.strftime("trace-%H%M%S.csv")), help="write hand measurements to this CSV, for tuning")
    args = parser.parse_args()

    instance = winbits.Instance("MSeeYou")
    if not instance.first:
        if not args.background:
            instance.ask_to_show()
            if len(sys.argv) > 1:
                ctypes.windll.user32.MessageBoxW(
                    None, "MSeeYou is already running, so these options were ignored:\n"
                    f"{' '.join(sys.argv[1:])}\n\nYour gesture will leave the call if Discord video is on. "
                    "To use the options, press 0 in its window first.", "MSeeYou", 0x30)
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
            try:
                if winbits.in_start_menu():
                    winbits.put_in_start_menu(True)
            except OSError as problem:
                log.warning("Start menu: %s", problem)
        config = load_config(HERE / "config.toml", YOURS / "config.toml")
        winbits.parse_hotkey(config["leave_hotkey"])
        winbits.fix_vcam_formats(WIDTH, HEIGHT, FPS)
        log.info("Started %s", " ".join(sys.argv[1:]))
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
            app.run(instance)
    except Exception as problem:
        log.exception("Stopped by an error")
        if not args.background:
            ctypes.windll.user32.MessageBoxW(None, str(problem), "MSeeYou", 0x10)
        sys.exit(1)
    if app.turned_off:
        log.info("Turned off until Discord is restarted")
        sys.exit(winbits.TURNED_OFF)

