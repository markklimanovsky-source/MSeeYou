"""The characters: each has a gesture, sounds, and a way to disappear. One is active at a time.

To add one, write a class like these and put it in CHARACTERS. Those in SECRET only show up after a code. With
`uses_face`, `look` is also told where your face is, with `uses_frame` it gets the picture instead, and with both of
them (picture, face). With `hears`, the gesture has to be heard too. `sure` is for hands that are hard to recognise:
how sure it has to be that something is one, and `touching` for two that touch each other. `film` is for those that use
the one of how you came in, `own` for a picture that you can choose, and `draw` can add something to the picture before
you leave. If the effect is `waiting` for a second gesture, `look` goes on until that comes, and then the sound "then"
is played.
"""
import random
import time
from pathlib import Path

import cv2
import numpy as np

import sound
from effect import (Bifrost, Blast, Branches, Card, CardThrow, Dust, Flames, Flower, Glass, Glyph, HeldCard,
                    HeldFlower, Illusion, Nest, OpticBlast, Portal, Rewind, Rocks, Shockwave, Shrink, Slashes, Slices,
                    Smash, StoneBlast, Stretch, Throw, Web, smoothstep)
from hands import (WIDTH, BloomDetector, BurstDetector, CatchDetector, CrossDetector, FlipDetector, ForeheadDetector,
                   HeartDetector, PalmsDetector, PinchDetector, PullDetector, PunchDetector, RingDetector,
                   SaluteDetector, SignDetector, SlamDetector, SwipeDetector, TearDetector, TempleDetector,
                   ThrowDetector, TwistDetector, palm_length, sling_ring, three_fingers, web_sign)
from smoke import Puff
from snap import PALM, SnapConfirmer, SnapDetector, measure
from suits import CrystalSuit, WovenSuit

SOUNDS = Path(__file__).resolve().parent / "sounds"
PICTURES = SOUNDS.with_name("pictures")


def loudest(samples, first, last, otherwise):
    """When it's loudest from `first` seconds on, and at most `last`. Or `otherwise`, if it's almost silent then."""
    level = sound.levels(samples)
    later = level[round(first / sound.STEP):]
    if len(later) and later.max() > 0.15 * level.max():
        return min(first + float(np.argmax(later)) * sound.STEP, last)
    return otherwise


class Thanos:
    name = "Thanos"
    gesture = "Snap your fingers"
    farewell = "Mr. Stark, I don't feel so good..."
    uses_face, hears = False, True

    def __init__(self, config):
        self.pause, self.seconds = config["pause_seconds"], config["dust_seconds"]
        self.detector, self.confirmer = SnapDetector(), SnapConfirmer()

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, face):
        """The name of the hand that made the gesture, or None. `heard` are the times of clicks."""
        places = {name: (h[3][PALM].mean(axis=0), palm_length(h[3])) for name, h in hands.items()}
        seen = self.detector.update(when, {name: measure(h[0]) for name, h in hands.items()}, places)
        return self.confirmer.update(when, seen, heard, listening)

    def sounds(self, yours):
        """What to play, by the side the effect goes to. `yours` is the folder with your own."""
        dust = sound.make(self.seconds, 1)
        snap = sound.yours(yours, "snap")
        snap = sound.built_in_snap() if snap is None else snap
        return {side: sound.together(snap, way, self.pause)
                for side, way in ((1, dust), (-1, dust[:, ::-1]))}  # left is mirrored

    def effect(self, room, person, side, face):
        return Dust(room, person, side, self.seconds)


class Loki:
    name = "Loki"
    gesture = "Hold up an open hand, then turn it around"
    farewell = "You were talking to an illusion..."
    uses_face = False

    def __init__(self, config):
        self.pause, self.seconds = 0.1, config["illusion_seconds"]
        self.detector = FlipDetector()

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, face):
        return self.detector.update(when, hands)

    def sounds(self, yours):
        vanish = sound.yours(yours, "loki")
        vanish = 0.8 * (sound.load(SOUNDS / "loki.mp3") if vanish is None else vanish)
        return {1: vanish, -1: vanish}

    def effect(self, room, person, side, face):
        return Illusion(room, person, side, self.seconds)


class Thor:
    name = "Thor"
    gesture = "Hold up an open hand, then make a fist"
    farewell = "Heimdall, open the Bifrost!"
    uses_face = False

    def __init__(self, config):
        self.pause, self.seconds = 0.1, config["bifrost_seconds"] or 2.4
        self.fitted, self.rest = not config["bifrost_seconds"], 0.0
        self.detector = CatchDetector()

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, face):
        return self.detector.update(when, hands)

    def sounds(self, yours):
        beam = sound.yours(yours, "thor")
        beam = sound.load(SOUNDS / "thor.mp3") if beam is None else beam
        level = sound.levels(beam)
        if self.fitted:
            self.pause, self.seconds, self.rest = self.fit(level, len(beam) / sound.RATE)
        beam = beam * min(0.8, 0.25 / level.max())  # a long roar is louder than a short snap
        return {1: beam, -1: beam}

    @staticmethod
    def fit(level, length):
        """When to start, how long the beam takes, and how long the empty room stays after it.
        The beam lands when the sound first gets loud, and shoots up when it stops being loud."""
        loud = np.nonzero(level > 0.7 * level.max())[0] * sound.STEP
        lands, ends = float(loud[0]), float(loud[-1]) + sound.STEP
        seconds = max(1.5, (ends + Bifrost.LEAVE - lands) / (1 - Bifrost.SLAM))
        pause = max(0.0, lands - Bifrost.SLAM * seconds)
        return pause, seconds, max(0.0, length - pause - seconds)

    def effect(self, room, person, side, face):
        return Bifrost(room, person, side, self.seconds, rest=self.rest)


class Beam:
    """What Cyclops and Vision share: a beam that covers the camera in the end."""

    uses_face = True
    FILE = None  # its sound
    LIGHTS = 0.4  # seconds that you see where it comes from light up first, at least

    def __init__(self, config):
        self.pause, self.fires, self.ends, self.rest = 0.0, self.LIGHTS, 2.6, 0.0
        self.seconds = self.ends

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, face):
        return self.detector.update(when, hands, face)

    def sounds(self, yours):
        """The beam fires when it gets loud, and covers the camera when that's over."""
        blast = sound.yours(yours, self.FILE.split(".")[0])
        blast = sound.load(SOUNDS / self.FILE) if blast is None else blast
        level = sound.levels(blast)
        loud = np.nonzero(level > 0.45 * level.max())[0] * sound.STEP
        wait = max(0.0, self.LIGHTS - float(loud[0]))
        self.fires = float(loud[0]) + wait
        self.seconds = self.ends = self.fires + float(np.clip(loud[-1] + sound.STEP - loud[0], 1.2, 3.0))
        over = min(wait + len(blast) / sound.RATE, self.ends + 1.6)
        self.rest = max(0.0, over - self.ends - Blast.AFTER)
        blast = np.concatenate([np.zeros((round(wait * sound.RATE), 2), np.float32), blast])
        blast = sound.cut(blast, over, 1.2) * min(0.8, 0.25 / level.max())
        return {1: blast, -1: blast}


class Cyclops(Beam):
    name = "Cyclops"
    gesture = "Hold two fingers beside your eye"
    farewell = "To me, my X-Men!"
    FILE = "cyclops.mp3"

    def __init__(self, config):
        super().__init__(config)
        self.detector = TempleDetector()

    def effect(self, room, person, side, face):
        return OpticBlast(room, person, side, self.fires, self.ends, rest=self.rest, face=face)


class AntMan:
    name = "Ant-Man"
    gesture = "Hold your thumb and finger apart, then pinch"
    farewell = "Does anyone have any orange slices?"
    uses_face = False

    def __init__(self, config):
        self.pause, self.starts, self.seconds, self.rest = 0.0, 0.1, 0.55, 0.0
        self.detector = PinchDetector()

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, face):
        return self.detector.update(when, hands)

    def sounds(self, yours):
        shrink = sound.yours(yours, "antman")
        shrink = sound.load(SOUNDS / "loki.mp3") if shrink is None else shrink
        level = sound.levels(shrink)
        loud = np.nonzero(level > 0.5 * level.max())[0] * sound.STEP
        self.starts = max(0.05, float(loud[0]))  # you shrink while it's loud, but always quickly
        self.seconds = self.starts + float(np.clip(loud[-1] + sound.STEP - loud[0], 0.4, 0.6))
        over = min(len(shrink) / sound.RATE, self.seconds + 1.6)
        self.rest = over - self.seconds
        shrink = sound.cut(shrink, over, 0.8) * min(0.8, 0.25 / level.max())
        return {1: shrink, -1: shrink}

    def effect(self, room, person, side, face):
        return Shrink(room, person, side, self.starts, self.seconds, rest=self.rest)


class HumanTorch:
    name = "Human Torch"
    gesture = "Hold up a fist, then burst it open"
    farewell = "Flame on!"
    uses_face = False

    def __init__(self, config):
        self.pause, self.starts, self.seconds, self.rest = 0.0, 0.05, 1.8, 0.0
        self.detector = BurstDetector()

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, face):
        return self.detector.update(when, hands)

    def sounds(self, yours):
        fire = sound.yours(yours, "torch")
        fire = sound.load(SOUNDS / "torch.wav") if fire is None else fire
        level = sound.levels(fire)
        loud = np.nonzero(level > 0.15 * level.max())[0] * sound.STEP
        self.starts = max(0.05, float(loud[0]))  # you burn for as long as it's loud
        self.seconds = self.starts + float(np.clip(loud[-1] + sound.STEP - loud[0], 1.7, 3.0))
        over = min(len(fire) / sound.RATE, self.seconds + 1.6)
        self.rest = max(0.0, over - self.seconds)
        fire = sound.cut(fire, over, 1.0) * min(0.8, 0.25 / level.max())
        return {1: fire, -1: fire}

    def effect(self, room, person, side, face):
        return Flames(room, person, side, self.starts, self.seconds, rest=self.rest)


class MrFantastic:
    name = "Mr. Fantastic"
    gesture = "Pinch with both hands, then pull them apart"
    farewell = "That was a bit of a stretch..."
    uses_face = False

    def __init__(self, config):
        self.pause, self.starts, self.snaps, self.rest = 0.0, 0.05, 0.65, 0.0
        self.seconds = self.snaps + Stretch.SNAP
        self.detector = PullDetector()

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, face):
        return self.detector.update(when, hands)

    def sounds(self, yours):
        """You let go when it's loudest. The built-in sound is loudest at its very start, so while you
        stretch it's played backwards first, higher and higher."""
        boing = sound.yours(yours, "fantastic")
        if boing is None:
            boing = sound.load(SOUNDS / "fantastic.wav")
            boing = np.concatenate([0.5 * sound.wind_up(boing, 0.6), boing])
        level = sound.levels(boing)
        loudest = float(np.argmax(level)) * sound.STEP
        wait = max(0.0, 0.5 - loudest)
        self.snaps = min(loudest + wait, 1.5)
        self.starts = max(0.05, self.snaps - 0.7)
        self.seconds = self.snaps + Stretch.SNAP
        boing = np.concatenate([np.zeros((round(wait * sound.RATE), 2), np.float32), boing])
        over = min(len(boing) / sound.RATE, self.seconds + 1.6)
        self.rest = max(0.0, over - self.seconds)
        boing = sound.cut(boing, over, 1.0) * min(0.8 / np.abs(boing).max(), 0.25 / level.max())
        return {1: boing, -1: boing}

    def effect(self, room, person, side, face):
        return Stretch(room, person, side, self.starts, self.snaps, rest=self.rest, face=face)


class InvisibleWoman:
    name = "Invisible Woman"
    gesture = "Hold both open palms up to the camera"
    farewell = "Now you see me, now you don't"
    uses_face = False

    def __init__(self, config):
        self.pause, self.starts, self.clears, self.rest = 0.0, 0.05, 1.0, 0.0
        self.seconds = self.clears + Glass.LINGER
        self.detector = PalmsDetector()

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, face):
        return self.detector.update(when, hands)

    def sounds(self, yours):
        hum = sound.yours(yours, "invisible")
        hum = sound.load(SOUNDS / "invisible.wav") if hum is None else hum
        level = sound.levels(hum)
        loud = np.nonzero(level > 0.25 * level.max())[0] * sound.STEP
        self.starts = max(0.05, float(loud[0]))  # you're glass for as long as it's loud
        self.clears = self.starts + float(np.clip(loud[-1] + sound.STEP - loud[0], 0.95, 2.5))
        self.seconds = self.clears + Glass.LINGER
        over = min(len(hum) / sound.RATE, self.seconds + 1.0)
        self.rest = max(0.0, over - self.seconds)
        hum = sound.cut(hum, over, 1.0) * min(0.8 / np.abs(hum).max(), 0.25 / level.max())
        return {1: hum, -1: hum}

    def effect(self, room, person, side, face):
        return Glass(room, person, side, self.starts, self.clears, rest=self.rest)


class TheThing:
    name = "The Thing"
    gesture = "Punch your fist into your open palm"
    farewell = "It's clobberin' time!"
    uses_face, uses_frame = False, True
    sure = 0.2  # the camera mostly sees the edge of this palm

    def __init__(self, config):
        self.pause, self.starts, self.breaks, self.rest = 0.0, 0.05, 0.9, 0.0
        self.seconds = self.breaks + Rocks.FALL
        self.detector = PunchDetector()

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, frame):
        return self.detector.update(when, hands, frame)

    def sounds(self, yours):
        """It starts with the punch. You break when it's loudest after that."""
        rumble = sound.yours(yours, "thing")
        rumble = sound.load(SOUNDS / "thing.wav") if rumble is None else rumble
        self.breaks = loudest(rumble, 0.6, 2.0, self.breaks)
        self.seconds = self.breaks + Rocks.FALL
        over = min(len(rumble) / sound.RATE, self.seconds + 1.0)
        self.rest = max(0.0, over - self.seconds)
        rumble = sound.cut(rumble, over, 0.6) * min(0.8 / np.abs(rumble).max(), 0.25 / sound.levels(rumble).max())
        return {1: rumble, -1: rumble}

    def effect(self, room, person, side, face):
        return Rocks(room, person, side, self.starts, self.breaks, rest=self.rest, face=face)


class SpiderMan:
    name = "Spider-Man"
    gesture = "Hold up only your index and little finger"
    farewell = "Your friendly neighborhood exit"
    uses_face = False

    def __init__(self, config):
        self.pause, self.shoots, self.rest = 0.0, 0.2, 0.0
        self.seconds = self.shoots + Web.ENDS
        self.detector = SignDetector(web_sign)

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, face):
        return self.detector.update(when, hands)

    def sounds(self, yours):
        """The web is shot when the sound gets loud, but not before it's been drawn."""
        shot = sound.yours(yours, "spiderman")
        shot = sound.load(SOUNDS / "spiderman.wav") if shot is None else shot
        level = sound.levels(shot)
        loud = float(np.argmax(level > 0.5 * level.max())) * sound.STEP
        early = max(0.0, 0.2 - loud)
        shot = np.concatenate([np.zeros((round(early * sound.RATE), 2), np.float32), shot])
        self.shoots = min(loud + early, 1.5)
        self.seconds = self.shoots + Web.ENDS
        over = min(len(shot) / sound.RATE, self.seconds + 1.0)
        self.rest = max(0.0, over - self.seconds)
        shot = sound.cut(shot, over, 0.5) * min(0.8 / np.abs(shot).max(), 0.25 / level.max())
        return {1: shot, -1: shot}

    def effect(self, room, person, side, face):
        return Web(room, person, side, self.shoots, rest=self.rest)


class Hulk:
    """He has two gestures: the first one makes you angry, and with the second one you leave."""

    name = "Hulk"
    gesture = "Tear your shirt open, then slam your fists down"
    uses_face, uses_frame = False, True
    sure = 0.1  # fists in front of your chest are hard to see, most of all dark ones

    def __init__(self, config):
        self.pause, self.breaks, self.rest = 0.0, 0.45, 0.0
        self.seconds = self.breaks + Smash.FALL
        self.tear, self.slam = TearDetector(), SlamDetector()
        self.smash = None

    @property
    def angry(self):
        """Whether your shirt is torn open, but the camera still whole."""
        return self.smash is not None and self.smash.waiting

    @property
    def farewell(self):
        return "Now raise both fists, and slam them down" if self.angry else "Hulk smash!"

    def reset(self):
        self.tear.reset()
        self.slam.reset()
        self.smash = None

    def look(self, when, hands, heard, listening, frame):
        return (self.slam if self.angry else self.tear).update(when, hands, frame)

    def sounds(self, yours):
        """First a roar. The other one starts with the slam, and the glass falls when it's loudest after that."""
        roar, smash = (sound.yours(yours, key) for key in ("hulk", "smash"))
        roar = sound.load(SOUNDS / "hulk.wav") if roar is None else roar
        smash = sound.load(SOUNDS / "smash.wav") if smash is None else smash
        self.breaks = loudest(smash, 0.3, 1.0, self.breaks)
        self.seconds = self.breaks + Smash.FALL
        over = min(len(smash) / sound.RATE, self.seconds + 1.0)
        self.rest = max(0.0, over - self.seconds)
        roar, smash = (samples * min(0.8 / np.abs(samples).max(), 0.25 / sound.levels(samples).max())
                       for samples in (sound.cut(roar, 6.0, 0.5), sound.cut(smash, over, 0.5)))
        return {1: roar, -1: roar, "then": smash}

    def effect(self, room, person, side, face):
        self.slam.reset()
        self.smash = Smash(room, person, side, self.breaks, rest=self.rest, face=face)
        return self.smash


class BlackPanther:
    name = "Black Panther"
    gesture = "Cross your arms on your chest, fists up"
    farewell = "Wakanda forever!"
    uses_face = False
    sure = 0.1  # the camera sees these fists from an odd side

    def __init__(self, config):
        self.pause, self.bursts, self.rest = 0.0, 1.4, 0.0
        self.seconds = self.bursts + Shockwave.ENDS
        self.detector = CrossDetector()

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, face):
        return self.detector.update(when, hands)

    def sounds(self, yours):
        """It starts when your arms have crossed. The shock wave bursts out when it's loudest after that."""
        boom = sound.yours(yours, "panther")
        boom = sound.load(SOUNDS / "panther.wav") if boom is None else boom
        self.bursts = loudest(boom, 0.8, 2.5, self.bursts)
        self.seconds = self.bursts + Shockwave.ENDS
        over = min(len(boom) / sound.RATE, self.seconds + 1.0)
        self.rest = max(0.0, over - self.seconds)
        boom = sound.cut(boom, over, 0.6) * min(0.8 / np.abs(boom).max(), 0.25 / sound.levels(boom).max())
        return {1: boom, -1: boom}

    def effect(self, room, person, side, face):
        heart, self.detector.heart = self.detector.heart, None
        return Shockwave(room, person, side, self.bursts, rest=self.rest, heart=heart)


class Vision(Beam):
    name = "Vision"
    gesture = "Hold a fingertip to your forehead"
    farewell = "Out of Vision"
    sure = 0.1  # a finger in front of a face is hard to see
    FILE, LIGHTS = "vision.wav", 0.7

    def __init__(self, config):
        super().__init__(config)
        self.detector = ForeheadDetector()

    def effect(self, room, person, side, face):
        before, self.detector.face = self.detector.face, None
        return StoneBlast(room, person, side, self.fires, self.ends, rest=self.rest, face=face, before=before)


class CaptainAmerica:
    name = "Captain America"
    gesture = "Salute with a flat hand at your eyebrow"
    farewell = "At ease, soldier"
    uses_face = True
    sure = 0.1  # you often only see the edge of that hand

    def __init__(self, config):
        self.pause, self.hits, self.rest = 0.0, 1.5, 0.0
        self.seconds = self.hits + Throw.ENDS
        self.detector = SaluteDetector()

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, face):
        return self.detector.update(when, hands, face)

    def sounds(self, yours):
        """The shield hits the camera when it's loudest. It can be heard from where it is."""
        clang = sound.yours(yours, "captain")
        clang = sound.load(SOUNDS / "captain.wav", trim=False) if clang is None else clang  # quiet until it's near
        self.hits = loudest(clang, 0.8, 2.5, self.hits)
        self.seconds = self.hits + Throw.ENDS
        over = min(len(clang) / sound.RATE, self.seconds + 1.0)
        self.rest = max(0.0, over - self.seconds)
        clang = sound.cut(clang, over, 0.6) * min(0.8 / np.abs(clang).max(), 0.25 / sound.levels(clang).max())
        return {1: clang, -1: clang[:, ::-1]}

    def effect(self, room, person, side, face):
        return Throw(room, person, side, self.hits, rest=self.rest)


class DoctorStrange:
    """He has two ways to leave. Hold up two fingers, draw a circle with the other hand, and a portal opens there. Or
    twist a hand, and time turns back to before you came in. That needs a film of how you did, which the app gives to
    him."""

    name = "Doctor Strange"
    gesture = "Hold up two fingers and draw a circle with the other hand, or twist a doorknob"
    uses_face = False
    sure = 0.1  # fingers that draw are often blurred, or they point at the camera
    film = own = None

    SNOW, SEEDS, SAND, LEAVES = (240, 238, 232), (205, 232, 236), (150, 188, 214), (45, 135, 225)
    # Where the ring can lead: which point of that picture is furthest away, and what the wind blows out of it
    PLACES = {"everest": ((0.60, 0.55), SNOW), "lake": ((0.50, 0.42), SNOW), "road": ((0.50, 0.46), LEAVES),
              "path": ((0.49, 0.50), SEEDS), "red": ((0.40, 0.33), SAND), "ridge": ((0.60, 0.30), SEEDS),
              "valley": ((0.40, 0.70), SEEDS), "sunrise": ((0.27, 0.53), SEEDS),
              "terraces": ((0.50, 0.60), SEEDS), "desert": ((0.50, 0.36), SAND)}
    # When the clock ticks in his own sound: quickly at first, then slower and slower. It stops after 5.2 seconds
    TICKS = 0.02 + 5.2 * (9 ** (np.arange(13) / 12) - 1) / 8
    SHOWS = 20, 45  # degrees that your hand has to turn until the glyph can be seen, and until it's bright
    SHUTS = 4.2  # seconds until the ring has closed, if there's no sound that tells

    def __init__(self, config):
        self.pause, self.shuts, self.ticks = 0.0, self.SHUTS, self.TICKS
        self.rests = {"portal": 0.0, "time": 0.0}
        self.spell, self.new, self.no_film = "portal", None, False  # the last one, one to try, and if it couldn't be
        self.ring, self.twist = RingDetector(), TwistDetector()
        self.place, self.next = None, []
        self.glyph = self.hand = self.seen = None
        self.bright = 0.0

    @property
    def farewell(self):
        return "The doctor is out" if self.spell == "portal" else "You were never here"

    @property
    def seconds(self):
        return self.shuts + Portal.FALL if self.spell == "portal" else self.ticks[-1] + Rewind.FADES

    @property
    def rest(self):
        return self.rests[self.spell]

    def reset(self):
        self.ring.reset()
        self.twist.reset()
        self.hand, self.bright = None, 0.0
        self.glyph = self.glyph or Glyph()  # it takes too long to draw it in the middle of the gesture

    def look(self, when, hands, heard, listening, face):
        """The one that's done first counts. A hand that shows two fingers can't turn back time."""
        self.no_film = False
        name = self.ring.update(when, hands)
        if name:
            self.spell, self.bright = "portal", 0.0
            return name
        name = self.twist.update(when, {name: hand for name, hand in hands.items() if sling_ring(hand[0]) != 2})
        if name and self.film is None:
            self.twist.reset()
            self.hand, self.no_film = None, True
            return None
        turning = [hand for hand in self.twist.hands if hand.turned]
        if name:
            self.hand, self.spell = self.twist.hands[0], "time"
        elif turning and self.film and (self.bright == 0 or self.hand not in turning):
            self.hand = max(turning, key=lambda hand: abs(hand.turned))
        return name

    def draw(self, frame, when):
        """What others see before you leave: the glyph appears while you twist your hand."""
        since = 0.0 if self.seen is None else min(0.1, when - self.seen)
        self.seen, there = when, 0.0
        if self.hand and when - self.hand.seen < 0.15:
            low, high = self.SHOWS
            there = float(smoothstep((abs(np.degrees(self.hand.turned)) - low) / (high - low)))
        self.bright = float(np.clip(there, self.bright - since / 0.25, self.bright + since / 0.12))
        if self.bright <= 0.01:
            self.bright = 0.0
            return frame
        picture, height = frame.copy(), frame.shape[0]
        self.glyph.draw(picture, self.hand.at, Rewind.around(self.hand, height), self.hand.angle, self._time(),
                        self.bright, when)
        return picture

    @staticmethod
    def _time():
        """What a clock shows now, in hours."""
        now = time.localtime()
        return now.tm_hour % 12 + now.tm_min / 60

    def sounds(self, yours):
        """The ring has closed when the first one is loudest, and it can be heard from the side where you draw it. The
        other one is a clock, and your chair is empty at its last tick."""
        portal = sound.yours(yours, "strange")
        portal = sound.load(SOUNDS / "strange.wav") if portal is None else portal
        self.shuts = loudest(portal, 1.8, 5.0, float(np.clip(len(portal) / sound.RATE, 1.8, self.SHUTS)))
        over = self._over("portal", portal)
        portal = sound.cut(portal, over, 0.4) * min(0.8 / np.abs(portal).max(), 0.25 / sound.levels(portal).max())
        clock = sound.yours(yours, "rewind")
        ticks = self.TICKS if clock is None else sound.ticks(clock)
        clock = sound.load(SOUNDS / "rewind.wav", trim=False) if clock is None else clock
        self.ticks = ticks if len(ticks) > 3 and 1.5 < ticks[-1] else self.TICKS
        over = self._over("time", clock)
        # Something as short as a tick seems much quieter than it is
        clock = sound.cut(clock, over, 0.4) * min(0.8 / np.abs(clock).max(), 0.35 / sound.levels(clock).max())
        return {1: portal, -1: portal[:, ::-1], "time": clock}

    def _over(self, spell, samples):
        """When this sound has to end, in seconds."""
        self.spell, before = spell, self.spell
        over = min(len(samples) / sound.RATE, self.seconds + 1.0)
        self.rests[spell] = max(0.0, over - self.seconds)
        self.spell = before
        return over

    def filmed(self, film):
        """There's a new film, or None. If you try the effect now, you'll see it."""
        self.film, self.new = film, "time" if film else None

    def leads_to(self, picture):
        """The ring leads into this picture from now on. If it's None, it leads somewhere else each time."""
        self.own, self.new = picture, "portal"

    def another(self):
        """When you try the effect, you see one spell after the other, but first what's new."""
        self.spell = self.new or ("time" if self.spell == "portal" and self.film else "portal")
        self.new, self.hand, self.bright = None, None, 0.0

    def effect(self, room, person, side, face):
        if self.spell == "time":
            return Rewind(room, person, side, self.film, self.ticks, self.glyph, self.hand, self._time(), self.bright,
                          rest=self.rest)
        there = (self.own, None, None) if self.own is not None else self._somewhere()
        circle, self.ring.circle = self.ring.circle, None
        return Portal(room, person, side, *there, self.shuts, rest=self.rest, circle=circle)

    def _somewhere(self):
        """It leads somewhere else each time. Every place comes up once before one comes up again."""
        if not self.next:
            self.next = random.sample(list(self.PLACES), len(self.PLACES))
            if self.next[-1] == self.place:
                self.next.reverse()
        self.place = self.next.pop()
        picture = cv2.imdecode(np.fromfile(PICTURES / f"{self.place}.jpg", np.uint8), cv2.IMREAD_COLOR)
        return picture, *self.PLACES[self.place]


class Deadpool:
    name = "Deadpool"
    gesture = "Make a heart with both hands"
    farewell = "Maximum effort!"
    uses_face = False
    sure, touching = 0.1, True

    def __init__(self, config):
        self.pause, self.falls, self.rest = 0.0, 1.6, 0.0
        self.seconds = self.falls + Slices.APART
        self.detector = HeartDetector()

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, face):
        return self.detector.update(when, hands)

    def sounds(self, yours):
        """After the two cuts, the picture falls apart when it's loudest."""
        blades = sound.yours(yours, "deadpool")
        blades = sound.load(SOUNDS / "deadpool.wav", trim=False) if blades is None else blades
        self.falls = loudest(blades, 1.2, 3.0, self.falls)
        self.seconds = self.falls + Slices.APART
        over = min(len(blades) / sound.RATE, self.seconds + 1.0)
        self.rest = max(0.0, over - self.seconds)
        blades = sound.cut(blades, over, 0.6) * min(0.8 / np.abs(blades).max(), 0.25 / sound.levels(blades).max())
        return {1: blades, -1: blades[:, ::-1]}

    def effect(self, room, person, side, face):
        heart, self.detector.heart = self.detector.heart, None
        return Slices(room, person, side, self.falls, rest=self.rest, spot=heart)


class Wolverine:
    name = "Wolverine"
    gesture = "Hold up a fist, then swipe it in front of the camera"
    farewell = "See you around, bub"
    uses_face = uses_frame = True
    sure = 0.1

    def __init__(self, config):
        self.pause, self.falls, self.rest = 0.0, 0.27, 0.0
        self.seconds = self.falls + Slashes.APART
        self.detector = SwipeDetector()

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, seen):
        frame, face = seen
        return self.detector.update(when, hands, frame, face)

    def sounds(self, yours):
        """The claws come out, and right after the slashes it's loudest. That's when the picture is torn apart."""
        claws = sound.yours(yours, "wolverine")
        claws = sound.load(SOUNDS / "wolverine.wav", trim=False) if claws is None else claws
        self.falls = loudest(claws, 0.2, 1.0, self.falls)
        self.seconds = self.falls + Slashes.APART
        over = min(len(claws) / sound.RATE, self.seconds + 1.0)
        self.rest = max(0.0, over - self.seconds)
        claws = sound.cut(claws, over, 0.6) * min(0.8 / np.abs(claws).max(), 0.25 / sound.levels(claws).max())
        return {1: claws[:, ::-1], -1: claws}  # it goes from the left to the right, and this is where it starts

    @property
    def spell(self):
        """Which of these sounds: it starts on the same side as your fist did."""
        path = self.detector.path
        return None if path is None else 1 if path[0][0] > path[1][0] else -1

    def effect(self, room, person, side, face):
        path, self.detector.path = self.detector.path, None
        face = self.detector.face if face is None else face
        return Slashes(room, person, side, self.falls, rest=self.rest, path=path, face=face)


class Gambit:
    name = "Gambit"
    gesture = "Hold up two fingers together, then throw the card at the camera"
    farewell = "Au revoir, mon ami"
    uses_face, uses_frame = False, True
    sure = 0.1

    def __init__(self, config):
        self.pause, self.hits, self.rest = 0.0, CardThrow.HITS, 0.0
        self.seconds = self.hits + CardThrow.FADES
        self.detector, self.card = ThrowDetector(), HeldCard(Card())
        self.spell = None  # which side you've thrown it from, also if your hand is too quick to be seen then

    def reset(self):
        self.detector.reset()
        self.card.reset()
        self.spell = None

    def look(self, when, hands, heard, listening, frame):
        since = self.detector.card
        thrown = self.detector.update(when, hands, frame)
        looks = self.detector.looks
        self.card.follow(when, since if thrown else self.detector.card,
                         looks[-1] if looks and looks[-1].when == when else None)
        if thrown and self.card.at is not None:
            self.spell = 1 if self.card.at[0] > WIDTH / 2 else -1
        return thrown

    def draw(self, frame, when):
        """What others see before you leave: the card between your fingers."""
        return self.card.draw(frame)

    def sounds(self, yours):
        """The card flies, and hits the camera when it's loudest. It can be heard from the side where you throw it."""
        burst = sound.yours(yours, "gambit")
        burst = sound.load(SOUNDS / "gambit.wav", trim=False) if burst is None else burst
        self.hits = loudest(burst, 0.3, 2.0, self.hits)
        self.seconds = self.hits + CardThrow.FADES
        over = min(len(burst) / sound.RATE, self.seconds + 1.0)
        self.rest = max(0.0, over - self.seconds)
        # An explosion, but not a loud one
        burst = sound.cut(burst, over, 0.5) * min(0.65 / np.abs(burst).max(), 0.23 / sound.levels(burst).max())
        return {1: burst[:, ::-1], -1: burst}

    def effect(self, room, person, side, face):
        thrown = CardThrow(room, person, self.spell or side, self.hits, self.card, self.rest)
        self.card.reset()  # it isn't in your hand any more
        self.spell = None
        return thrown


class Groot:
    name = "Groot"
    gesture = "Hold up a fist, then open it slowly, like a bud"
    farewell = "We are Groot"
    uses_face = False
    sure = 0.1

    def __init__(self, config):
        self.pause, self.closes, self.rest = 0.0, Nest.CLOSES, 0.0
        self.seconds = self.closes + Nest.GONE + Nest.FADES
        self.detector, self.flower, self.wood = BloomDetector(), HeldFlower(Flower()), None

    def reset(self):
        self.detector.reset()
        self.flower.reset()
        self.wood = self.wood or Branches(PICTURES / "nest")  # it takes too long to read them in the middle of it

    def look(self, when, hands, heard, listening, face):
        opened = self.detector.update(when, hands)
        self.flower.follow(when, self.detector.opening)
        if opened:
            self.detector.reset()
        return opened

    def draw(self, frame, when):
        """What others see before you leave: the flower that grows out of your hand while you open it."""
        return self.flower.draw(frame)

    def sounds(self, yours):
        """The branches creak while they grow, and the nest is closed when that's loudest."""
        wood = sound.yours(yours, "groot")
        wood = sound.load(SOUNDS / "groot.wav", trim=False) if wood is None else wood
        self.closes = loudest(wood, 1.2, 3.2, self.closes)
        self.seconds = self.closes + Nest.GONE + Nest.FADES
        over = min(len(wood) / sound.RATE, self.seconds + 1.0)
        self.rest = max(0.0, over - self.seconds)
        wood = sound.cut(wood, over, 0.5) * min(0.8 / np.abs(wood).max(), 0.25 / sound.levels(wood).max())
        return {1: wood, -1: wood}

    def effect(self, room, person, side, face):
        if self.wood is None:
            self.reset()
        flower, self.flower = self.flower, HeldFlower(Flower())  # the next one looks a bit different
        return Nest(room, person, side, self.closes, self.rest, self.wood, flower if flower.grown > 0 else None)


class Threadline:
    name = "Threadline"
    gesture = "Hold up only your index and little finger"
    farewell = "Don't lose the thread"
    uses_face = False

    def __init__(self, config):
        self.pause, self.starts, self.shoots, self.rest = 0.0, 0.05, 1.6, 0.0
        self.seconds = self.shoots + WovenSuit.ENDS
        self.detector = SignDetector(web_sign)

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, face):
        return self.detector.update(when, hands)

    def sounds(self, yours):
        """The suit comes first. The web is shot when it's loudest after that."""
        suit = sound.yours(yours, "threadline")
        suit = sound.load(SOUNDS / "threadline.wav", trim=False) if suit is None else suit
        self.shoots = loudest(suit, 1.2, 2.6, self.shoots)
        self.seconds = self.shoots + WovenSuit.ENDS
        over = min(len(suit) / sound.RATE, self.seconds + 1.0)
        self.rest = max(0.0, over - self.seconds)
        suit = sound.cut(suit, over, 0.5) * min(0.8 / np.abs(suit).max(), 0.25 / sound.levels(suit).max())
        return {1: suit, -1: suit}

    def effect(self, room, person, side, face):
        return WovenSuit(room, person, side, self.starts, self.shoots, rest=self.rest, face=face)


class Emberstep:
    name = "Emberstep"
    gesture = "Hold up your thumb, index and middle finger for a second"
    farewell = "Gone before the smoke clears"
    uses_face = False

    LASTS = 1.5  # seconds until the smoke has cleared

    def __init__(self, config):
        self.pause, self.starts, self.rest = 0.0, 0.05, 0.0
        self.seconds = self.starts + self.LASTS
        self.detector = SignDetector(three_fingers, hold=0.8)  # or it counts when you count to three on your fingers

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, face):
        return self.detector.update(when, hands)

    def sounds(self, yours):
        """The smoke bursts out of you when it's loudest, if that's soon enough."""
        bang = sound.yours(yours, "emberstep")
        bang = sound.load(SOUNDS / "emberstep.wav") if bang is None else bang
        level = sound.levels(bang)
        self.starts = 0.05 + min(float(np.argmax(level[:round(0.5 / sound.STEP)])) * sound.STEP, 0.4)
        self.seconds = self.starts + self.LASTS
        over = min(len(bang) / sound.RATE, self.seconds + 1.0)
        self.rest = max(0.0, over - self.seconds)
        bang = sound.cut(bang, over, 0.5) * min(0.8 / np.abs(bang).max(), 0.25 / level.max())
        return {1: bang, -1: bang}

    def effect(self, room, person, side, face):
        return Puff(room, person, side, self.starts, self.LASTS, rest=self.rest)


class Quartzguard:
    name = "Quartzguard"
    gesture = "Cross your arms on your chest, fists up"
    farewell = "Unbreakable. Also, gone"
    uses_face = False
    sure = 0.1  # the camera sees these fists from an odd side

    def __init__(self, config):
        self.pause, self.starts, self.bursts, self.rest = 0.0, 0.05, 1.5, 0.0
        self.seconds = self.bursts + CrystalSuit.ENDS
        self.detector = CrossDetector()

    def reset(self):
        self.detector.reset()

    def look(self, when, hands, heard, listening, face):
        return self.detector.update(when, hands)

    def sounds(self, yours):
        """The crystal comes first. The ring bursts out of you when it's loudest after that."""
        ring = sound.yours(yours, "quartzguard")
        ring = sound.load(SOUNDS / "quartzguard.wav", trim=False) if ring is None else ring
        self.bursts = loudest(ring, 1.1, 2.5, self.bursts)
        self.seconds = self.bursts + CrystalSuit.ENDS
        over = min(len(ring) / sound.RATE, self.seconds + 1.0)
        self.rest = max(0.0, over - self.seconds)
        ring = sound.cut(ring, over, 0.5) * min(0.8 / np.abs(ring).max(), 0.25 / sound.levels(ring).max())
        return {1: ring, -1: ring}

    def effect(self, room, person, side, face):
        return CrystalSuit(room, person, side, self.starts, self.bursts, rest=self.rest, face=face)


CHARACTERS = {"thanos": Thanos, "loki": Loki, "thor": Thor, "cyclops": Cyclops, "antman": AntMan,
              "torch": HumanTorch, "fantastic": MrFantastic, "invisible": InvisibleWoman,
              "thing": TheThing, "spiderman": SpiderMan, "hulk": Hulk, "panther": BlackPanther, "vision": Vision,
              "captain": CaptainAmerica, "strange": DoctorStrange, "deadpool": Deadpool,
              "wolverine": Wolverine, "gambit": Gambit, "groot": Groot}
# These three aren't from the MCU. They only show up after a code, so no text may give them away. That's why their
# sounds are listed here: they're mixes of CC0 recordings from opengameart.org (Mechanical Sounds by BMacZero, Sci-Fi
# Sounds by Kenney, Steam Release Sounds by bart, 50 and 60 CC0 Sci-Fi SFX and 40 CC0 water / splash / slime SFX by
# rubberduck, and Muffled Distant Explosion by NenadSimic).
SECRET = {"threadline": Threadline, "emberstep": Emberstep, "quartzguard": Quartzguard}
