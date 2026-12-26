"""Checks that need no webcam, microphone or Discord. Never presses the leave-call keys."""
import argparse
import contextlib
import csv
import ctypes
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

import place
import sound
import voice
import winbits
from effect import (Bifrost, Branches, Card, CardThrow, Dust, Flames, Flower, Glass, Glyph, HeldCard, HeldFlower,
                    Illusion, Nest, OpticBlast, Portal, Rewind, Rocks, Room, Shield, Shockwave, Shrink, Skin,
                    Slashes, Slices, Smash, StoneBlast, Stretch, Throw, Vanishing, Web, irises)
from entrance import Entrance, Film
from hands import (FINGERS, BloomDetector, BurstDetector, CatchDetector, CrossDetector, FlipDetector,
                   ForeheadDetector, Grip, HeartDetector, HeldHand, OpeningHand, PalmsDetector, PinchDetector,
                   PullDetector, PunchDetector, RingDetector, SaluteDetector, SignDetector, SlamDetector,
                   StiffHand, SwipeDetector, TearDetector, TempleDetector, ThrowDetector, TurningHand, TwistDetector,
                   fingers_lie, in_front, nearness, palm_length, pointing, reach, sling_ring, straightness,
                   three_fingers, web_sign, with_hands)
from smoke import Puff
from snap import ClickDetector, SnapConfirmer, SnapDetector, measure
from suits import CrystalSuit, WovenSuit
from version import VERSION

FPS = 30
RATES = 30, 15, 10  # pictures a second that the hands are looked for, also on a slow computer


def hand(gap, palm):
    """A made-up hand with the given thumb-middle gap and middle-tip-to-palm distance."""
    points = np.zeros((21, 3), np.float32)
    points[[5, 9, 13, 17]] = [(-0.2, 1, 0), (0, 1, 0), (0.2, 1, 0), (0.4, 1, 0)]
    centre = points[[0, 5, 9, 13, 17]].mean(axis=0)
    points[12] = centre + np.array([0, 0, palm])
    points[4] = points[12] + np.array([gap, 0, 0])
    return points


def play(frames, fps=FPS, places=lambda i: None):
    """Feeds (gap, palm) pairs, or None for a lost hand. Returns [(frame, saw the touch)]."""
    detector, found = SnapDetector(), []
    for i, f in enumerate(frames):
        seen = detector.update(i / fps, {} if f is None else {"Right": measure(hand(*f))}, places(i))
        if seen:
            found.append((i, seen[1]))
    return found


PRESS, UNSURE, LANDED, OPEN = (0.2, 0.95), (0.6, 1.0), (0.9, 0.45), (1.1, 1.7)


def closing(seconds, start=1.7):
    """A hand closing into a fist."""
    return [(0.9, float(p)) for p in np.linspace(start, 0.45, round(seconds * FPS))]


class Snaps(unittest.TestCase):
    def test_snap(self):
        self.assertEqual(play([OPEN] * 5 + [PRESS] * 6 + [LANDED] * 5), [(11, True)])

    def test_snap_with_blurred_frames(self):
        self.assertEqual(play([PRESS] * 6 + [None] * 4 + [LANDED] * 5), [(10, True)])

    def test_snap_in_dim_light_at_15_fps(self):
        self.assertEqual(play([PRESS] * 4 + [None] + [LANDED] * 3, fps=15), [(5, True)])

    def test_snap_when_the_touch_cannot_be_seen(self):
        self.assertEqual(play([UNSURE] * 8 + [LANDED] * 5), [(8, False)])

    def test_ordinary_gestures_do_nothing(self):
        self.assertEqual(play([PRESS] * 10 + [OPEN] * 10), [])             # letting go of a pinch
        self.assertEqual(play([OPEN] * 5 + [LANDED] * 20), [])             # grabbing something
        self.assertEqual(play(closing(0.7) + [LANDED] * 20), [])           # making a fist
        self.assertEqual(play([PRESS] * 40), [])                           # OK sign
        self.assertEqual(play([PRESS] * 6 + [None] * 20 + [LANDED] * 5), [])  # hand left view

    def test_a_hand_that_rushes_about_does_nothing(self):
        snap = [UNSURE] * 8 + [LANDED] * 5
        for pixels, counts in ((0, True), (8, True), (40, False), (90, False)):  # in each picture
            self.assertEqual(play(snap, places=lambda i: {"Right": (np.array([300 + pixels * i, 400]), 100),
                                                          "Left": (np.array([1000, 60]), 100)}),
                             [(8, False)] if counts else [], pixels)
        self.assertEqual(play(snap, places=lambda i: {  # another hand may do that
            "Right": (np.array([300, 400]), 100), "Left": (np.array([600 + 60 * i, 400]), 100)}), [(8, False)])

    def test_again_and_again(self):
        """You may snap once more right away. But when you talk with your hands, their fingers seem to whip here
        and there."""
        often = [UNSURE] * 8 + ([LANDED] * 4 + [UNSURE] * 8) * 3
        for pixels, times in ((0, [8, 20, 32]), (3, [8, 20, 32]), (12, [8])):  # in each picture
            found = play(often, places=lambda i: {"Right": (np.array([300 + pixels * i, 400]), 100)})
            self.assertEqual([i for i, _ in found], times, pixels)

    def test_thanos_sees_where_your_hand_is(self):
        from characters import Thanos
        for pixels, snaps in ((0, 1), (40, 0)):  # in each picture
            thanos, made = Thanos({"pause_seconds": 0.35, "dust_seconds": 2.5}), 0
            for i, f in enumerate([UNSURE] * 8 + [LANDED] * 5):
                points = hand(*f)
                flat = points[:, :2] * 100 + (300 + pixels * i, 300)
                made += thanos.look(i / FPS, {"Right": (points, 0.5, 0.5, flat)}, [8 / FPS], True, None) is not None
            self.assertEqual(made, snaps, pixels)

    def confirm(self, touched, clicks, need=True):
        """A snap seen at 5 seconds, with clicks at these times."""
        confirmer = SnapConfirmer()
        return any(confirmer.update(t / 30, ("Right", touched) if t == 150 else None,
                                    [c for c in clicks if c <= t / 30], need)
                   for t in range(200))

    def test_sound_must_agree(self):
        self.assertTrue(self.confirm(False, [4.96]))
        self.assertTrue(self.confirm(False, [5.05]))
        self.assertFalse(self.confirm(True, []))
        self.assertFalse(self.confirm(True, [4.8, 5.2]))

    def test_amid_typing_the_touch_must_be_seen(self):
        typing = [4.2, 4.5, 4.8, 5.01]
        self.assertFalse(self.confirm(False, typing))
        self.assertTrue(self.confirm(True, typing))

    def test_without_a_microphone_the_touch_must_be_seen(self):
        self.assertTrue(self.confirm(True, [], need=False))
        self.assertFalse(self.confirm(False, [], need=False))

    def test_real_recording(self):
        """One person's session: snapping from 87 to 215 s, then talking, waving and typing."""
        if not (Path(__file__).parent / "test-recording.csv").exists():
            self.skipTest("the recording is personal, so it isn't shared")
        detector, confirmer, clicks, frames, snaps = SnapDetector(), SnapConfirmer(), [], {}, []
        with open(Path(__file__).parent / "test-recording.csv") as file:
            for row in csv.DictReader(file):
                sizes, click = frames.setdefault(float(row["t"]), ({}, row["click"]))
                if row["hand"] != "-":
                    sizes[row["hand"]] = float(row["gap"]), float(row["palm"])
        for t, (sizes, click) in frames.items():
            if click and (not clicks or float(click) - clicks[-1] > 0.05):
                clicks.append(float(click))
            if confirmer.update(t, detector.update(t, sizes), clicks, True):
                snaps.append(t)
        snapping, talking = [t for t in snaps if 87 < t < 215], [t for t in snaps if t > 223]
        print(f"\n  recording: {len(snapping)} snaps, {len(talking)} false alarms")
        self.assertGreaterEqual(len(snapping), 19)  # the first version found 8
        self.assertEqual(talking, [])


def open_hand(turned, curl=0.0, tilt=0.0):
    """An open hand, turned this many degrees around its own length. 0 and 180 are the two sides. `curl` is how far
    the fingers are bent, or how far each of their three joints is."""
    points = np.zeros((21, 3), np.float64)
    points[1:5] = [(-0.03, -0.02, 0), (-0.05, -0.04, 0), (-0.065, -0.055, 0), (-0.08, -0.07, 0)]
    for start, x in ((5, -0.03), (9, -0.01), (13, 0.01), (17, 0.03)):
        at, angle = np.array([x, -0.09, 0.0]), 0.0
        points[start] = at
        for joint, (length, bend) in enumerate(zip((0.04, 0.025, 0.02), np.broadcast_to(curl, 3)), 1):
            angle += bend * np.pi / 2
            at = at + length * np.array([0, -np.cos(angle), np.sin(angle)])
            points[start + joint] = at
    a, b = np.radians(turned), np.radians(tilt)
    turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    lean = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    return points @ turn.T @ lean.T


def ease(t, start, seconds):
    x = np.clip((t - start) / seconds, 0, 1)
    return x * x * (3 - 2 * x)


class Flips(unittest.TestCase):
    """`motion` gives (degrees turned, x, y) at each moment, or None when the hand isn't seen."""

    def times(self, motion, fps=FPS, seconds=3.0, name=lambda t: "Right", noise=0.004, **shape):
        rng, detector, count = np.random.default_rng(5), FlipDetector(), 0
        for i in range(int(seconds * fps)):
            now = motion(i / fps)
            hands = {}
            if now:
                points = open_hand(now[0], **shape) + rng.normal(0, noise, (21, 3))
                hands = {name(i / fps): (points, now[1] + rng.normal(0, 0.002), now[2])}
            count += bool(detector.update(i / fps, hands))
        return count

    def test_a_flip_counts_once(self):
        for seconds, rates in ((0.2, RATES), (0.35, RATES), (0.5, RATES[:2])):  # with few pictures, a bit quicker
            for first, last in ((0, 180), (180, 0), (15, 170), (0, -165)):
                for fps in rates:
                    def motion(t):
                        return first + (last - first) * ease(t, 1.0, seconds), 0.7, 0.5
                    self.assertEqual(self.times(motion, fps), 1, (seconds, first, last, fps))

    def test_you_may_be_quick_and_move_your_arm(self):
        for fps in RATES:
            for way in (1, -1):
                def moves(t):  # it's a tenth of the picture wide
                    return 180 * ease(t, 1, 0.3), 0.7 + way * 0.09 * ease(t, 0.85, 0.35), 0.5

                def quick(t):  # only still for a moment
                    return 180 * ease(t, 1, 0.3), 0.7, 0.9 - 0.4 * ease(t, 0.3, 0.35)

                def too_quick(t):
                    return 180 * ease(t, 1, 0.3), 0.7, 0.9 - 0.4 * ease(t, 0.5, 0.5)
                self.assertEqual([self.times(motion, fps) for motion in (moves, quick, too_quick)], [1, 1, 0], fps)

    def test_blurred_or_renamed_during_the_turn(self):
        def motion(t):
            return None if 1.08 < t < 1.28 else (180 * ease(t, 1.0, 0.35), 0.7 + 0.03 * ease(t, 1, .35), 0.5)
        self.assertEqual(self.times(motion), 1)
        self.assertEqual(self.times(motion, name=lambda t: "Right" if t < 1.2 else "Left"), 1)

    def test_other_movements_do_nothing(self):
        cases = {
            "just holding it up": lambda t: (0, 0.7, 0.5),
            "waving": lambda t: (25 * np.sin(t * 9), 0.7 + 0.08 * np.sin(t * 9), 0.5),
            "waving with a twist": lambda t: (55 * np.sin(t * 12), 0.7 + 0.03 * np.sin(t * 12), 0.5),
            "turning it slowly": lambda t: (180 * ease(t, 0.8, 1.6), 0.7, 0.5),
            "turning without holding it up": lambda t: (180 * ease(t, 0.1, 0.3), 0.7, 0.5),
            "turning back and forth": lambda t: (90 - 90 * np.cos(t * 2 * np.pi / 0.7), 0.7, 0.5),
            "turning while it moves": lambda t: (180 * ease(t, 1, 0.3), 0.4 + 0.3 * t, 0.5),
            "only half a turn": lambda t: (100 * ease(t, 1, 0.3), 0.7, 0.5),
        }
        for what, motion in cases.items():
            for fps in RATES:
                self.assertEqual(self.times(motion, fps), 0, (what, fps))

    def test_only_an_open_upright_hand_counts(self):
        def flip(t):
            return 180 * ease(t, 1.0, 0.3), 0.7, 0.5
        self.assertEqual(self.times(flip), 1)
        self.assertEqual(self.times(flip, curl=0.7), 0)  # a fist
        self.assertEqual(self.times(flip, tilt=180), 0)  # hanging down


class Catches(unittest.TestCase):
    """`motion` gives (how closed, x, y, degrees turned) at each moment, or None if it isn't seen."""

    def times(self, motion, fps=FPS, seconds=3.0, detector=CatchDetector, name=lambda t: "Right"):
        rng, detector, count = np.random.default_rng(6), detector(), 0
        for i in range(int(seconds * fps)):
            now, hands = motion(i / fps), {}
            if now:
                closed, x, y, turned = now
                points = open_hand(turned, curl=0.95 * closed) + rng.normal(0, 0.004, (21, 3))
                hands = {name(i / fps): (points, x + rng.normal(0, 0.002), y)}
            count += bool(detector.update(i / fps, hands))
        return count

    def test_a_catch_counts_once(self):
        for seconds in (0.1, 0.25, 0.4):
            for turned in (0, 180, 25, -20):
                for fps in RATES:
                    def motion(t):
                        return ease(t, 1.0, seconds), 0.7, 0.5 + 0.05 * ease(t, 1.0, seconds), turned
                    self.assertEqual(self.times(motion, fps), 1, (seconds, turned, fps))
                    self.assertEqual(self.times(motion, fps, detector=FlipDetector), 0)

    def test_blurred_or_renamed_while_it_closes(self):
        def motion(t):
            return None if 1.05 < t < 1.25 else (ease(t, 1.0, 0.25), 0.7, 0.5, 0)
        self.assertEqual(self.times(motion), 1)
        self.assertEqual(self.times(motion, name=lambda t: "Right" if t < 1.2 else "Left"), 1)

    def test_other_movements_do_nothing(self):
        cases = {
            "just holding it up": lambda t: (0, 0.7, 0.5, 0),
            "just a fist": lambda t: (1, 0.7, 0.5, 0),
            "raising a fist": lambda t: (1, 0.7, 0.9 - 0.4 * ease(t, 0.8, 0.4), 0),
            "waving with your fingers": lambda t: (0.5 - 0.5 * np.cos(t * 2 * np.pi / 0.5), 0.7, 0.5, 0),
            "waving goodbye once": lambda t: (ease(t, 1, .15) - ease(t, 1.3, .15), 0.7, 0.5, 0),
            "closing it slowly": lambda t: (ease(t, 0.8, 1.6), 0.7, 0.5, 0),
            "closing it without holding it up": lambda t: (ease(t, 0.2, 0.2), 0.7, 0.5, 0),
            "grabbing something to the side": lambda t: (ease(t, 1, .2), 0.7 - 0.3 * ease(t, 1, .4), 0.5, 0),
            "closing it while it moves": lambda t: (ease(t, 1, 0.2), 0.4 + 0.3 * t, 0.5, 0),
            "seen from the side": lambda t: (ease(t, 1, 0.2), 0.7, 0.5, 85),
            "turning around": lambda t: (0, 0.7, 0.5, 180 * ease(t, 1, 0.3)),
        }
        for what, motion in cases.items():
            for fps in RATES:
                self.assertEqual(self.times(motion, fps), 0, (what, fps))


class Bursts(unittest.TestCase):
    """`motion` gives (how closed, x, y, degrees turned) at each moment, or None if it isn't seen."""
    times = Catches.times

    def test_a_burst_counts_once(self):
        for seconds in (0.07, 0.2, 0.3):
            for turned in (0, 180, 35, -35):
                for closed in (1, 0.75):
                    for fps in RATES:
                        def motion(t):
                            return closed * (1 - ease(t, 1, seconds)), 0.7, 0.5, turned
                        self.assertEqual(self.times(motion, fps, detector=BurstDetector), 1,
                                         (seconds, turned, closed, fps))
                        self.assertEqual(self.times(motion, fps), 0)  # that's Thor's

    def test_blurred_while_it_opens(self):
        def motion(t):
            return None if 1.03 < t < 1.2 else (1 - ease(t, 1, 0.2), 0.7, 0.5, 0)
        self.assertEqual(self.times(motion, detector=BurstDetector), 1)
        def misread(t):  # as measured: it seems to close again for a frame
            return 0.6 if 1.13 < t < 1.17 else 1 - ease(t, 1, 0.1), 0.7, 0.5, 0
        self.assertEqual(self.times(misread, detector=BurstDetector), 1)

    def test_throwing_the_hand_out_as_it_opens(self):
        def motion(t):  # as measured: raised, still for a fifth of a second, then up to a tenth further out
            return 1 - ease(t, 1, 0.15), 0.64 + 0.1 * ease(t, 1, 0.4), 0.85 - 0.35 * ease(t, 0.4, 0.4), 0
        for fps in RATES:
            self.assertEqual(self.times(motion, fps, detector=BurstDetector), 1, fps)

    def test_pointing_and_then_opening_your_hand_does_nothing(self):
        for turned in (0, 180, 35, -35):
            for closed in (0.7, 0.85, 1):
                for fps in RATES:
                    def motion(t):
                        others = closed * (1 - ease(t, 1, 0.2))
                        return {"Right": pinching(0.6, bent=(0, others, others, others), turned=turned)}
                    self.assertEqual(Pulls.counted(self, motion, fps, 3.0, BurstDetector), [],
                                     (turned, closed, fps))

    def test_other_movements_do_nothing(self):
        cases = {
            "just a fist": lambda t: (1, 0.7, 0.5, 0),
            "just an open hand": lambda t: (0, 0.7, 0.5, 0),
            "raising an open hand": lambda t: (0, 0.7, 0.9 - 0.4 * ease(t, 0.8, 0.4), 0),
            "making a fist": lambda t: (ease(t, 1, 0.2), 0.7, 0.5, 0),
            "waving with your fingers": lambda t: (0.5 - 0.5 * np.cos(t * 2 * np.pi / 0.5), 0.7, 0.5, 0),
            "opening it slowly": lambda t: (1 - ease(t, 0.8, 1.6), 0.7, 0.5, 0),
            "opening it only for a moment": lambda t: (
                1 - ease(t, 1, 0.1) + ease(t, 1.2, 0.1), 0.7, 0.5, 0),
            "opening it while it moves": lambda t: (1 - ease(t, 1, 0.2), 0.1 + 0.5 * t, 0.5, 0),
            "talking with a relaxed hand": lambda t: (0.45 - 0.45 * ease(t, 1, 0.2), 0.7, 0.5, 0),
            "closing it and opening it again": lambda t: (ease(t, 1, .1) - ease(t, 1.35, .1), 0.7, 0.5, 0),
            "throwing something": lambda t: (1 - ease(t, 1, .2), 0.7 - 0.3 * ease(t, 1, .3), 0.5, 0),
            "seen from the side": lambda t: (1 - ease(t, 1, 0.2), 0.7, 0.5, 85),
        }
        for what, motion in cases.items():
            for fps in RATES:
                self.assertEqual(self.times(motion, fps, detector=BurstDetector), 0, (what, fps))


def pinching(gap, x=0.7, y=0.5, bent=(0, 0.7, 0.7, 0.7), turned=0, tilt=0, noise=0.0):
    """A hand with this many palm lengths between the tips of its thumb and index finger."""
    points = open_hand(0)
    for finger, curl in enumerate(bent):
        rows = slice(5 + 4 * finger, 9 + 4 * finger)
        points[rows] = open_hand(0, curl=curl)[rows]
    palm = np.linalg.norm(points[9] - points[0])
    points[4] = points[8] + np.array([-0.8, 0.6, 0]) * gap * palm
    a, b = np.radians(turned), np.radians(tilt)
    turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    lean = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    points = points @ turn.T @ lean.T + np.random.default_rng(int(1000 * gap)).normal(0, noise, (21, 3))
    return points, x, y, points[:, :2] * 1100


class Pinches(unittest.TestCase):
    """`motion` gives a hand at each moment, or None if it isn't seen."""

    def times(self, motion, fps=FPS, seconds=3.0, detector=PinchDetector):
        detector, count = detector(), 0
        for i in range(int(seconds * fps)):
            hand = motion(i / fps)
            count += bool(detector.update(i / fps, {"Right": hand} if hand else {}))
        return count

    def test_a_pinch_counts_once(self):
        for seconds in (0.07, 0.2, 0.35):
            for shape in ({}, {"tilt": 60}, {"tilt": -60}, {"turned": 180}, {"turned": 40},
                          {"bent": (0.1, 0.5, 0.6, 0.6)}):
                for widest in (0.6, 1.0):
                    for fps in RATES:
                        def motion(t):
                            return pinching(widest - (widest - 0.1) * ease(t, 1, seconds), noise=0.001, **shape)
                        self.assertEqual(self.times(motion, fps), 1, (seconds, shape, widest, fps))
        for other in (CatchDetector, FlipDetector):
            self.assertEqual(self.times(motion, detector=other), 0)

    def test_while_you_are_still_raising_your_hand(self):
        def motion(t):
            return None if t < 1 else pinching(0.9 - 0.8 * ease(t, 1.35, 0.1), y=0.95 - 0.12 * ease(t, 1, 0.4))
        for fps in RATES:
            self.assertEqual(self.times(motion, fps), 1, fps)

    def test_a_missed_frame_is_no_problem(self):
        def motion(t):
            return None if 0.7 < t < 0.76 or 1.05 < t < 1.2 else pinching(0.8 - 0.7 * ease(t, 1, 0.2))
        self.assertEqual(self.times(motion), 1)

    def test_other_movements_do_nothing(self):
        close = lambda t: 0.8 - 0.7 * ease(t, 1, 0.2)
        cases = {
            "showing how small it was": lambda t: pinching(0.7),
            "fingers together all the time": lambda t: pinching(0.1),
            "opening them": lambda t: pinching(0.1 + 0.7 * ease(t, 1, 0.2)),
            "showing it smaller and smaller": lambda t: pinching(0.9 - 0.55 * ease(t, 1, 1)),
            "closing them slowly": lambda t: pinching(0.9 - 0.8 * ease(t, 0.5, 2)),
            "a pinch that opens again at once": lambda t: pinching(
                0.8 - 0.7 * ease(t, 1, 0.1) + 0.7 * ease(t, 1.15, 0.1)),
            "moving about": lambda t: pinching(close(t), x=0.2 + 0.25 * t),
            "putting the hand away": lambda t: pinching(close(t), y=0.5 + 0.4 * ease(t, 1, 0.5)),
            "an OK sign": lambda t: pinching(close(t), bent=(0, 0, 0, 0)),
            "picking something up": lambda t: pinching(close(t), bent=(0.6, 0.6, 0.6, 0.6)),
            "an open hand": lambda t: (*(hand := pinching(0.8, bent=(0, 0, 0, 0)))[:3], hand[3]),
        }
        for what, motion in cases.items():
            for fps in RATES:
                self.assertEqual(self.times(motion, fps), 0, (what, fps))


def pulling(distance, gaps=(0.1, 0.1), at=(0.5, 0.5), down=0.0, size=1100):
    """Two hands that pinch, this many palm lengths apart. `at` is where the middle is."""
    hands = {}
    for name, way, gap in (("Left", -1, gaps[0]), ("Right", 1, gaps[1])):
        points = pinching(gap)[0] * (way, 1, 1)
        flat = points[:, :2] * size
        palm = np.linalg.norm(flat[9] - flat[0])
        flat += np.multiply(at, (1280, 720)) - (flat[4] + flat[8]) / 2 \
            + way * palm / 2 * np.array([distance, down])
        hands[name] = points, flat[0, 0] / 1280, flat[0, 1] / 720, flat.astype(np.float32)
    return hands


class Pulls(unittest.TestCase):
    """`motion` gives the hands at each moment."""

    def counted(self, motion, fps=FPS, seconds=3.0, detector=PullDetector):
        detector = detector()
        return [name for i in range(int(seconds * fps)) if (name := detector.update(i / fps, motion(i / fps)))]

    def test_a_pull_counts_once_for_the_hand_that_moves_furthest(self):
        for seconds in (0.25, 0.6, 0.9):
            for size in (500, 1100, 1700):  # far from the camera, and close to it
                for lean in (-0.25, 0.25):
                    for fps in RATES:
                        def motion(t):
                            far = 0.3 + 3.8 * ease(t, 1, seconds)
                            return pulling(far, at=(0.5 + lean * far * size * 0.09 / 1280, 0.5), size=size)
                        self.assertEqual(self.counted(motion, fps), ["Right" if lean > 0 else "Left"],
                                         (seconds, size, lean, fps))

    def test_missed_frames_are_no_problem(self):
        def motion(t):
            hands = pulling(0.3 + 3.8 * ease(t, 1, 0.5))
            if 0.7 < t < 0.8 or 1.1 < t < 1.25:
                del hands["Left"]
            return {} if 0.85 < t < 0.95 else hands
        for fps in RATES:
            self.assertEqual(len(self.counted(motion, fps)), 1, fps)

    def test_other_movements_do_nothing(self):
        far = lambda t: 0.3 + 3.8 * ease(t, 1, 0.5)
        cases = {
            "holding them together": lambda t: pulling(0.3),
            "holding them apart": lambda t: pulling(3.5),
            "bringing them together": lambda t: pulling(4 - 3.7 * ease(t, 1, 0.5)),
            "pulling slowly": lambda t: pulling(0.3 + 3.8 * ease(t, 0.5, 4)),
            "opening a bag": lambda t: pulling(0.3 + 1.4 * ease(t, 1, 0.3)),
            "one hand up, one down": lambda t: pulling(0.4 * far(t), down=far(t)),
            "clapping": lambda t: pulling(2 + 1.8 * np.cos(t * 2 * np.pi / 0.5), (0.9, 0.9)),
            "only touching for a moment": lambda t: pulling(0.3 + 9 * abs(t - 1.5)),
            "letting go of one": lambda t: pulling(far(t), (0.1, 0.1 + ease(t, 1, 0.1))),
            "two open hands": lambda t: palms(0.5 + 0.1 * far(t)),
        }
        for what, motion in cases.items():
            for fps in RATES:
                self.assertEqual(self.counted(motion, fps), [], (what, fps))


def raised(down=0.0, curl=(0.95, 0.95), apart=0.36, top=0.42, size=1100, turned=(20, 160), at=0.5):
    """Both hands held up beside the head, or this many palm lengths further down."""
    hands = {}
    for name, way, turn, bent, low in zip(("Right", "Left"), (-1, 1), turned, curl, np.broadcast_to(down, 2)):
        points = open_hand(turn, bent)
        flat = points[:, :2] * size
        flat = np.float32(flat - flat[0] + ((at + way * apart / 2) * 1280, top * 720 + low * 0.09 * size))
        hands[name] = points, flat[0, 0] / 1280, flat[0, 1] / 720, flat
    return hands


def gripping(apart=1.6, y=0.72, curl=(0.95, 0.95), turned=(20, 160), lean=30, size=1100, at=0.5):
    """Two fists that hold a shirt, with their middles this many palm lengths apart. They lean towards each other."""
    hands = {}
    for name, way, turn, bent, high in zip(("Right", "Left"), (-1, 1), turned, curl, np.broadcast_to(y, 2)):
        points = open_hand(turn, bent, tilt=-way * lean)
        flat = points[:, :2] * size
        flat += (at * 1280 + way * apart * 0.0905 * size / 2, high * 720) - flat[[0, 5, 9, 13, 17]].mean(axis=0)
        hands[name] = points, flat[0, 0] / 1280, flat[0, 1] / 720, np.float32(flat)
    return hands


def arms(hands):
    """A small picture of someone who holds two fists there, or whatever the hands are."""
    picture = np.full((180, 320, 3), (128, 120, 112), np.uint8)
    cv2.rectangle(picture, (20, 24), (76, 100), (70, 90, 60), -1)  # on the wall
    cv2.ellipse(picture, (160, 165), (76, 80), 0, 0, 360, (90, 70, 60), -1)
    cv2.ellipse(picture, (160, 60), (22, 30), 0, 0, 360, (120, 150, 200), -1)
    for _, _, _, flat in hands.values():
        dots, size = np.round(flat / 4 * 8).astype(int), palm_length(flat) / 4  # in eighths of a pixel
        wrist, elbow = (tuple(int(v) for v in dots[0] + (0, 8 * low * size)) for low in (0, 2.6))
        cv2.line(picture, wrist, elbow, (105, 135, 185), max(1, round(0.6 * size)), cv2.LINE_AA, 3)
        cv2.fillConvexPoly(picture, cv2.convexHull(dots[[0, 1, 2, 5, 6, 9, 10, 13, 14, 17, 18]]), (110, 145, 200),
                           cv2.LINE_AA, 3)
        for finger in (5, 9, 13, 17):
            cv2.line(picture, *(tuple(int(v) for v in dots[finger + i]) for i in (0, 1)), (70, 95, 140),
                     max(1, round(0.08 * size)), cv2.LINE_AA, 3)
    return picture


def punching(distance, curl=(0.95, 0), turned=(20, 150), at=(0.5, 0.6), size=1500):
    """A fist at your right and an open hand at your left, whose middles are this many palm lengths apart."""
    hands = {}
    for name, way, turn, bent in (("Right", -1, turned[0], curl[0]), ("Left", 1, turned[1], curl[1])):
        points = open_hand(turn, bent)
        flat = points[:, :2] * size
        flat += (at[0] * 1280 + way * distance * 0.0905 * size / 2, at[1] * 720) - flat[
            [0, 5, 9, 13, 17]].mean(axis=0)
        hands[name] = points, flat[0, 0] / 1280, flat[0, 1] / 720, np.float32(flat)
    return hands


class Punches(unittest.TestCase):
    """`motion` gives (how far apart, how closed each hand is, which hands are recognised) at each moment, and with a
    fourth one, where they really are."""

    def times(self, motion, fps=FPS, seconds=3.0, light=lambda t: 1.0):
        rng, detector, seen = np.random.default_rng(7), PunchDetector(), []
        noise = rng.integers(0, 9, (180, 320, 3), np.uint8)
        for i in range(int(seconds * fps)):
            distance, curl, names, *there = motion(i / fps)
            there = there[0] if there else punching(distance, curl)
            hands = {name: (hand[0] + rng.normal(0, 0.003, (21, 3)), *hand[1:])
                     for name, hand in there.items() if name in names}
            picture = cv2.add(cv2.convertScaleAbs(arms(there), alpha=light(i / fps)), noise)
            hit = detector.update(i / fps, hands, picture)
            if hit:
                self.assertIn(hit, hands)
                seen.append(i / fps)
        return seen

    def test_a_punch_counts_once_just_after_it_hits(self):
        for seconds in (0.15, 0.25, 0.4):
            for curl in ((0.95, 0), (0, 0.95), (0.75, 0.2)):  # either hand, and loosely
                for fps in RATES:
                    def motion(t):
                        return 3.5 - 2.9 * ease(t, 1, seconds), curl, ("Right", "Left")
                    hits = self.times(motion, fps)
                    self.assertEqual(len(hits), 1, (seconds, curl, fps))
                    self.assertLess(hits[0] - 1 - seconds, 0.21)

    def test_hands_that_blur_or_hide_each_other(self):
        for fps in RATES[:2]:
            for hidden, until, counts in (("Right", 1.3, 1), ("Right", 2.5, 1), ("Left", 1.3, 1),
                                          ("Left", 2.5, 0)):  # one bent hand alone could also be folded hands
                def motion(t):
                    names = {"Right", "Left"} - ({hidden} if 1.12 < t < until else set())
                    return 3.5 - 2.9 * ease(t, 1, 0.2), (0.95, 0), names
                self.assertEqual(len(self.times(motion, fps, 2.4)), counts, (fps, hidden, until))

    def test_a_punch_counts_when_the_fist_is_only_recognised_before_it(self):
        """That's how it mostly is: it blurs, and then the hands hide each other."""
        for distance in (2.4, 3.5, 5):
            for fps in RATES:
                for light in (lambda t: 1.0, lambda t: 1 + 0.15 * ease(t, 1.1, 0.2), lambda t: 0.4):
                    def motion(t):
                        return distance - (distance - 0.8) * ease(t, 1, 0.18), (0.95, 0), \
                            ("Right", "Left") if t < 1.03 else ("Left",)
                    hits = self.times(motion, fps, 2.0, light)
                    self.assertEqual(len(hits), 1, (distance, fps, light(2)))
                    self.assertLess(hits[0] - 1.18, 0.26)

    def test_a_fist_that_looks_open_while_it_blurs(self):
        for fps in RATES:
            for bent in (0, 0.2):  # the open hand
                def motion(t):
                    apart = 3.5 - 2.7 * ease(t, 1, 0.2)
                    return apart, (0 if t > 1.02 else 0.95, bent), ("Right", "Left") if apart > 1.9 else ("Left",)
                self.assertEqual(len(self.times(motion, fps, 2.0)), 1, (fps, bent))

    def test_an_open_hand_that_the_fist_covers(self):
        """Its fingers can't be seen well any more, so they look bent."""
        for fps in RATES:
            for bent in (0.45, 0.6):
                def motion(t):
                    apart = 3.5 - 2.7 * ease(t, 1, 0.2)
                    return apart, (0.95, 0 if apart > 1.5 else bent), ("Right", "Left") if t < 1.05 else ("Left",)
                self.assertEqual(len(self.times(motion, fps, 2.0)), 1, (fps, bent))

    def test_a_fist_that_goes_somewhere_else_does_nothing(self):
        """From when it's no longer recognised, only the pictures tell where it went."""
        def moved(hand, x, y):
            by = np.float32([x, y]) * palm_length(hand[3])
            return hand[0], hand[1] + by[0] / 1280, hand[2] + by[1] / 720, hand[3] + by

        fist, palm = punching(3.5).values()
        beside_the_face = np.float32([800, 260]) - palm[3][[0, 5, 9, 13, 17]].mean(axis=0)
        x, y = beside_the_face / palm_length(palm[3])
        cases = {
            "it stays": lambda s: (fist, palm),
            "it goes down": lambda s: (moved(fist, 0, 4 * s), palm),
            "it goes away": lambda s: (moved(fist, -4 * s, 0), palm),
            "the open hand goes beside your face": lambda s: (moved(fist, 0, 4 * s), moved(palm, x * s, y * s)),
            "the same, but the fist stays": lambda s: (fist, moved(palm, x * s, y * s)),
            "the open hand goes to where the fist was": lambda s: (moved(fist, 0, 4 * s), moved(palm, -2.5 * s, 0)),
            "both go down": lambda s: (moved(fist, 0, 4 * s), moved(palm, 0, 4 * s)),
        }
        for what, where in cases.items():
            for fps in (*RATES, 20, 12):
                for light in (lambda t: 1.0, lambda t: 1 + 0.2 * ease(t, 1.1, 0.2)):
                    def motion(t):
                        there = dict(zip(("Right", "Left"), where(ease(t, 1, 0.25))))
                        return 0, None, ("Right", "Left") if t < 1.03 else ("Left",), there
                    self.assertEqual(self.times(motion, fps, 2.0, light), [], (what, fps, light(2)))

    def test_two_punches_count_twice(self):
        def motion(t):
            return 3.5 - 2.9 * (ease(t, 1, .2) - ease(t, 1.7, .3) + ease(t, 2.4, .2)), (0.95, 0), ("Right", "Left")
        self.assertEqual(len(self.times(motion, seconds=4)), 2)

    def test_other_movements_do_nothing(self):
        both, fist, close = ("Right", "Left"), (0.95, 0), lambda t, seconds: 3.5 - 2.9 * ease(t, 1, seconds)
        cases = {
            "a fist beside an open hand": lambda t: (3, fist, both),
            "a fist in your palm all along": lambda t: (0.6, fist, both),
            "putting a fist in your palm": lambda t: (close(t, 1.5), fist, both),
            "clapping": lambda t: (2 + 1.4 * np.cos(t * 2 * np.pi / 0.4), (0, 0.1), both),
            "clapping once": lambda t: (close(t, 0.2), (0, 0), both),
            "clapping with a loose hand": lambda t: (close(t, 0.2), (0.5, 0), both),
            "two fists that meet": lambda t: (close(t, 0.2), (0.95, 0.95), both),
            "a hand that passes the other": lambda t: (3.5 - 10 * np.clip(t - 1, 0, 0.7), fist, both),
            "a hand that isn't recognised": lambda t: (3, fist, both if t < 1.5 else ("Left",)),
            "a hand that isn't recognised as they come closer": lambda t: (
                3.5 - 0.8 * ease(t, 1, 0.5), fist, both if t < 1.4 else ("Left",)),
        }
        for what, motion in cases.items():
            for fps in (*RATES, 24, 20, 12, 8, 7):
                self.assertEqual(self.times(motion, fps), [], (what, fps))


def palms(apart=0.5, y=0.6, curl=(0, 0), turned=(0, 0), x=0.5):
    """Two open hands with their palms to the camera, or turned around by this many degrees."""
    hands = {}
    for name, way, start, turn, bent in (("Left", -1, 180, turned[0], curl[0]), ("Right", 1, 0, turned[1], curl[1])):
        points, across = open_hand(start + turn, bent), x + way * apart / 2
        hands[name] = points, across, y, np.float32(points[:, :2] * 1100 + (across * 1280, y * 720))
    return hands


class Slams(unittest.TestCase):
    """`motion` gives where your hands are at each moment."""
    detector = SlamDetector

    def times(self, motion, fps=FPS, seconds=1.4, blurs=True, seen=lambda t: True, light=lambda t: 1.0):
        """When it counts. With `blurs`, hands that move aren't recognised. While `seen` is False, none are, or not
        the ones whose names it gives."""
        rng, detector, found = np.random.default_rng(3), self.detector(), []
        noise = rng.normal(0, 4, (200, 340, 3))
        for i in range(int(seconds * fps)):
            t = i / fps
            moments = [motion(t - ago) for ago in np.linspace(0, 1 / 30, 5)]
            if all(np.array_equal(one[3], other[3]) for one, other in zip(moments[0].values(), moments[-1].values())):
                moments = moments[:1]
            hands = {}
            for name, (points, *place) in moments[0].items():
                blur = np.linalg.norm(place[2][0] - moments[-1].get(name, (points, *place))[3][0])
                if (seen(t) is True or seen(t) and name not in seen(t)) and place[1] < 1.02 \
                        and not (blurs and blur > 0.15 * palm_length(place[2])):
                    hands[name] = points + rng.normal(0, 0.003, (21, 3)), *place
            a, b = rng.integers(0, 20, 2)
            picture = np.mean([arms(moment) for moment in moments], axis=0) * light(t) + noise[a:a + 180, b:b + 320]
            picture = np.clip(picture, 0, 255).astype(np.uint8)
            if detector.update(t, hands, picture):
                found.append(t)
        return found

    def test_a_slam_counts_once_when_your_fists_are_down(self):
        for seconds in (0.15, 0.2, 0.3):
            for far, top, size in ((4.5, 0.40, 1100), (3.5, 0.50, 1100), (3, 0.45, 1500), (5, 0.35, 700)):
                for fps in RATES:
                    for blurs in (True, False):
                        found = self.times(lambda t: raised(far * ease(t, 0.5, seconds), top=top, size=size), fps,
                                           blurs=blurs)
                        self.assertEqual(len(found), 1, (seconds, far, size, fps, blurs))
                        self.assertLess(found[0] - 0.5 - seconds, 0.11 + 1 / fps, (seconds, far, size, fps, blurs))

    def test_two_slams_count_twice(self):
        def motion(t):
            return raised(4 * (ease(t, 0.5, 0.2) - ease(t, 1.1, 0.4) + ease(t, 2, 0.2)))
        for fps in RATES:
            self.assertEqual(len(self.times(motion, fps, 2.6)), 2, fps)

    def test_other_movements_do_nothing(self):
        down = lambda t, seconds=0.2, far=4: far * ease(t, 0.5, seconds)
        cases = {
            "holding them up": lambda t: raised(),
            "raising them": lambda t: raised(4 - down(t)),
            "arms that sink after cheering": lambda t: raised(down(t, 0.8)),
            "putting them down slowly": lambda t: raised(down(t, 1.5)),
            "only a bit": lambda t: raised(down(t, 0.15, 1.2)),
            "sideways": lambda t: raised(at=0.5 + 0.08 * down(t)),
            "apart": lambda t: raised(apart=0.36 + 0.12 * down(t)),
            "throwing them up": lambda t: raised(-down(t, 0.2, 3)),
            "one of them": lambda t: raised((down(t), 0)),
            "only one hand": lambda t: {"Left": raised(down(t))["Left"]},
            "open hands": lambda t: raised(down(t), (0.1, 0.1)),
            "one open hand": lambda t: raised(down(t), (0.95, 0.1)),
            "hands that held a headset": lambda t: raised(down(t, 0.25), (0.42, 0.42)),
            "putting down what you held in front of you": lambda t: raised(down(t, 0.15, 1.5), top=0.78),
        }
        for what, motion in cases.items():
            for fps in RATES:
                for blurs in (True, False):
                    self.assertEqual(self.times(motion, fps, blurs=blurs), [], (what, fps, blurs))

    def test_losing_sight_of_them_is_not_a_slam(self):
        cases = {
            "still there": (lambda t: raised(), lambda t: 1.0),
            "in changing light": (lambda t: raised(), lambda t: 1 - 0.3 * ease(t, 0.5, 0.1)),
            "sinking": (lambda t: raised(4 * ease(t, 0.5, 0.8)), lambda t: 1.0),
            "only a bit down": (lambda t: raised(1.2 * ease(t, 0.5, 0.15)), lambda t: 1.0),
            "thrown up": (lambda t: raised(-3 * ease(t, 0.5, 0.2)), lambda t: 1.0),
            "apart": (lambda t: raised(apart=0.36 + 0.3 * ease(t, 0.5, 0.2)), lambda t: 1.0),
        }
        for what, (motion, light) in cases.items():
            for fps in RATES:
                for lost in (0.5, 0.6):
                    self.assertEqual(self.times(motion, fps, seen=lambda t: t < lost, light=light), [],
                                     (what, fps, lost))


class Tears(unittest.TestCase):
    """`motion` gives where your hands are at each moment."""
    detector, times = TearDetector, Slams.times

    @staticmethod
    def tear(seconds=0.2, apart=1.6, to=6.0, **grip):
        return lambda t: gripping(apart + (to - apart) * ease(t, 0.5, seconds), **grip)

    def test_a_tear_counts_once_when_your_fists_are_apart(self):
        for seconds in (0.12, 0.2, 0.3):
            for apart, to, y, lean, size in ((1.6, 6.0, 0.72, 30, 1100), (1.1, 5.0, 0.62, 80, 1100),
                                             (2.4, 7.5, 0.80, 10, 1100), (1.6, 5.5, 0.75, 40, 2000),  # near...
                                             (1.6, 6.0, 0.66, 30, 550)):  # ...and far from the camera
                motion = self.tear(seconds, apart, to, y=y, lean=lean, size=size)
                for fps, blurs in ((30, True), (15, True), (10, True), (30, False)):
                    found = self.times(motion, fps, blurs=blurs)
                    self.assertEqual(len(found), 1, (seconds, apart, size, fps, blurs))
                    self.assertLess(found[0] - 0.5 - seconds, 0.03 + 1 / fps, (seconds, apart, size, fps, blurs))

    def test_two_tears_count_twice(self):
        def motion(t):
            return gripping(1.6 + 4.4 * (ease(t, 0.5, 0.2) - ease(t, 1.1, 0.4) + ease(t, 2, 0.2)))
        for fps in RATES:
            self.assertEqual(len(self.times(motion, fps, 2.6)), 2, fps)

    def test_one_fist_that_nobody_recognises(self):
        """In front of your chest that's often so. Then the pictures tell where it went."""
        names = "Left", "Right"
        for before in ((), *zip(names)):  # these are never seen until you tear it...
            for after in ((), *zip(names)):  # ...and these aren't afterwards
                def seen(t):
                    return (before if t < 0.5 else after) or True
                for fps in RATES[:2]:
                    for seconds in (0.15, 0.25):
                        found = self.times(self.tear(seconds), fps, seen=seen)
                        self.assertEqual(len(found), 1, (before, after, fps, seconds))
                        self.assertLess(found[0] - 0.5 - seconds, 0.2, (before, after, fps, seconds))

    OTHERS = {
        "holding it": lambda t: gripping(),
        "pulling at it slowly": lambda t: gripping(1.6 + 4.4 * ease(t, 0.3, 1.0)),
        "only a bit": lambda t: gripping(1.6 + 1.2 * ease(t, 0.5, 0.12)),
        "opening your hands": lambda t: gripping(1.6 + 4.4 * ease(t, 0.5, 0.2),
                                                 curl=(0.95 - 0.9 * ease(t, 0.5, 0.15),) * 2),
        "open hands": lambda t: gripping(1.6 + 4.4 * ease(t, 0.5, 0.2), curl=(0.1, 0.1)),
        "one hand": lambda t: {"Right": gripping(1.6 + 4.4 * ease(t, 0.5, 0.2))["Right"], "Left": gripping()["Left"]},
        "both to one side": lambda t: gripping(at=0.5 + 0.2 * ease(t, 0.5, 0.2)),
        "letting go": lambda t: gripping(1.6 + 0.8 * ease(t, 0.5, 0.25), y=0.72 + 0.4 * ease(t, 0.5, 0.25)),
        "throwing them up": lambda t: gripping(1.6 + 2.5 * ease(t, 0.5, 0.25), y=0.72 - 0.5 * ease(t, 0.5, 0.25)),
        "one up and one down": lambda t: gripping(1.6 + 2.5 * ease(t, 0.5, 0.2), y=(0.72 - 0.3 * ease(t, 0.5, 0.2),
                                                                                    0.72 + 0.2 * ease(t, 0.5, 0.2))),
        "bringing them together": lambda t: gripping(6 - 4.4 * ease(t, 0.5, 0.2)),
        "fists that were apart": lambda t: gripping(4 + 4 * ease(t, 0.5, 0.2)),
        "slamming them down": lambda t: raised(4 * ease(t, 0.5, 0.2)),
    }

    def test_other_movements_do_nothing(self):
        for what, motion in self.OTHERS.items():
            for fps, blurs in ((30, True), (15, True), (10, True), (30, False)):
                self.assertEqual(self.times(motion, fps, blurs=blurs), [], (what, fps, blurs))

    def test_other_movements_with_one_fist_that_nobody_recognises(self):
        for what in set(self.OTHERS) - {"fists that were apart"}:  # you can't know that then
            for hidden in (("Left",), ("Right",)):
                for fps, since, until in ((30, 0, 9), (15, 0.5, 9), (30, 0, 0.5)):
                    found = self.times(self.OTHERS[what], fps, seen=lambda t: hidden if since <= t < until else True)
                    self.assertEqual(found, [], (what, fps, hidden, since, until))

    def test_fists_that_look_open_at_first(self):
        """The tracker sometimes takes a fist for an open hand. Then both must be fists for sure afterwards."""
        def looks_open(motion):
            return lambda t: gripping(curl=(0.1, 0.1)) if t < 0.5 else motion(t)
        for fps in RATES[:2]:
            for seconds in (0.12, 0.2, 0.3):
                self.assertEqual(len(self.times(looks_open(self.tear(seconds)), fps)), 1, (fps, seconds))
            for hidden in (("Left",), ("Right",)):
                self.assertEqual(self.times(looks_open(self.tear()), fps, seen=lambda t: t < 0.5 or hidden), [], fps)
            for what in ("pulling at it slowly", "only a bit", "open hands", "opening your hands", "one hand",
                         "both to one side", "letting go", "throwing them up", "one up and one down"):
                self.assertEqual(self.times(looks_open(self.OTHERS[what]), fps), [], (what, fps))

    def test_hands_that_are_suddenly_somewhere_else(self):
        """No fist is that fast, so those are other hands."""
        self.assertEqual(self.times(lambda t: gripping(1.6 if t < 0.5 else 8.0), blurs=False), [])
        self.assertEqual(len(self.times(self.tear(0.12, to=8.0), blurs=False)), 1)

    def test_it_remembers_where_the_other_fist_was(self):
        """When it's only lost for a moment, nobody has to guess that."""
        for fps in RATES[:2]:
            for hidden in (("Left",), ("Right",)):
                for since in np.arange(0.4, 1.2, 0.1):
                    found = self.times(self.OTHERS["pulling at it slowly"], fps, blurs=False,
                                       seen=lambda t: hidden if since <= t < since + 0.2 else True)
                    self.assertEqual(found, [], (fps, hidden, since))

    def test_losing_sight_of_them_is_not_a_tear(self):
        for light in (lambda t: 1.0, lambda t: 1 - 0.3 * ease(t, 0.5, 0.1)):
            for lost in (0.5, 0.6):
                for motion in (self.OTHERS["holding it"], self.OTHERS["letting go"]):
                    self.assertEqual(self.times(motion, seen=lambda t: t < lost, light=light), [])


def fist(x=0.72, y=0.5, curl=0.95, turned=20, tilt=0, size=1100):
    """One hand, with its middle at this place in the picture."""
    points = open_hand(turned, curl, tilt)
    flat = points[:, :2] * size
    flat = np.float32(flat - flat[[0, 5, 9, 13, 17]].mean(axis=0) + (x * 1280, y * 720))
    return points, flat[0, 0] / 1280, flat[0, 1] / 720, flat


def swiping(seconds=0.2, start=(0.72, 0.5), to=(0.28, 0.55), name="Right", **how):
    """It's held up for half a second, and then swiped from one place to the other."""
    def motion(t):
        x, y = np.add(start, np.subtract(to, start) * ease(t, 0.5, seconds))
        return {name: fist(x, y, **how)}
    return motion


class Swipes(unittest.TestCase):
    """`motion` gives where your hands are at each moment. Your head is in the middle of the picture."""
    detector, times = SwipeDetector, Slams.times
    WAYS = (((0.72, 0.50), (0.28, 0.55)), ((0.28, 0.50), (0.72, 0.50)),  # across in front of you, either way...
            ((0.68, 0.35), (0.30, 0.68)), ((0.30, 0.68), (0.68, 0.35)))  # ...and diagonally

    def test_a_swipe_counts_once_when_it_ends(self):
        for start, to in self.WAYS:
            for seconds, size in ((0.12, 1100), (0.2, 700), (0.2, 1500), (0.3, 1100)):
                for fps, blurs in ((30, True), (15, True), (10, True), (30, False)):
                    found = self.times(swiping(seconds, start, to, size=size), fps, blurs=blurs, seconds=1.1)
                    self.assertEqual(len(found), 1, (start, seconds, size, fps, blurs))
                    self.assertLess(found[0] - 0.5 - seconds, 0.06 + 1 / fps, (start, seconds, size, fps, blurs))

    def test_a_fist_that_nobody_recognises_afterwards(self):
        """At the edge of the picture that's often so. Then the pictures tell where it went."""
        for start, to in self.WAYS:
            for seconds in (0.12, 0.2, 0.3):
                for fps in (30, 20):
                    found = self.times(swiping(seconds, start, to), fps, seen=lambda t: t < 0.5, seconds=1.1)
                    self.assertEqual(len(found), 1, (start, to, seconds, fps))
                    self.assertLess(found[0] - 0.5 - seconds, 0.2, (start, to, seconds, fps))

    def test_a_fist_that_leaves_the_picture(self):
        for start, to in (((0.6, 0.5), (-0.1, 0.5)), ((0.4, 0.45), (1.1, 0.6)), ((0.6, 0.6), (0.0, 0.3)),
                          ((0.45, 0.5), (-0.1, 0.6))):  # the last one goes only out to one side
            for seconds in (0.2, 0.25, 0.3):
                for size in (900, 1500):
                    found = self.times(swiping(seconds, start, to, size=size), seen=lambda t: t < 0.5, seconds=1.1)
                    self.assertEqual(len(found), 1, (start, to, seconds, size))
                    self.assertLess(found[0] - 0.5 - seconds, 0.1, (start, to, seconds, size))

    def test_two_swipes_count_twice(self):
        def motion(t):
            return {"Right": fist(0.72 - 0.44 * (ease(t, 0.5, 0.2) - ease(t, 1.5, 0.2)))}
        for fps in RATES:
            self.assertEqual(len(self.times(motion, fps, 2.2)), 2, fps)

    OTHERS = {
        "holding it up": lambda t: {"Right": fist()},
        "raising it": lambda t: {"Right": fist(0.72, 1.0 - 0.5 * ease(t, 0.5, 0.2))},
        "lowering it": lambda t: {"Right": fist(0.72, 0.5 + 0.55 * ease(t, 0.5, 0.2))},
        "lowering it to one side": lambda t: {
            "Right": fist(0.72 - 0.2 * ease(t, 0.5, 0.2), 0.5 + 0.5 * ease(t, 0.5, 0.2))},
        "slowly": swiping(0.9),
        "only a bit": swiping(0.12, (0.58, 0.5), (0.42, 0.5)),
        "out to its own side": swiping(0.35, (0.66, 0.6), (0.92, 0.7)),
        "an open hand": swiping(curl=0.1),
        "a hand that opens": lambda t: {"Right": fist(0.72 - 0.44 * ease(t, 0.5, 0.2),
                                                      curl=0.95 - 0.9 * ease(t, 0.5, 0.15))},
        "waving with a fist": lambda t: {"Right": fist(0.5 + 0.1 * np.cos(t * 2 * np.pi / 0.5))},
        "shaking a fist": lambda t: {"Right": fist(0.72 + 0.05 * np.sin(t * 2 * np.pi / 0.25))},
        "a fist that lies on the table": swiping(start=(0.72, 0.95), to=(0.28, 0.95)),
        "two fists that change places": lambda t: {
            "Right": fist(0.7 - 0.4 * ease(t, 0.5, 0.2), 0.45), "Left": fist(0.3 + 0.4 * ease(t, 0.5, 0.2), 0.6)},
        "one goes down, and the other one comes": lambda t: {
            "Right": fist(0.72, 0.5 + 0.7 * ease(t, 0.5, 0.2)), "Left": fist(0.28, 1.2 - 0.7 * ease(t, 0.5, 0.2))},
        "a boxer who cheers": lambda t: {"Right": fist(0.40 - 0.2 * ease(t, 0.5, 0.2), 0.5 - 0.3 * ease(t, 0.5, 0.2)),
                                         "Left": fist(0.60 + 0.2 * ease(t, 0.5, 0.2), 0.5 - 0.3 * ease(t, 0.5, 0.2))},
        "slamming them down": lambda t: raised(4 * ease(t, 0.5, 0.2)),
        "tearing your shirt open": Tears.tear(),
    }

    def test_other_movements_do_nothing(self):
        for what, motion in self.OTHERS.items():
            for fps, blurs in ((30, True), (15, True), (10, True), (30, False)):
                self.assertEqual(self.times(motion, fps, blurs=blurs), [], (what, fps, blurs))

    def test_losing_sight_of_it_is_not_a_swipe(self):
        for what in ("holding it up", "lowering it", "lowering it to one side", "slowly", "only a bit",
                     "out to its own side", "shaking a fist"):
            for light in (lambda t: 1.0, lambda t: 1 - 0.3 * ease(t, 0.5, 0.1)):
                for fps in RATES:
                    for lost in (0.5, 0.6):
                        found = self.times(self.OTHERS[what], fps, seen=lambda t: t < lost, light=light)
                        self.assertEqual(found, [], (what, fps, lost, light(1)))

    def test_the_other_hand_can_rest_in_the_picture(self):
        for resting in (fist(0.15, 0.85), fist(0.5, 0.85, curl=0.3), fist(0.88, 0.8)):
            for start, to in self.WAYS:
                for fps in RATES[:2]:
                    motion = lambda t: {**swiping(0.2, start, to)(t), "Left": resting}
                    self.assertEqual(len(self.times(motion, fps)), 1, (resting[1], start, fps))

    def test_two_hands_cannot_be_mixed_up(self):
        """If the names are swapped, or one of them is only found after the other one is lost."""
        both = {"Right": fist(0.72, 0.5), "Left": fist(0.28, 0.5)}
        for fps in RATES:
            for blurs in (True, False):
                for first, then in (("Left", "Right"), ("Right", "Left")):  # that one is missing
                    seen = lambda t: {first} if t < 0.5 else {then}
                    self.assertEqual(self.times(lambda t: both, fps, seen=seen, blurs=blurs), [], (fps, blurs))
        self.assertEqual(self.times(lambda t: dict(zip(both, list(both.values())[::1 if t < 0.5 else -1]))), [])

    def test_a_fist_that_is_suddenly_somewhere_else(self):
        """No fist is that fast, so that's something else."""
        self.assertEqual(self.times(lambda t: {"Right": fist(0.72 if t < 0.5 else 0.28, size=500)}, blurs=False), [])

    def test_it_tells_where_the_fist_went(self):
        for start, to in self.WAYS:
            for seen in (lambda t: True, lambda t: t < 0.5):
                kept = []

                def remember(*how):
                    kept.append(SwipeDetector(*how))
                    return kept[-1]
                with mock.patch.object(self, "detector", remember):
                    self.assertEqual(len(self.times(swiping(0.2, start, to), seen=seen)), 1)
                where = kept[0].path / (1280, 720)
                np.testing.assert_allclose(where[0], start, atol=0.02)
                np.testing.assert_allclose(where[1][0], to[0], atol=0.05)
                np.testing.assert_allclose(where[1][1], to[1], atol=0.02 if seen(9) else 0.25)

    def facing(self, motion, fps=FPS, nose=640, **how):
        """When it counts if your face is seen too, now and then."""
        face = np.float32([(nose - 40, 230), (nose + 40, 230), (nose, 262), (nose, 300), (nose - 80, 250),
                           (nose + 80, 250)])
        detector = SwipeDetector()
        detector.update = mock.Mock(side_effect=lambda t, hands, frame, do=detector.update: do(
            t, hands, frame, face if round(t * fps) % 3 == 0 else None))
        with mock.patch.object(self, "detector", lambda: detector):
            return self.times(motion, fps, **how)

    def test_across_means_past_your_nose(self):
        """So the same swipe that counts in front of you doesn't if you sit further to one side."""
        swipe, slower = swiping(0.18, (0.62, 0.5), (0.36, 0.5)), swiping(0.24, (0.62, 0.5), (0.36, 0.5))
        for nose, counts in ((640, 1), (600, 1), (1000, 0), (300, 0)):
            for motion in (swipe, slower):
                for fps in RATES[:2]:
                    self.assertEqual(len(self.facing(motion, fps, nose)), counts, (nose, fps))

    def test_a_slash_from_beside_your_head_may_end_in_front_of_you(self):
        for (x, y), (to_x, to_y), seconds, counts, what in (
                ((0.77, 0.30), (0.49, 0.60), 0.2, 1, "a slash"), ((0.80, 0.25), (0.45, 0.62), 0.4, 1, "slower"),
                ((0.80, 0.25), (0.48, 0.42), 0.3, 1, "nearly level"),
                ((0.77, 0.30), (0.49, 0.60), 0.9, 0, "much too slow"),
                ((0.77, 0.30), (0.56, 0.95), 0.2, 0, "lowering it"),
                ((0.77, 0.30), (0.55, 0.55), 0.2, 0, "it doesn't get there"),
                ((0.80, 0.80), (0.50, 0.82), 0.3, 0, "from the mouse to the keyboard"),
                ((0.60, 0.20), (0.49, 0.66), 0.2, 0, "from your ear to your chest")):
            for way in (1, -1):  # with either hand
                start, to = ((0.5 + way * (place - 0.5), high) for place, high in ((x, y), (to_x, to_y)))
                for fps, blurs in ((30, True), (15, True), (30, False)):
                    self.assertEqual(len(self.facing(swiping(seconds, start, to), fps, blurs=blurs)), counts,
                                     (what, way, fps, blurs))

    def test_a_tiny_hand_is_not_there(self):
        """Now and then your mouth looks like one, or something with fingers that are much too long."""
        long = fist(0.5, 0.42, curl=0, size=700)
        long[-1][[8, 12, 16, 20]] += (0, -220)
        self.assertGreater(reach(long[-1]), SwipeDetector.LONGEST)
        for odd in (fist(0.5, 0.42, size=400), fist(0.5, 0.39, size=900), long):
            for swipe in (swiping(), swiping(0.2, (0.77, 0.30), (0.40, 0.60))):
                for fps in RATES[:2]:
                    def motion(t):
                        there = {"Left": odd} if t < 0.52 and round(t * fps) % 3 else {}
                        return {**swipe(t), **there}
                    self.assertEqual(len(self.facing(motion, fps)), 1, fps)

    def test_a_hand_that_seems_tiny_for_a_moment(self):
        """It's still there, so it isn't the end of a swipe when it's seen well again, and the other hand isn't."""
        for way in (1, -1):
            for fps in RATES:
                detector = SwipeDetector()

                def update(t, hands, *others, do=detector.update):
                    if 0.2 < t < 0.6 and "Left" in hands:
                        points, x, y, flat = hands["Left"]
                        hands["Left"] = points, x, y, flat[9] + 0.3 * (flat - flat[9])
                    return do(t, {name: hand for name, hand in hands.items() if name == "Left" or t < 0.6}, *others)

                def motion(t):
                    late = ease(t, 0.45, 0.2)
                    return {"Right": fist(0.5 + way * (0.24 - 0.2 * late), 0.60 - 0.10 * late),
                            "Left": fist(0.5 - way * 0.25, 0.62 + 0.16 * late)}
                detector.update = update
                with mock.patch.object(self, "detector", lambda: detector):
                    self.assertEqual(self.times(motion, fps), [], (way, fps))

    def test_in_a_dark_room(self):
        def dark(hands, draw=arms):
            return (0.2 * draw(hands)).astype(np.uint8)
        with mock.patch(f"{__name__}.arms", dark):
            for start, to in self.WAYS:
                for seen in (lambda t: True, lambda t: t < 0.5):
                    self.assertEqual(len(self.times(swiping(0.2, start, to), seen=seen, seconds=1.1)), 1, start)
            for what in ("lowering it", "lowering it to one side", "out to its own side", "shaking a fist"):
                self.assertEqual(self.times(self.OTHERS[what], seen=lambda t: t < 0.5), [], what)

    def test_folding_your_hands(self):
        """One comes from the side, and when both meet, only the other one can be seen."""
        def motion(t):
            late = ease(t, 0.5, 0.25)
            return {"Right": fist(0.82 - 0.27 * late, 0.55), "Left": fist(0.18 + 0.27 * late, 0.58)}
        for fps in RATES:
            for blurs in (True, False):
                for lost in (0.6, 0.65, 0.7, 0.76):
                    seen = lambda t: True if t < lost else {"Right"}
                    self.assertEqual(self.facing(motion, fps, seen=seen, blurs=blurs), [], (fps, blurs, lost))

    def test_a_wall_that_is_nearly_as_bright_as_a_hand(self):
        def bright(hands, draw=arms):
            picture = draw(hands)
            picture[np.all(picture == (128, 120, 112), axis=2)] = 107, 139, 193
            return picture
        with mock.patch(f"{__name__}.arms", bright):
            for fps in RATES[:2]:
                for seen in (lambda t: True, lambda t: not 0.53 < t < 0.67):  # or it's lost on its way
                    self.assertEqual(len(self.facing(swiping(0.3), fps, seen=seen, blurs=False)), 1, fps)


class Palms(unittest.TestCase):
    """`motion` gives the hands at each moment."""
    counted = Pulls.counted

    def test_two_palms_count_once(self):
        for turned in ((0, 0), (30, -30), (-40, 20)):
            for fps in RATES:
                def motion(t):
                    return palms(y=1.0 - 0.4 * ease(t, 0.5, 0.4), turned=turned) if t > 0.5 else {}
                self.assertEqual(len(self.counted(motion, fps, detector=PalmsDetector)), 1, (turned, fps))
        def flickering(t):
            return {} if t < 0.5 or 0.8 < t < 0.95 else palms()
        self.assertEqual(len(self.counted(flickering, detector=PalmsDetector)), 1)

    def test_they_must_have_been_away_before_it_counts_again(self):
        for gap, times in ((0.1, 1), (0.5, 2)):
            def motion(t):
                return {} if t < 0.5 or 2 < t < 2 + gap else palms()
            self.assertEqual(len(self.counted(motion, seconds=4, detector=PalmsDetector)), times, gap)

    def test_other_movements_do_nothing(self):
        cases = {
            "one palm": lambda t: {"Right": palms()["Right"]},
            "the backs of both hands": lambda t: palms(turned=(180, 180)),
            "one palm and one back": lambda t: palms(turned=(0, 180)),
            "a fist and a palm": lambda t: palms(curl=(1, 0)),
            "waving with both hands": lambda t: palms(x=0.5 + 0.1 * np.sin(t * 2 * np.pi / 0.8)),
            "only for a moment": lambda t: palms() if t < 0.9 else {},
            "about to clap": lambda t: palms(0.3, turned=(85, -85)),
            "raising both arms": lambda t: palms(y=1.2 - 0.4 * t),
            "seen as the same hand twice": lambda t: palms(0.05),
        }
        for what, motion in cases.items():
            for fps in RATES:
                self.assertEqual(self.counted(lambda t: motion(t) if t > 0.5 else {}, fps,
                                              detector=PalmsDetector), [], (what, fps))


def crossing(lean=38, apart=4.2, x=0.5, y=0.6, curl=(0.8, 0.8), size=(900, 900), higher=0.0):
    """Arms that are crossed in front of the chest: two fists this many palm lengths apart, each leaning outwards by
    this many degrees."""
    hands = {}
    for way, name in ((-1, "Left"), (1, "Right")):
        one = max(0, way)
        points = open_hand((20, 160)[one], curl[one], way * (np.broadcast_to(lean, 2)[one] - 6))  # as the knuckle does
        flat, palm = points[:, :2] * size[one], 0.09 * size[one]
        flat += np.array([x * 1280 + way * apart * palm / 2, y * 720 - higher * palm * one]) - flat[9]
        hands[name] = points, flat[0, 0] / 1280, flat[0, 1] / 720, np.float32(flat)
    return hands


class Crosses(unittest.TestCase):
    """`motion` gives the hands at each moment."""

    def counted(self, motion, fps=FPS, seconds=3.0):
        return Pulls.counted(self, motion, fps, seconds, CrossDetector)

    def test_crossed_arms_count_once(self):
        for lean, apart, size in ((38, 4.2, 900), (55, 3, 900), (25, 3.5, 900), (40, 2.5, 500), (35, 5, 1400),
                                  ((30, 50), 4, 900)):
            for fps in RATES:
                def motion(t):
                    return crossing(lean, apart, y=1 - 0.4 * ease(t, 0.6, 0.3), size=(size, 0.8 * size)
                                    ) if t > 0.6 else {}
                self.assertEqual(len(self.counted(motion, fps)), 1, (lean, apart, size, fps))

    def test_it_is_enough_to_see_each_fist_now_and_then(self):
        for fps, one, other in ((30, 3, 1), (30, 4, 3), (30, 5, 4), (15, 2, 3), (10, 2, 1), (10, 2, 2)):
            def motion(t):
                look = round(t * fps)
                return {name: hand for name, hand in crossing().items()
                        if t > 0.6 and look % (one if name == "Left" else other) == 0}
            self.assertEqual(len(self.counted(motion, fps)), 1, (fps, one, other))

    def test_loose_fists_and_only_one_that_looks_open_are_fine(self):
        for curl in ((0.65, 0.65), (0.95, 0.55), (0.6, 0.8)):
            for fps in RATES:
                self.assertEqual(len(self.counted(lambda t: crossing(curl=curl) if t > 0.6 else {}, fps)), 1,
                                 (curl, fps))

    def test_they_must_have_been_away_before_it_counts_again(self):
        for gap, times in ((0.2, 1), (1.2, 2)):
            def motion(t):
                return {} if t < 0.6 or 2 < t < 2 + gap else crossing()
            for fps in RATES:
                self.assertEqual(len(self.counted(motion, fps, 4.5)), times, (gap, fps))

    def test_other_hands_do_nothing(self):
        cases = {
            "a boxer's fists": lambda t: crossing(-15, 2.5),
            "fists straight up": lambda t: crossing(3),
            "cheering": lambda t: crossing(25, 9, y=0.3),
            "arms spread wide": lambda t: crossing(60, 11),
            "fists that point down": lambda t: crossing(130),
            "open hands on your shoulders": lambda t: crossing(curl=(0, 0)),
            "one of them looks closed": lambda t: crossing(curl=(0.1, 0.65)),
            "hugging loosely": lambda t: crossing(curl=(0.4, 0.4)),
            "putting on headphones": lambda t: crossing(10 + 30 * ease(t, 0.8, 0.4), curl=(0.4, 0.8)),
            "leaning the same way": lambda t: crossing((-38, 38)),
            "one fist": lambda t: {"Left": crossing()["Left"]},
            "one much higher": lambda t: crossing(higher=2.5),
            "one much nearer": lambda t: crossing(size=(500, 1300)),
            "moving": lambda t: crossing(x=0.5 + 0.12 * np.sin(t * 2 * np.pi / 0.8)),
            "spreading your arms": lambda t: crossing(40, 1.5 + 7 * ease(t, 1, 0.7)) if t > 1 else {},
            "only for a moment": lambda t: crossing() if t < 0.78 else {},
        }
        for what, motion in cases.items():
            for fps in RATES:
                self.assertEqual(self.counted(lambda t: motion(t) if t > 0.55 else {}, fps), [], (what, fps))


# The right half of a heart, in palm lengths from the middle between the index fingers' tips
HALF = np.float32([(1.28, 0.38), (0.95, 0.62), (0.65, 0.80), (0.35, 0.86), (0.03, 0.82),
                   (0.48, -0.10), (0.30, -0.21), (0.14, -0.12), (0.05, 0.00), (0.53, -0.28), (0.33, -0.40),
                   (0.15, -0.28), (0.06, -0.12), (0.62, -0.35), (0.42, -0.48), (0.22, -0.38), (0.10, -0.20),
                   (0.75, -0.38), (0.55, -0.50), (0.38, -0.42), (0.25, -0.28)])

# What the hand on the right looks like when both of them do something else
NO_HEARTS = {
    "fingertips together": [
        (1.15, 1.65), (0.78, 1.46), (0.66, 1.18), (0.61, 0.98), (0.55, 0.8), (0.81, 0.71), (0.54, 0.37),
        (0.31, 0.16), (0.11, 0), (0.87, 0.68), (0.56, 0.31), (0.31, 0.07), (0.07, -0.1), (0.9, 0.69), (0.6, 0.32),
        (0.34, 0.09), (0.11, -0.07), (0.9, 0.72), (0.65, 0.4), (0.44, 0.22), (0.26, 0.08)],
    "...with the elbows out": [
        (1.64, 0.95), (1.28, 0.99), (1.01, 0.98), (0.74, 1.08), (0.47, 1.19), (0.98, 0.22), (0.56, 0.03),
        (0.23, -0.02), (-0.03, 0), (1.03, 0.15), (0.52, -0.04), (0.16, -0.06), (-0.1, -0.02), (1.06, 0.15),
        (0.6, -0.05), (0.27, -0.07), (0.01, -0.03), (1.06, 0.19), (0.71, 0.02), (0.44, 0), (0.22, 0.01)],
    "folded hands": [
        (1.14, 0.69), (0.96, 0.28), (0.65, 0.02), (0.29, -0.02), (0.02, 0.06), (0.62, -0.11), (0.07, -0.1),
        (-0.24, -0.04), (-0.41, 0), (0.6, 0.14), (0.02, 0.13), (-0.26, 0.19), (-0.41, 0.24), (0.57, 0.42),
        (0.01, 0.39), (-0.24, 0.44), (-0.38, 0.47), (0.53, 0.72), (0.06, 0.67), (-0.16, 0.69), (-0.31, 0.71)],
    "holding a mug": [
        (1.85, 0.71), (1.7, 0.32), (1.43, 0.01), (1.29, -0.25), (1.26, -0.48), (1.02, 0.07), (0.52, -0.01),
        (0.21, -0.01), (-0.04, 0), (0.95, 0.3), (0.41, 0.24), (0.07, 0.25), (-0.19, 0.27), (0.94, 0.58),
        (0.4, 0.51), (0.06, 0.52), (-0.19, 0.54), (0.97, 0.88), (0.53, 0.81), (0.25, 0.81), (0.02, 0.83)],
    "both hands around a cup": [
        (1.15, 0.95), (0.95, 0.75), (0.7, 0.6), (0.42, 0.5), (0.17, 0.42), (0.62, 0), (0.36, -0.02), (0.22, 0),
        (0.15, 0.02), (0.72, 0.05), (0.4, 0.12), (0.15, 0.15), (0, 0.17), (0.8, 0.15), (0.45, 0.3), (0.2, 0.33),
        (0.05, 0.35), (0.9, 0.3), (0.6, 0.48), (0.4, 0.5), (0.25, 0.5)],
    "...with bent fingers": [
        (1.15, 0.95), (0.95, 0.75), (0.7, 0.58), (0.4, 0.46), (0.15, 0.36), (0.62, 0), (0.4, -0.16), (0.24, -0.1),
        (-0.3, 0.04), (0.72, 0.05), (0.4, 0.05), (0.1, 0.1), (-0.1, 0.17), (0.8, 0.15), (0.45, 0.25), (0.15, 0.3),
        (0, 0.35), (0.9, 0.3), (0.6, 0.45), (0.4, 0.48), (0.25, 0.5)],
}


def hearted(x=0.5, y=0.55, apart=0.0, size=90, lean=0.0, half=HALF, higher=0.0):
    """Both hands make a heart. Their tips are `apart` palm lengths, and it leans by this many degrees."""
    c, s, hands = np.cos(np.radians(lean)), np.sin(np.radians(lean)), {}
    for way, name in ((-1, "Left"), (1, "Right")):
        points = (half + (apart / 2, -higher * max(0, way))) * (way, 1)
        flat = np.float32(points @ [[c, s], [-s, c]] * size + (x * 1280, y * 720))
        hands[name] = np.zeros((21, 3), np.float32), flat[0, 0] / 1280, flat[0, 1] / 720, flat
    return hands


class Hearts(unittest.TestCase):
    """`motion` gives the hands at each moment."""

    def counted(self, motion, fps=FPS, seconds=3.0):
        return Pulls.counted(self, motion, fps, seconds, HeartDetector)

    def coming(self, t, **how):
        """Your hands come up, meet, and stay there."""
        late = ease(t, 0.6, 0.35)
        return hearted(**{"apart": 3 * (1 - late), "y": 1.1 - 0.55 * late, **how}) if t > 0.6 else {}

    def test_a_heart_counts_once(self):
        flat, deep, straight = HALF.copy(), HALF * (1, 1.3), HALF.copy()
        flat[4], straight[6:9] = (0.35, 0.45), [(0.35, -0.12), (0.22, -0.14), (0.05, -0.16)]
        for how in ({}, {"size": 45}, {"size": 180}, {"lean": 18}, {"lean": -18}, {"higher": 0.5}, {"x": 0.2, "y": 0.3},
                    {"half": flat}, {"half": deep}, {"half": straight}, {"half": HALF * (0.85, 1)}):
            for fps in RATES:
                self.assertEqual(len(self.counted(lambda t: self.coming(t, **how), fps)), 1, (how, fps))
        for apart in (0.3, 0.5):  # they needn't touch
            for fps in RATES:
                self.assertEqual(len(self.counted(lambda t: hearted(apart=apart) if t > 0.6 else {}, fps)), 1,
                                 (apart, fps))

    def test_one_hand_may_get_lost_when_they_touch(self):
        """The one that's left often moves a bit then."""
        for fps in RATES:
            for left in ("Left", "Right"):
                def motion(t):
                    hands = hearted() if t > 0.6 else {}
                    if t < 0.6 + 4.5 / fps:
                        return hands
                    points, x, y, flat = hands[left]
                    return {left: (points, x, y, flat + (12, 15))}
                self.assertEqual(len(self.counted(motion, fps)), 1, (fps, left))

            def motion(t):  # now and then it's the other one, or none of them
                hands, look = hearted() if t > 0.6 else {}, round(t * fps)
                return {name: hands[name] for name in hands if look % 6 != (1 if name == "Left" else 4)}
            self.assertEqual(len(self.counted(motion, fps)), 1, fps)

    def test_it_must_have_been_away_before_it_counts_again(self):
        for gap, times in ((0.2, 1), (1.4, 2)):
            for fps in RATES:
                motion = lambda t: {} if t < 0.6 or 2 < t < 2 + gap else hearted()
                self.assertEqual(len(self.counted(motion, fps, 4.8)), times, (gap, fps))

    def test_other_hands_do_nothing(self):
        bumped, straight, pinch = (HALF.copy() for _ in range(3))
        bumped[:9] = [(1.1, 0), (0.95, 0.12), (0.7, 0.15), (0.4, 0.1), (0.1, 0.03),
                      (0.15, -0.38), (0.05, -0.1), (0.2, 0.02), (0.25, 0)]
        straight[:10] = [(1.75, 0.12), (1.45, 0.35), (1.1, 0.5), (0.75, 0.55), (0.45, 0.55), (0.78, -0.02),
                         (0.5, -0.05), (0.28, -0.04), (0.05, 0), (0.77, 0.08)]
        pinch[1:5] = [(0.95, 0.1), (0.6, 0.02), (0.3, 0.02), (0.08, 0.02)]
        cases = {
            **{what: lambda t, half=np.float32(half): hearted(half=half) for what, half in NO_HEARTS.items()},
            "bumping your fists": lambda t: hearted(half=bumped),
            "hands that point at each other": lambda t: hearted(half=straight),
            "opening a bag": lambda t: hearted(half=pinch),
            "half a heart": lambda t: {"Left": hearted()["Left"]},
            "too far apart": lambda t: hearted(apart=1.6),
            "one much higher": lambda t: hearted(higher=1.3),
            "upside down": lambda t: hearted(lean=180),
            "moving": lambda t: hearted(x=0.5 + 0.12 * np.sin(t * 2 * np.pi / 0.8)),
            "clapping": lambda t: hearted(apart=2 + 2 * np.cos(t * 2 * np.pi / 0.5)),
            "only for a moment": lambda t: hearted() if t < 0.85 else {},
            "gone after a moment": lambda t: hearted() if t < 0.75 else {"Left": hearted(y=0.8)["Left"]},
            "crossed arms": lambda t: crossing(),
            "a punch into your palm": lambda t: punching(0.2),
            "open palms": lambda t: palms(),
        }
        for what, motion in cases.items():
            for fps in RATES:
                self.assertEqual(self.counted(lambda t: motion(t) if t > 0.55 else {}, fps), [], (what, fps))


def signing(bent=(0, 0.95, 0.95, 0), x=0.7, y=0.5, **how):
    """One hand with its index, middle, ring and little finger bent this much."""
    return {"Right": pinching(0.6, x, y, bent=bent, **how)}


class Signs(unittest.TestCase):
    """`motion` gives the hands at each moment."""
    FOLDED = (1, 0.5, 0.5)  # as measured: a finger that lies on the palm is mostly bent at its knuckle

    def counted(self, motion, fps=FPS, seconds=3.0, sign=web_sign, hold=0.4):
        return Pulls.counted(self, motion, fps, seconds, lambda: SignDetector(sign, hold))

    def test_the_sign_counts_once_from_every_side(self):
        self.assertGreater(straightness(open_hand(0, curl=self.FOLDED), FINGERS[1]), 0.8)  # so that isn't the test
        for turned, tilt in ((0, 0), (180, 0), (40, -25), (-150, 30), (70, 15)):
            for bent in ((0, 0.95, 0.95, 0), (0.15, 0.7, 0.8, 0.2), (0, self.FOLDED, self.FOLDED, 0),
                         (0.2, self.FOLDED, self.FOLDED, 0.1)):
                for fps in RATES:
                    def motion(t):
                        return signing(bent, y=1 - 0.4 * ease(t, 0.5, 0.4), turned=turned, tilt=tilt,
                                       noise=0.003) if t > 0.5 else {}
                    self.assertEqual(self.counted(motion, fps), ["Right"], (turned, tilt, bent, fps))
        self.assertEqual(len(self.counted(lambda t: {} if t < 0.5 or 0.7 < t < 0.85 else signing())), 1)

    def test_it_must_have_been_away_before_it_counts_again(self):
        for gap, times in ((0.1, 1), (0.5, 2)):
            def motion(t):
                return {} if t < 0.5 or 2 < t < 2 + gap else signing()
            self.assertEqual(len(self.counted(motion, seconds=4)), times, gap)

    def test_other_hands_do_nothing(self):
        cases = {
            "open": (0, 0, 0, 0), "relaxed": (0.3, 0.35, 0.4, 0.4), "a fist": (1, 1, 1, 1),
            "around a cup": (0.5, 0.5, 0.5, 0.4), "pointing": (0, 1, 1, 1), "two fingers": (0, 0, 1, 1),
            "three fingers": (0, 0, 0, 1), "the little finger": (1, 1, 1, 0), "one bent finger": (0, 1, 0, 0),
            "bent fingertips": (0, (0, 0.6, 0.6), (0, 0.6, 0.6), 0), "all folded": (self.FOLDED,) * 4,
        }
        for what, bent in cases.items():
            for turned in (0, 60, 180):
                self.assertEqual(self.counted(lambda t: signing(bent, turned=turned) if t > 0.5 else {}), [],
                                 (what, turned))
        for what, motion in {"only for a moment": lambda t: signing() if 0.5 < t < 0.8 else {},
                             "waving it": lambda t: signing(x=0.5 + 0.1 * np.sin(t * 2 * np.pi / 0.8))}.items():
            for fps in RATES:
                self.assertEqual(self.counted(lambda t: motion(t) if t > 0.5 else {}, fps), [], (what, fps))

    def test_three_fingers_count_once_and_need_the_thumb(self):
        three = (0, 0, 0.95, 0.95)
        counted = lambda motion, fps=FPS: self.counted(motion, fps, 3.4, three_fingers, 0.8)
        for turned, tilt in ((0, 0), (180, 0), (40, -25), (-150, 30), (70, 15)):
            for fps in RATES:
                def motion(t):
                    return signing(three, turned=turned, tilt=tilt, noise=0.003) if t > 0.5 else {}
                self.assertEqual(counted(motion, fps), ["Right"], (turned, tilt, fps))
                self.assertEqual(self.counted(motion, fps), [], (turned, tilt, fps))  # it isn't the other sign

        def two(t, where):
            hands = signing(three)
            for points in (hands["Right"][i] for i in where):
                points[4] = (points[0] + points[13]) / 2  # the thumb is folded in
            return hands if t > 0.5 else {}
        for where in ((0, 3), (0,), (3,)):  # in space and in the picture, or only one of them, as at your temple
            self.assertEqual(counted(lambda t: two(t, where)), [], where)
        for bent in ((0, 0, 0, 0), (0.3, 0.35, 0.4, 0.4), (1, 1, 1, 1), (0.5, 0.5, 0.5, 0.4), (0, 1, 1, 1),
                     (0, 0.95, 0.95, 0), (0, 0, 0, 1), (1, 1, 1, 0)):
            self.assertEqual(counted(lambda t: signing(bent) if t > 0.5 else {}), [], bent)
        numbers = (1, 1, 1, 1), (0, 1, 1, 1), three, (0, 0, 0, 1), (0, 0, 0, 0)  # you count, thumb first
        for fps in RATES:
            self.assertEqual(counted(lambda t: signing(numbers[min(int(t / 0.6), 4)]), fps), [], fps)


# Pixels of the right and left eye, nose, mouth, right and left ear of the person in `scene`
FACE = np.float32([(600, 270), (680, 270), (640, 315), (640, 350), (545, 285), (735, 285)])


def two_fingers(x, y, bent=(0, 0, 0.95, 0.95), size=1100):
    """A hand with the tips of its index and middle finger at this place in the picture."""
    points = open_hand(0)
    for finger, curl in enumerate(bent):
        rows = slice(5 + 4 * finger, 9 + 4 * finger)
        points[rows] = open_hand(0, curl=curl)[rows]
    flat = points[:, :2] * size
    flat += np.array([x, y]) - flat[[8, 12]].mean(axis=0)
    return points, flat[0, 0] / 1280, flat[0, 1] / 720, flat


class Temples(unittest.TestCase):
    """`motion` gives a hand and a face at each moment. Either can be None."""

    def times(self, motion, fps=FPS, seconds=3.0, both=False):
        rng, detector, count = np.random.default_rng(6), TempleDetector(), 0
        for i in range(int(seconds * fps)):
            hand, face = motion(i / fps)
            if hand:
                points, x, y, flat = hand
                hand = points + rng.normal(0, 0.003, (21, 3)), x, y, flat + rng.normal(0, 3, (21, 2))
            hands = {"Right": hand} if hand else {}
            if both and hand:
                hands["Left"] = two_fingers(545, 265)
            count += bool(detector.update(i / fps, hands, face))
        return count

    def test_two_fingers_beside_either_eye_count_once(self):
        for x in (735, 545):
            for fps in RATES:
                self.assertEqual(self.times(lambda t: (two_fingers(x, 265) if t > 1 else None, FACE), fps), 1)
        tilt = np.radians(20)  # a head on one side, and further away
        turn = np.array([[np.cos(tilt), np.sin(tilt)], [-np.sin(tilt), np.cos(tilt)]])
        def place(points):
            return ((np.float32(points) - 640) @ turn * 0.6 + 500).astype(np.float32)
        x, y = place([(735, 265)])[0]
        self.assertEqual(self.times(lambda t: (two_fingers(x, y, size=660) if t > 1 else None, place(FACE))), 1)

    def test_loosely_bent_fingers_are_enough_but_not_with_both_hands(self):
        loose = (0, 0, 0.45, 0.45)  # like a real hand that was measured
        straight = [straightness(two_fingers(0, 0, loose)[0], finger) for finger in FINGERS]
        self.assertTrue(0.82 < straight[2] < 0.88, straight)
        def motion(t):
            return two_fingers(735, 265, loose) if t > 1 else None, FACE
        for fps in RATES:
            self.assertEqual(self.times(motion, fps), 1)
            self.assertEqual(self.times(motion, fps, both=True), 0)

    def test_a_frame_without_the_hand_or_the_face_is_no_problem(self):
        def motion(t):
            return (two_fingers(735, 265) if t > 1 and not 1.2 < t < 1.3 else None,
                    None if 1.35 < t < 1.45 else FACE)
        self.assertEqual(self.times(motion), 1)

    def test_other_things_beside_your_face_do_nothing(self):
        cases = {
            "an open hand": lambda t: (two_fingers(735, 265, (0, 0, 0, 0)), FACE),
            "a fist": lambda t: (two_fingers(735, 265, (.95, .95, .95, .95)), FACE),
            "one finger": lambda t: (two_fingers(735, 265, (0, .95, .95, .95)), FACE),
            "a peace sign next to you": lambda t: (two_fingers(900, 265), FACE),
            "fingers on your cheek": lambda t: (two_fingers(720, 350), FACE),
            "fingers between your eyes": lambda t: (two_fingers(640, 265), FACE),
            "passing by": lambda t: (two_fingers(735 + 900 * (t - 1.5), 265), FACE),
            "only a moment": lambda t: (two_fingers(735, 265) if 1 < t < 1.3 else None, FACE),
            "no face": lambda t: (two_fingers(735, 265), None),
            "there from the start": lambda t: (two_fingers(735, 265), FACE),
        }
        for what, motion in cases.items():
            for fps in RATES:
                self.assertEqual(self.times(lambda t: motion(t) if t > 0.5 or what == "there from the start"
                                            else (None, FACE), fps), 0, (what, fps))


def fingertip(x, y, bent=(0, 0.95, 0.95, 0.95), size=1100, tilt=50, turned=0):
    """A hand that comes from the side, with the tip of its index finger at this place in the picture."""
    points = open_hand(turned, tilt=tilt)
    for finger, curl in enumerate(bent):
        rows = slice(5 + 4 * finger, 9 + 4 * finger)
        points[rows] = open_hand(turned, curl=curl, tilt=tilt)[rows]
    flat = points[:, :2] * size
    flat += np.array([x, y]) - flat[8]
    return points, flat[0, 0] / 1280, flat[0, 1] / 720, flat


class AtHead:
    """`motion` gives the hands and a face at each moment. The face can be None."""

    def times(self, motion, fps=FPS, seconds=3.0, blurred=2):
        rng, detector, count = np.random.default_rng(7), self.detector(), 0
        for i in range(int(seconds * fps)):
            shown, face = motion(i / fps)
            hands = {name: (points + rng.normal(0, 0.003, (21, 3)), x, y, flat + rng.normal(0, blurred, (21, 2)))
                     for name, (points, x, y, flat) in zip(("Right", "Left"), shown)}
            count += bool(detector.update(i / fps, hands, face))
        return count


class Foreheads(AtHead, unittest.TestCase):
    detector = ForeheadDetector

    def test_a_fingertip_on_the_forehead_counts_once(self):
        for tilt in (50, 10, -50, 95):  # from either side, from below and from above
            for fps in RATES:
                self.assertEqual(self.times(lambda t: ([fingertip(645, 205, tilt=tilt)] if t > 1 else [], FACE), fps),
                                 1, (tilt, fps))
        lean = np.radians(20)  # a head on one side, and further away
        turn = np.array([[np.cos(lean), np.sin(lean)], [-np.sin(lean), np.cos(lean)]])

        def place(points):
            return ((np.float32(points) - 640) @ turn * 0.6 + 500).astype(np.float32)
        x, y = place([(645, 205)])[0]
        self.assertEqual(self.times(lambda t: ([fingertip(x, y, size=660)] if t > 1 else [], place(FACE))), 1)

    def test_two_fingers_are_fine_and_so_are_loosely_bent_others(self):
        for bent in ((0, 0, 0.95, 0.95), (0.1, 0.7, 0.7, 0.75)):
            for fps in RATES:
                self.assertEqual(self.times(lambda t: ([fingertip(650, 200, bent)] if t > 1 else [], FACE), fps), 1,
                                 (bent, fps))

    def test_a_moment_without_the_hand_is_no_problem(self):
        def motion(t):
            return [fingertip(645, 205)] if t > 1 and not 1.3 < t < 1.42 else [], FACE
        for fps in RATES:
            self.assertEqual(self.times(motion, fps), 1)

    def test_your_face_was_seen_better_before_the_hand_came(self):
        for shift in (np.float32([-55, 20]), None):  # a hand in front of it shifts it, or hides it
            def motion(t):
                if t < 1:
                    return [fingertip(300, 600)], FACE
                return [fingertip(645, 205)], None if shift is None else FACE + shift
            for fps in RATES:
                self.assertEqual(self.times(motion, fps), 1, (shift, fps))

    def test_other_things_at_your_head_do_nothing(self):
        def there(*where, start=0.5, **how):
            return lambda t: [fingertip(*where, **how)] if t > start else []
        cases = {
            "an open hand": there(645, 205, (0, 0, 0, 0)),
            "bent fingertips": there(645, 205, (0.35, 0.35, 0.4, 0.4)),
            "a fist": there(645, 205, (0.95, 0.95, 0.95, 0.95)),
            "beside your eye": there(735, 240),
            "on an eyebrow": there(690, 243),
            "pushing glasses up": there(640, 262),
            "on your lips": there(640, 340),
            "in your hair": there(640, 130),
            "next to your head": there(850, 200),
            "passing by": lambda t: [fingertip(645 + 400 * (t - 1.5), 205)],
            "only a moment": lambda t: [fingertip(645, 205)] if 1 < t < 1.4 else [],
            "scratching": lambda t: [fingertip(645 + 16 * np.sin(25 * t), 205)] if t > 0.5 else [],
            "tapping": lambda t: [fingertip(645 + 40 * abs(np.sin(9 * t)), 205)] if t > 0.5 else [],
            "both hands": lambda t: [fingertip(660, 205), fingertip(620, 205, tilt=-50)] if t > 0.5 else [],
            "there from the start": there(645, 205, start=-1),
        }
        for what, motion in cases.items():
            for fps in RATES:
                self.assertEqual(self.times(lambda t: (motion(t), FACE), fps), 0, (what, fps))
        self.assertEqual(self.times(lambda t: (there(645, 205)(t), None)), 0)


class Salutes(AtHead, unittest.TestCase):
    detector = SaluteDetector

    @staticmethod
    def hand(out=0.6, up=0.4, tilt=50, bent=(0, 0, 0, 0), left=False, size=1100, turned=0):
        """The fingertips are this far out from an eye and above it, in eye distances."""
        side, eye = (1, FACE[1]) if left else (-1, FACE[0])
        way = -1 if left else 1
        return fingertip(eye[0] + side * out * 80, eye[1] - up * 80, bent, size, way * tilt, way * turned)

    @classmethod
    def real(cls, knuckles=45, **how):
        """As most people do it, with a hand that's bent at the knuckles by this many degrees, seen from its edge."""
        return cls.hand(**dict(dict(tilt=35, turned=90, bent=[(knuckles / 90, 0, 0)] * 4, out=0.8, up=0.25), **how))

    def test_a_salute_counts_once(self):
        for how in ({}, dict(left=True), dict(tilt=75), dict(tilt=38, out=0.8), dict(out=1.3), dict(up=1.2),
                    dict(up=0, out=0.9), dict(bent=(0.08, 0.1, 0.15, 0.3)), dict(size=900)):
            for fps in RATES:
                self.assertEqual(self.times(lambda t: ([self.hand(**how)] if t > 1 else [], FACE), fps), 1, (how, fps))
        for how in ({}, dict(left=True), dict(knuckles=30), dict(knuckles=52), dict(turned=60), dict(up=-0.5)):
            for fps in RATES:
                self.assertEqual(self.times(lambda t: ([self.real(**how)] if t > 1 else [], FACE), fps), 1, (how, fps))
        # Sometimes the camera sees the same hand twice
        self.assertEqual(self.times(lambda t: ([self.real(), self.real(out=0.9)] if t > 1 else [], FACE)), 1)
        # The camera's picture isn't clear in a dark room, and sometimes it loses your hand for a moment
        for fps in RATES:
            self.assertEqual(self.times(lambda t: ([self.hand()] if t > 1 and not 1.3 < t < 1.42 else [], FACE), fps,
                                        blurred=4), 1, fps)

    def test_a_head_on_one_side_and_further_away(self):
        lean = np.radians(20)
        turn = np.array([[np.cos(lean), np.sin(lean)], [-np.sin(lean), np.cos(lean)]])

        def place(points):
            return ((np.float32(points) - 640) @ turn * 0.6 + 500).astype(np.float32)
        points, x, y, flat = self.hand()
        self.assertEqual(self.times(lambda t: ([(points, x, y, place(flat))] if t > 1 else [], place(FACE))), 1)

    def test_other_things_at_your_head_do_nothing(self):
        def there(start=0.5, **how):
            return lambda t: [self.hand(**how)] if t > start else []
        cases = {
            "your head rests on your hand": there(tilt=12, out=0.8),
            "your head leans on your hand": there(tilt=20, out=0.7, up=0.5),
            "at your headphones": there(tilt=45, out=0.9, up=0.8, bent=(0.4, 0.4, 0.45, 0.5)),
            "two fingers beside your eye": there(bent=(0, 0, 0.95, 0.95)),
            "a fist": there(bent=(0.95, 0.95, 0.95, 0.95)),
            "over your eyes": there(tilt=75, out=-1.0),
            "on your cheek": there(up=-0.8),
            "in your hair": there(up=2.2),
            "hello": there(tilt=5, out=1.4, up=1),
            "far from your head": there(out=2.4),
            "wiping your forehead": lambda t: [self.hand(out=1.4 - 2.5 * (t - 1))],
            "waving": lambda t: [self.hand(out=0.9 + 0.5 * np.sin(11 * t))] if t > 0.5 else [],
            "scratching": lambda t: [self.hand(out=0.7 + 0.3 * np.sin(25 * t))] if t > 0.5 else [],
            "only a moment": lambda t: [self.hand()] if 1 < t < 1.3 else [],
            "both hands": lambda t: [self.hand(), self.hand(left=True)] if t > 0.5 else [],
            "headphones": lambda t: [self.real(), self.real(left=True)][:2 * (t > 0.5) - (t > 1)],  # one stays there
            "one on your cheek": lambda t: [self.real(), self.hand(up=-0.8, left=True)] if t > 0.5 else [],
            "bent like a hook": lambda t: [self.real(75)] if t > 0.5 else [],
            "combing your hair": lambda t: [self.real(bent=[(0.4, 0.35, 0.3)] * 4, up=0.6)] if t > 0.5 else [],
            "there from the start": there(start=-1),
        }
        for what, motion in cases.items():
            for fps in RATES:
                self.assertEqual(self.times(lambda t: (motion(t), FACE), fps), 0, (what, fps))
        self.assertEqual(self.times(lambda t: (there()(t), None)), 0)


def two_up(apart=0.0, bent=(0, 0, 0.95, 0.95), x=0.7, y=0.45, turned=0, tilt=0, left=False, size=1100):
    """A hand that holds up its index and middle finger, with this many degrees between them."""
    points = open_hand(0)
    for finger, curl in enumerate(bent):
        rows = slice(5 + 4 * finger, 9 + 4 * finger)
        points[rows] = open_hand(0, curl=curl)[rows]
    for start, way in ((5, -1), (9, 1)):
        a = np.radians(way * apart / 2)
        fan = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        points[start:start + 4] = (points[start:start + 4] - points[start]) @ fan.T + points[start]
    a, b = np.radians(turned), np.radians(tilt)
    turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    lean = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    points = points * (-1 if left else 1, 1, 1) @ turn.T @ lean.T
    flat = np.float32(points[:, :2] * size + (x * 1280, y * 720))
    return {"Left" if left else "Right": (points, flat[0, 0] / 1280, flat[0, 1] / 720, flat)}


def going_round(speed=1.0, radius=1.5, high=1.0, lean=0.0, start=0.5, first=0.0, most=99):
    """Where fingertips are that draw circles, in palm lengths. `speed` is in rounds a second, less than 0 is
    anticlockwise, `high` makes ovals and `lean` turns them."""
    def path(t):
        angle = first + 2 * np.pi * np.clip(speed * max(0, t - start), -most, most)
        x, y = radius * np.cos(angle), radius * high * np.sin(angle)
        return x * np.cos(lean) - y * np.sin(lean), x * np.sin(lean) + y * np.cos(lean)
    return path


def casting(t, left=False, **how):
    """One hand holds up two fingers, and the other one draws circles 280 pixels from the left edge."""
    x, y = 130 * np.array(going_round(radius=1, **how)(t)) + (280, 260)
    points, a, b, flat = fingertip(x, y, (0, 0, 0.95, 0.95), tilt=0)
    flat = flat + (x, y) - flat[[8, 12]].mean(axis=0)
    names = ("Left", "Right") if left else ("Right", "Left")
    return dict(zip(names, ((points, a, b, flat), *two_up(x=0.6, y=0.6).values())))


class Rings(unittest.TestCase):
    """One hand holds up two fingers, and beside it the other one draws."""
    TWO, ONE, LOOSE, OPEN = (0, 0, 0.95, 0.95), (0, 0.95, 0.95, 0.95), (0.55, 0.65, 0.7, 0.7), (0, 0, 0, 0)

    def when(self, path, fps=FPS, seconds=4.0, bent=TWO, size=1100, tilt=0, lost=(9, 9), other=TWO,
             moves=lambda t: (0, 0), seen=lambda t: True, names=("Right", "Left")):
        """The moments that it counts."""
        rng, detector, found = np.random.default_rng(5), RingDetector(), []
        flat = fingertip(0, 0, bent, size, tilt)[3]
        palm = np.linalg.norm(flat[9] - flat[0])
        for i in range(int(seconds * fps)):
            t, hands = i / fps, {}
            for name, way, shape, at in zip(names, (path, moves), (bent, other), (0, 5)):
                if shape is None or (way is moves and not seen(t)):
                    continue
                x, y = palm * np.add(way(t), (at, 0)) + (640, 360) + rng.normal(0, 0.03 * palm, 2)
                points, *where, flat = fingertip(x, y, shape, size, tilt if way is path else 0)
                hands[name] = (points + rng.normal(0, 0.003, (21, 3)), *where, flat)
            if name := detector.update(t, {} if lost[0] < t < lost[1] else hands):
                self.assertEqual(name, names[0])
                found.append(t)
        return found

    def test_which_fingers_are_up(self):
        for bent, kind in {self.TWO: 2, (0.1, 0.1, 0.8, 0.85): 2, self.OPEN: 0, (0.3, 0.35, 0.4, 0.4): 0, self.ONE: 1,
                           self.LOOSE: 1, (1, 1, 1, 1): 1, (0, 0.95, 0.95, 0): 1, (0, 0, 0, 0.95): 1}.items():
            for tilt in (-30, 0, 30):
                self.assertEqual(sling_ring(fingertip(0, 0, bent, tilt=tilt)[0]), kind, (bent, tilt))

    def test_a_circle_counts_once_it_is_whole(self):
        for how in ({}, dict(speed=-1.0), dict(radius=0.85), dict(radius=2.8), dict(speed=0.6), dict(speed=-1.5),
                    dict(high=0.6), dict(high=0.65, lean=0.8), dict(first=2.0, speed=1.3)):
            for fps in RATES:
                for names in (("Right", "Left"), ("Left", "Right")):
                    found = self.when(going_round(**how), fps=fps, names=names)
                    self.assertTrue(found, (how, fps))
                    rounds = abs(how.get("speed", 1.0)) * (found[0] - 0.5)
                    self.assertTrue(0.95 < rounds < 1.7, (how, fps, rounds))

    def test_all_kinds_of_hands(self):
        for how in (dict(bent=self.ONE), dict(size=600), dict(size=1500), dict(tilt=30), dict(tilt=-30),
                    dict(lost=(1.2, 1.4)), dict(other=(0.1, 0.1, 0.8, 0.85)), dict(other=(0.2, 0.15, 0.95, 0.9)),
                    dict(seen=lambda t: round(t * 30) % 10 > 2), dict(moves=lambda t: (0.3 * np.sin(3 * t), 0.1))):
            for fps in RATES:
                self.assertTrue(self.when(going_round(), fps=fps, **how), (how, fps))
        for fps in RATES:  # when fingers point at the camera, nobody can see how many there are
            found = self.when(going_round(), fps=fps, bent=self.LOOSE)
            self.assertGreater(found[0] - 0.5, 1.15)

    def test_the_other_hand_has_to_hold_up_two_fingers(self):
        circles = going_round()
        for what, how in {"it isn't there": dict(other=None), "open": dict(other=self.OPEN),
                          "pointing": dict(other=self.ONE), "a fist": dict(other=(1, 1, 1, 1)),
                          "relaxed": dict(other=(0.3, 0.35, 0.4, 0.4)),
                          "Spider-Man's": dict(other=(0, 0.95, 0.95, 0)), "it goes round too": dict(moves=circles),
                          "and the other way": dict(moves=going_round(-1.0)), "it waves": dict(
                              moves=lambda t: (1.3 * np.sin(11 * t), 0)), "only for a moment": dict(
                              seen=lambda t: t % 1.5 < 0.3)}.items():
            for fps in RATES:
                self.assertEqual(self.when(circles, fps=fps, **how), [], (what, fps))

    def test_it_takes_another_circle_the_next_time(self):
        found = self.when(going_round(start=0), seconds=6.0)
        self.assertGreater(len(found), 1)
        self.assertGreater(np.diff(found).min(), 0.9)

    def test_other_movements_do_nothing(self):
        turn = 2 * np.pi
        spots = np.cumsum(np.random.default_rng(2).normal(0, 1, (12, 2)), axis=0)
        cases = {
            "three quarters of a circle": going_round(most=0.8),
            "a small one, as if somebody is crazy": going_round(2.0, 0.38),
            "very slow": going_round(0.27),
            "waving": lambda t: (1.3 * np.sin(turn * 1.8 * t), -0.2 * np.cos(turn * 3.6 * t)),
            "wagging a finger": lambda t: (1.1 * np.sin(turn * 2.2 * t), 0.35 * np.sin(turn * 2.2 * t) ** 2),
            "a zigzag": lambda t: (1.2 * np.sin(turn * 1.5 * t), t),
            "back and forth on an arc": lambda t: going_round(0.35 * np.sin(turn * 0.8 * t), start=t - 1)(t),
            "a line that's drawn again and again": going_round(1.6, high=0.2),
            "tapping": lambda t: (0.1 * np.sin(3 * t), 0.6 * abs(np.sin(turn * 1.5 * t))),
            "pointing at things": lambda t: [np.interp(t, 0.4 * np.arange(12), one) for one in spots.T],
            "holding still": lambda t: (0, 0),
        }
        for what, path in cases.items():
            for fps in RATES:
                self.assertEqual(self.when(path, fps=fps), [], (what, fps))
        for fps in RATES:
            self.assertEqual(self.when(going_round(), fps=fps, bent=self.OPEN), [], fps)  # an open hand


def pinched(x=0.7, y=0.5, size=1100, forward=0, bent=(0, 0, 0.95, 0.95), apart=0.0, name="Right", **how):
    """A hand that holds a card between two fingers, with its palm at this place. `forward` is how many degrees they
    lean towards the camera."""
    points, *_ = two_up(apart, bent, left=name == "Left", **how)["Left" if name == "Left" else "Right"]
    a = np.radians(forward)
    points = points @ np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]).T
    flat = points[:, :2] * size
    flat = np.float32(flat - flat[[0, 5, 9, 13, 17]].mean(axis=0) + (x * 1280, y * 720))
    return points, flat[0, 0] / 1280, flat[0, 1] / 720, flat


def apart(one, other):
    """How many degrees two hands or cards lie apart, if their directions are the columns."""
    return np.degrees(np.linalg.norm(cv2.Rodrigues(one @ other.T)[0]))


class StiffHands(unittest.TestCase):
    """How a hand lies while it's turned. The tracker knows where its points are in the picture, but it's bad at depth."""
    WAYS = {
        "around your fingers": dict(turned=360), "the other way around": dict(turned=-360),
        "to one side": dict(tilt=360), "to the other side": dict(tilt=-180), "at the camera": dict(forward=80),
        "away from it": dict(forward=-70), "a bit of everything": dict(turned=200, forward=50, tilt=-70)}

    def follow(self, way, seconds=1.5, first=0, mistaken=lambda i, points: (points, "Right"), flat=0.5):
        """How many degrees it's off in each picture, while the hand turns this far."""
        rng, stiff, off = np.random.default_rng(3), None, []
        for i in range(int((seconds + 0.6) * FPS)):
            share = ease(i / FPS, 0.3, seconds)
            points, _, _, dots = pinched(**{"turned": first, **{
                what: (first if what == "turned" else 0) + angle * share for what, angle in way.items()}})
            true = fingers_lie(points)
            seen = points * (1, 1, flat) + rng.normal(0, 0.003, (21, 3))  # it all seems too flat
            seen, name = mistaken(i, seen)
            dots = dots + rng.normal(0, 2, (21, 2))
            if i < 8:
                start = [*start, seen] if i else [seen]
                continue
            if stiff is None:
                stiff, held = StiffHand("Right", start), true
                fixed = stiff.lies.T @ held
            stiff.look(i / FPS, name, seen, dots)
            off.append(apart(stiff.lies @ fixed, true))
        return np.array(off)

    def test_through_every_angle(self):
        for what, way in self.WAYS.items():
            for first in (0, 180):  # your palm or the back of your hand
                off = self.follow(way, first=first)
                self.assertLess(np.median(off), 14, (what, first))
                self.assertLess(off[-5:].mean(), 14, (what, first))

    def test_fingers_that_point_at_the_camera_often_seem_folded(self):
        folded = lambda i, points: (points if i < 8 or i % 5 < 2 else np.concatenate(
            [points[:6], points[5:6] + 0.4 * (points[14:17] - points[13:14]), points[9:10],
             points[9:10] + 0.4 * (points[14:17] - points[13:14]), points[13:]]), "Right")
        off = self.follow(dict(forward=70), mistaken=folded)
        self.assertLess(np.median(off), 20)

    def test_a_hand_that_is_taken_for_the_other_one(self):
        """From its edge or from behind, a left hand looks like a right one. Then its depth is the opposite."""
        other = lambda i, points: (points * (1, 1, -1), "Left") if i % 3 == 2 else (points, "Right")
        np.testing.assert_allclose(self.follow(dict(turned=180), mistaken=other), self.follow(dict(turned=180)), atol=6)

    def test_nothing_else_counts_as_much(self):
        """One wrong look at the whole hand doesn't turn it."""
        rng = np.random.default_rng(4)
        wrong = lambda i, points: (points if i != 30 else rng.normal(0, 0.04, (21, 3)), "Right")
        self.assertLess(self.follow(dict(turned=0), mistaken=wrong).max(), 15)


def throwing(seconds=0.3, start=(0.70, 0.45), to=(0.62, 0.55), near=1.8, forward=0, name="Right", size=1100,
             tilts=(0, 0), at=0.9, **how):
    """It's held up, and `at` that moment it's thrown. Then the hand is this many times as near."""
    def motion(t):
        u = ease(t, at, seconds)
        x, y = np.add(start, np.subtract(to, start) * u)
        lean = tilts[0] + (tilts[1] - tilts[0]) * u
        return {name: pinched(x, y, size * near ** u, forward * u, tilt=lean, name=name, **how)}
    return motion


class CardThrows(unittest.TestCase):
    """`motion` gives where your hands are at each moment."""
    detector, times = ThrowDetector, Slams.times
    THROWS = {
        "pushing it away": {},
        "like a dart": dict(start=(0.70, 0.35), to=(0.62, 0.62), near=1.9, forward=60),
        "with your left hand": dict(start=(0.30, 0.45), to=(0.38, 0.50), name="Left"),
        "with the back of your hand": dict(turned=180, near=1.7),
        "from beside your head": dict(start=(0.62, 0.30), to=(0.70, 0.60), near=2.0, forward=45),
        "like a frisbee": dict(start=(0.62, 0.50), to=(0.72, 0.50), near=1.6, tilts=(-50, 30)),
    }

    def test_a_throw_counts_once_when_it_ends(self):
        for what, how in self.THROWS.items():
            for seconds, size, fps in ((0.2, 1100, 30), (0.3, 800, 30), (0.3, 1300, 15), (0.4, 1100, 10)):
                found = self.times(throwing(seconds, size=size, **how), fps, 1.9)
                self.assertEqual(len(found), 1, (what, seconds, size, fps))
                self.assertLess(abs(found[0] - 0.9 - seconds), 0.12 + 1 / fps, (what, seconds, size, fps))

    def test_a_hand_that_nobody_recognises_afterwards(self):
        """That's often so if it's close to the camera. But then a lot of the picture has its colour."""
        for what, how in self.THROWS.items():
            if "head" in what:
                continue  # it ends in front of your own arm, and lowering it looks the same
            for seconds, fps in ((0.2, 30), (0.3, 30), (0.3, 15)):
                found = self.times(throwing(seconds, **{**how, "near": 2.2}), fps, 1.9, seen=lambda t: t < 0.93)
                self.assertEqual(len(found), 1, (what, seconds, fps))
                self.assertLess(found[0] - 0.9 - seconds, 0.25, (what, seconds, fps))

    def test_only_flicking_it(self):
        """Then your palm stays where it is, and only your fingers point at the camera in the end."""
        for turned in (0, 180):
            for fps in RATES:
                motion = throwing(0.15, to=(0.70, 0.47), near=1.1, forward=80, turned=turned)
                self.assertEqual(len(self.times(motion, fps, 1.9)), 1, (turned, fps))

    OTHERS = {
        "holding it": lambda t: {"Right": pinched()},
        "holding it while you talk": lambda t: {
            "Right": pinched(0.7 + 0.01 * np.sin(5 * t), 0.5 + 0.02 * np.sin(8 * t))},
        "lowering it": throwing(0.2, to=(0.70, 1.35), near=1.0),
        "lowering it to one side": throwing(0.25, to=(0.90, 1.35), near=1.0),
        "lowering it onto the table": throwing(0.3, to=(0.60, 0.97), near=1.15, forward=40),
        "moving it aside": throwing(0.3, to=(0.42, 0.45), near=1.0),
        "coming closer slowly": throwing(1.5, near=1.6),
        "a fist": lambda t: {"Right": pinched(bent=(ease(t, 0.9, 0.2),) * 2 + (0.95, 0.95))},
        "opening your hand": lambda t: {"Right": pinched(bent=(0, 0) + (0.95 - 0.95 * ease(t, 0.9, 0.2),) * 2)},
        "a V": throwing(apart=40),
        "one finger": throwing(bent=(0, 0.95, 0.95, 0.95)),
        "an open hand": throwing(bent=(0, 0, 0, 0)),
        "a fist all the time": throwing(bent=(0.95, 0.95, 0.95, 0.95)),
        "before there's a card": throwing(at=0.15),
        "the other hand comes": lambda t: {
            "Right": pinched(), "Left": pinched(0.35, 1.2 - 0.7 * ease(t, 0.9, 0.2), 1600, name="Left")},
        "turning it to one side": lambda t: {"Right": pinched(tilt=90 * ease(t, 0.9, 0.3))},
        "turning it upside down": lambda t: {"Right": pinched(tilt=-170 * ease(t, 0.9, 0.4))},
        "showing its other side": lambda t: {"Right": pinched(turned=180 * ease(t, 0.9, 0.4))},
        "turning the back of your hand": lambda t: {"Right": pinched(turned=180 - 180 * ease(t, 0.9, 0.3))},
        "turning it in every direction": lambda t: {"Right": pinched(
            turned=130 * np.sin(3 * t), forward=40 * np.sin(4 * t), tilt=60 * np.sin(5 * t))},
        "your other hand has always been there": lambda t: {
            "Right": pinched(0.70, 0.45 + 0.9 * ease(t, 0.9, 0.2)), "Left": pinched(0.40, 0.5, 1700, name="Left")},
    }

    def test_other_movements_do_nothing(self):
        for what, motion in self.OTHERS.items():
            for fps, blurs in ((30, True), (15, True), (10, True), (30, False)):
                found = self.times(motion, fps, 2.6 if "slowly" in what else 1.9, blurs)
                self.assertEqual(found, [], (what, fps, blurs))

    def test_losing_sight_of_it_is_not_a_throw(self):
        for what in ("holding it", "lowering it", "lowering it to one side", "a fist", "opening your hand"):
            for fps in (30, 15):
                found = self.times(self.OTHERS[what], fps, 1.9, seen=lambda t: t < 0.93)
                self.assertEqual(found, [], (what, fps))

    def test_the_card_is_there_after_a_moment(self):
        for motion, comes in ((throwing(at=9), True), (throwing(at=9, apart=40), False),
                              (throwing(at=9, bent=(0, 0.95, 0.95, 0.95)), False),
                              (lambda t: {"Right": pinched(0.4 + 0.5 * t)}, False)):  # not while it's still moving
            detector, since = ThrowDetector(), []
            for i in range(20):
                hands = motion(i / FPS)
                self.assertIsNone(detector.update(i / FPS, hands, arms(hands)))
                since.append(detector.card)
            self.assertEqual(since[-1] is not None, comes)
            if comes:
                self.assertAlmostEqual(since[-1], ThrowDetector.HOLD, delta=0.05)
                self.assertEqual(detector.looks[-1].when, 19 / FPS)

    def cards(self, motion, fps, seconds):
        """Since when there's a card, in each picture."""
        detector, since = ThrowDetector(), []
        for i in range(int(seconds * fps)):
            hands = motion(i / fps)
            self.assertIsNone(detector.update(i / fps, hands, arms(hands)))
            since.append(detector.card)
        return since

    def test_it_stays_while_you_turn_your_hand(self):
        for way in StiffHands.WAYS.values():
            for fps in RATES:
                for seconds in (0.8, 2.0):
                    since = self.cards(lambda t: {"Right": pinched(
                        **{what: angle * ease(t, 0.6, seconds) for what, angle in way.items()})}, fps, 1 + seconds)
                    self.assertEqual({*since} - {None}, {since[-1]}, (way, fps, seconds))
                    self.assertIsNotNone(since[-1])

    def test_it_goes_away_if_you_let_go(self):
        for bent in ((0.95,) * 4, (0,) * 4):  # a fist, or an open hand
            for fps in RATES:
                since = self.cards(lambda t: {"Right": pinched(bent=np.add((0, 0, 0.95, 0.95), np.multiply(np.subtract(
                    bent, (0, 0, 0.95, 0.95)), ease(t, 0.9, 0.3))))}, fps, 2.2)
                self.assertIsNotNone(since[int(0.9 * fps)])
                self.assertIsNone(since[-1], (bent, fps))

    def test_throwing_it_after_turning_your_hand(self):
        for way in (dict(turned=180), dict(tilt=40), dict(turned=360)):
            def motion(t):
                turned = {what: angle * ease(t, 0.6, 0.8) for what, angle in way.items()}
                u = ease(t, 1.9, 0.3)
                return {"Right": pinched(0.70 - 0.08 * u, 0.45 + 0.1 * u, 1100 * 1.8 ** u, **turned)}
            for fps in RATES[:2]:
                found = self.times(motion, fps, 2.9)
                self.assertEqual(len(found), 1, (way, fps))
                self.assertAlmostEqual(found[0], 2.2, delta=0.2)


def opening(seconds=1.5, at=1.0, curls=(0.95, 0.0), x=0.7, y=0.5, name="Right", **how):
    """A fist is held up, and `at` that moment it starts to open."""
    def motion(t):
        return {name: fist(x, y, curls[0] + (curls[1] - curls[0]) * ease(t, at, seconds), **how)}
    return motion


class Blooms(unittest.TestCase):
    """`motion` gives where your hands are at each moment."""

    def times(self, motion, fps=FPS, seconds=4.5, seen=lambda t: True):
        """When it counts, and how far the flower has grown at each moment."""
        rng, detector, found, grown = np.random.default_rng(4), BloomDetector(), [], []
        for i in range(int(seconds * fps)):
            hands = {name: (points + rng.normal(0, 0.003, (21, 3)), *place)
                     for name, (points, *place) in motion(i / fps).items()} if seen(i / fps) else {}
            opened = detector.update(i / fps, hands)
            grown.append(detector.opening.grown if detector.opening else 0.0)
            if opened:
                self.assertIn(opened, hands)
                found.append(i / fps)
                detector.reset()
        return found, np.array(grown)

    def test_a_slow_opening_counts_once(self):
        for seconds in (0.8, 1.5, 3.0):
            for turned, size in ((20, 1100), (180, 700), (35, 1800), (-35, 500)):
                for fps in RATES:
                    found, grown = self.times(opening(seconds, turned=turned, size=size), fps, 3.2 + seconds)
                    self.assertEqual(len(found), 1, (seconds, turned, fps))
                    self.assertGreater(found[0], 1 + 0.65 * seconds, (seconds, turned, fps))
                    self.assertLess(found[0], 2.3 + 0.8 * seconds, (seconds, turned, fps))
                    until = grown[:round(found[0] * fps) + 1]
                    self.assertEqual(until[:fps].max(), 0)  # there's no flower on a fist
                    self.assertGreater(np.diff(until).min(), -0.12)  # it grows as far as your hand is open
                    self.assertGreater(until[-1], 0.99)

    def test_the_flower_is_half_open_when_your_hand_is(self):
        for fps in RATES:
            _, grown = self.times(opening(4.0), fps, 6.0)
            at = lambda t: grown[int(t * fps)]
            self.assertEqual(at(2.4), 0)  # there's nothing to see as long as it's nearly a fist
            self.assertTrue(0.05 < at(2.8) < 0.4 < at(3.1) < 0.7 < at(3.4) < 0.95, grown)

    def test_opening_it_quickly_takes_longer(self):
        """It's what the Human Torch does, and many other things. So the flower comes later."""
        for fps in RATES:
            found, grown = self.times(opening(0.15), fps)
            self.assertEqual(len(found), 1, fps)
            self.assertGreater(found[0], 1 + OpeningHand.WAITS + OpeningHand.BLOOMS - 2 / fps)
            self.assertEqual(grown[:int(1.5 * fps)].max(), 0)
            curl = lambda t: 0.95 - 0.95 * ease(t, 1, 0.15)
            for motion in (lambda t: {"Right": fist(curl=curl(t) + 0.95 * ease(t, 1.45, 0.15))},
                           lambda t: {"Right": fist(y=0.5 + 0.7 * ease(t, 1.4, 0.3), curl=curl(t))}):
                found, grown = self.times(motion, fps)
                self.assertEqual((found, grown.max()), ([], 0), fps)

    @staticmethod
    def fingers(*curls, **how):
        """A hand whose four fingers are bent by this much each."""
        points = open_hand(how.get("turned", 20))
        for start, curl in zip((5, 9, 13, 17), curls):
            points[start:start + 4] = open_hand(how.get("turned", 20), curl)[start:start + 4]
        flat = np.float32(points[:, :2] * 1100)
        flat = flat - flat[[0, 5, 9, 13, 17]].mean(axis=0) + np.float32((0.7 * 1280, 360))
        return {"Right": (points, flat[0, 0] / 1280, flat[0, 1] / 720, flat)}

    def test_other_movements_do_nothing(self):
        one_by_one = lambda t, step: self.fingers(*(0.95 - 0.95 * ease(t, 1 + step * i, 0.2) for i in range(4)))
        cases = {
            "just a fist": lambda t: {"Right": fist()},
            "a fist that's lifted": lambda t: {"Right": fist(y=0.9 - 0.4 * ease(t, 1, 0.5))},
            "just an open hand": lambda t: {"Right": fist(curl=0)},
            "making a fist": lambda t: {"Right": fist(curl=0.95 * ease(t, 1, 1))},
            "a relaxed hand": lambda t: {"Right": fist(curl=0.45 + 0.1 * np.sin(t))},
            "opening it halfway": opening(1.5, curls=(0.95, 0.5)),
            "opening it for a moment": lambda t: {
                "Right": fist(curl=0.95 - 0.95 * ease(t, 1, 1.0) + 0.95 * ease(t, 2.05, 0.4))},
            "waving with your fingers": lambda t: {"Right": fist(curl=0.5 - 0.45 * np.cos(t * 2 * np.pi / 0.6))},
            "counting on your fingers": lambda t: one_by_one(t, 0.45),
            "counting quickly": lambda t: one_by_one(t, 0.3),
            "counting slowly": lambda t: one_by_one(t, 0.7),
            "pointing, and then opening your hand": lambda t: self.fingers(0, *[0.95 - 0.95 * ease(t, 1, 1)] * 3),
            "both hands, like for a headset": lambda t: {
                **opening(1.2)(t), **opening(1.2, 1.1, x=0.3, name="Left")(t)},
            "opening it while you reach for something": lambda t: {
                "Right": fist(0.9 - 0.7 * ease(t, 1.1, 0.5), 0.5, 0.95 - 0.95 * ease(t, 1, 1.0))},
            "lowering it while it opens": lambda t: {
                name: hand for name, hand in
                {"Right": fist(y=0.5 + 0.8 * ease(t, 1.3, 0.6), curl=0.95 - 0.95 * ease(t, 1, 1.5))}.items()
                if hand[2] < 1.05},
        }
        for what, motion in cases.items():
            for fps in RATES:
                self.assertEqual(self.times(motion, fps)[0], [], (what, fps))

    def test_your_other_hand_may_be_there(self):
        for other in (lambda t: fist(0.25, 0.7, 0), lambda t: fist(0.25, 0.7, 0.95),
                      lambda t: fist(0.25 + 0.05 * np.sin(5 * t), 0.6, 0.4)):
            for fps in RATES:
                found, _ = self.times(lambda t: {"Left": other(t), **opening()(t)}, fps)
                self.assertEqual(len(found), 1, fps)

    def test_a_hand_that_is_lost_for_a_moment(self):
        """Also if it has the other hand's name afterwards."""
        for lost, seconds in ((1.2, 0.3), (1.8, 0.4), (2.4, 0.2)):
            for fps in RATES[:2]:
                def motion(t):
                    return {"Right" if t < lost else "Left": opening()(t)["Right"]}
                found, grown = self.times(motion, fps, seen=lambda t: not lost < t < lost + seconds)
                self.assertEqual(len(found), 1, (lost, fps))
                self.assertEqual(grown[int((lost + seconds / 2) * fps)], 0)  # nobody knows where it is


def knob(angle, turned=180, curl=0.3, x=0.7, y=0.45, left=False, size=1100, bent=None):
    """A hand in front of the camera that has turned this many degrees, clockwise in the picture. It turns about the
    middle of its palm, which is at x and y."""
    points = open_hand(0)
    for finger, bend in enumerate(bent or 4 * (curl,)):
        rows = slice(5 + 4 * finger, 9 + 4 * finger)
        points[rows] = open_hand(0, curl=bend)[rows]
    points = points * (-1 if left else 1, 1, 1)
    points -= points[[0, 5, 9, 13, 17]].mean(axis=0)
    a, b = np.radians(turned), np.radians(angle)
    turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    lean = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    points = points @ turn.T @ lean.T
    flat = np.float32(points[:, :2] * size + (x * 1280, y * 720))
    return {"Left" if left else "Right": (points, flat[0, 0] / 1280, flat[0, 1] / 720, flat)}


class Doorknobs(unittest.TestCase):
    """`motion` gives the hands at each moment."""

    def counted(self, motion, fps=FPS, seconds=3.0):
        rng = np.random.default_rng(3)
        return Pulls.counted(self, lambda t: {name: (points + rng.normal(0, 0.003, (21, 3)), x, y,
                                                     flat + rng.normal(0, 2, (21, 2)))
                                              for name, (points, x, y, flat) in motion(t).items()},
                             fps, seconds, TwistDetector)

    def test_a_twist_counts_once_in_both_directions_and_with_either_hand(self):
        for turned, curl, begins, far in ((180, 0.3, -45, 90), (0, 0.3, -20, 70), (160, 0.45, -60, 130),
                                          (180, 0, 0, 65)):
            for way in (1, -1):
                for left in (False, True):
                    for takes, fps in ((0.3, 15), (0.3, 30), (0.5, 10), (0.5, 30), (0.8, 15), (0.8, 60)):
                        def motion(t):
                            return knob(way * (begins + far * ease(t, 1.0, takes)), turned, curl, left=left,
                                        y=1.2 - 0.75 * ease(t, 0.2, 0.4))
                        self.assertEqual(self.counted(motion, fps), ["Left" if left else "Right"],
                                         (turned, curl, begins, far, way, left, takes, fps))

    def test_it_may_be_slow_and_begin_at_once(self):
        def rising(t):  # it's still on its way up, and comes closer to the camera, when it begins to turn
            return dict(y=1.1 - 0.65 * ease(t, 0.2, 0.9), x=0.75 - 0.05 * ease(t, 0.2, 0.9),
                        size=1000 + 200 * ease(t, 0.2, 1.4))
        for what, motion in {
                "slowly": lambda t: knob(-45 + 90 * ease(t, 0.8, 1.6)),
                "steadily": lambda t: knob(-60 + 45 * np.clip(t - 0.3, 0, 2)),
                "with a rest": lambda t: knob(-45 + 40 * ease(t, 0.6, 0.6) + 50 * ease(t, 1.5, 0.6)),
                "at once": lambda t: knob(-45 + 90 * ease(t, 0.7, 0.8), **rising(t)),
                "after a turn on its way up": lambda t: knob(-75 + 30 * ease(t, 0.2, 0.4) + 90 * ease(t, 1.1, 0.3),
                                                             y=1.1 - 0.65 * ease(t, 0.2, 0.4))}.items():
            for way in (1, -1):
                for fps in RATES:
                    def both(t):
                        points, x, y, flat = motion(t)["Right"]
                        if way == 1:
                            return {"Right": (points, x, y, flat)}
                        return {"Left": (points * (-1, 1, 1), 1 - x, y, np.float32((1280, 0)) + flat * (-1, 1))}
                    self.assertEqual(len(self.counted(both, fps)), 1, (what, way, fps))

    def test_other_movements_do_nothing(self):
        def swing(t, wide, often):
            return wide * np.sin(2 * np.pi * often * max(0, t - 0.5))
        cases = {
            "still": lambda t: knob(20), "a small turn": lambda t: knob(-15 + 30 * ease(t, 1, 0.4)),
            "very slowly": lambda t: knob(-30 + 16 * t),
            "a fist": lambda t: knob(-45 + 90 * ease(t, 1, 0.4), curl=0.95),
            "two fingers": lambda t: knob(-45 + 90 * ease(t, 1, 0.4), bent=(0, 0, 0.95, 0.95)),
            "holding a pen": lambda t: knob(-45 + 90 * ease(t, 1, 0.4), bent=(0.5, 0.6, 0.9, 0.95)),
            "so-so": lambda t: knob(swing(t, 30, 1.5)), "so-so, quickly": lambda t: knob(swing(t, 22, 3)),
            "to the side": lambda t: knob(70 * ease(t, 1, 0.5), x=0.7 - 0.2 * ease(t, 1, 0.5)),
            "down": lambda t: knob(70 * ease(t, 1, 0.5), y=0.4 + 0.4 * ease(t, 1, 0.5)),
            "turned over": lambda t: knob(0, turned=180 - 180 * ease(t, 1, 0.4)),
            "outside the picture": lambda t: knob(-45 + 90 * ease(t, 1, 0.4), y=1.6),
            "towards the camera": lambda t: knob(70 * ease(t, 1, 0.5), size=900 + 1100 * ease(t, 1, 0.5)),
            "waving": lambda t: knob(swing(t, 28, 1.6), x=0.7 + 0.11 * np.sin(np.radians(swing(t, 28, 1.6)))),
            "waving, and it's too dark to see all of it": lambda t: knob(swing(t, 30, 3)) if (
                swing(t, 30, 3) > 15 or t < 1 and swing(t, 30, 3) < -10) else {},
        }
        for what, motion in cases.items():
            for left in (False, True):
                for fps in RATES:
                    self.assertEqual(self.counted(lambda t: {
                        ("Left" if left else "Right"): hand for hand in motion(t).values()}, fps), [], (what, fps))

    def test_two_hands_are_told_apart(self):
        for fps in RATES:  # the other one moves too, and the camera mixes up their names
            def motion(t):
                one, = knob(-45 + 90 * ease(t, 1, 0.4), x=0.66).values()
                other, = knob(5 * np.sin(3 * t), x=0.34 + 0.01 * t, left=True).values()
                return {"Left": one, "Right": other} if round(t * 30) % 5 == 0 else {"Right": one, "Left": other}
            self.assertEqual(len(self.counted(motion, fps)), 1)

    def test_it_knows_how_far_a_hand_has_turned(self):
        for way in (1, -1):
            hand, = knob(0).values()
            turning = TurningHand(0.0, hand[0], hand[3])
            for i in range(1, 70):  # still for a moment, then more than once around
                points, _, _, flat = next(iter(knob(way * 7 * max(0, i - 10)).values()))
                turning.update(i / FPS, points, flat)
            self.assertAlmostEqual(np.degrees(turning.angle), way * 413, delta=1)
            np.testing.assert_allclose(turning.at, (896, 324), atol=1)


class Distances(unittest.TestCase):
    """All of these gestures again, by someone twice as far from the camera, and twice as close to it."""
    ONE_HAND = Flips, Catches, Bursts, Pinches, Temples, Foreheads, Salutes, Signs, Doorknobs
    BOTH = Pulls, Punches, Palms, Crosses, Hearts, Rings
    SWIPES = Swipes("test_a_swipe_counts_once_when_it_ends"), Swipes("test_other_movements_do_nothing")
    THROWS = [CardThrows(name) for name in ("test_a_throw_counts_once_when_it_ends", "test_only_flicking_it",
                                            "test_other_movements_do_nothing")]

    def again(self, nearer, cases):
        middle = np.float32([640, 360])

        def moved(hand):
            points, x, y, *flat = hand
            flat = flat[0] if flat else np.float32(points[:, :2] * 1500 + (x * 1280, y * 720))
            return points, *(0.5 + nearer * (np.array([x, y]) - 0.5)), np.float32((flat - middle) * nearer + middle)

        def seen(part):  # a picture, or points of your face
            if part is None or np.ndim(part) < 3:
                return part if part is None else np.float32((part - middle) * nearer + middle)
            h, w = part.shape[:2]
            zoom = np.float32([[nearer, 0, (1 - nearer) * w / 2], [0, nearer, (1 - nearer) * h / 2]])
            return cv2.warpAffine(part, zoom, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)

        def update(old):
            return lambda self, t, hands, *more: old(self, t, {name: moved(hand) for name, hand in hands.items()},
                                                     *map(seen, more))
        for detector in (HeldHand, PullDetector, PunchDetector, PalmsDetector, TempleDetector,
                         ForeheadDetector, SaluteDetector, SignDetector, CrossDetector, HeartDetector,
                         RingDetector, TwistDetector, SwipeDetector, ThrowDetector):
            patch = mock.patch.object(detector, "update", update(detector.update))
            patch.start()
            self.addCleanup(patch.stop)
        result = unittest.TestResult()
        tests = unittest.TestSuite(case if isinstance(case, unittest.TestCase) else
                                   unittest.defaultTestLoader.loadTestsFromTestCase(case) for case in cases)
        self.assertGreaterEqual(tests.countTestCases(), len(cases))
        tests.run(result)
        self.assertEqual([(str(test), why.splitlines()[-1]) for test, why in result.failures + result.errors], [])

    def test_one_hand_twice_as_far_away(self):
        self.again(0.5, self.ONE_HAND)

    def test_one_hand_twice_as_close(self):
        self.again(2.0, self.ONE_HAND)

    def test_both_hands_twice_as_far_away(self):
        self.again(0.5, self.BOTH)

    def test_both_hands_twice_as_close(self):
        self.again(2.0, self.BOTH)

    def test_swipes_twice_as_far_away(self):
        self.again(0.5, self.SWIPES)

    def test_swipes_from_closer(self):  # twice as close, and it would leave the picture
        self.again(1.6, self.SWIPES)

    def test_a_card_from_twice_as_far_away(self):
        self.again(0.5, self.THROWS)

    def test_a_card_from_closer(self):
        self.again(1.5, self.THROWS)


class Clicks(unittest.TestCase):
    RATE = 48000

    def listen(self, sound):
        detector = ClickDetector(self.RATE)
        step = self.RATE // 50
        for i in range(0, len(sound) - step + 1, step):
            detector.feed(sound[i:i + step], (i + step) / self.RATE)
        return list(detector.clicks)

    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.t = np.arange(self.RATE * 2) / self.RATE
        self.hiss = self.rng.normal(0, 0.002, len(self.t)).astype(np.float32)

    def test_hears_a_snap(self):
        burst = np.where(self.t >= 1, np.exp(-(self.t - 1) / 0.006), 0)
        sound = self.hiss + 0.25 * burst * np.sin(2 * np.pi * 2400 * self.t)
        heard = self.listen(sound.astype(np.float32))
        self.assertEqual(len(heard), 1)
        self.assertAlmostEqual(heard[0], 1.0, delta=0.03)

    def test_ignores_hiss_and_humming(self):
        self.assertEqual(self.listen(self.hiss), [])
        swell = np.clip((self.t - 0.6) / 0.25, 0, 1)
        voice = sum(np.sin(2 * np.pi * 140 * k * self.t) / k for k in range(1, 9))
        self.assertEqual(self.listen((self.hiss + 0.15 * swell * voice).astype(np.float32)), [])


def scene(width=1280, height=720):
    """An empty room, the same room with a 'person' in it, and the person's mask."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    room = np.dstack([90 + x / 16, 110 + y / 12, 150 - x / 20]).astype(np.uint8)
    for i in range(6):
        cv2.rectangle(room, (60 + i * 200, 80), (170 + i * 200, 260), (60 + 20 * i, 90, 40), -1)
    mask = np.zeros((height, width), np.uint8)
    cv2.ellipse(mask, (640, 290), (105, 140), 0, 0, 360, 255, -1)
    cv2.ellipse(mask, (640, 720), (300, 290), 0, 0, 360, 255, -1)
    person = np.dstack([110 + 50 * np.sin(x / 23), 130 + 40 * np.sin(y / 17), 190 + x * 0])
    frame = np.where(mask[..., None] > 0, person.astype(np.uint8), room)
    return room, frame, cv2.GaussianBlur(mask, (15, 15), 0).astype(np.float32) / 255


class Visuals(unittest.TestCase):
    def dissolve(self, side):
        room, frame, mask = scene()
        dust, covered, times = Dust(room, mask, side, seed=3), [], []
        inside = (mask > 0.9).astype(np.uint8)
        while not dust.finished:
            self.assertLess(dust.clock, 6, "the dust never settled")
            # Like the app, stop tracking the person once they're gone
            person = mask if dust.clock < dust.seconds else None
            start = time.perf_counter()
            picture = dust.step(frame, person, 1 / FPS)
            times.append(1000 * (time.perf_counter() - start))
            changed = cv2.absdiff(picture, frame).max(axis=2) > 25
            covered.append(cv2.mean(changed.astype(np.uint8), inside)[0])
        np.testing.assert_array_equal(picture, room)
        self.assertLess(covered[0], 0.05)
        self.assertGreater(covered[-1], 0.9)
        print(f"\n  dust: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")

    def test_leaves_exactly_the_empty_room_blowing_left(self):
        self.dissolve(-1)

    def test_leaves_exactly_the_empty_room_blowing_right(self):
        self.dissolve(1)

    def test_room_is_learned_around_a_moving_person(self):
        room, _, mask = scene()
        learner = Room(1280, 720)
        blank = np.full_like(room, 200)
        for shift in np.repeat(range(-600, 601, 200), Room.STEADY + 1):
            m = cv2.warpAffine(mask, np.float32([[1, 0, int(shift)], [0, 1, 0]]), (1280, 720))
            learner.learn(np.where(m[..., None] > 0.02, blank, room), m)
        self.assertGreater(learner.coverage, 0.95)
        self.assertLess(np.abs(learner.picture - room)[learner.known > 0].mean(), 2)

    def test_room_guess_has_no_person_in_it(self):
        room, frame, mask = scene()
        learner = Room(1280, 720)
        for _ in range(Room.STEADY):
            learner.learn(frame, mask)
        guess = learner.render(frame, mask).astype(int)
        inside = mask > 0.9
        self.assertLess(np.abs(guess - room)[inside].mean(), np.abs(frame.astype(int) - room)[inside].mean())
        self.assertGreater(guess[inside].min(), 0)


class Illusions(unittest.TestCase):
    def test_leaves_exactly_the_empty_room_and_the_face_goes_last(self):
        room, frame, mask = scene()
        effect, times = Illusion(room, mask, 1, 1.7, seed=1), []
        body, face = np.s_[600:700, 540:740], np.s_[200:300, 600:680]
        halfway = None
        while not effect.finished:
            start = time.perf_counter()
            picture = effect.step(frame, mask if effect.clock < effect.seconds else None, 1 / FPS)
            times.append(1000 * (time.perf_counter() - start))
            self.assertLess(effect.clock, 4)
            if halfway is None and effect.clock > 0.8:
                halfway = picture.copy()
        print(f"\n  illusion: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
        self.assertLess(np.abs(halfway[body].astype(int) - room[body]).mean(), 12)  # gone
        self.assertLess(np.abs(halfway[face].astype(int) - frame[face]).mean(), 25)  # still there
        np.testing.assert_array_equal(effect.step(frame, None, 1 / FPS), room)

    def test_the_wall_behind_stays_still(self):
        room, frame, mask = scene()
        effect = Illusion(room, mask, 1, 1.7, seed=1)
        for _ in range(30):
            picture = effect.step(frame, mask, 1 / FPS)
            self.assertLessEqual(np.abs(picture[80:260, :200].astype(int) - room[80:260, :200]).max(), 2)

    def test_nobody_in_the_picture(self):
        room, frame, mask = scene()
        effect = Illusion(room, np.zeros_like(mask), 1, 0.5)
        while not effect.finished:
            picture = effect.step(room, np.zeros_like(mask) if effect.clock < 0.5 else None, 1 / FPS)
        self.assertLessEqual(np.abs(picture.astype(int) - room).max(), 1)


class Bifrosts(unittest.TestCase):
    def test_leaves_exactly_the_empty_room_and_you_are_gone_by_the_flash(self):
        room, frame, mask = scene()
        effect, times, seen = Bifrost(room, mask, 1, 2.4, seed=1), [], {}
        shoulder = np.s_[600:700, 400:460]
        while not effect.finished:
            start = time.perf_counter()
            picture = effect.step(frame, mask if effect.clock < effect.seconds else None, 1 / FPS)
            times.append(1000 * (time.perf_counter() - start))
            self.assertEqual((picture.shape, picture.dtype), (room.shape, np.uint8))
            self.assertLess(effect.clock, 4)
            seen[round(effect.clock, 1)] = picture[shoulder].astype(int)
        print(f"\n  bifrost: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
        self.assertLess(np.abs(seen[0.1] - frame[shoulder]).mean(), 60)  # still there
        self.assertLess(np.abs(seen[2.4] - room[shoulder]).mean(), 12)  # gone
        np.testing.assert_array_equal(effect.step(frame, None, 1 / FPS), room)

    def test_the_beam_is_white_and_covers_you_before_you_are_gone(self):
        room, frame, mask = scene()
        you = mask > 0.9
        # Whatever differs between a black and a white person is what still shows of you
        people = [np.where(you[..., None], shade, frame).astype(np.uint8) for shade in (0, 255)]
        effects = [Bifrost(room, mask, 1, 2.4, seed=1) for _ in people]
        shows, white = {}, {}
        while effects[0].clock < 2.4 * effects[0].gone:
            black, light = (e.step(p, mask, 1 / FPS)[you].astype(int) for e, p in zip(effects, people))
            now = round(effects[0].clock / 2.4, 2)
            shows[now], white[now] = (light - black).mean() / 255, black.min(axis=1).mean()
        def at(record, moment):
            return record[min(record, key=lambda t: abs(t - moment))]
        print("\n  bifrost shows", *(f"{at(shows, t):.0%}" for t in (0.03, 0.1, 0.2, 0.3, 0.4, 0.5)),
              "of you; whiteness", *(f"{at(white, t):.0f}" for t in (0.2, 0.3, 0.4, 0.5)))
        self.assertGreater(at(shows, 0.03), 0.8)
        self.assertGreater(at(shows, 0.15), 0.15)  # not all at once
        self.assertLess(at(shows, Bifrost.LIFT), 0.12)
        self.assertLess(at(shows, 0.7), 0.03)
        self.assertGreater(at(white, Bifrost.LIFT), 190)

    def test_the_beam_leaves_within_a_moment_and_the_room_stays(self):
        room, frame, mask = scene()
        effect, left = Bifrost(room, mask, 1, 3.5, seed=1, rest=1.2), {}
        while not effect.finished:
            picture = effect.step(frame, mask if effect.clock < 3.5 else None, 1 / FPS)[:, 600:680]
            left[effect.clock] = np.abs(picture.astype(int) - room[:, 600:680]).mean(axis=(1, 2)) > 25
        whole = max(t for t, rows in left.items() if rows.all())
        gone = min(t for t, rows in left.items() if t > whole and not rows.any())
        self.assertAlmostEqual(whole, 3.5 - Bifrost.LEAVE, delta=0.1)
        self.assertLess(gone - whole, 0.3)
        self.assertGreaterEqual(effect.clock, 4.7)

    def test_the_light_has_no_seam(self):
        room, _, mask = scene()
        effect = Bifrost(room, mask, 1, 2.4, seed=1)
        steps = np.abs(np.diff(effect.streaks, axis=0)).mean(axis=(1, 2))
        seam = steps[len(effect.streaks) - len(effect.y) - 1]  # where it starts again
        self.assertLess(seam, 1.5 * np.median(steps))

    def test_anyone_anywhere(self):
        room, frame, mask = scene()
        for shift in (-520, 520, None):  # at either edge of the picture, or nobody at all
            who = np.zeros_like(mask) if shift is None else np.roll(mask, shift, axis=1)
            effect = Bifrost(room, who, 1, 1.0, seed=2)
            while not effect.finished:
                picture = effect.step(frame, who if effect.clock < 1.0 else None, 1 / FPS)
            np.testing.assert_array_equal(picture, room)


class OpticBlasts(unittest.TestCase):
    def test_the_beam_stays_down_then_swings_up_and_leaves_exactly_the_room(self):
        room, frame, mask = scene()
        effect, times = OpticBlast(room, mask, 1, 0.4, 2.6, seed=1, rest=0.3, face=FACE), []
        red, strip, share, darkest = {}, {}, {}, {}
        while not effect.finished:
            start = time.perf_counter()
            picture = effect.step(frame, None, 1 / FPS)
            times.append(1000 * (time.perf_counter() - start))
            self.assertEqual((picture.shape, picture.dtype), (room.shape, np.uint8))
            self.assertLess(effect.clock, 5)
            now = round(effect.clock, 1)
            red[now] = [(picture.astype(int)[..., 2] - frame[..., 2])[y - 8:y + 8, x - 8:x + 8].mean()
                        for x, y in ((600, 270), (680, 270), (640, 640), (200, 270), (1080, 600))]
            row = picture[640].astype(int)
            white = np.nonzero(row.min(axis=1) > 190)[0]
            strip[now] = len(white), white.mean() if len(white) else 0, \
                np.sum((row[:, 2] > 200) & (row[:, :2].max(axis=1) < 190))
            share[now] = (picture[::8, ::8, 2] > 215).mean()
            darkest[effect.clock] = picture.min()
        print(f"\n  blast: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
        self.assertGreater(min(red[0.4][:2]), 40)  # the eyes light up first
        self.assertLess(red[0.4][2], 5)
        for now in (0.7, 1.0, 1.4, 1.7):  # then it goes out at the bottom and stays there
            self.assertGreater(red[now][2], 40)
            self.assertLess(max(red[now][3:]), 5)
            thick, middle, around = strip[now]
            self.assertTrue(16 < thick < 90 and around > 1.5 * thick, strip[now])  # white inside red
            self.assertAlmostEqual(middle, 640, delta=12)
            self.assertLess(share[now], 0.3)
        # Its white middle reaches the camera and covers every last pixel before it ends
        covered = [dark for clock, dark in darkest.items() if 2.6 - OpticBlast.BLIND < clock < 2.6]
        self.assertGreaterEqual(len(covered), 3)
        self.assertGreater(min(covered), 215)
        self.assertGreaterEqual(effect.clock, 2.6 + OpticBlast.AFTER + 0.3)
        np.testing.assert_array_equal(effect.step(frame, None, 1 / FPS), room)

    def test_the_beam_leans_to_where_you_look(self):
        room, frame, mask = scene()
        for nose in (-30, 0, 30):
            face = FACE + np.float32([(0, 0), (0, 0), (nose, 0), (0, 0), (0, 0), (0, 0)])
            effect = OpticBlast(room, mask, 1, 0.1, 2.0, seed=2, face=face)
            while effect.clock < 0.8:
                picture = effect.step(frame, None, 1 / FPS)
            middle = np.nonzero(picture[640].min(axis=1) > 190)[0].mean() - 640
            self.assertTrue(abs(middle) < 12 if nose == 0 else middle * nose > 30 * 30, middle)

    def test_any_face_or_none(self):
        room, frame, mask = scene()
        faces = [None, FACE - (590, 260), FACE + (590, 400), (FACE - 640) * 0.1 + 300, FACE * 1.0]
        for face in faces:
            for who in (mask, np.zeros_like(mask)):
                effect = OpticBlast(room, who, 1, 0.1, 0.5, seed=2, face=face)
                while not effect.finished:
                    effect.aim(None if effect.clock > 0.3 else face)
                    picture = effect.step(frame, None, 1 / FPS)
                    if 0.4 < effect.clock < 0.5:
                        self.assertGreater(picture.min(), 215)  # nobody's seen when it ends
                np.testing.assert_array_equal(picture, room)


class Shrinks(unittest.TestCase):
    def test_you_shrink_out_of_the_picture_and_leave_a_trail(self):
        room, frame, mask = scene()
        for fps in (30, 15, 10):
            effect, times, seen = Shrink(room, mask, 1, 0.1, 0.55, rest=0.6), [], {}
            while not effect.finished:
                self.assertLess(effect.clock, 3)
                start = time.perf_counter()
                picture = effect.step(frame, mask if effect.needs_person else None, 1 / fps)
                times.append(1000 * (time.perf_counter() - start))
                self.assertEqual((picture.shape, picture.dtype), (room.shape, np.uint8))
                seen[effect.clock] = np.abs(picture.astype(np.int16) - room).max(axis=2)
                if effect.clock < 0.1 - 1e-6:
                    self.assertIs(picture, frame)
            np.testing.assert_array_equal(picture, room)
            self.assertEqual(len(effect.trail), Shrink.TRAIL)  # also when it's slow
            whole = np.abs(frame.astype(np.int16) - room).max(axis=2)
            if fps == 30:
                print(f"\n  shrink: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
                for clock, now in seen.items():
                    if 0.15 < clock < 0.5:  # what the picture's edge cut off is never seen
                        self.assertGreater(now[-1, 560:720].min(), 15, clock)
                    if 0.25 < clock < 0.4:  # he's smaller, but a thin copy is still where he was
                        head = now[170:200, 620:660].mean()
                        self.assertTrue(4 < head < 0.6 * whole[170:200, 620:660].mean(), (clock, head))
                after = [now.sum() for clock, now in seen.items() if clock > 0.55]
                self.assertEqual(after, sorted(after, reverse=True))
            self.assertLess(max(now.max() for clock, now in seen.items() if clock > 1.0), 1)

    def test_he_has_no_halo_of_the_wall(self):
        room, frame, _ = scene()
        room[:], wall = (40, 40, 40), (250, 250, 250)  # a wall that's far brighter than the empty room
        _, person, mask = scene()
        frame = np.where(mask[..., None] > 0.5, person // 3, np.uint8(wall))
        effect = Shrink(room, mask, 1, 0.0, 0.5)
        effect.THIN = effect.EDGE = 0  # without the copies
        for _ in range(8):
            picture = effect.step(frame, mask, 1 / FPS)
        x, y, w, h = effect.box
        settled = cv2.addWeighted(effect.behind, 0, room, 1, 0)
        effect.behind = settled
        effect._draw(settled, 0.3)
        self.assertLess(settled.max(), 110)

    def test_nobody_there(self):
        room, frame, mask = scene()
        effect = Shrink(room, np.zeros_like(mask), 1)
        while not effect.finished:
            picture = effect.step(frame, np.zeros_like(mask), 1 / FPS)
        np.testing.assert_array_equal(picture, room)


class Burning(unittest.TestCase):
    def test_you_catch_fire_at_your_hand_and_burn_out(self):
        room, frame, mask = scene()
        effect, times, seen = Flames(room, mask, 1, 0.1, 2.4, seed=3, rest=0.3), [], {}
        effect.hands = [(420, 560)]
        self.assertIs(effect.step(frame, mask, 1 / FPS), frame)
        while not effect.finished:
            self.assertLess(effect.clock, 5)
            start = time.perf_counter()
            picture = effect.step(frame, mask if effect.clock < effect.seconds else None, 1 / FPS)
            times.append(1000 * (time.perf_counter() - start))
            self.assertEqual((picture.shape, picture.dtype), (room.shape, np.uint8))
            seen[round(effect.clock, 1)] = picture
        print(f"\n  flames: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
        np.testing.assert_array_equal(picture, room)

        def fiery(now, x, y):
            """How much more red than blue there is around here."""
            part = seen[now][y - 25:y + 25, x - 25:x + 25].astype(int)
            return (part[..., 2] - part[..., 0]).mean()
        self.assertGreater(fiery(0.3, 420, 560), 110)  # first at the hand...
        self.assertLess(np.abs(seen[0.3][200:300, 600:680].astype(int) - frame[200:300, 600:680]).mean(), 30)
        for x, y in ((420, 600), (640, 250), (640, 500), (850, 600)):  # ...then everywhere
            self.assertGreater(fiery(1.1, x, y), 110, (x, y))
        above = [fiery(now / 10, 640, 110) for now in range(8, 15)]
        self.assertGreater(max(above), 60)  # the flames are taller than you
        self.assertGreater(fiery(2.0, 640, 250), 60)  # your head goes last
        self.assertLess(np.abs(seen[2.0][640:, 500:780].astype(int) - room[640:, 500:780]).mean(), 25)
        after = np.abs(seen[2.6].astype(int) - room).mean()
        self.assertLess(after, 6)

    def test_slow_steps_nobody_and_no_hand(self):
        room, frame, mask = scene()
        for who, dt in ((mask, 0.1), (np.zeros_like(mask), 1 / FPS), (np.ones_like(mask), 1 / 15)):
            effect = Flames(room, who, -1, seed=4)
            while not effect.finished:
                picture = effect.step(frame, who if effect.clock < effect.seconds else None, dt)
            np.testing.assert_array_equal(picture, room)


class Stretches(unittest.TestCase):
    def play(self, effect, frame, mask, fps):
        seen = {}
        while not effect.finished:
            self.assertLess(effect.clock, 4)
            start = time.perf_counter()
            picture = effect.step(frame, mask if effect.needs_person else None, 1 / fps)
            self.times.append(1000 * (time.perf_counter() - start))
            self.assertEqual((picture.shape, picture.dtype), (frame.shape, np.uint8))
            seen[round(effect.clock, 3)] = picture
        return seen

    def test_you_stretch_across_the_picture_and_snap_out_of_it(self):
        room, frame, mask = scene()
        self.times = []
        head = np.s_[200:370, 560:720]
        spots = np.random.default_rng(1).integers(0, 255, (9, 8, 3), np.uint8)  # a face like no other
        frame[head] = cv2.resize(spots, (160, 170), interpolation=cv2.INTER_CUBIC)
        for side in (1, -1):
            for fps in (30, 15, 10):
                effect = Stretch(room, mask, side, 0.1, 0.8, rest=0.4, face=FACE)
                seen = self.play(effect, frame, mask, fps)
                self.assertIs(seen[min(seen)], frame if 1 / fps < 0.1 - 1e-6 else seen[min(seen)])
                np.testing.assert_array_equal(seen[max(seen)], room)
                if fps < 30:
                    continue
                moves = []
                for clock, picture in seen.items():
                    bottom = np.abs(picture[-1].astype(int) - room[-1]).max(axis=1)[::side]
                    if 0.1 < clock < 0.78:  # one piece, from where you hold on
                        there = np.nonzero(bottom > 12)[0]
                        self.assertLess(there[0], 420, clock)
                        self.assertGreater((bottom[there[0]:there[-1]] > 12).mean(), 0.97, clock)
                    if 0.68 < clock < 0.78:
                        self.assertGreater(there[-1], 1270)  # all the way across, and your head is out
                        self.assertLess(np.abs(picture[:330].astype(int) - room[:330]).max(axis=2).mean(), 1)
                    if clock > effect.seconds:
                        np.testing.assert_array_equal(picture, room)
                    if 0.1 < clock < 0.45:  # you'd still know this face
                        match = cv2.matchTemplate(picture, frame[head], cv2.TM_CCOEFF_NORMED)
                        _, best, _, (x, y) = cv2.minMaxLoc(match)
                        self.assertGreater(best, 0.8, clock)
                        self.assertLess(abs(y - 200), 40)
                        moves.append((x - 560) * side)
                self.assertGreater(moves[-1], 120)
                self.assertLess(min(moves), -4)  # first a bit the other way
        print(f"\n  stretch: {np.median(self.times):.1f} ms typical, {max(self.times):.1f} ms worst")

    def test_the_hand_on_the_other_side_holds_on(self):
        room, frame, mask = scene()
        self.times = []
        for side, hold in ((1, 400), (-1, 880)):
            effect = Stretch(room, mask, side, 0.05, 0.7, face=FACE)
            effect.hands = [(1280 - hold, 640), (hold, 640)]
            hand = np.s_[610:680, hold - 30:hold + 30]
            for clock, picture in self.play(effect, frame, mask, 30).items():
                off = np.abs(picture[hand].astype(int) - frame[hand]).mean()
                self.assertTrue(off < 32 if clock < 0.68 else clock < 0.8 or off > 32, (side, clock, off))

    def test_anyone_anywhere(self):
        room, frame, mask = scene()
        self.times = []
        corner = np.zeros_like(mask)
        corner[400:, :200] = 1
        hands = ((), [(20, 700)], [(1270, 100), (640, 300)])
        for i, who in enumerate((np.zeros_like(mask), np.ones_like(mask), corner, corner[:, ::-1].copy(), mask)):
            for j, face in enumerate((None, FACE, FACE - (560, 0), FACE + (520, 0))):
                effect = Stretch(room, who, (-1) ** j, face=face)
                effect.hands = hands[(i + j) % 3]
                seen = self.play(effect, frame, who, 12)
                np.testing.assert_array_equal(seen[max(seen)], room)


class Glasses(unittest.TestCase):
    def test_you_turn_to_glass_from_your_hands_and_only_an_outline_stays(self):
        room, frame, mask = scene()
        effect, times, seen = Glass(room, mask, 1, 0.1, 1.1, seed=2, rest=0.2), [], {}
        effect.hands = [(420, 640), (860, 640)]
        self.assertIs(effect.step(frame, mask, 1 / FPS), frame)
        while not effect.finished:
            self.assertLess(effect.clock, 4)
            start = time.perf_counter()
            picture = effect.step(frame, mask.copy() if effect.clock < effect.seconds else None, 1 / FPS)
            times.append(1000 * (time.perf_counter() - start))
            self.assertEqual((picture.shape, picture.dtype), (room.shape, np.uint8))
            seen[round(effect.clock, 1)] = picture
        print(f"\n  glass: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
        np.testing.assert_array_equal(picture, room)

        def off(now, there, x, y, size=25):
            part = np.s_[y - size:y + size, x - size:x + size]
            return np.abs(seen[now][part].astype(int) - there[part]).mean()
        self.assertGreater(off(0.3, frame, 420, 640), 12)  # first your hands...
        self.assertLess(off(0.3, frame, 640, 270), 2)  # ...while your face is still solid
        for x, y in ((420, 640), (640, 270), (640, 600), (860, 640)):
            self.assertGreater(off(0.7, frame, x, y), 15, (x, y))  # then all of you
            self.assertLess(off(0.7, room, x, y), 30, (x, y))
            self.assertLess(off(1.2, room, x, y), 2.5, (x, y))  # and the glass clears up
        self.assertGreater(max(off(0.7, room, x, 270) for x in range(560, 720, 20)), 3)  # it bends what's behind
        np.testing.assert_array_equal(seen[0.7][:, :250], room[:, :250])  # nothing else changes
        solid = (mask > 0.5).astype(np.uint8)
        line = (cv2.dilate(solid, np.ones((9, 9))) - cv2.erode(solid, np.ones((15, 15)))) > 0
        bluer = lambda now: (seen[now][line].astype(int) - room[line])[:, 0].mean()
        self.assertGreater(bluer(1.2), 12)  # only a faint blue line is left...
        self.assertGreater(bluer(1.2), bluer(1.4))
        self.assertGreater(bluer(1.4), 2)  # ...and fades

    def test_slow_steps_nobody_and_no_hands(self):
        room, frame, mask = scene()
        for who, dt in ((mask, 0.1), (np.zeros_like(mask), 1 / FPS), (np.ones_like(mask), 1 / 15)):
            effect = Glass(room, who, -1, seed=4)
            while not effect.finished:
                picture = effect.step(frame, who if effect.clock < effect.seconds else None, dt)
            np.testing.assert_array_equal(picture, room)


class Crumbles(unittest.TestCase):
    def test_rock_spreads_from_your_hands_and_all_of_it_falls_out_of_the_picture(self):
        room, frame, mask = scene()
        effect, times, seen = Rocks(room, mask, 1, 0.1, 0.9, seed=2, rest=0.2, face=FACE), [], {}
        effect.fingers = [flat for _, _, _, flat in punching(0.4, at=(0.49, 0.89)).values()]
        effect.hands = [flat.mean(axis=0) for flat in effect.fingers]
        self.assertIs(effect.step(frame, mask, 1 / FPS), frame)
        while not effect.finished:
            self.assertLess(effect.clock, 4)
            start = time.perf_counter()
            picture = effect.step(frame, mask.copy() if effect.needs_person else None, 1 / FPS)
            times.append(1000 * (time.perf_counter() - start))
            self.assertEqual((picture.shape, picture.dtype), (room.shape, np.uint8))
            if effect.clock >= effect.seconds:
                np.testing.assert_array_equal(picture, room)
            seen[round(effect.clock, 1)] = picture
        print(f"\n  rocks: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")

        def orange(now, x, y, size=35):  # blue compared to green: 0.4 to 0.5 for the rock, and 0.8 for the person
            part = seen[now][y - size:y + size, x - size:x + size].reshape(-1, 3).mean(axis=0)
            return part[0] < 0.62 * part[1]
        self.assertTrue(orange(0.3, 630, 650))  # first at your hands...
        np.testing.assert_array_equal(seen[0.3][150:330, 560:720], frame[150:330, 560:720])  # ...not yet your head
        for x, y in ((640, 200), (640, 440), (420, 650), (860, 650)):
            self.assertTrue(orange(0.8, x, y), (x, y))  # then all of you
        beside = cv2.dilate((mask > 0.02).astype(np.uint8), np.ones((3, 3)), iterations=16) == 0
        changed = np.abs(seen[0.8].astype(int) - room).max(axis=2) > 12
        self.assertLess(changed[beside].mean(), 0.002)  # and nothing else

        # The light comes from the left, so the other side is darker
        across = seen[0.8][200:380].astype(int).sum(axis=2)
        self.assertGreater(across[:, 555:625].mean(), 1.15 * across[:, 655:725].mean())

        def left(now, rows):
            return (np.abs(seen[now][rows].astype(int) - room[rows]).max(axis=2) > 30).mean()
        self.assertGreater(left(0.9, np.s_[150:330]), 0.1)
        self.assertLess(left(1.6, np.s_[:330]), 0.01)  # the top is gone first, because it all goes down
        self.assertGreater(left(1.6, np.s_[500:]), 0.01)

    def test_slow_steps_and_anyone_anywhere(self):
        room, frame, mask = scene()
        corner = np.zeros_like(mask)
        corner[400:, :200] = 1
        tiny = np.zeros_like(mask)
        tiny[300:312, 700:709] = 1
        hands = (), [(20, 700)], [(1270, 100), (640, 300)]
        flat = punching(0.4)["Right"][3]
        fingers = (), [flat, flat - 500], [flat * 0 + 640, flat + 900], [0.02 * flat + 300], [4 * flat, flat]
        for i, who in enumerate((np.zeros_like(mask), np.ones_like(mask), corner, corner[:, ::-1].copy(), tiny, mask)):
            for j, face in enumerate((None, FACE, FACE - (560, 0), FACE + (560, 300))):
                effect = Rocks(room, who, (-1) ** j, 0.05, 0.6 + 0.3 * j, seed=i, face=face)
                effect.hands, effect.fingers = hands[(i + j) % 3], fingers[(i + j) % 5]
                while not effect.finished:
                    self.assertLess(effect.clock, 4)
                    picture = effect.step(frame, who if effect.needs_person else None, (0.1, 1 / 12)[j % 2])
                np.testing.assert_array_equal(picture, room)


    def test_he_looks_calm(self):
        """His eyes are small and not bright. When it breaks they're closed, and not dark holes."""
        room, frame, mask = scene()
        for seed in range(6):  # the plates are different each time
            effect = Rocks(room, mask, 1, 0.05, 0.9, seed=seed, face=FACE)
            effect.hands = [(560, 640), (700, 640)]
            for until, seeing in ((0.6, True), (0.9, False)):
                while effect.clock < until:
                    picture = effect.step(frame, mask, 1 / FPS).astype(int)
                head = np.median(picture[180:400, 560:720].sum(axis=2))
                for x, y in FACE[:2].astype(int):
                    eye = picture[y - 14:y + 15, x - 24:x + 25]
                    blue = eye[..., 0] - eye[..., 2]
                    self.assertEqual(blue.max() > 25, seeing)
                    self.assertLess((blue > 0).mean(), 0.2)
                    self.assertLess(eye.min(axis=2).max(), 190)
                    if not seeing:
                        self.assertGreater(np.median(eye[5:-5, 8:-8].sum(axis=2)), 0.5 * head)

    def test_your_hands_are_rock_too_and_are_in_front_of_your_face(self):
        room, frame, mask = scene()
        flat = open_hand(0)[:, :2] * 1500
        for at, seeing in (((640, 420), False), ((1000, 420), True)):  # over your face, or beside you
            effect = Rocks(room, mask, 1, 0.05, 0.9, seed=1, face=FACE)
            effect.fingers = [np.float32(flat + at)]
            effect.hands = [effect.fingers[0].mean(axis=0)]
            while effect.clock < 0.6:
                picture = effect.step(frame, mask, 1 / FPS).astype(int)
            for x, y in effect.fingers[0][[2, 6, 10, 14, 18]].astype(int):
                part = picture[y - 4:y + 5, x - 4:x + 5].reshape(-1, 3).mean(axis=0)
                self.assertLess(part[0], 0.7 * part[1])
            eyes = [picture[y - 14:y + 15, x - 24:x + 25] for x, y in FACE[:2].astype(int)]
            self.assertEqual(any((eye[..., 0] - eye[..., 2]).max() > 25 for eye in eyes), seeing)


class Webs(unittest.TestCase):
    def test_the_web_covers_you_before_you_go_and_then_falls_off(self):
        room, frame, mask = scene()
        body = np.where(mask[..., None] > 0, frame, 0)
        for moved, fps in ((0, FPS), (-330, FPS), (330, 10)):  # in the middle and at both sides
            shift = np.float32([[1, 0, moved], [0, 1, 0]])
            person = cv2.warpAffine(mask, shift, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
            picture = np.where(person[..., None] > 0, cv2.warpAffine(body, shift, (1280, 720)), room)
            effect, times, after = Web(room, person, 1, 0.2, seed=2, rest=0.2), [], []
            flat = signing()["Right"][3]
            effect.fingers = [flat + np.float32([800 + moved, 500]) - flat[0]]
            while not effect.finished:
                self.assertLess(effect.clock, 4)
                start = time.perf_counter()
                shown = effect.step(picture, person.copy() if effect.needs_person else None, 1 / fps)
                times.append(1000 * (time.perf_counter() - start))
                self.assertEqual((shown.shape, shown.dtype), (room.shape, np.uint8))
                late = effect.clock - effect.shoots
                if late < 0:
                    self.assertIs(shown, picture)  # you can still move
                elif effect.clock >= effect.seconds:
                    np.testing.assert_array_equal(shown, room)
                elif effect.FLIES <= late < effect.FLIES + 0.3:
                    after.append(shown)
            for shown in after:  # the web is grey, and you're as colourful as the room
                self.assertLess(np.ptp(shown[person > 0.1].astype(int), axis=1).max(), 25, (moved, fps))
            self.assertGreater(len(after), 1)
            print(f"\n  web: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")

    def test_a_raised_arm_that_is_missing_in_your_outline_goes_too(self):
        room, frame, mask = scene()
        flat = signing()["Right"][3]
        flat = np.float32(flat - flat[0] + (930, 430))
        palm, down = np.linalg.norm(flat[9] - flat[0]), flat[0] - flat[9]
        for bent in (-20, 0, 20):  # degrees at the wrist
            c, s = np.cos(np.radians(bent)), np.sin(np.radians(bent))
            elbow = flat[0] + 2.6 * np.float32([c * down[0] - s * down[1], s * down[0] + c * down[1]])
            raised = frame.copy()
            cv2.line(raised, np.int32(flat[0]).tolist(), np.int32(elbow).tolist(), (30, 40, 240), int(0.7 * palm))
            cv2.fillConvexPoly(raised, np.int32(cv2.convexHull(flat)), (30, 40, 240))
            shown = []
            for picture in (frame, raised):
                effect = Web(room, mask, 1, 0.2, seed=4)
                effect.fingers = [flat]
                shown.append([])
                while not effect.finished:
                    one = effect.step(picture, mask.copy() if effect.needs_person else None, 1 / FPS)
                    if effect.clock - effect.shoots >= effect.FLIES:
                        shown[-1].append(one)
            self.assertGreater(len(shown[0]), 20)
            for without, one in zip(*shown):  # with your arm or without it, it looks the same
                self.assertLess(cv2.absdiff(without, one).max(), 12, bent)

    def test_it_also_works_without_hands_or_anybody_and_when_you_fill_the_picture(self):
        room, frame, mask = scene()
        for person in (mask, np.zeros_like(mask), np.ones_like(mask)):
            for shoots, step in ((0.2, 1 / FPS), (0.2, 0.1), (1.5, 0.1)):
                effect = Web(room, person, -1, shoots, seed=1)
                while not effect.finished:
                    picture = effect.step(frame, person.copy() if effect.needs_person else None, step)
                np.testing.assert_array_equal(picture, room)


def portrait(skin, hair, clothes):
    """Somebody with these colours in the scene's room, and a fist beside them. Returns the room, the picture, where
    they are, and where their skin is."""
    room, parts = scene()[0], np.zeros((720, 1280), np.uint8)
    cv2.ellipse(parts, (640, 720), (300, 290), 0, 0, 360, 1, -1)
    cv2.rectangle(parts, (600, 380), (680, 455), 2, -1)
    cv2.ellipse(parts, (640, 290), (105, 140), 0, 0, 360, 2, -1)
    cv2.circle(parts, (420, 600), 50, 2, -1)
    parts[:215][parts[:215] == 2] = 3
    light = 1.05 - 0.35 * np.linspace(0, 1, 1280)[None, :, None]  # it comes from the left
    noise = np.random.default_rng(1).normal(0, 3, (720, 1280, 3))
    person = np.clip(np.float32([(0, 0, 0), clothes, skin, hair])[parts] * light + noise, 0, 255).astype(np.uint8)
    frame = np.where(parts[..., None] > 0, person, room)
    return room, frame, cv2.GaussianBlur((parts > 0).astype(np.float32), (9, 9), 0), parts == 2


def with_eyes(frame, look, face, kind="open", iris=(32, 26, 24), aside=0.0):
    """Brows and eyes for that portrait, at these points of the face. They can look a bit to one side, and be closed,
    or there are only brows."""
    skin, hair, _ = (np.float32(colour) for colour in look)
    wide, picture = float(np.linalg.norm(face[1] - face[0])), frame.astype(np.float32)
    across = (face[1] - face[0]) / wide
    down, angle = np.float32([-across[1], across[0]]), float(np.degrees(np.arctan2(across[1], across[0])))

    def oval(at, tall, tone, ends=(0, 360), thick=-1):
        cv2.ellipse(picture, np.int32(16 * at).tolist(), (int(16 * tall[0] * wide), int(16 * tall[1] * wide)), angle,
                    *ends, tuple(float(v) for v in tone), thick, cv2.LINE_AA, 4)
    dim = 0.35 if skin.max() < 75 else 1.0
    for at in face[:2]:
        oval(at - 0.30 * wide * down, (0.27, 0.045), hair)
        if kind == "closed":
            oval(at - 0.02 * wide * down, (0.19, 0.06), 0.35 * skin, (0, 180), max(1, int(0.03 * wide)))
        if kind == "open":
            white = np.zeros(frame.shape[:2], np.float32)
            cv2.ellipse(white, np.int32(16 * at).tolist(), (int(16 * 0.19 * wide), int(16 * 0.085 * wide)), angle, 0,
                        360, 1.0, -1, cv2.LINE_8, 4)
            ball = np.zeros_like(picture) + dim * np.float32([175, 182, 190])
            cv2.circle(ball, np.int32(16 * (at + aside * wide * across)).tolist(), int(16 * 0.085 * wide),
                       tuple(dim * tone for tone in iris), -1, cv2.LINE_8, 4)
            picture = np.where(white[..., None] > 0, ball, picture)
            oval(at, (0.195, 0.09), 0.3 * hair + 0.1 * skin, (190, 350), max(1, int(0.035 * wide)))
    picture = cv2.GaussianBlur(picture, (0, 0), 0.02 * wide)
    return np.clip(picture + np.random.default_rng(3).normal(0, 3, picture.shape), 0, 255).astype(np.uint8)


class Suits(unittest.TestCase):
    def test_the_suit_covers_you_and_then_the_web_covers_the_picture(self):
        room, frame, mask = scene()
        effect, times, seen = WovenSuit(room, mask, 1, 0.1, 1.6, seed=2, rest=0.2, face=FACE), [], {}
        flat = signing()["Right"][3]
        effect.fingers = [flat + np.float32([420, 640]) - flat[0]]
        effect.hands = [effect.fingers[0].mean(axis=0)]
        self.assertIs(effect.step(frame, mask, 1 / FPS), frame)
        while not effect.finished:
            self.assertLess(effect.clock, 4)
            start = time.perf_counter()
            picture = effect.step(frame, mask.copy() if effect.needs_person else None, 1 / FPS)
            times.append(1000 * (time.perf_counter() - start))
            self.assertEqual((picture.shape, picture.dtype), (room.shape, np.uint8))
            if effect.clock >= effect.seconds:
                np.testing.assert_array_equal(picture, room)
            seen[round(effect.clock, 1)] = picture
        print(f"\n  suit: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")

        def petrol(now, x, y, size=10):  # much more blue than red, which you and the room never are
            part = seen[now][y - size:y + size, x - size:x + size].reshape(-1, 3).mean(axis=0)
            return part[0] > 1.5 * part[2]
        self.assertTrue(petrol(0.7, 640, 470))  # first on your chest...
        np.testing.assert_array_equal(seen[0.7][240:340, 610:670], frame[240:340, 610:670])  # ...not yet on your face
        for x, y in ((590, 190), (690, 190), (640, 470)):
            self.assertTrue(petrol(1.4, x, y), (x, y))  # then on all of you
        web = seen[1.8].min(axis=2)
        self.assertGreater(np.median(web[mask > 0.9]), 120)  # nothing of you can be seen behind the web
        self.assertFalse(petrol(1.8, 590, 190) or petrol(1.8, 690, 190))

    def test_crystal_covers_you_and_then_a_ring_takes_you_away(self):
        room, frame, mask = scene()
        effect, times, seen = CrystalSuit(room, mask, 1, 0.1, 1.5, seed=2, rest=0.2, face=FACE), [], []
        effect.fingers = [flat for *_, flat in crossing(y=0.85).values()]
        effect.hands = [flat.mean(axis=0) for flat in effect.fingers]
        self.assertIs(effect.step(frame, mask, 1 / FPS), frame)
        while not effect.finished:
            self.assertLess(effect.clock, 4)
            start = time.perf_counter()
            picture = effect.step(frame, mask.copy() if effect.needs_person else None, 1 / FPS)
            times.append(1000 * (time.perf_counter() - start))
            self.assertEqual((picture.shape, picture.dtype), (room.shape, np.uint8))
            if effect.clock >= effect.seconds:
                np.testing.assert_array_equal(picture, room)
            seen.append((effect.clock, picture))
        print(f"\n  crystal: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")

        def of_you(when):
            picture = min(seen, key=lambda one: abs(one[0] - when))[1]
            return np.abs(picture.astype(int) - room).max(axis=2) > 14
        you, outside = mask > 0.9, cv2.dilate((mask > 0.02).astype(np.uint8), np.ones((61, 61))) == 0
        self.assertGreater(of_you(1.4)[you].mean(), 0.85)
        self.assertLess(of_you(1.0)[outside].mean(), 0.002)
        left = [of_you(1.5 + late)[you].mean() for late in (0.05, 0.2, 0.35)]
        self.assertTrue(left[0] > left[1] > left[2], left)  # the ring takes more and more of you
        self.assertLess(of_you(1.5 + CrystalSuit.SWEEPS + 0.03)[you].mean(), 0.05)

    def test_they_also_work_without_a_face_or_hands_or_anybody(self):
        room, frame, mask = scene()
        nobody = np.zeros_like(mask)
        for kind in (WovenSuit, CrystalSuit):
            for person, face in ((mask, None), (mask, FACE), (nobody, None), (nobody, FACE)):
                effect = kind(room, person, -1, 0.05, 1.6, seed=1, face=face)
                while not effect.finished:
                    picture = effect.step(frame, person.copy() if effect.needs_person else None, 0.1)
                np.testing.assert_array_equal(picture, room)


class Smokes(unittest.TestCase):
    def test_smoke_covers_you_at_once_and_clears_on_an_empty_room(self):
        room, frame, mask = scene()
        effect, times, seen = Puff(room, mask, 1, 0.1, 1.5, seed=2, rest=0.2), [], []
        self.assertIs(effect.step(frame, mask, 1 / FPS), frame)
        while not effect.finished:
            self.assertLess(effect.clock, 4)
            start = time.perf_counter()
            picture = effect.step(frame, mask.copy() if effect.needs_person else None, 1 / FPS)
            times.append(1000 * (time.perf_counter() - start))
            self.assertEqual((picture.shape, picture.dtype), (room.shape, np.uint8))
            if effect.clock >= effect.seconds:
                np.testing.assert_array_equal(picture, room)
            seen.append((effect.clock - effect.starts, picture))
        print(f"\n  smoke: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
        # With other colours on you, the smoke that hides you looks the same: nothing of you shines through
        other = np.where(mask[..., None] > 0.02, 255 - frame, frame).astype(np.uint8)
        again = Puff(room, mask, 1, 0.1, 1.5, seed=2)
        for late, picture in [(None, None)] + seen:
            changed = again.step(other, mask if again.needs_person else None, 1 / FPS)
            again.tones = effect.tones if again.billows is not None else None  # how light the picture is may differ
            if late is not None and Puff.COVERS + 0.04 < late < 1.4:
                inside = np.abs(changed.astype(int) - picture)[mask > 0.9]
                self.assertLess(np.percentile(inside, 99), 6, late)

    def test_it_also_works_when_nobody_is_there(self):
        room, frame, mask = scene()
        nobody = np.zeros_like(mask)
        effect, puffs = Puff(room, nobody, -1, 0.05, 1.5, seed=1), 0
        while not effect.finished:
            picture = effect.step(frame, nobody.copy() if effect.needs_person else None, 0.1)
            puffs += np.abs(picture.astype(int) - room).mean() > 1
        self.assertGreater(puffs, 3)
        np.testing.assert_array_equal(picture, room)


class Smashes(unittest.TestCase):
    LOOKS = {"pale": ((165, 185, 225), (95, 150, 190), (235, 236, 238)),  # skin, hair and clothes
             "tanned": ((95, 125, 185), (30, 38, 55), (50, 45, 170)),
             "brown": ((60, 85, 135), (18, 18, 20), (150, 178, 200)),
             "dark": ((40, 55, 90), (15, 15, 17), (150, 150, 155)),
             "in the dark": ((38, 48, 70), (10, 12, 16), (45, 25, 20))}
    FIST = {"Left": (None, 0, 0, np.float32([
        (420, 645), (392, 632), (380, 612), (388, 595), (404, 590), (398, 572), (396, 580), (400, 596), (402, 610),
        (414, 564), (413, 576), (415, 594), (416, 610), (430, 566), (430, 578), (430, 595), (430, 611), (446, 576),
        (446, 586), (444, 600), (442, 612)]))}

    @staticmethod
    def colour(picture, x, y, size=10):
        return picture[y - size:y + size, x - size:x + size].reshape(-1, 3).mean(axis=0)

    def green(self, picture, x, y, size=10):
        """How much greener than blue or red it is there: 1 is neither."""
        blue, green, red = self.colour(picture, x, y, size)
        return green / max(blue, red)

    def run_through(self, effect, frame, mask, slam, dt=1 / FPS, face=FACE, hands=None):
        """Every picture by when it's shown, and how long each took. You slam your fists down at `slam`, or never."""
        shown, times, breaks = {}, [], np.inf
        while not effect.finished:
            if effect.waiting and effect.clock >= slam - 1e-6:
                effect.go_on()
                breaks = effect.clock + effect.breaks
            self.assertLess(effect.clock, effect.WAITS + 5)
            self.assertEqual((effect.needs_face, effect.needs_person), (effect.clock < breaks,) * 2)
            if effect.needs_face:
                effect.aim(face)
                effect.behind(hands or {})
            start = time.perf_counter()
            picture = effect.step(frame, mask.copy() if effect.needs_person else None, dt)
            times.append(1000 * (time.perf_counter() - start))
            self.assertEqual((picture.shape, picture.dtype), (effect.room.shape, np.uint8))
            if effect.clock >= effect.seconds:
                np.testing.assert_array_equal(picture, effect.room)
            shown[round(effect.clock, 2)] = picture
        return shown, times

    def test_your_skin_turns_green_and_after_the_slam_the_picture_falls_down(self):
        room, frame, mask, _ = portrait(*self.LOOKS["tanned"])
        effect, before = Smash(room, mask, 1, 0.45, seed=2, rest=0.2, face=FACE), frame.copy()
        effect.CLOSER = 0  # so that everything stays where it is
        shown, times = self.run_through(effect, frame, mask, 2.0, 0.05, hands=self.FIST)
        np.testing.assert_array_equal(frame, before)
        print(f"\n  smash: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
        seen = {t: shown[min(shown, key=lambda when: abs(when - t))] for t in (0.2, 0.3, 0.4, 0.6, 1.3, 2.7, 3.2)}
        hand, neck, cheek, forehead = (420, 605, 25), (640, 430, 25), (590, 340, 25), (640, 235, 15)
        shirt, hair = (760, 640, 12), (640, 185, 12)
        self.assertGreater(min(self.green(seen[0.4], *at) for at in (hand, neck)), 0.95)  # from your hands and neck...
        self.assertLess(max(self.green(seen[0.2], *at) for at in (cheek, forehead)), 0.9)
        self.assertLess(self.green(seen[0.4], *forehead), 0.9)
        self.assertGreater(self.green(seen[0.6], *cheek), self.green(seen[0.6], *forehead) + 0.1)  # ...to the top
        for at in (hand, neck, cheek, forehead):
            self.assertGreater(self.green(seen[1.3], *at), 1.25, at)
        for at in (shirt, hair):  # they stay as they are
            np.testing.assert_allclose(self.colour(seen[1.3], *at), self.colour(before, *at), atol=20)

        def changed(now, rows):
            return (np.abs(seen[now][rows].astype(int) - room[rows]).max(axis=2) > 30).mean()
        self.assertGreater(changed(2.7, np.s_[:]), 0.3)
        self.assertLess(changed(3.2, np.s_[:200]), 0.03)  # the top is gone first, because it all goes down
        self.assertGreater(changed(3.2, np.s_[500:]), 0.01)

    def test_the_cracks_race_to_every_edge_at_once(self):
        room, frame, mask, _ = portrait(*self.LOOKS["pale"])
        for slam, dt, seed in ((0.0, 1 / 60, 1), (1.5, 1 / 60, 2), (1.5, 1 / 15, 3)):
            effect = Smash(room, mask, 1, 0.45, seed=seed, face=FACE)
            with mock.patch.object(Smash, "_shake", lambda self, picture: picture):
                shown, _ = self.run_through(effect, frame, mask, slam, dt)
            slam = effect.slammed
            flat = effect.light[..., 0].astype(int)  # where there's a bright line in the end
            y, x = np.nonzero(flat > 100)
            far = np.hypot(x - effect.spot[0], y - effect.spot[1])
            for edge in (x < 40, x > 1240, y < 40, y > 680):
                self.assertGreater(np.count_nonzero(edge), 30)  # they get everywhere
            reached, alike = [], []
            for when, picture in shown.items():
                late = when - slam
                if dt / 2 < late < effect.breaks - dt / 2:
                    bright = picture[y, x].min(axis=1) >= np.minimum(250, 0.8 * flat[y, x])
                    reached.append([bright[ring].mean() for ring in (far < 80, (far > 200) & (far < 300), far > 550)])
                    alike.append((late, picture))
            reached = np.array(reached)
            self.assertTrue((np.diff(reached, axis=0) > -0.05).all())  # it only grows, and doesn't stop on its way
            when = [late for late, _ in alike]
            self.assertGreater(reached[-1].min(), 0.95)
            full = [when[int(np.argmax(ring > 0.9))] for ring in reached.T]
            self.assertLess(full[-1], effect.CRACKS + 1.01 * dt)
            if dt < 0.02:  # near ones first
                self.assertTrue(full[0] < full[1] < full[2], full)
            held = [picture for late, picture in alike if late > effect.CRACKS + 0.01]
            for picture in held[1:] if slam else ():  # then nothing changes until it falls down
                np.testing.assert_allclose(picture[::3, ::3].astype(int), held[0][::3, ::3], atol=30)

    def test_you_calm_down_if_you_never_slam(self):
        room, frame, mask, _ = portrait(*self.LOOKS["tanned"])
        effect = Smash(room, mask, 1, 0.45, seed=4, face=FACE)
        with mock.patch.object(Smash, "WAITS", 2.0):
            shown, _ = self.run_through(effect, frame, mask, np.inf, 0.05)
            self.assertTrue(effect.calm and effect.waiting)
        off = [np.abs(picture.astype(int) - frame).mean() for _, picture in sorted(shown.items())]
        self.assertGreater(off[36], 3)
        self.assertEqual(off[-1], 0)  # you look exactly like before
        self.assertLess(max(off[-3:]), 3)  # ...and get there softly
        self.assertAlmostEqual(max(shown), 3.5, delta=0.11)
        self.assertGreater(effect.WAITS, 10)

    def test_a_slam_right_away_still_finds_you_green(self):
        room, frame, mask, _ = portrait(*self.LOOKS["tanned"])
        effect = Smash(room, mask, 1, 0.45, seed=5, face=FACE)
        effect.CLOSER = 0
        with mock.patch.object(Smash, "_draw_cracks", lambda self, picture, late: picture):
            shown, _ = self.run_through(effect, frame, mask, 0.1)
        last = shown[max(when for when in shown if when < effect.slammed + 0.44)]
        for at in ((590, 340, 25), (640, 235, 15)):
            self.assertGreater(self.green(last, *at), 1.2, at)

    def still(self, effect, frame, mask, face, hands, until):
        """The picture at that moment, as if nothing shook."""
        with mock.patch.object(Smash, "_shake", lambda self, picture: picture):
            while effect.clock < until:
                effect.aim(face)
                effect.behind(hands)
                picture = effect.step(frame, mask, 1 / FPS)
        return picture.astype(int)

    def test_it_keeps_your_own_light_and_shadows(self):
        for name, look in self.LOOKS.items():
            room, frame, mask, skin = portrait(*look)
            shadow = cv2.GaussianBlur(np.float32(np.hypot(*np.mgrid[-330:390, -660:620]) < 28), (0, 0), 6)
            frame = (frame * (1 - 0.45 * shadow[..., None])).astype(np.uint8)
            picture = self.still(Smash(room, mask, 1, seed=1, face=FACE), frame, mask, FACE, {}, 1.3)
            for at in ((600, 350, 15), (640, 420, 15), (640, 245, 12)):
                self.assertGreater(self.green(picture, *at), 1.25, (name, at))
            dark, light = (self.colour(picture, x, 330)[1] / self.colour(frame, x, 330)[1] for x in (660, 580))
            self.assertLess(dark, 1.05 * light, name)  # what's darker than the rest of you stays darker
            self.assertLess(self.colour(picture, 660, 330).sum(), 0.75 * self.colour(picture, 580, 330).sum())
            much = picture.sum(axis=2)[skin].mean() / frame.sum(axis=2)[skin].mean()
            self.assertTrue(0.6 < much < 1.15, (name, much))  # you don't shine, also not in the dark
            away = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
            off = np.abs(picture - frame.astype(int)).max(axis=2)
            self.assertLess(off[(away > 0) & (away < 5)].mean(), 3, name)  # nobody can see that
            self.assertEqual(off[away > 25].max(), 0, name)

    def test_your_eyes_light_up_first_and_only_when_theyre_open(self):
        for name, look in self.LOOKS.items():
            for kind in ("open", "closed"):
                room, frame, mask, _ = portrait(*look)
                frame = with_eyes(frame, look, FACE, kind)
                face = FACE + 0
                face[:2] += [(-5, 9), (-9, 6)]  # it's never exact
                effect = Smash(room, mask, 1, seed=1, face=face)
                early = self.still(effect, frame, mask, face, {}, 0.24)
                more = [self.colour(early, x, y, 4) - self.colour(frame, x, y, 4) for x, y in FACE[:2].astype(int)]
                late = self.still(effect, frame, mask, face, {}, 1.2)
                if kind == "open":
                    self.assertGreater(np.min(more, axis=0)[1], 90, name)
                    self.assertLess(self.green(early, 640, 350), 0.95)  # your face isn't green yet
                    self.assertGreater(self.colour(late, *FACE[1].astype(int), 4)[1], 150)
                else:
                    self.assertLess(np.max(more), 25, name)
                for x, y in FACE[:2].astype(int):  # it's not at your brows either
                    self.assertLess((self.colour(early, x, y - 24, 4) - self.colour(frame, x, y - 24, 4))[1], 50, name)

    def test_where_your_irises_are(self):
        rng = np.random.default_rng(8)
        for name, look in self.LOOKS.items():
            _, frame, _, _ = portrait(*look)
            dark = (32, 26, 24), (35, 45, 58)
            for i, iris in enumerate(dark if look[0][1] < 100 else (*dark, (120, 95, 70), (75, 95, 80))):
                for size, tilt in ((1.0, 0), (0.6, 12), (1.4, -20)):
                    turn = cv2.getRotationMatrix2D((640, 300), tilt, size)
                    turned = cv2.warpAffine(frame, turn, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
                    face = np.float32(FACE @ turn[:, :2].T + turn[:, 2])
                    wide, aside = np.linalg.norm(face[1] - face[0]), rng.uniform(-0.06, 0.06)
                    points = face + 0
                    points[:2] += wide * (rng.normal(0, 0.05, 2) + (0, 0.08) + rng.normal(0, 0.02, (2, 2)))
                    spots, sure = irises(with_eyes(turned, look, face, "open", iris, aside), points)
                    at = face[:2] + aside * (face[1] - face[0])
                    self.assertLess(np.linalg.norm(spots - at, axis=1).max(), 0.1 * wide, (name, i, size))
                    self.assertGreater(sure, 0.6, (name, i, size))
                    for kind, limit in (("closed", 0.3), ("none", 1.01 if look[1][1] < 100 else 0.3)):
                        _, sure = irises(with_eyes(turned, look, face, kind), points)
                        self.assertLess(sure, limit, (name, kind, size))
        for face in (FACE - 5000, FACE * 0 + 50, FACE * (0, 1), FACE * 3):  # it mustn't fail
            spots, sure = irises(frame, face.astype(np.float32))
            self.assertTrue(np.isfinite(spots).all() and 0 <= sure <= 1)

    def test_only_skin_turns_green(self):
        for name, look in self.LOOKS.items():
            _, frame, mask, skin = portrait(*look)
            for light, hands in ((None, ()), ((1.1, 1.0, 0.85), [hand[3] / 4 for hand in self.FIST.values()])):
                if hands:  # your hand's in other light than your face
                    frame[500:, :520] = np.clip(frame[500:, :520] * np.float32(light), 0, 255).astype(np.uint8)
                half, small = (cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                               for size in ((640, 360), (320, 180)))
                outline = cv2.convertScaleAbs(cv2.resize(mask, (320, 180), interpolation=cv2.INTER_AREA), alpha=255)
                finder = Skin()
                finder.learn(small, outline, FACE / 4, hands)
                self.assertEqual((finder.sure, finder.hands), (True, len(hands)))
                nothing = finder.find(half, small, 0 * outline, FACE / 4, hands)
                self.assertEqual(nothing, ((0, 0, 0, 0), None))
                finder.last = None
                (x, y, w, h), share = finder.find(half, small, outline, FACE / 4, hands)
                self.assertEqual((share.shape, share.dtype), ((h, w), np.float32))
                found, grown = np.zeros((360, 640), np.float32), np.ones((17, 17), np.uint8)
                found[y:y + h, x:x + w] = share
                found = cv2.resize(found, (1280, 720))
                inside = cv2.erode(skin.astype(np.uint8), grown) > 0
                self.assertGreater(found[inside].mean(), 0.9, name)
                self.assertGreater(found[570:630, 392:448].mean(), 0.7, (name, len(hands)))
                others = cv2.erode((mask > 0.98).astype(np.uint8), grown) - cv2.dilate(skin.astype(np.uint8), grown)
                self.assertLess(found[others == 1].mean(), 0.05, name)
                room = cv2.dilate(mask, np.ones((51, 51), np.uint8)) == 0
                self.assertEqual(found[room].max(), 0)

    def test_slow_steps_and_anyone_anywhere(self):
        room, frame, mask, _ = portrait(*self.LOOKS["pale"])
        corner = np.zeros_like(mask)
        corner[400:, :200] = 1
        tiny = np.zeros_like(mask)
        tiny[300:312, 700:709] = 1
        faces = (None,), (FACE,), (None, None, FACE), (FACE - (560, 0), None), (FACE + (560, 300),), (FACE * 0 + 50,)
        far = {"Right": (None, 0, 0, self.FIST["Left"][3] + (900, 400))}
        hands = {}, self.FIST, {**self.FIST, **far}, far, {"Left": (None, 0, 0, np.zeros((21, 2)))}
        for i, who in enumerate((np.zeros_like(mask), np.ones_like(mask), corner, corner[:, ::-1].copy(), tiny, mask)):
            for j, face in enumerate(faces):
                effect = Smash(room, who, (-1) ** j, 0.3 + 0.2 * j, seed=i + 7 * j, face=face[0])
                steps = 0
                with np.errstate(invalid="raise", divide="raise", over="raise"):
                    while not effect.finished:
                        self.assertLess(effect.clock, 5)
                        if effect.waiting and effect.clock > 0.25 * j:
                            effect.go_on()
                        if effect.needs_face:
                            effect.aim(face[min(steps, len(face) - 1)])
                            effect.behind(hands[(i + j + steps // 3) % len(hands)])
                        picture = effect.step(frame, who if effect.needs_person else None, (0.1, 1 / 12, 0.4)[j % 3])
                        steps += 1
                np.testing.assert_array_equal(picture, room)


class Waves(unittest.TestCase):
    def run_through(self, effect, frame, mask, dt=1 / FPS):
        """Every picture by when it's shown, and how long each took."""
        shown, times = {}, []
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            while not effect.finished:
                self.assertLess(effect.clock, 6)
                start = time.perf_counter()
                picture = effect.step(frame, mask.copy() if effect.needs_person else None, dt)
                times.append(1000 * (time.perf_counter() - start))
                self.assertEqual((picture.shape, picture.dtype), (effect.room.shape, np.uint8))
                self.assertEqual(effect.needs_person, effect.clock < effect.bursts - effect.HOLD)
                if effect.clock >= effect.seconds:
                    np.testing.assert_array_equal(picture, effect.room)
                shown[effect.clock - effect.bursts] = picture
        return shown, times

    def test_light_gathers_and_then_a_wave_carries_you_off(self):
        room, frame, mask = scene()
        before = frame.copy()
        pictures, times = self.run_through(Shockwave(room, mask, 1, 1.4, 2, 0.2, (640, 560)), frame, mask)
        np.testing.assert_array_equal(frame, before)
        print(f"\n  wave: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
        nobody, _ = self.run_through(Shockwave(room, 0 * mask, 1, 1.4, 2, 0.2, (640, 560)), room, 0 * mask)

        def at(late, pictures=pictures):
            return pictures[min(pictures, key=lambda when: abs(when - late))].astype(int)

        def you(late):  # how much of you there is
            return np.abs(at(late) - at(late, nobody))[mask > 0.95].mean()
        self.assertLess(np.abs(at(-1.3) - before).mean(), 14)  # it starts gently
        self.assertGreater(at(-0.4)[540:580, 620:660].mean(), 230)  # light where your arms cross...
        self.assertLess(at(-0.4)[:60].mean(), 0.85 * room[:60].mean())  # ...and everything else gets darker
        self.assertGreater(you(-0.5), 20)
        for late in (0.6, 0.7, 0.8):
            self.assertLess(you(late), 3, late)  # only the sparks are left
        light = at(0.6) - room  # in violet: more blue than red than green
        self.assertTrue(light[..., 0].mean() > light[..., 2].mean() + 3 > light[..., 1].mean() + 6)
        far = [560 - int(np.argmax(at(late)[:, 640].min(axis=1))) for late in (0.07, 0.13, 0.2)]
        self.assertGreater(min(np.diff(far)), 60)  # it runs away from there

    def test_slow_steps_and_anyone_anywhere(self):
        room, frame, mask = scene()
        corner, tiny = np.zeros_like(mask), np.zeros_like(mask)
        corner[400:, :200] = 1
        tiny[300:312, 700:709] = 1
        for i, who in enumerate((0 * mask, np.ones_like(mask), corner, corner[:, ::-1].copy(), tiny, mask)):
            for j, heart in enumerate((None, (640, 560), (-300, 5000), np.float32([1270, 3]))):
                effect = Shockwave(room, who, (-1) ** j, 0.8 + 0.55 * j, seed=i + 7 * j, heart=heart)
                self.run_through(effect, frame, who, (0.1, 1 / 12, 0.4, 1 / FPS)[(i + j) % 4])


class StoneBlasts(unittest.TestCase):
    def run_through(self, effect, frames, person, dt=1 / FPS, face=FACE):
        """Every picture by when it's shown. `frames` gives the webcam's picture at a time."""
        seen, times = {}, []
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            while not effect.finished:
                self.assertLess(effect.clock, 6)
                frame = frames(effect.clock)
                if effect.clock < effect.seconds and effect.needs_face:
                    effect.aim(face)
                who = person.copy() if effect.clock < effect.seconds and effect.needs_person else None
                start = time.perf_counter()
                picture = effect.step(frame, who, dt)
                times.append(1000 * (time.perf_counter() - start))
                self.assertEqual((picture.shape, picture.dtype), (effect.room.shape, np.uint8))
                seen[effect.clock] = picture
        np.testing.assert_array_equal(picture, effect.room)
        return (lambda when: seen[min(seen, key=lambda clock: abs(clock - when))].astype(int)), times

    def shape_of(self, picture, without, limit=45):
        """Where the stone is in a picture, how long and wide it is, and how far it leans, in degrees."""
        blue = (without - picture)[..., 0]  # it's yellow, so that's what's missing
        spots = (np.abs(picture - without).max(axis=2) > limit) & (picture[..., 2] > picture[..., 0] + 70)
        ys, xs = np.nonzero(spots)
        self.assertGreater(len(xs), 100, blue.max())
        lengths, ways = np.linalg.eigh(np.cov(np.stack([xs, ys])))
        way = ways[:, 1] * np.sign(-ways[1, 1])  # up
        return np.float32([xs.mean(), ys.mean()]), 4 * np.sqrt(lengths[::-1]), np.degrees(np.arctan2(way[0], -way[1]))

    def test_the_beam_bursts_out_of_the_stone_and_covers_the_camera(self):
        room, frame, mask = scene()
        before = frame.copy()
        effect = StoneBlast(room, mask, 1, 0.75, 2.5, seed=2, rest=0.3, face=FACE)
        self.assertFalse(effect.needs_person)  # it would only take time
        at, times = self.run_through(effect, lambda when: frame, mask)
        print(f"\n  yellow beam: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
        np.testing.assert_array_equal(frame, before)

        def off(when, x, y):
            """How much brighter it is around here than without the beam."""
            part = np.s_[y - 8:y + 8, x - 8:x + 8]
            return (at(when)[part] - frame[part]).max(axis=2).mean()
        self.assertGreater(off(0.65, 640, int(effect.stone[1])), 40)  # the stone shines first
        self.assertLess(off(0.65, 640, 640), 5)
        for now in (0.95, 1.2, 1.5, 1.65):  # then the beam goes out at the bottom, and stays there
            row, near = at(now)[640], at(now)[int(effect.stone[1] + 0.5 * effect.size)]
            yellow, thin = (np.sum((line[:, 2] > 180) & (line[:, 1] > 110) & (line[:, 0] < 150))
                            for line in (row, near))
            white = np.nonzero(row.min(axis=1) > 190)[0]
            self.assertTrue(16 < len(white) < 90 and yellow > 1.5 * len(white), (now, len(white), yellow))
            self.assertAlmostEqual(white.mean(), 640, delta=12)
            self.assertGreater(yellow, 1.5 * thin)  # it gets wider on its way to the camera
            self.assertLess(max(off(now, 200, 270), off(now, 1080, 600)), 5)
            self.assertLess((at(now)[::8, ::8, 2] > 215).mean(), 0.3)
        for now in (2.4, 2.45):  # its white middle covers every last pixel before it ends
            self.assertGreater(at(now).min(), 215)
        self.assertGreaterEqual(effect.clock, 2.5 + StoneBlast.AFTER + 0.3)

    def test_the_beam_leans_to_where_you_look(self):
        room, frame, mask = scene()
        for nose in (-30, 0, 30):
            face = FACE + np.float32([(0, 0), (0, 0), (nose, 0), (0, 0), (0, 0), (0, 0)])
            effect = StoneBlast(room, mask, 1, 0.1, 2.0, seed=2, face=face)
            while effect.clock < 0.8:
                picture = effect.step(frame, None, 1 / FPS)
            middle = np.nonzero(picture[640].min(axis=1) > 190)[0].mean() - effect.stone[0]
            self.assertTrue(abs(middle) < 12 if nose == 0 else middle * nose > 30 * 30, middle)

    def test_a_yellow_stone_lights_up_first(self):
        room, frame, mask = scene()
        room[:], frame[mask > 0.5] = (120, 120, 120), (150, 130, 120)
        frame[mask <= 0.5] = 120
        effect, plain, shown = (*(StoneBlast(room, mask, 1, 0.75, 2.5, seed=2, face=FACE) for _ in range(2)), {})
        where, size = effect.stone.copy(), effect.size
        plain._kindle = lambda *_: None
        while effect.clock < 0.7:
            both = [one.step(frame, None, 1 / FPS).astype(int) for one in (effect, plain)]
            shown[round(effect.clock * FPS)] = both
        eyes, mouth = FACE[:2].mean(axis=0), FACE[3]
        self.assertAlmostEqual(where[0], eyes[0], delta=3)
        self.assertTrue(0.6 < (eyes[1] - where[1]) / (mouth[1] - eyes[1]) < 0.85)  # on the forehead
        light = [np.abs(np.subtract(*shown[i])).mean() for i in (2, 5, 10, 15, 21)]
        self.assertLess(light[0], 0.4 * light[1])  # it appears, and shines more and more until the beam bursts out
        self.assertEqual(light, sorted(light))
        self.assertGreater(light[-1], 1.25 * light[2])
        spot, (long, wide), lean = self.shape_of(*shown[4])
        self.assertLess(np.linalg.norm(spot - where), 0.06 * size)
        self.assertGreater(long, 1.25 * wide)  # it isn't round
        self.assertLess(abs(lean), 6)
        x, y = where.astype(int)
        blue, green, red = shown[4][0][y - 6:y + 6, x - 6:x + 6].mean(axis=(0, 1))
        self.assertTrue(red > 220 and green > 150 and blue < green - 30, (blue, green, red))  # it's yellow

    def test_the_stone_stays_on_your_forehead(self):
        room, frame, mask = scene()
        for turn, slide in ((0, (0, 0)), (-14, (90, -20)), (14, (-120, 30))):
            effect = StoneBlast(room, mask, 1, 9, 12, seed=2, face=FACE)
            where, size = effect.stone.copy(), effect.size
            for i in range(35):
                share = np.clip((i - 5) / 20, 0, 1)
                move = cv2.getRotationMatrix2D((640, 640), turn * share, 1)
                move[:, 2] += np.multiply(slide, share)
                if effect.needs_face:
                    effect.aim(np.float32(FACE @ move[:, :2].T + move[:, 2]))
                effect.step(cv2.warpAffine(frame, move, (1280, 720), borderMode=cv2.BORDER_REPLICATE), None, 1 / FPS)
                goal = move @ (*where, 1)
                self.assertLess(np.linalg.norm(effect.stone - goal), 0.15 * size, (turn, i))
            self.assertAlmostEqual(np.degrees(effect.lean), -turn, delta=3)

    def with_finger(self, x, y, room, frame):
        """A hand that touches this pixel, and which pixels it covers. It's drawn into `frame`."""
        hand, real = fingertip(x, y), np.zeros(frame.shape[:2], np.uint8)
        flat = hand[3].astype(np.int32)
        for finger in FINGERS:
            cv2.polylines(real, [flat[list(finger)]], False, 255, round(0.21 * np.linalg.norm(flat[9] - flat[0])))
        cv2.fillConvexPoly(real, cv2.convexHull(flat[[0, 1, 2, 5, 9, 13, 17]]), 255)
        frame[real > 0] = (150, 170, 225)
        return hand, real

    def test_the_stone_and_most_of_its_light_are_behind_your_finger(self):
        room, bare, mask = scene()
        for x, y in ((640, 212), (622, 205), (655, 225)):
            frame, shown = bare.copy(), {}
            hand, real = self.with_finger(x, y, room, frame)
            for name, hands in (("behind", {"Right": hand}), ("over", {})):
                effect = StoneBlast(room, mask, 1, 9, 12, seed=2, face=FACE)
                effect.fingers = [one[3] for one in hands.values()]
                while effect.clock < 1.7:
                    there = effect.clock < 1.4
                    if effect.needs_hands:
                        effect.behind(hands if there else {})
                    who = mask.copy() if effect.needs_person else None
                    picture = effect.step(frame if there else bare, who, 1 / FPS)
                    shown[name, round(effect.clock * FPS)] = picture.astype(int)
            near, around = np.zeros_like(real), np.zeros_like(real)
            cv2.circle(near, (640, 212), 60, 255, -1)
            cv2.circle(around, (640, 212), 110, 255, -1)
            inside = (cv2.erode(real, np.ones((9, 9))) > 0) & (near > 0)
            outside = (cv2.dilate(real, np.ones((25, 25))) == 0) & (around > 0)
            self.assertGreater(inside.sum(), 400)
            for i in range(1, 50):
                behind, over = shown["behind", i], shown["over", i]
                if i < 42:
                    self.assertLess(np.abs(behind - over)[outside].mean(), 0.5, i)  # elsewhere it's the same
                if 3 < i < 18:
                    dark = frame * (behind[:60, :200].mean() / frame[:60, :200].mean())  # like all the rest
                    self.assertLess(np.abs(behind - dark)[inside].mean(), 0.45 * np.abs(over - dark)[inside].mean(), i)
                if i > 44:  # your hand is gone
                    np.testing.assert_array_equal(behind, over, str(i))
            effect = StoneBlast(room, mask, 1, 0.5, 2.0, seed=2, face=FACE)
            effect.fingers, before = [hand[3]], 0
            while effect.clock < 0.65:
                if effect.needs_hands:
                    effect.behind({"Right": hand})
                shown, before = effect.step(frame, None, 1 / FPS), shown if effect.clock < 0.5 else before
            self.assertGreater(shown[inside].mean(), before[inside].mean() + 40)  # the beam goes through your finger

    def test_a_lost_finger_and_an_imagined_one(self):
        room, bare, mask = scene()
        frame = bare.copy()
        hand, _ = self.with_finger(640, 212, room, frame)

        def run(effect, seconds, picture, hands):
            """How long there was a hand in front of the stone."""
            until, there = effect.clock + seconds, 0
            while effect.clock < until - 1e-6:
                if effect.needs_hands:
                    effect.behind(hands)
                effect.step(picture.copy(), None, 1 / FPS)
                there += effect.hand is not None
            return there / FPS
        for lost, keeps in ((frame, (0.5, 0.7)), (bare, (0, 0.05))):  # the finger is still there, or it isn't
            effect = StoneBlast(room, mask, 1, 9, 12, face=FACE)
            effect.fingers = [hand[3]]
            self.assertAlmostEqual(run(effect, 0.3, frame, {"Right": hand}), 0.3, delta=0.01)
            self.assertTrue(keeps[0] <= run(effect, 1.2, lost, {}) <= keeps[1])
            self.assertEqual(run(effect, 0.1, bare, {"Right": hand}), 0)  # once or twice can be a mistake...
            self.assertEqual(run(effect, 0.2, bare, {}), 0)
            self.assertGreater(run(effect, 0.6, frame, {"Right": hand}), 0.3)  # ...but not all the time
            away = fingertip(200, 600)
            self.assertLess(run(effect, 0.6, bare, {"Left": away}), 0.05)

    def test_a_slow_webcam_still_shows_where_your_hand_is(self):
        room, frame, mask = scene()
        hand, _ = self.with_finger(640, 212, room, frame)
        for repeats in (1, 2, 3, 4):  # how often each of its pictures is used
            effect, looked, picture = StoneBlast(room, mask, 1, 9, 12, face=FACE), 0, frame
            effect.fingers = [hand[3]]
            for i in range(24):
                fresh = i % repeats == 0
                if fresh:
                    picture = frame.copy()
                    if effect.needs_hands:
                        effect.behind({"Right": hand})
                        looked += 1
                effect.step(picture, mask.copy() if effect.needs_person else None, 1 / FPS)
            self.assertAlmostEqual(looked, 12 / repeats, delta=1)
            self.assertIsNotNone(effect.hand)

    def test_a_finger_shifts_where_your_face_is_seen(self):
        room, frame, mask = scene()
        where = StoneBlast(room, mask, 1, face=FACE)
        worse = FACE + np.float32([(20, -25), (24, 0), (6, 6), (0, 0), (0, 0), (4, 4)])
        self.assertGreater(np.linalg.norm(StoneBlast(room, mask, 1, face=worse).stone - where.stone), 0.3 * where.size)
        both = StoneBlast(room, mask, 1, face=worse, before=FACE)
        self.assertLess(np.linalg.norm(both.stone - where.stone), 0.15 * where.size)
        both.fingers = [fingertip(640, 212)[3]]
        for i in range(40):  # and it stays there, with the finger and without it
            both.aim(worse if i < 20 else FACE)
            both.behind({"Right": fingertip(640, 212)} if i < 20 else {})
            both.step(frame if i < 20 else frame[:, ::-1].copy(), None, 0.001)
            self.assertLess(np.linalg.norm(both.stone - where.stone), 0.15 * where.size, i)
        elsewhere = StoneBlast(room, mask, 1, face=FACE + 300, before=FACE)  # you've moved since then
        np.testing.assert_allclose(elsewhere.stone, where.stone + 300, atol=1)
        np.testing.assert_array_equal(StoneBlast(room, mask, 1, before=FACE).stone, where.stone)
        self.assertLess(np.linalg.norm(StoneBlast(room, mask, 1).stone - where.stone), 0.8 * where.size)  # a guess
        alone = StoneBlast(room, 0 * mask, 1).stone  # nobody's there
        self.assertTrue(((alone > 0) & (alone < (1280, 720))).all())

    def test_slow_steps_and_anyone_anywhere(self):
        room, frame, mask = scene()
        corner, tiny = np.zeros_like(mask), np.zeros_like(mask)
        corner[400:, :200] = 1
        tiny[300:312, 700:709] = 1
        for i, who in enumerate((0 * mask, np.ones_like(mask), corner, corner[:, ::-1].copy(), tiny, mask)):
            for j, face in enumerate((None, FACE, FACE + np.float32([3000, -2000]), 0.1 * FACE)):
                effect = StoneBlast(room, who, 1, 0.7 + 0.2 * j, 1.9 + 0.3 * j, seed=i, rest=0.5 * (j % 3), face=face)
                self.run_through(effect, lambda when: frame, who, (0.1, 1 / 12, 0.4, 1 / FPS)[(i + j) % 4],
                                 None if i == 1 else face)


class Throws(unittest.TestCase):
    def run_through(self, effect, frame, mask, dt=1 / FPS):
        """Every picture by when it's shown, and how long each took."""
        shown, times = {}, []
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            while not effect.finished:
                self.assertLess(effect.clock, 6)
                start = time.perf_counter()
                picture = effect.step(frame, mask.copy() if effect.needs_person else None, dt)
                times.append(1000 * (time.perf_counter() - start))
                self.assertEqual((picture.shape, picture.dtype), (effect.room.shape, np.uint8))
                if effect.clock < effect.seconds:
                    self.assertEqual(effect.needs_person, effect.clock < effect.TURNS * effect.hits)
                shown[effect.clock] = picture
        np.testing.assert_array_equal(picture, effect.room)
        return (lambda when: shown[min(shown, key=lambda clock: abs(clock - when))].astype(int)), times

    def test_a_shield_flies_around_you_and_takes_you_with_it(self):
        room, frame, mask = scene()
        before = frame.copy()
        for side in (1, -1):
            effect = Throw(room, mask, side, seed=1, rest=0.3)
            at, times = self.run_through(effect, frame, mask)
            if side == 1:
                print(f"\n  shield: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
            np.testing.assert_array_equal(frame, before)

            def new(when):  # what isn't as it was, with the side that it comes from on the left
                return (np.abs(at(when) - frame).max(axis=2) > 12)[:, ::side]
            self.assertFalse(new(0.02).any())
            middles = []
            for when in (0.17, 0.27, 0.37, 0.67, 0.77, 0.87):  # it comes in on that side and passes behind you...
                rows, columns = np.nonzero(new(when))
                middles.append(columns.mean())
                self.assertFalse(new(when)[mask[:, ::side] > 0.95].any(), when)
            self.assertLess(middles[0], 0.15 * 1280)
            self.assertGreater(middles[-1], 0.85 * 1280)
            self.assertGreater(np.diff(middles).min(), 80)
            self.assertLess(np.count_nonzero(new(0.5)), 0.5 * np.count_nonzero(new(0.37)))  # (your head is there)
            self.assertFalse(new(1.0).any())  # ...leaves on the other side...
            larger = [np.count_nonzero(new(when)) for when in (1.17, 1.23, 1.3, 1.37)]
            self.assertGreater(np.nonzero(new(1.17))[1].min(), 0.7 * 1280)  # ...and comes back from there
            self.assertGreater(np.divide(larger[1:], larger[:-1]).min(), 1.3)
            self.assertTrue(new(1.4)[mask[:, ::side] > 0.95].any())  # now it's in front of you

    def test_it_passes_behind_your_head(self):
        room, _, mask = scene()
        for lower in (-120, 0, 90, 200, 330):
            who = cv2.warpAffine(mask, np.float32([[1, 0, 0], [0, 1, lower]]), (1280, 720))
            effect = Throw(room, who, 1)
            x, y, *_ = effect._where(0.34 * effect.hits)
            self.assertAlmostEqual(x, 640, delta=1)
            self.assertAlmostEqual(y, min(0.6 * 720, 150 + lower + 0.15 * 720), delta=25)
        self.assertAlmostEqual(Throw(room, 0 * mask, 1)._where(0.51)[1], 0.36 * 720, delta=1)  # there's nobody

    def test_it_never_bounces(self):
        room, _, mask = scene()
        for hits in (0.8, 1.5, 2.5):
            effect = Throw(room, mask, 1, hits)
            path = np.array([effect._where(t)[:3] for t in np.linspace(0.03, Throw.TURNS - 0.001, 200) * hits])
            x, y, size = path.T
            steps = np.diff(np.stack([x / size, y / size, 700 / size], axis=1), axis=0)  # as it flies through the room
            turns = np.linalg.norm(np.diff(steps, axis=0), axis=1)
            self.assertLess(turns.max(), 0.2 * np.linalg.norm(steps, axis=1).max())  # no sudden change anywhere

    def test_it_slows_down_at_the_camera_and_flies_on_the_same_way(self):
        room, _, mask = scene()
        for side in (1, -1):
            for hits in (0.8, 1.5, 2.5):
                effect = Throw(room, mask, side, hits)
                when = np.arange(hits - 0.2, effect.seconds, 0.01)
                x, y, size = np.array([effect._where(t)[:3] for t in when]).T
                speed = -side * np.diff(x) / 1280 / 0.01  # widths of the picture in a second
                self.assertTrue(0.4 < speed.min() < 0.5)  # it never stops there
                self.assertAlmostEqual(when[speed.argmin()], hits + Throw.CLOSE, delta=0.03)
                self.assertGreater(min(speed[0], speed[-1]), 2 * speed.min())
                self.assertAlmostEqual(size.argmax(), speed.argmin(), delta=4)
                self.assertLess(np.ptp(y), 0.17 * 720)  # it doesn't go to a corner
                self.assertLess(x[-1] + size[-1] if side == 1 else 1280 - x[-1] + size[-1], 0)

    def test_it_spins_while_it_covers_the_camera(self):
        room, frame, mask = scene()
        for side in (1, -1):
            effect = Throw(room, mask, side, seed=1)
            at, _ = self.run_through(effect, frame, mask)

            def star(when):  # how bright it is around its middle, where the star has its points
                middle, bright = effect._where(when - Throw.SHUTTER / 2)[:2], at(when).astype(np.float32).mean(axis=2)
                around = cv2.warpPolar(bright, (200, 720), middle, 200, 0)[:, 130:175].mean(axis=1)
                return around - around.mean()
            for when in np.arange(47, 57) / FPS:
                a, b = np.fft.rfft(star(when)), np.fft.rfft(star(when + 1 / FPS))
                turned = np.degrees(np.angle((b * a.conj())[5])) / 5  # it looks the same five times a turn
                self.assertAlmostEqual(turned, -side * np.degrees(Throw.SPIN / FPS), delta=3)

    def test_it_covers_everything_when_you_go(self):
        room, frame, mask = scene()
        seen = []
        for here, webcam in ((room, frame), (255 - room, 255 - frame), (room, room)):
            effect = Throw(here, mask, 1, seed=1)
            effect.lit = 1.0
            seen.append(self.run_through(effect, webcam, mask)[0])
        for late in Throw.CLOSE + np.arange(-0.15, 0.16, 0.03):
            np.testing.assert_array_equal(seen[0](1.5 + late), seen[1](1.5 + late))  # nothing else is left to see
        for late in Throw.CLOSE + np.float64([0.05, 0.2, 0.35, 0.5]):
            np.testing.assert_array_equal(seen[0](1.5 + late), seen[2](1.5 + late))  # and you're not behind it
        self.assertGreater(np.abs(seen[0](1.2) - seen[2](1.2)).mean(), 1)

    def test_the_shield(self):
        shield = Shield(np.random.default_rng(3), 1400, 0.2)
        for work in shield.work:
            work()
        whole = shield.sharp[0].astype(int)

        def colour(far, turn=0.5):
            x, y = (int(700 + 696 * far * way) for way in (np.cos(turn), np.sin(turn)))
            return np.median(whole[y - 6:y + 7, x - 6:x + 7].reshape(-1, 4), axis=0)
        blue, green, red, there = np.array([colour(far) for far in (0.86, 0.72, 0.46, 0.33, 0.05)]).T
        self.assertTrue((there == 255).all())
        self.assertGreater(red[0], 3 * blue[0])  # red outside, then silver, then red...
        self.assertLess(np.ptp([red[1], green[1], blue[1]]), 25)
        self.assertGreater(red[2], 3 * blue[2])
        self.assertLess(np.ptp([red[3], green[3], blue[3]]), 25)
        self.assertGreater(blue[4], 3 * red[4])  # ...and a blue star on steel in the middle
        edges = [far for far, _ in Shield.RINGS]
        np.testing.assert_allclose(np.diff(edges), np.diff(edges).mean(), atol=0.002)  # all equally wide
        self.assertGreater(colour(0.25, -np.pi / 2)[0], 3 * colour(0.25, -np.pi / 2)[2])  # one point is up
        self.assertLess(np.ptp(colour(0.25, np.pi / 2)[:3]), 25)
        self.assertEqual(whole[0, 0, 3], 0)
        self.assertEqual(len(shield.blurred), len(shield.sharp))
        for level in shield.sharp + shield.blurred:
            self.assertEqual(level[level[..., 3] == 0].max(), 0)  # or there'd be stray dots around it

    def test_slow_steps_and_anyone_anywhere(self):
        room, frame, mask = scene()
        corner, tiny = np.zeros_like(mask), np.zeros_like(mask)
        corner[400:, :200] = 1
        tiny[300:312, 700:709] = 1
        for i, who in enumerate((0 * mask, np.ones_like(mask), corner, corner[:, ::-1].copy(), tiny, mask)):
            for j, hits in enumerate((0.8, 1.5, 2.5)):
                effect = Throw(room, who, (-1) ** j, hits, seed=i + 7 * j)
                self.run_through(effect, frame, who, (0.1, 1 / 12, 0.4, 1 / FPS)[(i + j) % 4])


class Cuts(unittest.TestCase):
    def run_through(self, effect, frame, dt=1 / FPS):
        """Every picture by when it's shown, and how long each took. `frame` can depend on the time."""
        shown, times = {}, []
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            while not effect.finished:
                self.assertLess(effect.clock, 6)
                self.assertFalse(effect.needs_person)
                webcam = frame(effect.clock + dt) if callable(frame) else frame
                start = time.perf_counter()
                picture = effect.step(webcam, None, dt)
                times.append(1000 * (time.perf_counter() - start))
                self.assertEqual((picture.shape, picture.dtype), (effect.room.shape, np.uint8))
                shown[effect.clock] = picture
        np.testing.assert_array_equal(picture, effect.room)
        return (lambda when: shown[min(shown, key=lambda clock: abs(clock - when))].astype(int)), times

    def test_two_cuts_and_then_it_falls_apart(self):
        room, frame, mask = scene()
        before = frame.copy()
        for side in (1, -1):
            effect = Slices(room, mask, side, seed=1, rest=0.3)
            at, times = self.run_through(effect, frame)
            if side == 1:
                print(f"\n  cuts: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
            np.testing.assert_array_equal(frame, before)
            new = lambda when: np.abs(at(when) - frame).max(axis=2) > 12
            self.assertFalse(new(0.3).any())
            for i, (first, last) in enumerate(((0.40, 0.44), (0.66, 0.70))):  # each blade goes through it...
                moving = [np.nonzero(new(when) & ~new(0.6 * i))[1].mean() for when in (first, last)]
                self.assertGreater((moving[1] - moving[0]) * side * (-1) ** i, 60)
            self.assertTrue(0 < new(1.2).mean() < 0.006)  # ...and leaves only a hairline

    def test_the_pieces_fall_out_of_the_picture(self):
        room, frame, mask = scene()
        frame[:] = 200, 40, 220
        for side in (1, -1):
            at, _ = self.run_through(Slices(room, mask, side, 1.6, seed=1), frame)
            photo = lambda when: (at(when)[..., 2] > 2 * at(when)[..., 1] + 30).mean()  # how much of it is left
            self.assertGreater(photo(1.68), 0.95)
            much = [photo(when) for when in (1.75, 1.9, 2.05, 2.2, 2.35, 2.5)]
            self.assertLess(np.diff(much).max(), -0.03)
            self.assertLess(much[-1], 0.05)

    def test_you_can_still_move_until_it_falls_apart(self):
        room, frame, mask = scene()
        other = 255 - frame
        effect = Slices(room, mask, 1, 1.6, seed=1)
        at, _ = self.run_through(effect, lambda clock: other if 1.0 < clock < 1.5 or clock > 1.72 else frame)
        self.assertGreater((np.abs(at(1.2) - other).max(axis=2) < 3).mean(), 0.99)
        self.assertGreater((np.abs(at(1.55) - frame).max(axis=2) < 3).mean(), 0.99)
        effect = Slices(room, mask, 1, 1.6, seed=1)
        same, _ = self.run_through(effect, frame)
        for when in (1.75, 1.9, 2.1, 2.3):  # from then on it's a photo
            np.testing.assert_array_equal(at(when), same(when))

    def test_four_pieces_make_the_whole_picture(self):
        room, _, mask = scene()
        for seed, spot in enumerate(((640, 400), (0, 0), (1280, 720), (500, 450), None)):
            effect = Slices(room, mask, (-1) ** seed, seed=seed, spot=spot)
            sizes = [cv2.contourArea(piece) for piece in effect.pieces]
            self.assertAlmostEqual(sum(sizes), 1280 * 720, delta=200)
            self.assertGreater(min(sizes), 0.05 * 1280 * 720)
            for piece in effect.pieces:  # all of them meet where the cuts cross
                self.assertLess(np.abs(piece - effect.spot).max(axis=1).min(), 0.01)
            left, right, upper, lower = effect.middles
            self.assertTrue(left[0] < upper[0] < right[0] and upper[1] < min(left[1], right[1]) < lower[1])

    def test_the_cuts_cross_in_your_heart(self):
        room, _, mask = scene()
        np.testing.assert_allclose(Slices(room, mask, 1, spot=(600, 430)).spot, (600, 430))
        np.testing.assert_allclose(Slices(room, mask, 1, spot=(60, 10)).spot, (0.36 * 1280, 0.48 * 720), atol=0.1)
        for seed in range(6):  # and your head stays in one piece, or that would be creepy
            effect = Slices(room, mask, 1, seed=seed)
            rows, columns = np.nonzero(mask[:260] > 0.5)
            for x, y in zip(columns[::97], rows[::97]):
                self.assertGreater(cv2.pointPolygonTest(effect.pieces[2], (float(x), float(y)), False), 0)

    def test_nothing_is_left_when_it_ends(self):
        room, frame, mask = scene()
        for falls in (1.2, 1.6, 3.0):
            for seed in range(4):
                effect = Slices(room, mask, (-1) ** seed, falls, seed=seed, spot=(500 + 90 * seed, 330 + 50 * seed))
                at, _ = self.run_through(effect, frame, 0.02)
                self.assertLess(np.abs(at(effect.seconds - 0.04) - room).max(), 8)

    def test_slow_steps_and_anyone_anywhere(self):
        room, frame, mask = scene()
        corner, tiny = np.zeros_like(mask), np.zeros_like(mask)
        corner[400:, :200] = 1
        tiny[300:312, 700:709] = 1
        for i, who in enumerate((0 * mask, np.ones_like(mask), corner, corner[:, ::-1].copy(), tiny, mask)):
            for j, falls in enumerate((1.2, 1.6, 3.0)):
                effect = Slices(room, who, (-1) ** j, falls, seed=i + 7 * j)
                self.run_through(effect, frame, (0.1, 1 / 12, 0.4, 1 / FPS)[(i + j) % 4])


class Slashed(unittest.TestCase):
    run_through = Cuts.run_through
    LEFT, RIGHT, UP = ((900, 300), (400, 380)), ((380, 300), (900, 380)), ((900, 500), (420, 250))

    def test_three_slashes_go_the_way_of_your_fist(self):
        room, frame, mask = scene()
        before = frame.copy()
        for path, across, down in ((self.LEFT, -1, 1), (self.RIGHT, 1, 1), (self.UP, -1, -1)):
            effect = Slashes(room, mask, 1, seed=1, path=path)
            at, times = self.run_through(effect, frame, 1 / 60)
            if path is self.LEFT:
                print(f"\n  slashes: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
            np.testing.assert_array_equal(frame, before)
            new = lambda when: np.abs(at(when) - frame).max(axis=2) > 12
            self.assertFalse(new(0.05).any())
            early, late = (np.mean(np.nonzero(new(when)), axis=1) for when in (0.1, 0.2))
            self.assertGreater((late[1] - early[1]) * across, 150)
            for line in effect.lines:
                x, y = line[1] - line[0]
                self.assertTrue(x * across > 0 and y * down > 0)
            self.assertLess(new(0.26).mean(), 0.06)  # only thin lines are left, but not for long

    def test_the_strips_fly_out_of_the_picture(self):
        room, frame, mask = scene()
        frame[:] = 200, 40, 220
        for path in (self.LEFT, self.RIGHT, self.UP, None):
            effect = Slashes(room, mask, 1, seed=1, path=path)
            self.assertLess(effect.falls - max(effect.CUTS) - effect.SWEEP / 2, 0.1)  # right after the slashes
            at, _ = self.run_through(effect, frame)
            photo = lambda when: (at(when)[..., 2] > 2 * at(when)[..., 1] + 30).mean()  # how much of it is left
            much = [photo(when) for when in (0.3, 0.45, 0.6, 0.75, 0.9, 1.05)]
            self.assertGreater(much[0], 0.85)
            self.assertLess(np.diff(much).max(), -0.03)
            self.assertLess(much[-1], 0.12)

    def test_from_then_on_it_is_a_photo(self):
        room, frame, mask = scene()
        other = 255 - frame
        same, _ = self.run_through(Slashes(room, mask, 1, seed=1), frame)
        moved, _ = self.run_through(Slashes(room, mask, 1, seed=1), lambda clock: other if clock > 0.31 else frame)
        for when in (0.35, 0.6, 0.9):
            np.testing.assert_array_equal(same(when), moved(when))

    def test_four_strips_make_the_whole_picture(self):
        room, _, mask = scene()
        for path in (self.LEFT, self.RIGHT, self.UP, None, ((0, 0), (1280, 720)), ((1280, 720), (1270, 0)),
                     ((600, 700), (200, 719)), ((640, 5), (900, 2))):
            for side in (1, -1):
                effect = Slashes(room, mask, side, path=path)
                sizes = [cv2.contourArea(piece) for piece in effect.pieces]
                self.assertEqual(len(sizes), 4)
                self.assertAlmostEqual(sum(sizes), 1280 * 720, delta=200)
                self.assertGreater(min(sizes), 0.02 * 1280 * 720)
                self.assertTrue(np.all(np.diff([y for _, y in effect.middles]) > 0))  # from the top down

    def test_your_face_stays_in_one_piece(self):
        """Or that would be creepy."""
        room, _, mask = scene()
        rows, columns = np.nonzero(mask[:260] > 0.5)
        head = [(float(x), float(y)) for x, y in zip(columns[::97], rows[::97])]
        for angle in np.arange(0, 2 * np.pi, np.pi / 8):
            way = 300 * np.float32([np.cos(angle), np.sin(angle)])
            for middle in ((640, 100), (640, 260), (500, 420), (900, 650)):
                effect = Slashes(room, mask, 1, path=(middle - way, middle + way))
                for point in head:
                    self.assertGreater(cv2.pointPolygonTest(effect.pieces[0], point, False), 0, (angle, middle))
                for x, y, eyes in ((300, 250, 60), (980, 330, 90), (640, 400, 110)):  # or wherever your face is
                    face = np.float32([(x - eyes / 2, y), (x + eyes / 2, y), (x, y + 0.5 * eyes), (x, y + eyes),
                                       (x - eyes, y + 0.2 * eyes), (x + eyes, y + 0.2 * eyes)])
                    effect = Slashes(room, mask, 1, path=(middle - way, middle + way), face=face)
                    for point in face:
                        inside = cv2.pointPolygonTest(effect.pieces[0], (float(point[0]), float(point[1])), True)
                        self.assertGreater(inside, 0.1 * eyes, (angle, middle, x))

    def test_nothing_is_left_when_it_ends(self):
        room, frame, mask = scene()
        for falls in (0.27, 0.5, 1.0):
            for seed, path in enumerate((self.LEFT, self.RIGHT, self.UP, None)):
                effect = Slashes(room, mask, (-1) ** seed, falls, seed=seed, path=path)
                at, _ = self.run_through(effect, frame, 0.02)
                self.assertLess(np.abs(at(effect.seconds - 0.04) - room).max(), 8, (falls, seed))

    def test_slow_steps_and_anyone_anywhere(self):
        room, frame, mask = scene()
        corner, tiny = np.zeros_like(mask), np.zeros_like(mask)
        corner[400:, :200] = 1
        tiny[300:312, 700:709] = 1
        for i, who in enumerate((0 * mask, np.ones_like(mask), corner, corner[:, ::-1].copy(), tiny, mask)):
            for j, path in enumerate((None, self.LEFT, self.UP)):
                effect = Slashes(room, who, (-1) ** j, seed=i + 7 * j, path=path)
                self.run_through(effect, frame, (0.1, 1 / 12, 0.4, 1 / FPS)[(i + j) % 4])


class Cards(unittest.TestCase):
    """The card in your hand, and how it flies."""

    def held(self, *hands, frame=None, dt=1 / FPS):
        """The card after it was held like this, each time for one picture, and what others saw last."""
        frame, card = scene()[1] if frame is None else frame, HeldCard(Card())
        for i, hand in enumerate(hands):
            card.follow(i * dt, 0.0 if hand is not False else None, hand and self.grip(i * dt, hand))
            shown = card.draw(frame)
        return card, shown

    @staticmethod
    def grip(t, hand):
        points, _, _, flat = hand
        near = nearness(points, flat)
        return Grip(t, flat[[0, 5, 9, 13, 17]].mean(axis=0), flat[[8, 12]].mean(axis=0), palm_length(flat), near,
                    min(straightness(points, finger) for finger in FINGERS[:2]), True, flat, fingers_lie(points),
                    steady=near, fits=flat)

    def followed(self, *hands):
        """The card in a hand that's seen like this, each time for one picture, and how others saw it each time."""
        detector, card, lies = ThrowDetector(), HeldCard(Card()), []
        for i, hand in enumerate(hands):
            self.assertIsNone(detector.update(i / FPS, {"Right": hand}, arms({"Right": hand})))
            card.follow(i / FPS, detector.card, detector.looks[-1] if detector.looks else None)
            lies.append(None if card.at is None else card.lies)
        return card, lies

    def test_it_is_between_your_fingertips(self):
        room, frame, _ = scene()
        before = frame.copy()
        for x, y, size, tilt, turned in ((0.7, 0.6, 1100, 0, 0), (0.3, 0.5, 700, 25, 180), (0.5, 0.75, 1800, -30, 0)):
            hand = pinched(x, y, size, tilt=tilt, turned=turned)
            card, shown = self.held(*[hand] * 30, frame=frame)
            np.testing.assert_array_equal(frame, before)
            tips, knuckles = hand[3][[8, 12]].mean(axis=0), hand[3][[5, 9]].mean(axis=0)
            up = (tips - knuckles) / np.linalg.norm(tips - knuckles)
            self.assertGreater((card.at - tips) @ up, 0.1 * card.tall)  # above them, and it goes on in their direction
            self.assertLess(abs((card.at - tips) @ (-up[1], up[0])), 0.05 * card.tall)
            self.assertAlmostEqual(card.tall / palm_length(hand[3]), 1.05, delta=0.2)
            changed = np.abs(shown.astype(int) - frame).max(axis=2) > 40
            places = np.mean(np.nonzero(changed)[::-1], axis=1)
            self.assertLess(np.linalg.norm(places - card.at), 0.12 * card.tall)
            self.assertGreater(changed.sum(), 0.6 * 0.7 * card.tall ** 2)

    def test_one_finger_is_in_front_of_it(self):
        """The other one is behind it. If you see its back, it's the other way around."""
        for turned, front in ((0, 8), (180, 12)):
            frame = np.full((720, 1280, 3), 110, np.uint8)
            hands = [pinched(0.5, 0.7, 1500, turned=turned * ease(i, 12, 20)) for i in range(40)]
            flat = hands[-1][3]
            for finger in (8, 12):
                for a, b in zip(flat[finger - 3:finger], flat[finger - 2:finger + 1]):
                    cv2.line(frame, *(tuple(int(n) for n in at) for at in (a, b)), (60, 90, 150), 32, cv2.LINE_AA)
            card, _ = self.held(*hands, frame=frame)
            shown = np.float32(card.card.corners(card.at, card.tall, card.lies)[:4, :2])
            covers = lambda at: abs(cv2.pointPolygonTest(shown, (float(at[0]), float(at[1])), True))
            card.there, card.charge, card.front = 1.0, 0.0, flat  # without light, or your fingers would change too
            picture = card.draw(frame)
            for finger in (8, 12):
                at = flat[finger] + 0.1 * (flat[finger - 1] - flat[finger])
                self.assertGreater(covers(at), 3)
                x, y = np.round(at).astype(int)
                same = np.abs(picture[y, x].astype(int) - frame[y, x]).max() < 30
                self.assertEqual(same, finger == front, (turned, finger))

    @staticmethod
    def sides(card):
        """How long its left, right, top and bottom edges seem, each compared to a card that faces the camera."""
        spots = card.card.corners(card.at, card.tall, card.lies)[:4, :2]
        long = [np.linalg.norm(spots[a] - spots[b]) / card.tall for a, b in ((0, 3), (1, 2), (0, 1), (3, 2))]
        return np.divide(long, (1, 1, Card.WIDE / Card.TALL, Card.WIDE / Card.TALL))

    def test_it_turns_with_your_hand(self):
        turning = lambda first, frames=12, **ends: [
            pinched(0.6, 0.6, 1500, **{what: (first if what == "turned" else 0) + angle * ease(i, 0, 10)
                                       for what, angle in ends.items()}) for i in range(frames)]
        for first in (0, 180):  # your palm or the back of your hand
            hold = [pinched(0.6, 0.6, 1500, turned=first)] * 10
            for angle in (-32, 32):  # one side comes nearer
                card, _ = self.held(*hold, *turning(first, 20, turned=angle))
                left, right, top, bottom = self.sides(card)
                self.assertAlmostEqual((top + bottom) / 2, np.cos(np.radians(32)), delta=0.03)
                self.assertGreater((right - left) * angle, 0.02 * abs(angle), (first, angle))
            card, _ = self.held(*hold, *turning(first, 20, turned=0, forward=45))
            left, right, top, bottom = self.sides(card)  # your fingers point towards the camera
            self.assertAlmostEqual((left + right) / 2, np.cos(np.radians(45)), delta=0.05)
            self.assertGreater(top, bottom + 0.05)
            for angle in (-50, 50):
                card, _ = self.held(*hold, *turning(first, 20, turned=0, tilt=angle))
                self.assertAlmostEqual(np.degrees(card.turn), angle, delta=1)
                np.testing.assert_allclose(self.sides(card), 1, atol=0.03)

    def test_through_every_angle(self):
        """It never stops, and never turns back by itself: it lies as if it was fixed to your hand."""
        for what, way in StiffHands.WAYS.items():
            for first in (0, 180):
                hands = [pinched(0.6, 0.6, 1500, **{"turned": first, **{
                    turn: (first if turn == "turned" else 0) + angle * ease(i, 24, 45) for turn, angle in way.items()}})
                    for i in range(80)]
                card, lies = self.followed(*hands)
                np.testing.assert_allclose(card.lies.T @ card.lies, np.eye(3), atol=1e-6)
                self.assertGreater(lies[22][2, 2], 0.95, what)  # at first you see its face
                fixed = fingers_lie(hands[22][0]).T @ lies[22]
                off = [apart(now, fingers_lie(hand[0]) @ fixed) for now, hand in list(zip(lies, hands))[24:]]
                self.assertLess(np.median(off), 12, (what, first))
                self.assertLess(off[-1], 8, (what, first))

    def test_it_has_its_size_at_once(self):
        for size in (600, 1500):
            hand = pinched(0.6, 0.6, size)
            card, lies = self.followed(*[hand] * 11)
            self.assertIsNone(lies[8])
            self.assertAlmostEqual(card.tall / (HeldCard.TALL * nearness(hand[0], hand[3])), 1, delta=0.05)

    def test_you_see_its_back_and_its_edge(self):
        frame, card = np.full((720, 1280, 3), 90, np.uint8), HeldCard(Card())
        card.at, card.tall, card.there, card.speed = np.float64([640, 360]), 200, 1.0, np.zeros(2)
        seen = {}
        for degrees in range(0, 360, 5):
            for way in ((0, 1, 0), (1, 0, 0), (0.6, 0.8, 0)):
                card.lies, card.shape = cv2.Rodrigues(np.radians(degrees) * np.float64(way))[0], None
                new = np.abs(card.draw(frame).astype(int) - frame).max(axis=2) > 25
                seen[degrees, way] = new.sum()
                self.assertGreater(new.sum(), 250, (degrees, way))  # never nothing, also if it's exactly edge-on
                across = card.card.corners(card.at, card.tall, card.lies)[:4, :2]
                area = cv2.contourArea(np.float32(across))
                self.assertLess(abs(new.sum() - area), 0.06 * area + 1300, (degrees, way))
        sides = []
        for degrees in (0, 180):
            card.lies, card.shape = cv2.Rodrigues(np.radians(degrees) * np.float64([0, 1, 0]))[0], None
            sides.append(card.draw(frame)[300:420, 600:680].reshape(-1, 3))
        self.assertGreater(np.percentile(sides[0], 90), 220)  # paper
        blue, green, red = np.median(sides[1], axis=0)
        self.assertTrue(blue > green + 25 and red > green + 10, (blue, green, red))  # purple

    def test_it_gets_charged_and_goes_away_again(self):
        _, frame, _ = scene()
        pink = lambda shown: float((shown.astype(int) - frame)[..., [0, 2]].clip(0).sum())
        hand = pinched(0.75, 0.6)
        card, _ = self.held(hand)
        self.assertEqual(card.charge, 0)
        light = [pink(self.held(*[hand] * n, frame=frame)[1]) for n in (8, 18, 32)]
        self.assertTrue(light[0] < light[1] < light[2], light)
        for gone in (None, False):  # it's put away, or nobody sees your hand any more
            card, shown = self.held(*[hand] * 20, *[gone] * 18, frame=frame)
            self.assertEqual(card.there, 0)
            self.assertIs(shown, frame)
        card = HeldCard(Card())
        self.assertIs(card.draw(frame), frame)

    def test_one_wrong_look_does_not_move_it(self):
        right, wrong = pinched(0.7, 0.6), pinched(0.7, 0.6, bent=(0.95,) * 4)
        steady, _ = self.followed(*[right] * 30)
        for looks in ([wrong], [wrong, right], [wrong, wrong, right, wrong, right]):
            card, _ = self.followed(*[right] * 30, *looks)
            self.assertLess(np.linalg.norm(card.at - steady.at), 0.12 * steady.tall)
            self.assertLess(apart(card.lies, steady.lies), 8)

    def test_it_never_leaves_the_picture_before_it_is_thrown(self):
        for x, y in ((0.7, 1.3), (1.2, 0.5), (0.5, -0.6)):
            way = [pinched(0.6 + (x - 0.6) * u, 0.5 + (y - 0.5) * u) for u in np.linspace(0, 0.5, 5)]
            card, _ = self.held(*[pinched(0.6, 0.5)] * 9, *way, *[None] * 8)
            self.assertTrue(np.all((card.at > 0) & (card.at < (1280, 720))), (x, y, card.at))

    def run_through(self, effect, frames, dt=1 / FPS):
        """Every picture by when it's shown, and how long each took. `frames` gives the webcam's picture at a time."""
        shown, times = {}, []
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            while not effect.finished:
                self.assertLess(effect.clock, 6)
                self.assertFalse(effect.needs_person or effect.needs_face)
                start = time.perf_counter()
                picture = effect.step(frames(effect.clock), None, dt)
                times.append(1000 * (time.perf_counter() - start))
                self.assertEqual((picture.shape, picture.dtype), (effect.room.shape, np.uint8))
                if effect.clock >= effect.seconds:
                    np.testing.assert_array_equal(picture, effect.room)
                shown[effect.clock - effect.hits] = picture
        return lambda when: shown[min(shown, key=lambda other: abs(other - when))], times

    def test_it_leaves_your_hand_and_comes_closer(self):
        room, frame, mask = scene()
        before = frame.copy()
        for x, side in ((0.72, 1), (0.25, -1)):
            card, _ = self.held(*[pinched(x, 0.5)] * 30)
            at, times = self.run_through(CardThrow(room, mask, side, held=card, seed=1), lambda t: frame)
            print(f"\n  card: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
            np.testing.assert_array_equal(frame, before)
            new = lambda when: np.abs(at(when).astype(int) - frame).max(axis=2) > 70
            self.assertLess(np.linalg.norm(np.mean(np.nonzero(new(-0.57))[::-1], axis=1) - card.at), 0.35 * card.tall)
            much = [new(when).mean() for when in (-0.57, -0.4, -0.2, -0.1, -0.03)]
            self.assertTrue(np.all(np.diff(much) > 0), much)
            self.assertLess(much[0], 0.02)
            self.assertGreater(much[-1], 0.9)  # it covers everything when it hits
            self.assertGreater(at(0.03).mean(axis=(0, 1))[[0, 2]].min(), 220)  # and everything is pink then

    def test_it_flies_like_a_real_card(self):
        room, _, mask = scene()
        for x, side, how in ((0.25, -1, {}), (0.75, 1, {}), (0.3, -1, dict(tilt=25, turned=20)),
                             (0.7, 1, dict(tilt=-60, forward=50)), (0.5, 1, dict(tilt=170)),
                             (0.6, 1, dict(turned=175)), (0.4, -1, dict(turned=90)), (0.6, 1, dict(forward=88))):
            card, _ = self.held(*[pinched(x, 0.5, 1500)] * 20, *[pinched(x, 0.5, 1500, **how)] * 20)
            effect = CardThrow(room, mask, side, held=card, seed=1)
            np.testing.assert_allclose(effect._lies(0.0), card.lies, atol=1e-6)  # it starts like in your hand
            np.testing.assert_allclose(effect._where(0.0)[0], card.at)
            self.assertAlmostEqual(effect._where(0.0)[1], card.tall)
            step, times = 0.01, np.arange(effect.FLICK, effect.STANDS * effect.hits - 0.011, 0.01)
            face = np.array([effect._lies(t)[:, 2] for t in times])  # away from the camera, and up
            np.testing.assert_allclose(face[:, 2], np.sin(effect.OPEN), atol=1e-6)  # almost edge-on
            self.assertTrue(np.all(face[:, 1] < 0))
            leans = np.degrees(np.arctan2(face[:, 0], -face[:, 1]))  # to the right in the picture
            self.assertTrue(np.all(np.diff(leans) * side < 0))  # it rolls over to one side, and ever slower
            self.assertTrue(np.all(np.diff(np.abs(np.diff(leans))) < 0))
            spins = []
            for t in times:  # how far it turns around the line through its face
                turn = cv2.Rodrigues(effect._lies(t + step) @ effect._lies(t).T)[0].ravel()
                spins.append(turn @ effect._lies(t)[:, 2] / step)
            np.testing.assert_allclose(spins, side * 2 * np.pi * effect.SPINS / effect.hits, rtol=0.06)
            self.assertGreater(effect._lies(effect.hits)[2, 2], 0.999)  # it hits the camera with its face
            sizes = np.array([effect._where(t)[1] for t in np.linspace(0, effect.hits, 30)])
            np.testing.assert_allclose(np.diff(1 / sizes), np.diff(1 / sizes)[0], rtol=1e-3)  # at a constant speed
            self.assertAlmostEqual(sizes[-1], effect.LARGE * len(room) / 720, delta=1)

    def test_a_card_from_far_away_can_be_seen_too(self):
        room, _, mask = scene()
        for size in (200, 500, 1100):
            card, _ = self.held(*[pinched(0.7, 0.5, size)] * 20)
            effect = CardThrow(room, mask, 1, held=card, seed=1)
            sizes = np.array([effect._where(t)[1] for t in np.linspace(0, effect.hits, 31)])
            self.assertGreater(sizes[15], 235 * len(room) / 720)
            self.assertTrue(np.all(np.diff(sizes) > 0))

    def test_you_are_gone_when_it_bursts(self):
        room, frame, mask = scene()
        other = 255 - frame
        same, _ = self.run_through(CardThrow(room, mask, 1, seed=1), lambda t: frame)
        moved, _ = self.run_through(CardThrow(room, mask, 1, seed=1), lambda t: frame if t < 0.55 else other)
        for when in (0.02, 0.1, 0.3, 0.6, 0.9):
            np.testing.assert_array_equal(same(when), moved(when))
        self.assertLess(np.abs(same(0.9).astype(int) - room).mean(), 1.5)

    def test_nothing_is_left_when_it_ends(self):
        room, frame, mask = scene()
        for seed, hits in enumerate((0.35, 0.6, 1.5)):
            effect = CardThrow(room, mask, (-1) ** seed, hits, seed=seed, rest=0.3)
            at, _ = self.run_through(effect, lambda t: frame, 0.02)
            self.assertLess(np.abs(at(effect.FADES - 0.03).astype(int) - room).max(), 12, hits)

    def test_slow_steps_and_from_anywhere(self):
        room, frame, mask = scene()
        for i, (x, y, size) in enumerate(((0.5, 0.5, 1100), (0.02, 0.1, 500), (0.98, 0.95, 3000), (0.5, 1.05, 1500),
                                          (0.7, 0.4, 250))):
            card, _ = self.held(*[pinched(x, y, size, forward=80 * (i % 2))] * 9, None)
            for dt in (0.1, 1 / 12, 0.4, 1 / FPS):
                self.run_through(CardThrow(room, mask, (-1) ** i, held=card, seed=i), lambda t: frame, dt)


class Blossoms(unittest.TestCase):
    """The flower that grows out of your hand while it opens."""

    @staticmethod
    def opened(hand, grown=1.0):
        points, _, _, flat = hand
        return SimpleNamespace(points=points, flat=flat, at=flat[[0, 5, 9, 13, 17]].mean(axis=0),
                               size=palm_length(flat), grown=grown)

    def held(self, *hands, frame):
        """The flower after your hand was like this, each time for one picture, and what others saw last."""
        flower, before = HeldFlower(Flower(1)), frame.copy()
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            for i, hand in enumerate(hands):
                flower.follow(i / FPS, hand)
                shown = flower.draw(frame)
        np.testing.assert_array_equal(frame, before)
        return flower, shown

    def test_nothing_changes_without_it(self):
        _, frame, _ = scene()
        hand = pinched(bent=(0, 0, 0, 0))
        for hands in ([None], [self.opened(hand, 0.0)] * 5, [self.opened(hand)] * 20 + [None] * 20):
            flower, shown = self.held(*hands, frame=frame)
            self.assertIs(shown, frame)
            self.assertIsNone(flower.at)

    def test_it_grows_out_of_your_hand(self):
        frame, sizes = np.full((720, 1280, 3), 90, np.uint8), []
        for x, y, size, turned in ((0.7, 0.6, 900, 20), (0.3, 0.7, 900, 180), (0.5, 0.75, 1400, -35)):
            hand, much = pinched(x, y, size, bent=(0, 0, 0, 0), turned=turned), []
            for grown in (0.1, 0.4, 0.7, 1.0):
                flower, shown = self.held(*[self.opened(hand, grown)] * 15, frame=frame)
                new = np.abs(shown.astype(int) - frame).max(axis=2) > 25
                much.append(new.sum())
            self.assertTrue(np.all(np.diff(much) > 0), much)
            rows, columns = np.nonzero(new)
            middle, long = hand[3][[0, 5, 9, 13, 17]].mean(axis=0), palm_length(hand[3])
            self.assertLess(abs(columns.mean() - middle[0]), 0.9 * long)
            self.assertLess(rows.min(), middle[1] - 0.8 * long)  # it goes up from there
            self.assertLess(rows.max(), middle[1] + 0.4 * long)
            sizes.append(new.sum() / long ** 2)
        self.assertLess(max(sizes) / min(sizes), 1.6)  # it's as large as your hand is

    def test_it_is_white_and_as_bright_as_your_room(self):
        hand, light = pinched(0.5, 0.7, 1500, bent=(0, 0, 0, 0)), []
        for tone in (20, 90, 200):
            frame = np.full((720, 1280, 3), tone, np.uint8)
            _, shown = self.held(*[self.opened(hand)] * 15, frame=frame)
            new = shown[np.abs(shown.astype(int) - frame).max(axis=2) > 25].astype(int)
            pale = new[new.min(axis=1) > 0.7 * new.max(axis=1)]
            self.assertGreater(len(pale), 0.3 * len(new))
            light.append(np.percentile(pale.mean(axis=1), 80))
        self.assertTrue(np.all(np.diff(light) > 8), light)
        self.assertGreater(light[0], 110)  # but it can always be seen

    def test_what_is_in_front_of_it_hides_it(self):
        frame, flower = np.full((720, 1280, 3), 90, np.uint8), Flower(1)
        draw = lambda *hides: flower.draw(picture := frame.copy(), (640, 500), (0, 0, -1), 200, 1.0, 1.0,
                                          hides=hides) or picture
        whole = draw()
        blossom = np.mean(np.nonzero((np.abs(whole.astype(int) - frame).min(axis=2) > 90))[::-1], axis=1)
        x, y = (blossom - (640, 500)).round()
        for depth, hidden in ((-900, True), (900, False)):
            line = np.array([(x - 150, y, depth), (x + 150, y, depth)])
            picture = draw((line, 40.0))
            band = np.s_[round(500 + y) - 15:round(500 + y) + 15, round(640 + x) - 40:round(640 + x) + 40]
            np.testing.assert_array_equal(picture[band], (frame if hidden else whole)[band])
            above = np.s_[:round(500 + y) - 25]
            np.testing.assert_array_equal(picture[above], whole[above])

    def test_it_follows_your_hand_and_wilts_without_it(self):
        frame = scene()[1]
        near, far = (self.opened(pinched(x, 0.6, bent=(0, 0, 0, 0))) for x in (0.5, 0.6))
        flower, _ = self.held(*[near] * 15, *[far] * 6, frame=frame)
        self.assertLess(np.linalg.norm(flower.at - far.at), 6)
        for gone, there in ((4, 1.0), (9, 0.75), (17, 0.0)):  # it waits for it at first
            flower, _ = self.held(*[near] * 15, *[None] * gone, frame=frame)
            self.assertAlmostEqual(flower.grown, there, delta=0.15)

    def test_from_any_side_and_beyond_the_edge(self):
        frame, rng, times = scene()[1], np.random.default_rng(8), []
        for i in range(60):
            x, y, size = rng.uniform(-0.2, 1.2), rng.uniform(-0.2, 1.3), rng.choice((150, 500, 1100, 2500, 5000))
            hand = pinched(x, y, size, rng.uniform(-90, 90), rng.uniform(0, 1, 4), turned=rng.uniform(0, 360),
                           tilt=rng.uniform(-180, 180))
            flower, _ = self.held(self.opened(hand), self.opened(hand, rng.uniform(0, 1)), frame=frame)
            start = time.perf_counter()
            flower.draw(frame)
            times.append(1000 * (time.perf_counter() - start))
        print(f"\n  flower: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")


class Nests(unittest.TestCase):
    """The branches that weave a nest around you."""

    @classmethod
    def setUpClass(cls):
        from characters import PICTURES
        cls.wood = Branches(PICTURES / "nest")

    def run_through(self, effect, frames, mask, dt=1 / FPS):
        """Every picture by when it's shown, and how long each took. `frames` gives the webcam's picture at a time."""
        shown, times = {}, []
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            while not effect.finished:
                self.assertLess(effect.clock, 9)
                start = time.perf_counter()
                picture = effect.step(frames(effect.clock), mask if effect.needs_person else None, dt)
                times.append(1000 * (time.perf_counter() - start))
                self.assertEqual((picture.shape, picture.dtype), (effect.room.shape, np.uint8))
                if effect.clock >= effect.seconds:
                    np.testing.assert_array_equal(picture, effect.room)
                shown[effect.clock] = picture
        return lambda when: shown[min(shown, key=lambda other: abs(other - when))], times

    def test_it_closes_around_you_and_opens_again(self):
        room, frame, mask = scene()
        before, effect = frame.copy(), Nest(room, mask, 1, wood=self.wood, seed=1)
        at, times = self.run_through(effect, lambda t: frame, mask)
        print(f"\n  nest: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
        np.testing.assert_array_equal(frame, before)
        covered = lambda when, behind: (np.abs(at(when).astype(int) - behind).max(axis=2) > 25).mean()
        much = [covered(share * effect.closes, frame) for share in (0.02, 0.2, 0.4, 0.6, 0.8, 1.0)]
        self.assertLess(much[0], 0.02)  # there's nothing at first
        self.assertTrue(np.all(np.diff(much) > 0.01), much)
        self.assertGreater(much[-1], 0.99)
        opens = effect.closes + effect.OPENS
        much = [covered(opens + share * (effect.GONE - effect.OPENS), room) for share in (0, 0.4, 0.7, 0.85, 1.05)]
        self.assertTrue(np.all(np.diff(much) < -0.01), much)
        self.assertLess(much[-1], 0.05)  # only a few seeds are left then
        self.assertLess(covered(effect.seconds - 0.04, room), 0.003)

    def test_you_are_gone_when_it_opens(self):
        room, frame, mask = scene()
        for closes in (1.3, 2.0):
            make = lambda: Nest(room, mask, 1, closes, wood=self.wood, seed=2)
            same, _ = self.run_through(make(), lambda t: frame, mask)
            moved, _ = self.run_through(make(), lambda t: frame if t < closes - 1.5 / FPS else 255 - frame, mask)
            for when in np.linspace(closes, closes + 1.7, 12):
                np.testing.assert_array_equal(same(when), moved(when))  # not a pixel of you can be seen any more
            inside = same(closes + 0.2)
            self.assertTrue(20 < inside.mean() < 110, inside.mean())  # it's dark in there, but not black
            self.assertGreater((inside.min(axis=2) > 150).mean(), 0.0003)  # and seeds glow

    def test_the_first_branches_grow_behind_you(self):
        room, frame, mask = scene()
        effect = Nest(room, mask, 1, wood=SimpleNamespace(layers=self.wood.layers[:1]), seed=3)
        effect.born[:] = 99  # no seeds
        while effect._grown(effect.clock) < 0.45:  # later it gets dark
            picture = effect.step(frame, mask, 1 / FPS)
        changed = np.abs(picture.astype(int) - frame).max(axis=2) > 25
        self.assertLess(changed[mask > 0.99].mean(), 0.002)
        self.assertGreater(changed[mask < 0.01].mean(), 0.1)

    def test_the_seeds_fly_out_of_your_flower(self):
        room, frame, mask = scene()
        hand = Blossoms.opened(pinched(0.72, 0.6, bent=(0, 0, 0, 0)))
        flower = HeldFlower(Flower(1))
        for i in range(20):
            flower.follow(i / FPS, hand)
        effect = Nest(room, mask, 1, wood=self.wood, flower=flower, seed=4)
        self.assertLess(np.linalg.norm(effect.at[:effect.FIRST] - flower.top, axis=1).max(), 0.5 * flower.size)
        at, _ = self.run_through(effect, lambda t: frame, mask)
        x, y = np.int32(flower.top)
        new = lambda when: np.abs(at(when)[y - 40:y + 40, x - 40:x + 40].astype(int)
                                  - frame[y - 40:y + 40, x - 40:x + 40]).mean()
        self.assertGreater(new(0.03), 25)  # it's still in your hand
        effect = Nest(room, mask, 1, wood=self.wood, seed=4)
        self.assertGreater(effect.at[:, 0].std(), 200)  # without a flower they're everywhere

    def test_your_own_sound_can_be_shorter_or_longer(self):
        room, frame, mask = scene()
        for closes, rest in ((1.2, 0.0), (3.2, 0.6)):
            effect = Nest(room, mask, -1, closes, rest, self.wood, seed=5)
            effect.born[:] = 99  # no seeds
            while effect.clock < closes:
                picture = effect.step(frame, mask, 1 / FPS)
            self.assertLess(picture[effect.cover < 60].max(), 16)  # it's dark behind the branches when it's closed
            while not effect.finished:
                picture = effect.step(frame, None, 1 / FPS)
            self.assertAlmostEqual(effect.clock, closes + Nest.GONE + Nest.FADES + rest, delta=1.5 / FPS)
            np.testing.assert_array_equal(picture, room)

    def test_slow_steps_and_other_people(self):
        for i, (width, height) in enumerate(((1280, 720), (1280, 720), (640, 480))):
            room, frame, mask = (cv2.resize(one, (width, height)) for one in scene())
            for who in (mask, 0 * mask, np.ones_like(mask)):
                effect = Nest(room, who, 1, wood=self.wood, seed=i)
                self.run_through(effect, lambda t: frame, who, (0.1, 1 / 12, 0.4)[i])

    def test_its_pictures_are_there(self):
        from characters import PICTURES
        self.assertEqual({path.name for path in (PICTURES / "nest").iterdir()},
                         {f"{i}.{kind}" for i in range(Branches.LAYERS) for kind in ("jpg", "png")})
        credits = (PICTURES / "CREDITS.md").read_text("utf-8")
        self.assertIn("`nest`", credits)
        for colour, covers, when in self.wood.layers:
            self.assertEqual((colour.shape, covers.shape, when.shape), ((720, 1280, 3), (720, 1280), (720, 1280)))
        together = np.max([np.where(when <= Branches.ALL, covers, 0) for _, covers, when in self.wood.layers], axis=0)
        self.assertGreater((together == 255).mean(), 0.88)
        _, _, gaps, _ = cv2.connectedComponentsWithStats(np.uint8(together < 200))
        self.assertLess(gaps[1:, cv2.CC_STAT_AREA].max(), 0.01 * together.size)  # there are only small gaps in it


class Portals(unittest.TestCase):
    PLACE = np.full((720, 1280, 3), (60, 200, 40), np.uint8)  # nothing else in the scene is as green

    def run_through(self, effect, frame, mask, dt=1 / FPS):
        """Every picture by when it's shown, and how long each took."""
        shown, times = {}, []
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            while not effect.finished:
                self.assertLess(effect.clock, 6)
                start = time.perf_counter()
                picture = effect.step(frame, mask.copy() if effect.needs_person else None, dt)
                times.append(1000 * (time.perf_counter() - start))
                self.assertEqual((picture.shape, picture.dtype), (effect.room.shape, np.uint8))
                if effect.clock < effect.seconds:
                    self.assertEqual(effect.needs_person, effect.clock < effect.shuts)
                shown[effect.clock] = picture
        np.testing.assert_array_equal(picture, effect.room)
        return (lambda when: shown[min(shown, key=lambda clock: abs(clock - when))].astype(int)), times

    @staticmethod
    def green(picture):
        return (picture[..., 1] > 2.2 * picture[..., 2]) & (picture[..., 1] > 2.2 * picture[..., 0])

    def test_a_ring_of_sparks_opens_where_you_drew_it(self):
        room, frame, mask = scene()
        before, steps = frame.copy(), np.linspace(0, 2 * np.pi, 90, endpoint=False)
        for x, y, radius, turn in ((230, 300, 120, 1), (1050, 250, 90, -1)):
            effect = Portal(room, mask, 1, self.PLACE, seed=1, rest=0.2, circle=(x, y, radius, turn, 0.5))
            at, times = self.run_through(effect, frame, mask)
            print(f"\n  portal: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
            np.testing.assert_array_equal(frame, before)
            self.assertTrue(effect.needs_hands is False)

            def burns(when, ways):  # at how many of these places the ring burns
                where = np.int32(np.round((x + radius * np.cos(ways), y + radius * np.sin(ways)))).T
                return np.mean([at(when)[b - 3:b + 4, a - 3:a + 4, 2].max() > 225 for a, b in where])
            self.assertGreater(burns(0.10, 0.5 + turn * np.linspace(0.05, 1.8, 40)), 0.9)  # it starts at your fingers...
            self.assertLess(burns(0.10, 0.5 - turn * np.linspace(1.2, 3.0, 40)), 0.6)  # ...and goes the way you went
            self.assertGreater(burns(0.33, steps), 0.95)
            rows, columns = np.mgrid[0:720, 0:1280]
            for when, (a, b, wide) in ((0.33, (x, y, radius)), (1.0, effect._ring(1.0)), (1.6, effect._ring(1.6))):
                blue, green, red = at(when)[np.abs(np.hypot(columns - a, rows - b) - wide) < 7].T
                hot = red > 220
                self.assertTrue(80 < np.median(green[hot]) < 175, when)  # it's orange, not yellow or red...
                self.assertLess(np.median(blue[hot]), 100, when)
                self.assertLess((blue[hot] > 180).mean(), 0.03, when)  # ...or white

    def test_you_leave_through_it_and_it_closes(self):
        room, frame, mask = scene()
        at, _ = self.run_through(effect := Portal(room, mask, -1, self.PLACE, seed=1), frame, mask)
        inside, around = mask > 0.98, mask < 0.02
        self.assertFalse(self.green(at(0.03)).any())
        for when in (0.7, 0.9, 1.05):  # it grows behind you
            there = self.green(at(when))
            self.assertGreater(there[around].mean(), 0.06)
            self.assertLess(there[inside].mean(), 0.01)
            self.assertLess(np.median(np.abs(at(when) - frame)[inside]), 60)
        y, x = np.mgrid[0:720, 0:1280]
        for when in (1.8, 1.95, 2.1):  # around it, the room is empty: only darker, or with a glow on it
            a, b, radius = effect._ring(when)
            outside = inside & (np.hypot(x - a, y - b) > radius + 40)
            self.assertGreater(outside.sum(), 5000)
            self.assertLess(np.median(np.abs(at(when) - 0.78 * room)[outside]), 45, when)
        sizes = []
        for when in (1.1, 1.4, 1.6, 1.8):  # you walk away from the camera
            you = ~self.green(at(when)) & (np.hypot(x - effect._ring(when)[0], y - effect._ring(when)[1])
                                           < 0.9 * effect._ring(when)[2])
            sizes.append(np.ptp(np.nonzero(you[:, 560:720].mean(axis=1) > 0.3)[0]))
        self.assertEqual(sizes, sorted(sizes, reverse=True))
        self.assertLess(sizes[-1], 0.75 * sizes[0])
        for when in (2.23, 2.4, 2.6):  # closed: only sparks are left
            self.assertLess(self.green(at(when)).mean(), 0.001)
            self.assertTrue((np.abs(at(when) - room).max(axis=2) > 100).any(), when)

    def test_it_stays_open_as_long_as_its_sound_needs(self):
        room, frame, mask = scene()
        at, _ = self.run_through(effect := Portal(room, mask, -1, self.PLACE, shuts=4.2, seed=1), frame, mask)
        x, y, radius = effect._ring(effect.BEHIND)
        for when in (1.2, 2.0, 2.8, 3.38):
            np.testing.assert_allclose(effect._ring(when), (x, y, radius), rtol=0.01)
            self.assertGreater(self.green(at(when)).mean(), 0.15, when)
        sizes = [effect._size(when) for when in np.linspace(1.1, 4.2, 20)]
        self.assertEqual(sizes, sorted(sizes, reverse=True))  # you walk all the time
        self.assertGreater(sizes[6], 0.75)
        self.assertLess(self.green(at(4.23)).mean(), 0.001)

    def test_it_fits_everyone(self):
        room, frame, mask = scene()
        small = cv2.warpAffine(mask, np.float32([[0.4, 0, 700], [0, 0.4, 432]]), (1280, 720))
        near = cv2.warpAffine(mask, np.float32([[1.7, 0, -450], [0, 1.7, -300]]), (1280, 720))
        for who, larger in ((small, 0.6), (mask, 1.0), (near, 1.0)):
            effect = Portal(room, who, 1, self.PLACE, seed=1)
            ys, xs = np.nonzero(who > 0.9)
            x, y, radius = effect._ring(effect.BEHIND)
            self.assertGreater((np.hypot(xs - x, ys - y) < radius).mean(), 0.9 if who is not near else 0.75)
            self.assertLessEqual(radius, 0.49 * 1280)
            for now in np.linspace(effect.BEHIND, effect.shuts, 40):  # where the picture cuts you off stays hidden
                x, y, radius = effect._ring(now)
                for cut, room_there, moved in zip(effect.cut, ((x - radius), (1280 - x - radius), (y - radius)), (
                        effect.large[0], 1280 - effect.large[0], 720)):
                    if cut:
                        self.assertLessEqual((1 - effect._size(now)) * moved, max(0, room_there) + 1)

    def test_the_place_is_darker_in_a_dark_room(self):
        room, frame, mask = scene()
        light, dark = (Portal(there, mask, 1, self.PLACE).place.mean() for there in (room, room // 6))
        self.assertLess(dark, 0.85 * light)

    def test_slow_steps_and_anyone_anywhere(self):
        room, frame, mask = scene()
        corner, tiny = np.zeros_like(mask), np.zeros_like(mask)
        corner[400:, :200] = 1
        tiny[300:312, 700:709] = 1
        circles = None, (0, 0, 5, 1, 0), (1279, 719, 900, -1, 3), (640, 360, 100, 1, -2)
        for i, who in enumerate((0 * mask, np.ones_like(mask), corner, corner[:, ::-1].copy(), tiny, mask)):
            for j, shuts in enumerate((1.8, 4.2, 5.0)):
                effect = Portal(room, who, (-1) ** j, self.PLACE, (0.3 + 0.2 * j, 0.3 + 0.1 * i), shuts=shuts,
                                seed=i + 7 * j, circle=circles[(i + j) % 4])
                self.run_through(effect, frame, who, (0.1, 1 / 12, 0.4, 1 / FPS)[(i + j) % 4])

    def test_every_place_is_there(self):
        from characters import PICTURES, DoctorStrange
        credits = (PICTURES / "CREDITS.md").read_text("utf-8")
        self.assertEqual({path.name for path in PICTURES.iterdir()},
                         {"CREDITS.md", "nest", *(f"{place}.jpg" for place in DoctorStrange.PLACES)})
        for place in DoctorStrange.PLACES:
            picture = cv2.imdecode(np.fromfile(PICTURES / f"{place}.jpg", np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(picture.shape, (720, 1280, 3), place)
            self.assertIn(f"`{place}.jpg`", credits)
        hero, seen = DoctorStrange({}), []
        room, mask = np.zeros((720, 1280, 3), np.uint8), np.zeros((720, 1280), np.float32)
        for _ in range(3 * len(hero.PLACES)):
            hero.effect(room, mask, 1, None)
            seen.append(hero.place)
        for first in range(0, len(seen), len(hero.PLACES)):
            self.assertEqual(set(seen[first:first + len(hero.PLACES)]), set(hero.PLACES))
        self.assertTrue(all(one != two for one, two in zip(seen, seen[1:])))
        for picture, places in ((card(960, 1280), 1), (None, len(hero.PLACES))):
            hero.leads_to(picture)  # yours is always there, until you remove it
            effects = [hero.effect(room, mask, 1, None) for _ in range(len(hero.PLACES))]
            self.assertEqual({effect.any for effect in effects}, {picture is not None})
            self.assertEqual(len({effect.place.tobytes() for effect in effects}), places)

    def test_any_picture_fits_into_the_ring(self):
        """You see as much of it as possible, not bent or squeezed, and its middle is where the ring's is."""
        room, mask = np.full((720, 1280, 3), 128, np.uint8), scene()[2]
        aside = cv2.warpAffine(mask, np.float32([[1, 0, -330], [0, 1, 40]]), (1280, 720))
        small = cv2.warpAffine(mask, np.float32([[0.4, 0, 700], [0, 0.4, 432]]), (1280, 720))
        for i, (wide, high) in enumerate(((1280, 720), (1280, 1707), (64, 48), (1440, 720), (1000, 1000), (360, 720),
                                          (1280, 960), (3, 2))):
            effect = Portal(room, (mask, aside, small)[i // 3], 1, card(wide, high), seed=1)
            x, y, radius = effect.large
            left, right = round(max(0, x - radius)), round(min(1280, x + radius))
            top, bottom = round(max(0, y - radius)), round(min(720, y + radius))
            for effect.clock in (0, effect.shuts - effect.CLOSES):
                blue, green, _ = effect._there(left, top, right, bottom).astype(float).transpose(2, 0, 1)
                closer = 1 + effect.NEARER * effect.clock / effect.shuts
                self.assertGreater(max(np.ptp(blue), np.ptp(green)), 250 / closer - 6 - 255 / min(wide, high))
                self.assertAlmostEqual(np.median(blue), 127.5, delta=4)
                if wide / high >= (right - left) / (bottom - top):
                    self.assertAlmostEqual(np.median(green), 127.5, delta=9)
                elif effect.clock == 0:  # more is cut off below than above
                    self.assertAlmostEqual(green.min(), (255 - green.max()) / 2, delta=4)
                if min(wide, high) < 40:
                    continue
                inner = np.s_[20:-20, 20:-20]
                steps = [np.gradient(cv2.GaussianBlur(part, (0, 0), 9), axis=axis)[inner] * (size - 1) / 255
                         for part, axis, size in ((blue, 1, wide), (green, 0, high))]
                for part in steps:  # as large everywhere, across and down
                    np.testing.assert_allclose((part.mean(axis=0).mean(), part[:60].mean(), part[-60:].mean()),
                                               steps[0].mean(), rtol=0.05)
            if left > 60 and wide / high < (right - left) / (bottom - top) and wide > 40:
                # It goes on beside the ring, because that may start there
                np.testing.assert_allclose(effect.place[:, left - 40], effect.place[:, left + 39], atol=6)
        dark, light = (Portal(room, mask, 1, np.full((90, 160, 3), level, np.uint8)).air for level in (5, 200))
        self.assertLess(max(dark), 0.6 * min(light))
        self.assertEqual(len(dark), 3)


def card(width, height):
    """A picture that gets more blue to the right and more green downwards, so you can tell which part you see."""
    y, x = np.mgrid[0:height, 0:width]
    return np.dstack([255 * x // (width - 1), 255 * y // (height - 1), 0 * x + 90]).astype(np.uint8)


class Choices(unittest.TestCase):
    """Your own picture for the portal, from any file."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def file(self, name, data):
        path = self.folder / name
        path.write_bytes(bytes(data))
        return str(path)

    def same(self, one, two, most=3.0, about=None):
        self.assertEqual(one.shape, two.shape, about)
        self.assertLess(np.abs(one.astype(int) - two).mean(), most, about)

    def test_reads_every_kind(self):
        picture = card(1600, 900)
        want = cv2.resize(picture, (1280, 720), interpolation=cv2.INTER_AREA)
        for name in ("a.jpg", "\u0444\u043e\u0442\u043e \u65e5\u672c \u00e9.JPG", "a.png", "a.webp", "a.bmp", "a.tif",
                     "a.gif"):
            data = cv2.imencode(Path(name).suffix.lower(), picture)[1]
            self.same(place.read(self.file(name, data)), want, 20 if name == "a.gif" else 3, name)
        self.same(place.read(self.file("16.png", cv2.imencode(".png", picture.astype(np.uint16) * 257)[1])), want)
        grey = place.read(self.file("grey.png", cv2.imencode(".png", picture[..., 0])[1]))
        self.same(grey, cv2.cvtColor(want[..., 0], cv2.COLOR_GRAY2BGR))

    def test_turns_a_photo_the_way_the_phone_was_held(self):
        picture = card(640, 480)
        for note, turned in ((3, cv2.ROTATE_180), (6, cv2.ROTATE_90_COUNTERCLOCKWISE), (8, cv2.ROTATE_90_CLOCKWISE)):
            data = cv2.imencode(".jpg", cv2.rotate(picture, turned))[1].tobytes()
            about = b"Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0" + bytes([note]) + bytes(7)
            data = data[:2] + b"\xff\xe1" + (len(about) + 2).to_bytes(2, "big") + about + data[2:]
            self.same(place.read(self.file("phone.jpg", data)), picture, about=note)

    def test_keeps_only_what_the_portal_can_show(self):
        for size, kept in (((1600, 1200), (1280, 960)), ((1500, 2000), (1280, 1707)), ((640, 480), (640, 480)),
                           ((4000, 900), (1440, 720)), ((500, 2600), (500, 1000)), ((900, 2), (4, 2)),
                           ((2, 2), (2, 2))):
            found = place.read(self.file("a.bmp", cv2.imencode(".bmp", card(*size))[1]))
            self.assertEqual(found.shape, (*kept[::-1], 3), size)
        found = place.read(self.file("a.bmp", cv2.imencode(".bmp", card(3000, 900))[1]))
        ends = found.astype(int)[..., 0]
        self.assertAlmostEqual(ends.min(), 255 - ends.max(), delta=3)  # as much is cut off from both ends...
        found = place.read(self.file("a.bmp", cv2.imencode(".bmp", card(500, 2600))[1]))
        ends = found.astype(int)[..., 1]
        self.assertAlmostEqual(ends.min(), (255 - ends.max()) / 2, delta=3)  # ...but above, less than below

    def test_what_you_can_see_through_gets_a_background(self):
        for ink in ((25, 20, 30), (240, 250, 235)):  # so that you can still see the drawing
            for kind, more in ((np.uint8, 1), (np.uint16, 257)):
                drawing = np.zeros((400, 400, 4), kind)
                cv2.circle(drawing, (200, 200), 120, [more * n for n in (*ink, 255)], -1)
                found = place.read(self.file("a.png", cv2.imencode(".png", drawing)[1])).astype(int)
                np.testing.assert_allclose(found[200, 200], ink, atol=2)
                self.assertGreater(np.abs(found[200, 200] - found[5, 5]).min(), 170)

    def test_files_that_are_no_pictures(self):
        for name, data in (("text.jpg", b"This is no picture"), ("empty.png", b""), ("notes.txt", b"Hello")):
            self.assertIsNone(place.read(self.file(name, data)), name)

    def test_windows_reads_the_others(self):
        picture = card(1600, 1200)
        file = self.file("a.png", cv2.imencode(".png", picture)[1])
        wide, high, colours = winbits.picture_of(file, 400)
        self.assertEqual((wide, high), (400, 300))
        self.same(np.frombuffer(colours, np.uint8).reshape(high, wide, 4)[..., :3],
                  cv2.resize(picture, (400, 300), interpolation=cv2.INTER_AREA))
        with mock.patch.object(place, "_decoded", return_value=None) as opencv:
            self.same(place.read(file), cv2.resize(picture, (1280, 960), interpolation=cv2.INTER_AREA))
            with mock.patch.object(place, "LARGEST", 1000):  # it isn't even tried
                self.assertIsNotNone(place.read(file))
        opencv.assert_called_once()
        self.assertIsNone(winbits.picture_of(str(self.folder / "missing.png"), 400))

    def test_keeps_it(self):
        path = self.folder / "portal.jpg"
        self.assertIsNone(place.load(path))
        for picture in (card(1280, 720), card(960, 1280)):  # a new one replaces it
            place.keep(picture, path)
            self.same(place.load(path), picture)
        self.assertEqual([file.name for file in self.folder.iterdir()], ["portal.jpg"])
        for broken in (b"", b"broken"):
            path.write_bytes(broken)
            self.assertIsNone(place.load(path))

    def test_choosing_one(self):
        path = self.folder / "portal.jpg"
        good = self.file("good.png", cv2.imencode(".png", card(320, 240))[1])
        for answer, words in ((None, ""), (self.file("bad.jpg", b"text"), "JPG or PNG"),
                              (OSError("No"), "Try it again"), (str(self.folder / "gone.jpg"), "Try it again"),
                              (good, "")):
            with mock.patch.object(winbits, "ask_for_file", side_effect=[answer]) as ask, \
                    self.assertLogs("mseeyou") if "again" in words else contextlib.nullcontext():
                picture, problem = place.choose(5, path)
            self.assertEqual(ask.call_args[0][0], 5)
            self.assertIn(words, problem)
            self.assertEqual((picture is None, path.exists()), (answer != good, answer == good))
            self.assertEqual(bool(problem), bool(words))
        self.same(picture, card(320, 240))

    def test_asks_windows_for_a_file(self):
        size, seen = ctypes.sizeof(winbits._OPENFILENAMEW), []
        self.assertEqual(size, 152)

        def asks(what):
            what = what._obj
            kinds, file = (ctypes.c_void_p.from_buffer(what, getattr(type(what), part).offset).value
                           for part in ("kinds", "file"))
            seen.append((what.size, what.owner, what.title, ctypes.wstring_at(kinds, 22), os.path.isdir(what.folder)))
            ctypes.memmove(file, ctypes.create_unicode_buffer(answer), 2 * len(answer) + 2)
            return bool(answer)
        with mock.patch.object(winbits, "comdlg32", mock.Mock(GetOpenFileNameW=asks)) as windows:
            windows.CommDlgExtendedError.return_value = 0
            for answer in ("C:\\a\\\u65e5.jpg", ""):
                found = winbits.ask_for_file(9, "Choose", (("Some", "*.a;*.b"), ("All", "*.*")))
                self.assertEqual(found, answer or None)
            windows.CommDlgExtendedError.return_value = 0x3002
            with self.assertRaisesRegex(OSError, "3002"):
                winbits.ask_for_file(9, "Choose", (("All", "*.*"),))
        self.assertEqual(seen[0], (size, 9, "Choose", "Some\0*.a;*.b\0All\0*.*\0\0", True))


class Glyphs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.glyph = Glyph()
        rows, columns = np.mgrid[0:720, 0:1280]
        cls.far, cls.way = np.hypot(columns - 640, rows - 360), np.arctan2(columns - 640, 360 - rows)

    def drawn(self, radius=250, turned=0.0, hours=0.0, bright=1.0, wall=40, at=(640, 360)):
        picture = np.full((720, 1280, 3), wall, np.uint8)
        self.glyph.draw(picture, at, radius, turned, hours, bright)
        return picture.astype(int)

    def test_it_is_green_light_with_an_open_middle(self):
        for wall in (15, 120, 240):  # also in front of a white wall
            for radius in (80, 250, 610):
                picture = self.drawn(radius, wall=wall)
                change, far = np.abs(picture - wall).max(axis=2), self.far / radius
                ring, middle = (0.97 < far) & (far < 1.02), far < 0.30
                self.assertGreater(np.percentile(change[ring], 60), 70 if wall < 200 else 14, (wall, radius))
                self.assertLess(np.median(change[middle]), 25, (wall, radius))
                blue, green, red = picture[ring].mean(axis=0)
                self.assertGreater(green, max(blue, red) + 5, (wall, radius))
                self.assertFalse(change[far > 1.45].any(), (wall, radius))
        for bright, most in ((0.5, 0.75), (0.0, 0.0)):
            self.assertLessEqual((self.drawn(bright=bright) - 40).clip(0).sum(),
                                 most * (self.drawn() - 40).clip(0).sum())

    def test_it_turns_and_its_hands_show_the_time(self):
        letters = (0.80 * 250 < self.far) & (self.far < 0.94 * 250)
        one, other = (self.drawn(turned=way)[..., 1].astype(np.float32) for way in (0, np.pi / 2))
        one, other = (cv2.GaussianBlur(p, (0, 0), 1.5) - cv2.GaussianBlur(p, (0, 0), 6) for p in (one, other))
        around = np.zeros_like(one)
        around[:, 280:1000] = np.rot90(one[:, 280:1000], -1)  # clockwise
        self.assertGreater(np.corrcoef(around[letters], other[letters])[0, 1], 0.8)
        self.assertLess(np.corrcoef(one[letters], other[letters])[0, 1], 0.4)
        for hours, turned in ((3, 0), (9, 0), (6, 0.5), (1.5, -1)):  # the short hand, and then the long one
            picture = self.drawn(hours=hours, turned=turned)
            for way, far in ((hours * np.pi / 6, 0.47), (12 * hours * np.pi / 6, 0.6)):
                x, y = 640 + 250 * far * np.sin(way + turned), 360 - 250 * far * np.cos(way + turned)
                self.assertGreater(picture[round(y), round(x)].min(), 190, (hours, turned, far))

    def test_it_can_be_partly_outside_the_picture(self):
        for at in ((0, 0), (1280, 720), (-60, 300), (1330, 100), (640, 800), (3000, 3000), (-900, 5)):
            for radius in (3, 40, 300, 2000):
                self.assertEqual(self.drawn(radius, at=at).shape, (720, 1280, 3))
        self.assertTrue((self.drawn(100, at=(3000, 3000)) == 40).all())


class Rewinds(unittest.TestCase):
    TICKS = [0.02, 0.12, 0.22, 0.32, 0.44, 0.60, 0.80, 1.05, 1.35, 1.75, 2.25, 2.80]

    class Past:
        """A film that gets brighter all the time."""
        begins, long = 0.3, 5.0

        def __init__(self, room, light=1.0):
            self.room, self.light, self.asked = room, light, []

        def picture(self, at):
            self.asked.append(at)
            return np.clip(self.room * np.multiply(self.light, 1 + 0.12 * at), 0, 255).astype(np.uint8)

    @classmethod
    def setUpClass(cls):
        cls.glyph = Glyph()

    def turning(self, *angles):
        looks = [next(iter(knob(angle).values())) for angle in angles]
        hand = TurningHand(0.0, looks[0][0], looks[0][3])
        for i, (points, _, _, flat) in enumerate(looks[1:], 1):
            hand.update(i / FPS, points, flat)
        return hand

    def run_through(self, effect, frame, hands=lambda clock: None, dt=1 / FPS):
        """Every picture by when it's shown, and how long each took."""
        shown, times, before = {}, [], frame.copy()
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            while not effect.finished:
                self.assertLess(effect.clock, 6)
                if effect.needs_hands:
                    effect.behind(hands(effect.clock))
                start = time.perf_counter()
                picture = effect.step(frame, None, dt)
                times.append(1000 * (time.perf_counter() - start))
                self.assertEqual((picture.shape, picture.dtype), (effect.room.shape, np.uint8))
                shown[effect.clock] = picture
        np.testing.assert_array_equal(picture, effect.room)
        np.testing.assert_array_equal(frame, before)
        return (lambda when: shown[min(shown, key=lambda clock: abs(clock - when))].astype(int)), times

    def test_time_runs_back_with_the_ticks_until_the_chair_is_empty(self):
        room, frame, mask = scene()
        for hand in (None, self.turning(*range(-40, 20, 6))):
            film = self.Past(room // 2)
            effect = Rewind(room // 2, mask, 1, film, self.TICKS, self.glyph, hand, bright=0.9, rest=0.3)
            when, step = [], effect.step

            def told(*args):
                many, picture = len(film.asked), step(*args)
                when.extend((effect.clock, at) for at in film.asked[many:])
                return picture
            effect.step = told
            at, times = self.run_through(effect, frame, lambda clock: knob(20))
            print(f"\n  rewind: {np.median(times):.1f} ms typical, {max(times):.1f} ms worst")
            self.assertAlmostEqual(effect.clock, 2.8 + Rewind.FADES + 0.3, delta=0.05)
            when, where = np.array(when).T
            self.assertAlmostEqual(when[0], Rewind.GROWS[0], delta=0.05)
            self.assertGreater(where[0], 4.4)  # it begins at the end...
            self.assertEqual(where[when >= 2.8].max(), self.Past.begins)  # ...until the last tick
            speed = -np.diff(where[when < 2.8]) * FPS
            self.assertLess(np.diff(speed).max(), 0)  # ...slower and slower...
            self.assertTrue(2 < speed[0] / speed[-1] < 3.5)  # ...but it doesn't nearly stop, or your chair would be
            # empty for a long time. When you're gone, it's soon the room alone, without a jump
            np.testing.assert_array_equal(at(3.45), room // 2)
            gone = [np.abs(at(when) - room // 2).mean() for when in np.arange(2.75, 3.4, 1 / FPS)]
            self.assertLess(np.abs(np.diff(gone)).max(), 0.35 * max(gone) + 1)

    def test_nothing_fades_after_you_have_left(self):
        room, frame, mask = scene()
        saved = cv2.rectangle(room.copy(), (60, 380), (330, 719), (20, 20, 20), -1)  # your chair stood there then
        effect = Rewind(saved, mask, 1, self.Past(room), self.TICKS, self.glyph)
        self.assertLess(np.abs(effect.room.astype(int) - room).mean(), 3)  # what's left is the room in your film
        with mock.patch.object(self.glyph, "draw"):
            at, _ = self.run_through(effect, frame)
        light = np.maximum(effect.room, 1).astype(float)
        for when in np.arange(2.82, 3.45, 1 / FPS):  # only the light of the spell goes away
            shades = (at(when) / light)[effect.room.min(axis=2) > 60]
            self.assertLess(shades.std(axis=0).max(), 0.02, when)

    def test_the_glyph_turns_smoothly_and_only_gets_slower(self):
        from characters import DoctorStrange
        room, frame, mask = scene()
        for angles in (None, range(-40, 20, 6), range(20, -40, -6), (0, 0, 40)):
            for ticks in (DoctorStrange.TICKS, self.TICKS, [0.1, 0.9, 1.0, 1.1, 2.6], np.arange(0.5, 5.2, 0.5)):
                hand = self.turning(*angles) if angles else None
                effect = Rewind(room, mask, 1, self.Past(room), ticks, self.glyph, hand, bright=1.0)
                if hand:
                    self.assertAlmostEqual(effect.turned, hand.angle)
                turned = [effect.turned]
                keep = mock.Mock(side_effect=lambda picture, at, radius, angle, *_: turned.append(angle))
                with mock.patch.object(self.glyph, "draw", keep):
                    self.run_through(effect, frame, lambda clock: knob(20 - 200 * clock))  # your hand may turn back
                step = np.degrees(np.diff(turned)) * effect.way
                self.assertGreater(step.min(), 0.2)  # it never stops, also while it fades away...
                self.assertLess(np.diff(step).max(), 0)  # ...and it never gets faster
                if len(ticks) == len(DoctorStrange.TICKS):  # at half the way to the next one of its 12 points in each
                    self.assertLess(step[0], 0.8 * 7.5)  # picture, it'd seem to turn back, also with 15 a second

    def test_outside_the_glyph_it_is_still_now(self):
        room, frame, mask = scene()
        film = self.Past(np.full_like(room, 90))
        effect = Rewind(np.full_like(room, 90), mask, 1, film, self.TICKS, self.glyph, self.turning(0, 0, 0, 20, 50),
                        bright=1.0)
        at, _ = self.run_through(effect, frame, lambda clock: knob(50))
        rows, columns = np.mgrid[0:720, 0:1280]
        far = np.hypot(columns - 896, rows - 324)
        np.testing.assert_array_equal(at(0.2)[far > 420], frame[far > 420])
        self.assertLess(np.abs(at(0.2) - frame)[far < 60].mean(), 40)  # your hand can be seen in the middle of it
        self.assertLess(np.abs(at(0.5) - frame)[:, :200].mean(), 12)
        for when in (1.25, 1.7, 2.5):  # it's as large as the picture, so nothing's left of now
            stripes = at(when)[300:, :, 2] - at(when)[300:, :, 0]
            self.assertLess(np.abs(np.corrcoef(stripes[mask[300:] > 0.9], (
                frame[300:, :, 2].astype(int) - frame[300:, :, 0])[mask[300:] > 0.9])[0, 1]), 0.4, when)

    def test_the_glyph_follows_your_hand(self):
        room, frame, mask = scene()
        hand = self.turning(0, 0, 0, 0, 0, 0, 0, 0, 25, 50)
        effect = Rewind(room, mask, 1, self.Past(room), self.TICKS, self.glyph, hand, bright=1.0)
        self.assertAlmostEqual(np.degrees(effect.turned), 50, delta=2)
        for i in range(9):
            other = next(iter(knob(0, x=0.2, left=True).values()))
            effect.behind({"Left": other, **knob(55 + 10 * i, x=0.7 - 0.01 * i)})
            effect.step(frame, None, 1 / FPS)
        effect.behind({})
        effect.behind(None)
        self.assertAlmostEqual(np.degrees(effect.turned), 50, delta=2)  # from there on, it turns by itself
        np.testing.assert_allclose(effect.at, (0.62 * 1280, 324), atol=15)
        back = Rewind(room, mask, 1, self.Past(room), self.TICKS, self.glyph, self.turning(0, 0, 0, -30, -60))
        self.assertEqual((effect.way, back.way), (1, -1))

    def test_the_film_gets_todays_light(self):
        room, frame, mask = scene()
        for light in (1.0, 0.7, 1.4, (0.8, 1.0, 1.25)):
            then = np.clip(room * np.array(light) * 0.6, 0, 255).astype(np.uint8)
            now = (0.6 * room).astype(np.uint8)
            effect = Rewind(now, mask, 1, self.Past(then), self.TICKS, self.glyph)
            self.assertLess(np.abs(effect.room.astype(int) - now).mean(), 3, light)
            # A webcam gets used to the light as you come in, so the film is brighter at its end than at the beginning
            with mock.patch.object(self.glyph, "draw"):
                at, _ = self.run_through(effect, room)
            for when in (1.2, 2.7, 2.85):
                self.assertLess(np.abs(at(when) - now * Rewind.TINT).mean(), 5, (light, when))
        dark = Rewind(room, mask, 1, self.Past(room // 12), self.TICKS, self.glyph)
        self.assertLess(dark.room.mean(), 0.2 * room.mean())  # noise isn't made visible


class Entrances(unittest.TestCase):
    """`there` tells how far you've come in at each moment: 0 is outside of the picture, and 1 is in your chair."""

    @classmethod
    def setUpClass(cls):
        cls.room, cls.you, mask = (cv2.resize(one, (640, 360), interpolation=cv2.INTER_AREA) for one in scene())
        cls.mask, cls.noise = mask, np.random.default_rng(1).normal(0, 4, (8, 360, 640, 3))

    def seen(self, there, number=0):
        move = np.float32([[1, 0, 620 * (1 - there)], [0, 1, 0]])
        mask = cv2.warpAffine(self.mask, move, (640, 360))
        you = cv2.warpAffine(self.you, move, (640, 360))
        frame = cv2.blendLinear(you, self.room, mask, 1 - mask) + self.noise[number % 8]
        return np.clip(frame, 0, 255).astype(np.uint8), mask

    def filmed(self, there, fps=15, stop=None, room=lambda frame, now: frame, sees=lambda there: there):
        entrance, texts, beeps = Entrance(0.0), [], []
        for i in range(100 * fps):
            now = i / fps
            frame, mask = self.seen(there(now), i)
            entrance.look(now, np.uint8(np.minimum(room(frame, now), 255)), sees(mask))
            if entrance.beeps:
                beeps.append(now)
            if stop is not None and now >= stop:
                entrance.stop(now)
            if not texts or texts[-1] != entrance.text:
                texts.append(entrance.text)
            if entrance.state == "over":
                return entrance, texts, beeps, now
        self.fail("it never ends")

    @staticmethod
    def came_in(t):  # you're gone after 2.5 s, and come in from 6 to 8 s
        return 1 - ease(t, 1.5, 1.0) + ease(t, 6.0, 2.0)

    def test_it_films_how_you_come_in(self):
        for fps in RATES:
            entrance, texts, beeps, now = self.filmed(self.came_in, fps)
            self.assertEqual(entrance.problem, "")
            self.assertEqual(len(texts), 4)
            self.assertTrue(all(words in text for words, text in zip(("Step out", "come in", "Filming"), texts)))
            self.assertEqual(len(beeps), 1)
            self.assertAlmostEqual(beeps[0], 3.4, delta=0.4)
            self.assertAlmostEqual(now, 7.8 + Entrance.SITS, delta=0.6)
            times, films = zip(*entrance.pictures)
            films = [cv2.imdecode(np.frombuffer(one, np.uint8), cv2.IMREAD_COLOR).astype(int) for one in films]
            self.assertEqual(times[0], 0)
            self.assertTrue((np.diff(times) > 0).all())
            self.assertAlmostEqual(times[-1], 5.1, delta=0.4)  # from the beep on
            for empty in films[:20]:  # you can be seen from 6.6 s on
                self.assertLess(np.abs(empty - self.room).mean(), 5)
            self.assertLess(np.abs(films[-1] - self.you).mean(), 5)

    def test_it_begins_when_you_really_come_in(self):
        waits = lambda t: 1 - ease(t, 1.5, 1.0) + 0.3 * ease(t, 3.6, 0.2) + 0.7 * ease(t, 12.0, 2.0)
        arm = lambda mask: mask * (np.mean(mask > 0.5) > 0.03)  # nobody's recognised if there's only a bit of them
        coat = np.float32(np.hypot(*np.mgrid[-100:260, -300:340]) < 25)  # it's taken for somebody all the time

        def light(frame, now):  # the webcam gets used to it, first quickly, then slowly
            return frame * (1 - 0.2 * ease(now, 3.8, 0.1) - 0.1 * ease(now, 4.2, 0.5))

        def chair(frame, now):  # it goes on turning after you've left
            return cv2.ellipse(frame.copy(), (320, 240), (110, 110), 130 * now, 0, 120, (40, 40, 40), -1)
        first = {}  # you wait after 5 s, and that's when a bit more of you can be seen
        for there in self.came_in, waits:
            before = self.seen(there(5.0))[1]
            first[there] = next(t for t in np.arange(5.0, 20, 0.02)
                                if np.abs(self.seen(there(t))[1] - before).max() > 0.5)
        with tempfile.TemporaryDirectory() as folder:
            for fps in 30, 10, 5:
                for i, (there, comes, room, sees) in enumerate((
                        (self.came_in, 6.6, light, arm), (self.came_in, 6.6, chair, arm), (waits, 12.4, light, arm),
                        (waits, 12.4, chair, arm),
                        (self.came_in, 6.6, light, lambda mask: np.maximum(mask, coat)))):
                    entrance, _, beeps, over = self.filmed(there, fps, room=room, sees=sees)
                    self.assertEqual((entrance.problem, len(beeps)), ("", 1))
                    self.assertTrue(comes < entrance.since < comes + 1, entrance.since)
                    path = Path(folder) / f"{fps} {i}.zip"
                    __import__("entrance").save(path, entrance.pictures)
                    film = Film(path)
                    try:
                        self.assertLess(np.abs(film.room.astype(int) - self.room)[:, 440:].mean(), 5)
                        last = max(entrance.still + Entrance.AFTER, entrance.since + Entrance.SHORTEST)
                        starts = np.floor(min(over, last) * fps + 1e-6) / fps - film.long
                        self.assertAlmostEqual(entrance.since - starts, min(Entrance.LEAD, entrance.since - beeps[0]),
                                               delta=0.3)
                        film.begin_empty(lambda picture: sees(self.seen(there(starts + film.asked))[1]))
                        self.assertTrue(0 <= first[there] - starts - film.begins < 0.7, (starts, film.begins))
                        same = np.abs(film.room.astype(int) - room(self.room, starts + film.begins))
                        self.assertLess(same[:, 440:600].mean(), 6)  # you aren't in it yet, except for the edge
                    finally:
                        film.close()

    def test_what_can_go_wrong(self):
        for there, words in ((lambda t: 1, "still see someone"), (lambda t: 1 - ease(t, 1, 1), "Nobody came"),
                             (lambda t: 1 - ease(t, 1, 1) + ease(t, 5, 1) - ease(t, 7, 1), "weren't there")):
            entrance, _, _, now = self.filmed(there, 5)
            self.assertIn(words, entrance.problem)
            self.assertEqual(entrance.pictures, [])
            self.assertLess(now, 2 * Entrance.PATIENCE + 5)

    def test_you_can_stop_it(self):
        for stop, problem in ((0.5, "Stopped"), (4.0, "Stopped"), (6.4, "Stopped"), (7.9, "")):
            entrance, _, _, now = self.filmed(self.came_in, stop=stop)
            self.assertEqual((entrance.problem, bool(entrance.pictures)), (problem, not problem))
            self.assertAlmostEqual(now, stop, delta=0.1)

    def test_the_film_is_kept(self):
        import entrance
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "entrance.zip"
            self.assertIsNone(entrance.load(path, 640, 360))
            pictures = [(i / 10, cv2.imencode(".jpg", np.full((360, 640, 3), 10 * i, np.uint8))[1].tobytes())
                        for i in range(20)]
            entrance.save(path, pictures)
            film = entrance.load(path, 640, 360)
            self.assertAlmostEqual(film.long, 1.9)
            for at, level in ((0, 0), (1.9, 190), (0.52, 50), (0.0, 0), (7, 190), (1.24, 120),
                              (1.25, 125), (1.23, 123), (1.21, 121), (1.19, 119), (1.0, 100), (-1, 0)):
                self.assertAlmostEqual(film.picture(at).mean(), level, delta=1.5)  # in slow motion, it mixes them
            film.close()
            with self.assertLogs("mseeyou", "WARNING"):
                self.assertIsNone(entrance.load(path, 1280, 720))  # from another version, for example

            def breaks():
                yield pictures[3]
                raise OSError("The disk is full")
            with self.assertRaises(OSError):
                entrance.save(path, breaks())
            film = entrance.load(path, 640, 360)  # the old one is still there
            self.assertAlmostEqual(film.long, 1.9)
            film.close()
            entrance.save(path, (pictures[0], (0.1, b"rubbish"), *pictures[2:]))
            with self.assertLogs("mseeyou", "WARNING"):  # only one of its pictures is broken
                self.assertIsNone(entrance.load(path, 640, 360, lambda picture: 0 * picture[..., 0]))
            for rubbish in (b"", b"PK rubbish", path.read_bytes()[:5000]):
                path.write_bytes(rubbish)
                with self.assertLogs("mseeyou", "WARNING"):
                    self.assertIsNone(entrance.load(path, 640, 360))
            path.unlink()  # so it isn't open any more

    def test_it_ends_with_the_empty_room_from_just_before_you_come_in(self):
        coat = np.float32(np.hypot(*np.mgrid[-100:260, -300:340]) < 25)  # it's taken for somebody all the time

        def empty(at):  # your chair goes on turning after you've got up, and the webcam gets used to the light
            turned = int(320 + 70 * np.cos(4 * np.exp(-at / 2)))
            room = cv2.rectangle(self.room.copy(), (turned - 40, 150), (turned + 40, 359), (50, 50, 50), -1)
            return room * (0.7 + 0.3 * ease(at, 0.3, 2.0))
        with tempfile.TemporaryDirectory() as folder:
            for i, (waits, takes, least, extra) in enumerate((
                    (5.0, 1.5, 0.02, 0), (5.0, 3.0, 0.10, coat), (0.6, 0.6, 0.02, 0), (3.0, 1.5, 2.0, 0),
                    (8.0, 0.8, 0.15, 0))):
                def mask(at):
                    return self.seen(ease(at, waits, takes))[1]

                def sees(picture):  # somebody is only recognised if there's enough of them
                    seen = mask(film.asked)
                    return np.maximum(seen * (np.mean(seen > 0.5) > least), extra)
                times = [0.0, *np.arange(0.1, waits + takes + 2, 1 / 10)]
                pictures = []
                for k, at in enumerate(times):
                    there = mask(at)[..., None]
                    picture = empty(at) * (1 - there) + self.seen(ease(at, waits, takes))[0] * there
                    pictures.append(np.clip(picture + 0.5 * self.noise[k % 8], 0, 255).astype(np.uint8))
                __import__("entrance").save(Path(folder) / f"{i}.zip", (
                    (at, cv2.imencode(".jpg", picture)[1].tobytes()) for at, picture in zip(times, pictures)))
                film = Film(Path(folder) / f"{i}.zip")
                try:
                    begins, sees = film.begins, mock.Mock(side_effect=sees)
                    film.begin_empty(sees)
                    self.assertLess(sees.call_count, 5 * film.long + 3)
                    if i == 3:  # nobody's recognised
                        self.assertEqual(film.begins, begins)
                        np.testing.assert_array_equal(film.room, film.picture(0))
                        continue
                    comes = next(at for at in np.arange(0, 12, 0.02) if mask(at).max() > 0.5)  # not even an arm before
                    self.assertTrue(0 <= comes - film.begins < 0.6, (i, comes, film.begins))
                    np.testing.assert_array_equal(film.room, film.picture(film.begins))  # so nothing has to fade
                    self.assertLess(np.abs(film.room - empty(film.begins)).mean(), 4)
                finally:
                    film.close()


class Webcams(unittest.TestCase):
    def test_other_shapes_are_cut_and_not_stretched(self):
        from app import fill
        for wide, high in ((640, 480), (1280, 960), (960, 540), (1280, 720), (1000, 400), (480, 640)):
            frame = np.zeros((high, wide, 3), np.uint8)
            cv2.circle(frame, (wide // 2, high // 2), min(wide, high) // 8, (255, 255, 255), -1)
            picture = fill(frame)
            self.assertEqual(picture.shape, (720, 1280, 3))
            x, _, w, h = cv2.boundingRect(picture[..., 0] // 128)
            self.assertAlmostEqual(w / h, 1, delta=0.03, msg=(wide, high))
            self.assertAlmostEqual(x + w / 2, 640, delta=3)


class Outlines(unittest.TestCase):
    """The hands that the outline of a person leaves out."""

    def with_hand(self, at, size=1100, seed=0):
        """The scene with an open hand in it, the outline without it, its points and where it really is."""
        room, frame, mask = scene()
        flat = (open_hand(0)[:, :2] * size + at).astype(np.float32)
        real = np.zeros(mask.shape, np.uint8)
        thick = round(0.2 * np.linalg.norm(flat[9] - flat[0]))
        for finger in ((1, 2, 3, 4), *FINGERS):
            cv2.polylines(real, [flat[list(finger)].astype(np.int32)], False, 255, thick)
        cv2.fillConvexPoly(real, cv2.convexHull(flat[[0, 1, 2, 5, 9, 13, 17]].astype(np.int32)), 255)
        frame[real > 0] = (150, 170, 225)
        return frame, mask, (None, 0, 0, flat), real > 0

    def test_an_open_hand_beside_you_is_filled_in(self):
        for at, size in (((1100, 420), 1100), ((160, 500), 1500), ((1000, 300), 500)):
            frame, mask, hand, real = self.with_hand(at, size)
            before, times = mask.copy(), []
            for _ in range(9):
                start = time.perf_counter()
                filled = with_hands(mask, frame, [hand])
                times.append(1000 * (time.perf_counter() - start))
            np.testing.assert_array_equal(mask, before)  # it can be used again
            self.assertGreater(filled[real].mean(), 0.88, at)
            beside = cv2.dilate(real.astype(np.uint8), np.ones((3, 3)), iterations=round(0.02 * size)) == 0
            arm = np.zeros_like(real)  # a bit of the arm belongs to it
            arm[at[1] - round(0.05 * size):, :] = True
            np.testing.assert_allclose(filled[beside & ~arm], mask[beside & ~arm], atol=0.02)
        print(f"\n  a hand: {np.median(times):.1f} ms")

    def test_a_finger_in_front_of_something_is_exact(self):
        room, bare, _ = scene()
        rng = np.random.default_rng(4)
        for tilt in (50, 10, -50, 95):
            for size in (700, 1100, 1700):
                hand = fingertip(640, 212, tilt=tilt, size=size)
                flat, frame, real = hand[3], bare.copy(), np.zeros(bare.shape[:2], np.uint8)
                palm = np.linalg.norm(flat[9] - flat[0])
                cv2.polylines(real, [flat[[5, 6, 7, 8]].astype(np.int32)], False, 255, round(0.21 * palm), cv2.LINE_AA)
                frame[real > 127] = (150, 170, 225)
                frame = np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
                wide = 2 * round(0.8 * palm) + 1
                corner = np.float32([640, 212]) - wide // 2
                rows, columns = np.mgrid[:wide, :wide] - wide // 2
                near = np.hypot(rows, columns) < 0.45 * palm
                there = cv2.warpAffine(real, np.float32([[1, 0, -corner[0]], [0, 1, -corner[1]]]), (wide, wide)) > 127
                for shift in ((0, 0), (0.05, -0.05), (-0.05, 0.03)):  # the camera isn't that exact
                    seen = flat + np.float32(shift) * palm
                    covers = in_front(frame, seen, corner, wide, np.float32([640, 212]))
                    self.assertEqual((covers.shape, covers.dtype), ((wide, wide), np.uint8))
                    wrong = ((covers > 127) != there) & near
                    self.assertLess(wrong.sum() / there[near].sum(), 0.16, (tilt, size, shift))
                    two = seen.copy()  # a finger that isn't there
                    beside = np.float32([[0.8, -0.6], [0.6, 0.8]])
                    two[[10, 11, 12]] = seen[9] + 1.1 * (seen[[6, 7, 8]] - seen[5]) @ beside
                    if shift == (0, 0):
                        self.assertEqual(len(pointing(two)), 2)
                        both = in_front(frame, two, corner, wide, np.float32([640, 212]))
                        self.assertLess((((both > 127) != there) & near).sum() / there[near].sum(), 0.3, (tilt, size))
        for at in ((5, 300), (1275, 715), (640, -20), (-900, 300), (640, 4000)):
            for flat in (np.float32(fingertip(*at)[3]), np.full((21, 2), at, np.float32)):
                covers = in_front(bare, flat, np.float32(at) - 100, 201, np.float32(at))
                self.assertEqual((covers.shape, covers.dtype), ((201, 201), np.uint8))

    def test_hands_at_the_edge_or_without_pixels(self):
        for at in ((5, 300), (1275, 715), (640, -20), (-900, 300), (640, 4000)):
            frame, mask, hand, _ = self.with_hand(at)
            filled = with_hands(mask, frame, [hand, hand[:3]])
            self.assertTrue(np.all((filled >= mask) & (filled <= 1)))
        self.assertTrue(np.all(np.isfinite(with_hands(mask, frame, [(0, 0, 0, np.zeros((21, 2), np.float32))]))))

    def test_a_lost_hand_stays_for_a_moment_but_a_moved_one_leaves_no_copy(self):
        import app
        eyes, clock = app.Eyes.__new__(app.Eyes), [0.0]
        eyes.lately, eyes.look = [], 0.0
        frame, mask, right, real = self.with_hand((1100, 420))
        _, _, left, _ = self.with_hand((160, 420))
        _, _, moved, _ = self.with_hand((1100, 700))
        eyes.person = lambda frame: mask
        with mock.patch.object(app.time, "perf_counter", lambda: clock[0]):
            def fingers(hands, t):
                clock[0], eyes.hands = t, lambda frame: hands
                you = eyes.you(frame)
                return [bool(you[int(y), int(x)] > 0.5) for x, y in (hand[3][10] for hand in (left, right, moved))]
            self.assertEqual(fingers({"a": left, "b": right}, 1.0), [True, True, False])
            self.assertEqual(fingers({"a": right}, 1.07), [True, True, False])  # also under another name
            self.assertEqual(fingers({}, 1.13), [True, True, False])
            self.assertEqual(fingers({}, 1.4), [False, False, False])
            self.assertEqual(fingers({"a": right}, 1.5), [False, True, False])
            self.assertEqual(fingers({"a": moved}, 1.57), [False, False, True])
            self.assertEqual(fingers({"a": right}, 1.60), [False, False, True])  # it doesn't look that often
            self.assertEqual(fingers({"a": right}, 1.63), [False, True, False])


    def test_how_sure_it_must_be_that_something_is_a_hand_can_change(self):
        import app
        eyes, models = app.Eyes(), []
        for how in ((0.5,), (0.1,), (0.1, False), (0.1, True), (0.1, True), (0.5,)):
            eyes.look_for_hands(*how)
            self.assertEqual(eyes.hands(np.zeros((720, 1280, 3), np.uint8)), {})
            models.append(eyes.hand_model)
        self.assertEqual([one is other for one, other in zip(models, models[1:])], [False, True, False, True, False])

    def test_hands_that_touch_are_told_apart(self):
        import app
        asked, found = [], mock.Mock()
        with mock.patch.object(app.vision, "HandLandmarkerOptions", side_effect=lambda **how: asked.append(
                (how["num_hands"], how["min_tracking_confidence"]))), \
                mock.patch.object(app.vision.HandLandmarker, "create_from_options") as create:
            eyes = app.Eyes()
            for how in ((0.1,), (0.1, True), (0.5, True), (0.5,)):
                eyes.look_for_hands(*how)
            self.assertEqual(asked, [(2, 0.4), (2, 0.1), (3, 0.7), (3, 0.7), (2, 0.4)])
            create.return_value.detect_for_video.return_value = found

            def seen(touching, *hands):  # which of these it takes
                eyes.look_for_hands(0.1, touching)
                spots = [[SimpleNamespace(x=x / 1280, y=y / 720, z=0) for x, y in flat] for flat in hands]
                found.hand_landmarks = found.hand_world_landmarks = spots
                found.handedness = [[SimpleNamespace(category_name="Left")] for _ in hands]
                got = list(eyes.hands(np.zeros((720, 1280, 3), np.uint8)).values())
                return [next(i for i, flat in enumerate(hands) if np.allclose(flat, one[3], atol=0.1)) for one in got]
            left, right = (hand[3] for hand in hearted().values())
            self.assertEqual(seen(True, left, left + 9, right), [0, 2])  # one of them is found twice
            self.assertEqual(seen(True, right, left, right - 9), [0, 1])
            self.assertEqual(seen(True, left, left + 9), [0])
            self.assertEqual(seen(True, left, right, right + (0, 300)), [0, 1])  # somebody else's
            self.assertEqual(seen(False, left, left + 9), [0, 1])  # as it always was

    def test_a_dark_picture_is_brightened_to_find_hands_in_it(self):
        from app import DARK, HEIGHT, WIDTH, brighter
        _, frame, _ = scene()
        self.assertGreater(frame.mean(), DARK)
        self.assertIs(brighter(frame), frame)
        rng, last = np.random.default_rng(3), 0
        for light in (0.05, 0.15, 0.3, 0.45, 0.6):
            dark = np.uint8(frame * light)
            self.assertLess(dark.mean(), DARK)
            seen = brighter(np.uint8(np.clip(dark + rng.normal(0, 6, frame.shape), 0, 255)))
            self.assertEqual(seen.shape, (HEIGHT // 2, WIDTH // 2, 3))
            self.assertTrue(0.6 * DARK < seen.mean() < 1.4 * DARK, (light, seen.mean()))
            clean = cv2.resize(frame, (WIDTH // 2, HEIGHT // 2), interpolation=cv2.INTER_AREA)
            alike = np.corrcoef(cv2.GaussianBlur(clean, (0, 0), 2).ravel(), seen.ravel())[0, 1]  # nothing has moved
            self.assertGreater(alike, last)
            last = alike
        self.assertGreater(last, 0.97)
        self.assertFalse(brighter(np.zeros_like(frame)).any())

    def test_hands_and_faces_are_where_they_are_in_the_dark_too(self):
        import app
        from app import HEIGHT, WIDTH
        eyes, given = app.Eyes.__new__(app.Eyes), []
        eyes.stamp, eyes.touching, eyes.hand_model, eyes.face_model = 0, False, mock.Mock(), mock.Mock()
        spot = [mock.Mock(x=0.25, y=0.5, z=0.0)] * 21
        eyes.face_model.detect_for_video.side_effect = lambda image, stamp: given.append(image) or mock.Mock(
            detections=[mock.Mock(keypoints=spot[:6])])
        eyes.hand_model.detect_for_video.side_effect = lambda image, stamp: given.append(image) or mock.Mock(
            handedness=[[mock.Mock(category_name="Right")]], hand_world_landmarks=[spot], hand_landmarks=[spot])
        for light, wide in ((200, WIDTH), (30, WIDTH // 2)):
            frame = np.full((HEIGHT, WIDTH, 3), light, np.uint8)
            for found in eyes.hands(frame)["Right"][3], eyes.face(frame):
                np.testing.assert_allclose(found, [(WIDTH / 4, HEIGHT / 2)] * len(found))
                self.assertEqual(given[-1].width, wide)

    def test_it_looks_for_hands_less_often_when_that_takes_long(self):
        import app
        frame, mask, hand, _ = self.with_hand((1100, 420))
        for takes, least, most in ((0.01, 12, 20), (0.1, 2, 4)):  # how long, and how often in a second
            eyes, clock, looks = app.Eyes.__new__(app.Eyes), [1.0], []
            eyes.lately, eyes.look, eyes.person = [], 0.0, lambda frame: mask

            def hands(frame):
                looks.append(clock[0])
                clock[0] += takes
                return {"a": hand}
            eyes.hands = hands
            with mock.patch.object(app.time, "perf_counter", lambda: clock[0]):
                while clock[0] < 2:
                    eyes.you(frame)
                    clock[0] += 1 / FPS
            self.assertTrue(least <= len(looks) <= most, (takes, len(looks)))

    def test_you_keep_your_fingers_when_you_sit_far_away(self):
        room, frame, _ = scene()
        person, fingers = np.zeros((2, 720, 1280), np.uint8)
        cv2.ellipse(person, (640, 560), (75, 190), 0, 0, 360, 255, -1)
        cv2.line(person, (640, 520), (760, 430), 255, 24)
        cv2.circle(person, (765, 425), 15, 255, -1)
        for angle in (-1.9, -1.55, -1.2, -0.85):
            way = np.array([np.cos(angle), np.sin(angle)])
            cv2.line(fingers, *(tuple(int(v) for v in (765, 425) + far * way) for far in (19, 44)), 255, 6)
        person = cv2.GaussianBlur(np.maximum(person, fingers), (5, 5), 0).astype(np.float32) / 255
        effect = Vanishing(room, person, 1, 1.0)
        effect._cut_out(frame, person)
        there, (x, y, w, h) = np.zeros_like(person), effect.box
        there[y:y + h, x:x + w] = effect.still[1]
        self.assertGreater(there[(fingers > 0) & (person > 0.9)].mean(), 0.7)


class Backgrounds(unittest.TestCase):
    def test_no_ghost_in_a_saved_background(self):
        room, frame, mask = scene()
        saved = Room(1280, 720)
        saved.set([room] * 3)
        for _ in range(20):
            saved.learn(frame, np.zeros_like(mask))  # the person was missed completely
        np.testing.assert_array_equal(saved.picture, room)

    def test_brief_misses_do_not_leave_a_ghost(self):
        room, frame, mask = scene()
        learner = Room(1280, 720)
        for i in range(40):
            learner.learn(frame, np.zeros_like(mask) if i % 8 == 0 else mask)
        self.assertEqual(np.count_nonzero(learner.known[mask > 0.9]), 0)

    def test_saved_background_follows_the_light(self):
        room, frame, mask = scene()
        saved = Room(1280, 720)
        saved.set([room])
        x = np.linspace(0.6, 0.95, 1280)[None, :, None]  # dimmer, and more so on the left
        light = x * np.array([1.0, 0.95, 0.9])
        now, truth = (np.clip(i * light, 0, 255).astype(np.uint8) for i in (frame, room))
        error = np.abs(saved.render(now, mask).astype(int) - truth)
        self.assertLess(error[mask > 0.9].mean(), 6)

    def test_it_notices_when_the_camera_has_been_moved(self):
        room, _, mask = scene()
        rng = np.random.default_rng(5)
        for x, y, wide, high in rng.integers((0, 0, 20, 20), (1200, 680, 170, 130), (90, 4)):
            colour = [int(n) for n in rng.integers(20, 240, 3)]
            cv2.rectangle(room, (x, y), (x + wide, y + high), colour, -1)  # a room with many things in it
        you = np.dstack([200 * mask, 90 * mask, 40 * mask])

        def camera(picture, turn=0.0, larger=1.0, across=0, down=0, light=1.0, noise=2.0):
            move = cv2.getRotationMatrix2D((640, 360), turn, larger) + np.float32([[0, 0, across], [0, 0, down]])
            now = cv2.warpAffine(picture, move, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
            now = now * (1 - mask[..., None]) + you
            return np.clip(light * now + rng.normal(0, noise, now.shape), 0, 255).astype(np.uint8)
        saved, chair = Room(1280, 720), room.copy()
        saved.set([room])
        cv2.rectangle(chair, (900, 300), (1200, 720), (30, 30, 34), -1)
        for now in (camera(room), camera(room, light=0.5, noise=4), camera(room, light=1.6), camera(chair)):
            self.assertFalse(saved.moved(now, mask))
        for how in (dict(across=20), dict(down=-20, light=0.6), dict(turn=3), dict(larger=1.06), dict(across=300)):
            self.assertTrue(saved.moved(camera(room, **how), mask), how)
        self.assertFalse(saved.moved(camera(room, across=20), np.ones_like(mask)))  # you're all that's in the picture
        saved.set([np.full_like(room, 200)])
        self.assertFalse(saved.moved(camera(saved.picture, across=20), mask))  # a white wall doesn't tell

    def test_moved_chair_leaves_no_patch(self):
        room, frame, mask = scene()

        def with_chair(image, x):
            image = image.copy()
            image[300:, x:x + 130] = (35, 35, 40)  # beside the person, not over them
            return image
        saved = Room(1280, 720)
        saved.set([with_chair(room, 960)])
        for shift in (40, 80):
            result = saved.render(with_chair(frame, 960 + shift), mask).astype(int)
            error = np.abs(result - with_chair(room, 960))[mask > 0.9]
            self.assertLess(error.mean(), 2)
            self.assertLess(error.max(), 15)

    def test_save_and_load(self):
        room, _, _ = scene()
        with tempfile.TemporaryDirectory() as folder:
            first, second = Room(1280, 720), Room(1280, 720)
            first.set([room])
            first.save(Path(folder) / "b.png")
            self.assertTrue(second.load(Path(folder) / "b.png"))
        np.testing.assert_array_equal(second.picture, room)
        self.assertTrue(second.saved)


class Sounds(unittest.TestCase):
    def test_dust_sound(self):
        for side, near, far in ((1, 1, 0), (-1, 0, 1)):
            samples = sound.make(3.2, side)
            self.assertEqual(samples.shape, (int((3.2 + sound.TAIL) * sound.RATE), 2))
            self.assertLessEqual(np.abs(samples).max(), 0.81)
            self.assertLess(np.abs(samples[-50:]).max(), 0.01)
            level = np.sqrt((samples[:len(samples) // 14 * 14].reshape(14, -1) ** 2).mean(axis=1))
            top = level.argmax()  # one swell: up once, down once
            self.assertTrue((np.diff(level[:top + 1]) > 0).all() and (np.diff(level[top:]) < 0).all())
            self.assertLess(np.abs(samples).max(), 6 * level.max())  # no clicks sticking out
            power = np.abs(np.fft.rfft(samples[:, near])) ** 2
            low = np.fft.rfftfreq(len(samples), 1 / sound.RATE) < 200
            self.assertLess(power[low].sum(), 0.02 * power.sum())  # no rumble
            late = np.sqrt((samples[len(samples) // 2:] ** 2).mean(axis=0))
            self.assertGreater(late[near], 1.3 * late[far])

    def test_snap_comes_first_and_dust_after_the_pause(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(sound.yours(Path(folder), "snap"))
        snap = sound.built_in_snap()
        dust = sound.make(3.2, 1)
        both = sound.together(snap, dust, 1.2)
        start = int(1.2 * sound.RATE)
        self.assertEqual(len(both), start + len(dust))
        self.assertLessEqual(np.abs(both).max(), 0.81)
        self.assertLess(np.abs(both).max(axis=1).argmax(), 0.02 * sound.RATE)  # sharp and at once
        level = [np.sqrt((both[int(a * sound.RATE):int(b * sound.RATE)] ** 2).mean())
                 for a, b in ((0, 0.05), (0.9, 1.15), (2, 2.6))]
        self.assertLess(level[1], level[2])  # it's quiet in between
        self.assertLess(level[2], 0.5 * level[0])  # and the snap is the loud part

    def test_your_own_snap_file(self):
        import wave
        rate = 44100
        t = np.arange(rate * 9) / rate
        tone = np.where(t < 0.5, 0, 0.3 * np.sin(2 * np.pi * 440 * t))  # quiet, after a silence
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "snap.wav"
            with wave.open(str(path), "wb") as file:
                file.setparams((1, 2, rate, 0, "NONE", ""))
                file.writeframes((tone * 32767).astype("<i2").tobytes())
            samples = sound.yours(Path(folder), "snap")
            self.assertIsNone(sound.yours(Path(folder), "loki"))
            path.write_bytes(b"not a sound")
            with self.assertLogs("mseeyou", "WARNING"):
                self.assertIsNone(sound.yours(Path(folder), "snap"))
        self.assertEqual(samples.shape, (6 * sound.RATE, 2))
        self.assertAlmostEqual(float(np.abs(samples).max()), 1, delta=0.02)
        self.assertGreater(np.abs(samples[:200]).max(), 0.5)  # the silence is gone
        second = np.abs(np.fft.rfft(samples[:sound.RATE, 0]))
        self.assertEqual(int(second.argmax()), 440)

    def test_winding_up_gets_louder_and_higher(self):
        t = np.arange(sound.RATE) / sound.RATE
        tone = np.stack([np.sin(2 * np.pi * 300 * t)] * 2, 1).astype(np.float32)
        up = sound.wind_up(tone, 0.6)
        self.assertEqual(up.shape, (round(0.6 * sound.RATE), 2))
        parts = np.array_split(up[:, 0], 4)
        loud = [np.abs(p).max() for p in parts]
        self.assertEqual(loud, sorted(loud))
        self.assertTrue(loud[0] < 0.15 and loud[-1] > 0.8)
        high = [np.count_nonzero(np.diff(np.sign(p))) for p in parts]
        self.assertGreater(high[-1], 1.8 * high[0])

    def test_goes_to_the_call_only_when_asked(self):
        for to_call, cable, expected in ((True, 7, [None, 7]), (False, 7, [None]), (True, None, [None])):
            with mock.patch.object(sound, "cable", lambda: cable), \
                    mock.patch.object(sound, "_start") as start:
                sound.play(np.zeros((9, 2)), 0.5, to_call)
                self.assertEqual([call.args[1] for call in start.call_args_list], expected)
        with mock.patch.object(sound, "cable", lambda: 7), mock.patch.object(sound, "_start") as start:
            sound.play(np.zeros((9, 2)), 0.5, True, to_you=False)
            self.assertEqual([call.args[1] for call in start.call_args_list], [7])

    def test_never_listens_to_the_cable(self):
        import sounddevice as sd
        self.assertFalse(sd.query_devices(sound.microphone())["name"].startswith("CABLE"))
        real = sd.query_devices

        def cable_is_default(device=None, kind=None):
            return {"name": "CABLE Output (VB-Audio Virtual "} if kind else real(device)
        with mock.patch.object(sd, "query_devices", cable_is_default):
            chosen = real(sound.microphone())
        self.assertGreater(chosen["max_input_channels"], 0)
        self.assertFalse(chosen["name"].startswith("CABLE"))

    def test_voice_crumbles_to_nothing(self):
        import random
        dice = random.Random(1)
        levels = [np.mean([voice.crumble(p, dice) for _ in range(500)]) for p in (0, 0.3, 0.6, 1)]
        self.assertEqual((levels[0], levels[-1]), (1, 0))
        self.assertEqual(levels, sorted(levels, reverse=True))


class FakeMicrophones:
    levels, history = {}, []

    def carrying_voice_to(self, pids):
        FakeMicrophones.pids = pids
        return ["mic"]

    def get(self, name):
        return self.levels[name]

    def set(self, name, level):
        self.levels[name] = level
        self.history.append(level)
        return True

    def close(self):
        pass


class Voice(unittest.TestCase):
    """Never touches the real microphone level."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.record = Path(folder.name) / "level.json"
        FakeMicrophones.levels, FakeMicrophones.history = {"mic": 0.82}, []

    def test_level_is_put_back(self):
        effect = voice.VoiceDust(["Zoom"], 0.5, self.record, FakeMicrophones)
        with mock.patch.object(winbits, "pids_of", lambda calls: calls):
            effect.start()
            time.sleep(0.9)
        self.assertEqual((FakeMicrophones.levels["mic"], FakeMicrophones.pids), (0, ["Zoom"]))
        self.assertTrue(self.record.exists())
        effect.restore()
        self.assertEqual(FakeMicrophones.levels["mic"], 0.82)
        self.assertFalse(self.record.exists())
        self.assertLessEqual(max(FakeMicrophones.history), 0.82)

    def test_level_is_put_back_after_a_crash(self):
        self.record.write_text('{"mic": 0.82}')
        FakeMicrophones.levels["mic"] = 0
        voice.put_back(self.record, FakeMicrophones())
        self.assertEqual(FakeMicrophones.levels["mic"], 0.82)
        self.assertFalse(self.record.exists())

    def test_can_find_the_microphone_the_call_uses(self):
        mics = voice.Microphones()
        for name in mics.used_by(winbits.pids_of(winbits.CALLS)):
            self.assertTrue(0 <= mics.get(name) <= 1)
        self.assertEqual(mics.used_by([]), [])
        titles = []
        mics._which(lambda device: titles.append(mics._title(device)))
        self.assertTrue(titles and all(titles), titles)
        self.assertEqual(len(mics.everything()), len(titles))
        self.assertEqual(len(mics.cables()), sum(t.startswith("CABLE") for t in titles))
        mics.close()

    def test_the_cable_itself_is_never_turned_down(self):
        class Mics(voice.Microphones):
            def __init__(self, discord, own):
                self.discord, self.own = discord, own

            def used_by(self, pids):
                return self.own if pids == [os.getpid()] else self.discord

            def everything(self):
                return ["webcam", "headset", "cable"]

            def cables(self):
                return ["cable"]
        for discord, own, expected in ((["webcam"], ["headset"], ["webcam"]), ([], ["webcam"], []),
                                       (["cable"], ["webcam"], ["webcam"]),
                                       (["cable"], [], ["webcam", "headset"])):
            self.assertEqual(Mics(discord, own).carrying_voice_to([1]), expected)


class Leaving(unittest.TestCase):
    """The whole app on a made-up clock, with a fake webcam, fake hands and fake calls."""

    def setUp(self):
        import app
        _, self.frame, self.mask = scene()
        self.presses, self.now, self.snap_at, self.flipping = [], 100.0, None, False
        self.catching = False
        eyes, webcam = mock.Mock(), mock.Mock(error=None)
        eyes.person.side_effect = lambda frame: self.mask
        eyes.you.side_effect = lambda frame, hands=None: self.mask
        eyes.hands.side_effect = lambda frame: self.hands()
        eyes.face.side_effect = lambda frame: None
        eyes.lately = []
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.beeps = mock.Mock()  # or everyone at this PC would hear them
        for name, value in {"Eyes": lambda: eyes, "Webcam": lambda wanted: webcam,
                            "DATA": Path(folder.name), "winsound": self.beeps}.items():
            patch = mock.patch.object(app, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.voice = mock.Mock()
        patch = mock.patch.object(app, "VoiceDust", self.voice)
        patch.start()
        self.addCleanup(patch.stop)
        for name, value in {"press_hotkey": self.pressed, "leave_zoom": lambda: self.pressed("Zoom")}.items():
            patch = mock.patch.object(winbits, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.webcam, self.leaves = webcam, 1  # how many presses it takes until the call reacts
        config = dict(leave_hotkey="ctrl+shift+alt+l", camera="", microphone=False,
                      pause_seconds=0.5, dust_seconds=1.0, illusion_seconds=1.0, bifrost_seconds=1.0, empty_seconds=0.8,
                      sound=False, voice_dust=True)
        self.args = argparse.Namespace(practice=False, no_disconnect=False, no_mic=True, trace=None,
                                       background=False, seconds=None)
        self.app = app.MSeeYou(config, self.args, None)
        self.addCleanup(lambda: [character.film.close() for character in self.app.characters.values()
                                 if getattr(character, "film", None)])

    def pressed(self, keys):
        self.presses.append((keys, self.app.state))
        if len(self.presses) >= self.leaves:
            self.app.watcher.video_on = []

    def hands(self):
        if self.snap_at is None or self.now < self.snap_at:
            return {}
        x, size = 0.8, 1500  # `size` makes pixels of its points
        if self.catching:  # held up for 0.7 s, then closed in 0.2 s
            points = open_hand(0, curl=0.95 * np.clip((self.now - self.snap_at - 0.7) / 0.2, 0, 1))
        elif self.flipping:  # held up for 0.7 s, then turned around in 0.3 s
            points = open_hand(180 * np.clip((self.now - self.snap_at - 0.7) / 0.3, 0, 1))
        else:
            points, x, size = hand(*(PRESS if self.now < self.snap_at + 0.2 else LANDED)), 0.9, 100
        return {"Right": (points, x, 0.5, np.float32(points[:, :2] * size + (x * 1280, 360)))}

    def run_for(self, seconds):
        for _ in range(round(seconds * FPS)):
            self.now += 1 / FPS
            self.webcam.latest = (round(self.now * FPS), self.now, self.frame)
            picture = self.app.tick(self.now)
        return picture

    def snap(self):
        self.snap_at = self.now

    def test_snap_with_video_on_leaves_once(self):
        self.app.watcher.video_on = ["Discord"]
        self.run_for(1)
        self.snap()
        self.run_for(1.5)
        self.assertEqual((self.app.state, self.presses), ("leaving", []))
        self.run_for(6)
        self.assertEqual(self.presses, [("ctrl+shift+alt+l", "gone")])
        self.assertEqual(self.app.state, "idle")
        self.voice.return_value.start.assert_called_once()
        self.voice.return_value.restore.assert_called_once()

    def test_space_stops_it_and_you_stay(self):
        for wait in (0.6, 1.5, 3.2):  # before the first dust, halfway, and in the empty room
            self.app.watcher.video_on = ["Discord"]
            self.run_for(1)
            self.snap()
            self.run_for(wait)
            self.assertIn(self.app.state, ("leaving", "gone"))
            self.snap_at = None
            self.app.stop(self.now)
            self.assertIs(self.run_for(3), self.frame)
            self.assertEqual((self.app.state, self.presses, self.app.voice), ("live", [], None))

    def test_without_a_microphone_a_snap_only_counts_if_you_turned_it_off_yourself(self):
        self.app.mic, self.app.room.saved = mock.Mock(heard=[], stream=None), True
        self.app.watcher.video_on, self.args.no_mic = ["Discord"], False
        for wanted, state in ((True, "live"), (False, "leaving")):
            self.app.config["microphone"] = wanted
            self.run_for(1)
            self.assertEqual("No microphone" in self.app.status(self.now), wanted)
            self.snap()
            self.run_for(1)
            self.assertEqual(self.app.state, state)
        self.app.stop(self.now)
        self.app.config["microphone"], self.snap_at = True, None
        self.app.pick("loki")  # who doesn't need it
        self.run_for(3)
        self.assertNotIn("microphone", self.app.status(self.now))

    def test_trying_the_effect_in_a_call_does_not_leave(self):
        self.app.watcher.video_on = ["Discord"]
        self.run_for(1)
        self.app.try_effect(self.now)
        self.run_for(1 / FPS)
        self.assertEqual(self.app.state, "leaving")
        self.run_for(7)
        self.assertEqual((self.app.state, self.presses), ("live", []))
        self.voice.assert_not_called()

    def test_sounds_start_with_the_snap(self):
        self.app.sounds = {1: "right", -1: "left"}
        self.app.config["sound_volume"] = 0.5
        with mock.patch.object(sound, "play") as play, mock.patch.object(sound, "refresh"):
            self.app.practice(self.now)
            for video, test in ((False, False), (True, True), (True, False)):
                self.app.watcher.video_on = ["Discord"] if video else []
                self.run_for(1)
                if test:
                    self.app.try_effect(self.now)
                    self.run_for(1 / FPS)
                else:
                    self.snap()
                    self.run_for(0.5)
                self.assertFalse(self.app.started)  # still whole when the sound starts
                play.assert_called_once_with("right", 0.5, to_call=video)
                play.reset_mock()
                self.snap_at = None
                self.run_for(7)
                self.assertEqual(self.app.state, "live")

    def test_call_sound_plays_only_to_the_call(self):
        self.app.config["sound_volume"] = 0.5
        with mock.patch.object(sound, "play") as play, mock.patch.object(sound, "refresh"), \
                mock.patch.object(sound, "cable") as cable:
            for sounds, found, plays in (({}, 7, 0), ({1: "right"}, None, 0), ({1: "right"}, 7, 1)):
                self.app.sounds, cable.return_value = sounds, found
                self.app.test_call_sound()
                self.assertEqual(play.call_count, plays)
                self.assertTrue(self.app.message)
            play.assert_called_once_with("right", 0.5, to_call=True, to_you=False)
            self.assertEqual((self.app.state, self.presses), ("idle", []))

    def test_trying_the_effect_starts_the_webcam_first(self):
        self.app.try_effect(self.now)
        self.assertEqual(self.app.state, "idle")
        self.run_for(1)
        self.assertEqual(self.app.state, "leaving")
        self.run_for(30)  # plays once, and then the webcam goes off again
        self.assertEqual((self.app.state, self.presses), ("idle", []))

    def test_loki_leaves_with_a_flip_and_not_a_snap(self):
        self.app.pick("loki")
        self.assertEqual(self.app.character.name, "Loki")
        self.app.watcher.video_on = ["Discord"]
        self.run_for(1)
        self.snap()
        self.run_for(3)
        self.assertEqual((self.app.state, self.presses), ("live", []))
        self.flipping = True
        self.snap()
        self.run_for(1.2)
        self.assertEqual((self.app.state, type(self.app.effect)), ("leaving", Illusion))
        self.run_for(6)
        self.assertEqual((self.app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))

    def test_thor_leaves_with_a_catch_and_nothing_else(self):
        self.app.pick("thor")
        self.app.watcher.video_on = ["Discord"]
        for self.flipping, self.catching in ((False, False), (True, False)):
            self.run_for(1)
            self.snap()
            self.run_for(3)
            self.assertEqual((self.app.state, self.presses), ("live", []))
        self.snap_at, self.flipping = None, False
        self.run_for(2)
        self.catching = True
        self.snap()
        self.run_for(1.4)
        self.assertEqual((self.app.state, type(self.app.effect)), ("leaving", Bifrost))
        self.run_for(6)
        self.assertEqual((self.app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))

    def test_cyclops_leaves_with_two_fingers_beside_the_eye(self):
        import app
        eyes, hand = self.app.eyes, [None]
        eyes.face.side_effect = lambda frame: FACE
        eyes.hands.side_effect = lambda frame: {"Right": hand[0]} if hand[0] else {}
        self.app.watcher.video_on = ["Discord"]
        for name, state in (("thor", "live"), ("cyclops", "leaving")):
            self.app.pick(name)
            hand[0] = None
            self.run_for(1)
            eyes.face.reset_mock()
            hand[0] = two_fingers(735, 265)
            self.run_for(1)
            self.assertEqual((self.app.state, self.presses), (state, []))
            self.assertEqual(eyes.face.called, name == "cyclops")  # it costs time
        self.assertIsInstance(self.app.effect, OpticBlast)
        self.assertTrue(self.app.effect.found)
        self.run_for(7)
        self.assertEqual((self.app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))

    def test_antman_leaves_with_a_pinch(self):
        eyes, gap = self.app.eyes, [None]
        eyes.hands.side_effect = lambda frame: {} if gap[0] is None else {"Right": pinching(gap[0])}
        self.app.watcher.video_on = ["Discord"]
        for name, state in (("thor", "live"), ("antman", "leaving")):
            self.app.pick(name)
            for gap[0] in (None, 0.8, 0.1):
                self.assertEqual(self.app.state, "idle" if name == "thor" and gap[0] is None else "live")
                self.run_for(0.5)
            self.assertEqual((self.app.state, self.presses), (state, []))
        self.assertIsInstance(self.app.effect, Shrink)
        self.run_for(5)
        self.assertEqual((self.app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))

    def test_spiderman_leaves_with_the_web_sign(self):
        eyes, shown = self.app.eyes, [False]
        eyes.hands.side_effect = lambda frame: signing() if shown[0] else {}
        self.app.watcher.video_on = ["Discord"]
        for name, state in (("thor", "live"), ("torch", "live"), ("spiderman", "leaving")):
            self.app.pick(name)
            for shown[0] in (False, True):
                self.run_for(0.7)
            self.assertEqual((self.app.state, self.presses), (state, []))
        self.assertIsInstance(self.app.effect, Web)
        self.run_for(5)
        self.assertEqual((self.app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))

    def test_the_hidden_ones_leave_with_their_own_gestures(self):
        eyes, shown = self.app.eyes, [{}]
        eyes.hands.side_effect = lambda frame: shown[0]
        self.app.watcher.video_on = ["Discord"]
        web, three, arms = signing(), signing((0, 0, 0.95, 0.95)), crossing()
        for name, wrong, right, kind in (("threadline", three, web, WovenSuit), ("emberstep", arms, three, Puff),
                                         ("quartzguard", web, arms, CrystalSuit)):
            self.app.pick(name)
            self.presses.clear()
            for shown[0], state in (({}, "live"), (wrong, "live"), ({}, "live"), (right, "leaving")):
                self.run_for(1.1)
                self.assertEqual((self.app.state, self.presses), (state, []), name)
            self.assertIsInstance(self.app.effect, kind)
            shown[0] = {}
            self.run_for(6)
            self.assertEqual((self.app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))
            self.app.watcher.video_on = []
            self.run_for(1)
            self.app.watcher.video_on = ["Discord"]

    def test_the_torch_leaves_when_a_fist_bursts_open(self):
        eyes, closed = self.app.eyes, [None]
        eyes.hands.side_effect = lambda frame: {} if closed[0] is None else {
            "Right": (open_hand(0, curl=closed[0]), 0.7, 0.5)}
        self.app.watcher.video_on = ["Discord"]
        for name, state in (("antman", "live"), ("torch", "leaving")):
            self.app.pick(name)
            for closed[0] in (None, 0.95, 0):
                self.run_for(0.5)
            self.assertEqual((self.app.state, self.presses), (state, []))
        self.assertIsInstance(self.app.effect, Flames)
        np.testing.assert_allclose(self.app.effect.hands, [(0.7 * 1280, 0.5 * 720)])  # it starts there
        self.run_for(6)
        self.assertEqual((self.app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))

    def test_both_hands_lead_to_the_other_three(self):
        """Mr. Fantastic leaves when something is pulled apart, the Invisible Woman with two palms, and the
        Thing with a punch."""
        eyes, shown = self.app.eyes, [{}]
        eyes.hands.side_effect = lambda frame: shown[0]
        pull, hold = (pulling(0.3), pulling(1.4), pulling(3.2)), (palms(),) * 3
        punch = (punching(3.2),) * 2 + (punching(0.6),)
        for name, moves, effect in (("invisible", pull, None), ("fantastic", hold, None), ("thing", hold, None),
                                    ("thing", pull, None), ("fantastic", punch, None), ("invisible", punch, None),
                                    ("fantastic", pull, Stretch), ("invisible", hold, Glass),
                                    ("thing", punch, Rocks)):
            self.app.watcher.video_on = ["Discord"]
            self.app.pick(name)
            self.presses.clear()
            for shown[0] in ({}, *moves):
                self.run_for(0.4)
            self.assertEqual((self.app.state, self.presses), ("leaving" if effect else "live", []), name)
            if effect:
                self.assertIsInstance(self.app.effect, effect)
                self.assertEqual(len(self.app.effect.hands), 2)
                self.assertEqual([flat.shape for flat in self.app.effect.fingers], [(21, 2)] * 2)
                shown[0] = {}
                self.run_for(6)
                self.assertEqual((self.app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))

    def gesture(self, motion, seconds=1.0):
        """Move your hands like that, and hide them again."""
        since = self.now
        self.app.eyes.hands.side_effect = lambda frame: motion(self.now - since)
        self.run_for(seconds)
        self.app.eyes.hands.side_effect = lambda frame: {}

    def tear(self, seconds=1.0):
        self.gesture(Tears.tear(), seconds)

    def slam(self, seconds=1.0):
        self.gesture(Tears.OTHERS["slamming them down"], seconds)

    def test_the_hulk_tears_his_shirt_open_and_leaves_with_a_slam(self):
        app = self.app
        app.watcher.video_on = ["Discord"]
        for name in ("thing", "invisible", "hulk"):
            app.pick(name)
            self.slam()  # doesn't count without the other one
            self.assertEqual((app.state, self.presses), ("live", []))
            self.tear()
            self.assertEqual(app.state, "leaving" if name == "hulk" else "live")
        self.assertIsInstance(app.effect, Smash)
        self.assertIn("raise both fists", app.status(self.now))
        self.run_for(5)  # you're green, but you stay in the call
        self.tear()
        self.assertEqual((app.state, app.effect.waiting, self.presses), ("leaving", True, []))
        self.voice.assert_not_called()  # they still hear you
        self.assertNotIn("then", app.sounds)  # without sounds
        self.slam()
        self.assertEqual((app.state, app.effect.waiting, self.presses), ("leaving", False, []))
        self.assertEqual(app.status(self.now), "Hulk smash!")
        self.voice.return_value.start.assert_called_once()
        self.run_for(3)
        self.assertEqual((app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))

    def test_without_a_slam_the_hulk_calms_down_and_stays(self):
        app = self.app
        app.pick("hulk")
        app.watcher.video_on = ["Discord"]
        with mock.patch.object(Smash, "WAITS", 2.0):
            for _ in range(2):
                self.run_for(0.5)
                self.tear()
                self.assertEqual(app.state, "leaving")
                self.run_for(3.2)
                self.assertEqual((app.state, self.presses), ("live", []))
                self.assertIs(self.run_for(0.1), self.frame)
                self.slam()  # it's too late for that
                self.assertEqual((app.state, self.presses), ("live", []))
        self.voice.assert_not_called()

    def test_the_hulk_stops_waiting_when_you_want_something_else(self):
        app = self.app
        app.pick("hulk")
        app.watcher.video_on = ["Discord"]
        for change in (lambda: app.stop(self.now), app.toggle_enabled, lambda: app.pick("thor")):
            self.run_for(0.5)
            self.tear()
            self.assertEqual((app.state, app.effect.waiting), ("leaving", True))
            app.pick("hulk")  # that's who you are already
            self.assertEqual(app.state, "leaving")
            change()
            self.assertEqual(app.state, "live")
            self.assertIs(self.run_for(0.1), self.frame)
            self.slam()
            self.assertEqual((app.state, self.presses), ("live", []))
            if not app.enabled:
                app.toggle_enabled()
        self.assertEqual(app.choice, "thor")
        self.snap_at = None

    def test_the_slam_decides_whether_you_leave_the_call(self):
        """You may turn your video on or off after you've torn your shirt open."""
        app = self.app
        app.pick("hulk")
        app.practice(self.now)
        for video, state, presses in ((False, "live", 0), (True, "idle", 1)):
            app.watcher.video_on = [] if video else ["Discord"]
            self.run_for(0.5)
            self.tear()
            self.assertEqual((app.state, app.for_real), ("leaving", not video))
            app.watcher.video_on = ["Discord"] if video else []
            if video:
                app.practice_until = 0
            self.run_for(0.5)
            self.slam()
            self.assertEqual((app.state, app.for_real), ("leaving", video))
            self.run_for(3)
            self.assertEqual((app.state, len(self.presses)), (state, presses))

    def test_only_the_hulk_waits_for_a_second_gesture(self):
        app = self.app
        for name in app.characters:
            app.pick(name)
            app.try_effect(self.now)
            waited, most = 0, 0
            while app.state != "gone":
                self.run_for(1 / FPS)
                if app.state == "leaving":  # some effects have a lot of names for their own things
                    self.assertIsInstance(app.effect.waiting, bool, name)
                    self.assertIsInstance(app.effect.calm, bool, name)
                    waited += app.effect.waiting
                most += 1
                self.assertLess(most, 15 * FPS, name)
            self.assertEqual(waited > 0, name == "hulk", name)
            self.run_for(1.5)
            self.assertEqual(app.state, "live", name)

    def test_trying_the_hulk_slams_by_itself(self):
        app = self.app
        app.pick("hulk")
        app.watcher.video_on = ["Discord"]
        self.run_for(0.5)
        app.sounds = {1: "roar", -1: "roar", "then": "smash"}
        app.config["sound_volume"] = 0.5
        with mock.patch.object(sound, "play") as play, mock.patch.object(sound, "stop"):
            app.try_effect(self.now)
            self.run_for(1)
            self.assertEqual((app.state, app.effect.waiting), ("leaving", True))
            self.assertEqual([call.args[0] for call in play.call_args_list], ["roar"])
            self.run_for(1.4)
            self.assertFalse(app.effect.waiting)
            self.assertEqual([call.args[0] for call in play.call_args_list], ["roar", "smash"])
            self.run_for(4)
        self.assertEqual((app.state, self.presses), ("live", []))
        self.voice.assert_not_called()

    def test_black_panther_leaves_with_crossed_arms(self):
        eyes, crossed = self.app.eyes, [False]
        eyes.hands.side_effect = lambda frame: crossing(y=0.5) if crossed[0] else {}
        self.app.watcher.video_on = ["Discord"]
        for name, state, sure in (("thing", "live", 0.2), ("thor", "live", 0.5), ("panther", "leaving", 0.1)):
            self.app.pick(name)
            eyes.look_for_hands.assert_called_with(sure, False)
            crossed[0] = False
            self.run_for(1.2)
            crossed[0] = True
            self.run_for(0.3)
            self.assertEqual((self.app.state, self.presses), ("live", []))
            self.run_for(0.4)
            self.assertEqual((self.app.state, self.presses), (state, []))
        self.assertIsInstance(self.app.effect, Shockwave)
        below = 2.1 * 81 / np.tan(np.radians(38))  # a palm has 81 pixels
        np.testing.assert_allclose(self.app.effect.heart, (640, 360 + below), atol=12)  # where the arms cross
        self.assertIsNone(self.app.character.detector.heart)  # it's only for this time
        self.run_for(6)
        self.assertEqual((self.app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))

    def test_vision_leaves_with_a_fingertip_on_the_forehead(self):
        eyes, hand = self.app.eyes, [None]
        eyes.face.side_effect = lambda frame: FACE
        eyes.hands.side_effect = lambda frame: {"Right": hand[0]} if hand[0] else {}
        self.app.watcher.video_on = ["Discord"]
        for name, state, sure in (("cyclops", "live", 0.5), ("spiderman", "live", 0.5), ("vision", "leaving", 0.1)):
            self.app.pick(name)
            eyes.look_for_hands.assert_called_with(sure, False)
            hand[0] = None
            self.run_for(1)
            hand[0] = fingertip(645, 205)
            self.run_for(0.4)
            self.assertEqual((self.app.state, self.presses), ("live", []))
            self.run_for(0.3)
            self.assertEqual((self.app.state, self.presses), (state, []))
        self.assertIsInstance(self.app.effect, StoneBlast)
        self.assertAlmostEqual(self.app.effect.stone[0], FACE[:2, 0].mean(), delta=3)
        self.assertIsNotNone(self.app.effect.hand)  # the stone is behind it
        hand[0], self.frame = None, 255 - self.frame  # you take it away
        self.run_for(0.2)
        self.assertIsNone(self.app.effect.hand)
        self.assertIsNone(self.app.character.detector.face)  # it's only for this time
        self.run_for(6)
        self.assertEqual((self.app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))

    def test_captain_america_leaves_with_a_salute(self):
        eyes, hand = self.app.eyes, [None]
        eyes.face.side_effect = lambda frame: FACE
        eyes.hands.side_effect = lambda frame: {"Right": hand[0]} if hand[0] else {}
        self.app.watcher.video_on = ["Discord"]
        for name, state, sure in (("cyclops", "live", 0.5), ("vision", "live", 0.1), ("captain", "leaving", 0.1)):
            self.app.pick(name)
            eyes.look_for_hands.assert_called_with(sure, False)
            hand[0] = None
            self.run_for(1)
            hand[0] = Salutes.hand(left=True)
            self.run_for(0.35)
            self.assertEqual((self.app.state, self.presses), ("live", []))
            self.run_for(0.3)
            self.assertEqual((self.app.state, self.presses), (state, []))
        self.assertIsInstance(self.app.effect, Throw)
        self.run_for(6)
        self.assertEqual((self.app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))

    def test_deadpool_leaves_with_a_heart(self):
        eyes, there = self.app.eyes, [False]
        eyes.hands.side_effect = lambda frame: hearted(0.45, 0.6) if there[0] else {}
        self.app.watcher.video_on = ["Discord"]
        for name, state, how in (("panther", "live", (0.1, False)), ("fantastic", "live", (0.5, False)),
                                 ("deadpool", "leaving", (0.1, True))):
            self.app.pick(name)
            eyes.look_for_hands.assert_called_with(*how)
            there[0] = False
            self.run_for(1.2)
            there[0] = True
            self.run_for(0.4)
            self.assertEqual((self.app.state, self.presses), ("live", []))
            self.run_for(0.3)
            self.assertEqual((self.app.state, self.presses), (state, []))
        self.assertIsInstance(self.app.effect, Slices)
        np.testing.assert_allclose(self.app.effect.spot, (576, 432 + 37), atol=6)  # the cuts cross in the heart
        self.assertIsNone(self.app.character.detector.heart)  # it's only for this time
        self.run_for(6)
        self.assertEqual((self.app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))

    def test_the_picture_falls_apart_with_its_sound(self):
        from characters import CHARACTERS, SOUNDS
        import app
        config = app.load_config(*[Path(__file__).parent / "config.toml"] * 2)
        level = sound.levels(sound.load(SOUNDS / "deadpool.wav", trim=False))
        with tempfile.TemporaryDirectory() as folder:
            deadpool = CHARACTERS["deadpool"](config)
            samples = deadpool.sounds(Path(folder))
            np.testing.assert_array_equal(samples[1], samples[-1][:, ::-1])  # it comes from the side of the first cut
            self.assertAlmostEqual(deadpool.falls, 1.6, delta=0.06)
            for cut in Slices.CUTS:  # there's a sound with each cut, and a pause after them
                here = round(cut / sound.STEP)
                self.assertGreater(level[here - 1:here + 2].max(), 0.4 * level.max())
            self.assertLess(level[round(0.95 / sound.STEP):round(1.45 / sound.STEP)].max(), 0.02 * level.max())
            self.assertAlmostEqual(deadpool.seconds, deadpool.falls + Slices.APART)
            t = np.arange(4 * sound.RATE) / sound.RATE  # your own one is loudest after 2.2 seconds
            tone = np.sin(2 * np.pi * 300 * t) * (0.2 + 0.7 * (np.abs(t - 2.2) < 0.05))
            with wave.open(str(Path(folder) / "deadpool.wav"), "wb") as file:
                file.setnchannels(1), file.setsampwidth(2), file.setframerate(sound.RATE)
                file.writeframes(np.round(20000 * tone).astype("<i2").tobytes())
            deadpool.sounds(Path(folder))
            self.assertAlmostEqual(deadpool.falls, 2.2, delta=0.08)

    def swipe(self, start, to, seen=True, seconds=1.1):
        """The app sees your arm go there. Between them it's too fast to be recognised, and without `seen` also later."""
        motion, begun = swiping(0.2, start, to), self.now
        for _ in range(round(seconds * FPS)):
            t = self.now + 1 / FPS - begun
            hands = motion(t)
            self.frame = cv2.resize(arms(hands), (1280, 720))
            self.app.eyes.hands.side_effect = lambda frame: hands if t < 0.5 or seen and t > 0.7 else {}
            self.run_for(1 / FPS)

    def test_wolverine_leaves_with_a_swipe(self):
        app = self.app
        app.watcher.video_on = ["Discord"]
        face = np.float32([(600, 220), (680, 220), (640, 255), (640, 300), (560, 240), (720, 240)])
        app.eyes.face.side_effect = lambda frame: face
        for seen in (True, False):
            for start, to, way in (((0.72, 0.5), (0.28, 0.55), -1), ((0.28, 0.5), (0.72, 0.55), 1)):
                self.presses.clear()
                app.watcher.video_on = ["Discord"]
                for name, how in (("deadpool", (0.1, True)), ("fantastic", (0.5, False)),
                                  ("wolverine", (0.1, False))):
                    app.pick(name)
                    app.eyes.look_for_hands.assert_called_with(*how)
                    if name == "wolverine":
                        self.swipe(start, start, seconds=0.6)  # only holding it up
                        self.assertEqual(app.state, "live")
                    self.swipe(start, to, seen)
                    self.assertEqual((app.state, self.presses), ("leaving" if name == "wolverine" else "live", []))
                self.assertIsInstance(app.effect, Slashes)
                self.assertIs(app.effect.face, face)
                self.assertGreater(app.effect.ways[1][0] * way, 0.7)  # they go the way of the fist
                self.assertIsNone(app.character.spell)  # and that's only for this time
                self.run_for(6)
                self.assertEqual((app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))

    def test_the_slashes_come_with_their_sound(self):
        from characters import CHARACTERS, SOUNDS
        import app
        config = app.load_config(*[Path(__file__).parent / "config.toml"] * 2)
        level = sound.levels(sound.load(SOUNDS / "wolverine.wav", trim=False))
        with tempfile.TemporaryDirectory() as folder:
            wolverine = CHARACTERS["wolverine"](config)
            samples = wolverine.sounds(Path(folder))
            np.testing.assert_array_equal(samples[1], samples[-1][:, ::-1])
            room, _, mask = scene()
            for side, start, to in ((1, 900, 300), (-1, 300, 900)):
                early, late = (np.square(samples[side][round(a * sound.RATE):round(b * sound.RATE)]).sum(axis=0)
                               for a, b in ((0.0, 0.1), (0.17, 0.22)))
                self.assertGreater((early[1] / early[0]) ** side, 1.2)  # it starts on this side...
                self.assertLess((late[1] / late[0]) ** side, 0.9)  # ...and goes to the other one
                self.assertIsNone(wolverine.spell)
                for path in (None, np.float32([(start, 300), (to, 350)])):  # with the button, and with your fist
                    wolverine.detector.path = path
                    self.assertEqual(wolverine.spell or side, side)
                    self.assertLess(wolverine.effect(room, mask, side, None).ways[1][0] * side, -0.7)
            self.assertAlmostEqual(wolverine.falls, 0.27, delta=0.03)
            self.assertGreater(level[:3].max(), 0.2 * level.max())  # you hear the claws at once
            self.assertAlmostEqual(wolverine.seconds, wolverine.falls + Slashes.APART)
            t = np.arange(2 * sound.RATE) / sound.RATE  # your own one is loudest after 0.7 seconds
            tone = np.sin(2 * np.pi * 300 * t) * (0.2 + 0.7 * (np.abs(t - 0.7) < 0.05))
            with wave.open(str(Path(folder) / "wolverine.wav"), "wb") as file:
                file.setnchannels(1), file.setsampwidth(2), file.setframerate(sound.RATE)
                file.writeframes(np.round(20000 * tone).astype("<i2").tobytes())
            wolverine.sounds(Path(folder))
            self.assertAlmostEqual(wolverine.falls, 0.7, delta=0.08)

    def throw_card(self, seen=True, lower=False):
        """You hold up two fingers, and then you throw the card, or you only `lower` them. Your hand is too close to be
        recognised afterwards without `seen`."""
        motion, begun = throwing(0.2, **(dict(to=(0.70, 1.35), near=1.0) if lower else dict(near=2.0))), self.now
        for _ in range(round(1.5 * FPS)):
            t = self.now + 1 / FPS - begun
            hands = motion(t)
            self.frame = cv2.resize(arms(hands), (1280, 720))
            self.app.eyes.hands.side_effect = lambda frame: hands if t < 0.93 or seen and t > 1.07 else {}
            self.run_for(1 / FPS)
            if t < 0.85:
                self.card_seen = self.card_seen or np.abs(self.app.shown.astype(int) - self.frame).max() > 60

    def test_gambit_leaves_with_a_card(self):
        app = self.app
        for seen in (True, False):
            self.presses.clear()
            app.watcher.video_on = ["Discord"]
            for name, how, lower, state in (("wolverine", (0.1, False), False, "live"),
                                            ("gambit", (0.1, False), True, "live"),
                                            ("gambit", (0.1, False), False, "leaving")):
                app.pick(name)
                app.eyes.look_for_hands.assert_called_with(*how)
                self.card_seen = False
                self.throw_card(seen, lower)
                self.assertEqual((app.state, self.presses), (state, []))
                self.assertEqual(self.card_seen, name == "gambit")  # the others see it too
            self.assertIsInstance(app.effect, CardThrow)
            self.assertIs(app.effect.card, app.character.card.card)  # it isn't drawn again
            self.assertGreater(app.effect.at[0], 640)  # it starts where your hand is
            self.assertGreater(app.effect.charge, 0.2)
            self.run_for(6)
            self.assertEqual((app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))
            self.assertIsNone(app.character.card.at)  # and it's away for the next time

    def test_the_card_bursts_with_its_sound(self):
        from characters import CHARACTERS
        import app
        config = app.load_config(*[Path(__file__).parent / "config.toml"] * 2)
        room, frame, mask = scene()
        with tempfile.TemporaryDirectory() as folder:
            gambit = CHARACTERS["gambit"](config)
            samples = gambit.sounds(Path(folder))
            np.testing.assert_array_equal(samples[1], samples[-1][:, ::-1])
            first = np.square(samples[1][:round(0.1 * sound.RATE)]).sum(axis=0)
            self.assertGreater(first[1] / first[0], 1.2)  # it leaves your hand on this side
            self.assertAlmostEqual(gambit.hits, 0.6, delta=0.03)
            self.assertAlmostEqual(gambit.seconds, gambit.hits + CardThrow.FADES)
            for side in (1, -1):  # without a card in your hand, because you've clicked the button
                effect = gambit.effect(room, mask, side, None)
                self.assertGreater((effect.at[0] - 640) * side, 150)
                self.assertEqual(effect.hits, gambit.hits)
                self.assertIs(gambit.draw(frame, 0.0), frame)
            t = np.arange(2 * sound.RATE) / sound.RATE  # your own one is loudest after 1.1 seconds
            tone = np.sin(2 * np.pi * 300 * t) * (0.2 + 0.7 * (np.abs(t - 1.1) < 0.05))
            with wave.open(str(Path(folder) / "gambit.wav"), "wb") as file:
                file.setnchannels(1), file.setsampwidth(2), file.setframerate(sound.RATE)
                file.writeframes(np.round(20000 * tone).astype("<i2").tobytes())
            gambit.sounds(Path(folder))
            self.assertAlmostEqual(gambit.hits, 1.1, delta=0.08)

    def test_the_card_comes_from_the_side_where_you_throw_it(self):
        """Also if nobody sees your hand then."""
        from characters import CHARACTERS
        import app
        config = app.load_config(*[Path(__file__).parent / "config.toml"] * 2)
        gambit, (room, _, mask) = CHARACTERS["gambit"](config), scene()
        for start, side in ((0.30, -1), (0.70, 1)):
            for seen in (True, False):
                motion, thrown = throwing(0.2, start=(start, 0.45), to=(start - 0.08 * side, 0.55), near=2.3), None
                for i in range(45):
                    hands = motion(i / FPS)
                    frame = cv2.resize(arms(hands), (1280, 720))
                    thrown = gambit.look(i / FPS, hands if seen or i / FPS < 0.93 else {}, None, False, frame)
                    if thrown:
                        break
                self.assertEqual(thrown == "gone", not seen)
                self.assertEqual(gambit.spell, side)  # and that's the sound that's played
                self.assertEqual(gambit.effect(room, mask, -side, None).side, side)
                self.assertIsNone(gambit.spell)
                self.assertEqual(gambit.effect(room, mask, side, None).side, side)

    def open_your_hand(self, seconds=1.5, stays=0.8):
        """A fist is held up, opens in so many seconds, stays open for a while and is lowered."""
        motion, begun = opening(seconds, 0.8), self.now
        away = 0.8 + seconds + stays
        for _ in range(round((away + 0.8) * FPS)):
            t = self.now + 1 / FPS - begun
            hands = motion(t) if t < away else {"Right": fist(y=0.5 + 0.8 * ease(t, away, 0.4), curl=0)}
            hands = {name: hand for name, hand in hands.items() if hand[2] < 1.02}
            self.frame = cv2.resize(arms(hands), (1280, 720))
            self.app.eyes.hands.side_effect = lambda frame: hands
            self.run_for(1 / FPS)
            if self.app.state == "live":
                self.flower_seen = self.flower_seen or np.abs(self.app.shown.astype(int) - self.frame).max() > 60

    def test_groot_leaves_with_an_opening_hand(self):
        app = self.app
        for name, seconds, stays, flower, state in (("gambit", 1.5, 0.8, False, "live"),
                                                    ("groot", 0.15, 0.4, False, "live"),
                                                    ("groot", 1.5, -0.4, True, "live"),
                                                    ("groot", 1.5, 0.8, True, "leaving")):
            app.watcher.video_on = ["Discord"]
            app.pick(name)
            app.eyes.look_for_hands.assert_called_with(0.1, False)
            self.flower_seen = False
            self.open_your_hand(seconds, stays)
            self.assertEqual((app.state, self.presses), (state, []), (name, seconds))
            self.assertEqual(self.flower_seen, flower)  # the others see it too
        self.assertIsInstance(app.effect, Nest)
        self.assertGreater(app.effect.flower.grown, 0.9)  # it's still in your hand when the branches come
        self.assertGreater(app.effect.flower.at[0], 640)
        self.assertIsNot(app.character.flower, app.effect.flower)
        self.run_for(7)
        self.assertEqual((app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))
        self.assertEqual(app.character.flower.grown, 0)

    def test_the_nest_is_closed_when_its_sound_is_loudest(self):
        from characters import CHARACTERS
        import app
        config = app.load_config(*[Path(__file__).parent / "config.toml"] * 2)
        room, frame, mask = scene()
        with tempfile.TemporaryDirectory() as folder:
            groot = CHARACTERS["groot"](config)
            samples = groot.sounds(Path(folder))
            self.assertAlmostEqual(groot.closes, 2.0, delta=0.05)
            self.assertAlmostEqual(groot.seconds, groot.closes + Nest.GONE + Nest.FADES)
            self.assertLess(groot.rest, 0.6)
            level = sound.levels(samples[1])
            part = lambda first, last: level[int(first / sound.STEP):int(last / sound.STEP)].max() / level.max()
            self.assertGreater(part(0.0, 0.25), 0.02)  # you hear at once that something begins
            self.assertLess(part(0.0, 0.8), 0.5)
            self.assertGreater(part(1.2, 1.9), part(0.0, 0.8))
            self.assertLess(part(2.25, 2.4), 0.35)  # it's quiet in there
            self.assertGreater(part(2.5, 3.0), part(2.25, 2.4))  # and then it opens
            effect = groot.effect(room, mask, 1, None)  # without a flower, because you've clicked the button
            self.assertEqual((effect.closes, effect.flower), (groot.closes, None))
            self.assertIs(groot.draw(frame, 0.0), frame)
            t = np.arange(3 * sound.RATE) / sound.RATE  # your own one is loudest after 1.5 seconds
            tone = np.sin(2 * np.pi * 300 * t) * (0.2 + 0.7 * (np.abs(t - 1.5) < 0.05))
            with wave.open(str(Path(folder) / "groot.wav"), "wb") as file:
                file.setnchannels(1), file.setsampwidth(2), file.setframerate(sound.RATE)
                file.writeframes(np.round(20000 * tone).astype("<i2").tobytes())
            groot.sounds(Path(folder))
            self.assertAlmostEqual(groot.closes, 1.5, delta=0.08)

    def move_to(self, there):
        """How far you've come in: 0 is outside of the picture, and 1 is in your chair."""
        room, frame, mask = scene()
        move = np.float32([[1, 0, 1240 * (1 - there)], [0, 1, 0]])
        self.mask = cv2.warpAffine(mask, move, (1280, 720))
        self.frame = cv2.blendLinear(cv2.warpAffine(frame, move, (1280, 720)), room, self.mask, 1 - self.mask)

    def film_yourself(self):
        self.app.film_entrance(self.now)
        self.run_for(1)
        self.assertIn("Step out", self.app.status(self.now))
        self.move_to(0)
        self.run_for(1.5)
        self.assertIn("come in", self.app.status(self.now))
        for there in np.linspace(0.1, 1, 30):
            self.move_to(there)
            self.run_for(0.05)
        self.assertIn("Filming", self.app.status(self.now))
        self.assertEqual(self.app.state, "live")
        self.run_for(2.2)
        self.assertIsNone(self.app.filming)

    def twist(self, begins=-45, far=90):
        """From now on: hold up a hand, then twist it."""
        since = self.now
        self.app.eyes.hands.side_effect = lambda frame: knob(begins + far * ease(self.now, since + 0.6, 0.4))

    def test_doctor_strange_turns_back_time(self):
        app = self.app
        app.choose("strange")
        self.assertIsNone(app.character.film)
        self.film_yourself()
        self.assertEqual(self.beeps.MessageBeep.call_count, 2)  # when you can come in, and when it's done
        self.assertIn("Got it", app.status(self.now))
        self.frame = np.roll(self.frame, 40, axis=1)  # somewhere else? The film is only a moment old
        self.run_for(1)
        self.assertIn("Got it", app.status(self.now))
        self.assertTrue(app.character.film.checked)
        self.move_to(1)
        self.assertTrue(app.film_file.exists())
        film = app.character.film
        self.assertTrue(2 < film.long < 3.5)
        app.message_until = 0
        self.run_for(11)
        self.assertEqual(app.state, "idle")  # the webcam is off again

        app.watcher.video_on = ["Discord"]
        self.run_for(1.5)
        self.assertEqual(app.state, "live")
        self.assertNotIn("changed", app.status(self.now))
        self.twist()
        pictures = []
        while app.state == "live":
            pictures.append(self.run_for(1 / FPS))
            self.assertLess(len(pictures), 40)
        self.assertEqual((app.character.spell, app.effect.film), ("time", film))
        self.assertIs(pictures[3], self.frame)
        changed = [np.abs(one[100:600, 700:].astype(int) - self.frame[100:600, 700:]).mean() for one in pictures]
        self.assertGreater(changed[-1], 8)  # the glyph can be seen before it counts...
        self.assertGreater(changed[-1], changed[-4] + 2)  # ...and gets brighter
        leaving = self.run_for(1 / FPS)
        self.assertLess(np.abs(leaving.astype(int) - pictures[-1]).mean(), 6)  # it doesn't jump then
        self.assertEqual(app.status(self.now), "You were never here")
        self.run_for(8)
        self.assertEqual((self.presses, app.state), ([("ctrl+shift+alt+l", "gone")], "idle"))
        room = scene()[0].astype(int)
        self.assertLess(np.abs(app.character.film.picture(0) - room).mean(), 3)

    def test_filming_yourself_again_and_stopping_it(self):
        app = self.app
        app.choose("strange")
        self.film_yourself()
        first = app.film_file.read_bytes()
        app.try_effect(self.now)
        self.run_for(0.5)
        app.stop(self.now)
        app.film_entrance(self.now)
        self.run_for(1)
        app.stop(self.now)  # you've changed your mind
        self.assertEqual((app.status(self.now), app.filming, app.state), ("Stopped", None, "live"))
        self.assertEqual(app.film_file.read_bytes(), first)
        self.assertGreater(app.character.film.picture(2).mean(), 0)
        self.film_yourself()
        self.assertNotEqual(app.film_file.read_bytes(), first)
        app.film_entrance(self.now)
        self.run_for(1)
        app.window = mock.Mock()
        app.hide()
        self.run_for(1)
        self.assertEqual((app.filming, app.state), (None, "idle"))
        for name, problem in (("save", OSError("The disk is full")),):
            with mock.patch.object(__import__("entrance"), name, side_effect=problem):
                self.film_yourself()
            self.assertIn("Couldn't save", app.status(self.now))
            self.assertIsNotNone(app.character.film)  # the old one

    def test_another_character_ends_the_filming(self):
        app = self.app
        app.choose("strange")
        app.film_entrance(self.now)
        self.assertIn("Starting", app.status(self.now))
        self.run_for(1)
        app.pick("thor")
        self.run_for(1)
        self.assertEqual((app.filming, app.state, self.beeps.MessageBeep.call_count), (None, "idle", 0))
        self.assertFalse(app.film_file.exists())

    def test_without_a_film_time_cannot_turn_back(self):
        app = self.app
        app.choose("strange")
        app.watcher.video_on = ["Discord"]
        self.run_for(1)
        self.twist()
        shown = [self.run_for(1 / FPS) for _ in range(45)]
        self.assertTrue(all(one is self.frame for one in shown))
        self.assertIn("record yourself coming in first", app.status(self.now))
        self.assertEqual((app.state, self.presses), ("live", []))

    def test_the_two_spells_do_not_disturb_each_other(self):
        app = self.app
        app.choose("strange")
        self.film_yourself()
        app.watcher.video_on = ["Discord"]
        def turning(t):
            return knob(-45 + 90 * ease(t, 0.6, 0.4))
        for hands, spell in (
                (casting, "portal"), (lambda t: casting(t, speed=-1.2, left=True), "portal"), (turning, "time"),
                (lambda t: turning(t) if t < 0.95 else casting(t), "time"),
                (lambda t: knob(20) if t < 0.6 else casting(t), "portal"),  # he opened his hand first
                (lambda t: {**turning(t), **two_up(x=0.25, left=True)}, "time"),
                (lambda t: two_up(), None), (lambda t: {"Right": casting(t)["Right"]}, None),  # only half of it
                (lambda t: two_up(30, tilt=-30 + 80 * ease(t, 0.8, 0.4)), None)):
            app.eyes.hands.side_effect = lambda frame: {}
            self.run_for(1)
            since = self.now
            app.eyes.hands.side_effect = lambda frame: hands(self.now - since)
            for _ in range(60):
                self.run_for(1 / FPS)
                if app.state != "live":
                    break
            self.assertEqual(app.character.spell if app.state == "leaving" else None, spell, hands(1.0))
            app.stop(self.now)
            self.assertEqual((app.state, self.presses), ("live", []))

    def test_trying_doctor_strange_shows_one_spell_after_the_other(self):
        app = self.app
        app.choose("strange")
        for film, spells in ((False, ("portal", "portal")), (True, ("time", "portal", "time"))):
            if film:
                self.film_yourself()
            for spell in spells:
                app.try_effect(self.now)
                self.run_for(0.8)
                self.assertEqual((app.state, app.character.spell), ("leaving", spell))
                self.assertEqual(type(app.effect), Portal if spell == "portal" else Rewind)
                self.run_for(app.effect.seconds + app.effect.rest + 1.5)
                self.assertEqual((app.state, self.presses), ("live", []))

    def choose_picture(self, answer, meanwhile=lambda: None):
        """What happens if you choose this file in Windows' dialog, and do something while it's open."""
        app, opened, done = self.app, threading.Event(), threading.Event()
        app.window = mock.Mock(handle=7)

        def ask(window, title, kinds):
            self.assertEqual(window, 7)
            opened.set()
            done.wait(20)
            return answer
        with mock.patch.object(winbits, "ask_for_file", side_effect=ask) as dialog:
            app.choose_place()
            self.assertTrue(opened.wait(20))
            meanwhile()
            self.assertFalse(app.asked)
            done.set()
            ends = time.perf_counter() + 20
            while not app.asked and time.perf_counter() < ends:
                time.sleep(0.01)
        app.asked.popleft()()
        self.assertEqual((dialog.call_count, app.choosing), (1, False))

    def test_your_own_picture_is_always_behind_the_portal(self):
        app = self.app
        app.choose("strange")
        app.practice_until = float("inf")
        self.run_for(1)
        folder = app.place_file.parent
        for i in range(2):
            cv2.imwrite(str(folder / f"{i}.png"), card(1600, 1200)[:, ::1 - 2 * i])

        def meanwhile():  # others still see you, and you can't choose or remove one now
            self.assertIs(self.run_for(1), self.frame)
            app.choose_place()
            app.forget_place()
        self.choose_picture(str(folder / "0.png"), meanwhile)
        self.assertIn("always leads there", app.status(self.now))
        app.message_until = 0

        def leads_to(app, picture):
            """Try it twice, and see where."""
            for _ in range(2):
                app.try_effect(self.now)
                self.run_for(0.5)
                self.assertIsInstance(app.effect, Portal)
                own = app.effect._fitted(picture) if picture is not None else None
                self.assertEqual(app.effect.any, picture is not None)
                if own is not None:
                    self.assertLess(np.abs(app.effect.place / app.effect.place.max() - own / 255.0).mean(), 0.03)
                app.stop(self.now)
        first = cv2.resize(card(1600, 1200), (1280, 960), interpolation=cv2.INTER_AREA)
        leads_to(app, first)
        app.message_until = 0
        for other in (None, str(folder / "missing.png")):  # you've changed your mind, or it isn't there
            with self.assertLogs("mseeyou") if other else contextlib.nullcontext():
                self.choose_picture(other)
            self.assertEqual("Try it again" in app.status(self.now), other is not None)
            leads_to(app, first)
            app.message_until = 0
        self.choose_picture(str(folder / "1.png"))
        leads_to(app, first[:, ::-1])

        again = type(app)(app.config, self.args, None)  # after a restart
        self.assertLess(np.abs(again.characters["strange"].own.astype(int) - first[:, ::-1]).mean(), 3)
        app.forget_place()
        self.assertIn("somewhere else each time", app.status(self.now))
        self.assertFalse(app.place_file.exists())
        leads_to(app, None)
        self.assertIsNone(type(app)(app.config, self.args, None).characters["strange"].own)
        self.assertEqual(self.presses, [])

    def test_after_choosing_a_picture_you_see_the_portal_first(self):
        app = self.app
        app.choose("strange")
        self.film_yourself()
        cv2.imwrite(str(app.place_file.with_name("a.png")), card(320, 240))
        for spells in (("time", "portal"), ("portal", "time"), ("portal", "time", "portal")):
            for spell in spells:
                app.try_effect(self.now)
                self.run_for(0.8)
                self.assertEqual((app.state, app.character.spell), ("leaving", spell))
                app.stop(self.now)
                self.run_for(0.2)
            self.choose_picture(str(app.place_file.with_name("a.png")))

    def test_a_film_leaves_your_background_alone(self):
        app = self.app
        app.choose("strange")
        self.film_yourself()
        self.assertIn("Got it", app.status(self.now))
        self.assertFalse(app.room.saved or app.room_file.exists())  # you haven't saved one
        for before in (scene()[0], np.roll(scene()[0], 40, axis=1)):  # it would fit, or it wouldn't
            app.room.set([before])
            app.room.save(app.room_file)
            saved = app.room.picture.copy(), app.room_file.read_bytes()
            self.film_yourself()
            np.testing.assert_array_equal(app.room.picture, saved[0])
            self.assertEqual(app.room_file.read_bytes(), saved[1])

    def test_it_says_so_when_the_camera_has_been_moved(self):
        app = self.app
        app.choose("thanos")
        rng = np.random.default_rng(4)
        for moved, light, words in ((0, 1, "Practice"), (0, 0.4, "Practice"), (40, 1, "Save the background again")):
            app.room.set([scene()[0]])
            app.room_checked = False
            still = np.roll(scene()[1], moved, axis=1) * light
            app.message_until, app.practice_until = 0, float("inf")
            for _ in range(35):  # it's noisy, above all in the dark
                self.frame = np.clip(still + rng.normal(0, 3 / light, still.shape), 0, 255).astype(np.uint8)
                self.run_for(1 / FPS)
            self.assertTrue(app.room_checked)
            self.assertIn(words, app.status(self.now), (moved, light))

    def test_the_film_no_longer_fits_when_the_camera_has_moved(self):
        app = self.app
        app.choose("strange")
        app.room.set([scene()[0]])
        self.film_yourself()
        app.load_film()  # as after a restart
        self.assertFalse(app.character.film.checked)
        for moved, words in ((0, "Practice"), (40, "Record yourself coming in again")):
            app.character.film.checked = False
            self.frame = np.roll(scene()[1], moved, axis=1)
            app.message_until = 0
            app.practice_until = float("inf")
            self.run_for(1.5)
            self.assertIn(words, app.status(self.now))

    def test_doctor_strange_leaves_with_a_circle(self):
        eyes, starts = self.app.eyes, [None]
        eyes.hands.side_effect = lambda frame: casting(self.now - starts[0], start=0, speed=-1.0, first=1.0)
        self.app.watcher.video_on = ["Discord"]
        for name, state, sure in (("cyclops", "live", 0.5), ("vision", "live", 0.1), ("strange", "leaving", 0.1)):
            self.app.pick(name)
            eyes.look_for_hands.assert_called_with(sure, False)
            starts[0] = self.now
            self.run_for(0.9)
            self.assertEqual((self.app.state, self.presses), ("live", []))
            self.run_for(0.5)
            self.assertEqual((self.app.state, self.presses), (state, []))
        effect = self.app.effect
        self.assertIsInstance(effect, Portal)
        np.testing.assert_allclose(effect.small, (280, 260, 130), atol=8)  # it opens where you drew it
        self.assertEqual((effect.turn, effect.side), (-1, -1))
        self.assertIsNone(self.app.character.ring.circle)  # it's only for this time
        self.run_for(6)
        self.assertEqual((self.app.state, self.presses), ("idle", [("ctrl+shift+alt+l", "gone")]))

    def test_time_goes_back_with_the_ticks_of_its_sound(self):
        from characters import DoctorStrange
        clicks = np.zeros((3 * sound.RATE, 2), np.float32)
        rng = np.random.default_rng(1)
        when = [0.1, 0.35, 0.8, 1.5, 2.6]
        for at in when:
            start = int(at * sound.RATE)
            clicks[start:start + 900] += (rng.normal(0, 0.2, 900) * np.exp(-np.arange(900) / 200))[:, None]
        np.testing.assert_allclose(sound.ticks(clicks), when, atol=0.01)
        hum = 0.2 * np.sin(np.arange(3 * sound.RATE) / 40)[:, None] * np.ones((1, 2), np.float32)
        for samples, ticks in ((None, None), (clicks, when), (hum, DoctorStrange.TICKS),
                               (clicks[:sound.RATE], DoctorStrange.TICKS)):  # the last one is over too soon
            hero = DoctorStrange({})
            with mock.patch.object(sound, "yours", lambda _, name: samples if name == "rewind" else None):
                clock = hero.sounds(Path("nowhere"))["time"]
            if ticks is None:  # the one that's built in
                gaps = np.diff(hero.ticks)
                self.assertGreater(len(gaps), 10)
                self.assertTrue((gaps[1:] > gaps[:-1]).all())  # slower and slower
                self.assertTrue(5 < hero.ticks[-1] < 5.5)
                sharp = np.abs(np.diff(clock, axis=0)).max(axis=1)
                for at in np.int32(hero.ticks * sound.RATE):  # something sharp can be heard at each of them
                    before = sharp[max(0, at - 2400):max(0, at - 600)].max(initial=0)
                    self.assertGreater(sharp[at:at + 1500].max(), 1.6 * before, at)
                self.assertGreater(np.abs(clock).max(), 0.5)
            else:
                np.testing.assert_allclose(hero.ticks, ticks, atol=0.01)
            hero.spell = "time"
            self.assertAlmostEqual(hero.seconds, hero.ticks[-1] + Rewind.FADES)
            self.assertGreaterEqual(hero.seconds + hero.rest + 0.01, len(clock) / sound.RATE)

    def test_the_ring_closes_when_its_sound_is_loudest(self):
        from characters import DoctorStrange
        part, hero_shuts = lambda s, level: np.full((int(s * sound.RATE), 2), level, np.float32), DoctorStrange.SHUTS
        for parts, shuts in (((part(.3, .6), part(2, .1), part(.5, .6)), 2.3), ((part(4, .1), part(.5, .6)), 4.0),
                             ((part(4, .5),), 1.8), ((part(5.4, .1), part(.5, .6)), 5.0),  # and if it fades away:
                             ((part(.5, .6), part(2, .01)), 2.5), ((part(1, .6), part(5, .01)), hero_shuts),
                             ((part(.2, .5),), 1.8)):
            hero = DoctorStrange({})
            with mock.patch.object(sound, "yours", lambda *_: np.concatenate(parts)):
                samples = hero.sounds(Path("nowhere"))[1]
            self.assertAlmostEqual(hero.shuts, shuts, delta=0.06)
            self.assertAlmostEqual(hero.seconds, hero.shuts + Portal.FALL)
            self.assertLessEqual(len(samples) / sound.RATE, hero.seconds + 1.01)
        hero = DoctorStrange({})
        both = hero.sounds(Path("nowhere"))
        self.assertAlmostEqual(hero.shuts, hero.SHUTS, delta=0.06)
        np.testing.assert_array_equal(both[1], both[-1][:, ::-1])
        effect = hero.effect(np.zeros((720, 1280, 3), np.uint8), np.zeros((720, 1280), np.float32), 1, None)
        self.assertAlmostEqual(effect.seconds, hero.seconds)
        self.assertGreater(sound.levels(both[1])[2:int(hero.shuts / sound.STEP)].min(), 0.004)  # it can be heard all the time

    def test_you_stretch_to_the_side_of_the_hand_that_moves(self):
        eyes, shown = self.app.eyes, [{}]
        eyes.hands.side_effect = lambda frame: shown[0]
        self.app.pick("fantastic")
        palm = np.linalg.norm(np.subtract(*pulling(0)["Left"][3][[0, 9]])) / 1280
        for way in (1, -1):
            for holds in (0.5, 0.5 - 0.3 * way):  # in front of you, and all of it beside you
                self.app.watcher.video_on = ["Discord"]
                for distance in (0, 0.3, 1.4, 3.2):
                    shown[0] = pulling(distance, at=(holds + way * distance * palm / 2, 0.5)) if distance else {}
                    self.run_for(0.4)
                self.assertEqual(self.app.state, "leaving")
                self.assertEqual(self.app.effect.side, way, holds)
                self.assertAlmostEqual(self.app.effect.hands[1][0] / 1280, holds, delta=0.1)
                shown[0] = {}
                self.run_for(6)

    def test_windows_may_only_slow_it_down_while_the_webcam_is_off(self):
        with mock.patch.object(winbits, "full_speed") as full_speed:
            self.run_for(0.5)
            full_speed.assert_not_called()
            self.app.watcher.video_on = ["Discord"]
            self.run_for(0.5)
            self.assertEqual(full_speed.call_args_list, [mock.call(True)])
            self.app.watcher.video_on = []
            self.run_for(0.5)
            self.assertEqual(full_speed.call_args_list, [mock.call(True), mock.call(False)])

    def test_the_other_two_follow_their_sounds(self):
        from characters import InvisibleWoman, MrFantastic
        part = lambda s, level: np.full((int(s * sound.RATE), 2), level, np.float32)

        def moments(kind, *parts):
            character = kind({})
            with mock.patch.object(sound, "yours", lambda *_: np.concatenate(parts) if parts else None):
                samples = character.sounds(Path("nowhere"))[1]
            self.assertLessEqual(len(samples) / sound.RATE, character.seconds + 1.61)
            self.assertLessEqual(np.abs(samples).max(), 0.81)
            return character, sound.levels(samples)
        for parts, lets_go in (((part(.8, .1), part(.5, .6)), 0.8), ((part(.3, .6), part(1, .1)), 0.5),
                               ((part(3, .1), part(1, .6)), 1.5), ((), 0.6)):
            rubber, level = moments(MrFantastic, *parts)
            self.assertAlmostEqual(rubber.snaps, lets_go, delta=0.06)
            self.assertAlmostEqual(rubber.seconds, rubber.snaps + Stretch.SNAP)
            self.assertGreater(rubber.snaps - rubber.starts, 0.4)  # long enough to see it
            if lets_go < 1.5:
                self.assertAlmostEqual(np.argmax(level) * sound.STEP, rubber.snaps, delta=0.06)
        for parts, starts, clears in (((part(2, .5),), .05, 2.05), ((part(.3, .03), part(.4, .5)), .3, 1.25),
                                      ((part(5, .5),), .05, 2.55)):
            woman, _ = moments(InvisibleWoman, *parts)
            self.assertAlmostEqual(woman.starts, starts, delta=0.06)
            self.assertAlmostEqual(woman.clears, clears, delta=0.06)

    def test_the_rock_breaks_when_its_sound_is_loudest(self):
        from characters import TheThing
        part = lambda s, level: np.full((int(s * sound.RATE), 2), level, np.float32)
        for parts, breaks in (((part(.3, .6), part(.8, .1), part(.5, .6)), 1.1), ((part(.5, .6), part(1, .01)), 0.9),
                              ((part(4, .5),), 0.6), ((part(3, .1), part(.5, .6)), 2.0), ((part(.2, .5),), 0.9)):
            thing = TheThing({})
            with mock.patch.object(sound, "yours", lambda *_: np.concatenate(parts)):
                samples = thing.sounds(Path("nowhere"))[1]
            self.assertAlmostEqual(thing.breaks, breaks, delta=0.06)
            self.assertAlmostEqual(thing.seconds, thing.breaks + Rocks.FALL)
            self.assertLessEqual(len(samples) / sound.RATE, thing.seconds + 1.01)
        thing = TheThing({})
        thing.sounds(Path("nowhere"))
        self.assertGreater(thing.breaks - thing.starts, Rocks.SPREAD + 0.2)  # long enough to see him

    def test_the_hulk_roars_and_the_glass_falls_with_its_own_sound(self):
        from characters import Hulk
        part = lambda s, level: np.full((int(s * sound.RATE), 2), level, np.float32)
        mine = {"hulk": part(2, 0.3)}
        for parts, breaks in (((part(.1, .6), part(.5, .1), part(.5, .6)), 0.6), ((part(.3, .6), part(2, .01)), 0.45),
                              ((part(4, .5),), 0.3), ((part(2, .1), part(.5, .6)), 1.0), ((part(.1, .5),), 0.45)):
            hero, mine["smash"] = Hulk({}), np.concatenate(parts)
            with mock.patch.object(sound, "yours", lambda folder, name: mine[name]):
                sounds = hero.sounds(Path("nowhere"))
            self.assertAlmostEqual(hero.breaks, breaks, delta=0.06)
            self.assertAlmostEqual(hero.seconds, hero.breaks + Smash.FALL)
            self.assertLessEqual(len(sounds["then"]) / sound.RATE, hero.seconds + 1.01)
            self.assertEqual(len(sounds[1]), len(mine["hulk"]))
        hero = Hulk({})
        sounds = hero.sounds(Path("nowhere"))  # the built-in ones
        self.assertAlmostEqual(hero.breaks, 0.45, delta=0.04)
        smash, roar = sound.levels(sounds["then"]), sound.levels(sounds[1])
        self.assertGreater(smash[0], 0.5 * smash.max())  # you hear the slam at once...
        self.assertGreater(smash[:int(0.3 / sound.STEP)].min(), 0.02)  # ...and the cracks after it
        self.assertGreater(roar[0], 0.2 * roar.max())  # your shirt
        self.assertGreater(len(sounds[1]) / sound.RATE, 1.5)

    def test_two_heroes_wait_until_their_sounds_are_loudest(self):
        from characters import BlackPanther, CaptainAmerica
        part = lambda s, level: np.full((int(s * sound.RATE), 2), level, np.float32)
        for kind, moment, ends, usual in ((BlackPanther, "bursts", Shockwave.ENDS, 1.4),
                                          (CaptainAmerica, "hits", Throw.ENDS, 1.5)):
            for parts, when in (((part(.3, .6), part(1, .1), part(.5, .6)), 1.3),
                                ((part(.5, .6), part(1, .01)), usual), ((part(4, .5),), 0.8),
                                ((part(4, .1), part(.5, .6)), 2.5), ((part(.2, .5),), usual)):
                hero = kind({})
                with mock.patch.object(sound, "yours", lambda *_: np.concatenate(parts)):
                    samples = hero.sounds(Path("nowhere"))[1]
                self.assertAlmostEqual(getattr(hero, moment), when, delta=0.06)
                self.assertAlmostEqual(hero.seconds, getattr(hero, moment) + ends)
                self.assertLessEqual(len(samples) / sound.RATE, hero.seconds + 1.01)
            hero = kind({})
            both = hero.sounds(Path("nowhere"))  # the built-in one: something happens for a while before that
            self.assertAlmostEqual(getattr(hero, moment), usual, delta=0.06)
        np.testing.assert_array_equal(both[1], both[-1][:, ::-1])  # the shield comes from the other side
        loud = sound.levels(both[1]) > 0.1 * sound.levels(both[1]).max()
        starts = sound.STEP * (1 + np.nonzero(loud[1:] & ~loud[:-1])[0])
        self.assertEqual(len(starts), 2)  # one swish behind you, and one at the camera that ends with the clang
        self.assertAlmostEqual(starts[0], 0.34 * 1.5 - 0.05, delta=0.06)
        self.assertAlmostEqual(starts[1], 1.3, delta=0.15)

    def test_the_web_is_shot_when_its_sound_gets_loud(self):
        from characters import SpiderMan
        part = lambda s, level: np.full((int(s * sound.RATE), 2), level, np.float32)
        for parts, shoots in (((part(.5, .6),), 0.2), ((part(.1, .02), part(.5, .6)), 0.2),
                              ((part(.6, .1), part(.5, .6)), 0.6), ((part(3, .1), part(.5, .6)), 1.5)):
            hero = SpiderMan({})
            with mock.patch.object(sound, "yours", lambda *_: np.concatenate(parts)):
                samples = hero.sounds(Path("nowhere"))[1]
            self.assertAlmostEqual(hero.shoots, shoots, delta=0.06)
            self.assertAlmostEqual(hero.seconds, hero.shoots + Web.ENDS)
            self.assertLessEqual(len(samples) / sound.RATE, hero.seconds + 1.01)
            if shoots < 1:  # it can be heard at that moment and not before
                level = sound.levels(samples)
                self.assertAlmostEqual(np.argmax(level > 0.5 * level.max()) * sound.STEP, hero.shoots, delta=0.06)
        hero = SpiderMan({})
        hero.sounds(Path("nowhere"))
        self.assertAlmostEqual(hero.shoots, 0.2, delta=0.06)

    def test_the_flames_follow_their_sound(self):
        from characters import HumanTorch
        part = lambda s, level: np.full((int(s * sound.RATE), 2), level, np.float32)
        for parts, starts, ends in (((part(2.5, .5),), 0.05, 2.55), ((part(.3, .03), part(.5, .5)), .3, 2.0),
                                    ((part(6, .5),), .05, 3.05)):
            torch = HumanTorch({})
            with mock.patch.object(sound, "yours", lambda *_: np.concatenate(parts)):
                samples = torch.sounds(Path("nowhere"))[1]
            self.assertAlmostEqual(torch.starts, starts, delta=0.06)
            self.assertAlmostEqual(torch.seconds, ends, delta=0.06)
            self.assertLessEqual(len(samples) / sound.RATE, torch.seconds + 1.61)

    def test_the_shrinking_follows_its_sound(self):
        from characters import AntMan
        part = lambda s, level: np.full((int(s * sound.RATE), 2), level, np.float32)
        for parts, starts, ends in (((part(2, .5),), 0.05, 0.65), ((part(.3, .03), part(.5, .5), part(3, .03)), .3, .8),
                                    ((part(.2, .5),), .05, .45)):
            ant = AntMan({})
            with mock.patch.object(sound, "yours", lambda *_: np.concatenate(parts)):
                samples = ant.sounds(Path("nowhere"))[1]
            self.assertAlmostEqual(ant.starts, starts, delta=0.06)
            self.assertAlmostEqual(ant.seconds, ends, delta=0.06)
            self.assertLessEqual(len(samples) / sound.RATE, ant.seconds + 1.61)

    def test_the_beams_follow_their_sound(self):
        from characters import Cyclops, Vision
        rate, quiet = sound.RATE, lambda s: np.full((int(s * sound.RATE), 2), 0.03, np.float32)
        loud = lambda s: np.full((int(s * rate), 2), 0.5, np.float32)
        for parts, starts, lasts in (((loud(2), quiet(2)), 0, 2), ((quiet(1), loud(2), quiet(2)), 1, 2),
                                     ((loud(6),), 0, 3), ((loud(0.2),), 0, 1.2)):
            for hero, lights in ((Cyclops({}), 0.4), (Vision({}), 0.7)):  # his eyes or his stone light up first
                with mock.patch.object(sound, "yours", lambda *_: np.concatenate(parts)):
                    samples = hero.sounds(Path("nowhere"))[1]
                fires = max(starts, lights)
                self.assertAlmostEqual(hero.fires, fires, delta=0.06)
                self.assertAlmostEqual(hero.ends, fires + lasts, delta=0.06)
                first = np.argmax(sound.levels(samples) > 0.1) * sound.STEP
                self.assertAlmostEqual(first, fires, delta=0.06)
                if len(np.concatenate(parts)) > 2 * rate:  # it was cut, but without a click
                    self.assertLess(abs(samples[-1]).max(), 0.01)
        hero = Vision({})
        hero.sounds(Path("nowhere"))
        self.assertAlmostEqual(hero.fires, 0.72, delta=0.05)
        self.assertAlmostEqual(hero.ends, 2.55, delta=0.1)

    def test_a_flip_does_nothing_for_thanos(self):
        self.app.watcher.video_on, self.flipping = ["Discord"], True
        self.run_for(1)
        self.snap()
        self.run_for(4)
        self.assertEqual((self.app.state, self.presses), ("live", []))

    def test_the_choice_of_character_is_remembered(self):
        import app
        self.app.all_sounds = {name: {1: name} for name in self.app.characters}
        self.app.pick("loki")
        self.assertEqual(self.app.sounds, {1: "loki"})
        self.assertEqual(app.MSeeYou(self.app.config, self.args, None).character.name, "Loki")
        for name, title in (("threadline", "Threadline"), ("thanos", "Thanos")):
            self.app.pick(name)
            self.assertEqual(app.MSeeYou(self.app.config, self.args, None).character.name, title)
        self.app.choice_file.write_text("somebody else")
        self.assertEqual(app.MSeeYou(self.app.config, self.args, None).character.name, "Thanos")

    def test_settings_from_an_older_version_still_work(self):
        import app
        standard = Path(__file__).parent / "config.toml"
        with tempfile.TemporaryDirectory() as folder:
            old = Path(folder) / "config.toml"
            old.write_text("sound_volume = 0.3\npause_seconds = 1.2\n", encoding="utf-8")
            config = app.load_config(standard, old)
        self.assertEqual((config["sound_volume"], config["illusion_seconds"]), (0.3, 1.7))

    def test_the_bifrost_follows_its_sound(self):
        from characters import Thor
        for quiet, loud, fading in ((0.45, 2.9, 1.5), (0, 2.4, 0.6), (0.3, 1.5, 0.2), (0, 6, 0)):
            volume = np.concatenate([np.full(round(20 * quiet), 0.1), np.full(round(20 * loud), 0.5),
                                     np.linspace(0.3, 0, round(20 * fading))])
            length = quiet + loud + fading
            pause, seconds, rest = Thor.fit(volume, length)
            self.assertAlmostEqual(pause + Bifrost.SLAM * seconds, quiet, delta=0.55 if not quiet else 0.03)
            leaves = pause + seconds - Bifrost.LEAVE
            self.assertAlmostEqual(leaves, quiet + loud, delta=0.55 if not quiet else 0.03)
            self.assertAlmostEqual(pause + seconds + rest, max(length, pause + seconds))  # all of it

    def test_the_web_is_shot_when_its_sound_is_loudest(self):
        from characters import Threadline
        part = lambda s, level: np.full((int(s * sound.RATE), 2), level, np.float32)
        for parts, shoots in (((part(.3, .6), part(1.2, .1), part(.5, .6)), 1.5), ((part(.5, .6), part(1, .01)), 1.6),
                              ((part(4, .5),), 1.2), ((part(4, .1), part(.5, .6)), 2.6), ((part(.2, .5),), 1.6)):
            hero = Threadline({})
            with mock.patch.object(sound, "yours", lambda *_: np.concatenate(parts)):
                samples = hero.sounds(Path("nowhere"))[1]
            self.assertAlmostEqual(hero.shoots, shoots, delta=0.06)
            self.assertAlmostEqual(hero.seconds, hero.shoots + WovenSuit.ENDS)
            self.assertLessEqual(len(samples) / sound.RATE, hero.seconds + 1.01)
        hero = Threadline({})
        hero.sounds(Path("nowhere"))
        self.assertAlmostEqual(hero.shoots, 1.6, delta=0.06)  # its own sound leaves time for the suit

    def test_the_smoke_bursts_when_its_sound_is_loudest(self):
        from characters import Emberstep
        part = lambda s, level: np.full((int(s * sound.RATE), 2), level, np.float32)
        for parts, starts in (((part(1, .5),), 0.05), ((part(.3, .05), part(.5, .6)), 0.35),
                              ((part(2, .05), part(.5, .6)), 0.05), ((part(.45, .05), part(1, .6)), 0.45)):
            hero = Emberstep({})
            with mock.patch.object(sound, "yours", lambda *_: np.concatenate(parts)):
                samples = hero.sounds(Path("nowhere"))[1]
            self.assertAlmostEqual(hero.starts, starts, delta=0.06)
            self.assertAlmostEqual(hero.seconds, hero.starts + hero.LASTS)
            self.assertLessEqual(len(samples) / sound.RATE, hero.seconds + 1.01)

    def test_the_ring_bursts_when_its_sound_is_loudest(self):
        from characters import Quartzguard
        part = lambda s, level: np.full((int(s * sound.RATE), 2), level, np.float32)
        for parts, bursts in (((part(.3, .6), part(1.1, .1), part(.5, .6)), 1.4), ((part(.5, .6), part(1, .01)), 1.5),
                              ((part(4, .5),), 1.1), ((part(4, .1), part(.5, .6)), 2.5)):
            hero = Quartzguard({})
            with mock.patch.object(sound, "yours", lambda *_: np.concatenate(parts)):
                samples = hero.sounds(Path("nowhere"))[1]
            self.assertAlmostEqual(hero.bursts, bursts, delta=0.06)
            self.assertAlmostEqual(hero.seconds, hero.bursts + CrystalSuit.ENDS)
            self.assertLessEqual(len(samples) / sound.RATE, hero.seconds + 1.01)
        hero = Quartzguard({})
        hero.sounds(Path("nowhere"))
        self.assertAlmostEqual(hero.bursts, 1.5, delta=0.06)  # its own sound leaves time for the crystal

    def test_every_character_has_working_sounds(self):
        from characters import CHARACTERS, SECRET
        import app
        config = app.load_config(*[Path(__file__).parent / "config.toml"] * 2)
        with tempfile.TemporaryDirectory() as folder:
            for kind in (*CHARACTERS.values(), *SECRET.values()):
                for samples in kind(config).sounds(Path(folder)).values():
                    self.assertEqual(samples.shape[1], 2)
                    self.assertTrue(0.3 < np.abs(samples).max() <= 0.81)

    def test_snap_with_video_off_does_nothing(self):
        self.snap()
        self.assertIsNone(self.run_for(6))
        self.assertEqual((self.app.state, self.presses), ("idle", []))

    def test_turning_video_off_midway_cancels_leaving(self):
        self.app.watcher.video_on = ["Discord"]
        self.run_for(1)
        self.snap()
        self.run_for(1.5)
        self.app.watcher.video_on = []
        self.run_for(6)
        self.assertEqual((self.app.state, self.presses), ("idle", []))

    def test_tries_again_if_discord_misses_the_keys(self):
        self.leaves, self.app.watcher.video_on = 2, ["Discord"]
        self.run_for(1)
        self.snap()
        self.run_for(10)
        self.assertEqual((self.app.state, len(self.presses)), ("idle", 2))

    def test_stays_gone_if_the_call_goes_on(self):
        for call, help_ in ("Discord", "Discord's Disconnect keybind"), ("Zoom", "Leave it in Zoom"):
            self.leaves, self.app.watcher.video_on, self.presses, self.app.voice = 99, [call], [], None
            self.run_for(1)
            self.snap()
            picture = self.run_for(14)
            self.assertEqual((self.app.state, len(self.presses)), ("gone", 3))
            self.assertIsNone(self.app.voice)  # you're still in the call, so you can talk again
            self.beeps.MessageBeep.assert_called()
            self.assertIn(help_, self.app.message)
            self.assertIs(picture, self.app.effect.room)
            self.beeps.reset_mock()
            self.snap_at, self.app.watcher.video_on, self.app.message_until = None, [], 0
            self.run_for(1)
            self.assertEqual(self.app.state, "idle")

    def test_leaves_the_zoom_meeting(self):
        self.app.watcher.video_on, self.app.room.saved = ["Zoom"], True
        self.run_for(1)
        self.assertIn("Zoom video is on", self.app.status(self.now))
        self.snap()
        self.run_for(7.5)
        self.assertEqual((self.app.state, self.presses), ("idle", [("Zoom", "gone")]))  # and no keys for Discord
        self.assertEqual(self.voice.call_args.args[0], ["Zoom"])

    def test_leaves_both_if_both_show_you(self):
        self.leaves, self.app.watcher.video_on = 2, ["Discord", "Zoom"]
        self.run_for(1)
        self.snap()
        self.run_for(7.5)
        self.assertEqual((self.app.state, self.presses),
                         ("idle", [("ctrl+shift+alt+l", "gone"), ("Zoom", "gone")]))

    def test_practice_never_leaves_and_can_repeat(self):
        self.app.practice(self.now)
        for _ in range(2):
            self.run_for(1)
            self.snap()
            self.run_for(1)
            self.assertEqual(self.app.state, "leaving")
            self.snap_at = None
            self.run_for(7)
            self.assertEqual(self.app.state, "live")
        self.assertEqual(self.presses, [])
        self.voice.assert_not_called()

    def test_practice_on_during_a_real_call_recovers(self):
        self.app.practice(self.now)
        self.app.watcher.video_on = ["Discord"]
        self.run_for(1)
        self.snap()
        self.run_for(1)
        self.snap_at = None
        self.run_for(7)
        self.assertEqual((self.app.state, len(self.presses)), ("live", 1))


class Menu(unittest.TestCase):
    """The real window, which is never shown, with the app and the fakes of `Leaving`."""
    pressed, hands, run_for = Leaving.pressed, Leaving.hands, Leaving.run_for

    def setUp(self):
        import window
        Leaving.setUp(self)
        self.app.instance = mock.Mock()
        self.held, self.taken = [], []
        self.listening = []  # the combinations that are being listened for

        def listener(keys, pressed):
            if keys not in self.taken:
                self.listening.append(keys)
            return mock.Mock(works=keys not in self.taken, stop=lambda: self.listening.remove(keys))
        for name, value in {"Listener": listener, "held_keys": lambda: self.held,
                            "start_with_windows": mock.Mock(), "stay_off": mock.Mock(),
                            "put_in_start_menu": mock.Mock(), "to_front": mock.Mock(),
                            "Tray": mock.Mock(),
                            "open_for_calls": lambda: ["Discord"]}.items():
            patch = mock.patch.object(winbits, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.app.automatic = self.app.in_start_menu = False
        self.window = self.app.window = window.Window(self.app)
        self.addCleanup(self.window.destroy)
        self.app.listen()

    def key(self, code, *held):
        self.held = list(held)
        self.window._key(mock.Mock(keycode=code))

    def test_everything_fits(self):
        window, app = self.window, self.app
        everything = [window.root]
        for part in everything:
            everything.extend(part.winfo_children())
        for name in app.characters:
            app.choose(name)
            for app.state in ("idle", "live", "leaving"):
                for app.watcher.video_on in (["Discord"], ["Discord", "Zoom"], []):
                    for app.room.saved, app.enabled in ((True, True), (False, True), (False, False)):
                        for window.capturing in (True, False):
                            window.refresh(self.now)
                            window.root.update_idletasks()
                            for page in window.pages:
                                self.assertLessEqual(page.winfo_reqwidth(), window.size[0])
                            self.assertLess(window.root.winfo_reqheight(), 680 * window.scale)
        window.capturing, app.state, app.enabled = False, "live", True
        app.choose("strange")
        for app.character.film, app.character.own in ((None, None), (None, card(9, 9)), (mock.Mock(), None),
                                                      (mock.Mock(), card(9, 9))):
            window.refresh(self.now)
            window.root.update_idletasks()
            self.assertLessEqual(window.main.winfo_reqwidth(), window.size[0])
            self.assertLessEqual(sum(part.winfo_reqwidth() + window.px(9) for part in window.spells.winfo_children()
                                     if part.winfo_manager()), window.size[0] - 2 * window.px(12) + window.px(9))
        for text in ("Discord video is on. Hold up an open hand, then turn it around to leave",
                     "Still in the call? Discord's Disconnect keybind must be Ctrl + Shift + Alt + L",
                     "Still in the meeting? Leave it in Zoom. You can turn off its question in Zoom's settings",
                     "Discord video is on. Hold up an open hand, then make a fist to leave",
                     "No webcam matching 'c920'. Found: " + 4 * "'A camera with a long name', "):
            app.say(text)
            window.refresh(app.message_until - 1)
            window.root.update_idletasks()
            self.assertLessEqual(window.main.winfo_reqwidth(), window.size[0], text)
        app.message_until = 0
        for app.automatic in (True, False):  # one line, or the buttons would move away
            for window.under_mouse in (window.hide_button, window.quit_button):
                window.refresh(self.now)
                window.root.update_idletasks()
                self.assertLess(window.status.winfo_reqheight(), 1.5 * 15 * window.scale + 10)

    def test_shows_its_version(self):
        texts = [part["text"] for part in self.window.main.winfo_children() if part.winfo_class() == "Label"]
        self.assertIn(f"Version {VERSION}", texts)
        changes = (Path(__file__).parent / "CHANGELOG.md").read_text(encoding="utf-8")
        first, newest = re.findall(r"^## (.+)$", changes, re.M)[:2]
        self.assertEqual(first, "Unreleased")
        if VERSION != newest:  # it's still being made
            self.assertGreater(*([int(n) for n in number.split(".")] for number in (VERSION, newest)))
            self.assertTrue(changes.split("## Unreleased")[1].split("\n## ")[0].strip())

    def test_buttons(self):
        window, app = self.window, self.app
        app.room.saved = True
        window.practice.invoke()
        self.assertEqual(app.practice_until, float("inf"))
        window.refresh(self.now)
        self.assertEqual(window.practice["text"], "Practice is on")
        self.assertFalse(window.save.winfo_manager())
        app.room.saved = False
        window.refresh(self.now)
        self.assertTrue(window.save.winfo_manager())
        window.turn_to(window.settings)
        window._save_background()
        self.assertIs(window.page, window.main)
        self.assertIsNotNone(app.capture_at)

    def test_filming_yourself(self):
        window, app = self.window, self.app
        for name in app.characters:
            app.choose(name)
            window.refresh(self.now)
            self.assertEqual(bool(window.spells.winfo_manager()), name == "strange", name)
        app.choose("strange")
        window.refresh(self.now)
        self.assertIn("to turn back time", window.film["text"])
        window.film.invoke()
        self.assertIsNotNone(app.filming)
        window.refresh(self.now)
        self.assertEqual([bool(part.winfo_manager()) for part in (window.spells, window.save, window.stop,
                                                                  window.everyday)], [False, False, True, False])
        self.assertEqual(window.stop["text"], "Stop (Space)")
        self.key(0x20)
        self.assertIsNone(app.filming)
        app.character.film = mock.Mock()
        window.refresh(self.now)
        self.assertEqual(window.film["text"], "Record yourself coming in again")
        app.enabled = False
        window.refresh(self.now)
        self.assertFalse(window.spells.winfo_manager())

    def test_choosing_the_portals_picture(self):
        window, app = self.window, self.app
        app.choose("strange")
        window.refresh(self.now)
        self.assertEqual((window.place["text"], bool(window.no_place.winfo_manager())),
                         ("Choose the portal's picture", False))
        with mock.patch.object(place, "choose", return_value=(card(320, 240), "")) as choose:
            window.place.invoke()
            ends = time.perf_counter() + 20
            while not app.asked and time.perf_counter() < ends:
                time.sleep(0.01)
        (handle, file), _ = choose.call_args
        self.assertEqual((choose.call_count, handle.value, file), (1, window.handle.value, app.place_file))
        app.asked.popleft()()
        window.refresh(self.now)
        self.assertEqual([window.film["text"], window.place["text"], bool(window.no_place.winfo_manager())],
                         ["Record yourself coming in", "Change the portal's picture", True])
        window.no_place.invoke()
        self.assertIsNone(app.character.own)
        window.refresh(self.now)
        self.assertEqual((window.place["text"], bool(window.no_place.winfo_manager())),
                         ("Choose the portal's picture", False))
        self.assertIn("to turn back time", window.film["text"])

    def test_choosing_a_character(self):
        window, app = self.window, self.app
        for name in list(app.characters)[::-1]:
            window.change.invoke()
            self.assertIs(window.page, window.picker)
            self.key(0x1B)  # Esc goes back
            self.assertIs(window.page, window.main)
            window.change.invoke()
            window.pick(name)
            window.refresh(self.now)
            self.assertIs(window.page, window.main)
            self.assertEqual((app.choice, window.chosen_name["text"]), (name, app.characters[name].name))
            self.assertEqual(window.chosen_gesture["text"], app.characters[name].gesture)
        self.assertLess(window.ACROSS, 4)  # or their boxes get cramped

    def test_twelve_characters_at_once_and_you_scroll_to_the_others(self):
        import window as windows
        self.assertEqual(windows.Window.ACROSS * windows.Window.DOWN, 12)
        once = self.app.characters
        for characters in (once, {name + more: one for more in ("", "2") for name, one in once.items()}):
            with mock.patch.object(self.app, "characters", characters):
                window = windows.Window(self.app)
                self.addCleanup(window.destroy)
                window.refresh(self.now)
                window.root.update_idletasks()
                box = window.view.winfo_reqheight() / window.DOWN - window.px(9)
                self.assertGreater(box, 100 * window.scale)  # however many there are
                self.assertLess(max(card.winfo_reqheight() for card in window.card.values()), box)
                self.assertLess(window.picker.winfo_reqheight(), window.main.winfo_reqheight())
                last = int(np.ceil(len(window.known) / window.ACROSS)) - window.DOWN
                window.bar.winfo_height = lambda: 100 * window.rows  # it's never shown here
                window._move_cards()

                def seen():
                    """The rows that you see, by the scroll bar, once it has stopped."""
                    steps = 0
                    while window.above != window.wanted:
                        window._glide()
                        steps += 1
                    self.assertLess(steps, 16)  # half a second
                    self.assertAlmostEqual(window.view.yview()[0], window.above / window.rows, delta=0.01)
                    _, top, _, end = window.bar.coords(window.thumb)
                    self.assertAlmostEqual(end - top, 100 * window.DOWN)
                    return top / 100
                wheel = lambda turns: window._wheel(mock.Mock(delta=-120 * turns))
                wheel(1)  # nothing happens on other pages
                self.assertEqual(seen(), 0)
                window.turn_to(window.picker)
                for turns, row in ((1, 1), (-1, 0), (-1, 0), (0.5, 0.5), (50, last), (-0.25, last - 0.25), (-50, 0)):
                    wheel(turns)
                    self.assertAlmostEqual(seen(), row)
                for code, row in ((0x28, 1), (0x26, 0), (0x23, last), (0x28, last), (0x24, 0), (0x22, min(4, last)),
                                  (0x21, 0)):
                    window._key(mock.Mock(keycode=code))
                    self.assertEqual(seen(), row)
                at = lambda row: mock.Mock(x=1, y=100 * row)
                window._grab(at(1.5))  # it stays under the mouse
                self.assertEqual(seen(), 0)
                window._drag(at(2.25))
                self.assertEqual(seen(), 0.75)
                window._drag(at(99))
                self.assertEqual(seen(), last)
                window._drag(at(-99))
                window._release(at(-99))
                self.assertEqual(window.bar.itemcget(window.thumb, "fill"), windows.KNOB)
                window._grab(at(window.rows - 0.1))  # beside it
                self.assertEqual((seen(), window.bar.itemcget(window.thumb, "fill")), (last, windows.KNOB))
                window._light_up(at(1))
                self.assertEqual(window.bar.itemcget(window.thumb, "fill"), windows.PURPLE)
                for name in window.known:  # you always see the one that you have
                    with mock.patch.object(self.app, "choice", name):
                        window.turn_to(window.picker)
                        self.assertTrue(0 <= window.known.index(name) // window.ACROSS - seen() < window.DOWN)

    CODE = 0x26, 0x26, 0x28, 0x28, 0x25, 0x27, 0x25, 0x27, 0x42, 0x41

    def test_only_the_code_leads_to_the_hidden_page(self):
        window, app = self.window, self.app
        app.choose("loki")
        chosen = lambda: [name for name, card in window.card.items()
                          if card["highlightbackground"] != window.card["thor"]["highlightbackground"]]

        def enter(keys):
            for code in keys:
                self.key(code)
            return window.page is window.secret
        for page in window.pages[:3]:
            window.turn_to(page)
            for i, code in enumerate(self.CODE):
                self.assertIs(window.page, page, i)
                self.key(code)
            self.assertIs(window.page, window.secret)
            window.refresh(self.now)
            self.assertEqual(chosen(), ["loki"])
            self.key(0x1B)  # Esc goes back
            self.assertIs(window.page, window.main)
        shift = 0x10
        for keys, opens in ((self.CODE[1:], False), (self.CODE[:-1], False), ((*self.CODE[:-2], 0x41, 0x42), False),
                            (self.CODE[::-1], False), ((*self.CODE[:5], 0x20, *self.CODE[5:]), False),
                            ((0x26, *self.CODE), True), ((*self.CODE[:-2], shift, 0x42, shift, 0x41), True)):
            window.turn_to(window.picker)
            self.assertEqual(enter((0x24, *keys)), opens, keys)
        window.turn_to(window.settings)
        window.capture(True)  # now they'd be a new key combination
        self.assertFalse(enter(self.CODE))
        self.assertTrue(window.capturing)
        self.key(0x1B)
        window.turn_to(window.main)
        self.assertFalse(enter(self.CODE[-1:]))
        for name in ("threadline", "emberstep", "quartzguard"):
            self.assertTrue(enter(self.CODE))
            window.root.update_idletasks()
            self.assertAlmostEqual(window.card[name].master.winfo_reqheight(), window.px(120), delta=1)  # like others
            self.assertLess(window.card[name].winfo_reqheight(), window.px(120) - window.px(9))
            window.pick(name)
            window.refresh(self.now)
            self.assertEqual((window.page, app.choice, chosen()), (window.main, name, [name]))
            self.assertEqual(window.chosen_name["text"], app.characters[name].name)
            window.change.invoke()  # none of these is the one that you have, and it still works
            self.assertIs(window.page, window.picker)

    def test_letters_are_keys_and_not_words(self):
        words = ctypes.WinDLL("imm32").ImmGetContext
        words.restype = ctypes.c_void_p
        self.assertIsNone(words(ctypes.c_void_p(self.window.root.winfo_id())))

    def test_nothing_gives_the_hidden_ones_away(self):
        from characters import SECRET
        window, app = self.window, self.app
        hidden = re.compile("|".join([*SECRET, "secret", "own heroes"]), re.IGNORECASE)
        self.assertEqual(len([name for name in window.known if name in SECRET]), 0)
        for name in window.known:
            app.choose(name)
            for app.state in ("idle", "live", "leaving"):
                window.refresh(self.now)
                parts = [*window.pages[:3]]
                for part in parts:
                    parts.extend(part.winfo_children())
                    for text in [part["text"]] if "text" in part.keys() else []:
                        self.assertIsNone(hidden.search(str(text)), text)
        self.assertGreater(len(parts), 80)
        for file in ("README.md", "CHANGELOG.md", "sounds/CREDITS.md", "config.toml"):
            text = (Path(__file__).parent / file).read_text(encoding="utf-8")
            self.assertIsNone(re.search("|".join(SECRET), text, re.IGNORECASE), file)

    def test_stop_replaces_the_buttons_and_space_works_on_every_page(self):
        self.app.watcher.video_on = ["Discord"]
        for page in self.window.pages:
            self.run_for(1)
            self.app.begin(self.now, self.frame)
            self.window.turn_to(page)
            self.window.refresh(self.now)
            self.assertTrue(self.window.stop.winfo_manager())
            self.assertFalse(self.window.everyday.winfo_manager())
            self.assertIn("stay in the call", self.window.stop["text"])
            self.key(0x20)
            self.assertEqual((self.app.state, self.presses), ("live", []))

    def test_hide_keeps_it_running_and_the_red_x_quits(self):
        self.window.visible, self.app.practice_until = True, float("inf")
        self.window.turn_to(self.window.settings)
        self.key(0x1B)  # Esc goes back first
        self.assertTrue(self.window.visible)
        self.key(0x1B)
        self.assertEqual((self.window.visible, self.app.done), (False, False))
        self.assertEqual(self.app.practice_until, 0)  # the webcam doesn't stay on unseen
        self.window.visible = True
        self.window.hide_button.invoke()
        self.assertEqual((self.window.visible, self.app.done), (False, False))
        winbits.stay_off.assert_not_called()
        for quit in (self.window.quit_button.invoke,
                     lambda: self.window.root.tk.call(self.window.root.protocol("WM_DELETE_WINDOW"))):
            self.app.done = False
            quit()
            self.assertTrue(self.app.done)
            winbits.stay_off.assert_called_once()  # or it would be back within seconds
            winbits.stay_off.reset_mock()

    def test_hide_and_quit_are_explained_while_you_point_at_them(self):
        window, app = self.window, self.app
        before = app.status(self.now)
        for button, words in ((window.hide_button, "Ctrl + Shift + Alt + M"), (window.quit_button, "red X")):
            window._point_at(button)
            window.refresh(self.now)
            self.assertIn(words, window.status["text"])
            window._point_at(None)
            window.refresh(self.now)
            self.assertEqual(window.status["text"], before)
        window._point_at(window.hide_button)
        window.hide()  # the mouse can't leave a button that's gone
        window.refresh(self.now)
        self.assertEqual(window.status["text"], before)

    def test_the_menu_of_the_icon(self):
        import app
        self.app.output, self.args.seconds = mock.Mock(), 5
        self.app.watcher = mock.Mock(video_on=[])
        instance, seen = mock.Mock(), []

        def next_round():  # each round, choose something from the menu, as its own thread would
            menu = {text: (ticked, action) for text, ticked, action in winbits.Tray.call_args[0][2]()}
            seen.append(menu["Enabled"][0])
            menu["Open MSeeYou" if len(seen) == 1 else "Enabled" if len(seen) == 2 else "Quit"][1]()
            return False
        instance.asked_to_show = next_round
        with mock.patch.object(app, "Window"):
            self.app.run(instance)
        instance.ask_to_show.assert_called_once()
        self.assertEqual(seen[:3], [True, True, False])
        self.assertTrue(self.app.done)
        winbits.Tray.return_value.stop.assert_called_once()  # or the icon would stay behind

    def test_hidden_it_closes_with_the_calls_but_not_before(self):
        import app
        self.app.output, self.args.seconds = mock.Mock(), 1
        for looks, ends in ((9 * [[]], "time"), ([["Discord", "Zoom"], ["Zoom"], []], "calls")):
            answers, clock = iter(looks), [100.0]
            self.app.seen_calls, self.app.done, self.app.with_calls = False, False, True
            self.app.watcher = mock.Mock(video_on=[])

            def later():
                clock[0] += 0.5
                return clock[0]
            self.args.seconds = 20
            with mock.patch.object(app, "Window"), mock.patch.object(app.time, "perf_counter", later), \
                    mock.patch.object(app.time, "sleep"), \
                    mock.patch.object(winbits, "open_for_calls", lambda: next(answers)):
                self.app.run(mock.Mock(asked_to_show=lambda: False))
            self.assertEqual("time" if clock[0] > 119 else "calls", ends)

    def test_turned_off_the_webcam_works_and_gestures_do_nothing(self):
        import app
        self.app.config["microphone"], self.args.no_mic = True, False
        self.app.mic, self.app.room.saved = mock.Mock(heard=[], stream=None), True
        self.app.toggle_enabled()
        self.app.watcher.video_on = ["Discord"]
        self.assertIs(self.run_for(1), self.frame)
        self.app.mic.start.assert_not_called()
        self.snap_at = self.now + 0.3
        self.assertIs(self.run_for(4), self.frame)
        self.assertEqual((self.app.state, self.presses), ("live", []))
        self.window.refresh(self.now)
        self.assertTrue(self.window.enable.winfo_manager())
        self.assertIn("off", self.window.status["text"])
        self.assertFalse(app.MSeeYou(self.app.config, self.args, None).enabled)  # remembered
        self.app.room.saved = False  # even then, this matters more
        self.assertIn("off", self.app.status(self.now))
        self.app.room.saved = True
        self.window.enable.invoke()
        self.app.mic.start.assert_called_once()
        self.app.config["microphone"] = False
        self.snap_at = self.now + 0.3
        self.run_for(1)
        self.assertEqual(self.app.state, "leaving")
        self.assertTrue(app.MSeeYou(self.app.config, self.args, None).enabled)

    def test_choosing_the_key_that_shows_it(self):
        import app
        window = self.window
        self.assertEqual(self.listening, ["ctrl+shift+alt+m"])
        window.key_button.invoke()
        self.assertEqual(self.listening, [])  # so that you can press the old one too
        self.key(0x11, "ctrl")
        window.refresh(self.now)
        self.assertEqual(window.key_button["text"], "Ctrl + ...")
        self.taken = ["ctrl+alt+k"]
        for code, held, why in ((0x4B, ["ctrl"], "at least two"), (0xBE, ["ctrl", "alt"], "letter"),
                                (0x4C, ["ctrl", "shift", "alt"], "leaves the call"),
                                (0x4B, ["ctrl", "alt"], "Another program")):
            self.key(code, *held)
            self.assertIn(why, self.app.message)
            self.assertTrue(window.capturing)
            self.assertEqual((self.app.show_key, self.listening), ("ctrl+shift+alt+m", []))
        self.key(0x4A, "ctrl", "shift")
        self.assertFalse(window.capturing)
        self.assertEqual(self.listening, ["ctrl+shift+j"])
        window.refresh(self.now)
        self.assertEqual(window.key_button["text"], "Ctrl + Shift + J")
        again = app.MSeeYou(self.app.config, self.args, None)
        self.assertEqual(again.show_key, "ctrl+shift+j")

    def test_cancelling_and_removing_the_key(self):
        window = self.window
        for cancel in (lambda: self.key(0x1B), window.hide, lambda: window.turn_to(window.main)):
            window.capture(True)
            cancel()
            self.assertFalse(window.capturing)
            self.assertEqual(self.listening, ["ctrl+shift+alt+m"])
        window.capture(True)
        self.key(0x08)
        window.refresh(self.now)
        self.assertEqual((self.listening, window.key_button["text"]), ([], "None"))

    def test_the_alt_menu_does_not_freeze_the_picture(self):
        post = winbits.u32.PostMessageW
        post.argtypes = [winbits.wt.HWND, winbits.wt.UINT, winbits.wt.WPARAM, winbits.wt.LPARAM]
        window = self.window.handle
        rescue = threading.Timer(2, lambda: post(window, 0x001F, 0, 0))  # WM_CANCELMODE
        rescue.start()
        post(window, 0x0112, 0xF100, 0)
        start = time.perf_counter()
        self.window.root.update()
        rescue.cancel()
        self.assertLess(time.perf_counter() - start, 1)

    def test_runs_hidden_until_it_is_asked_to_show(self):
        import app
        self.args.background, self.args.seconds = True, 0.5
        self.app.with_calls, self.app.output = True, mock.Mock()
        asked = iter([False, False, True])
        instance = mock.Mock(asked_to_show=lambda: next(asked, False))
        self.app.watcher = mock.Mock(video_on=[])
        with mock.patch.object(app, "Window") as window:
            window.return_value.visible = False
            self.app.run(instance)
        window.return_value.open.assert_called_once()
        self.assertEqual(self.listening, [])

    def test_the_icon_by_the_clock(self):
        class Which(ctypes.Structure):
            _fields_ = [("size", winbits.wt.DWORD), ("window", winbits.wt.HWND),
                        ("number", winbits.wt.UINT), ("guid", ctypes.c_ubyte * 16)]
        where = winbits.shell32.Shell_NotifyIconGetRect

        def is_there(tray):
            which = Which(ctypes.sizeof(Which), tray.window, 1)
            return where(ctypes.byref(which), ctypes.byref(winbits.wt.RECT())) == 0
        clicked, chosen, threads = threading.Event(), threading.Event(), []
        tray = REAL_TRAY(Path(winbits.__file__).with_name("icon.ico"), clicked.set, lambda: [
            ("One", False, None), ("Two", True, lambda: (threads.append(threading.get_ident()), chosen.set()))])
        self.addCleanup(tray.stop)
        self.assertTrue(tray.works and is_there(tray))
        post = winbits.u32.PostMessageW
        post(tray.window, tray.CLICK, 1, 0x0202)
        self.assertTrue(clicked.wait(2))
        with mock.patch.object(winbits.u32, "TrackPopupMenu", return_value=2), \
                mock.patch.object(winbits.u32, "SetForegroundWindow"):  # don't really open it
            post(tray.window, tray.CLICK, 1, 0x0205)
            self.assertTrue(chosen.wait(2))
        self.assertEqual(threads, [tray.ident])
        winbits.shell32.Shell_NotifyIconW(2, ctypes.byref(tray.data))  # the taskbar is gone...
        self.assertFalse(is_there(tray))
        winbits.u32.SendMessageW(winbits.wt.HWND(tray.window), tray.restarted, 0, 0)  # ... and back
        self.assertTrue(is_there(tray))
        tray.stop()
        self.assertFalse(tray.is_alive() or is_there(tray))

    def test_the_shortcut_is_heard(self):
        heard = threading.Event()
        listener = REAL_LISTENER("f24", heard.set)  # a key that hardly any keyboard has
        self.assertTrue(listener.works)
        self.assertFalse(REAL_LISTENER("f24", heard.set).works)  # taken
        for _ in range(8):  # it isn't heard while somebody at this PC holds Ctrl or Shift
            REAL_PRESS("f24")
            if heard.wait(1):
                break
        self.assertTrue(heard.is_set())
        listener.stop()
        self.assertFalse(listener.is_alive())
        again = REAL_LISTENER("f24", heard.set)
        self.assertTrue(again.works)  # free again
        again.stop()


REAL_LISTENER, REAL_PRESS, REAL_TRAY = winbits.Listener, winbits.press_hotkey, winbits.Tray


class Calls(unittest.TestCase):
    """Which programs are there for calls, and leaving a meeting. Its windows are made up and have other names than
    Zoom's, so this can't end a real meeting."""

    def test_which_ones_are_open(self):
        def processes(names):
            return [(name, 10 + i, 1) for i, name in enumerate(there) if name.startswith(names)]
        lines = {}
        with mock.patch.object(winbits, "_processes", processes), \
                mock.patch.object(winbits, "_command_line", lambda pid: lines.get(pid, "")):
            for there, calls in ((["explorer.exe"], []), (["discordsystemhelper.exe"], []), (["zoom_launcher.exe"], []),
                                 (["discord.exe", "discord.exe", "discordsystemhelper.exe"], ["Discord"]),
                                 (["zoom.exe", "discordptb.exe"], ["Discord", "Zoom"])):
                self.assertEqual(winbits.open_for_calls(), calls)
            lines[10] = r'"C:\Users\Someone\AppData\Roaming\Zoom\bin\Zoom.exe" --action=UpdateSchedule'  # every hour
            for there, calls in ((["zoom.exe"], []), (["zoom.exe", "zoom.exe"], ["Zoom"]),
                                 (["zoom.exe", "discord.exe"], ["Discord"])):
                self.assertEqual(winbits.open_for_calls(), calls)
            there = ["discord.exe", "zoom.exe", "chrome.exe", "zoom.exe"]
            self.assertEqual([winbits.pids_of(calls) for calls in ([], ["Zoom"], ["Discord"], winbits.CALLS)],
                             [[], [11, 13], [10], [10, 11, 13]])

    def test_leaving_a_meeting(self):
        import tkinter
        closed, kind, mine = [], ("TkTopLevel",), [os.getpid()]
        root = tkinter.Tk()
        self.addCleanup(root.destroy)
        root.withdraw()  # Zoom has a hidden one all the time
        root.protocol("WM_DELETE_WINDOW", lambda: closed.append("spare"))
        window = tkinter.Toplevel(root)
        window.overrideredirect(True)  # no button for it in the taskbar
        window.geometry("90x90+-9000+-9000")
        window.protocol("WM_DELETE_WINDOW", lambda: closed.append("meeting"))
        small = ctypes.windll.user32.CreateWindowExW(0x80, "Static", None, 0x90000000, -9000, -9000, 9, 9, 0, 0, 0, 0)
        self.addCleanup(ctypes.windll.user32.DestroyWindow, small)

        def leave(pids=mine, question=(), small=()):
            root.update()
            closed.clear()
            with mock.patch.object(winbits, "pids_of", lambda calls: pids if calls == ["Zoom"] else []), \
                    mock.patch.multiple(winbits, MEETING=kind, QUESTION=question, SMALL=small):
                winbits.leave_zoom()
            root.update()
            return sorted(closed)
        self.assertEqual(leave(), ["meeting"])
        self.assertEqual(leave(pids=[4]), [])  # other programs have such windows too
        self.assertEqual(leave(question=kind), [])  # it's asking already
        window.withdraw()  # like Zoom when you minimise the meeting
        self.assertEqual(leave(small=("Static",)), ["meeting", "spare"])
        self.assertEqual(leave(), [])  # no small window, so there's no meeting


class Background(unittest.TestCase):
    def watch(self, calls, results, quits=()):
        """Plays `calls` (D and Z for Discord and Zoom, one look at a time) and returns what happened."""
        import background
        looks, events = iter(calls), []

        class Over(Exception):
            pass

        def running():
            try:
                return next(looks)
            except StopIteration:
                raise Over from None
        with mock.patch.object(winbits, "open_for_calls", running), \
                mock.patch.object(winbits, "is_open", lambda: False), \
                mock.patch.object(winbits, "starts_with_windows", lambda: True):
            quits = iter(quits)
            try:
                background.watch(lambda: next(quits, False),
                                 lambda: events.append("run") or results.pop(0), events.append)
            except Over:
                return events

    def test_follows_discord_and_zoom(self):
        self.assertEqual(self.watch(["", "", "D", "", "Z"], [0, 0]), [3, 3, "run", 3, "run"])

    def test_turned_off_until_one_of_them_is_opened_again(self):
        for looks, pauses in ((["D", "D", "D", "", "D"], 2), (["D", "D", "DZ", "DZ"], 1),
                              (["DZ", "DZ", "D", "D", "DZ", "DZ"], 3), (["Z", "", "D"], 0)):
            self.assertEqual(self.watch(looks, [0, 0], [False, True]), ["run", *pauses * [3], "run"], looks)

    def test_quit_reaches_the_watcher(self):
        with mock.patch.object(winbits, "OFF", "MSeeYouOffTest"):  # not the real one
            winbits.stay_off()  # nobody is listening
            watcher = winbits.Instance(winbits.OFF)
            self.assertFalse(watcher.asked_to_show())
            winbits.stay_off()
            self.assertTrue(watcher.asked_to_show())
            self.assertFalse(watcher.asked_to_show())
            watcher.close()

    def test_notices_a_copy_that_you_opened(self):
        self.assertFalse(winbits.is_open("MSeeYouTest2"))
        copy = winbits.Instance("MSeeYouTest2")
        self.assertTrue(winbits.is_open("MSeeYouTest2"))
        copy.close()
        self.assertFalse(winbits.is_open("MSeeYouTest2"))

    def test_waits_before_retrying_after_a_problem(self):
        self.assertEqual(self.watch(["D", "D"], [1, 0]), ["run", 20, "run"])

    def test_one_copy_at_a_time(self):
        first, second = winbits.Instance("MSeeYouTest"), winbits.Instance("MSeeYouTest")
        self.assertEqual((first.first, second.first), (True, False))
        self.assertFalse(first.asked_to_show())
        second.ask_to_show()
        self.assertTrue(first.asked_to_show())
        self.assertFalse(first.asked_to_show())
        first.close()
        second.close()

    def test_a_helper_of_another_version_gives_way(self):
        import app
        mine = f"MSeeYouBackground {VERSION}"
        for packed, found, ended, started in ((True, {mine, "MSeeYouBackground"}, 0, 0), (True, set(), 1, 1),
                                              (True, {"MSeeYouBackground"}, 1, 1), (False, set(), 0, 1),
                                              (False, {"MSeeYouBackground"}, 0, 0)):
            with mock.patch.object(winbits, "PACKED", packed), mock.patch.object(app.subprocess, "Popen") as start, \
                    mock.patch.object(winbits, "is_open", lambda name: name in found), \
                    mock.patch.object(winbits, "end_helpers") as end:
                app.start_watcher()
            self.assertEqual((end.call_count, start.call_count), (ended, started), (packed, found))

    def test_only_a_packed_one_that_you_open_takes_over(self):
        import app
        other, same = ["MSeeYou"], ["MSeeYou", f"MSeeYou {VERSION}"]
        for packed, options, others, takes in ((True, [], other, True), (True, ["--background"], other, False),
                                               (False, [], other, False), (True, ["--practice"], other, True),
                                               (True, [], same, False)):
            copies = []

            def copy(name):
                copies.append(mock.Mock(first=name not in others))
                return copies[-1]
            with mock.patch.object(winbits, "PACKED", packed), mock.patch.object(winbits, "Instance", copy), \
                    mock.patch.object(winbits, "take_over") as take_over, \
                    mock.patch.object(app.sys, "argv", ["MSeeYou.exe", *options]), \
                    mock.patch.object(app.ctypes, "windll"):
                take_over.return_value.first = False  # so it stops there
                with self.assertRaises(SystemExit) as end:
                    app.main()
            self.assertEqual(end.exception.code, winbits.ALREADY_OPEN)
            self.assertEqual(take_over.called, takes, (packed, options, others))
            shown = take_over.return_value if takes else copies[1]
            self.assertEqual(shown.ask_to_show.called, "--background" not in options)

    def start(self, code, *arguments):
        """Another program that can use winbits, once it says that it's ready."""
        code = f"import sys, time; sys.path.insert(0, {str(Path(__file__).parent)!r}); import winbits\n" + code
        child = subprocess.Popen([sys.executable, "-B", "-c", code, *arguments], stdout=subprocess.PIPE, text=True)
        self.addCleanup(child.stdout.close)
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        self.assertEqual(child.stdout.readline().strip(), "ready")
        return child

    def test_takes_the_place_of_another_version(self):
        """Also of one that hangs. Neither is the real MSeeYou."""
        code = ("import tkinter; copy = winbits.Instance('MSeeYouTest3'); root = tkinter.Tk(); root.withdraw()\n"
                "root.title('MSeeYouTest3'); root.protocol('WM_DELETE_WINDOW', root.quit); root.update()\n"
                "print('ready', flush=True); time.sleep(float(sys.argv[1])); root.mainloop(); sys.exit(7)")
        for hangs, code_at_end in (("0", 7), ("60", 0)):
            child = self.start(code, hangs)
            instance = winbits.Instance("MSeeYouTest3")
            self.assertFalse(instance.first)
            with mock.patch.object(winbits, "end_helpers") as end, \
                    mock.patch.object(winbits, "_other_copies", lambda helpers: {} if helpers else {child.pid: 0}):
                instance = winbits.take_over(instance, "MSeeYouTest3", 5 if hangs == "0" else 0.5)
            self.assertTrue(instance.first)
            instance.close()
            end.assert_called_once()
            self.assertEqual(child.wait(5), code_at_end)

    def test_a_packed_copy_may_tidy_up_after_itself(self):
        waits = ("import subprocess; child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                 "print('ready', flush=True); print(child.pid, flush=True); child.wait(); sys.exit(7)")
        parent = self.start(waits)
        child = int(parent.stdout.readline())
        self.assertTrue(winbits._command_line(child).endswith('"import time; time.sleep(60)"'))
        before = time.perf_counter()
        winbits._end({parent.pid: 1, child: parent.pid})
        self.assertEqual(parent.wait(0), 7)  # it wasn't stopped, but saw that the other one had ended
        self.assertLess(time.perf_counter() - before, 4)
        winbits._end({parent.pid: 1})  # it's gone already
        self.assertEqual(winbits._command_line(parent.pid) and winbits._other_copies(True, "mseeyoutest"), {} or "")

    def test_sign_in_entry(self):
        with mock.patch.object(winbits, "_RUN_NAME", "MSeeYou test"):
            self.assertFalse(winbits.starts_with_windows())
            winbits.start_with_windows(True)
            self.assertTrue(winbits.starts_with_windows())
            winbits.start_with_windows(False)
            self.assertFalse(winbits.starts_with_windows())

    def test_start_menu(self):
        with tempfile.TemporaryDirectory() as folder:
            shortcut = Path(folder) / "MSeeYou.lnk"
            with mock.patch.object(winbits, "SHORTCUT", str(shortcut)):
                self.assertFalse(winbits.in_start_menu())
                winbits.put_in_start_menu(True)
                self.assertTrue(winbits.in_start_menu())
                program, options = winbits._opens()
                self.assertTrue(Path(program).samefile(winbits.command()[0]), program)
                self.assertTrue(Path(options.strip('"')).samefile(winbits.command()[1]), options)
                exe = Path(folder) / "MSeeYou.exe"  # the packed one, after it was moved
                exe.touch()
                with mock.patch.object(winbits, "PACKED", True), \
                        mock.patch.object(winbits.sys, "executable", str(exe)):
                    winbits.put_in_start_menu(True)
                    self.assertTrue(Path(winbits._opens()[0]).samefile(exe))
                    self.assertEqual(winbits._opens()[1], "")
                winbits.put_in_start_menu(False)
                self.assertFalse(shortcut.exists())

    def test_start_menu_keeps_a_shortcut_that_is_not_ours(self):
        with tempfile.TemporaryDirectory() as folder:
            shortcut = Path(folder) / "MSeeYou.lnk"
            (Path(folder) / "MSeeYou").mkdir()
            with mock.patch.object(winbits, "SHORTCUT", str(shortcut)):
                winbits._shortcut(lambda link, file: (
                    winbits._call(link, 20, str(Path(folder) / "MSeeYou"), types=(winbits.wt.LPCWSTR,)),
                    winbits._call(file, 6, str(shortcut), True,
                                  types=(winbits.wt.LPCWSTR, winbits.wt.BOOL))))
                before = shortcut.read_bytes()
                self.assertFalse(winbits.in_start_menu())
                winbits.put_in_start_menu(False)
                self.assertEqual(shortcut.read_bytes(), before)
                winbits.put_in_start_menu(True)
                self.assertTrue(winbits.in_start_menu())
                self.assertEqual((Path(folder) / "MSeeYou (old).lnk").read_bytes(), before)


class Windows(unittest.TestCase):
    def test_hotkey_codes(self):
        self.assertEqual(winbits.parse_hotkey("ctrl+shift+alt+l"), [0xA2, 0xA0, 0xA4, 0x4C])
        with self.assertRaises(ValueError):
            winbits.parse_hotkey("ctrl+banana")

    def test_full_speed_and_back(self):
        def asked():
            state = (ctypes.c_ulong * 3)(1)
            self.assertTrue(winbits.k32.GetProcessInformation(
                ctypes.c_void_p(winbits.k32.GetCurrentProcess()), 4, state, ctypes.sizeof(state)))
            return state[1] & 1, state[2] & 1
        winbits.full_speed(True)
        self.assertEqual(asked(), (1, 0))
        winbits.full_speed(False)
        self.assertEqual(asked(), (0, 0))

    def test_virtual_camera_size_file(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, APPDATA=folder):
            winbits.fix_vcam_formats(1280, 720, 30)
            winbits.fix_vcam_formats(640, 480, 30)  # must not replace what's there
            self.assertEqual((Path(folder) / "obs-virtualcam.txt").read_text(), "1280x720x333333")

    def test_virtual_camera_is_listed(self):
        self.assertIn(winbits.VCAM_NAME, winbits.list_cameras())

    def test_notices_who_is_watching(self):
        import pyvirtualcam
        try:
            pyvirtualcam.Camera(1280, 720, FPS).close()
        except RuntimeError:
            self.skipTest("the virtual camera is missing or in use. Close MSeeYou and OBS first")
        index = winbits.list_cameras().index(winbits.VCAM_NAME)
        viewer = ("import cv2,os,sys,time\n"
                  f"c=cv2.VideoCapture({index},cv2.CAP_DSHOW)\n"
                  "end=time.time()+2\n"
                  "while time.time()<end: c.read()\n"
                  "print(os.getpid(),flush=True); sys.stdin.readline(); c.release()\n"
                  "print('released',flush=True); sys.stdin.readline()")
        with pyvirtualcam.Camera(1280, 720, FPS, fmt=pyvirtualcam.PixelFormat.BGR) as camera:
            stop = threading.Event()

            def film():  # without new pictures, the camera lets go of its viewers within a moment
                while not stop.wait(1 / FPS):
                    camera.send(np.zeros((720, 1280, 3), np.uint8))
            filming = threading.Thread(target=film)
            filming.start()
            self.addCleanup(filming.join)
            self.addCleanup(stop.set)
            time.sleep(0.2)
            self.assertEqual(winbits.vcam_readers(), 0)
            child = subprocess.Popen([sys.executable, "-c", viewer], text=True,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            try:
                pid = int(child.stdout.readline())
                self.assertEqual(winbits.vcam_readers(), 1)
                self.assertTrue(winbits.is_watching_vcam(pid))
                # Someone is watching, but it isn't Discord or Zoom, so a snap must not leave a call
                self.assertEqual(winbits.CallWatcher().check(), [])
                for call in winbits.CALLS:
                    with mock.patch.object(winbits, "pids_of", lambda calls: [pid] if call in calls else []):
                        self.assertEqual(winbits.CallWatcher().check(), [call])
                child.stdin.write("\n"); child.stdin.flush()
                self.assertEqual(child.stdout.readline().strip(), "released")
                time.sleep(0.2)
                self.assertEqual(winbits.vcam_readers(), 0)
                self.assertFalse(winbits.is_watching_vcam(pid))
            finally:
                child.communicate("\n")
                stop.set()
                filming.join()


if __name__ == "__main__":
    unittest.main(verbosity=2)
