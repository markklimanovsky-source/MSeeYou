"""Recognising a finger snap from hand landmarks, with the microphone as a second witness."""
from collections import deque

import numpy as np

WRIST, THUMB_TIP, MIDDLE_KNUCKLE, MIDDLE_TIP = 0, 4, 9, 12
PALM = [0, 5, 9, 13, 17]

# All distances are in "hand lengths" (wrist to middle knuckle), so they hold at any distance
# from the camera. The numbers come from a recording of real snaps, which tests.py replays.
TOUCH_GAP = 0.38      # thumb and middle fingertips count as pressed together below this
OPEN_GAP = 0.50       # ...and as sprung apart above this
PALM_REACH = 0.75     # after a snap the middle fingertip is at least this close to the palm
MIN_TOUCH = 0.08      # seconds the fingers must be pressed together first
MAX_FLICK = 0.30      # seconds allowed from last touch to landing (a snap can blur the hand out)

WHIP_DROP = 0.35      # the middle fingertip jumps this much closer to the palm...
WHIP_TIME = 0.15      # ...within this many seconds...
WHIP_LANDED = 0.60    # ...and ends up this close
WHIP_FROM = 1.30      # starting further out than this is an open hand closing, not a snap

# A hand that moves about blurs. The camera guesses where its fingers are, so they seem to whip.
RUSHES = 0.7          # palm lengths that such a hand moves in WHIP_TIME: up to 0.23 in real snaps
ELSEWHERE = 1.0       # ...or a finger seemed to whip this many palm lengths away from here...
LATELY = 1.0          # ...in the last so many seconds


def measure(hand):
    """(thumb-to-middle gap, middle-tip-to-palm distance), both in hand lengths."""
    length = np.linalg.norm(hand[MIDDLE_KNUCKLE] - hand[WRIST]) + 1e-6
    gap = np.linalg.norm(hand[THUMB_TIP] - hand[MIDDLE_TIP]) / length
    palm = np.linalg.norm(hand[MIDDLE_TIP] - hand[PALM].mean(axis=0)) / length
    return float(gap), float(palm)


class SnapDetector:
    """Looks for the middle finger whipping into the palm.

    Seeing the thumb and middle finger pressed together first makes it surer, but the camera
    often can't: it mostly works when the palm faces it.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.touch_start, self.touch_last, self.path = {}, {}, {}
        self.spots, self.whips = [], []  # where the hands were lately, and where fingers whipped

    def update(self, t, hands, places=None):
        """`hands` maps a hand's name to its `measure`, and `places` to where the middle of its palm
        is and to its length, in pixels. Returns (name, saw the touch) or None."""
        places = places or {}
        self.whips = [(when, spot) for when, spot in self.whips if t - when <= LATELY]
        self.spots = [(when, spots) for when, spots in self.spots if t - when <= WHIP_TIME]
        self.spots.append((t, [spot for spot, _ in places.values()]))
        for name in list(self.touch_last):
            if t - self.touch_last[name] > MAX_FLICK:
                del self.touch_last[name], self.touch_start[name]
        for name, (gap, palm) in hands.items():
            path = [(when, p) for when, p in self.path.get(name, []) if t - when <= WHIP_TIME]
            highest = max((p for _, p in path), default=0)
            whipped = palm < WHIP_LANDED and highest - palm >= WHIP_DROP and highest <= WHIP_FROM
            self.path[name] = path + [(t, palm)]

            touched = False
            if gap < TOUCH_GAP:
                self.touch_start.setdefault(name, t)
                self.touch_last[name] = t
            if name in self.touch_last:
                touched = self.touch_last[name] - self.touch_start[name] >= MIN_TOUCH
                if gap > OPEN_GAP and palm < PALM_REACH:
                    whipped |= touched
                    del self.touch_last[name], self.touch_start[name]
            if whipped:
                self.path[name] = []
                if not self._moves_about(t, name, places):
                    return name, touched
        return None

    def _moves_about(self, t, name, places):
        """Whether this hand moves too much for the camera to see its fingers well."""
        if name not in places:
            return False

        def away(spot, hand):
            return np.linalg.norm(spot - places[hand][0]) / places[hand][1]

        elsewhere = any(away(spot, name) > ELSEWHERE for _, spot in self.whips)
        self.whips.append((t, places[name][0]))
        for _, spots in self.spots:
            ways = [away(spot, name) for spot in spots
                    if name == min(places, key=lambda hand: away(spot, hand))]
            if ways and min(ways) > RUSHES:
                return True
        return elsewhere


class ClickDetector:
    """Finds short, sharp sounds. Speech ramps up; a snap jumps out of the background."""

    def __init__(self, rate, ratio=6.0, minimum=0.004):
        self.rate, self.ratio, self.minimum = rate, ratio, minimum
        self.block = max(1, rate // 100)  # 10 ms
        self.levels = deque(maxlen=100)   # the last second
        self.clicks = deque(maxlen=50)    # when each click was heard
        self.previous = 0.0

    def feed(self, samples, t_end):
        """Mono float samples whose last one was heard at time `t_end`."""
        crisp = np.diff(samples, prepend=self.previous)  # cheap high-pass: snaps are bright
        self.previous = float(samples[-1])
        blocks = len(crisp) // self.block
        for i in range(blocks):
            level = float(np.sqrt(np.mean(crisp[i * self.block:(i + 1) * self.block] ** 2)))
            if len(self.levels) >= 20:
                recent = max(list(self.levels)[-5:-1])
                floor = float(np.median(self.levels))
                if level > self.minimum and level > self.ratio * floor and level > 3 * recent:
                    when = t_end - (blocks - 1 - i) * self.block / self.rate
                    if not self.clicks or when - self.clicks[-1] > 0.05:
                        self.clicks.append(when)
            self.levels.append(level)


class SnapConfirmer:
    """Joins sight and sound: a seen snap counts only if a click was heard at the same moment.

    While there's typing or chatter, a click proves little, so then the fingers must also have
    been seen touching. The same goes when you've turned the microphone off in config.toml.
    """

    TOGETHER = 0.08  # seconds between seeing and hearing the snap
    QUIET = 1.0      # seconds without other clicks for the sound alone to be convincing

    def __init__(self):
        self.pending = None

    def update(self, t, seen, clicks, need_sound):
        """`clicks` are the times of recent clicks. Returns the name of the hand that snapped."""
        if seen and not need_sound:
            return seen[0] if seen[1] else None
        if seen:
            self.pending = (t, *seen)
        if self.pending:
            when, name, touched = self.pending
            click = next((c for c in clicks if abs(c - when) <= self.TOGETHER), None)
            if click is not None:
                self.pending = None
                quiet = not any(0.12 < click - c <= self.QUIET for c in clicks)
                return name if touched or quiet else None
            if t - when > self.TOGETHER + 0.05:
                self.pending = None
        return None
