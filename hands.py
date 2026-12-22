"""Recognising a hand that's held up open and still, and what it quickly does next: turn around, or
close into a fist. A fist that bursts open. A thumb and index finger that pinch. And two fingers held beside an eye.

There's no click to back these up, so they're strict: a wave moves the hand and keeps the same side
to the camera, and hands that move while you talk are rarely open, still and square to it first.
"""
from collections import deque, namedtuple

import numpy as np

FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
STRAIGHT = 0.85     # how straight the fingers must be: 1 is perfectly, a fist is about 0.4
SQUARE = 0.65       # how squarely the hand faces the camera while it's held up: 1 is exactly
TURNED = 0.50       # ...and how squarely the other side does afterwards
HOLD = 0.45         # seconds it must be held up first
STILL = 0.05        # how far the wrist may drift meanwhile, in picture widths
TURN = 0.38         # seconds from the last look at one side to the first at the other
CURLED = 0.65       # fingers less straight than this make a fist
CLOSE = 0.31        # seconds from the last look at it open to the first at it closed
GRIP = 0.30         # seconds that the fist must last, or waving with your fingers would count
GRAB = 0.09         # how far the wrist may move meanwhile
BENT = 0.88         # measured beside a head: loosely bent fingers are up to 0.85, straight ones from 0.95
GAP = 0.40          # palm lengths between the tips of thumb and index finger: apart, measured 0.45 to 1.1
PINCHED = 0.20      # ...and pinched together, measured 0.06 to 0.14
NEAR = 0.12         # a hand this close to where one just was is the same hand
LOST = 0.30         # seconds a hand may go unseen, because it blurs as it turns

Look = namedtuple("Look", "t x y side straight up index others gap")


def straightness(points, finger):
    knuckle, *_, tip = finger
    length = sum(np.linalg.norm(points[b] - points[a]) for a, b in zip(finger, finger[1:]))
    return np.linalg.norm(points[tip] - points[knuckle]) / (length + 1e-9)


def look_at(t, points, x, y, flat=None):
    """`side` is +1 or -1 when one side or the other squarely faces the camera. Which one is the
    palm depends on whether it's the left hand, and the camera can mix those up mid-turn."""
    across = np.cross(points[5] - points[0], points[17] - points[0])
    side = float(across[2] / (np.linalg.norm(across) + 1e-9))
    index, *others = (straightness(points, finger) for finger in FINGERS)
    others = float(np.mean(others))
    up = points[12][1] < points[0][1]  # fingers above the wrist
    seen = points if flat is None else flat  # the depth of the tips is too rough for a pinch
    gap = np.linalg.norm(seen[4][:2] - seen[8][:2]) / (np.linalg.norm(seen[9][:2] - seen[0][:2]) + 1e-9)
    return Look(t, x, y * 9 / 16, side, (index + 3 * others) / 4, bool(up), index, others, float(gap))


class HeldHand:
    """Follows hands through the last moments. What counts as the gesture is up to `_done`."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.past = deque()  # (time, hands seen then)

    def update(self, t, hands):
        """`hands` maps a hand's name to (landmarks, wrist x, wrist y, ...). Returns a name or None."""
        looks = {name: look_at(t, *hand) for name, hand in hands.items()}
        self.past.append((t, list(looks.values())))
        while t - self.past[0][0] > HOLD + CLOSE + GRIP + 2 * LOST:
            self.past.popleft()
        for name, look in looks.items():
            if self._done(self._follow(look)):
                self.reset()
                return name
        return None

    def _follow(self, look):
        """The same hand back through time, newest first. By place, because its name can change."""
        path = [look]
        for t, others in list(self.past)[-2::-1]:
            if path[-1].t - t > LOST:
                break
            near = [(np.hypot(o.x - path[-1].x, o.y - path[-1].y), o) for o in others]
            distance, other = min(near, key=lambda n: n[0], default=(9, None))
            if distance < NEAR:
                path.append(other)
        return path

    @staticmethod
    def _held(path, side):
        """Whether the newest look at this path is the end of an open hand held up and still."""
        for look in path:
            if not shows(look, side, SQUARE) or apart(look, path[0]) > STILL:
                return False
            if path[0].t - look.t >= HOLD:
                return True
        return False


def shows(look, side, squarely):
    """An open hand, fingers up, with this side to the camera."""
    return look.side * side > squarely and look.straight > STRAIGHT and look.up


def apart(one, other):
    return np.hypot(one.x - other.x, one.y - other.y)


class FlipDetector(HeldHand):
    """The open hand turns around."""

    def _done(self, path):
        now = path[0]
        way = 1 if now.side > 0 else -1
        if len(path) < 3 or not all(shows(look, way, TURNED) for look in path[:2]):
            return False
        held = next((i for i, look in enumerate(path) if look.side * -way > SQUARE), None)
        return held is not None and now.t - path[held].t <= TURN and self._held(path[held:], -way)


class CatchDetector(HeldHand):
    """The open hand closes into a fist, and stays closed."""

    def _done(self, path):
        fist = next((i for i, look in enumerate(path)
                     if look.straight > CURLED or not look.up or apart(look, path[0]) > GRAB), len(path))
        if fist == 0 or path[0].t - path[fist - 1].t < GRIP:
            return False
        closed = path[fist - 1]
        held = next((i for i in range(fist, len(path))
                     if path[i].straight > STRAIGHT and abs(path[i].side) > SQUARE), None)
        return held is not None and closed.t - path[held].t <= CLOSE \
            and apart(closed, path[held]) < GRAB \
            and self._held(path[held:], 1 if path[held].side > 0 else -1)


class BurstDetector(HeldHand):
    """A fist that's held up bursts open, and stays open."""

    FIST = 0.75  # fingers less straight than this make a fist: measured 0.43 to 0.65
    HOLD, OPEN, GRIP = 0.30, 0.38, 0.20  # seconds it's a fist, opens, and stays open
    FACING = 0.50  # how squarely the open hand faces the camera

    def _done(self, path):
        now = path[0]
        first = next((i for i, look in enumerate(path) if not shows(look, 1 if now.side > 0 else -1, self.FACING)
                      or apart(look, now) > GRAB), len(path))
        if first == 0 or now.t - path[first - 1].t < self.GRIP:
            return False
        fist = next((i for i in range(first, len(path)) if path[i].straight < self.FIST), None)
        if fist is None or apart(path[fist], now) > GRAB:
            return False
        held = []
        for look in path[fist:]:
            if look.straight > self.FIST or not look.up or apart(look, path[fist]) > STILL:
                return False
            held.append(look)
            if path[fist].t - look.t >= self.HOLD:
                break
        else:
            return False
        tightest = min(look.straight for look in held)  # it opens from there, and quickly
        began = next(look for look in held if look.straight < tightest + 0.1)
        return path[first - 1].t - began.t <= self.OPEN


class PinchDetector(HeldHand):
    """The thumb and a straight index finger are held apart, as if to show how small something is, and
    then pinch. The other fingers are bent, or picking something up would count."""

    HOLD, CLOSE, GRIP = 0.20, 0.35, 0.20  # seconds they're apart, move, and stay together
    DRIFT = 0.10  # how far the hand may move until they pinch, because you're still raising it

    def _done(self, path):
        now = path[0]
        def small(look):
            return look.index > 0.85 and look.others < 0.80
        first = next((i for i, look in enumerate(path) if not small(look) or look.gap > PINCHED
                      or apart(look, now) > STILL), len(path))
        if first == 0 or now.t - path[first - 1].t < self.GRIP:
            return False
        opened = next((i for i in range(first, len(path)) if path[i].gap > GAP), None)
        if opened is None or path[first - 1].t - path[opened].t > self.CLOSE \
                or apart(path[opened], now) > self.DRIFT:
            return False
        for look in path[opened:]:
            if not small(look) or look.gap < GAP or apart(look, path[opened]) > self.DRIFT:
                return False
            if path[opened].t - look.t >= self.HOLD:
                return True
        return False


def beside_eye(hand, face):
    """Where the index and middle finger touch the head beside an eye, in eye distances from it, or
    None."""
    flat = hand[3]
    right, left = face[0], face[1]
    along = (left - right) / (np.linalg.norm(left - right) + 1e-9)
    down = np.array([-along[1], along[0]])
    # Turning your head brings the eyes closer together in the picture, but not the ears as much
    size = max(np.linalg.norm(left - right), 0.4 * np.linalg.norm(face[5] - face[4]), 1.0)
    tips = flat[[8, 12]]
    if np.linalg.norm(tips[0] - tips[1]) > 0.9 * size:
        return None
    for eye, way in ((left, 1), (right, -1)):
        out, below = (tips.mean(axis=0) - eye) @ along * way / size, (tips.mean(axis=0) - eye) @ down / size
        if 0.1 < out < 1.6 and -0.9 < below < 0.6:
            return np.array([way * (out + 1), below])
    return None


def two_fingers(points):
    """The index and middle finger are straight and the other two aren't. Or resting your head on
    your hand would count."""
    index, middle, ring, little = (straightness(points, finger) for finger in FINGERS)
    return min(index, middle) > 0.85 and (ring + little) / 2 < BENT


class TempleDetector:
    """Two fingers of one hand held beside an eye for a moment. They must have been away first."""
    HOLD, AWAY, STILL = 0.45, 0.25, 0.4  # seconds, seconds, eye distances

    def __init__(self):
        self.reset()

    def reset(self):
        self.away = self.since = self.where = None
        self.ready = False

    def update(self, t, hands, face):
        """`face` has the pixels of the eyes, nose, mouth and ears, or is None. Returns a hand's name."""
        places = {name: beside_eye(hand, face) for name, hand in hands.items()} if face is not None else {}
        places = {name: place for name, place in places.items() if place is not None}
        name = next(iter(places), None)
        if len(places) > 1 or name is not None and not two_fingers(hands[name][0]):
            name = None  # with both hands you're holding your head
        if name is None:  # a frame or two without them can be a mistake
            self.away = t if self.away is None else self.away
            if t - self.away >= self.AWAY:
                self.since, self.ready = None, True
            return None
        self.away = None
        if self.since is None or np.linalg.norm(places[name] - self.where) > self.STILL:
            self.since, self.where = t, places[name]
        if self.ready and t - self.since >= self.HOLD:
            self.reset()
            return name
        return None
