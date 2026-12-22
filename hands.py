"""Recognising a hand that's held up open and still, and what it quickly does next: turn around, or
close into a fist. A fist that bursts open. A thumb and index finger that pinch. Two fingers held beside
an eye. And with both hands: something invisible that's pulled apart, or two open palms.

There's no click to back these up, so they're strict: a wave moves the hand and keeps the same side
to the camera, and hands that move while you talk are rarely open, still and square to it first.
"""
from collections import deque, namedtuple

import cv2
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


def with_hands(person, frame, hands):
    """The outline of a person often leaves out an open hand that's held up beside the body. This fills
    it in: each hand is drawn from its points, then fitted to the edges in the picture."""
    person = person.copy()
    for hand in hands:
        if len(hand) > 3:
            _fill_in(person, frame, hand[3])
    return person


def palm_length(flat):
    """In pixels, also when the hand leans towards the camera."""
    return max(np.linalg.norm(flat[9] - flat[0]), 1.2 * np.linalg.norm(flat[17] - flat[5]), 12)


def _fill_in(person, frame, flat):
    size = palm_length(flat)
    low = np.maximum(0, flat.min(axis=0) - 0.9 * size).astype(int)
    high = np.minimum(person.shape[::-1], flat.max(axis=0) + 0.9 * size).astype(int)
    if np.any(high - low < 8):
        return
    box = np.s_[low[1]:high[1], low[0]:high[0]]
    scale = min(1.0, 64 / size)  # however large the hand is, this takes as long
    look = cv2.resize(frame[box], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    points, size = (flat - low) * scale, size * scale
    shape = np.zeros(look.shape[:2], np.uint8)

    def eighths(at):  # OpenCV can place points this precisely
        return np.round(np.float32(at) * 8).astype(np.int32)

    def fill(corners):
        cv2.fillConvexPoly(shape, cv2.convexHull(eighths(corners)), 255, cv2.LINE_AA, 3)

    for start, *_, tip in ((1, 4), *FINGERS):
        for joint in range(start, tip):
            cv2.line(shape, *(tuple(map(int, eighths(points[i]))) for i in (joint, joint + 1)), 255,
                     round(0.22 * size), cv2.LINE_AA, 3)
    arm = (points[0] - points[9]) / (np.linalg.norm(points[0] - points[9]) + 1e-6)
    across = 0.34 * size * np.array([-arm[1], arm[0]])
    wrist = points[0] + across, points[0] - across
    palm = *wrist, *points[[1, 2, 5, 9, 13, 17]]
    fill(palm)
    cv2.polylines(shape, [cv2.convexHull(eighths(palm))], True, 255, round(0.16 * size), cv2.LINE_AA, 3)
    fill([*wrist, *(corner + 0.5 * size * arm for corner in wrist)])  # the sleeve is in the outline
    fitted = cv2.ximgproc.guidedFilter(look, shape.astype(np.float32) / 255, max(2, round(0.1 * size)), 60.0)
    fitted = cv2.resize(np.clip((fitted - 0.35) / 0.3, 0, 1), tuple(int(n) for n in high - low))
    person[box] = np.maximum(person[box], fitted)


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
    """A fist that's held up bursts open, and stays open. You may throw your hand out a little as it does."""

    FIST = 0.75  # fingers less straight than this make a fist...
    TIGHT = 0.62  # ...which is this tight for a moment: measured 0.34 to 0.43, but relaxed hands aren't
    HOLD, OPEN, GRIP = 0.20, 0.38, 0.20  # seconds it's a still fist, opens, and stays open
    BEFORE = 0.50  # seconds that it wasn't open before
    STILL, THROWN = 0.07, 0.15  # how far it may drift until it opens, and then: measured 0.06 and 0.11
    FACING = 0.65  # how squarely the open hand faces the camera

    def _done(self, path):
        now = path[0]
        first = next((i for i, look in enumerate(path) if not shows(look, 1 if now.side > 0 else -1, self.FACING)
                      or apart(look, now) > GRAB), len(path))
        if first == 0 or not self.GRIP <= now.t - path[first - 1].t < 2 * self.GRIP:
            return False
        opened = path[first - 1]  # it can blur just before, so look for the fist a bit further back too
        return any(self._was_fist(path[i:], opened.t) and apart(path[i], now) < self.THROWN
                   for i in range(first, len(path)) if opened.t - path[i].t <= self.OPEN)

    def _was_fist(self, path, opened):
        """Whether the newest look at this path is the end of a tight fist held still, that opened quickly."""
        end = path[0]
        for look in path:
            if look.straight > self.FIST or not look.up or apart(look, end) > self.STILL:
                return False
            if end.t - look.t >= self.HOLD:
                break
        else:
            return False
        lately = [look for look in path if end.t - look.t < self.BEFORE]
        if any(look.straight > STRAIGHT for look in lately):
            return False  # you're waving with your fingers, or talking with your hands
        tightest = min(look.straight for look in lately)
        began = next(look for look in lately if look.straight < tightest + 0.1)
        return tightest < self.TIGHT and opened - began.t <= self.OPEN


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


class PullDetector:
    """Both hands pinch right beside each other, as if they hold a rubber band, and pull it apart."""

    PINCHED = 0.30  # palm lengths between the tips of thumb and index finger: measured up to 0.21
    CLOSE, APART = 0.8, 2.2  # palm lengths between the hands: held together 0.2 to 0.4, pulled 3.6 to 5.4
    HOLD, PULL = 0.25, 1.0  # seconds they're together first, and then take to get apart

    def __init__(self):
        self.reset()

    def reset(self):
        self.past = deque()  # (time, how far apart, where each of the two hands is)

    def update(self, t, hands):
        """Returns the name of the hand that moved furthest, or None."""
        while self.past and t - self.past[0][0] > self.HOLD + self.PULL + 2 * LOST:
            self.past.popleft()
        if len(hands) != 2:
            return None
        names = sorted(hands, key=lambda name: hands[name][1])
        flats = [hands[name][3] for name in names]
        if any(np.linalg.norm(flat[4] - flat[8]) > self.PINCHED * np.linalg.norm(flat[9] - flat[0])
               for flat in flats):
            return None
        size = sum(palm_length(flat) for flat in flats) / 2
        left, right = ((flat[4] + flat[8]) / 2 / size for flat in flats)
        across, down = right - left
        self.past.append((t, np.hypot(across, down), left * size, right * size))
        if across < self.APART or abs(down) > 0.5 * across:
            return None
        together = None
        for (when, distance, *_), (after, *_) in zip(list(self.past)[-2::-1], list(self.past)[::-1]):
            if after - when > LOST:
                return None
            if distance < self.CLOSE:
                together = when if together is None else together
                if t - together > self.PULL:
                    return None
                if together - when >= self.HOLD:
                    self._moved = [np.linalg.norm(a - b) for a, b in
                                   zip(self.past[-1][2:], next(p for p in self.past if p[0] == when)[2:])]
                    self.reset()
                    return names[int(np.argmax(self._moved))]
            elif together is not None:
                return None
        return None


class PalmsDetector:
    """Both open palms are held up to the camera for a moment. They must have been away first."""

    HOLD, AWAY, STILL = 0.55, 0.25, 0.06  # seconds, seconds, picture widths

    def __init__(self):
        self.reset()

    def reset(self):
        self.away = self.since = self.where = None
        self.ready = False

    def update(self, t, hands):
        """Returns the name of one of the hands, or None."""
        names = sorted(hands, key=lambda name: hands[name][1])
        looks = [look_at(t, *hands[name]) for name in names]
        # A palm has its thumb towards the other hand, and the back of a hand has it on the outside
        if len(looks) != 2 or not all(shows(look, side, SQUARE) for look, side in zip(looks, (-1, 1))) \
                or apart(*looks) < 0.12:
            self.away = t if self.away is None else self.away  # a frame or two can be a mistake
            if t - self.away >= self.AWAY:
                self.since, self.ready = None, True
            return None
        self.away = None
        if self.since is None or any(apart(look, there) > self.STILL for look, there in zip(looks, self.where)):
            self.since, self.where = t, looks
        if self.ready and t - self.since >= self.HOLD:
            self.reset()
            return names[1]
        return None
