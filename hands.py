"""Recognising a hand that's held up open and still, and what it quickly does next: turn around, or
close into a fist. A fist that bursts open. A thumb and index finger that pinch. Two fingers held beside
an eye, or a fingertip that rests on the forehead. Fingers that make a sign. A hand that twists like one at a
doorknob. And with both hands: something invisible that's pulled apart, two open palms, a fist that's punched
into a palm, a shirt that's torn open, two fists that are slammed down, two crossed forearms, a heart, or a circle
that's drawn beside a hand with two fingers up. And one fist that's swiped in front of the camera, and one that opens
slowly.

There's no click to back these up, so they're strict: a wave moves the hand and keeps the same side
to the camera, and hands that move while you talk are rarely open, still and square to it first.

Distances are in palm lengths, from the wrist to the middle knuckle, so that it doesn't matter how far away
you sit or how wide the webcam's view is.
"""
from collections import deque, namedtuple

import cv2
import numpy as np

FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
TIPS, PALM = (4, 8, 12, 16, 20), (0, 5, 9, 13, 17)
STRAIGHT = 0.85     # how straight the fingers must be: 1 is perfectly, a fist is about 0.4
SQUARE = 0.65       # how squarely the hand faces the camera while it's held up: 1 is exactly
TURNED = 0.50       # ...and how squarely the other side does afterwards
HOLD = 0.45         # seconds it must be held up first
STILL = 0.5         # how far the wrist may drift meanwhile
TURN = 0.38         # seconds from the last look at one side to the first at the other
CURLED = 0.65       # fingers less straight than this make a fist
CLOSE = 0.31        # seconds from the last look at it open to the first at it closed
GRIP = 0.30         # seconds that the fist must last, or waving with your fingers would count
GRAB = 0.9          # how far the wrist may move meanwhile
BENT = 0.88         # measured beside a head: loosely bent fingers are up to 0.85, straight ones from 0.95
GAP = 0.40          # between the tips of thumb and index finger: apart, measured 0.45 to 1.1
PINCHED = 0.20      # ...and pinched together, measured 0.06 to 0.14
NEAR = 1.2          # a hand this close to where one just was is the same hand
LOST = 0.30         # seconds a hand may go unseen, because it blurs as it turns
WIDTH, HEIGHT = 1280, 720  # pixels, of the whole picture
THICK = np.array((0.138, 0.122, 0.110, 0.101))  # half a finger, from its knuckle to its tip
OUT = np.linspace(-0.55, 1.5, 42, dtype=np.float32)  # how much further out than that its edge can be, in times that

Look = namedtuple("Look", "t x y size side straight up index others gap")
# Of the palm: where it is, how long, how straight its fingers are, how far they reach past the knuckles, and where to
Middle = namedtuple("Middle", "at size straight reach fingers")
Fist = namedtuple("Fist", "at size reach")  # where its middle is in the picture, its size, how far its fingers reach
# Two fists that hold a shirt: when they last did, where, how large they are, and how far they had drifted apart. Also
# if both were seen well, and if one of them looked closed
Held = namedtuple("Held", "when places size drifted both closed")
# A fist that's held up: when it was last there, since when, where, its size, and when it was last seen there
Raised = namedtuple("Raised", "when since at size seen")
# A picture: when it was, the fists in it, a small copy of it, and what has moved in that if a fist was held up
Shown = namedtuple("Shown", "when fists small moved")
# A look at the hand that may hold a card: its palm and its two fingertips in the picture, how long its palm is, how
# many pixels a metre has there, how straight both fingers are, whether they're held up together, and how they lie.
# Once there's a card, also what's true if the hand has only turned: how far the fingertips reach towards the camera,
# how many pixels a metre has, where its points are, and whether it still holds the card. And what the tracker saw
Grip = namedtuple("Grip", "when at tips size near straight together flat lies ahead steady fits holds name points",
                  defaults=(0.0, 0.0, None, True, "", None))
BESIDE = np.stack(np.meshgrid(np.linspace(0.55, 1.35, 9), np.linspace(-0.45, 0.45, 9)), axis=-1).reshape(-1, 2)
WITHIN = np.stack(np.meshgrid(np.linspace(-0.3, 0.3, 7), np.linspace(-0.3, 0.3, 7)), axis=-1).reshape(-1, 2)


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


def same_hand(one, other):
    """Whether it's only one hand that was found twice. Two real ones can touch, but not be in the same place."""
    far = np.linalg.norm(one - other, axis=1)[[0, 5, 9]].mean()
    return far < 0.6 * max(palm_length(one), palm_length(other))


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
    shape = _shape(points, size, look.shape[:2])
    fitted = cv2.ximgproc.guidedFilter(look, shape.astype(np.float32) / 255, max(2, round(0.1 * size)), 60.0)
    fitted = cv2.resize(np.clip((fitted - 0.35) / 0.3, 0, 1), tuple(int(n) for n in high - low))
    person[box] = np.maximum(person[box], fitted)


def _eighths(at):
    """OpenCV can place points this precisely."""
    return np.round(np.float32(at) * 8).astype(np.int32)


def _shape(points, size, large, without=()):
    """A hand, drawn from its points in a picture this large. The fingers with the tips `without` are left out."""
    shape = np.zeros(large, np.uint8)

    def fill(corners):
        cv2.fillConvexPoly(shape, cv2.convexHull(_eighths(corners)), 255, cv2.LINE_AA, 3)

    for start, *_, tip in ((1, 4), *FINGERS):
        for joint in range(start, tip if tip not in without else start):
            cv2.line(shape, *(tuple(map(int, _eighths(points[i]))) for i in (joint, joint + 1)), 255,
                     round(0.22 * size), cv2.LINE_AA, 3)
    arm = (points[0] - points[9]) / (np.linalg.norm(points[0] - points[9]) + 1e-6)
    across = 0.34 * size * np.array([-arm[1], arm[0]])
    wrist = points[0] + across, points[0] - across
    palm = *wrist, *points[[1, 2, 5, 9, 13, 17]]
    fill(palm)
    cv2.polylines(shape, [cv2.convexHull(_eighths(palm))], True, 255, round(0.16 * size), cv2.LINE_AA, 3)
    fill([*wrist, *(corner + 0.5 * size * arm for corner in wrist)])  # the sleeve is in the outline
    return shape


def in_front(frame, flat, corner, wide, spot):
    """Which part of a square in the picture a hand covers, from 0 to 255. Whatever is behind the hand ends there,
    so the fingers that point have to be exact, or else the one that's nearest to this spot."""
    size, points = palm_length(flat), np.float32(flat - corner)
    tips = _pointing(flat) or [min(TIPS, key=lambda tip: np.linalg.norm(flat[tip] - spot))]
    shape = _shape(points, size, (wide, wide), tips)
    fingers = [(tip, *_outline(frame, flat[tip - 3:tip + 1], THICK * size * (1.2 if tip == 4 else 1.0)))
               for tip in tips]
    clearest = max(clear for *_, clear in fingers)
    for tip, line, clear in fingers:
        if clear >= 0.7 * clearest:  # the camera can imagine a second one: measured up to 0.6, real ones from 0.8
            knuckle, joint = points[tip - 3:tip - 1]
            cv2.line(shape, *(tuple(map(int, _eighths(at))) for at in (knuckle, (knuckle + joint) / 2)), 255,
                     round(0.25 * size), cv2.LINE_AA, 3)
            cv2.fillPoly(shape, [_eighths(line - corner)], 255, cv2.LINE_AA, 3)
    return shape


def one_finger(frame, flat, tip):
    """What one finger covers, from 0 to 255, and where the corner of that mask is in the picture."""
    line, _ = _outline(frame, flat[tip - 3:tip + 1], THICK * palm_length(flat))
    corner = np.floor(line.min(axis=0)).astype(int) - 2
    wide, high = np.ceil(line.max(axis=0)).astype(int) + 3 - corner
    mask = np.zeros((high, wide), np.uint8)
    cv2.fillPoly(mask, [_eighths(line - corner)], 255, cv2.LINE_AA, 3)
    return mask, corner


def _outline(frame, joints, half):
    """The outline of a finger, from one side of it over the tip to the other, and how clear its less clear side is,
    from 0 to 1. It's about `half` away from the line through its joints, but each part of it moves to the clearest
    edge nearby, together with those beside it."""
    joints = np.concatenate([[joints[1] + 0.6 * (joints[0] - joints[1])], joints[1:]])
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(joints, axis=0), axis=1))])
    where = np.linspace(0, along[-1], 22)
    middle = np.stack([np.interp(where, along, joints[:, i]) for i in (0, 1)], axis=1).astype(np.float32)
    half = np.interp(where, along, half)
    ahead = np.gradient(cv2.blur(middle, (1, 5), borderType=cv2.BORDER_REPLICATE), axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True) + 1e-6
    out = np.stack([ahead[:, 1], -ahead[:, 0]], axis=1)
    turn = np.linspace(0, np.pi, 17)[1:-1, None]
    out = np.concatenate([out, np.cos(turn) * out[-1] + np.sin(turn) * ahead[-1], -out[::-1]])
    middle = np.concatenate([middle, np.repeat(middle[-1:], len(turn), axis=0), middle[::-1]])
    half = np.concatenate([half, np.full(len(turn), half[-1]), half[::-1]])[:, None]

    low = np.maximum(0, (middle - 3 * half).min(axis=0)).astype(int)
    high = np.minimum(frame.shape[1::-1], (middle + 3 * half).max(axis=0)).astype(int)
    if np.any(high - low < 8):
        return middle + out * half, 0.0
    look = cv2.GaussianBlur(frame[low[1]:high[1], low[0]:high[0]], (0, 0), max(0.8, 0.10 * half.min()))
    at = np.float32(middle[:, None] - low + out[:, None] * (half * (1 + OUT))[..., None])
    look = cv2.remap(look, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    edge = np.minimum(np.abs(np.gradient(look.astype(np.float32), axis=1)).max(axis=2) / 13, 1)
    costs = 0.15 * OUT ** 2 - edge
    # The cheapest way along the finger, if it costs something to get further out or in on the way
    total, ways = costs[0], []
    for cost in costs[1:]:
        way = total + 3 * (OUT[:, None] - OUT) ** 2
        ways.append(way.argmin(axis=1))
        total = way.min(axis=1) + cost
    path = [int(total.argmin())]
    for way in ways[::-1]:
        path.append(int(way[path[-1]]))
    path.reverse()
    moved = cv2.blur(OUT[path][:, None], (1, 5), borderType=cv2.BORDER_REPLICATE)
    clear = edge[np.arange(len(path)), path]
    return middle + out * half * (1 + moved), float(min(clear[:22].mean(), clear[-22:].mean()))


def straightness(points, finger):
    knuckle, *_, tip = finger
    length = sum(np.linalg.norm(points[b] - points[a]) for a, b in zip(finger, finger[1:]))
    return np.linalg.norm(points[tip] - points[knuckle]) / (length + 1e-9)


def reach(flat):
    """How far the fingertips are from the wrist in the picture, compared to the knuckles: less than 1 for a fist, and
    almost 2 for an open hand. It's still right for fists from an odd side, when their depth can't be trusted."""
    away = np.linalg.norm(flat - flat[0], axis=1)
    return away[[8, 12, 16, 20]].mean() / away[[5, 9, 13, 17]].mean()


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
    size = 0.1 if flat is None else float(palm_length(flat)) / WIDTH  # in picture widths, like x and y
    return Look(t, x, y * 9 / 16, size, side, (index + 3 * others) / 4, bool(up), index, others, float(gap))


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
            other = min(others, key=lambda o: apart(o, path[-1]), default=None)
            if other is not None and apart(other, path[-1]) < NEAR:
                path.append(other)
        return path

    @staticmethod
    def _held(path, side, hold=HOLD):
        """Whether the newest look at this path is the end of an open hand held up and still."""
        for look in path:
            if not shows(look, side, SQUARE) or apart(look, path[0]) > STILL:
                return False
            if path[0].t - look.t >= hold:
                return True
        return False


def shows(look, side, squarely):
    """An open hand, fingers up, with this side to the camera."""
    return look.side * side > squarely and look.straight > STRAIGHT and look.up


def apart(one, other):
    return 2 * np.hypot(one.x - other.x, one.y - other.y) / (one.size + other.size)


class FlipDetector(HeldHand):
    """The open hand turns around. Your arm may already move as it begins to turn."""

    HOLD = 0.30  # seconds it must be held up first. Many people don't wait any longer

    def _done(self, path):
        now = path[0]
        way = 1 if now.side > 0 else -1
        return len(path) > 2 and all(shows(look, way, TURNED) for look in path[:2]) and any(
            self._held(path[i:], -way, self.HOLD) for i, look in enumerate(path) if now.t - look.t <= TURN)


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
    STILL, THROWN = 0.7, 1.5  # how far it may drift until it opens, and then: measured 0.6 and 1.1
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
            if look.index > STRAIGHT:
                return False  # you're pointing at something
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
    DRIFT = 1.0  # how far the hand may move until they pinch, because you're still raising it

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


def eye_distance(face):
    """In pixels. Turning your head brings the eyes closer together in the picture, but not the ears as much."""
    return max(np.linalg.norm(face[1] - face[0]), 0.4 * np.linalg.norm(face[5] - face[4]), 1.0)


def beside_eye(hand, face):
    """Where the index and middle finger touch the head beside an eye, in eye distances from it, or
    None."""
    flat = hand[3]
    right, left = face[0], face[1]
    along = (left - right) / (np.linalg.norm(left - right) + 1e-9)
    down = np.array([-along[1], along[0]])
    size = eye_distance(face)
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


def on_forehead(spot, face):
    """Whether these pixels are in the middle of the forehead."""
    right, left = face[0], face[1]
    along = (left - right) / (np.linalg.norm(left - right) + 1e-9)
    away = (spot - (left + right) / 2) / eye_distance(face)
    return abs(away @ along) < 0.5 and 0.42 < away[0] * along[1] - away[1] * along[0] < 1.4


def pointing(flat):
    """The tips of the one or two fingers that a hand points with."""
    return [flat[tip] for tip in _pointing(flat)]


def _pointing(flat):
    """Which ones these are. All others have to be a lot shorter. Which finger is which hardly matters, because
    the camera easily mixes that up in front of a face. Only a thumb has to be as long as a finger, or it really
    is one."""
    middle = flat[list(PALM)].mean(axis=0)
    palm = max(np.linalg.norm(flat[9] - flat[0]), np.linalg.norm(flat[17] - flat[5]), 1.0)
    long = np.linalg.norm(flat[list(TIPS)] - middle, axis=1) / palm
    third, second = np.sort(long)[2:4]
    return [tip for tip, far, least in zip(TIPS, long, (1.05, 0.8, 0.8, 0.8, 0.8))
            if far >= second and far > least and third < 0.8 * far]


class HandAtHead:
    """One hand that rests somewhere at the head: `_spot` says which points of it do. It must have been away first, and
    scratching, tapping or wiping doesn't count."""
    HOLD, AWAY = 0.55, 0.25  # seconds
    MOST, SINCE = 0.60, 0.10  # it's seen in this share of that time, and first within this many seconds
    REST, SWING, SOON = 0.11, 0.10, 0.10  # eye distances from where it rests, and within so many seconds
    STILL, LAST = 0.06, 0.25  # eye distances within that time, during these last seconds: measured up to 0.066, and
    # from 0.074 when you wipe your forehead. If it's more, it only counts a bit later
    NEAR, OLD = 2.0, 2.0  # eye distances from the nose, seconds
    BOTH = 0.12  # seconds with both hands at your head, after which they must be away again

    def __init__(self):
        self.reset()

    def reset(self):
        self.lately = deque()  # (when, the hand's name, its pixels, which of them, how large an eye distance is)
        self.away = self.before = self.both = None
        self.face = None  # yours without a hand in front of it, when it counted
        self.ready = False

    def update(self, t, hands, face):
        """`face` has the pixels of the eyes, nose, mouth and ears, or is None. Returns a hand's name."""
        if face is not None:
            near = self.NEAR * eye_distance(face)
            if all(np.linalg.norm(hand[3] - face[2], axis=1).min() > near for hand in hands.values()):
                self.before = t, face
        # A hand in front of your face shifts where the camera sees it, so where it was before counts too
        faces = [] if face is None else [face]
        if self.before is not None and t - self.before[0] < self.OLD:
            faces.append(self.before[1])
        there = {name: self._spot(hand, faces) for name, hand in hands.items()}
        there = {name: spot for name, spot in there.items() if spot is not None}
        name = next(iter(there), None)
        both = name is not None and self._other(name, hands, faces[0])
        name = None if both else name
        self.lately.append((t, name, hands[name][3], there[name], eye_distance(faces[0])) if name
                           else (t, None, None, None, None))
        while len(self.lately) > 2 and t - self.lately[1][0] >= self.HOLD - 1e-6:
            self.lately.popleft()
        if both:  # you're holding your head, or you put on headphones. One hand may stay there a bit longer
            self.both, self.away = t if self.both is None else self.both, None
            self.ready = self.ready and t - self.both < self.BOTH
            return None
        self.both = None
        if name is None:  # a moment without it can be a mistake
            self.away = t if self.away is None else self.away
            self.ready = self.ready or t - self.away >= self.AWAY
            return None
        self.away = None
        if self.ready and t - self.lately[0][0] >= self.HOLD - 1e-6 and self._rests():
            self.reset()
            self.face = faces[-1]
            return name
        return None

    def _other(self, name, hands, face):
        """Whether your other hand is at your head too. Sometimes the camera sees the same hand twice."""
        middle, size = hands[name][3].mean(axis=0), eye_distance(face)
        return any(np.linalg.norm(hand[3] - face[2], axis=1).min() < self.NEAR * size
                   and np.linalg.norm(hand[3].mean(axis=0) - middle) > 1.5 * size
                   for other, hand in hands.items() if other != name)

    def _rests(self):
        times, flats, which, sizes = zip(*((t, *rest) for t, name, *rest in self.lately if name))
        times, size = np.array(times), np.median(sizes)
        spots = np.array([flat[one].mean(axis=0) for flat, one in zip(flats, which)])
        calm = np.linalg.norm(spots - np.median(spots, axis=0), axis=1) < self.REST * size
        if calm.sum() < self.MOST * len(self.lately) or times[0] > self.lately[0][0] + self.SINCE:
            return False
        moved = []  # within a tenth of a second, a finger that scratches has gone to the other side
        about = max(0.45 * self.SOON, 0.55 * np.median(np.diff([t for t, *_ in self.lately])))  # if they come slowly
        for i in range(1, len(times)):
            far = np.abs(times[:i] - (times[i] - self.SOON))
            if far.min() < about:  # where the same finger was then
                there = flats[far.argmin()][which[i]].mean(axis=0)
                moved.append((times[i], np.linalg.norm(spots[i] - there)))
        last = [far for t, far in moved if t > times[-1] - self.LAST]
        return len(last) > 1 and np.median([far for _, far in moved]) < self.SWING * size \
            and np.median(last) < self.STILL * size


class ForeheadDetector(HandAtHead):
    """A fingertip on the middle of the forehead."""

    def _spot(self, hand, faces):
        flat = hand[3]
        return next(([tip] for tip in _pointing(flat) if any(on_forehead(flat[tip], face) for face in faces)), None)


def in_line(points):
    """How straight it goes from the wrist to the tips of the index, middle and ring finger, up to 1. Fingers that are
    only a little curved already make a difference."""
    chains = points[[[0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16]]]
    whole = np.linalg.norm(np.diff(chains, axis=1), axis=2).sum(axis=1)
    return np.mean(np.linalg.norm(chains[:, -1] - chains[:, 0], axis=1) / (whole + 1e-9))


def flat_hand(points, flat):
    """Either it's in line from the wrist to the fingertips, or it's bent at the knuckles, by up to 60 degrees, and the
    fingers are straight: most people salute like that. Around headphones or in your hair it's bent more, or the
    fingers are curved."""
    if in_line(flat) > 0.955 and in_line(points) > 0.885:
        return True
    fingers = np.array(FINGERS[:3])
    palm = points[fingers[:, 0]].mean(axis=0) - points[0]
    along = points[fingers[:, 3]].mean(axis=0) - points[fingers[:, 0]].mean(axis=0)
    straight, seen = (np.mean([straightness(shape, finger) for finger in fingers]) for shape in (points, flat))
    return palm @ along > 0.47 * np.linalg.norm(palm) * np.linalg.norm(along) and straight > 0.96 and seen > 0.98


def salutes(hand, face):
    """Whether it's a flat hand with its fingertips near the outer end of an eyebrow, and the wrist further out. A head
    that rests on a hand has the wrist below the fingers, and at headphones or in your hair they're curved."""
    points, flat = hand[0], hand[3]
    right, left = face[0], face[1]
    along = (left - right) / (np.linalg.norm(left - right) + 1e-9)
    side, eye = (1, left) if (flat[0] - (left + right) / 2) @ along > 0 else (-1, right)

    def seen(spot):  # how far out from the eye and above it
        x, y = (spot - eye) / eye_distance(face)
        return side * (x * along[0] + y * along[1]), x * along[1] - y * along[0]
    (out, up), (wrist_out, wrist_up) = seen(flat[[8, 12]].mean(axis=0)), seen(flat[0])
    return -0.1 < out < 1.6 and -0.7 < up < 1.6 and wrist_out > out + 0.82 and wrist_up < up + 0.5 \
        and flat_hand(points, flat)


class SaluteDetector(HandAtHead):
    """A flat hand at the eyebrow."""
    # In a dark room the camera doesn't see this hand as clearly as a finger
    HOLD, REST, SWING, STILL = 0.45, 0.30, 0.14, 0.14

    def _spot(self, hand, faces):
        return list(range(21)) if any(salutes(hand, face) for face in faces) else None


class PullDetector:
    """Both hands pinch right beside each other, as if they hold a rubber band, and pull it apart."""

    PINCHED = 0.30  # between the tips of thumb and index finger: measured up to 0.21
    CLOSE, APART = 0.8, 2.2  # between the hands: held together 0.2 to 0.4, pulled 3.6 to 5.4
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


class PunchDetector:
    """A fist punches into the palm of the other hand, and stays there. On its way it's mostly too blurred to be
    recognised, and then the hands hide each other. Then the pictures tell: beside the open hand there's suddenly
    something that looks like a hand too."""

    FIST, OPEN, DIFFERENT = 0.90, 0.86, 0.07  # how straight the fingers are: measured 0.5 to 0.73, and from 0.87
    CLAP = 0.87  # that plus how far they reach: up to 0.82 for a fist, and from 0.88 for an open hand from the front
    APART, TOGETHER = 2.0, 1.3  # between the middles of the hands: measured from 2.3, and up to 1.1
    HOLD, LATE = 0.10, 0.60  # seconds they're seen like that first, and after that until it counts, at most
    STAY, SOON = 0.10, 0.35  # seconds that they've been together when it counts
    FAST = 5.0  # palm lengths a second: measured from 7, and up to 4 when a fist is only put down in a palm
    ASIDE = 1.0  # how far the open hand may go out of the way
    ALONG = 35  # degrees from where its fingers point: there you'd see the open hand itself
    SMALL = 160, 90  # pixels of the pictures to compare
    CHANGED = 9.0  # how much the place beside it changes, from 0 to 255: from 12, and without a punch up to 7
    ALIKE = 0.10  # how much more it looks like a hand than before: mostly from 0.2. Others are up to 0.1
    STEADY = 0.35  # how much of that change may still go on
    COVERED = 0.8  # a hand this close to where the open one was is still that one, and not the fist

    def __init__(self):
        self.reset()

    def reset(self):
        self.past = deque()  # (time, the middles of the hands, small picture)

    def update(self, t, hands, frame):
        """Returns the name of one of the hands, the fist if it's seen, or None."""
        while self.past and t - self.past[0][0] > 1.2:
            self.past.popleft()
        middles = {name: self._middle(t, hand) for name, hand in hands.items()}
        small = cv2.resize(frame, self.SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)
        self.past.append((t, list(middles.values()), small))
        if not self._punched(t):
            return None
        self.reset()
        return min(middles, key=lambda name: middles[name].straight)

    def _middle(self, t, hand):
        scale, fingers = self.SMALL[0] / WIDTH, hand[3][9] - hand[3][0]
        return Middle(hand[3][[0, 5, 9, 13, 17]].mean(axis=0) * scale, palm_length(hand[3]) * scale,
                      look_at(t, *hand).straight, np.mean(past_knuckles(hand[0])),
                      fingers / (np.linalg.norm(fingers) + 1e-6))

    @staticmethod
    def _way(one, other):
        return 2 * (other.at - one.at) / (one.size + other.size)

    def _far(self, one, other):
        return float(np.linalg.norm(self._way(one, other)))

    def _punched(self, t):
        begun = self._start(t)
        if begun is None or len(self.past) - begun[0] < 3:
            return False
        start, fist, palm = begun
        past = list(self.past)[start:]
        palms, ways = self._follow(past, fist, palm)
        if not any(hand is palms[-1] for hand in past[-1][1]) or not self._stays(palm, palms[-1], fist):
            return False
        pictures = np.stack([small for _, _, small in past])
        pictures -= np.median((pictures - pictures[-1])[:, ::4, ::4], axis=(1, 2), keepdims=True)  # the light changes
        if ways[-1][0] == len(past) - 1:
            met, gap = self._together(ways)
        else:  # only the open hand is recognised now
            met, gap = self._appeared(pictures, palms, fist)
        if met is None or met > len(past) - 2 or not self.STAY <= t - past[met][0] <= self.SOON:
            return False
        left, far = self._left(start, pictures, fist, palm)
        return self._far(palms[met], palms[-1]) < 0.5 and far - gap >= self.FAST * (past[met][0] - left)

    def _start(self, t):
        """Which entry of the past shows a fist and an open hand apart for the last time, and these two. Or None."""
        past = list(self.past)
        for i in range(len(past) - 1, -1, -1):
            when, hands, _ = past[i]
            if t - when > self.LATE:
                return None
            if len(hands) == 2 and self._far(*hands) >= self.APART:
                both = [(then, *sorted(pair, key=lambda hand: hand.straight)) for then, pair, _ in past[:i + 1]
                        if when - then < 0.45 and len(pair) == 2]
                ready = [palm.straight > self.OPEN and fist.straight + fist.reach < self.CLAP
                         and fist.straight < min(self.FIST, palm.straight - self.DIFFERENT) for _, fist, palm in both]
                if when - both[0][0] < self.HOLD or np.mean(ready) < 0.5:
                    return None
                # A fist that blurs can look open, so the last clear moment tells which is which
                _, fist, palm = [pair for pair, clear in zip(both, ready) if clear][-1]
                return i, *min((hands, hands[::-1]),
                               key=lambda two: self._far(two[0], fist) + self._far(two[1], palm))
        return None

    def _follow(self, past, fist, palm):
        """Where the open hand is each time, or was last, and the ways from there to the other when both are seen."""
        palms, ways = [], []
        for i, (_, hands, _) in enumerate(past):
            if len(hands) == 2:
                near, away = sorted(hands, key=lambda hand: self._far(hand, palm))
                if self._far(near, palm) < 0.5 and self._far(away, palm) > 1.0:
                    other, palm = away, near
                else:
                    other, palm = sorted(hands, key=lambda hand: hand.straight)
                ways.append((i, self._way(palm, other)))
            elif hands:  # its fingers may look bent now, because the fist covers a part of them
                far = self._far(hands[0], palm)
                if far < self.COVERED or hands[0].straight > self.OPEN and far < self._far(hands[0], fist):
                    palm = hands[0]
            palms.append(palm)
        return palms, ways

    def _stays(self, palm, now, fist):
        """Whether the open hand is about where it was, or a part of the way closer to the fist. That can only be
        beside it."""
        (x, y), far = self._way(palm, fist), self._far(palm, fist)
        ahead, aside = (now.at - palm.at) @ np.array([[x, -y], [y, x]]) / (palm.size * far)
        return -self.ASIDE < ahead < 0.6 * far and abs(aside) < self.ASIDE \
            and now.fingers @ self._way(now, fist) < np.cos(np.radians(self.ALONG)) * self._far(now, fist)

    def _together(self, ways):
        """Since which picture they've been beside each other, and how far apart they were then."""
        now = ways[-1][1]
        if np.linalg.norm(now) > self.TOGETHER:
            return None, None
        return next((i, np.linalg.norm(there)) for i, there in ways  # neither goes on past the other
                    if all(np.linalg.norm(way - now) < 0.5 for when, way in ways if when >= i))

    def _appeared(self, pictures, palms, fist):
        """The same when the fist isn't recognised: since when there has been a hand beside the open one."""
        beside = np.stack([self._place(picture, palm, fist.at, BESIDE) for picture, palm in zip(pictures, palms)])
        change = np.abs(beside - beside[-1]).mean(axis=(1, 2))
        there = np.abs(self._place(pictures[0], palms[-1], fist.at, BESIDE) - beside[-1]).mean()
        if min(change[0], there) < self.CHANGED or there < 0.4 * change[0]:  # it's only in front of something else
            return None, None
        colours = np.stack([np.median(self._place(picture, hand, there.at, WITHIN), axis=0) for picture, hand, there in
                            ((pictures[-1], palms[-1], fist), (pictures[0], fist, palms[0]))])
        was, now = (np.abs(place - colours[:, None]).mean(axis=(1, 2)) for place in (beside[0], beside[-1]))
        if max((was - now) / (was + 4)) < self.ALIKE:
            return None, None
        return np.flatnonzero(change > self.STEADY * change[0])[-1] + 1, 0.9

    @staticmethod
    def _place(picture, hand, towards, spots):
        """The colours at these spots, in palm lengths from the middle of a hand towards there and across."""
        way = towards - hand.at
        x, y = hand.size * way / (np.linalg.norm(way) + 1e-6)
        spots = np.float32(hand.at + spots @ np.array([[x, y], [-y, x]]))
        return cv2.remap(picture, spots[None], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]

    def _left(self, start, pictures, fist, palm):
        """When the fist started, and how far from the open hand: as it was recognised, or else from the pictures."""
        past, far = list(self.past), self._far(fist, palm)
        when = past[start][0]
        seen = [(then, self._far(*hands)) for then, hands, _ in past[:start + 1]
                if len(hands) == 2 and when - then < 0.8]
        most = max(distance for _, distance in seen)
        if most > far + 0.3:
            return max(then for then, distance in seen if distance > most - 0.3), most
        places = np.stack([self._place(picture, fist, palm.at, WITHIN) for picture in pictures])
        gone = np.abs(places - places[0]).mean(axis=(1, 2))
        if gone[-1] > self.CHANGED:
            when = past[start + np.flatnonzero(gone <= 0.3 * gone[-1])[-1]][0]
        return when, far


class PalmsDetector:
    """Both open palms are held up to the camera for a moment. They must have been away first."""

    HOLD, AWAY, STILL = 0.55, 0.25, 0.6  # seconds, seconds, palm lengths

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
                or apart(*looks) < NEAR:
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


def past_knuckles(points):
    """How far each fingertip reaches past its knuckle, away from the wrist, in palm lengths. It's below 0 for a
    finger that's folded onto the palm, even if the finger itself is almost straight."""
    palm = points[9] - points[0]
    return [(points[finger[-1]] - points[finger[0]]) @ palm / (palm @ palm) for finger in FINGERS]


def web_sign(points, *_):
    """The middle two fingers are folded onto the palm, and the index and little finger aren't. The thumb can be
    anywhere."""
    index, middle, ring, little = past_knuckles(points)
    folded = max(middle, ring)
    return folded < -0.10 and min(index, little) - folded > 0.30  # measured: 0.39 or more, and up to 0.20 for others


def sling_ring(points):
    """2 if the index and middle finger are out and the other two are folded, like a hand with a sling ring. 0 if the
    hand is open. Else 1, for example when the fingers point at the camera, because then nobody can see them well."""
    index, middle, ring, little = past_knuckles(points)
    if (index + middle) / 2 > 0.40 and (ring + little) / 2 < min(0.20, (index + middle) / 2 - 0.35):
        return 2
    return 0 if min(index, middle, ring, little) > 0.30 else 1


def three_fingers(points, x, y, flat):
    """The thumb, index and middle finger are out, and the other two are folded. The thumb has to be out in the picture
    too: with two fingers at the temple, its depth is often wrong. Measured: 1.6 or more, and up to 0.8 for that."""
    in_space, in_picture = (np.linalg.norm(where[4] - where[17]) / (np.linalg.norm(where[5] - where[17]) + 1e-9)
                            for where in (points, flat))
    return bool(sling_ring(points) == 2 and in_space > 1.35 and in_picture > 1.2)


class SignDetector:
    """One hand holds a sign for a moment. It must have been away first. `sign` tells whether a hand shows it, and it
    counts after `hold` seconds."""

    AWAY, STILL = 0.25, 0.8  # seconds, palm lengths

    def __init__(self, sign, hold=0.40):
        self.sign, self.hold = sign, hold
        self.reset()

    def reset(self):
        self.away = self.since = self.where = None
        self.ready = False

    def update(self, t, hands):
        """Returns the name of the hand, or None."""
        looks = {name: look_at(t, *hand) for name, hand in hands.items() if self.sign(*hand)}
        if not looks:
            self.away = t if self.away is None else self.away  # a frame or two can be a mistake
            if t - self.away >= self.AWAY:
                self.since, self.ready = None, True
            return None
        self.away = None
        name = min(looks, key=lambda name: apart(looks[name], self.where) if self.where else 0)
        if self.since is None or apart(looks[name], self.where) > self.STILL:
            self.since, self.where = t, looks[name]
        if self.ready and t - self.since >= self.hold:
            self.reset()
            return name
        return None


class RingDetector:
    """One hand holds up two fingers, as if it wears a sling ring, and two fingers of the other one draw a circle."""

    ROUNDS = 1.0, 1.25  # how often they have to go round: when it's surely two fingers, and when that's hard to see
    SMALLEST = 0.55, 0.72  # ...the radius, in palm lengths
    UNEVEN = 0.20, 0.13  # ...and how much that may vary, in shares of it
    LARGEST, FLAT = 5.0, 2.0  # palm lengths, and how many times as wide as high it may be
    TIMES = np.geomspace(3.2, 0.5, 10)  # seconds that it may take
    LOST, FAR = 0.28, 2.6  # seconds a hand may go unseen, and palm lengths that it may move meanwhile
    LOOKS = 7  # it has to be seen this often
    HOLDS, CALM = 0.6, 0.5  # how often the other hand shows two fingers, and how far it may move: in palm lengths, or
    # compared to the circle

    def __init__(self):
        self.circle = None  # what was drawn: its middle, its radius, 1 if clockwise or else -1, the fingers' angle
        self.reset()

    def reset(self):
        self.paths = []  # for each hand: when, fingertips, knuckles, which way it points, palm length, `sling_ring`

    def update(self, t, hands):
        """Returns the name of the hand that drew a circle. It's then in `circle`, in pixels."""
        looks, seen = {}, {}
        for name, (points, _, _, flat) in hands.items():
            palm = palm_length(flat)
            looks[name] = np.array([t, *flat[[8, 12]].mean(axis=0), *flat[[5, 9]].mean(axis=0),
                                    *(flat[9] - flat[0]) / palm, palm, sling_ring(points)])
        old = [path for path in self.paths if t - path[-1][0] < self.LOST]
        # The two that are closest to each other belong together, and then the others: one of the hands holds still
        for far, name, i in sorted((np.linalg.norm(look[1:3] - path[-1][1:3]) / look[7], name, i)
                                   for name, look in looks.items() for i, path in enumerate(old)):
            if far < self.FAR and name not in seen and not any(old[i] is path for path in seen.values()):
                seen[name] = old[i]
        for name, look in looks.items():
            if name not in seen:
                seen[name] = deque()
                old.append(seen[name])
            seen[name].append(look)
            while t - seen[name][0][0] > self.TIMES[0]:
                seen[name].popleft()
        self.paths = old
        for name, path in seen.items():
            others = [np.array(other) for other in self.paths if other is not path]
            if any(np.any(other[:, 8] == 2) for other in others):
                circle = self._circle(np.array(path), others)
                if circle is not None:
                    self.reset()
                    self.circle = circle
                    return name
        return None

    def _circle(self, path, others):
        """What this hand has drawn while one of the others held up two fingers, or None."""
        times, palm, last = path[:, 0], np.median(path[:, 7]), None
        way = np.append(0, np.cumsum(np.linalg.norm(np.diff(path[:, 1:3], axis=0), axis=1)))
        for seconds in self.TIMES:
            first = int(np.searchsorted(times, times[-1] - seconds))
            part = path[first:]
            if len(part) < self.LOOKS or way[-1] - way[first] < 5 * self.ROUNDS[0] * self.SMALLEST[0] * palm:
                return None  # it can't have gone round
            unsure = int(np.mean(part[:, 8] == 2) <= 0.5)
            across, down = part[:, 5:7].mean(axis=0)
            if first == last or np.mean(part[:, 8] == 0) > 0.35 or (unsure and abs(across) > 0.5 and down > -0.15):
                continue  # a hand that lies on its side is rolling
            last = first
            for spots in part[:, 1:3], part[:, 3:5]:  # the knuckles are easier to see, but they can move less
                circle = self._fit(spots, palm, unsure)
                if circle is not None and any(self._holds(other, part, circle[2]) for other in others):
                    x, y = np.add(circle[:2], (part[:, 1:3] - spots).mean(axis=0))
                    return x, y, *circle[2:]
        return None

    def _holds(self, other, part, radius):
        """Whether this other hand has held up two fingers while that part of a path was drawn."""
        during = other[other[:, 0] >= part[0, 0] - 1e-6]
        if len(during) < max(3, 0.5 * len(part)) or np.mean(during[:, 8] == 2) < self.HOLDS:
            return False
        away = np.linalg.norm(during[:, 1:3] - np.median(during[:, 1:3], axis=0), axis=1)
        return np.percentile(away, 80) < self.CALM * max(np.median(during[:, 7]), radius)

    def _fit(self, spots, palm, unsure):
        """The circle that goes through these spots, or None. It may look like an oval, because you see it from the
        side."""
        middle = spots.mean(axis=0)
        wide, ways = np.linalg.eigh(np.cov((spots - middle).T))
        wide = np.sqrt(np.maximum(wide, 1e-6))
        if wide[1] > self.FLAT * wide[0]:
            return None
        round_ = (spots - middle) @ ways / wide
        near = np.column_stack([2 * round_, np.ones(len(round_))])
        off = np.linalg.lstsq(near, (round_ ** 2).sum(axis=1), rcond=None)[0][:2]  # most looks can be on one side
        round_, middle = round_ - off, middle + ways @ (off * wide)
        far = np.linalg.norm(round_, axis=1)
        radius = far.mean() * np.sqrt(wide.prod())
        if (not self.SMALLEST[unsure] * palm < radius < self.LARGEST * palm
                or far.std() > self.UNEVEN[unsure] * far.mean()):
            return None
        angles = np.arctan2(round_[:, 1], round_[:, 0]) * np.sign(np.linalg.det(ways))
        turns = (np.diff(angles) + np.pi) % (2 * np.pi) - np.pi
        turned, most = abs(turns.sum()), np.abs(turns).max()
        if turned < self.ROUNDS[unsure] * 2 * np.pi or turned < 0.85 * np.abs(turns).sum() or most > 2.6:
            return None
        x, y = spots[-1] - middle
        return *middle, radius, int(np.sign(turns.sum())), float(np.arctan2(y, x))


def turned_by(before, now):
    """How far a hand has turned in the picture, clockwise in radians, how much larger it is than before, and how much
    of it doesn't fit after that, compared to its size. `now` can also be many looks at it."""
    before, now = (np.asarray(flat) @ (1, 1j) for flat in (before, now))
    before, now = before - before.mean(), now - now.mean(axis=-1, keepdims=True)
    move = now @ before.conj() / (np.linalg.norm(before) ** 2 + 1e-6)
    left = np.linalg.norm(now - move[..., None] * before, axis=-1) / (np.linalg.norm(now, axis=-1) + 1e-6)
    return np.angle(move), np.abs(move), left


class TurningHand:
    """A hand that's held in the air: where its palm is, and how far it has turned without turning back. A hand that
    turns a doorknob turns about its middle or its wrist. One that waves turns about its elbow, so it also moves."""

    TAKES, BACK = 2.5, 15  # seconds for all of it, and degrees that it may turn back on the way
    SLOW = 0.45  # seconds that a turn takes at least, or it's a wave. It may be quicker if the hand was still before:
    HELD, CALM, REST = 0.25, 9, 0.25  # seconds in which it turned less than this, and moved less
    ABOUT = 1.15  # how far from its middle the point is that it turns about: measured up to 1.0. An elbow is at 3.5
    LARGER, OTHER = 1.4, 0.36  # how much it may grow or shrink, and change its shape: measured 1.3 and 0.24
    OPEN = 0.15  # how far its last two fingers reach past the knuckles: measured from 0.47, and folded up to 0.04

    def __init__(self, t, points, flat):
        self.past, self.flat, self.angle = deque(), flat, 0.0  # since it's in the picture
        self.counted = -1.0  # when it did the last time. The next turn has to begin after that
        self.update(t, points, flat)

    def away(self, flat):
        """How far another look at a hand is from where this one was, in pixels."""
        return np.linalg.norm(flat[list(PALM)].mean(axis=0) - self.at)

    def follow(self, flat):
        """Only where it is now, and how far it has turned. `flat` are its points in the picture."""
        self.angle += turned_by(self.flat, flat)[0]
        self.flat, self.at, self.size = flat, flat[list(PALM)].mean(axis=0), palm_length(flat)

    def update(self, t, points, flat):
        """`turned` is how far it has turned like that, in radians. Less than 0 is anticlockwise."""
        self.follow(flat)
        self.seen = t
        angle, inside = np.degrees(self.angle), 0 < self.at[0] < WIDTH and 0 < self.at[1] < HEIGHT
        self.past.append((t, angle, self.at, flat, self._still(t, angle, self.at),
                          inside and np.mean(past_knuckles(points)[2:]) > self.OPEN))
        while t - self.past[0][0] > self.TAKES + self.HELD:
            self.past.popleft()
        times, angles, places, flats, still, good = map(np.array, zip(*self.past))
        self.turned, self.since = 0.0, t
        for way in (1, -1):
            for start in self._begins(way * angles, times, still):
                far = way * (angles[-1] - angles[start])
                moved = np.linalg.norm(self.at - places[start]) / self.size
                if (far <= abs(np.degrees(self.turned))
                        or moved > 0.15 + 2 * self.ABOUT * np.sin(np.radians(min(far, 180)) / 2)):
                    continue
                before = np.searchsorted(times, times[start] - self.HELD - 1e-3)
                _, larger, other = turned_by(flats[start], flats[before:])  # it looks the same all the time
                fits = good[before:] & (1 / self.LARGER < larger) & (larger < self.LARGER) & (other < self.OTHER)
                while_still, fits = fits[:start - before], fits[start - before:]
                if (fits[0] and fits[-1] and fits.mean() > 0.8
                        and (still[start] and while_still.mean() > 0.8
                             or t - times[start] > self.SLOW * min(1, far / TwistDetector.TURNS))):
                    self.turned, self.since = way * np.radians(far), times[start]

    def _still(self, *now):
        """Whether it has been still until now."""
        times, angles, places = zip(*(look[:3] for look in self.past if now[0] - look[0] < self.HELD + 1e-3), now)
        return bool(now[0] - times[0] > 0.8 * self.HELD - 1e-3 and np.ptp(angles) < self.CALM
                    and np.linalg.norm(np.ptp(np.array(places), axis=0)) < self.REST * self.size)

    def _begins(self, angles, times, still):
        """The pictures of the past that a turn in this direction can have begun with: where it was turned back
        furthest, and when it was still for the last time."""
        back = angles - np.minimum.accumulate(angles[::-1])[::-1]  # how far it turned back after each picture
        first = max(np.nonzero(back > self.BACK)[0][-1:], default=-1) + 1
        first = max(first, int(np.searchsorted(times, times[-1] - self.TAKES)))
        yield first + int(np.nonzero(angles[first:] <= angles[first:].min() + 2)[0][-1])
        yield from first + np.nonzero(still[first:])[0][-1:]


class TwistDetector:
    """A hand that's held up open and turns, as if it held a doorknob."""

    TURNS = 50  # degrees
    SEEN = 0.7  # of the pictures meanwhile, at least. Else a wave in the dark can lack its way back

    def __init__(self):
        self.reset()

    def reset(self):
        self.hands, self.times = [], deque(maxlen=200)  # and when there were pictures

    def update(self, t, hands):
        """Returns the name of the hand, or None. Its own `TurningHand` comes first in `hands` then."""
        self.times.append(t)
        self.hands = [hand for hand in self.hands if t - hand.seen <= LOST]
        free, done = list(self.hands), None
        for name, (points, _, _, flat) in hands.items():
            same = min(free, key=lambda hand: hand.away(flat), default=None)
            if same is None or same.away(flat) > NEAR * same.size:
                self.hands.append(TurningHand(t, points, flat))
                continue
            free.remove(same)
            same.update(t, points, flat)
            if np.degrees(abs(same.turned)) >= self.TURNS and same.since > same.counted and self._saw(same):
                done, same.counted = name, t
                self.hands.remove(same)
                self.hands.insert(0, same)
        return done

    def _saw(self, hand):
        """Whether the hand was seen most of the time while it turned."""
        return sum(look[0] >= hand.since for look in hand.past) > self.SEEN * sum(t >= hand.since for t in self.times)


class CrossDetector:
    """Both fists are held up with the forearms crossed in front of your chest, like an X. From the front, fists are
    hard to recognise, and often only one of them is. So it's enough that both have been seen in the last moments,
    and that they lean away from each other just as much as they do when the forearms cross."""

    LEAN, UP = 0.25, 0.10  # palm lengths to the side and up, from the wrist to the middle knuckle
    HOLD, LAST = 0.35, 0.60  # seconds that each must be held still, and how far back to look for it
    SEEN = 0.25  # seconds between the first and the last time that it was seen meanwhile
    SHARE = 0.15  # of the pictures since then that show it: often it's more than half, but not always
    STILL, MOSTLY = 0.7, 0.7  # how far it may drift meanwhile, and how often that must be true
    APART = 1.0, 6.8  # between the knuckles of both: measured from 1.9 to 6.5, because fists look too small
    MEET = -0.2, 4.2  # how far behind the wrists the forearms cross: from 1.3 to 3.6, but from 8 when you cheer
    LEVEL = 1.6  # how much higher one may be
    REACH = 0.97  # of the fingers: up to 0.92, from 1.03 around headphones and 1.07 when you hug yourself
    AWAY = 0.50  # seconds that they weren't crossed before

    def __init__(self):
        self.heart = None  # where the forearms crossed when it counted, in pixels
        self.reset()

    def reset(self):
        self.past = deque()  # (time, hands that lean to the left, those to the right)
        self.since, self.ready = None, False

    def update(self, t, hands):
        """Returns the name of one of the hands, or None."""
        while self.past and t - self.past[0][0] > self.LAST:
            self.past.popleft()
        leaning = [], []
        for *_, flat in hands.values():
            size = palm_length(flat)
            right, down = (flat[9] - flat[0]) / size
            if abs(right) >= self.LEAN and down <= -self.UP:
                leaning[int(right > 0)].append((t, flat[0], flat[9], size, reach(flat)))
        self.past.append((t, *leaning))
        crossing = self._crossing(t)
        if crossing is None:
            self.since = t if self.since is None else self.since
            self.ready = self.ready or t - self.since >= self.AWAY
            return None
        self.since = None
        if not self.ready:
            return None
        self.reset()
        self.heart = crossing
        return next(iter(hands), "Right")

    def _held(self, t, side):
        """The wrist, knuckle, size and reach of the fist that leans to this side and is held still, or None."""
        seen = [look for entry in self.past for look in entry[side]]
        if not seen:
            return None
        size = np.median([look[3] for look in seen])
        last = np.median([look[2] for look in seen[-3:]], axis=0)
        still = [look for look in seen if np.linalg.norm(look[2] - last) < self.STILL * size]
        since = sum(look[0] >= still[0][0] for look in seen) if still else 0
        if (len(still) < max(2, self.SHARE * len(self.past), self.MOSTLY * since)
                or t - still[0][0] < self.HOLD or still[-1][0] - still[0][0] < self.SEEN):
            return None
        return [np.median(values, axis=0) for values in list(zip(*still))[1:]]

    def _crossing(self, t):
        """Where the forearms cross, in pixels, or None."""
        one, other = self._held(t, 1), self._held(t, 2)
        if one is None or other is None or one[1][0] > other[1][0]:
            return None
        (wrist, knuckle, size, far), (wrist2, knuckle2, size2, far2) = one, other
        ways = [(end - start) / np.linalg.norm(end - start) for start, end in ((wrist, knuckle), (wrist2, knuckle2))]
        palm = (size + size2) / 2
        meet = np.linalg.solve(np.transpose([-ways[0], ways[1]]), wrist2 - wrist) / palm
        fits = (self.APART[0] < np.linalg.norm(knuckle2 - knuckle) / palm < self.APART[1]
                and self.MEET[0] < meet.min() and meet.max() < self.MEET[1]
                and abs(knuckle2[1] - knuckle[1]) < self.LEVEL * palm
                and min(size, size2) > 0.5 * max(size, size2) and (far + far2) / 2 < self.REACH)
        return wrist - ways[0] * meet[0] * palm if fits else None


class HeartDetector:
    """Both hands make a heart: at the top the index fingers bend down to each other, and below them the thumbs meet.
    Where hands touch, one of them often gets lost. So it's enough to see both of them for a moment, if the one that's
    left stays where it was."""

    APART = 1.5, 3.2  # palm lengths between the wrists: measured from 2.0 to 3.2
    MEET = 1.35  # between the index fingers' tips, and between those of the thumbs: up to 1.3 where they touch
    BOTH_APART = 3.85  # the wrists and the thumbs together. It's more if only the fingertips touch, like a roof
    # How much lower the thumbs meet than the index fingers. It's less if only the backs of the hands can be seen, but
    # that looks just like two hands that hold something small
    BELOW = 0.15, 1.7
    BENT = -0.32  # the index fingers' tips aren't higher than their knuckles by more than this, or they only point up
    LEAN = 0.25  # how far each hand leans to the other one, from the wrist to the middle knuckle
    # Hands around a cup look nearly the same. So if the thumbs aren't lower than the first of these numbers, at least
    # one index finger has to bend down by the second one, and the hands have to lean as far as the third one
    CUP = 0.62, 0.12, 0.50
    LEVEL = 1.0  # how much higher one wrist may be
    ALIKE = 0.6  # how large the smaller hand must look, compared to the other one: both are equally far away
    HOLD, LAST = 0.45, 0.75  # seconds that it's held, and how far back to look for it
    BOTH, SHARE = 4, 0.7  # pictures that show the heart, and how much of all since then has to fit
    STILL = 0.45  # how far the heart may drift meanwhile
    SAME = 0.55, 1.2  # how far the palm of the hand that's left may be from where it was, and its two tips
    AWAY = 0.50  # seconds without it before

    def __init__(self):
        self.heart = None  # its middle when it counted, in pixels
        self.reset()

    def reset(self):
        self.past = deque()  # (time, each hand in pixels, middle and palm length of the heart or None)
        self.since, self.ready = None, False

    def update(self, t, hands):
        """Returns the name of one of the hands, or None."""
        while self.past and t - self.past[0][0] > self.LAST:
            self.past.popleft()
        flats = [flat for *_, flat in hands.values()]
        self.past.append((t, flats, self._shape(flats)))
        hearts = [(when, pair, *shape) for when, pair, shape in self.past if shape]
        if not hearts:
            self.since = t if self.since is None else self.since
            self.ready = self.ready or t - self.since >= self.AWAY
            return None
        self.since = None
        if not self.ready or t - hearts[0][0] < self.HOLD or len(hearts) < self.BOTH or not flats:
            return None
        size = np.median([size for *_, size in hearts])
        middle = np.median([spot for _, _, spot, _ in hearts], axis=0)
        still = [np.linalg.norm(spot - middle) < self.STILL * size for _, _, spot, _ in hearts]
        usual = [np.median([pair[i] for _, pair, *_ in hearts], axis=0) for i in (0, 1)]
        since = [(pair, shape) for when, pair, shape in self.past if when >= hearts[0][0]]
        fit = [shape is not None or len(pair) == 1 and self._same(pair[0], usual, size) for pair, shape in since]
        if sum(still) < max(self.BOTH, self.SHARE * len(still)):
            return None
        if sum(fit) < self.SHARE * len(fit) or not any(fit[-2:]):
            return None
        self.reset()
        self.heart = middle
        return next(iter(hands))

    @staticmethod
    def _far(one, other):
        """How far two hands are apart in pixels: their palms, and the tips of the thumbs and index fingers."""
        far = np.linalg.norm(one - other, axis=1)
        return far[[0, 5, 9]].mean(), far[[4, 8]].mean()

    def _same(self, flat, usual, size):
        """Whether the only hand that's left is still where it was in the heart."""
        return any(palm < self.SAME[0] * size and tips < self.SAME[1] * size
                   for palm, tips in (self._far(flat, hand) for hand in usual))

    def _shape(self, flats):
        """The middle and the palm length of the heart that both hands make, or None. Sorts them from left to right."""
        if len(flats) != 2:
            return None
        flats.sort(key=lambda flat: flat[list(PALM), 0].mean())
        one, other = flats
        sizes = palm_length(one), palm_length(other)
        size = sum(sizes) / 2
        tips, thumbs = (one[8] + other[8]) / 2, (one[4] + other[4]) / 2
        bent = [(flat[8, 1] - flat[5:7, 1].min()) / size for flat in flats]
        lean = min((one[9, 0] - one[0, 0]) / sizes[0], (other[0, 0] - other[9, 0]) / sizes[1])
        below = (thumbs[1] - tips[1]) / size
        wrists, open_by = (other[0] - one[0]) / size, np.linalg.norm(other[4] - one[4]) / size
        fits = (min(sizes) > self.ALIKE * max(sizes) and self.APART[0] < wrists[0] < self.APART[1]
                and abs(wrists[1]) < self.LEVEL and np.linalg.norm(other[8] - one[8]) < self.MEET * size
                and open_by < self.MEET and open_by + wrists[0] < self.BOTH_APART
                and self.BELOW[0] < below < self.BELOW[1] and min(bent) > self.BENT and lean > self.LEAN
                and (below > self.CUP[0] or max(bent) > self.CUP[1] and lean > self.CUP[2]))
        return ((tips + thumbs) / 2, size) if fits else None


class TearDetector:
    """Both fists hold your shirt in front of your chest, and tear it open. Fists are hard to recognise there, and
    they blur on their way. So it's enough if one was seen before and one is seen afterwards, when the pictures tell
    that the other one has gone the other way."""

    CLOSED = 1.15  # how far the fingers reach while they hold it: up to 1.0. If they look open, both must be seen after
    OPEN, SURELY = 1.35, 1.05  # ...and afterwards: of both, or of one. Hands that open on their way measured from 1.1
    BESIDE, LEVEL = 2.9, 1.0  # how far apart they are at most while they hold it, and how much higher one is
    HIDDEN = 1.3  # ...and how far about, if only one of them is seen
    HOLD, STILL = 0.20, 0.55  # seconds that they hold it, and how far each may drift meanwhile
    SAME = 0.75  # two looks that are further apart than this aren't the same fist
    UNSEEN = 0.12  # seconds that they may go unseen meanwhile
    LATE = 0.45  # seconds after that until it counts, at most
    OUT, WIDER = 0.9, 2.8  # how far each of them goes outwards at least, and both together
    STEEP = 0.8  # how far up or down it goes at most, compared with that
    EVENLY = 3.0  # how much further one goes than the other at most, if only one was seen before
    FAST = 10.0  # palm lengths a second that they get further apart. Pulling a rubber band measured up to 8
    HASTE = 45.0  # ...and that each of them can go at most. If one seems faster, it's another hand
    SEEMS = 0.4, 1.7  # how small and how large one can look then, compared with before
    SMALL = 160, 90  # pixels of the pictures to compare
    CHANGED = 8.0  # how much a place changes when a fist leaves it or gets there, from 0 to 255
    LEAN = 0.6  # how far your head may move aside meanwhile, or it's all of you that moves

    def __init__(self):
        self.reset()

    def reset(self):
        self.past = deque()  # (time, the fists or hands from left to right, small picture)
        self.held = None

    def update(self, t, hands, frame):
        """Returns the name of one of the hands, or None."""
        while self.past and t - self.past[0][0] > 1.0:
            self.past.popleft()
        small = cv2.resize(frame, self.SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)
        self.past.append((t, self._fists(hands), small))
        recent = [(when, fists) for when, fists, _ in self.past if fists and t - when <= self.HOLD + self.UNSEEN]
        held = None
        if recent and t - recent[-1][0] <= self.UNSEEN:
            both = self._both(t, [(when, fists) for when, fists in recent if len(fists) == 2])
            one = None if both and both.closed else self._one(recent)
            held = one if one and one.closed else both or one
        if self.held and t - self.held.when > (self.UNSEEN if held else self.LATE):
            self.held = None
        if held and (held.closed or not self.held or not self.held.closed):
            self.held = held
        elif self.held and self._torn(t):
            self.reset()
            return next(iter(hands), "Right")
        return None

    @staticmethod
    def _fists(hands):
        fists = sorted((Fist(flat[list(PALM)].mean(axis=0), palm_length(flat), reach(flat))
                        for *_, flat in hands.values()), key=lambda fist: fist.at[0])
        if len(fists) == 2 and np.linalg.norm(fists[1].at - fists[0].at) < 0.3 * max(fists[0].size, fists[1].size):
            return [min(fists, key=lambda fist: fist.reach)]  # it's the same one twice
        return fists

    def _both(self, t, pairs):
        """How they hold it now, or None."""
        if len(pairs) < 2 or t - pairs[-1][0] > self.UNSEEN:
            return None
        left, right = (self._still([fists[side] for _, fists in pairs]) for side in (0, 1))
        if left is None or right is None:
            return None
        size = max(left.size, right.size)  # from the front a fist often looks too small
        across, down = (right.at - left.at) / size
        if not 0.2 < across < self.BESIDE or abs(down) > self.LEVEL \
                or min(left.size, right.size) < self.SEEMS[0] * size:
            return None
        when, (one, other) = pairs[-1]
        closed = min(left.reach, right.reach) <= self.CLOSED
        return Held(when, (left.at, right.at), size, (other.at - one.at)[0] / size - across, True, closed)

    def _one(self, recent):
        """The same if only one of them can be seen well."""
        last, times, looks, others = min(recent[-1][1], key=lambda fist: fist.reach), [], [], []
        for when, fists in recent:  # which one is it in each picture?
            near, *rest = sorted(fists, key=lambda fist: np.linalg.norm(fist.at - last.at))
            if np.linalg.norm(near.at - last.at) < self.SAME * last.size:
                times.append(when)
                looks.append(near)
            else:
                rest.append(near)
            others += rest
        if len(looks) < 3 or times[-1] - times[0] < self.HOLD - 0.02:
            return None
        fist = self._still(looks)
        if fist is None:
            return None
        size = max(fist.size, np.median([other.size for other in others] or [0]))
        if any(np.linalg.norm(other.at - fist.at) > self.BESIDE * size for other in others):
            return None
        places = sorted([fist.at, *(other.at for other in others[-1:])], key=lambda at: at[0])
        drifted = 2 * np.linalg.norm(looks[-1].at - fist.at) / size
        return Held(recent[-1][0], places, size, drifted, False, fist.reach <= self.CLOSED)

    def _still(self, looks):
        """A fist or hand that's held still, or None."""
        fist = Fist(*(np.median(values, axis=0) for values in zip(*looks)))
        return fist if np.linalg.norm(looks[-1].at - fist.at) < self.STILL * fist.size else None

    def _torn(self, t):
        """Whether both have quickly gone outwards since then."""
        places, size, closed = self.held.places, self.held.size, self.held.closed
        fists = [fist for fist in self.past[-1][1] if self.SEEMS[0] < fist.size / size < self.SEEMS[1]]
        far = sorted(fist.reach for fist in fists)
        if not fists or far[-1] > self.OPEN and far[0] > self.SURELY \
                or not closed and (len(fists) < 2 or far[-1] > self.SURELY):
            return False
        if len(places) == 2:
            return self._apart(t, places, fists)
        beside = np.float32([self.HIDDEN * size, 0])  # the one that was seen can be the left or the right one
        return any(self._apart(t, (left, left + beside), fists) for left in (places[0] - beside, places[0]))

    def _apart(self, t, places, fists):
        """The same if they were at these places."""
        when, _, size, drifted, both, _ = self.held
        if len(fists) == 2:
            ways = [(fist.at - place) / size for fist, place in zip(fists, places)]
        else:  # then the other one went just as far
            side = int(fists[0].at[0] > (places[0][0] + places[1][0]) / 2)
            way = (fists[0].at - places[side]) / size
            ways = [way, way * (-1, 1)][::1 - 2 * side]
        (left, down), (right, down2) = ways
        less, more = sorted((-left, right))
        if (less < self.OUT or less + more < self.WIDER or less + more - drifted < self.FAST * (t - when)
                or not both and more > self.EVENLY * less
                or abs(down) > -self.STEEP * left or abs(down2) > self.STEEP * right or abs(down2 - down) > 1.2):
            return False
        for fist in fists:  # when did it get about there?
            came = next(then for then, seen, _ in self.past if then > when
                        and any(np.linalg.norm(one.at - fist.at) < size for one in seen))
            far = min(np.linalg.norm(fist.at - place) for place in places) / size - 1
            if far > self.HASTE * (came - when):
                return False
        # One that wasn't recognised before could also have been there all the time
        if not both and not all(self._changed(fist.at, when) for fist in fists):
            return False
        if len(fists) == 2:
            return True
        other, there = places[1 - side], size * ways[1 - side]
        seen = [fist for then, seen, _ in self.past if then >= min(came, t - 0.08) for fist in seen]
        return (all(np.linalg.norm(fist.at - other) > size for fist in seen) and self._changed(other, when)
                and any(self._changed(other + far * there, when) for far in (max(0.7, 1.1 / less), 1.0, 1.3))
                and self._leaned((places[0] + places[1]) / 2, when) < self.LEAN)

    def _changed(self, place, when):
        """Whether this place looks different since then."""
        x, y, half = (self.SMALL[0] / WIDTH * value for value in (*place, self.held.size / 2))
        box = np.s_[max(0, int(y - half)):max(0, int(y + half) + 1), max(0, int(x - half)):max(0, int(x + half) + 1)]
        before = [small for then, _, small in self.past if then <= when][-7:]
        before = np.stack(before[:-2] or before[:1])  # in the last ones your arms can already be on their way
        change = self.past[-1][2] - before.mean(axis=0)
        change -= np.median(change[::4, ::4])  # the light may change too
        if min(change[box].shape) < 2:  # that's outside the picture
            return False
        moved = np.abs(np.diff(before[:, box[0], box[1]], axis=0)).mean(axis=(1, 2, 3)).max(initial=0)
        return np.abs(change[box]).mean() > max(self.CHANGED, 2.5 * moved)

    def _leaned(self, middle, when):
        """How far your head has gone to the side since then, if your fists were around this spot."""
        x, y, size = (self.SMALL[0] / WIDTH * value for value in (*middle, self.held.size))
        before = [small for then, _, small in self.past if then <= when][-1]
        rows = slice(max(0, int(y - 4.5 * size)), max(0, int(y - 1.5 * size)))
        left, right = max(0, int(x - 1.5 * size)), max(0, int(x + 1.5 * size))
        head, aside = before[rows, left:right], min(left, int(4 * size))
        if min(head.shape[:2]) < 8:
            return np.inf
        around = self.past[-1][2][rows, left - aside:right + int(4 * size)]
        return abs(int(cv2.matchTemplate(around, head, cv2.TM_CCOEFF_NORMED).argmax()) - aside) / size


class SlamDetector:
    """Both fists are held up, and then slammed down together. Mostly they blur too much on the way to be
    recognised. Then the pictures tell: where the fists and forearms were it's empty now, the top first, and
    above and beside them nothing has changed."""

    FIST = 0.76  # how straight the fingers are at most
    HIGH = 0.62  # how far down the picture they may be held up, from 0 to 1
    HOLD, STILL = 0.15, 0.9  # seconds that they're held up first, and how far they may drift meanwhile
    LATE = 0.7  # seconds after they were last seen held up
    DOWN = 2.0  # how far they must go
    FOLLOWED = 14.0  # palm lengths a second at least, if they're recognised all the way: slams measured 16 to 80,
    # and arms that just sink up to 12
    EMPTIED = 11.5, 10.6  # ...and from the pictures, until the wrist's and the forearm's place are empty: from
    # 11.1 to 37, and up to 11 and 10.2
    SIDEWAYS = 60.0  # then it all empties at once
    SMALL = 160, 90  # pixels of the pictures to compare
    EMPTY = 6.0  # how much a place must change, from 0 to 255
    ALIKE = 0.75  # how alike a fist looks that only moved a bit: from 0.8. After a slam, others are up to 0.7

    def __init__(self):
        self.reset()

    def reset(self):
        self.past = deque()  # (time, look at the hand on the left or None, at the one on the right, small picture)

    def update(self, t, hands, frame):
        """Returns the name of one of the hands, or None."""
        while self.past and t - self.past[0][0] > 1.2:
            self.past.popleft()
        looks = [look_at(t, *hand) for hand in hands.values()]
        small = cv2.resize(frame, self.SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)
        self.past.append((t, *self._sides(looks), small))
        if not self._slammed(t):
            return None
        self.reset()
        return next(iter(hands), "Right")

    def _sides(self, looks):
        """The left and the right one. If only one is seen, it's the side where it was last."""
        if len(looks) == 2:
            return sorted(looks, key=lambda look: look.x)
        if len(looks) != 1:
            return None, None
        last = [next((past[side] for past in reversed(self.past) if past[side]), None) for side in (1, 2)]
        far = [apart(looks[0], look) if look else np.inf for look in last]
        return (looks[0], None) if far[0] < far[1] else (None, looks[0])

    def _slammed(self, t):
        held = self._held(t)
        if held is None:
            return False
        past = [entry for entry in self.past if entry[0] >= held[0]]
        return all(self._down(past, side, held[1]) for side in (1, 2))

    def _held(self, t):
        """From when to when both fists were held up the last time. Or None."""
        for end in range(len(self.past) - 2, -1, -1):
            when = self.past[end][0]
            if t - when > self.LATE:
                return None
            both = [entry[1:3] for entry in self.past
                    if when - self.HOLD - LOST / 2 < entry[0] <= when and entry[1] and entry[2]]
            if both and both[-1][0].t == when and when - both[0][0].t >= self.HOLD \
                    and all(self._up(looks) for looks in zip(*both)):
                return both[0][0].t, when
        return None

    def _up(self, looks):
        """Whether these looks at one hand show a fist that's held up."""
        return np.mean([look.straight < self.FIST and look.up for look in looks]) >= 0.6 \
            and max(look.y for look in looks) < self.HIGH * 9 / 16 \
            and max(apart(look, looks[-1]) for look in looks) < self.STILL

    def _down(self, past, side, when):
        """Whether a hand that was held up until then went down quickly enough."""
        looks = [entry[side] for entry in past if entry[side]]
        if past[-1][side]:  # it's recognised now
            top = min((look for look in looks if look.t <= when), key=lambda look: look.y)
            gone = [(look.y - top.y) / top.size for look in looks]
            if gone[-1] < self.DOWN:
                return False
            left = max(i for i, far in enumerate(gone) if far <= 0.3)
            there = next(i for i, far in enumerate(gone) if i > left and far >= self.DOWN)
            if gone[there] - gone[left] >= self.FOLLOWED * (looks[there].t - looks[left].t):
                return True
        return self._emptied(past, side, looks, when)

    def _emptied(self, past, side, looks, when):
        """The same from the pictures alone."""
        times, pictures = np.array([entry[0] for entry in past]), np.stack([entry[3] for entry in past])
        held = [min(looks, key=lambda look: abs(look.t - time)) for time in times[times <= when]]
        spots = [self._spots(look, 1 if side == 2 else -1) for look in held]
        changes = [np.abs(pictures[i] - pictures[i - 1])[spots[i][0]] for i in range(1, len(held))]
        moved = [change.mean() if min(change.shape[:2]) > 2 else np.inf for change in changes]
        if not moved or min(moved) == np.inf:  # it's at the edge of the picture
            return False
        still = 1 + int(np.argmin(moved))  # when they were held most still
        fist, *arm, above, beside = spots[still]
        before = (pictures[still] + pictures[still - 1]) / 2
        light = np.median((pictures - before)[:, ::4, ::4], axis=(1, 2), keepdims=True)  # it may change too
        pictures = pictures - light

        def differs(spot, picture):
            return np.abs(pictures[:, spot[0], spot[1]] - picture[spot]).mean(axis=(1, 2, 3))

        least = max(self.EMPTY, 2 * min(moved))
        change = differs(fist, before)[-1]
        if change < least or any(before[spot].size and differs(spot, before)[still:].max() > change / 2
                                 for spot in (above, beside)):
            return False
        reach = round(1.5 * held[still].size * self.SMALL[0])
        near = tuple(slice(max(0, part.start - reach), part.stop + reach) for part in fist)
        if cv2.matchTemplate(pictures[-1][near], before[fist], cv2.TM_CCOEFF_NORMED).max() > self.ALIKE:
            return False
        empty = 1 - differs(fist, pictures[-1]) / change
        start = self._passes(times, empty, 0.3)
        if start is None or empty[-2] < 0.85:  # it's still moving
            return False
        for far, fast, spot in zip((1.4, 2.4), self.EMPTIED, arm):  # how far the fist goes until this is empty
            change = differs(spot, before)[-1] if before[spot].size else 0
            if change < least:
                return False
            empty = 1 - differs(spot, pictures[-1]) / change
            end = self._passes(times, empty, 0.7)
            if end is not None and empty[-2] >= 0.85 and fast <= far / max(end - start, 1e-6) <= self.SIDEWAYS:
                return True
        return False

    def _spots(self, look, outwards):
        """Where the fist, the wrist, the forearm, and what's above and beside the fist are in the small pictures."""
        x, y, size = (self.SMALL[0] * value for value in (look.x, look.y, look.size))
        spots = []
        for near, top, far, bottom in ((-0.6, -1.1, 0.6, 0), (-0.7, 0, 0.7, 1), (-0.7, 1, 0.7, 2),
                                       (-0.6, -2.8, 0.6, -1.8), (1.2, -1.6, 2.2, -0.2)):  # palms from the wrist
            rows = np.clip([y + top * size, y + bottom * size], 0, self.SMALL[1]).round().astype(int)
            columns = np.clip(sorted([x + outwards * near * size, x + outwards * far * size]), 0, self.SMALL[0])
            spots.append((slice(*rows), slice(*columns.round().astype(int))))
        return spots

    @staticmethod
    def _passes(times, values, level):
        """When these values rise through this level for the last time. Or None."""
        below = np.flatnonzero(values < level)
        if not len(below) or below[-1] == len(values) - 1:
            return None
        i = below[-1]
        return times[i] + (level - values[i]) / (values[i + 1] - values[i]) * (times[i + 1] - times[i])


class SwipeDetector:
    """A fist is held up, and then swiped to one side, quickly. Mostly it blurs too much on the way to be recognised.
    If it's seen again afterwards, that's enough. If it isn't, because it has left the picture or is at its edge, then
    the pictures tell: the movement goes away from the fist's place step by step, and nothing moves there any more.

    Putting down a cup, or taking the mouse, also moves a fist to the side, but to the hand's own one. So if it doesn't
    go across in front of you, it has to be further, quicker, and more level. A slash from up beside your head may end
    in front of you, and be slower: a fist that's only lowered from there goes down more steeply."""

    CLOSED = 1.35  # how far the fingers reach at most: mostly it's up to 1.2, but some sides are hard to tell
    HIGH = 0.90  # how far down the picture it may be held up, from 0 to 1. Lower ones could be on the mouse
    HOLD, STILL = 0.15, 0.6  # seconds that it's held up first, and how far it may drift meanwhile
    UNSEEN = 0.12  # seconds that it may go unseen meanwhile
    LATE = 0.50  # seconds until the swipe has ended
    # Each of these for a swipe across in front of you, for one that only goes out to one side, and for a slash
    FAR = 3.0, 4.0, 3.0  # how far it goes at least
    STEEP = 1.0, 0.5, 0.9  # how far up or down it goes at most, compared with how far to the side
    FAST = 10.0, 16.0, 8.5  # palm lengths a second if it's seen again. Reaching for something is about 8
    SWIFT = 14.0, 20.0  # ...and if it isn't. Then a slash isn't enough
    PAST = 0.4, 0.8  # across means: this far from your nose it starts on one side, and ends on the other
    SLASH = 2.0, -0.5, 1.0  # a slash starts this far beside your nose, ends this far past it, and starts at most this
    # far below it
    HASTE = 90.0  # palm lengths a second at most
    SAME = 1.25  # hands that are closer than this can be the same one
    LOOKS, GAP = 3, 0.2  # a fist is followed if it's seen this often until it gets there, and not longer unseen
    PACE = 2.0  # and never that much faster than on the whole of its way
    OPENS = 1.75  # how far its fingers may reach then in the end, because it's blurred
    EYES = 1.2  # eye distances that a fist is long at least, because from some sides it seems smaller
    # Things that look like hands: with fingers that reach this far, so much smaller than the fist, and smaller than
    # this many eye distances anywhere, or in your face
    LONGEST, SMALLER, TINY = 3.0, 0.55, (0.7, 1.15)
    SMALL = 160, 90  # pixels of the pictures to compare
    CHANGED, MOVES = 9.0, 14.0  # how much a place must change, and a pixel that counts as moving, from 0 to 255
    LEFT = 6.0  # it's less where the fist was, if it's seen again: some walls are nearly as bright as a hand
    LIGHT, MOST = 100.0, 3.0  # a darker picture is made this bright first, but at most so many times as bright
    EMPTY = 0.7  # on how much of the way nothing moved at most. A slow webcam misses a lot of it
    # If it isn't seen again:
    LONG = 4.0  # seconds that it was held up at most, because you can also lean on a fist
    STAYS = 3.6  # how far the movement goes at least, if it stays in the picture
    THICK, THIN = 0.35, 0.28  # how much of a column has to move, and what's too thin, like the edges of your body
    STEP = 0.72  # how much of the way can be done at once. An elbow is far from the fist right away
    GONE = 0.8  # how far the movement has left the fist's place in the end
    GAPS, BEHIND = 0.50, 0.35  # how much of the way nothing moved, and how much of all that moved was behind the fist

    def __init__(self):
        self.path = None  # where the last swipe began and ended, in pixels
        self.face = None  # where your face was when it was last seen
        self.light = None  # how bright the pictures are
        self.reset()

    def reset(self):
        self.past, self.held = deque(), []

    @property
    def eyes(self):
        """How far your eyes are apart in pixels, or 0 if nobody knows."""
        return 0.0 if self.face is None else np.linalg.norm(self.face[0] - self.face[1])

    def update(self, t, hands, frame, face=None):
        """Returns the name of the hand, or "gone" if it isn't seen any more, or None. `face` are the pixels of your
        eyes, nose and so on, if you know them."""
        self.face = self.face if face is None else face
        while self.past and t - self.past[0].when > 1.0:
            self.past.popleft()
        small = cv2.resize(frame, self.SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)
        light = sum(cv2.mean(small)) / 3
        self.light = light if self.light is None else 0.9 * self.light + 0.1 * light
        small *= np.clip(self.LIGHT / max(self.light, 1), 1, self.MOST)
        fists = [Fist(flat[list(PALM)].mean(axis=0), palm_length(flat), reach(flat)) for *_, flat in hands.values()]
        moved = self._moved(small) if self.held else None
        self.past.append(Shown(t, fists, small, moved))
        self.held = [held for held in map(self._still_there, self.held) if held and t - held.when <= self.LATE]
        for held in self.held:
            if held.when == t:
                continue
            for name, fist in zip(hands, fists):
                if self._swiped(held, fist):
                    return self._done(name, held.at, fist.at)
            end = self._passed(held)
            if end is not None:
                return self._done("gone", held.at, end)
        for new in self._raised(t):
            same = [np.linalg.norm(new.at - held.at) < new.size for held in self.held]
            since = min([new.since, *(held.since for held, one in zip(self.held, same) if one)])
            self.held = [held for held, one in zip(self.held, same) if not one] + [new._replace(since=since)]
        return None

    def _done(self, name, start, end):
        self.reset()
        self.path = np.float32([start, end])
        return name

    def _moved(self, small):
        """Which pixels aren't what they were in the last picture, apart from the light."""
        before = self.past[-1].small if self.past else small
        change = small - np.median((small[::4, ::4] + 8) / (before[::4, ::4] + 8)) * before
        return (np.abs(change - np.median(change[::4, ::4])).max(axis=2) > self.MOVES).astype(np.uint8)

    def _still_there(self, held):
        """The same, but up to now if the fist hasn't left yet, or None if it's being lowered out of the picture."""
        now = self.past[-1]
        there = [fist.at[1] for fist in now.fists if np.linalg.norm(fist.at - held.at) < self.STILL * held.size]
        if there and min(there) > self.HIGH * HEIGHT:
            return None
        if there:
            return held._replace(when=now.when, seen=now.when)
        if now.when - held.seen < 0.2 and not self._changed(held.at, held, 0.7 * self.CHANGED):
            return held._replace(when=now.when)
        return held

    def _raised(self, t):
        """The fists that are held up and still now."""
        found = []
        for last in self.past[-1].fists:
            looks = []
            for one in reversed(self.past):
                near = min(one.fists, key=lambda fist: np.linalg.norm(fist.at - last.at), default=None)
                if near and np.linalg.norm(near.at - last.at) < self.STILL * max(near.size, last.size):
                    looks.append((one.when, near))
                elif looks[-1][0] - one.when > self.UNSEEN or t - one.when > self.HOLD + self.UNSEEN:
                    break
            looks = [look for look in looks if t - look[0] <= self.HOLD + self.UNSEEN]
            since, fists = looks[-1][0], [fist for _, fist in looks]
            at = np.median([fist.at for fist in fists], axis=0)
            if len(looks) > 2 and t - since >= self.HOLD - 0.02 and last.at[1] < self.HIGH * HEIGHT \
                    and np.median([fist.reach for fist in fists]) < self.CLOSED:
                size = max(np.percentile([fist.size for fist in fists], 80), self.EYES * self.eyes)
                found.append(Raised(t, since, at, float(size), t))
        return found

    def _out(self, start, end, size):
        """0 if it goes from one side of you to the other, and 1 if it doesn't."""
        nose, way = WIDTH / 2 if self.face is None else self.face[2][0], np.sign(end - start)
        return int((nose - start) * way < self.PAST[0] * size or (end - nose) * way < self.PAST[1] * size)

    def _slashed(self, start, end, size):
        """Whether it goes from up beside your head to in front of you, or further."""
        if self.face is None:
            return False
        (x, y), way, (beside, past, below) = self.face[2], np.sign(end[0] - start[0]), self.SLASH
        return bool((x - start[0]) * way > beside * size and (end[0] - x) * way > past * size
                    and start[1] - y < below * size)

    def _swiped(self, held, fist):
        """Whether this is the same fist, after a swipe."""
        size = max(held.size, fist.size)
        across, down = (fist.at - held.at) / size
        far, fast = np.hypot(across, down), np.hypot(across, down) / (self.past[-1].when - held.when)
        kinds = [self._out(held.at[0], fist.at[0], size)] + [2] * self._slashed(held.at, fist.at, size)
        if not any(far > self.FAR[kind] and abs(down) <= self.STEEP[kind] * abs(across) and fast > self.FAST[kind]
                   for kind in kinds):
            return False
        came = next(one.when for one in self.past if one.when > held.when
                    and any(np.linalg.norm(there.at - fist.at) < size for there in one.fists))
        if far / (came - held.when) > self.HASTE or not self._alone(held, fist) \
                or self._empty(held, fist, came) > self.EMPTY:
            return False
        return self._followed(held, fist, size) or fist.reach < self.CLOSED and fist.size > self.SMALLER * held.size \
            and self._changed(held.at, held, self.LEFT) and self._changed(fist.at, held, self.CHANGED)

    def _followed(self, held, fist, size):
        """Whether it was seen again and again on its way. Then it can't be the other hand, however it looks there."""
        pace = self.PACE * np.linalg.norm(fist.at - held.at) / (self.past[-1].when - held.when)
        last, when, looks = held, held.when, 0
        for one in self.past:
            if one.when <= held.when or not one.fists:
                continue
            near, *others = sorted(one.fists, key=lambda there: np.linalg.norm(there.at - last.at))
            if np.linalg.norm(near.at - last.at) < pace * (one.when - when) + 0.3 * size:
                if one.when - when > self.GAP or any(np.linalg.norm(there.at - fist.at) < size for there in others):
                    return False
                last, when, looks = near, one.when, looks + 1
        return last is fist and looks >= self.LOOKS and fist.reach < self.OPENS

    def _around(self, held):
        """How large a palm length is in the small pictures, and how many of them each column and row is away."""
        scale = held.size * self.SMALL[0] / WIDTH
        x, y = held.at / held.size
        return scale, np.arange(self.SMALL[0]) / scale - x, np.arange(self.SMALL[1])[:, None] / scale - y

    def _empty(self, held, fist, until):
        """On how much of the way between them nothing has moved."""
        scale, across, down = self._around(held)
        x, y = (fist.at - held.at) / held.size
        way = np.abs(down - across * y / x) < 1.2
        moved = np.any([one.moved for one in self.past if held.when < one.when <= until], axis=0) & way
        between = (across > min(0, x) + 0.7) & (across < max(0, x) - 0.7)
        return (moved.sum(axis=0)[between] < self.THICK * scale).mean()

    def _alone(self, held, fist=None):
        """Whether any other hand has stayed where it was, or they could be mixed up."""
        def apart(one, other):
            return np.linalg.norm(one.at - other.at) / held.size

        def there(one):
            """Real hands can also seem small, but not for long."""
            if apart(one, held) < self.SAME:
                return True
            in_face = self.face is not None and np.linalg.norm(one.at - self.face[2]) < 1.2 * self.eyes
            least = max(self.SMALLER * held.size, self.TINY[1 if in_face else 0] * self.eyes)
            large = any(other.size > least and apart(one, other) < 1 for shown in self.past if shown.when <= held.when
                        for other in shown.fists)
            return (one.size > least or large) and one.reach < self.LONGEST

        # The same hand can be found twice, and one on the forearm isn't there at all
        before = [one for shown in self.past if held.when - self.HOLD < shown.when <= held.when for one in shown.fists
                  if there(one) and apart(one, held) > self.SAME]
        now = [one for one in self.past[-1].fists if there(one) and (
               fist is None or apart(one, fist) > self.SAME
               and (before or apart(held, one) + apart(one, fist) > apart(held, fist) + 0.3))]
        return all(any(apart(here, other) < 1 for other in theirs)
                   for ours, theirs in ((now, before), (before, now)) for here in ours)

    def _changed(self, place, held, enough):
        """Whether a place as large as the fist looks different than while it was held up."""
        before = [one.small for one in self.past if held.when - self.HOLD - 0.05 < one.when <= held.when]
        change = self.past[-1].small - np.mean(before[:-1] or before or [self.past[0].small], axis=0)
        x, y, half = (n * self.SMALL[0] / WIDTH for n in (*place, held.size / 2))
        there = change[tuple(slice(max(0, int(n - half)), max(0, int(n + half) + 1)) for n in (y, x))]
        return min(there.shape) > 1 and np.abs(there - np.median(change[::4, ::4])).mean() > enough

    def _passed(self, held):
        """Where the movement went from the fist's place, or None."""
        scale, across, down = self._around(held)
        thin = np.ones((max(2, round(self.THIN * scale)),) * 2, np.uint8)
        moves = [(one.when - held.when, cv2.morphologyEx(one.moved, cv2.MORPH_OPEN, thin))
                 for one in self.past if one.when > held.when]
        if len(moves) < 2 or held.when - held.since > self.LONG or not self._alone(held):
            return None
        far, way, cone, fronts, backs = max((self._course(moves, across, down, way, scale) for way in (-1, 1)),
                                            key=lambda course: course[0])
        edge = max(way * across[0], way * across[-1])
        leaves, end = far > edge - 3.1 / scale, held.at[0] + way * far * held.size
        out = self._out(held.at[0], end, held.size)
        if far < (self.FAR[out] if leaves else self.STAYS) or out and not leaves:
            return None
        first = next(i for i, front in enumerate(fronts) if front > 0.3)
        last = next(i for i, front in enumerate(fronts) if front > far - 0.3)
        steps, times = np.diff(fronts[first:last + 1]), np.diff([when for when, _ in moves[first:last + 1]])
        if far / moves[last][0] < self.SWIFT[out] or fronts[first] > self.STEP * far \
                or np.any((steps < -0.5) | (steps > 1 + 1.5 * self.HASTE * times)) \
                or backs[-1] < self.GONE or not leaves and fronts[-1] > max(fronts[:-1]) + 0.15 \
                or not self._changed(held.at, held, self.CHANGED):
            return None
        every = np.any([moved for _, moved in moves[:last + 1]], axis=0)
        way_there = (way * across > -1 / scale) & (way * across < far)
        if ((every & cone).sum(axis=0)[way_there] < self.THICK * scale).mean() > self.GAPS \
                or every[:, way * across < -1.5].sum() > self.BEHIND * every.sum():
            return None
        rows = np.nonzero(moves[last][1] & cone & (np.abs(way * across - far) < 1))[0]
        fallen = float(down[int(np.median(rows)), 0]) if len(rows) else 0.0
        return held.at + np.float32([way * far, fallen]) * held.size if abs(fallen) <= self.STEEP[out] * far else None

    def _course(self, moves, across, down, way, scale):
        """How far the movement gets to one side at most, that side, where it's looked for, and for each picture how
        far its front and its back are from the fist's place."""
        cone = np.abs(down) < 1.2 + self.STEEP[0] * np.maximum(0, way * across)
        fronts, backs = [], []
        for _, moved in moves:
            tall = np.convolve((moved & cone).sum(axis=0), np.ones(3) / 3, "same")
            there = way * across[tall > self.THICK * scale]
            fronts.append(there.max() if len(there) else 0.0)
            backs.append(there.min() if len(there) else np.inf)
        return max(fronts), way, cone, fronts, backs


def nearness(points, flat):
    """How many pixels a metre has where this hand is, however it's turned."""
    points, flat = points[:, :2] - points[:, :2].mean(axis=0), flat - flat.mean(axis=0)
    return float(np.sqrt((flat * flat).sum() / ((points * points).sum() + 1e-12)))


def fingers_lie(points):
    """The directions in space across your palm, from your two fingertips down to your knuckles, and through your palm.
    To the right, down and away from the camera are positive."""
    down = points[[5, 9]].mean(axis=0) - points[[8, 12]].mean(axis=0)
    down = down / (np.linalg.norm(down) + 1e-9)
    across = points[17] - points[5]
    across = across - (across @ down) * down
    across = across / (np.linalg.norm(across) + 1e-9)
    return np.stack([across, down, np.cross(across, down)], axis=1)


def rotation(one, other, counts=None):
    """How points that are around their middle have to be turned to lie like the other ones."""
    left, _, right = np.linalg.svd((one if counts is None else one * counts[:, None]).T @ other)
    return right.T @ np.diag([1, 1, np.sign(np.linalg.det(left @ right)) or 1]) @ left.T


def turned(ways):
    """The rotations about these directions, each as far as it's long, in radians."""
    ways = np.reshape(ways, (-1, 3))
    far, cross = np.linalg.norm(ways, axis=1)[:, None, None] + 1e-12, np.zeros((len(ways), 3, 3))
    cross[:, [2, 0, 1], [1, 2, 0]] = ways
    cross = (cross - cross.transpose(0, 2, 1)) / far
    return np.eye(3) + np.sin(far) * cross + (1 - np.cos(far)) * cross @ cross


def angles(turns):
    """The opposite: about which direction and how far these rotations turn."""
    far = np.arccos(np.clip((np.trace(turns, axis1=1, axis2=2) - 1) / 2, -0.9999, 1))
    ways = turns[:, [2, 0, 1], [1, 2, 0]] - turns[:, [1, 2, 0], [2, 0, 1]]
    return ways * np.where(far > 1e-4, far / (2 * np.sin(far) + 1e-12), 0.5)[:, None]


class StiffHand:
    """How a hand lies in space while its fingers stay as they are. The tracker knows where each point is in the
    picture, but it's bad at depth, and when the fingers point at the camera it often thinks that they're folded. So
    the hand's shape is remembered once. After that it's only turned, until it fits the picture. Points that seem to
    have left their place on the hand hardly count."""

    STEPS = 3  # that it takes to turn it into place
    WIDE, DEEP = 0.10, 0.35  # palm lengths that a point is normally off in the picture, and in depth
    STAYS, LEAVES = 0.25, 0.55  # palm lengths that a point can be from its place on the hand, and from where on it
    # hardly counts any more
    EXPECTED, JUMPS = 0.18, 100.0  # radians that it's normally off from where it was turning, and how much better it
    # has to fit if it's suddenly somewhere else
    FOLLOWS, SPINS, QUICK = 0.6, 0.25, 20.0  # how much of the way it turns at once, after how many seconds it would
    # only be a third as fast by itself, and how many radians it turns in a second at most
    LENS = 1000.0  # how strong the perspective is: pixels that a thing seems large if it's as far as it's large
    LESS = 0.5  # how much the tips of the thumb and of the folded fingers count, because they move most

    def __init__(self, name, looks):
        """`looks` are the points of the same hand in some pictures in which it was seen well."""
        last = looks[-1] - looks[-1].mean(axis=0)
        shape = np.mean([(one - one.mean(axis=0)) @ rotation(one - one.mean(axis=0), last).T for one in looks], axis=0)
        self.name, self.shape = name, shape - shape.mean(axis=0)
        self.size = float(np.linalg.norm(self.shape[9] - self.shape[0]))
        self.weights = np.ones(21)
        self.weights[[3, 4, 15, 16, 19, 20]] = self.LESS
        self.first, self.turn, self.spin, self.when = fingers_lie(self.shape), np.eye(3), np.zeros(3), None
        # How much the last look counted, from 0 to 1, whether both fingers that are up were in their place then, where
        # all points are in the picture if it has only turned, and how many pixels a metre has there
        self.sure, self.same, self.flat, self.near = 1.0, True, None, None

    @property
    def lies(self):
        """The directions in space across your palm, from your fingertips to your knuckles, and through your palm."""
        return self.turn @ self.first

    @property
    def ahead(self):
        """How far your fingertips are closer to the camera than your palm, in palm lengths."""
        deep = self.shape @ self.turn[2]
        return float(deep[list(PALM)].mean() - deep[[8, 12]].mean()) / self.size

    def look(self, t, name, points, flat):
        """Turns it to where the hand is seen now."""
        dt = 0.0 if self.when is None else min(0.2, t - self.when)
        self.when, self.spin = t, self.spin * np.exp(-dt / self.SPINS)
        expected = turned(self.spin * dt)[0] @ self.turn
        if name != self.name:  # a left hand looks like a right one from the other side. Only its depth is the opposite
            points = points * (1, 1, -1)
        counts = self.weights * self._in_place(points)
        fingers = counts[[7, 8, 11, 12]].reshape(2, 2).mean(axis=1)
        self.same = fingers.min() > 0.5
        self.sure = min(1.0, counts.sum() / 12) * (0.2 + 0.8 * fingers.max())  # if both seem folded, it's doubtful
        share = counts / counts.sum()
        seen = rotation(self.shape - share @ self.shape, points - share @ points, counts)
        starts = np.array([expected, seen, self._opposite(expected), self._opposite(seen), expected])
        ways, costs = self._fit(starts, counts, points[:, 2], flat)
        steps = angles(ways @ expected.T)
        far = np.linalg.norm(steps, axis=1) / (self.EXPECTED + 0.4 * np.linalg.norm(self.spin) * dt)
        step = steps[(self.sure * costs + np.minimum(self.JUMPS, far ** 2)).argmin()]
        if np.linalg.norm(step) < 1:
            step = self.FOLLOWS * self.sure * step
            self.spin = self.spin + 0.6 * step / max(dt, 0.01)
            self.spin *= min(1, self.QUICK / (np.linalg.norm(self.spin) + 1e-9))
        self.turn = turned(step)[0] @ expected
        self._show(share, flat)

    def _show(self, share, flat):
        """Where the points are in the picture if the hand lies like this. `share` is how much each of them counts."""
        spots, middle = self.shape @ self.turn.T, share @ flat
        spots = spots - share @ spots
        wide, long = (share @ (at ** 2).sum(axis=1) for at in (flat - middle, spots[:, :2]))
        self.near = float(np.sqrt(wide / (long + 1e-12)))
        at = self.near * spots[:, :2] / np.maximum(0.3, 1 + self.near * spots[:, 2:] / self.LENS)
        self.flat = middle + at - share @ at

    def _in_place(self, points):
        """How much each point counts, from almost 0 to 1: whether it's where it belongs, seen from the palm."""
        palm = list(PALM)
        shape, points = self.shape - self.shape[palm].mean(axis=0), points - points[palm].mean(axis=0)
        points = points * np.sqrt((shape[palm] ** 2).sum() / ((points[palm] ** 2).sum() + 1e-12))
        away = np.linalg.norm(points - shape @ rotation(shape[palm], points[palm]).T, axis=1) / self.size
        return np.clip((self.LEAVES - away) / (self.LEAVES - self.STAYS), 0.03, 1)

    def _opposite(self, turn):
        """Leaning away from the camera instead of towards it, or the other way around, looks almost the same."""
        x, y, z = turn @ self.first[:, 2]
        flat = np.hypot(x, y) + 1e-9
        return turned(2 * np.arctan2(flat, abs(z)) * np.sign(z or 1) * np.array([y, -x, 0]) / flat)[0] @ turn

    def _fit(self, turns, counts, deep, flat):
        """Turns each of them until it fits best, except for the last one. Returns them, and how badly they fit."""
        share, soft = counts / counts.sum(), np.array([9.0, 4.0])
        deep, middle = deep - share @ deep, share @ flat
        spots = self.shape @ turns.transpose(0, 2, 1)
        at = spots[..., :2] - (share @ spots[..., :2])[:, None]
        near = np.sqrt(share @ ((flat - middle) ** 2).sum(axis=1) / (((at ** 2).sum(axis=2) @ share) + 1e-12))
        at = middle - near[:, None] * (share @ spots[..., :2])
        for i in range(self.STEPS + 1):
            x, y, z = np.moveaxis(self.shape @ turns.transpose(0, 2, 1), 2, 0)
            lens, pixel = np.maximum(0.3, 1 + near[:, None] * z / self.LENS), 1 / (near * self.size * self.WIDE)
            shown = np.stack([x, y], axis=2) * (near[:, None] / lens)[..., None]
            off = (shown + at[:, None] - flat) * pixel[:, None, None]
            wide = (off ** 2).sum(axis=2) / soft[0]
            under = (z - (z @ share)[:, None] - deep) / (self.size * self.DEEP)
            lower = under ** 2 / soft[1]
            if i == self.STEPS:
                return turns, soft[0] * np.log1p(wide) @ counts + soft[1] * np.log1p(lower) @ counts
            # How every point moves if the hand turns a bit about each axis, comes closer, or moves sideways
            zero, one = np.zeros_like(x), np.ones_like(x)
            turn = np.stack([zero, z, -y, -z, zero, x, y, -x, zero], axis=2).reshape(*x.shape, 3, 3)
            moves = np.empty((*x.shape, 2, 6))
            closer = (near[:, None] / lens)[..., None, None]
            moves[..., :3] = closer * (turn[..., :2, :] - shown[..., None] * turn[..., 2:, :] / self.LENS)
            moves[..., 3] = shown / lens[..., None]
            moves[..., 4:] = np.eye(2)
            moves = (moves * pixel[:, None, None, None]).reshape(len(turns), -1, 6)
            heavy = np.repeat(counts / (1 + wide), 2, axis=1)[..., None]
            sums = moves.transpose(0, 2, 1) @ (moves * heavy)
            pulls = (moves * heavy * off.reshape(len(turns), -1, 1)).sum(axis=1)
            falls = (turn[:, :, 2] - (share @ turn[:, :, 2])[:, None]) / (self.size * self.DEEP)
            heavy = (counts / (1 + lower))[..., None]
            sums[:, :3, :3] += falls.transpose(0, 2, 1) @ (falls * heavy)
            pulls[:, :3] += (falls * heavy * under[..., None]).sum(axis=1)
            steady = np.eye(6) * np.trace(sums, axis1=1, axis2=2)[:, None, None] * 0.01
            step = -np.linalg.solve(sums + steady, pulls[..., None])[..., 0]
            step[-1] = 0
            step[:, :3] *= np.minimum(1, 0.6 / (np.linalg.norm(step[:, :3], axis=1, keepdims=True) + 1e-9))
            turns, at = turned(step[:, :3]) @ turns, at + step[:, 4:]
            near = near * np.exp(np.clip(step[:, 3], -0.3, 0.3))


class ThrowDetector:
    """Two fingers are held up close together, and after a moment there's a card between them. Then the hand throws it
    at the camera. It's closer afterwards, or it only flicks the card, so its fingertips move and the palm doesn't.
    Often it's too close to be recognised, or too blurred, but then a lot of the picture gets the colour of the hand.
    None of this is true for a hand that's only lowered, and that can be just as quick."""

    TOGETHER = 0.45  # palm lengths between both fingertips at most, or it's a V
    HOLD, STILL, SHARE = 0.30, 0.6, 0.6  # seconds until there's a card, how far the hand may drift meanwhile, and how
    # many of the pictures have to show both fingers
    CALM, COMES = 0.35, 1.12  # how far it moves in a tenth of a second at most while it only holds the card, and how
    # much closer it comes
    CREEPS, SURELY = 0.45, 0.20  # how far it can be from where it was held and be held still, and if it's further,
    # after how many seconds it's held there
    READY = 0.25  # seconds that the card has to be there before it can be thrown
    LATE = 0.60  # seconds from then until the throw has ended, at most
    FAR, FAST = 0.9, 2.5  # how far the palm or the fingertips go at least, together with how much closer they come, and
    # how many palm lengths a second that is
    STAYS, DRIFT = 0.06, 0.5  # seconds that the hand is seen there afterwards, and how far it may move meanwhile
    CLOSER, CLOSE, FIST = 1.18, 1.6, 1.35  # how much closer it is, how much is enough however far it has moved, and how
    # much if its fingers seem folded
    MOVES, GOES, DOWN = 0.4, 1.2, 1.4  # how far its palm has moved then. If it's further, its colour has to be there,
    # and more of it if it has gone down this far
    FLICKS, QUICK, STRAIGHT = 0.8, 3.2, 0.80  # how much further than the palm the fingertips go in a flick, how much of
    # that in a second, and how straight both fingers still are
    LOW = 0.93  # how far down the picture its palm can be, from 0 to 1. Further down it's being lowered
    DIVES, SHORTER, NEARER = 0.7, 0.8, 1.12  # how much closer than the palm its fingertips come in a flick, in palm
    # lengths, and how much shorter its fingers look then, or how much closer all of it comes. Or else it's only turned
    TURNS, STEADY = 0.25, 0.15  # seconds until a hand that's only turned holds the card in a new place, and how far
    # its palm moves in a tenth of a second at most meanwhile
    LETS_GO, CLEAR = 0.5, (0.5, 0.85, 0.2)  # seconds without its shape until it doesn't hold the card any more. That
    # shape is clear if the palm is seen as squarely as the second one, and if it's less than the first one, the time
    # only counts as much as the third
    ANY, SOME, MUCH = 0.15, 0.45, 0.14  # how much gets its colour, in hands. The last one is if it isn't seen: then
    # it's that times the seconds that it can be seen
    UNSEEN = 0.16  # seconds without seeing it until only its colour counts
    SAME = 1.0  # hands closer than this to where the other one was are the other one
    SMALL = 160, 90  # pixels of the pictures to compare
    CHANGED = 14  # how much a pixel must change, from 0 to 255
    AROUND = 5.0  # how far away from its place its colour can be

    def __init__(self):
        self._tones(np.zeros((9, 16, 3), np.uint8))  # the first time takes long
        self.reset()

    def reset(self):
        self.looks, self.others, self.colour = [], [], []
        self.since = self.card = self.held = self.calm = self.turns = self.before = self.turning = self.there = None
        self.pictures = self.doubt = 0

    def update(self, t, hands, frame):
        """Returns the name of the hand that has thrown its card, or "gone" if it isn't seen, or None. `card` is since
        when there's one, `held` is the last look at the hand while it held it calmly, and `looks` are all of them."""
        seen = {name: self._look(t, name, *hand) for name, hand in hands.items()}
        self.looks = [one for one in self.looks if t - one.when < 0.8]
        if self.card is None:
            if any(one.together for one in seen.values()) or self.looks:
                self._wait(t, [one for one in seen.values() if one.together], frame)
            return None
        one = self._same(t, list(seen.values()))
        if self._holds(t, one):
            self._remember(one, self._small(frame))
            return None
        self.colour.append((t, self._new_colour(self._small(frame))))
        lately = t - self.held.when
        if t - self.card > self.READY and lately < self.LATE + 0.05 and self._thrown(t):
            name = next((name for name, other in seen.items() if one and other.flat is one.flat), "gone")
            self.reset()
            return name
        if self.doubt + t - self.there > self.LETS_GO:
            self.reset()
        return None

    def _look(self, t, name, points, x, y, flat):
        size = palm_length(flat)
        together = sling_ring(points) == 2 and np.linalg.norm(flat[8] - flat[12]) < self.TOGETHER * size
        return Grip(t, flat[list(PALM)].mean(axis=0), flat[[8, 12]].mean(axis=0), size, nearness(points, flat),
                    min(straightness(points, finger) for finger in FINGERS[:2]), bool(together), flat,
                    fingers_lie(points), name=name.rstrip("0123456789"), points=points)

    def _wait(self, t, seen, frame):
        """Until there's a card."""
        self.pictures += 1
        if not seen:
            return
        one = min(seen, key=lambda one: self._apart(one, self.looks[-1])) if self.looks else seen[0]
        if not self.looks or t - self.looks[-1].when > 0.2 or self._apart(one, self.looks[0]) > self.STILL:
            self.since, self.looks, self.pictures = t, [], 1
        self.looks.append(one)
        if t - self.since >= self.HOLD and len(self.looks) >= self.SHARE * self.pictures \
                and all(self._apart(one, other) < self.CALM / 2 for other in self.looks if t - other.when < 0.17):
            self.card, names = t, [one.name for one in self.looks]
            name = max(set(names), key=names.count)
            self.turning = StiffHand(name, [one.points for one in self.looks if one.name == name][-8:])
            self.there = t
            one = self.looks[-1] = self._turns(one)
            self._remember(one, self._small(frame))

    @staticmethod
    def _apart(one, other):
        return np.linalg.norm(one.at - other.at) / one.size

    def _same(self, t, seen):
        """The hand that has the card. The other one stays where it was."""
        last = self.looks[-1] if self.looks else self.held
        self.others = [other for other in self.others if t - other.when < 0.6]
        mine = [one for one in seen if all(self._apart(one, other) > self.SAME for other in self.others)
                and self._apart(last, one) < 1.2 + 40 * (t - last.when)]
        one = min(mine, key=lambda one: self._apart(last, one), default=None)
        if one:
            if one.together:
                self.others += [other for other in seen if other is not one]
            one = self._turns(one)
            self.looks.append(one)
        return one

    def _turns(self, one):
        """The same look, but with how the hand lies now, as far as that fits how it has turned until then."""
        turning = self.turning
        turning.look(one.when, one.name, one.points, one.flat)
        holds = one.together or turning.same and sling_ring(one.points) != 0
        edge, square, least = self.CLEAR
        clear = np.clip((abs(turning.lies[2, 2]) - edge) / (square - edge), least, 1)
        self.doubt = max(0, self.doubt + (-2 if holds else clear) * (one.when - self.there))
        self.there = one.when
        return one._replace(lies=turning.lies, ahead=turning.ahead, steady=turning.near, fits=turning.flat, holds=holds)

    def _holds(self, t, one):
        """Whether it only holds the card now. If it has moved quickly before that, it's not clear right away."""
        lately = [other for other in self.looks if t - other.when < 0.12]
        if one is None or not one.holds or len(lately) < 2:
            self.calm = self.turns = None
            return False
        turns = all(self._apart(one, other) < self.STEADY and abs(one.ahead - other.ahead) < 2 * self.STEADY
                    and one.steady < 1.06 * other.steady for other in lately)
        self.turns = (self.turns or t) if turns else None
        if any(max(self._apart(one, other), 0.8 * np.linalg.norm(one.tips - other.tips) / one.size)
               > self.CALM or one.near > self.COMES * other.near for other in lately):
            self.calm = None
            return self.turns is not None and t - self.turns > self.TURNS
        self.calm = self.calm or t
        moved = max(self._apart(self.held, one), 0.8 * np.linalg.norm(one.tips - self.held.tips) / self.held.size)
        return moved < self.CREEPS and one.near < self.CLOSER * self.held.near \
            or t - self.calm > self.SURELY or t - self.card < self.READY

    def _thrown(self, t):
        held, now = self.held, self.looks[-1]
        late = [one for one in self.looks if one.when > held.when and t - one.when < self.STAYS + 0.045]
        colour = max((much for when, much in self.colour if t - when < self.STAYS + 0.045), default=0)
        if now.when == t and t - late[0].when >= self.STAYS and all(self._apart(now, one) < self.DRIFT for one in late):
            palm, tips = now.at - held.at, now.tips - held.tips
            closer, moved = min(one.near for one in late) / held.near, np.linalg.norm(palm) / held.size
            far = max(moved, np.linalg.norm(tips) / held.size) + max(0, closer - 1)
            if far < max(self.FAR, self.FAST * (late[0].when - held.when)) or now.at[1] > self.LOW * HEIGHT:
                return False
            folded = max(one.straight for one in late) < 0.75
            if closer > (self.FIST if folded else self.CLOSER) and moved > self.MOVES \
                    and (moved < self.GOES or closer > self.CLOSE or colour > self.ANY) \
                    and (palm[1] < self.DOWN * held.size or closer > self.CLOSE or colour > self.SOME):
                return True
            flicks = min(np.linalg.norm(one.tips - held.tips - one.at + held.at) for one in late) / held.size
            dives, long = min(one.ahead for one in late) - held.ahead, np.linalg.norm(held.tips - held.at) / held.steady
            shorter = max(np.linalg.norm(one.tips - one.at) / one.steady for one in late) < self.SHORTER * long
            nearer = min(one.steady for one in late) / held.steady
            return closer > 0.9 and moved < 1.5 \
                and flicks > max(self.FLICKS, self.QUICK * (late[0].when - held.when)) \
                and (dives > self.DIVES and shorter or nearer > self.NEARER) \
                and min(one.straight for one in late) > self.STRAIGHT
        if t - now.when < self.UNSEEN and now.near < 1.3 * held.near:
            return False  # it's still there, and not closer
        times = [held.when, *(when for when, _ in self.colour)]
        return colour > 0.3 and sum(much * (when - before) for before, (when, much) in zip(times, self.colour)
                                    if t - when < 0.3) > self.MUCH

    def _small(self, frame):
        return cv2.blur(cv2.resize(frame, self.SMALL, interpolation=cv2.INTER_AREA), (3, 3))

    @staticmethod
    def _tones(small):
        """Its colours, in which light counts less."""
        return cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32) * (0.45, 1, 1)

    def _remember(self, one, small):
        """The hand is held here now. Keep its colour, and what the rest of the picture looks like."""
        self.held, self.colour, self.before = one, [], None
        flat, size, tones = one.flat * self.SMALL[0] / WIDTH, one.size * self.SMALL[0] / WIDTH, self._tones(small)
        palm, hand, near = (np.zeros(small.shape[:2], np.uint8) for _ in range(3))
        cv2.fillConvexPoly(palm, cv2.convexHull(np.int32(np.round(flat[list(PALM)]))), 1)
        if palm.sum() < 6:
            return
        inside = tones[palm > 0]
        tone = np.median(inside, axis=0)
        wide = max(7.0, 1.6 * float(np.median(np.linalg.norm(inside - tone, axis=1))))
        outline = cv2.convexHull(np.int32(np.round(flat)))
        cv2.fillConvexPoly(hand, outline, 1)
        arm = (flat[0] - flat[9]) / (np.linalg.norm(flat[0] - flat[9]) + 1e-6)
        elbow = flat[0] + 80 * np.array([0.7 * arm[0], max(arm[1], 0.8)])  # it's lowered along its own arm
        cv2.line(hand, *(tuple(int(n) for n in at) for at in (flat[0], elbow)), 1, max(1, int(1.2 * size)))
        hand = cv2.dilate(hand, np.ones((3, 3), np.uint8), iterations=max(1, int(0.45 * size)))
        cv2.circle(near, tuple(int(n) for n in one.at * self.SMALL[0] / WIDTH), int(self.AROUND * size), 1, -1)
        place = (near > 0) & (hand == 0) & (np.linalg.norm(tones - tone, axis=2) > wide)
        self.before = small.astype(np.int16), tone, wide, place, max(20.0, 1.25 * cv2.contourArea(outline))

    def _new_colour(self, small):
        """How much of the picture has got the hand's colour since then, in hands."""
        if self.before is None:
            return 0.0
        before, tone, wide, place, size = self.before
        new = place & (np.abs(small - before).max(axis=2) > self.CHANGED)
        new &= np.linalg.norm(self._tones(small) - tone, axis=2) < wide
        return float(cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).sum() / size)


def unfolded(points):
    """How far each finger is open, from 0 to 1: how straight it is, and whether it points away from the wrist."""
    palm, ways = points[9] - points[0], np.stack([points[finger[-1]] - points[finger[0]] for finger in FINGERS])
    along = ways @ palm / (np.linalg.norm(ways, axis=1) * np.linalg.norm(palm) + 1e-9)
    return np.array([straightness(points, finger) for finger in FINGERS]) * (1 + along) / 2


class OpeningHand:
    """Follows a hand that may be a fist and then open. A flower grows out of it meanwhile, and `grown` is how far,
    from 0 to 1. It starts when the fist opens, and not before, or everyone who only holds a fist would have one."""

    FIST, POINTS = 0.24, 0.45  # it's a fist if its fingers are less open than this, and none of them this far
    BEGINS, WIDE = 0.30, (0.60, 0.80)  # from here on it opens, and here it's open. The last one is for a hand that
    # faces the camera. From its edge it never seems to be that far open: the depth of the tips is too rough
    HOLD, STILL, SHARE = 0.35, 0.50, 0.75  # seconds that it's a fist first, how far it may drift meanwhile, and how
    # many of the looks have to show one
    LATE, LONG = 0.50, 7.0  # seconds from the fist until it's seen to open at most, and how long that may take
    TIGHT, BURST, WAITS = 0.09, 0.15, 0.6  # while it's as closed as it was held, give or take this, it hasn't begun.
    # If it's open these seconds later, that was quick, and may mean something else. So the flower waits this long
    BLOOMS, WILTS = 0.9, 0.35  # seconds that the flower takes at least, and until it's gone again
    STAYS, CALM, STEADY = 0.35, 0.40, 0.16  # seconds that it stays open at the end, how far it may move meanwhile,
    # and how much its fingers may
    ONE, COUNTS = (0.25, 0.55), 0.42  # you're counting if one finger is a fist's and another isn't for some seconds
    SHUT, AGAIN = 0.18, 0.25  # it's a fist again if it's less open than this for some seconds
    FAST = 4.0  # palm lengths a second. A hand that goes further has something else to do

    def __init__(self, t):
        self.past = deque()  # when, where, its size, how far its fingers are open, and how far the one that's furthest
        self.ready = self.tight = self.began = self.slow = self.wide = self.shut = None  # since when
        self.low = self.grown = self.uneven = 0.0
        self.seen = t

    def update(self, t, points, flat):
        """Whether it's open now, and the flower has grown."""
        dt, self.seen = min(0.1, t - self.seen), t
        fingers = unfolded(points)
        self.at, self.size, self.points, self.flat = flat[list(PALM)].mean(axis=0), palm_length(flat), points, flat
        self.past.append((t, self.at, self.size, float(fingers.mean()), float(fingers.max())))
        while t - self.past[0][0] > 0.6:
            self.past.popleft()
        self.open = float(np.median([look[3] for look in list(self.past)[-3:]]))
        if self._held(t):
            self.ready = t
            self.low = float(np.median([look[3] for look in self._lately(t, self.HOLD)]))
        if self.past[-1][3] < self.low + self.TIGHT:
            self.tight = t
        self.shut = None if self.open > self.SHUT else self.shut or t
        self.uneven += dt if fingers.min() < self.ONE[0] and fingers.max() > self.ONE[1] else 0
        if self.began is None:
            if self.open > self.BEGINS and self.ready is not None and t - self.ready < self.LATE:
                self.began, self.slow, self.wide, self.uneven = t, None, None, 0.0
        elif self.shut and t - self.shut > self.AGAIN:
            self.began, self.ready = None, t
        if self.began is not None:
            self._opens(t)
        want = 0.0
        if self.began is not None and self.slow is not None:
            want = float(np.clip((self.open - 0.12) / (self._wide() - 0.12), 0.05, 1))
        self.grown = float(np.clip(want, self.grown - dt / self.WILTS, self.grown + dt / self.BLOOMS))
        return self.began is not None and self.grown > 0.99 and self._stays(t)

    def _opens(self, t):
        if self.wide is None and self.past[-1][3] > self._wide():
            self.wide = t
        if self.slow is None and t - self.tight > (self.BURST if self.wide is None else self.WAITS):
            self.slow = t
        before = self._lately(t, 0.3)[0]
        if (t - self.began > self.LONG or self.uneven > self.COUNTS
                or self._apart(before, self.past[-1]) > self.FAST * 0.3):
            self.stop()

    def stop(self):
        """It was something else."""
        self.began = self.ready = None

    def _wide(self):
        """How far its fingers have to be open."""
        across = np.cross(self.points[5] - self.points[0], self.points[17] - self.points[0])
        faces = abs(across[2]) / (np.linalg.norm(across) + 1e-9)
        return self.WIDE[0] + (self.WIDE[1] - self.WIDE[0]) * float(np.clip((faces - 0.35) / 0.35, 0, 1))

    def _lately(self, t, seconds):
        return [look for look in self.past if t - look[0] < seconds + 1e-3]

    @staticmethod
    def _apart(one, other):
        return np.linalg.norm(one[1] - other[1]) / max(one[2], other[2])

    def _held(self, t):
        """Whether it has been a fist and still until now."""
        looks = self._lately(t, self.HOLD)
        fists = [look[3] < self.FIST and look[4] < self.POINTS for look in looks]
        return (t - self.past[0][0] >= self.HOLD and len(looks) > 2 and fists[-1] and np.mean(fists) >= self.SHARE
                and all(self._apart(look, looks[-1]) < self.STILL for look in looks))

    def _stays(self, t):
        """Whether it has been open and still until now."""
        looks = self._lately(t, self.STAYS)
        opened = np.sort([look[3] for look in looks])[len(looks) // 6:]  # a few looks may be wrong
        return (looks[-1][0] - looks[0][0] > 0.7 * self.STAYS and np.median(opened) > self._wide()
                and np.ptp(opened) < self.STEADY and all(self._apart(look, looks[-1]) < self.CALM for look in looks))


class BloomDetector:
    """A fist is held up, opens slowly like a bud, and stays open. Often it seems to be either closed or open,
    and nothing in between, so what counts is when it was last closed. Fingers that are opened one after the other are
    counted ones, and if both hands open at once, someone puts on a headset or fixes their hair."""

    LOST = 0.60  # seconds that a hand may not be seen
    BOTH = 0.60  # seconds between two hands that open, at least

    def __init__(self):
        self.reset()

    def reset(self):
        self.hands = []
        self.opening = None  # the hand that a flower grows out of, if it's seen now

    def update(self, t, hands):
        """Returns the name of a hand that has opened, or None."""
        self.hands = [hand for hand in self.hands if t - hand.seen <= self.LOST]
        free, done = list(self.hands), None
        for name, (points, _, _, flat) in hands.items():
            at, size = flat[list(PALM)].mean(axis=0), palm_length(flat)
            same = min(free, key=lambda hand: np.linalg.norm(hand.at - at), default=None)
            if same is None or np.linalg.norm(same.at - at) > NEAR * max(size, same.size):
                same = OpeningHand(t)
                self.hands.append(same)
            else:
                free.remove(same)
            if same.update(t, points, flat):
                done = name
        both = [hand for hand in self.hands if hand.began is not None]
        if len(both) > 1 and np.ptp([hand.began for hand in both]) < self.BOTH:
            done = None
            for hand in both:
                hand.stop()
        self.opening = max((hand for hand in self.hands if hand.seen == t and hand.grown > 0),
                           key=lambda hand: hand.grown, default=None)
        return done
