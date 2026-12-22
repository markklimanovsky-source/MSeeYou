"""Recognising a hand that's held up open and still, and then quickly turned around.

There's no click to back this one up, so it's strict: a wave moves the hand and keeps the same side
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
NEAR = 0.12         # a hand this close to where one just was is the same hand
LOST = 0.30         # seconds a hand may go unseen, because it blurs as it turns

Look = namedtuple("Look", "t x y side straight up")


def look_at(t, points, x, y):
    """`side` is +1 or -1 when one side or the other squarely faces the camera. Which one is the
    palm depends on whether it's the left hand, and the camera can mix those up mid-turn."""
    across = np.cross(points[5] - points[0], points[17] - points[0])
    side = float(across[2] / (np.linalg.norm(across) + 1e-9))
    straight = np.mean([np.linalg.norm(points[f[3]] - points[f[0]])
                        / (sum(np.linalg.norm(points[b] - points[a]) for a, b in zip(f, f[1:])) + 1e-9)
                        for f in FINGERS])
    up = points[12][1] < points[0][1]  # fingers above the wrist
    return Look(t, x, y * 9 / 16, side, float(straight), bool(up))


class FlipDetector:
    def __init__(self):
        self.reset()

    def reset(self):
        self.past = deque()  # (time, hands seen then)

    def update(self, t, hands):
        """`hands` maps a hand's name to (landmarks, wrist x, wrist y). Returns a name or None."""
        looks = {name: look_at(t, *hand) for name, hand in hands.items()}
        self.past.append((t, list(looks.values())))
        while t - self.past[0][0] > HOLD + TURN + 2 * LOST:
            self.past.popleft()
        for name, look in looks.items():
            if self._turned(self._follow(look)):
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
    def _turned(path):
        now = path[0]
        way = 1 if now.side > 0 else -1

        def shows(look, side, squarely):
            return look.side * side > squarely and look.straight > STRAIGHT and look.up
        if len(path) < 3 or not all(shows(look, way, TURNED) for look in path[:2]):
            return False
        held = next((i for i, look in enumerate(path) if look.side * -way > SQUARE), None)
        if held is None or now.t - path[held].t > TURN:
            return False
        last = path[held]
        for look in path[held:]:
            if not shows(look, -way, SQUARE) or np.hypot(look.x - last.x, look.y - last.y) > STILL:
                return False
            if last.t - look.t >= HOLD:
                return True
        return False
