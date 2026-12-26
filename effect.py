"""The visuals: remembering the empty room, and the ways a person can disappear into it."""
import math
from types import SimpleNamespace

import cv2
import numpy as np

from hands import in_front, one_finger, palm_length

CELL = 3  # each 3x3 patch of you becomes one speck


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def grow(mask, pixels):
    """Expand a soft 0..1 mask outwards and feather it."""
    small = cv2.resize(mask, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    size = max(1, pixels // 4) * 2 + 1
    small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    small = cv2.GaussianBlur(np.clip((small - 0.2) / 0.3, 0, 1), (5, 5), 0)
    return cv2.resize(small, mask.shape[::-1], interpolation=cv2.INTER_LINEAR)


def mix(under, over, share):
    """`over` covers this share of `under`, from 0 to 255."""
    share = cv2.cvtColor(share, cv2.COLOR_GRAY2BGR)
    return cv2.add(cv2.multiply(over, share, scale=1 / 255),
                   cv2.multiply(under, cv2.bitwise_not(share), scale=1 / 255))


class Room:
    """The empty background: saved while nobody's in view, or else pieced together meanwhile."""

    STEADY = 6  # looks in a row that a spot must be clear before it's trusted

    def __init__(self, width, height):
        self.size = (width, height)
        self.picture = np.zeros((height, width, 3), np.float32)
        self.known = np.zeros((height, width), np.uint8)
        self.streak = np.zeros((height, width), np.uint8)
        self.saved = False

    def learn(self, frame, person, rate=0.1):
        """Take in what's visible around the person. A saved background is never touched,
        because each time the person is missed, a ghost of them would be painted into it."""
        if self.saved:
            return
        clear = (grow(person, 40) < 0.05).astype(np.uint8)
        self.streak = cv2.multiply(cv2.add(self.streak, 1), clear)
        steady = cv2.compare(self.streak, self.STEADY, cv2.CMP_GE)
        fresh = cv2.bitwise_and(steady, cv2.bitwise_not(self.known))
        cv2.accumulateWeighted(frame, self.picture, 1.0, fresh)
        cv2.accumulateWeighted(frame, self.picture, rate, cv2.bitwise_and(steady, self.known))
        cv2.bitwise_or(self.known, steady, self.known)

    def set(self, frames):
        """Use the median of frames of an empty room, and keep it."""
        self.picture[:] = np.median(np.stack(frames), axis=0)
        self.known[:] = 255
        self.saved = True

    @property
    def coverage(self):
        return float(np.count_nonzero(self.known)) / self.known.size

    def _relit(self, picture, frame, person):
        """`picture` with today's light: brightness and colour are matched area by area to what's
        visible around the person, and carried smoothly behind them."""
        visible = cv2.bitwise_and((grow(person, 40) < 0.05).astype(np.uint8), self.known // 255)
        if np.count_nonzero(visible) < 0.02 * visible.size:
            return picture

        # Things that moved, like the chair, say nothing about the light, so leave them out
        now, then = (cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), (0, 0), 3)
                     .astype(np.float32) for i in (frame, picture))
        overall = cv2.mean(now, visible)[0] / max(1.0, cv2.mean(then, visible)[0])
        ratio = (now + 8) / (then * overall + 8)
        lit = visible * ((ratio > 0.62) & (ratio < 1.6)).astype(np.uint8)
        if np.count_nonzero(lit) < 0.3 * np.count_nonzero(visible):
            lit = visible

        def spread(image):
            shown = cv2.bitwise_and(image, image, mask=lit)
            small = cv2.resize(shown, (80, 45), interpolation=cv2.INTER_AREA).astype(np.float32)
            return cv2.GaussianBlur(small, (0, 0), 5) + 0.03 * small.mean(axis=(0, 1)) + 0.02

        gain = np.clip(spread(frame) / spread(picture), 0.5, 2.0)
        gain = cv2.resize(gain, self.size, interpolation=cv2.INTER_CUBIC)
        return np.clip(picture * gain, 0, 255).astype(np.uint8)

    def moved(self, frame, person):
        """Whether the camera has been moved since. It takes the spots that are easiest to recognise, such as corners.
        If they're no longer where they were, it has. The light doesn't matter for that, and neither does a chair."""
        half = self.size[0] // 2, self.size[1] // 2
        clear = cv2.resize((grow(person, 40) < 0.05).astype(np.uint8), half, interpolation=cv2.INTER_NEAREST)
        finder, found, still = cv2.ORB_create(1000, fastThreshold=12), [], []
        for picture in (self.picture.astype(np.uint8), frame):
            small = cv2.resize(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), half, interpolation=cv2.INTER_AREA)
            spots, looks = finder.detectAndCompute(small, clear)
            best = sorted(range(len(spots)), key=lambda i: -spots[i].response)
            if len({(spots[i].pt[0] // 12, spots[i].pt[1] // 12) for i in best[:60]}) < 6:
                return False  # a white wall, or you're all that's in the picture: it can't tell
            found.append((np.float32([spots[i].pt for i in best]), looks[best]))
        for (there, looks), (others, theirs) in (found, found[::-1]):  # in bad light, only one of them has them all
            there, looks = there[:60], looks[:60]
            near = np.linalg.norm(there[:, None] - others, axis=2) < 2.5
            pairs = cv2.BFMatcher(cv2.NORM_HAMMING).match(looks, theirs, near.astype(np.uint8))
            still.append(sum(pair.distance < 64 for pair in pairs) / len(there))
        # Measured: at least 0.25 if it hasn't moved, and at most 0.2 if it has by 20 pixels or 3 degrees
        return max(still) < 0.2

    def render(self, frame, person):
        """The empty room, lit like `frame`, with never-seen areas guessed from around them."""
        picture = np.clip(self.picture, 0, 255).astype(np.uint8)
        if not np.any(self.known):
            return cv2.GaussianBlur(frame, (0, 0), 40)
        if not np.all(self.known):
            small = cv2.resize(picture, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
            known = cv2.resize(self.known, small.shape[1::-1], interpolation=cv2.INTER_AREA)
            guess = cv2.inpaint(small, (known < 250).astype(np.uint8), 4, cv2.INPAINT_TELEA)
            guess = cv2.resize(guess, self.size, interpolation=cv2.INTER_CUBIC)
            sure = cv2.erode(self.known, np.ones((9, 9), np.uint8))
            sure = cv2.GaussianBlur(sure, (9, 9), 0).astype(np.float32) / 255
            picture = cv2.blendLinear(picture, guess, sure, 1 - sure)
        return self._relit(picture, frame, person)

    def save(self, path):
        cv2.imencode(".png", self.picture.astype(np.uint8))[1].tofile(str(path))

    def load(self, path):
        image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != self.picture.shape:
            return False
        self.set([image])
        return True


class Vanishing:
    """What every way to disappear shares. Make one each time.

    `step` gives the next picture until `finished`. From then on it's exactly `room`."""

    LEVELS = np.arange(256, dtype=np.float32) / 255

    waiting = False  # whether it only goes on with `go_on`, when you make a second gesture
    calm = False  # ...and whether it has given up on that, and you look like yourself again
    needs_person = True  # in each step, where you are in the picture
    needs_face = False  # ...and where your face is, with `aim`
    needs_hands = False  # ...and your hands, with `behind`
    wants_hands = False  # ...or only what's known about them anyway, because it takes long to look for them
    behind = still = None  # the picture without you, and you, once you're cut out
    hands = ()  # the pixels where your hands were, first the one that made the gesture
    fingers = ()  # the 21 points of each of them, where they're known

    def __init__(self, room, person, side, seconds, seed=None):
        """`room` is the empty background. `side` is -1 or +1: which way things move."""
        self.room, self.side, self.seconds = room, side, seconds
        self.height, self.width = room.shape[:2]
        self.rng = np.random.default_rng(seed)
        self.clock = 0.0
        self.sparks = np.zeros((0, 10), np.float32)  # x y vx vy age life blue green red brightness

    def _add_sparks(self, x, y, vx, vy, life, colour, brightness):
        new = np.zeros((len(x), 10), np.float32)
        for i, column in enumerate((x, y, vx, vy)):
            new[:, i] = column
        new[:, 5], new[:, 6:9], new[:, 9] = life, colour, brightness
        self.sparks = np.concatenate([self.sparks, new])

    def _move_sparks(self, dt, jitter, gravity=0.0):
        s = self.sparks
        s[:, 4] += dt
        s = s[(s[:, 4] < s[:, 5]) & (s[:, 0] > 4) & (s[:, 0] < self.width - 5) & (s[:, 1] > 4)
              & (s[:, 1] < self.height - 5)]
        s[:, 0:2] += s[:, 2:4] * dt
        s[:, 2] += self.rng.normal(0, jitter, len(s)) * dt
        s[:, 3] += gravity * dt
        self.sparks = s[(s[:, 0] > 4) & (s[:, 0] < self.width - 5) & (s[:, 1] > 4)
                        & (s[:, 1] < self.height - 5)]

    def _glow(self, picture, layer):
        """Add light and the sparks, with a soft bloom around them. `layer` is a quarter as large."""
        s = self.sparks
        if len(s):
            fade = (s[:, 9] * (1 - smoothstep(s[:, 4] / s[:, 5])))[:, None]
            shade = s[:, 6:9] * fade
            np.add.at(layer, (s[:, 1].astype(int) // 4, s[:, 0].astype(int) // 4), 0.8 * shade)
        bloom = cv2.GaussianBlur(layer, (0, 0), 6) * 0.8 + cv2.GaussianBlur(layer, (0, 0), 1) * 0.8
        bloom = cv2.resize(np.clip(bloom, 0, 255).astype(np.uint8), (self.width, self.height),
                           interpolation=cv2.INTER_LINEAR)
        cv2.add(picture, bloom, picture)
        if len(s):  # a bright point in the middle of each spark
            size = np.where(s[:, 9] > 0.75, 2, 1)
            for oy in range(2):
                for ox in range(2):
                    on = size > max(ox, oy)
                    at = s[on, 1].astype(int) + oy, s[on, 0].astype(int) + ox
                    lit = picture[at] + 0.6 * shade[on] + 110 * fade[on]
                    picture[at] = np.minimum(255, lit).astype(np.uint8)

    def _noise(self, *cells):
        total = np.zeros((self.height, self.width), np.float32)
        weight = 1.0
        for n in cells:
            grid = self.rng.random((n * 9 // 16 + 2, n + 2), dtype=np.float32)
            total += weight * cv2.resize(grid, (self.width, self.height),
                                         interpolation=cv2.INTER_CUBIC)
            weight *= 0.55
        return total

    def _cut_out(self, frame, person):
        """Take you out of the picture: `behind` is what's left of it, and `still` is you, unless
        nobody's there. Its colours already have the share that they cover."""
        hole = grow(person, 22)
        self.behind = cv2.blendLinear(frame, self.room, 1 - hole, hole)
        # Only what's near a part that's surely you, or bits of your chair would come along. For this everyone is
        # made equally large, or people further away would lose their fingers
        sure = (person > 0.9).astype(np.uint8)
        scale = float(np.clip(140 / (np.sqrt(np.count_nonzero(sure)) + 1), 0.2, 1))
        sure = cv2.resize(sure, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        sure = cv2.dilate(cv2.erode(sure, np.ones((3, 3), np.uint8)), np.ones((7, 7), np.uint8))
        sure = cv2.GaussianBlur(sure.astype(np.float32), (3, 3), 0)
        solid = smoothstep((person - 0.45) / 0.45) * cv2.resize(sure, person.shape[::-1])
        x, y, w, h = cv2.boundingRect((solid > 0.02).astype(np.uint8))
        if w < 8 or h < 8:
            return
        box = np.s_[y:y + h, x:x + w]
        solid = solid[box]
        # The wall shines through your edge, so the colours there come from further inside
        inside = (person[box] > 0.97).astype(np.float32)
        small = cv2.resize(cv2.merge([inside] * 3) * frame[box], None, fx=0.25, fy=0.25,
                           interpolation=cv2.INTER_AREA)
        weight = cv2.resize(inside, small.shape[1::-1], interpolation=cv2.INTER_AREA)
        near = cv2.GaussianBlur(small, (0, 0), 2) / (cv2.GaussianBlur(weight, (0, 0), 2)[..., None] + 1e-3)
        near = cv2.resize(np.clip(near, 0, 255).astype(np.uint8), (w, h))
        you = cv2.blendLinear(frame[box], near, inside, 1 - inside)
        self.still = cv2.multiply(you, cv2.merge([solid] * 3), dtype=cv2.CV_8U), solid
        self.box = x, y, w, h

    @staticmethod
    def _extent(person):
        """The solid parts of the person, and the box around them: x0, x1, y0, y1."""
        solid = person > 0.5
        ys, xs = np.nonzero(solid[::4, ::4])
        if len(xs) < 20:
            solid = np.ones_like(solid)
            ys, xs = np.nonzero(solid[::4, ::4])
        return solid, *np.percentile(xs, [1, 99]) * 4, *np.percentile(ys, [1, 99]) * 4

    @staticmethod
    def _evenly(order, solid):
        """Scale `order` so that the person goes from 0 to just before 1."""
        low, high = np.percentile(order[solid], [0.2, 99.8])
        return np.clip((order - low) / (high - low), 0.0, 1.0).astype(np.float32) * 0.97


class Dust(Vanishing):
    """Dissolves the live picture of a person into drifting specks."""

    ASH = np.array([62, 72, 84], np.float32)  # warm grey-brown, in BGR

    def __init__(self, room, person, side, seconds=3.2, seed=None):
        """`side` is where the wind blows, and the edge of the body that goes first."""
        super().__init__(room, person, side, seconds, seed)
        self.order = self._make_order(person)
        self.order8 = np.round(self.order * 255).astype(np.uint8)
        self.cell_order = self.order[CELL // 2::CELL, CELL // 2::CELL]
        self.ash = np.empty_like(room)
        self.ash[:] = self.ASH.astype(np.uint8)
        self.flow = self._make_flow()
        self.specks = np.zeros((0, 11), np.float32)  # x y vx vy age life b g r drift size

    # -- set-up

    def _make_order(self, person):
        """When each pixel goes, 0..1: a sweep from one side, broken up by noise."""
        solid, x0, x1, y0, y1 = self._extent(person)
        across = np.clip((np.arange(self.width, dtype=np.float32) - x0) / max(1, x1 - x0), 0, 1)
        if self.side > 0:
            across = 1 - across
        down = np.clip((np.arange(self.height, dtype=np.float32) - y0) / max(1, y1 - y0), 0, 1)
        order = 0.72 * across[None, :] + 0.28 * down[:, None] + 0.55 * self._noise(7, 16, 40)
        grain = self.rng.random((self.height // CELL + 1, self.width // CELL + 1),
                                dtype=np.float32)
        order += 0.16 * cv2.resize(grain, None, fx=CELL, fy=CELL,
                                   interpolation=cv2.INTER_NEAREST)[:self.height, :self.width]
        return self._evenly(order, solid)

    def _make_flow(self):
        """A swirling wind map (1/8 size): the curl of smooth noise, so dust eddies."""
        hill = cv2.resize(self._noise(5, 11, 23), None, fx=0.125, fy=0.125,
                          interpolation=cv2.INTER_AREA)
        dy, dx = np.gradient(hill)
        flow = np.dstack([dy, -dx])
        return (flow / (np.abs(flow).mean() + 1e-6) * 42).astype(np.float32)

    # -- per frame

    @property
    def finished(self):
        return self.clock >= self.seconds and len(self.specks) == 0

    def step(self, frame, person, dt):
        """The next picture. `person` can be None once `clock` has passed `seconds`."""
        before = self._progress()
        self.clock += dt
        now = self._progress()
        picture = self._dissolve(frame, person, now)
        if before < 1.0:
            self._spawn(frame, person, before, now)
        self._blow(dt)
        self._draw(picture)
        return picture

    def _progress(self):
        x = min(1.0, self.clock / self.seconds)
        return x ** 1.25  # starts gently, then runs away

    def _dissolve(self, frame, person, now):
        if now >= 1.0:
            return self.room.copy()
        # Away from the body, ease from live video to the stored room so nothing is left behind
        settle = float(smoothstep((now - 0.55) / 0.45))
        picture = cv2.addWeighted(frame, 1 - settle, self.room, settle, 0)

        # The rest only touches the box around the body, to stay well inside the frame time
        body = grow(person, 18)
        x, y, w, h = cv2.boundingRect((body > 0).astype(np.uint8))
        if w == 0:
            return picture
        box = np.s_[y:y + h, x:x + w]
        body, order, solid = body[box], self.order8[box], np.minimum(1, person[box] * 1.5)
        gone = cv2.LUT(order, np.clip((now - self.LEVELS) * 80 + 0.5, 0, 1))
        # Parts just about to go turn dark and ashen
        char = np.clip(1 - (self.LEVELS - now) * 11, 0, 1) * 0.72 * min(1.0, now * 12)
        char = cv2.multiply(cv2.LUT(order, char.astype(np.float32)), solid)
        burnt = cv2.blendLinear(frame[box], self.ash[box], 1 - char, char)
        swap = settle + body * (gone - settle)
        picture[box] = cv2.blendLinear(burnt, self.room[box], 1 - swap, swap)
        return picture

    def _spawn(self, frame, person, before, now):
        cells = person[CELL // 2::CELL, CELL // 2::CELL]
        fresh = (self.cell_order > before) & (self.cell_order <= now) & (cells > 0.5)
        if before == 0:
            fresh |= (self.cell_order == 0) & (cells > 0.5)
        ys, xs = np.nonzero(fresh)
        ys, xs = np.repeat(ys, 2), np.repeat(xs, 2)  # two specks per patch, for thicker dust
        n = len(xs)
        if n == 0:
            return
        rng = self.rng
        new = np.zeros((n, 11), np.float32)
        new[:, 0], new[:, 1] = xs * CELL + 1, ys * CELL + 1
        new[:, 5] = 0.6 + 1.5 * rng.random(n) ** 1.6
        colour = frame[ys * CELL + CELL // 2, xs * CELL + CELL // 2].astype(np.float32)
        new[:, 6:9] = colour * (0.72 + 0.4 * rng.random((n, 1)))
        new[:, 9] = 0.45 + 1.1 * rng.random(n)
        new[:, 10] = rng.choice([1, 2, 3, 4], n, p=[0.22, 0.43, 0.28, 0.07])
        self.specks = np.concatenate([self.specks, new])

    def _blow(self, dt):
        s = self.specks
        if not len(s):
            return
        s[:, 4] += dt
        s = s[(s[:, 4] < s[:, 5]) & (s[:, 0] > -8) & (s[:, 0] < self.width + 8) & (s[:, 1] > -8)]
        gx = np.clip(s[:, 0] / 8, 0, self.flow.shape[1] - 1).astype(np.int32)
        gy = np.clip(s[:, 1] / 8, 0, self.flow.shape[0] - 1).astype(np.int32)
        swirl = self.flow[gy, gx]
        lift = smoothstep(s[:, 4] / 0.55)  # specks hang for a moment, then the wind takes them
        want_x = (self.side * 215 * s[:, 9] + swirl[:, 0] * 1.5) * lift
        want_y = (-88 * s[:, 9] + swirl[:, 1] * 1.5) * lift
        ease = min(1.0, dt * 7)
        s[:, 2] += (want_x - s[:, 2]) * ease
        s[:, 3] += (want_y - s[:, 3]) * ease
        s[:, 0] += s[:, 2] * dt
        s[:, 1] += s[:, 3] * dt
        self.specks = s

    def _draw(self, picture):
        s = self.specks
        if not len(s):
            return
        spent = s[:, 4] / s[:, 5]
        opacity = 1 - smoothstep((spent - 0.45) / 0.55)
        ashen = (0.75 * smoothstep(spent * 1.3))[:, None]
        colour = s[:, 6:9] * (1 - ashen) + self.ASH * ashen
        size = np.maximum(1, np.round(s[:, 10] * (1 - 0.55 * spent))).astype(np.int32)
        flat = picture.reshape(-1, 3)
        for n in range(1, 5):
            pick = np.nonzero(size == n)[0]
            if not len(pick):
                continue
            x = s[pick, 0].astype(np.int32) - n // 2
            y = s[pick, 1].astype(np.int32) - n // 2
            inside = (x >= 0) & (y >= 0) & (x < self.width - n) & (y < self.height - n)
            pick, start = pick[inside], (y[inside] * self.width + x[inside])
            a = opacity[pick][:, None]
            paint, keep = colour[pick] * a, 1 - a
            for oy in range(n):
                for ox in range(n):
                    if n == 4 and ox in (0, 3) and oy in (0, 3):
                        continue  # round off the big flakes
                    at = start + oy * self.width + ox
                    flat[at] = (flat[at] * keep + paint).astype(np.uint8)


class Illusion(Vanishing):
    """You were never there: a band of green-gold light rises through the person, who ripples as it
    comes and is gone behind it. The face goes last."""

    GREEN, GOLD = np.array([70, 255, 60], np.float32), np.array([70, 205, 255], np.float32)  # BGR
    SPARKS = 900  # a second

    def __init__(self, room, person, side, seconds=1.7, seed=None):
        super().__init__(room, person, side, seconds, seed)
        solid, _, _, y0, y1 = self._extent(person)
        up = 1 - (np.arange(self.height, dtype=np.float32) - y0) / max(1, y1 - y0)
        self.order = self._evenly(up[:, None] + 0.17 * self._noise(6, 14, 34), solid)
        self.order8 = np.round(self.order * 255).astype(np.uint8)
        self.rows, self.columns = np.mgrid[:self.height, :self.width].astype(np.float32)

    @property
    def finished(self):
        return self.clock >= self.seconds and len(self.sparks) == 0

    def step(self, frame, person, dt):
        """The next picture. `person` can be None once `clock` has passed `seconds`."""
        self.clock += dt
        now = float(smoothstep(self.clock / self.seconds))
        light = np.zeros((self.height // 4, self.width // 4), np.float32)
        if now < 1:
            picture = self._shimmer(frame, person, now, light)
            self._spawn(person, now, dt)
        else:
            picture = self.room.copy()
        self._move_sparks(dt, jitter=260)
        if now < 1 or len(self.sparks):
            self._glow(picture, light[..., None] * (self.GREEN * 0.85 + self.GOLD * 0.15))
        return picture

    def _shimmer(self, frame, person, now, light):
        settle = float(smoothstep((now - 0.55) / 0.45))
        picture = cv2.addWeighted(frame, 1 - settle, self.room, settle, 0)
        body = grow(person, 18)
        x, y, w, h = cv2.boundingRect((body > 0).astype(np.uint8))
        if w == 0:
            return picture
        box = np.s_[y:y + h, x:x + w]
        body, order, solid = body[box], self.order8[box], person[box]
        ahead = self.LEVELS - now  # how far the light still has to rise to get there

        # Just above the light, the picture of you ripples sideways like a disturbed reflection
        start = min(1.0, now * 12)  # so that it doesn't jump in on the first frame
        shake = (13 * start * np.exp(-(ahead / 0.13) ** 2)).astype(np.float32)
        wave = np.sin(np.arange(y, y + h, dtype=np.float32) / 7 + self.clock * 30)[:, None]
        shift = cv2.multiply(cv2.LUT(order, shake), body) * wave  # the wall behind stays still
        you = cv2.remap(frame, self.columns[box] + shift, self.rows[box], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)

        # ...turns green and see-through...
        tint = start * (0.12 + 0.5 * np.exp(-(np.maximum(0, ahead) / 0.16) ** 2))
        tint = cv2.multiply(cv2.LUT(order, tint.astype(np.float32)), solid)
        grey = cv2.cvtColor(you, cv2.COLOR_BGR2GRAY)
        green = cv2.merge([cv2.convertScaleAbs(grey, alpha=a) for a in (0.45, 1.25, 0.5)])
        you = cv2.blendLinear(you, green, 1 - tint, tint)

        # ...and is gone once the light has passed
        thin = 0.45 * start * np.exp(-(np.maximum(0, ahead) / 0.10) ** 2)
        gone = np.maximum(np.clip(0.5 - ahead * 45, 0, 1), thin)
        gone = cv2.LUT(order, gone.astype(np.float32))
        swap = settle + body * (gone - settle)
        picture[box] = cv2.blendLinear(you, self.room[box], 1 - swap, swap)

        edge = start * (0.75 * np.exp(-(ahead / 0.013) ** 2) + 0.13 * np.exp(-(ahead / 0.06) ** 2))
        edge = cv2.multiply(cv2.LUT(self.order8[::4, ::4].copy(), edge.astype(np.float32)),
                            person[::4, ::4].copy())
        light += edge * min(1.0, (1 - now) * 12)
        return picture

    def _spawn(self, person, now, dt):
        """Sparks leave the person where the light is."""
        ys, xs = np.nonzero((np.abs(self.order[::4, ::4] - now) < 0.03) & (person[::4, ::4] > 0.5))
        n = min(len(xs), self.rng.poisson(self.SPARKS * dt))
        if not n:
            return
        pick, rng = self.rng.integers(0, len(xs), n), self.rng
        vx, vy = rng.normal(0, 45, n) + 25 * self.side, -rng.uniform(30, 190, n)
        life, gold = rng.uniform(0.25, 0.85, n), rng.random(n)[:, None] < 0.35
        self._add_sparks(xs[pick] * 4, ys[pick] * 4, vx, vy, life,
                         np.where(gold, self.GOLD, self.GREEN), rng.uniform(0.4, 1.0, n))


class Bifrost(Vanishing):
    """The rainbow bridge slams down on you, pulls you up into the light, and is gone."""

    SLAM, LIFT = 0.08, 0.48  # when the beam lands, and when you rise. The end is at 1
    FLASH, LEAVE = 0.40, 0.25  # seconds before the end: you're gone, and the beam shoots up

    def __init__(self, room, person, side, seconds=2.4, seed=None, rest=0.0):
        """The beam is out of sight after `seconds`. The empty room stays for `rest` seconds more."""
        super().__init__(room, person, side, seconds, seed)
        self.rest = rest
        self.gone = max(self.LIFT + 0.05, 1 - self.FLASH / seconds)
        _, x0, x1, _, _ = self._extent(person)
        self.middle = (x0 + x1) / 2
        self.reach = float(np.clip(0.56 * (x1 - x0), 170, 480))  # half as wide as the beam gets
        self.x = np.arange(0, self.width, 2, dtype=np.float32) - self.middle
        self.y = np.arange(0, self.height, 8, dtype=np.float32)
        self.streaks = self._make_streaks(tall=len(self.y) * 4)

    def _make_streaks(self, tall):
        """White light in fine upright threads, with the rainbow in it, mostly along the edges. It
        repeats downwards, so that it can keep moving."""
        wide = len(self.x)
        across = self.x / self.reach
        threads = cv2.GaussianBlur(self.rng.random((1, wide), dtype=np.float32), (0, 0), 1.6)[0]
        threads = np.clip((threads - threads.mean()) / threads.std() * 0.07 + 1.0, 0.86, 1.15)
        drift = cv2.GaussianBlur(self.rng.random((1, wide), dtype=np.float32), (0, 0), 14)[0]
        hue = (0.45 * across + 1.5 * (drift - drift.mean()) + 0.5) % 1.0
        hsv = np.stack([hue * 179, np.full(wide, 235), np.full(wide, 255)], axis=1)
        colour = cv2.cvtColor(hsv[None].astype(np.uint8), cv2.COLOR_HSV2BGR)[0].astype(np.float32)
        tint = (0.07 + 0.27 * np.clip(np.abs(across), 0, 1) ** 2.5)[:, None]
        colour = 255 - tint * (255 - colour)
        rows = self.rng.random((tall // 6, wide // 5), dtype=np.float32)
        rows = np.concatenate([rows[-2:], rows, rows[:2]])  # so that the end fits the beginning
        clouds = cv2.resize(rows, (wide, len(rows) * 6), interpolation=cv2.INTER_CUBIC)[12:-12]
        light = threads * (0.88 + 0.22 * clouds)
        return np.concatenate([light, light[:len(self.y)]])[..., None] * colour

    @property
    def finished(self):
        return self.clock >= self.seconds + self.rest and len(self.sparks) == 0

    def step(self, frame, person, dt):
        """The next picture. `person` can be None once `clock` has passed `seconds`."""
        self.clock += dt
        now = self.clock / self.seconds
        picture = self._people(frame, person, now) if now < self.gone else self.room.copy()
        if now < 1:
            self._beam(picture, now)
            self._throw(now, dt)
        self._move_sparks(dt, jitter=120, gravity=520)
        if len(self.sparks):
            self._glow(picture, np.zeros((self.height // 4, self.width // 4, 3), np.float32))
        flash = 0.45 * np.exp(-((now - self.SLAM - 0.02) / 0.04) ** 2) \
            + 0.8 * np.exp(-((now - self.gone) * self.seconds / 0.12) ** 2)
        if flash > 0.01 and now < 1:
            picture = cv2.convertScaleAbs(picture, alpha=1 - flash, beta=255 * flash)
        shake = 9 * float(np.exp(-max(0.0, now - self.SLAM) / 0.09)) * (self.SLAM < now < self.LIFT)
        if shake > 0.6:
            dx, dy = self.rng.uniform(-shake, shake, 2)
            picture = cv2.warpAffine(picture, np.float32([[1, 0, dx], [0, 1, dy]]),
                                     (self.width, self.height), borderMode=cv2.BORDER_REPLICATE)
        return picture

    def _people(self, frame, person, now):
        """You in the room: first as you are, then lit up, then stretched up into the light."""
        settle = float(smoothstep((now - self.SLAM) / (self.LIFT - self.SLAM)))
        if settle <= 0:
            return frame.copy()
        picture = cv2.addWeighted(frame, 1 - settle, self.room, settle, 0)
        body = grow(person, 5)
        x, y, w, h = cv2.boundingRect((body > 0).astype(np.uint8))
        if w == 0:
            return picture
        lift = max(0.0, (now - self.LIFT) / (self.gone - self.LIFT))
        you, body = frame[y:, x:x + w], body[y:, x:x + w]
        lit = 0.9 * settle * np.exp(-(self.x[x // 2:(x + w + 1) // 2] / self.reach) ** 2).mean()
        you = cv2.convertScaleAbs(you, alpha=1 + 0.45 * lit, beta=20 * lit + 150 * lift)
        if lift > 0:
            rise = (self.height * 1.1) * lift ** 2.2
            top = max(0, int(y - rise))
            # What's below the picture's edge isn't known, so your lowest row becomes a trail of light
            move = np.float32([[1, 0, 0], [0, 1 + 1.6 * lift ** 2, y - rise - top]])
            size = w, self.height - top
            how = dict(flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            you, body = (cv2.warpAffine(part, move, size, **how) for part in (you, body))
            blur = 1 + 2 * int(45 * lift)
            you = cv2.blur(you, (1, blur))
            body = cv2.blur(body, (1 + 2 * int(6 * lift), blur)) * float(1 - smoothstep((lift - 0.45) / 0.5))
            y = top
        picture[y:, x:x + w] = cv2.blendLinear(you, picture[y:, x:x + w], body, 1 - body)
        return picture

    def _beam(self, picture, now):
        fall = min(1.0, now / self.SLAM)
        leave = float(np.clip(1 - (1 - now) * self.seconds / self.LEAVE, 0, 1)) ** 1.5
        opened = float(smoothstep((now - self.SLAM * 0.7) / 0.13))
        half = self.reach * (0.10 + 0.90 * opened) * (1 - 0.93 * leave) * (1 + 0.03 * np.sin(self.clock * 38))
        far = np.abs(self.x)
        beam = 1 / (1 + np.exp(np.clip((far - half) / (0.05 * half + 3), -30, 30)))
        core = np.exp(-(self.x / (0.30 * half + 1)) ** 2)
        # It gets thicker while it's on you, until nothing shows through
        solid = 0.62 + 0.30 * float(smoothstep((now - self.SLAM) / (self.LIFT - self.SLAM))) \
            + 0.08 * float(smoothstep((now - self.LIFT) / (0.6 * (self.gone - self.LIFT))))
        air = np.exp(-far / (0.9 * half + 60))
        down = np.ones_like(self.y)
        if fall < 1:
            down = 1 / (1 + np.exp(np.clip((self.y - fall * (self.height + 120)) / 14, -30, 30)))
        if leave > 0:  # it's pulled up again, from the bottom
            down = 1 / (1 + np.exp(np.clip((self.y - (1.1 - 1.35 * leave) * self.height) / 40, -30, 30)))
        rows = len(self.streaks) - len(self.y)
        start = int(-self.clock * 330) % rows
        layer = self.streaks[start:start + len(self.y)] * (solid * beam)[None, :, None]
        layer += np.outer(np.ones_like(self.y), 45 * core * beam + 26 * air)[..., None]
        layer *= down[:, None, None]
        layer = np.clip(layer, 0, 255).astype(np.uint8)
        # The beam is in front of what's there, and isn't just added to it
        inside = np.nonzero(beam > 0.02)[0]
        columns = np.s_[:, inside[0] * 2:inside[-1] * 2 + 2]
        dim = 1 - solid * np.outer(down, beam[inside[0]:inside[-1] + 1])
        dim = cv2.resize((dim * 255).astype(np.uint8), (2 * (inside[-1] - inside[0] + 1), self.height))
        picture[columns] = cv2.multiply(picture[columns], cv2.merge([dim] * 3), scale=1 / 255)
        cv2.add(picture, cv2.resize(layer, (self.width, self.height), interpolation=cv2.INTER_LINEAR),
                picture)

    def _throw(self, now, dt):
        """Sparks fly from where the beam hits, and a last few when it's gone."""
        rate = 2600 * np.exp(-((now - self.SLAM - 0.04) / 0.067) ** 2) \
            + (420 if self.SLAM < now < self.gone else 0)
        n = self.rng.poisson(rate * dt)
        if not n:
            return
        rng = self.rng
        way = rng.choice([-1, 1], n)
        x = self.middle + way * self.reach * rng.uniform(0.5, 1.0, n)
        y = self.height * rng.uniform(0.55, 0.985, n)
        hsv = np.stack([rng.uniform(0, 179, n), np.full(n, 150), np.full(n, 255)], axis=1)
        colour = cv2.cvtColor(hsv[None].astype(np.uint8), cv2.COLOR_HSV2BGR)[0]
        self._add_sparks(np.clip(x, 6, self.width - 7), y, way * rng.uniform(60, 460, n),
                         -rng.uniform(40, 420, n), rng.uniform(0.2, 0.75, n), colour,
                         rng.uniform(0.4, 1.0, n))


class Blast(Vanishing):
    """A beam of light bursts out of you, down past the edge of the picture. Then it swings up right into the camera,
    which sees nothing else any more, and you're gone. `_from`, `_heading` and `_kindle` say where it starts."""

    needs_person, needs_face = False, True  # you're there until the light covers everything
    SWING = 0.65  # seconds it takes from the edge to the camera
    BLIND = 0.15  # seconds that its middle shines right into the camera
    AFTER = 0.55  # seconds in which the last light fades
    THICK, STRIP, PALER = 1.45, 0.11, 0.22  # its radius in eye distances, and how far the white and the pale light
    # around that reach, as shares of the radius
    STARTS, OPENS = 1.0, 0.0  # how much of the radius it starts with, and after which share of the way it has all
    FAR = 1.2  # how far from the camera it goes by at first, as seen at your distance, in widths of the picture
    FLARE = 4.4  # how long the thin line of light is where it starts, in eye distances
    DARKENS = 1.3, 1.3, 0.5  # how much of the blue, green and red around it gets lost
    WHITE = PALE = COLOUR = EMBER = HOTTER = None  # from its middle to its edge, and its sparks

    def __init__(self, room, person, side, fires=0.4, ends=2.6, seed=None, rest=0.0):
        """The beam fires at `fires` seconds. At `ends` it has filled the picture, and you're gone."""
        super().__init__(room, person, side, ends + self.AFTER, seed)
        self.fires, self.ends, self.rest = fires, ends, rest
        self.y, self.x = (np.mgrid[0:self.height // 4, 0:self.width // 4] * 4 + 2).astype(np.float32)
        cloud = np.tile(self.rng.random((1, 512), dtype=np.float32), 3)  # so that its ends fit
        self.cloud = cv2.GaussianBlur(cloud, (0, 0), 3)[0, 512:1024]
        self.cloud = (self.cloud - self.cloud.mean()) / self.cloud.std()

    @property
    def finished(self):
        return self.clock >= self.seconds + self.rest and len(self.sparks) == 0

    def step(self, frame, person, dt):
        """The next picture. `person` isn't used."""
        self.clock += dt
        t = self.clock
        picture = (frame if t < self.ends else self.room).copy()
        if t < self.ends:
            glow = float(smoothstep(t / self.fires))
            firing = float(smoothstep((t - self.fires) / 0.12))
            dark = 0.25 * glow + 0.20 * firing  # everything else gets darker, and has a bit of its colour
            picture = cv2.multiply(picture, (*(1 - share * dark for share in self.DARKENS), 0))
            self._kindle(picture, glow, firing)
            if firing > 0:
                self._beam(picture, firing)
                self._throw(dt)
        self._move_sparks(dt, jitter=200, gravity=160)
        if len(self.sparks):
            self._glow(picture, np.zeros((self.height // 4, self.width // 4, 3), np.float32))
        after = t - self.ends  # the white of the beam cools down
        flash = 0.0 if after < 0 else 1 - float(smoothstep(after / self.AFTER))
        if flash > 0.01:
            cool = float(np.clip(1 - after / (0.6 * self.AFTER), 0, 1)) ** 1.5
            light = np.full_like(picture, (self.COLOUR + cool * (self.WHITE - self.COLOUR)).astype(np.uint8))
            picture = cv2.addWeighted(picture, 1 - flash, light, flash, 0)
        shake = (7 * float(np.exp(-max(0.0, t - self.fires) / 0.5)) + 8 * self._swung()) \
            * (self.fires < t < self.ends)
        if shake > 0.6:
            dx, dy = self.rng.uniform(-shake, shake, 2)
            picture = cv2.warpAffine(picture, np.float32([[1, 0, dx], [0, 1, dy]]),
                                     (self.width, self.height), borderMode=cv2.BORDER_REPLICATE)
        return picture

    def _from(self):
        """How large an eye distance is, and the pixels where the beam starts."""
        raise NotImplementedError

    def _heading(self):
        """The direction of the beam in the picture: down, and a bit to where your nose points."""
        way = np.float32([1.2 * np.clip(self._turned(), -0.5, 0.5), 1])
        return way / np.linalg.norm(way)

    def _turned(self):
        """How far your nose is to the right of the middle between your eyes, in eye distances."""
        raise NotImplementedError

    def _kindle(self, picture, glow, firing):
        """The light where the beam starts, which comes first. Both go from 0 to 1."""
        raise NotImplementedError

    def _swung(self):
        """How far the beam has turned: 0 is down, 1 is with its middle right at the camera."""
        start = self.ends - self.BLIND - self.SWING
        return float(np.clip((self.clock - start) / self.SWING, 0, 1)) ** 1.2

    @staticmethod
    def _disc(ahead, side, past):
        """A beam in perspective is a row of discs that look larger the closer they are. `past` is how
        far from the camera it goes by, as seen at your distance. For each pixel, this finds the disc
        that covers it best (1 is at your eye, 0 at the camera) and how far from its middle it is."""
        ahead = ahead + past
        disc = np.clip(ahead * past / (ahead * ahead + side * side + 1e-3), 0, 1)
        return disc, cv2.sqrt((ahead * disc - past) ** 2 + (side * disc) ** 2)

    def _beam(self, picture, firing):
        """A white strip from each place where it starts, in one coloured glow. Once a beam goes by the camera at less
        than its own radius, the camera is inside it. At the end that's true for the strips as well, so
        they fill the picture, and it isn't over before that."""
        (size, starts), swung, heading = self._from(), self._swung(), self._heading()
        middle = starts.mean(axis=0)
        radius = float(max(41.0, size) * self.THICK * (0.6 + 0.4 * firing) * (1 + 0.03 * np.sin(self.clock * 31)))
        far = self.FAR * self.width  # it looks twice as large when it's twice as close, at a steady pace
        past = float(far * (0.02 * radius / far) ** swung)
        part = np.s_[:]
        if past > 4 * radius:  # until it opens up, there's nothing far above your head
            above = int(np.clip((middle[1] - 4 * size) / 4, 0, self.height // 4 - 1))
            part, picture = np.s_[above:], picture[above * 4:]
        x, y = self.x[part] - float(middle[0]), self.y[part] - float(middle[1])
        hx, hy = float(heading[0]), float(heading[1])
        ahead, side = x * hx + y * hy, y * hx - x * hy
        disc, across = self._disc(ahead, side, past)
        if self.STARTS < 1:
            radius = radius * (self.STARTS + (1 - self.STARTS) * smoothstep((1 - disc) / self.OPENS))
        across, side = across / radius, side * disc
        strip = None
        for start in starts - middle:
            forward, aside = float(start @ heading), float(start[1] * hx - start[0] * hy)
            _, away = self._disc(ahead - forward, side / np.maximum(disc, 1e-3) - aside, past)
            strip = away if strip is None else np.minimum(strip, away)
        strip = strip / radius
        # Fine threads in the colour, which race along the beam
        thread = self.cloud[(side / radius * 90).astype(np.int32) & 511]
        rush = self.cloud[(ahead * 0.12 - self.clock * 700 + 40 * thread).astype(np.int32) & 511]
        shown = np.clip((firing * 1.3 * self.width - ahead) / 90, 0, 1)
        tint = shown * cv2.exp(-(across * across) ** 2)
        # You show through it near your face, until it turns towards the camera
        thick = 0.40 + 0.52 * smoothstep(ahead / (1.8 * size))
        solid = tint * (thick + (1 - thick) * swung)
        core = (strip / (self.STRIP + 0.009 * rush * (1 - swung))) ** 2
        white, pale = shown * cv2.exp(-core * core), shown * cv2.exp(-(strip / self.PALER) ** 2)
        for start in starts - middle:
            white = np.maximum(white, 1.2 * firing * cv2.exp(
                -((x - float(start[0])) ** 2 + (y - float(start[1])) ** 2) / (0.28 * size) ** 2))
        line = cv2.exp(-(y / (0.035 * size + 2)) ** 2) * np.clip(1 - np.abs(x) / (self.FLARE * size), 0, 1)
        white = np.clip(white + 0.45 * firing * line * (1 - swung), 0, 1)
        light = np.clip(1 + (0.05 * thread + 0.04 * rush) * (1 - white), 0.6, 1.3)
        colour = (self.COLOUR * light[..., None] * (1 - pale[..., None]) + self.PALE * pale[..., None])
        colour += white[..., None] * (self.WHITE - colour)
        solid = np.maximum(solid, np.clip(np.maximum(white, 0.9 * pale), 0, 1))
        glow = shown * cv2.exp(-1.3 * across) * (1 - solid) * 0.8
        layer = colour * solid[..., None] + glow[..., None] * self.COLOUR
        size = picture.shape[1::-1]
        layer = cv2.resize(np.clip(layer, 0, 255).astype(np.uint8), size, interpolation=cv2.INTER_LINEAR)
        dim = cv2.merge([cv2.resize(((1 - solid) * 255).astype(np.uint8), size)] * 3)
        picture[:] = cv2.add(cv2.multiply(picture, dim, scale=1 / 255), layer)

    def _throw(self, dt):
        """Embers that fly along with the beam. The last ones are still falling when you're gone."""
        n = self.rng.poisson((240 + 900 * (self.clock > self.ends - 0.3)) * dt)
        if n:
            rng, (size, starts), heading = self.rng, self._from(), self._heading()
            at = starts.mean(axis=0) + heading * rng.uniform(0.3 * size, 0.8 * self.height, (n, 1))
            at += rng.normal(0, 1.1 * size + 0.25 * self.height * self._swung(), (n, 2))
            at = at[((at > 5) & (at < (self.width - 6, self.height - 6))).all(axis=1)]
            n = len(at)
            speed = heading * rng.uniform(30, 500, (n, 1)) + rng.normal(0, 90, (n, 2))
            hot = rng.random((n, 1)) ** 2
            self._add_sparks(at[:, 0], at[:, 1], speed[:, 0], speed[:, 1], rng.uniform(0.3, 0.9, n),
                             self.EMBER + hot * self.HOTTER, rng.uniform(0.4, 1.0, n))


class OpticBlast(Blast):
    """Your eyes light up first, and a red beam bursts out of them."""

    WHITE, PALE, COLOUR = (np.float32(c) for c in ([250, 240, 255], [215, 120, 255], [38, 26, 250]))
    EMBER, HOTTER = np.float32([30, 60, 255]), np.float32([90, 150, 0])

    def __init__(self, room, person, side, fires=0.4, ends=2.6, seed=None, rest=0.0, face=None):
        super().__init__(room, person, side, fires, ends, seed, rest)
        _, x0, x1, y0, _ = self._extent(person)
        if x1 <= x0:
            x0, x1, y0 = 0.3 * self.width, 0.7 * self.width, 0.2 * self.height
        apart, middle = 0.11 * (x1 - x0), (x0 + x1) / 2  # a guess, for when your face isn't found
        eyes = y0 + 1.9 * apart
        self.face = np.float32([(middle - apart / 2, eyes), (middle + apart / 2, eyes),
                                (middle, eyes + 0.6 * apart)])
        self.found = False
        self.aim(face)

    def aim(self, face):
        """Follow your eyes. `face` has the pixels of both eyes and the nose first, or is None."""
        if face is not None:
            face = np.float32(face[:3])
            self.face = self.face + 0.6 * (face - self.face) if self.found else face
            self.found = True

    def _from(self):
        return max(24.0, float(np.linalg.norm(self.face[1] - self.face[0]))), self.face[:2]

    def _turned(self):
        return (self.face[2][0] - self.face[:2, 0].mean()) / self._from()[0]

    def _kindle(self, picture, glow, firing):
        """The light in your eyes, which joins up into one line, like his visor."""
        size, middle = self._from()[0], self.face[:2].mean(axis=0)
        reach = int(2.2 * size)
        x0, y0 = np.maximum(0, middle.astype(int) - reach)
        x1, y1 = min(self.width, int(middle[0]) + reach), min(self.height, int(middle[1]) + reach)
        if x1 <= x0 or y1 <= y0:
            return
        y, x = np.mgrid[y0:y1:2, x0:x1:2].astype(np.float32)
        (ax, ay), (bx, by) = (self.face[1] - self.face[0]) / size, middle
        along, across = (x - bx) * ax + (y - by) * ay, (y - by) * ax - (x - bx) * ay
        light = cv2.exp(-(across / (0.10 * size)) ** 2 - ((along / (0.95 * size)) ** 2) ** 2) * glow
        halo = 0
        for eye in self.face[:2]:
            away = np.hypot(x - eye[0], y - eye[1]) / size
            light = light + 1.3 * glow * cv2.exp(-(away / (0.10 + 0.10 * glow)) ** 2)
            halo = halo + 0.55 * glow * cv2.exp(-away / 0.42)
        halo = halo * np.clip(1.6 - np.hypot(x - bx, y - by) / (1.35 * size), 0, 1)
        layer = np.clip(light + halo, 0, 1)[..., None] * self.COLOUR \
            + np.clip(light - 0.45, 0, 1)[..., None] * (self.WHITE - self.COLOUR)
        part = picture[y0:y1, x0:x1]
        layer = cv2.resize(np.clip(layer, 0, 255).astype(np.uint8), (x1 - x0, y1 - y0))
        cv2.add(part, layer, part)


class Shrink(Vanishing):
    """You shrink within a moment, down out of the picture. See-through copies of the sizes you just
    had stay behind and fade, like in stop motion. In the film they're likened to onion skins."""

    TRAIL = 8  # copies
    FADE = 0.45  # seconds each of them lasts
    SMALLEST = 0.10  # your size when you're out of the picture
    THIN, EDGE = 0.34, 0.60  # how solid a copy is, and its outline
    LIGHT = np.float32([255, 244, 232])  # of the outline

    def __init__(self, room, person, side, starts=0.1, ends=0.55, seed=None, rest=0.0):
        """You start to shrink at `starts` seconds, and are out of the picture at `ends`."""
        super().__init__(room, person, side, ends, seed)
        self.starts, self.rest, self.person = starts, rest, person
        self.trail = []  # (when it was left behind, its place, its colours, how solid it is)

    @property
    def finished(self):
        return self.clock >= self.seconds + max(self.FADE, self.rest)

    def step(self, frame, person, dt):
        """The next picture. `person` is only needed until you start to shrink."""
        self.clock += dt
        if self.clock < self.starts:
            self.person = self.person if person is None else person
            return frame
        if self.behind is None:
            self._cut_out(frame, self.person if person is None else person)
            self.needs_person = False
            if self.still is not None:
                # Everything shrinks towards here. It's below the picture, so where that cuts you off never shows
                (x, y, w, _), columns = self.box, self.still[1].sum(axis=0)
                self.towards = x + float((columns * np.arange(w)).sum() / columns.sum()), \
                    self.height + 0.12 * (self.height - y)
        if self.clock >= self.seconds + self.FADE:
            return self.room.copy()
        done = (self.clock - self.starts) / (self.seconds - self.starts)
        settle = float(smoothstep(done))
        picture = cv2.addWeighted(self.behind, 1 - settle, self.room, settle, 0)
        if self.still is not None:
            while len(self.trail) < self.TRAIL and self._when(len(self.trail)) <= min(done, 1):
                self._leave_copy(len(self.trail))
            self._draw_trail(picture)
            if done < 1:
                self._draw(picture, self.SMALLEST ** (done ** 1.25))
        return picture

    def _when(self, number):
        """How far you are when you leave this copy behind. Each is smaller by the same factor."""
        return (number / self.TRAIL) ** (1 / 1.25)

    def _place(self, size, part=1):
        """Where you are at this size, and which part of you is in the picture, at 1/`part` of it."""
        x, y, w, h = self.box
        left, top = (round((to + size * (at - to)) / part) for at, to in zip((x, y), self.towards))
        w, h = max(1, round(w * size / part)), max(1, round(h * size / part))
        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(self.width // part, left + w), min(self.height // part, top + h)
        if x1 <= x0 or y1 <= y0:
            return None
        return (w, h), np.s_[y0:y1, x0:x1], np.s_[y0 - top:y1 - top, x0 - left:x1 - left]

    def _draw(self, picture, size):
        where = self._place(size)
        if where:
            to, box, part = where
            you, solid = (cv2.resize(i, to, interpolation=cv2.INTER_AREA)[part] for i in self.still)
            around = cv2.convertScaleAbs(cv2.merge([solid] * 3), alpha=-255, beta=255)
            picture[box] = cv2.add(cv2.multiply(picture[box], around, scale=1 / 255), you)

    def _leave_copy(self, number):
        where = self._place(self.SMALLEST ** (number / self.TRAIL), 2)
        if where is None:
            self.trail.append(None)
            return
        to, box, part = where
        you, solid = (cv2.resize(i, to, interpolation=cv2.INTER_AREA) for i in self.still)
        around = cv2.copyMakeBorder(solid, 2, 0, 2, 2, cv2.BORDER_CONSTANT, value=0)
        inner = cv2.erode(around, np.ones((5, 5), np.uint8))[2:, 2:-2]
        edge = self.EDGE * cv2.GaussianBlur(np.clip(solid - inner, 0, 1), (3, 3), 0)
        colours = self.THIN * (1 - edge[..., None]) * you + edge[..., None] * self.LIGHT
        when = self.starts + self._when(number) * (self.seconds - self.starts)
        solid = cv2.merge([edge + self.THIN * (1 - edge) * solid] * 3)
        self.trail.append((when, box, colours[part].astype(np.float32), solid[part].copy()))

    def _draw_trail(self, picture):
        """The largest is at the back, and fades first. The others are all inside its place."""
        if not any(self.trail):
            return
        rows, columns = next(filter(None, self.trail))[1]
        top, left = rows.start, columns.start
        layer = np.zeros((rows.stop - top, columns.stop - left, 3), np.float32)
        clear = np.ones_like(layer)
        for when, box, colours, solid in filter(None, self.trail):
            strength = 1 - float(smoothstep((self.clock - when) / self.FADE))
            if strength > 0:
                part = np.s_[box[0].start - top:box[0].stop - top, box[1].start - left:box[1].stop - left]
                keep = cv2.addWeighted(solid, -strength, solid, 0, 1)
                layer[part] = cv2.scaleAdd(colours, strength, cv2.multiply(layer[part], keep))
                clear[part] = cv2.multiply(clear[part], keep)
        place = np.s_[2 * top:2 * rows.stop, 2 * left:2 * columns.stop]
        size = 2 * layer.shape[1], 2 * layer.shape[0]
        layer, clear = (cv2.resize(cv2.convertScaleAbs(i, alpha=a), size)
                        for i, a in ((layer, 1), (clear, 255)))
        picture[place] = cv2.add(cv2.multiply(picture[place], clear, scale=1 / 255), layer)


class Stretch(Vanishing):
    """You're made of rubber. Your head shoots out of one side of the picture, and because your other
    side holds on, you're a band all the way across it. Then that lets go, and snaps after you.

    You only move sideways, so where the edge of the picture cuts you off never shows. This works as if you
    go to the right. For the left, everything is mirrored."""

    SNAP = 0.24  # seconds from when you let go until you're gone
    TAUT = 0.30  # the share of the time before it in which the band is held
    GRID = 8  # how you're deformed is worked out for one in so many pixels
    THINNER = 0.32  # how much thinner a stretched part gets
    LAG = 0.08  # seconds that the bottom of you is behind your head

    def __init__(self, room, person, side, starts=0.05, snaps=0.65, seed=None, rest=0.0, face=None):
        """You start to stretch at `starts` seconds and let go at `snaps`. `face` has the pixels of the
        eyes, nose, mouth and ears."""
        super().__init__(room, person, side, snaps + self.SNAP, seed)
        self.starts, self.snaps, self.rest, self.person, self.face = starts, snaps, rest, person, face

    @property
    def finished(self):
        return self.clock >= self.seconds + max(0.1, self.rest)

    def step(self, frame, person, dt):
        """The next picture. `person` is only needed until you start to stretch."""
        self.clock += dt
        if self.clock < self.starts:
            self.person = self.person if person is None else person
            return frame
        if self.needs_person:
            self._cut_out(frame, self.person if person is None else person)
            self.needs_person = False
            if self.still is not None:
                self._plan()
        if self.clock >= self.seconds:
            return self.room.copy()
        settle = float(smoothstep(1.3 * (self.clock - self.starts) / (self.seconds - self.starts)))
        picture = cv2.addWeighted(self.behind, 1 - settle, self.room, settle, 0)
        if self.still is not None:
            self._draw(picture)
        return picture

    def _plan(self):
        """Which parts of you stretch. Your face doesn't, or nobody would know you, and neither does
        the hand that holds on."""
        x, y, w, h = self.box
        you, solid = self.still
        if len(self.hands) > 1:  # the first one moved furthest, and you follow it. The other one holds on
            self.side = 1 if self.hands[0][0] >= self.hands[1][0] else -1
        self.layer = cv2.merge([*cv2.split(you), cv2.convertScaleAbs(solid, alpha=255)])
        self.left = x if self.side > 0 else self.width - x - w
        if self.side < 0:
            self.layer = cv2.flip(self.layer, 1)

        def across(at):  # from the edge of you that holds on
            return (at if self.side > 0 else self.width - 1 - at) - self.left
        if self.face is not None:
            middle = across(float(self.face[:4, 0].mean()))
            half = max(0.75 * abs(self.face[4, 0] - self.face[5, 0]), 1.4 * abs(self.face[0, 0] - self.face[1, 0]))
            eyes, mouth = float(self.face[:2, 1].mean()), float(self.face[3, 1])
            chin = mouth + 0.7 * (mouth - eyes)
        else:  # it's probably what's at the top
            columns = self.layer[:max(1, int(0.35 * h)), :, 3].sum(axis=0, dtype=np.float64) + 1e-6
            middle = float((columns * np.arange(w)).sum() / columns.sum())
            half = 1.6 * float(np.sqrt((columns * (np.arange(w) - middle) ** 2).sum() / columns.sum()))
            chin = y + 0.45 * h
        head = float(np.clip(middle - half, 0.2 * w, 0.8 * w))
        holds = min((across(float(hand[0])) + 0.06 * self.width for hand in self.hands), default=0.15 * head)
        holds = float(np.clip(holds, 0.1 * head, 0.5 * head))
        self.at = np.linspace(0, w, 120)
        loose = smoothstep((self.at - 0.7 * holds) / (0.5 * holds)) \
            * (1 - smoothstep((self.at - head) / (0.35 * (head - holds)) + 1))
        reach = np.cumsum(0.04 + loose)
        self.reach = (reach - reach[0]) / (reach[-1] - reach[0])
        # Far enough for your head to be out of the picture
        self.far = (self.width + 12 - self.left - head) / float(np.interp(head, self.at, self.reach))
        self.rows, self.columns = ((np.arange(size // self.GRID, dtype=np.float32) + 0.5) * self.GRID - 0.5
                                   for size in (self.height, self.width))
        self.late = self.LAG * smoothstep((self.rows - chin) / max(60.0, self.height - chin))

    def _pulled(self, when):
        """How far your head is at that time: 0 is where it was, and 1 is out of the picture."""
        done = np.clip((when - self.starts) / ((1 - self.TAUT) * (self.snaps - self.starts)), 0, 1)
        return done ** 2.2 - 0.025 * np.sin(np.pi * np.clip(done / 0.45, 0, 1))  # first a bit the other way

    def _where(self, late):
        """Where each part of you is now, in a row that's this many seconds late."""
        where = self.left + self.at + self.far * self.reach * self._pulled(self.clock - late)
        if self.clock > self.snaps:  # the loose end catches up with the rest, and takes it along
            gone = np.clip((self.clock - self.snaps) / self.SNAP, 0, 1)
            loose = self.left + self.at + (self.width + 12 - self.left) * gone ** 1.5
            where = np.logaddexp(where / 25, loose / 25) * 25
        return where

    def _draw(self, picture):
        across = np.empty((len(self.rows), len(self.columns)), np.float32)
        beyond = 3.0 * self.width
        parts = np.concatenate([[-beyond], self.at, [self.at[-1] + beyond]])
        for i, late in enumerate(self.late):
            where = self._where(late)
            across[i] = np.interp(self.columns, [where[0] - beyond, *where, where[-1] + beyond], parts)
        where = self._where(self.LAG / 3)
        thin = np.maximum(1, np.gradient(where) / np.gradient(self.at)) ** -self.THINNER
        thin = np.interp(self.columns, where, thin).astype(np.float32)[None]
        thin = cv2.GaussianBlur(thin, (0, 0), 5, borderType=cv2.BORDER_REPLICATE)
        # It trembles while it's taut, and wobbles when it's let go
        after = self.clock - self.snaps
        shake = 0.11 * np.exp(-after / 0.2) if after > 0 else 0.045 * self._pulled(self.clock) ** 3
        thin *= 1 + shake * np.sin(2 * np.pi * (8.5 * self.clock - self.columns / 420))
        down = self.height - (self.height - self.rows[:, None]) / thin - self.box[1]
        if self.side < 0:
            across, down = across[:, ::-1].copy(), down[:, ::-1].copy()
        size = self.width, self.height
        you = cv2.remap(self.layer, cv2.resize(across, size), cv2.resize(down.astype(np.float32), size),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        around = cv2.cvtColor(cv2.bitwise_not(cv2.extractChannel(you, 3)), cv2.COLOR_GRAY2BGR)
        picture[:] = cv2.add(cv2.multiply(picture, around, scale=1 / 255), cv2.cvtColor(you, cv2.COLOR_BGRA2BGR))


def ripples(rng, height, width, tall, wide):
    """Soft noise from 0 to 1 with spots of this size. It repeats, so it can scroll forever."""
    y, x = np.fft.fftfreq(height)[:, None] * tall, np.fft.rfftfreq(width)[None] * wide
    noise = np.fft.irfft2(np.fft.rfft2(rng.normal(size=(height, width))) * np.exp(-8 * (y * y + x * x)),
                          (height, width))
    return np.clip(0.5 + 0.25 * (noise - noise.mean()) / noise.std(), 0, 1).astype(np.float32)


def shades(*stops):
    """256 colours that pass through these: (where from 0 to 1, blue, green, red, how solid)."""
    stops = np.float32(stops)
    return np.stack([np.interp(np.linspace(0, 1, 256), stops[:, 0], stops[:, i])
                     for i in range(1, 5)], 1).astype(np.float32)


class Flames(Vanishing):
    """Flame on! The fire starts at your hand and spreads until all of you burns. Then it goes out from
    the bottom up, and nobody's in it."""

    WIDE, HIGH = 480, 270  # the fire is worked out in a smaller picture
    SPREAD, OUT = 0.30, 0.58  # when all of you burns, and when it starts to go out: shares of the time
    FADE = 0.8  # seconds until the last ember is gone
    RISE = 190  # how fast the flames go up, in pixels of the small picture a second
    FIRE = shades((0, 0, 0, 0, 0), (0.10, 0, 4, 60, 0.06), (0.26, 0, 26, 185, 0.38),
                  (0.45, 0, 78, 250, 0.72), (0.68, 12, 150, 255, 0.86), (0.88, 80, 215, 255, 0.93),
                  (1, 175, 245, 255, 0.96))
    BODY = shades((0, 0, 4, 40, 1), (0.2, 0, 20, 140, 1), (0.42, 0, 66, 240, 1), (0.65, 8, 140, 255, 1),
                  (0.85, 90, 222, 255, 1), (1, 205, 250, 255, 1))[None, :, :3].astype(np.uint8)
    COLOURS = (FIRE[None, :, :3] * FIRE[None, :, 3:]).astype(np.uint8)
    CLEAR = (255 - 255 * FIRE[:, 3]).astype(np.uint8)

    def __init__(self, room, person, side, starts=0.05, ends=2.3, seed=None, rest=0.0):
        """You catch fire at `starts` seconds, and it's out at `ends`."""
        super().__init__(room, person, side, ends, seed)
        self.starts, self.rest = starts, rest
        size = self.WIDE, self.HIGH
        self.person = cv2.resize(person, size, interpolation=cv2.INTER_AREA)
        self.heat = np.zeros((self.HIGH, self.WIDE), np.float32)
        self.rows, self.columns = np.mgrid[:self.HIGH, :self.WIDE].astype(np.float32)
        self.tongues = ripples(self.rng, 512, self.WIDE, 46, 15)
        self.licks = ripples(self.rng, 512, self.WIDE, 26, 7)
        self.sway = 0.6 * ripples(self.rng, 512, self.WIDE, 60, 48) \
            + 0.4 * ripples(self.rng, 512, self.WIDE, 18, 16) - 0.5
        self.catches = self.leaves = self.tone = None

    @property
    def finished(self):
        return self.clock >= self.seconds + max(self.FADE, self.rest)

    def _scroll(self, noise, speed):
        """The noise as it is now, moving up at this speed."""
        at = int(self.clock * speed) % 512
        return np.take(noise, np.arange(at, at + self.HIGH) % 512, axis=0)

    def _plan(self, frame):
        """When each part of you catches fire, and when it goes out."""
        solid, x0, x1, y0, y1 = self._extent(self.person)
        hand = np.float32(self.hands[0]) * self.WIDE / self.width if len(self.hands) \
            else np.float32([(x0 + x1) / 2, y0 + 0.75 * (y1 - y0)])
        rough = cv2.resize(self._noise(7, 16, 36), (self.WIDE, self.HIGH), interpolation=cv2.INTER_AREA)
        away = np.hypot(self.columns - hand[0], self.rows - hand[1]) / self.HIGH
        self.catches = self._evenly(away + 0.22 * rough, solid)
        self.leaves = self._evenly(1 - self.rows / self.HIGH + 0.45 * rough, solid)
        # Your lightest and darkest parts become the brightest and darkest fire
        grey = cv2.cvtColor(cv2.resize(frame, (self.WIDE, self.HIGH)), cv2.COLOR_BGR2GRAY)
        low, high = np.percentile(grey[solid], [4, 96])
        self.tone = np.clip((np.arange(256) - low) / max(30.0, high - low), 0, 1) * 130 + 60

    def step(self, frame, person, dt):
        """The next picture. `person` can be None once `clock` has passed `seconds`."""
        self.clock += dt
        if self.clock < self.starts:
            return frame
        if self.clock >= self.seconds + self.FADE:
            return self.room.copy()
        if self.catches is None:
            self._plan(frame)
        size, full = (self.WIDE, self.HIGH), (self.width, self.height)
        now = (self.clock - self.starts) / (self.seconds - self.starts)
        if person is not None:
            self.person = cv2.resize(person, size, interpolation=cv2.INTER_AREA)
        caught = np.clip((1.12 * now / self.SPREAD - self.catches) / 0.10, 0, 1)
        out = np.clip((1.12 * (now - self.OUT) / (1 - self.OUT) - self.leaves) / 0.10, 0, 1)
        burning = caught * (1 - out) * self.person
        tongues, licks = self._scroll(self.tongues, 1.25 * self.RISE), self._scroll(self.licks, 1.5 * self.RISE)
        self._burn(burning, tongues, licks, dt)

        if now < 1 and person is not None:
            # Not before all of you burns, or you'd be see-through
            settle = float(smoothstep((now - self.SPREAD) / (self.OUT - self.SPREAD)))
            picture = cv2.addWeighted(frame, 1 - settle, self.room, settle, 0)
            self._molten(picture, frame, caught, burning, tongues, licks)
        else:
            picture = self.room.copy()
        fade = 1 - float(smoothstep((self.clock - self.seconds) / self.FADE))
        self._draw(picture, burning, licks, fade)
        self._spawn(burning, now, dt)
        self._move_sparks(dt, jitter=420, gravity=-120)
        self.sparks[:, 9] *= fade ** 0.2
        self._glow(picture, np.zeros((self.height // 4, self.width // 4, 3), np.float32))
        return picture

    def _burn(self, burning, tongues, licks, dt):
        """The heat rises, sways and cools. How fast it cools differs from place to place, which makes
        the tongues of the flames."""
        sway = self._scroll(self.sway, 0.7 * self.RISE)
        self.heat = cv2.remap(self.heat, self.columns + sway * (420 * dt),
                              self.rows + (0.6 + 0.8 * tongues) * (self.RISE * dt), cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        cold = 1 - tongues
        self.heat -= dt * (0.5 + 6.5 * cold * cold + 2.0 * (1 - licks))
        np.maximum(self.heat, burning * (0.30 + 0.65 * tongues + 0.5 * licks), out=self.heat)

    def _molten(self, picture, frame, caught, burning, tongues, licks):
        """Your own picture in the colours of fire, with the empty room behind it."""
        around = cv2.dilate(cv2.convertScaleAbs(self.person, alpha=255), np.ones((9, 9), np.uint8))
        x, y, w, h = cv2.boundingRect(around)
        if not w:
            return
        small = np.s_[y:y + h, x:x + w]
        across, down = self.width / self.WIDE, self.height / self.HIGH
        x0, x1, y0, y1 = (round(n) for n in (x * across, (x + w) * across, y * down, (y + h) * down))
        box, size = np.s_[y0:y1, x0:x1], (x1 - x0, y1 - y0)
        gone = np.clip(1.6 * caught[small] - 0.6, 0, 1) * around[small] / 255
        solid, flicker = burning[small], (tongues + 1.1 * licks)[small] / 2.1
        grey = cv2.LUT(cv2.cvtColor(frame[box], cv2.COLOR_BGR2GRAY), self.tone.astype(np.uint8))
        flicker = cv2.resize(cv2.convertScaleAbs(np.clip(2.2 * flicker - 0.6, 0, 1), alpha=150), size)
        grey = cv2.subtract(cv2.add(grey, flicker), 60)
        body = cv2.LUT(cv2.merge([grey] * 3), self.BODY)
        # What's seen is a mix of these three: you, the room and the fire
        you, room, fire = (cv2.merge([cv2.resize(cv2.convertScaleAbs(i, alpha=255), size)] * 3) for i in
                           ((1 - gone) * (1 - solid), gone * (1 - solid), solid))
        picture[box] = cv2.add(cv2.add(cv2.multiply(picture[box], you, scale=1 / 255),
                                       cv2.multiply(self.room[box], room, scale=1 / 255)),
                               cv2.multiply(body, fire, scale=1 / 255))

    def _draw(self, picture, burning, licks, fade):
        full = self.width, self.height
        heat = self.heat * (0.70 + 0.60 * licks) * (1 - 0.5 * burning)
        heat = cv2.convertScaleAbs(heat, alpha=255 * fade)
        layer = cv2.LUT(cv2.merge([heat] * 3), self.COLOURS)
        # The room and you are lit by it
        for size, blur, colour in (((64, 36), 7, (6, 56, 145)), ((160, 90), 3, (0, 24, 75))):
            light = cv2.GaussianBlur(cv2.resize(self.heat, size, interpolation=cv2.INTER_AREA), (0, 0), blur)
            light = cv2.merge([cv2.convertScaleAbs(light, alpha=c * fade) for c in colour])
            layer = cv2.add(layer, cv2.resize(light, (self.WIDE, self.HIGH)))
        clear = cv2.merge([cv2.resize(cv2.LUT(heat, self.CLEAR), full)] * 3)
        picture[:] = cv2.add(cv2.multiply(picture, clear, scale=1 / 255), cv2.resize(layer, full))

    def _spawn(self, burning, now, dt):
        """Embers that fly up from what burns."""
        ys, xs = np.nonzero(burning[::3, ::3] > 0.5)
        n = min(len(xs), self.rng.poisson(420 * dt))
        if n:
            pick, rng = self.rng.integers(0, len(xs), n), self.rng
            scale = 3 * self.width / self.WIDE
            hot = rng.random((n, 1)) ** 2
            self._add_sparks(xs[pick] * scale, ys[pick] * scale, rng.normal(0, 70, n),
                             -rng.uniform(80, 380, n), rng.uniform(0.35, 1.0, n),
                             np.float32([10, 90, 255]) + hot * np.float32([90, 130, 0]),
                             rng.uniform(0.4, 1.0, n))


class Glass(Vanishing):
    """From your hands on, you turn to glass: the empty room bends and shimmers through you. Then even that
    calms down, and only a faint blue outline is left of you, until it fades too."""

    WIDE, HIGH = 480, 270  # where you are, and how far this has got, is worked out in a smaller picture
    SPREAD = 0.45  # seconds until all of you is glass
    LINGER = 0.60  # seconds that the outline stays after the glass
    BLUE, LIGHT = (255, 190, 100), (255, 240, 214)  # visible in front of dark things and white walls

    def __init__(self, room, person, side, starts=0.05, clears=1.0, seed=None, rest=0.0):
        """You start to turn to glass at `starts` seconds, and it has cleared up at `clears`."""
        super().__init__(room, person, side, clears + self.LINGER, seed)
        self.starts, self.clears, self.rest = starts, clears, rest
        self.person = cv2.resize(person, (self.WIDE, self.HIGH), interpolation=cv2.INTER_AREA)
        self.shimmer = 5 * ripples(self.rng, 256, self.WIDE, 64, 34)
        self.order = self.latest = None

    @property
    def finished(self):
        return self.clock >= self.seconds + max(0.1, self.rest)

    def step(self, frame, person, dt):
        """The next picture. `person` can be None once `clock` has passed `seconds`."""
        self.clock += dt
        if self.clock < self.starts:
            return frame
        if self.clock >= self.seconds or person is None:
            return self.room.copy()
        if self.order is None:  # it starts at your hands
            _, x0, x1, y0, y1 = self._extent(self.person)
            self._spread(np.float32(self.hands) * self.WIDE / self.width if len(self.hands)
                         else [(x0 + part * (x1 - x0), y0 + 0.75 * (y1 - y0)) for part in (0.12, 0.88)])
        if person is not self.latest:
            self._notice(frame, person)
        front = 1.15 * (self.clock - self.starts) / self.SPREAD
        glass = cv2.LUT(self.order, np.clip((front - self.LEVELS) * 2550, 0, 255).astype(np.uint8))
        picture = self._behind(frame, glass, float(smoothstep((front - 0.2) / 0.9)))
        self._cast(picture, glass, front)
        return picture

    def _spread(self, starts, rough=0.12):
        """When it reaches each part of you, from 0 to 255: the nearer to one of these pixels, the sooner."""
        solid, *_ = self._extent(self.person)
        self.rows, self.columns = np.mgrid[:self.HIGH, :self.WIDE].astype(np.float32)
        away = np.min([cv2.magnitude(self.columns - float(x), self.rows - float(y)) for x, y in starts], axis=0)
        noise = cv2.resize(self.rng.random((5, 8), np.float32), (self.WIDE, self.HIGH), interpolation=cv2.INTER_CUBIC)
        self.order = cv2.convertScaleAbs(self._evenly(away / self.HIGH + rough * noise, solid), alpha=255)

    def _behind(self, frame, through, settle):
        """The empty room where you're see-through already, and still the webcam elsewhere."""
        if settle >= 1:
            return self.room.copy()
        around = cv2.dilate(cv2.convertScaleAbs(self.person, alpha=400), np.ones((9, 9), np.uint8))
        gone = cv2.add(cv2.multiply(through, around, scale=1 / 255),
                       cv2.convertScaleAbs(around, alpha=-settle, beta=255 * settle))  # what's around you
        gone = cv2.resize(cv2.blur(gone, (5, 5)), (self.width, self.height))
        return mix(frame, self.room, gone)

    def _notice(self, frame, person):
        """A new picture from the webcam: where you are, and the shape that the glass gets from it."""
        self.latest, size = person, (self.WIDE, self.HIGH)
        fresh = cv2.resize(person, size, interpolation=cv2.INTER_AREA)
        # Your outline flickers a bit, and glass would show that. And bits of your chair aren't you
        self.person = cv2.addWeighted(self.person, 0.4, fresh, 0.6, 0)
        sure = cv2.erode(cv2.compare(self.person, 0.85, cv2.CMP_GT), np.ones((3, 3), np.uint8))
        sure = cv2.dilate(sure, np.ones((9, 9), np.uint8))
        body = cv2.convertScaleAbs(cv2.max(self.person, 0.4), alpha=730, beta=-292)  # from 0.4 to 0.75
        self.body = cv2.GaussianBlur(cv2.bitwise_and(body, sure), (3, 3), 0)
        # You're thicker in the middle than at the edge, and your face and clothes show in it a little
        grey = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
        fine, coarse = (cv2.GaussianBlur(grey, (0, 0), blur).astype(np.float32) for blur in (1.6, 8))
        dome = cv2.GaussianBlur(self.body, (0, 0), 5).astype(np.float32)
        self.shape = dome * (9 / 255) + cv2.multiply(fine - coarse, self.body, scale=0.03 / 255, dtype=cv2.CV_32F)
        self.edge = cv2.subtract(self.body, cv2.erode(self.body, np.ones((5, 5), np.uint8)))
        self.edge = cv2.GaussianBlur(self.edge, (3, 3), 0)

    def _cast(self, picture, glass, front):
        """What the glass does to the light."""
        x, y, w, h = cv2.boundingRect(self.body)
        if w < 4 or h < 4:
            return
        small = np.s_[y:y + h, x:x + w]
        across, down = self.width / self.WIDE, self.height / self.HIGH
        x0, x1, y0, y1 = (round(n) for n in (x * across, (x + w) * across, y * down, (y + h) * down))
        box, size = np.s_[y0:y1, x0:x1], (x1 - x0, y1 - y0)
        clear = 1 - float(smoothstep((self.clock - self.starts - self.SPREAD)
                                     / (self.clears - self.starts - self.SPREAD)))
        lasts = 1 - float(smoothstep((self.clock - self.clears) / self.LINGER))
        mine, edge = (cv2.multiply(part[small], glass[small], scale=1 / 255) for part in (self.body, self.edge))
        cover = cv2.resize(cv2.convertScaleAbs(mine, alpha=2), size)
        mine, edge = (part.astype(np.float32) / 255 for part in (mine, edge))
        blue = cv2.addWeighted(mine, 0.10 * clear, edge, max(0.75 * clear, 0.62 * lasts), 0)
        light, seen, keep = np.zeros_like(mine), picture[box], 1 - blue
        if clear > 0:
            at = int(self.clock * 95)
            waves = np.take(self.shimmer, np.arange(at + y, at + y + h) % 256, axis=0)[:, x:x + w]
            shape = self.shape[small] + waves * mine
            right, below = (cv2.Sobel(shape, cv2.CV_32F, *way, ksize=3, scale=1 / 8) for way in ((1, 0), (0, 1)))
            bend = 62 * clear * mine
            seen = cv2.remap(self.room, cv2.resize(across * (self.columns[small] + 0.5) - 0.5 - right * bend, size),
                             cv2.resize(down * (self.rows[small] + 0.5) - 0.5 - below * bend, size),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            seen = mix(picture[box], seen, cover)
            lean = 2.6 * clear * mine * (0.55 * right + 0.83 * below)  # the light comes from the top left
            light = np.clip(0.85 * lean - 0.06, 0, 0.85)
            keep *= 1 - np.clip(-0.45 * lean, 0, 0.45)
        if front < 1.2:  # a line of light where you're just turning to glass
            line = 0.9 * np.exp(-((self.LEVELS - front + 0.03) / 0.035) ** 2)
            line = cv2.LUT(self.order[small], line.astype(np.float32)) * self.body[small] / 255
            light = 1 - (1 - light) * (1 - line)
        keep = cv2.resize(cv2.convertScaleAbs(keep * (1 - light), alpha=255), size)
        blue = blue * (1 - light)
        added = cv2.merge([cv2.convertScaleAbs(cv2.addWeighted(blue, b, light, l, 0))
                           for b, l in zip(self.BLUE, self.LIGHT)])
        picture[box] = cv2.add(cv2.multiply(seen, cv2.cvtColor(keep, cv2.COLOR_GRAY2BGR), scale=1 / 255),
                               cv2.resize(added, size))


class StoneBlast(Blast):
    """You touch your forehead, and a yellow stone lights up there and shines, behind your finger. Then its yellow
    beam bursts out."""

    WHITE, PALE, COLOUR = (np.float32(c) for c in ([238, 253, 255], [120, 232, 255], [12, 190, 255]))
    EMBER, HOTTER = np.float32([20, 150, 255]), np.float32([110, 90, 0])
    DARKENS = 1.5, 0.9, 0.7
    THICK, STRIP, PALER, STARTS, OPENS, FAR, FLARE = 0.95, 0.15, 0.32, 0.36, 0.30, 0.8, 3.2
    # The colours of the stone's light, blue, green and red: where it's faint, brighter and brightest
    GOLD = (0, 90, 190, 255), ((25, 70, 165, 225), (145, 200, 242, 252), (255, 255, 255, 255))
    STONE = 0.27  # from its middle to its tip, in eye distances
    HIGH_UP = 0.72  # how far above your eyes it is, in times the distance from there to your mouth
    NOSE = 0.35  # how much further to the side it is when you turn your head, compared to the tip of your nose
    CUT = ((0, -1), (0.60, -0.42), (0.60, 0.42), (0, 1), (-0.60, 0.42), (-0.60, -0.42))  # its corners
    BLOCKS = 0.80  # how much of the light a hand in front of it holds back
    REACH = 2.4  # how far from the stone hands matter, in eye distances
    KEEP, SAME = 0.6, 8.0  # seconds that a lost hand stays if the picture there still looks the same, and how much so
    SURE = 3  # times in a row that a new hand has to be seen, because the camera can take a face for one

    def __init__(self, room, person, side, fires=0.75, ends=2.5, seed=None, rest=0.0, face=None, before=None):
        """`before` is your face without a hand in front of it, a moment ago."""
        super().__init__(room, person, side, fires, ends, seed, rest)
        self.seen = self.grey = None
        self.steps, self.lost = 0, False
        self.hand, self.often = None, self.SURE  # what your hand covers, and how often in a row it was seen
        self.looked, self.waited = True, False  # whether it was looked for in this picture, and not in the last one
        self.went = np.zeros(2, np.float32)  # how far your head has moved since then
        self.stone, self.size, self.lean = self._first(person, face, before)
        self.nose = 0.0 if face is None and before is None else self._nose(face if before is None else before)
        self.shift = None if face is None else self._off(face)  # because of the hand in front of your face
        self.facets = self._facets()
        self.halo, self.rays = self._lights()
        self.tones = [np.interp(np.arange(256), self.GOLD[0], levels).astype(np.uint8) for levels in self.GOLD[1]]

    @property
    def needs_face(self):
        return self.lost or self.steps % 3 == 0  # it takes time, so not always

    @property
    def needs_hands(self):
        return self.waited and self.clock < self.fires  # in every second picture of the webcam

    def step(self, frame, person, dt):
        """The next picture. `person` isn't used."""
        self.steps += 1
        if self.clock + dt < self.ends and frame is not self.seen:
            self.lost = not self._follow(frame)
            self._cover(frame)
        self.seen = frame
        return super().step(frame, person, dt)

    def _from(self):
        return self.size, self.stone[None]

    def _turned(self):
        return self.nose

    @staticmethod
    def _nose(face):
        """How far the nose is to the right of the middle between the eyes, in eye distances."""
        return float((face[2][0] - face[:2, 0].mean()) / max(12.0, np.linalg.norm(face[1] - face[0])))

    # -- where the stone is

    def _place(self, face):
        """The pixel in the middle of your forehead, how large an eye distance is, and how far your head leans."""
        up = face[:2].mean(axis=0) - face[3]
        size = max(np.linalg.norm(face[1] - face[0]), 0.4 * np.linalg.norm(face[5] - face[4]), 12.0)
        across = np.float32([-up[1], up[0]]) / (np.linalg.norm(up) + 1e-6)
        turned = (face[2] - face[3]) @ across  # to the side your nose points to, and your forehead does a little
        return face[3] + (1 + self.HIGH_UP) * up + self.NOSE * turned * across, float(size), \
            float(np.arctan2(up[0], -up[1]))

    def _first(self, person, face, before):
        """Where the stone appears. A hand in front of your face shifts where the camera sees it, so it's better
        to know where your forehead was before that, and how far your face has moved."""
        if face is None and before is None:
            _, x0, x1, y0, _ = self._extent(person)
            if x1 <= x0:
                x0, x1, y0 = 0.3 * self.width, 0.7 * self.width, 0.2 * self.height
            apart = 0.11 * (x1 - x0)
            return np.float32([(x0 + x1) / 2, y0 + 1.1 * apart]), max(12.0, float(apart)), 0.0
        stone, size, lean = self._place(face if before is None else before)
        if face is not None and before is not None:
            moved = np.mean(face - before, axis=0)
            if np.linalg.norm(moved) > 0.6 * size:
                stone, size, lean = self._place(face)
            else:
                stone = stone + moved
        return np.float32(stone), size, lean

    def _off(self, face):
        """How far the stone is from where it belongs on this face, how much larger, and how much more it leans."""
        stone, size, lean = self._place(face)
        return np.float32([*(self.stone - stone), self.size - size, self.lean - lean])

    def aim(self, face):
        """Your face, as the camera sees it now, or None. It isn't exact, so it only counts for a little, unless
        the stone couldn't follow you or is far off."""
        if face is None:
            return
        self.nose += 0.5 * (self._nose(face) - self.nose)
        off = self._off(face)
        if self.hand is None and self.steps:
            self.shift = None
        else:
            self.shift = off if self.shift is None else self.shift
            off = min(off - self.shift, off, key=lambda each: np.linalg.norm(each[:2]))  # your hand may be leaving
        far = float(np.linalg.norm(off[:2])) / self.size
        self.stone -= (0.5 if self.lost else 0.10 + 0.6 * float(smoothstep((far - 0.25) / 0.4))) * off[:2]
        self.size -= 0.1 * float(off[2])
        self.lean -= 0.25 * float(np.clip(off[3], -0.5, 0.5))

    def _follow(self, frame):
        """The stone moves along with what the webcam sees around it: your eyebrows, your eyes and your hair.
        Returns whether that worked."""
        grey, self.grey = self.grey, frame[::2, ::2, 1].copy()
        if grey is None:
            return True
        reach, (x, y) = self.size / 2, self.stone / 2
        x0, y0 = (max(0, round(n)) for n in (x - 1.3 * reach, y - 0.9 * reach))
        x1, y1 = round(x + 1.3 * reach), round(y + 1.4 * reach)
        near = [part[y0:y1, x0:x1] for part in (grey, self.grey)]
        if min(near[0].shape) < 24:
            return False
        spots = cv2.goodFeaturesToTrack(near[0], 40, 0.03, 4)
        if spots is None or len(spots) < 6:
            return False
        moved, found, _ = cv2.calcOpticalFlowPyrLK(*near, spots, None, winSize=(15, 15), maxLevel=2)
        found = found.ravel() > 0
        if np.count_nonzero(found) < 6:
            return False
        turn, same = cv2.estimateAffinePartial2D(spots[found], moved[found], ransacReprojThreshold=1.0)
        if turn is None or np.count_nonzero(same) < 6:  # not all of it, because your hand may move in another way
            return False
        at = x - x0, y - y0
        went = np.float32(2 * (turn @ (*at, 1) - at))
        self.stone += went
        self.went += went
        self.lean += float(np.arctan2(turn[1, 0], turn[0, 0]))
        return True

    # -- your hand in front of it

    def behind(self, hands):
        """Your hands, as the camera sees them now. The stone is behind them."""
        self.fingers, self.looked = [hand[3] for hand in hands.values()], True

    def _cover(self, frame):
        """What your hand covers around the stone. A finger in front of a face often gets lost, so its last shape
        counts for a while, unless the picture there has changed."""
        near = []
        if self.looked:
            near = [flat for flat in self.fingers
                    if np.linalg.norm(flat - self.stone, axis=1).min() < self.REACH * self.size]
            self.often = self.often + 1 if near else 0
        self.looked, self.waited = False, not self.looked
        same = self.hand is not None and self._same()
        if near and (self.hand is not None or self.often >= self.SURE):
            reach = round(self.REACH * self.size)
            corner, wide = np.round(self.stone) - reach, 2 * reach + 1
            shapes = [in_front(frame, flat, corner, wide, self.stone) for flat in near]
            shape = shapes[0] if len(shapes) == 1 else cv2.max(*shapes)
            if same:  # calmer
                shape = cv2.addWeighted(shape, 0.6, self._covered(corner, wide), 0.4, 0)
            self.hand, self.corner, self.since, self.then = shape, corner, self.clock, self.grey
            self.went = np.zeros(2, np.float32)
        elif not same or self.clock - self.since > self.KEEP:
            self.hand = None

    def _same(self):
        """Whether the picture is still the same where your hand was."""
        there = cv2.compare(self.hand[::2, ::2], 127, cv2.CMP_GT)
        then, now = (cv2.warpAffine(grey, np.float32([[1, 0, x], [0, 1, y]]), there.shape,
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                     for grey, (x, y) in ((self.then, self.corner / 2), (self.grey, (self.corner + self.went) / 2)))
        return cv2.mean(cv2.absdiff(then, now), there)[0] < self.SAME

    def _covered(self, corner, wide, small=None):
        """What your hand covers of the square with this corner, as a picture that is `small` pixels wide."""
        small = small or wide
        scale = wide / small
        x, y = corner - self.corner - self.went + (scale - 1) / 2
        return cv2.warpAffine(self.hand, np.float32([[scale, 0, x], [0, scale, y]]), (small, small),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    # -- how it looks

    def _facets(self):
        """The surfaces of the stone, each as how steep it is and its corners."""
        rim = np.float32(self.CUT)
        flat = 0.5 * rim  # the top of it, which faces you
        facets = [(0.0, flat)]
        for i in range(len(rim)):
            k = (i + 1) % len(rim)
            middle = 0.53 * (rim[i] + rim[k])  # it bulges out a bit there
            facets += [(0.55, np.float32([flat[i], flat[k], middle])), (0.85, np.float32([flat[i], middle, rim[i]])),
                       (0.85, np.float32([flat[k], rim[k], middle]))]
        return facets

    def _lights(self):
        """The light around the stone: a soft one, one with a few long rays and one with many short ones."""
        y, x = np.mgrid[-127.5:128, -127.5:128].astype(np.float32) / 128
        away, angle = np.sqrt(x * x + y * y), np.arctan2(y, x)
        edge = 1 - smoothstep((away - 0.6) / 0.4)
        halo = (0.60 * np.exp(-(away / 0.13) ** 2) + 0.36 * np.exp(-(away / 0.30) ** 2)
                + 0.16 * np.exp(-(away / 0.62) ** 2)) * edge
        rays = []
        for many, long, thin in ((4, (0.85, 1.0), 0.008), (11, (0.35, 0.8), 0.010)):
            light = np.zeros_like(away)
            turns = (np.arange(many) + self.rng.uniform(-0.25, 0.25, many) * (many > 4)) * 2 * np.pi / many
            for turn, reach in zip(turns + 0.12, self.rng.uniform(*long, many)):
                aside = np.abs(np.sin(angle - turn)) * away
                ahead = np.cos(angle - turn) > 0
                light = np.maximum(light, ahead * np.exp(-(aside / (thin * (1.3 - away / reach).clip(0.2))) ** 2)
                                   * (1 - away / reach).clip(0))
            rays.append(light * edge)
        return cv2.convertScaleAbs(halo, alpha=255), [cv2.convertScaleAbs(light, alpha=255) for light in rays]

    def _kindle(self, picture, glow, firing):
        """The stone and its light. It shines when you touch it, and most of all when the beam leaves it. Then your
        finger can't hold much of it back any more."""
        t, at = self.clock, self.stone
        there = float(smoothstep(t / 0.18))
        flare = (0.62 * float(smoothstep((t - 0.05) / 0.27)) + 0.38 * glow ** 4) * (1 + 0.07 * np.sin(11 * t))
        hides = 1 - 0.8 * firing
        around = self.halo
        for light, share, turns in zip(self.rays, (0.75, 0.45), (10, -26)):
            turned = cv2.getRotationMatrix2D((127.5, 127.5), turns * t, 1)
            around = cv2.addWeighted(around, 1, cv2.warpAffine(light, turned, (256, 256)), share * flare, 0)
        around = cv2.convertScaleAbs(around, alpha=there * (0.5 + 0.55 * flare))
        wide = round(self.size * (1.3 + 2.1 * flare)) * 2
        if self.hand is not None:
            hand = cv2.blur(self._covered(at - wide / 2, wide, 256), (3, 3))
            hand = cv2.convertScaleAbs(hand, alpha=-self.BLOCKS * hides, beta=255)
            around = cv2.multiply(around, hand, scale=1 / 255)
        colours = cv2.merge([cv2.LUT(around, table) for table in self.tones])
        self._lay(picture, *(cv2.resize(part, (wide, wide)) for part in (colours, around)), *(at - wide / 2))
        colours, covers, *corner = self._cut(at, (0.6 + 0.4 * there) * self.STONE * self.size, flare, there)
        if self.hand is not None:
            hand = self._covered(np.float32(corner), len(covers))
            covers = cv2.multiply(covers, cv2.convertScaleAbs(hand, alpha=-hides, beta=255), scale=1 / 255)
        self._lay(picture, colours, covers, *corner)

    def _cut(self, at, large, lit, there):
        """The stone itself: its colours, how much of each pixel it covers, and where that is."""
        corner = np.floor(at - large - 2)
        wide, fine = int(2 * large + 5), 4  # it's drawn larger, so that it can be between two pixels
        middle = (at - corner) * fine
        colours = np.zeros((wide * fine, wide * fine, 3), np.uint8)
        covers = np.zeros(colours.shape[:2], np.uint8)
        turned = np.float32([(np.cos(self.lean), np.sin(self.lean)), (-np.sin(self.lean), np.cos(self.lean))])
        for steep, corners in self.facets:
            points = large * fine * corners @ turned
            facing = np.arctan2(*points.mean(axis=0)[::-1]) if steep else 0.0  # the light wanders over it
            bright = 0.60 + 0.48 * steep * np.cos(facing + 2.2 - 1.1 * self.clock) \
                + 0.20 * steep * np.cos(4 * facing + 3 * self.clock) + 0.25 * lit
            colour = [np.interp(bright, (0.2, 0.6, 1.0, 1.3), levels) for levels in
                      ((0, 20, 130, 225), (95, 175, 238, 252), (170, 240, 255, 255))]
            points = np.round(points + middle).astype(np.int32)
            cv2.fillConvexPoly(colours, points, colour)
            cv2.polylines(colours, [points], True, [0.78 * level for level in colour], 2)
            cv2.fillConvexPoly(covers, points, 255)
        inside = cv2.fillConvexPoly(np.zeros_like(covers), np.round(
            0.42 * large * fine * np.float32(self.CUT) @ turned + middle).astype(np.int32), 255)
        soft = 2 * round(0.16 * large * fine) + 1  # the light comes from inside
        inside = cv2.blur(cv2.blur(inside, (soft, soft)), (soft, soft))
        colours = mix(colours, np.full_like(colours, (215, 252, 255)),
                            cv2.convertScaleAbs(inside, alpha=0.05 + 0.90 * min(1, lit)))
        colours, covers = (cv2.resize(part, (wide, wide), interpolation=cv2.INTER_AREA) for part in (colours, covers))
        return colours, cv2.convertScaleAbs(covers, alpha=there), *corner

    def _lay(self, picture, colours, covers, x, y):
        """Put this over the picture with its corner at these pixels, as far as it's inside."""
        x, y = round(float(x)), round(float(y))
        high, wide = covers.shape
        inside = np.s_[max(0, -y):min(high, self.height - y), max(0, -x):min(wide, self.width - x)]
        if inside[0].stop > inside[0].start and inside[1].stop > inside[1].start:
            part = picture[y + inside[0].start:y + inside[0].stop, x + inside[1].start:x + inside[1].stop]
            part[:] = mix(part, colours[inside], covers[inside])


class Covering(Vanishing):
    """What the ways to be covered by something share. You stop moving, and it's worked out in parts, one for
    each picture, so that the picture doesn't stop for long."""

    MARGIN = 10  # pixels that it can be larger than you
    FINGERS = (1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)

    def __init__(self, room, person, side, starts, seconds, seed=None, rest=0.0, face=None):
        """`face` has the pixels of the eyes, nose, mouth and ears."""
        super().__init__(room, person, side, seconds, seed)
        self.starts, self.rest, self.person, self.face, self.work = starts, rest, person, face, []

    @property
    def finished(self):
        return self.clock >= self.seconds + max(0.1, self.rest)

    def _stopped(self, frame, person, *parts):
        """Whether you've stopped moving. From then on, each time does the next of these parts."""
        if self.clock < self.starts:
            self.person = self.person if person is None else person
            return False
        if self.needs_person:
            self._cut_out(frame, self.person if person is None else person)
            self.needs_person, self.frozen = False, frame
            self.lit = float(np.clip(0.5 + frame[::8, ::8].mean() / 220, 0.6, 1.0))  # darker in a dark room
            if self.still is not None:
                self.work = [*parts]
        elif self.work:
            self.work.pop(0)()
        return True

    def _surround(self, *spots):
        """`place` is the part of the picture that it needs: you, your hands and these spots. Returns half its size,
        and how solid you are there. Everything is worked out at half the size."""
        x, y, w, h = self.box
        ends = [np.float32([(x, y), (x + w, y + h)]), *(np.float32(flat) for flat in self.fingers[:2]), *spots]
        first, last = (which([which(end, axis=0) for end in ends], axis=0) for which in (np.min, np.max))
        left, top = np.clip(first - self.MARGIN, 0, (x, y)).astype(int).tolist()
        right, bottom = np.clip(last + self.MARGIN, (x + w, y + h), (self.width, self.height)).astype(int).tolist()
        solid = np.zeros((bottom - top, right - left), np.float32)
        solid[y - top:y - top + h, x - left:x - left + w] = self.still[1]
        w, h = (right - left) // 2 * 2, (bottom - top) // 2 * 2
        self.place = left, top, w, h
        size = w // 2, h // 2
        return size, cv2.resize(solid[:h, :w], size, interpolation=cv2.INTER_AREA)

    def _measure_face(self):
        """Where your nose and mouth are and which way is up, counted from the middle of your eyes in times the
        distance between them."""
        if self.face is None:
            return
        across = self.face[1] - self.face[0]
        self.wide = float(max(4.0, np.linalg.norm(across), 0.42 * np.linalg.norm(self.face[4] - self.face[5])))
        along = across / np.linalg.norm(across) if np.any(across) else np.float32([1, 0])
        self.axes = np.float32([along, (-along[1], along[0])])
        self.middle = self.face[:2].mean(axis=0)
        nose, mouth = ((self.face[2:4] - self.middle) @ self.axes.T / self.wide).tolist()
        self.mouth = float(np.clip(mouth[0], -0.6, 0.6)), float(np.clip(mouth[1], 0.8, 1.5))
        self.nose = float(np.clip(nose[0], -0.6, 0.6)), float(np.clip(nose[1], 0.3, self.mouth[1] - 0.35))

    def _round(self, body, gap):
        """How far you stick out: more in the middle than at your edges."""
        head = 0.27 * np.linalg.norm(self.face[4] - self.face[5]) if self.face is not None else 2.0 * gap
        head = float(np.clip(head, 8, 90))
        small = cv2.resize(body.astype(np.float32), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        height = np.zeros_like(small)
        for reach, high in ((0.5 * head, 1.1), (1.3 * head, 1.6)):
            near = cv2.GaussianBlur(small, (0, 0), reach / 4, borderType=cv2.BORDER_REPLICATE)
            height += high * reach * np.sqrt(np.clip(2 * near - 0.95, 0, 1))
        height = cv2.resize(height, body.shape[::-1], interpolation=cv2.INTER_CUBIC)
        return cv2.blur(cv2.blur(height, (9, 9)), (9, 9))

    def _features(self, frame, solid, size):
        """How light each part of you is compared to the rest, whatever you wear. So your arms and your clothes
        stay visible, but not what your face looks like."""
        size = size[0] // 2 + 1, size[1] // 2 + 1
        grey = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        whole, solid = solid.shape[::-1], cv2.resize(solid, size, interpolation=cv2.INTER_AREA)
        parts = cv2.merge([grey * solid, solid])
        fine, coarse = (cv2.GaussianBlur(parts, (0, 0), blur) for blur in (0.9, 5.5))
        fine, coarse = (part[..., 0] / (part[..., 1] + 0.02) for part in (fine, coarse))
        you, detail = solid > 0.6, fine - coarse
        low, high = np.percentile(coarse[you], (4, 96)) if np.any(you) else (0, 255)
        most = 2.2 * float(np.std(detail[you])) + 6 if np.any(you) else 255
        light = 0.20 * np.clip((coarse - float(low)) / float(high - low + 25), 0, 1) - 0.12
        light += 0.20 * np.clip(detail / most, -1, 1)
        if self.face is not None:
            face = np.full(size[::-1], 255, np.uint8)
            at = (self.middle + 0.35 * self.wide * self.axes[1] - self.place[:2]) / 4
            cv2.circle(face, [int(v) for v in at], int(0.40 * self.wide), 0, -1)
            light *= cv2.blur(face, (int(0.18 * self.wide) + 1,) * 2).astype(np.float32) / 255
        return 1 + cv2.resize(light, whole, interpolation=cv2.INTER_LINEAR)


class Rocks(Covering):
    """The punch stops you in place. Orange plates of rock spread over you from your hands, until they crack
    and all of it comes down, out of the picture."""

    SPREAD = 0.50  # seconds until all of you is rock
    FALL = 1.0  # seconds from when it breaks until the last piece is out of the picture
    WEIGHT = 2600.0  # pixels a second that a falling piece gets faster, each second
    PIECES = 64
    STONE = np.float32([(44, 88, 156), (74, 126, 190)])  # each plate has a colour between these
    WORN, CRACK = (120, 170, 215), (0.26, 0.30, 0.36)  # the colour of worn edges, and how dark the cracks are
    LIGHT = 0.46, 0.62, 0.63  # it comes from the left, from above and from the front
    SUN, SHADE = (1.01, 1.12, 1.18), (0.34, 0.30, 0.28)  # how bright it is in the light and out of it
    DUST = 150, 178, 204
    # Where the plates of the face are: to the side and down, in times the distance between the eyes. They start
    # from the middle of the eyes, from the nose and from the mouth. What isn't in the middle is on both sides.
    FACE = (((0.5, 0.02), (0, -0.57), (0.37, -0.54), (0.74, -0.50), (1.06, -0.26), (0, -0.01), (1.00, 0.22),
             (0.62, 0.48), (1.02, 0.66)),
            ((0, 0), (0.30, 0.02)),
            ((0, 0), (0.94, 0), (0, 0.50), (0.46, 0.44), (0.92, 0.44)))

    def __init__(self, room, person, side, starts=0.05, breaks=0.9, seed=None, rest=0.0, face=None):
        """The rock starts to spread at `starts` seconds and breaks at `breaks`. `face` has the pixels of the
        eyes, nose, mouth and ears."""
        super().__init__(room, person, side, starts, breaks + self.FALL, seed, rest, face)
        self.breaks, self.pieces, self.stones, self.rock = breaks, [], (), None
        self.waits = np.full(256, np.inf, np.float32)  # how long after it breaks each piece starts to fall

    def step(self, frame, person, dt):
        """The next picture. `person` is only needed until the rock starts to spread."""
        self.clock += dt
        if not self._stopped(frame, person, self._carve, self._light, self._break_up, self._stir):
            return frame
        if self.clock >= self.seconds:
            return self.room.copy()
        while self.work and self.clock > self.breaks - 0.2:
            self.work.pop(0)()
        spread = (self.clock - self.starts) / self.SPREAD
        settle = float(smoothstep(1.2 * (self.clock - self.breaks) / self.FALL))
        around = float(smoothstep((spread - 0.9) / 0.25))  # by then all of you is rock
        picture = cv2.addWeighted(self.frozen, 1 - around, self.behind, around, 0) if around < 1 \
            else cv2.addWeighted(self.behind, 1 - settle, self.room, settle, 0)
        if self.rock is not None:
            self._stand(picture, spread)
            for piece in self.pieces:
                self._drop(picture, piece, self.clock - self.breaks - piece[-1])
            self._pebbles(picture)
            self._dusty(picture)
        return picture

    def _carve(self):
        """Divide you into plates, and work out how far every spot of them sticks out."""
        size, solid = self._surround()
        left, top, w, h = self.place
        body = cv2.dilate((solid > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8))
        gap = float(np.clip(np.sqrt(np.count_nonzero(body)) / 13, 9, 30))  # from plate to plate
        rows, columns = np.ogrid[:size[1], :size[0]]
        rows, columns = rows.astype(np.float32), columns.astype(np.float32)

        # All of you, and then your hands in front of it
        self._measure_face()
        self.seeds, calm = self._seeds(body, gap)
        self.own = len(self.seeds)  # those after that are plates of your hands
        plates = self._divide(self.seeds, size)
        height = self._round(body, gap)
        if self.face is not None:
            self._sculpt(height, rows, columns)
        for flat in self.fingers[1::-1]:
            self._add_hand((np.float32(flat) - (left, top)) / 2, plates, height, body)
        height = cv2.GaussianBlur(height, (0, 0), 1.3)

        wobble = [cv2.resize(self.rng.uniform(-1, 1, (round(size[1] / gap * 2) + 2, round(size[0] / gap * 2) + 2))
                             .astype(np.float32), size, interpolation=cv2.INTER_CUBIC) for _ in range(2)]
        plates = cv2.remap(plates, columns + 0.13 * gap * wobble[0], rows + 0.13 * gap * wobble[1],
                           cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        self.plates = plates = cv2.medianBlur(plates, 5)  # each spot goes to whichever plate has most around it
        crack = np.zeros(size[::-1], np.uint8)
        crack[:, 1:] |= plates[:, 1:] != plates[:, :-1]
        crack[1:] |= plates[1:] != plates[:-1]
        deep = cv2.GaussianBlur(cv2.distanceTransform(1 - crack, cv2.DIST_L2, 3), (0, 0), 0.7)

        # Each plate leans its own way and has worn edges, and so do the smaller sides that it's made of
        def lean(seeds, plates, steep, higher=0.0):
            along, down = self.rng.normal(0, steep, (2, len(seeds))).astype(np.float32)
            start = self.rng.uniform(0, 1, len(seeds)) * higher - along * seeds[:, 0] - down * seeds[:, 1]
            return along[plates] * columns + down[plates] * rows + start.astype(np.float32)[plates]
        chips = self._scatter(size, 0.5 * gap)
        rough = np.where(np.arange(len(self.seeds)) < calm, 0.4, 1.0)  # less in the face, or it can look angry
        height += lean(self.seeds, plates, 0.20 * rough, 0.26 * gap * rough)
        height += lean(chips, self._divide(chips, size), 0.17)
        height -= 0.30 * gap * (1 - np.clip(deep / (0.30 * gap), 0, 1)) ** 2
        height += 1.3 * self._speckles(size, 1.4)  # it's rough, and it has small holes
        height -= 6 * np.maximum(0, self._speckles(size, 1.8) - 0.24)

        # Your outline has dents where there are cracks
        edge = cv2.distanceTransform(body, cv2.DIST_L2, 3)
        dent = self.rng.uniform(0, 2.2, len(self.seeds)).astype(np.float32)[plates]
        dent += 3.0 * (1 - smoothstep(deep / (0.22 * gap)))
        shape = cv2.GaussianBlur((255 * np.clip(edge - dent, 0, 1)).astype(np.uint8), (3, 3), 0)
        self.shape = cv2.resize(shape, (w, h), interpolation=cv2.INTER_LINEAR)
        self.carved = size, gap, solid, deep, height

        # The nearer a plate is to your hands, the sooner it's there
        starts = (np.float32(self.hands) - (left, top)) / 2 if len(self.hands) else [(size[0] / 2, size[1])]
        away = np.min([np.hypot(*(self.seeds - start).T) for start in starts], axis=0)
        self.inside = np.bincount(plates[body > 0], minlength=len(self.seeds)) > 0
        self.turns = 0.85 * away / max(1.0, away[self.inside].max()) + self.rng.uniform(0, 0.12, len(away))

    def _seeds(self, body, gap):
        """The middles of the plates: about as far from each other everywhere, except for those that make up the
        face. They come first, and it also returns how many those are."""
        size = body.shape[::-1]
        spots = self._scatter(size, 0.8 * gap)
        spots = spots[cv2.dilate(body, np.ones((25, 25), np.uint8))[spots[:, 1], spots[:, 0]] > 0]
        spots = self.rng.permutation(spots) if len(spots) else np.int64([(size[0] // 2, size[1] // 2)])
        space = self.rng.uniform(0.95, 1.35, len(spots)) * gap
        if self.face is None:
            return spots[self._apart(spots, space)], 0
        own = np.float32([(x + side * u, y + v) for (x, y), places in zip(((0, 0), self.nose, self.mouth), self.FACE)
                          for u, v in places for side in ((1, -1) if u else (1,))])
        own = self.middle + (own + self.rng.normal(0, 0.04, own.shape)) * self.wide @ self.axes
        own = np.round((own - self.place[:2]) / 2).astype(int)
        own = own[np.all((own >= 0) & (own < size), axis=1)]
        u, v = ((2 * spots + self.place[:2] - self.middle) @ self.axes.T / self.wide).T
        beside = (np.abs(u) > 1.3) | (v < -0.72) | (v > self.mouth[1] + 0.75)
        spots = np.concatenate([own, spots[beside]])
        kept = self._apart(spots, np.concatenate([np.full(len(own), 0.36 * gap), space[beside]]))
        return spots[kept], np.count_nonzero(kept < len(own))

    def _scatter(self, size, gap):
        """Spots all over the picture, about this far apart."""
        spots = np.stack(np.meshgrid(np.arange(0, size[0] / gap + 1), np.arange(0, size[1] / gap + 1)), -1)
        spots = gap * (spots.reshape(-1, 2) + self.rng.uniform(-0.5, 0.5, (spots.shape[0] * spots.shape[1], 2)))
        spots = np.unique(np.round(spots).astype(int), axis=0)
        return spots[np.all((spots >= 0) & (spots < size), axis=1)]

    def _speckles(self, size, blur):
        """Something that's different from spot to spot, around 0."""
        spots = np.frombuffer(self.rng.bytes(size[0] * size[1]), np.uint8).reshape(size[::-1])
        return cv2.GaussianBlur((spots.astype(np.float32) - 127.5) / 74, (0, 0), blur)

    @staticmethod
    def _apart(spots, space):
        """Which of the spots are far enough from all the earlier ones."""
        kept, places, near = [], np.zeros(len(spots), np.complex64), spots @ np.complex64([1, 1j])
        for i, spot in enumerate(near):
            if np.abs(places[:len(kept)] - spot).min(initial=1e6) > space[i]:
                places[len(kept)] = spot
                kept.append(i)
        return np.array(kept)

    @staticmethod
    def _divide(seeds, size):
        """The number of the nearest seed, for every pixel."""
        spots = np.ones(size[::-1], np.uint8)
        spots[seeds[:, 1], seeds[:, 0]] = 0
        near = cv2.distanceTransformWithLabels(spots, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
        numbers = np.zeros(len(seeds) + 1, np.uint16)
        numbers[near[seeds[:, 1], seeds[:, 0]]] = np.arange(len(seeds))
        return numbers[near]

    def _sculpt(self, height, rows, columns):
        """Add the shape of his face, where yours is: a heavy brow over the eyes, a broad nose, and a jaw."""
        x, y = ((self.middle - self.place[:2]) / 2).astype(int)
        reach = int(1.25 * self.wide) + 2
        box = np.s_[max(0, y - reach):max(0, y + reach), max(0, x - reach):max(0, x + reach)]
        size = height[box].shape[::-1]
        if not all(size):
            return
        rows, columns = rows[box[0]][::2], columns[:, box[1]][:, ::2]  # every second one is enough
        across = (2 * columns + self.place[0] - self.middle[0]) / self.wide
        down = (2 * rows + self.place[1] - self.middle[1]) / self.wide
        u, v = (float(a) * across + float(b) * down for a, b in self.axes)

        def bump(x, y, wide, high):
            return np.exp(-((u - x) / wide) ** 2 - ((v - y) / high) ** 2)
        side, (nx, ny), (mx, my) = np.abs(u), self.nose, self.mouth
        # The lower edge of the brow only goes down on the outside. The other way round looks angry
        brow = 1 - smoothstep((v + 0.33 - 0.55 * np.maximum(0, side - 0.5) ** 2) / 0.13)
        brow *= (0.35 + 0.65 * np.exp(-((v + 0.46) / 0.26) ** 2)) * (1 - smoothstep((side - 0.95) / 0.45))
        along = np.clip((v + 0.08) / (ny + 0.08), 0, 1)
        nose = (0.05 + 0.17 * along) * np.exp(-((u - along * nx) / (0.13 + 0.15 * along)) ** 2)
        nose *= smoothstep((v + 0.15) / 0.2) * (1 - smoothstep((v - ny - 0.05) / 0.13))
        jaw = np.hypot((u - 0.5 * mx) / 1.12, np.maximum((v - 0.2) / (my + 0.52), (0.2 - v) / 1.9))
        shape = 0.24 * brow + nose + 0.20 * (1 - smoothstep((jaw - 0.86) / 0.20))
        for more, x, y, wide, high in ((0.09, mx, my, 0.55, 0.36), (0.09, mx, my + 0.5, 0.36, 0.2)):  # mouth, chin
            shape += more * bump(x, y, wide, high)
        smile = v - my + 0.05 * ((u - mx) / 0.42) ** 2
        lips = 0.018 * np.exp(-((np.abs(smile) - 0.07) / 0.06) ** 2) - 0.045 * np.exp(-(smile / 0.035) ** 2)
        shape += lips * (1 - smoothstep((np.abs(u - mx) - 0.34) / 0.16))
        for x in (-1, 1):  # the cheeks, the sockets of the eyes, and the lids in them
            shape += 0.08 * bump(0.72 * x, 0.42, 0.32, 0.25)
            shape += 0.07 * bump(0.5 * x, 0.0, 0.17, 0.12) - 0.10 * bump(0.5 * x, 0.02, 0.32, 0.2)
        height[box] += cv2.resize(0.5 * self.wide * shape, size, interpolation=cv2.INTER_LINEAR)

    def _add_hand(self, flat, plates, height, body):
        """Put a hand of rock in front of the rest, with a plate for each bone."""
        palm = float(np.clip(palm_length(flat), 4, 200))
        flat, size = np.clip(flat, -2000, 3000), plates.shape[::-1]
        hand = np.zeros(size[::-1], np.uint8)
        for finger in self.FINGERS:
            cv2.polylines(hand, [np.int32(flat[list(finger)])], False, 1, max(2, round(0.30 * palm)))
        hull = cv2.convexHull(np.int32(flat[[0, 1, 2, 5, 9, 13, 17]]))
        cv2.fillConvexPoly(hand, hull, 1)
        cv2.polylines(hand, [hull], True, 1, max(2, round(0.24 * palm)))
        seeds = [flat[finger[i]] + (flat[finger[i + 1]] - flat[finger[i]]) * self.rng.uniform(0.3, 0.7)
                 for i in range(3) for finger in self.FINGERS]
        seeds += [0.45 * flat[0] + 0.55 * flat[i] for i in (5, 13, 17, 9)] + [flat[0]]
        x, y, w, h = cv2.boundingRect(hand)
        seeds = np.round(seeds).astype(int) - (x, y)
        seeds = seeds[np.all((seeds >= 0) & (seeds < (w, h)), axis=1)]
        if not len(seeds):
            return
        seeds = seeds[self._apart(seeds, np.full(len(seeds), 0.20 * palm))]

        # The arm behind it, which sinks into the rest of you further away
        arm, back = np.zeros_like(hand), (flat[0] - flat[9]) / max(1e-3, np.linalg.norm(flat[0] - flat[9]))
        for far in np.linspace(2.2, 0, 12):
            cv2.circle(arm, [int(v) for v in flat[0] + far * palm * back], int((0.34 + 0.05 * far) * palm),
                       int(255 * (1 - far / 2.3)), -1)
        soft = (int(0.24 * palm) + 1,) * 2
        height += 0.40 * palm / 255 * cv2.blur(cv2.blur(arm, soft), soft)

        box = np.s_[y:y + h, x:x + w]
        hand = hand[box]
        body[box] |= hand
        near = self._divide(seeds, (w, h)) + np.uint16(len(self.seeds))
        plates[box] = np.where(hand > 0, near, plates[box])
        self.seeds = np.concatenate([self.seeds, seeds + (x, y)])
        # The palm is round at its edges, and each finger is round too
        edge = cv2.distanceTransform(cv2.copyMakeBorder(hand, 1, 1, 1, 1, cv2.BORDER_REPLICATE), cv2.DIST_L2, 3)
        thick = 0.12 + 0.12 * np.sqrt(1 - (1 - np.clip(edge[1:-1, 1:-1] / (0.15 * palm), 0, 1)) ** 2)
        away = np.full((h, w), 1e3, np.float32)
        for finger in self.FINGERS:
            line = np.ones((h, w), np.uint8)
            cv2.polylines(line, [np.int32(flat[list(finger)] - (x, y))], False, 0)
            away = cv2.min(away, cv2.distanceTransform(line, cv2.DIST_L2, 3))
        thick += 0.17 * np.maximum(0, 1 - (away / (0.15 * palm)) ** 2)
        under = cv2.blur(height[box], (int(palm) + 1,) * 2)
        height[box] = np.where(hand > 0, under + palm * thick, height[box])

    def _light(self):
        """How the rock looks with the light on it. `cracked` is the same just before it breaks."""
        size, gap, solid, deep, height = self.carved
        left, top, w, h = self.place
        right, below = (cv2.Sobel(height, cv2.CV_32F, *way, ksize=3, scale=1 / 8) for way in ((1, 0), (0, 1)))
        light = self.LIGHT[0] * right + self.LIGHT[1] * below + self.LIGHT[2]
        light = np.clip(light / np.sqrt(1 + right * right + below * below), 0, 1)
        shadow = np.zeros_like(height)
        for far in (2, 4, 7, 11, 16, 22):  # what stands between a spot and the light
            moved = cv2.warpAffine(height, np.float32([[1, 0, 0.6 * far], [0, 1, 0.8 * far]]), size,
                                   borderMode=cv2.BORDER_REPLICATE)
            shadow = cv2.max(shadow, cv2.subtract(moved, height) - 0.82 * far)
        light *= 1 - 0.72 * np.minimum(1, shadow / (0.16 * gap))
        light *= self._features(self.frozen[top:top + h, left:left + w], solid, size)
        hollow = cv2.GaussianBlur(height, (0, 0), 0.5 * gap) - height
        around = np.clip(1 - hollow / (0.42 * gap), 0.35, 1.15)
        worn = np.clip(0.45 * (height - cv2.GaussianBlur(height, (0, 0), 1.6)), 0, 0.5) * (0.3 + 0.7 * light)
        patches = cv2.resize(self.rng.normal(0, 1, (size[1] // 5 + 2, size[0] // 5 + 2)).astype(np.float32), size,
                             interpolation=cv2.INTER_CUBIC)
        tones = self.STONE[0] + (self.STONE[1] - self.STONE[0]) * self.rng.beta(2, 2, (len(self.seeds), 1))
        tones = (self.lit * tones * self.rng.normal(1, 0.09, (len(self.seeds), 1))).astype(np.float32)
        colours = []
        for i, patchy in enumerate((0.11, 0.075, 0.045)):
            colour = tones[:, i][self.plates] * (self.SHADE[i] * around + self.SUN[i] * light) * (1 + patchy * patches)
            colours.append(colour + worn * (self.lit * self.WORN[i] - colour))
        grain = np.frombuffer(self.rng.bytes(w * h), np.uint8).reshape(h, w)
        grain = cv2.convertScaleAbs(cv2.GaussianBlur(grain, (3, 3), 0), alpha=0.3, beta=90)
        grain = cv2.cvtColor(grain, cv2.COLOR_GRAY2BGR)

        def rock(width):
            shade = smoothstep(deep / width)
            whole = cv2.merge([cv2.convertScaleAbs(colour * (dark + (1 - dark) * shade))
                               for colour, dark in zip(colours, self.CRACK)])
            return cv2.multiply(cv2.resize(whole, (w, h), interpolation=cv2.INTER_CUBIC), grain, scale=1 / 128)
        self.rock, self.cracked = rock(0.02 * gap + 0.4), rock(0.13 * gap + 0.8)
        if self.face is not None:
            self._look()
        del self.carved

    def _look(self):
        """His mouth, and his eyes: small, half closed and in the shadow of the brow. They close when it cracks."""
        left, top, w, h = self.place
        x, y = (self.middle + 0.5 * self.wide * self.axes[1] - (left, top)).astype(int)
        reach = int(1.35 * self.wide) + 2
        x, y, w, h = max(0, x - reach), max(0, y - reach), min(w, x + reach), min(h, y + reach)
        if x >= w or y >= h:
            return
        box, w, h = np.s_[y:h, x:w], w - x, h - y
        eyes, looking, shut, mouth = (np.zeros((h, w, *more), np.uint8) for more in ((3,), (), (), ()))
        tilt = float(np.degrees(np.arctan2(self.axes[0][1], self.axes[0][0])))

        def oval(picture, at, wide, high, tone, first=0, last=360, thick=-1):
            at = self.middle + np.float32(at) * self.wide @ self.axes - (left + x, top + y)
            axes = [max(1, int(16 * self.wide * v)) for v in (wide, high)]
            cv2.ellipse(picture, [int(16 * v) for v in at], axes, tilt, first, last, tone, thick, cv2.LINE_AA, 4)
        apart = np.linalg.norm(self.face[1] - self.face[0]) / self.wide / 2
        for at in (-apart, apart):
            oval(looking, (at, -0.020), 0.180, 0.090, 255, 0, 180)
            oval(looking, (at, -0.015), 0.180, 0.024, 255)
            for wide, tone in ((0.3, (100, 124, 142)), (0.090, (92, 70, 42)), (0.074, (168, 126, 70)),
                               (0.036, (26, 22, 20))):
                oval(eyes, (at, 0.0), wide, wide, tone)
            oval(eyes, (at - 0.030, 0.008), 0.016, 0.016, (176, 182, 186))
            oval(shut, (at, -0.02), 0.180, 0.070, 255, 8, 172, max(1, round(0.035 * self.wide)))
        if not len(self.hands) or min(np.linalg.norm(hand - self.face[3]) for hand in self.hands) > 1.2 * self.wide:
            at = self.mouth[0], self.mouth[1] - 0.075
            oval(mouth, at, 0.45, 0.075, 255, 14, 166, max(1, round(0.03 * self.wide)))
        clear = 255 * (self.plates < self.own).astype(np.uint8)  # where none of your hands are in front of it
        clear = cv2.resize(clear, self.place[2:], interpolation=cv2.INTER_NEAREST)[box]
        soft = 0.010 * self.wide + 0.3
        looking, shut, mouth = (cv2.GaussianBlur(cv2.min(part, clear), (0, 0), soft * more)
                                for part, more in ((looking, 1), (shut, 1.4), (mouth, 1.4)))
        rim = cv2.subtract(cv2.GaussianBlur(looking, (0, 0), 0.035 * self.wide + 0.5), looking)
        for rock, dark in ((self.rock, rim), (self.cracked, shut)):
            keep = cv2.bitwise_not(cv2.convertScaleAbs(cv2.max(dark, mouth), alpha=0.72))
            rock[box] = cv2.multiply(rock[box], cv2.cvtColor(keep, cv2.COLOR_GRAY2BGR), scale=1 / 255)
        # An eye in the shade is as dark as the rock around it
        light = cv2.cvtColor(self.rock[box], cv2.COLOR_BGR2GRAY)
        light = cv2.blur(light, (int(0.35 * self.wide) + 1,) * 2) / max(1, np.median(light))
        eyes = cv2.multiply(eyes, cv2.merge([np.clip(light, 0.45, 1).astype(np.float32)] * 3), dtype=cv2.CV_8U)
        looking = cv2.cvtColor(looking, cv2.COLOR_GRAY2BGR)
        self.rock[box] = cv2.add(cv2.multiply(self.rock[box], cv2.bitwise_not(looking), scale=1 / 255),
                                 cv2.multiply(eyes, looking, scale=0.9 * self.lit / 255))

    def _break_up(self):
        """Which plates stay together when it breaks, and where each piece goes."""
        left, top, w, h = self.place
        inside = np.nonzero(self.inside)[0]
        middles = self.seeds[self.rng.permutation(inside)[:self.PIECES]]
        nearest = np.argmin(np.linalg.norm(self.seeds[:, None] - middles[None], axis=2), axis=1).astype(np.uint8)
        self.parts = nearest[self.plates]
        whole = cv2.merge([*cv2.split(self.cracked), np.full((h, w), 255, np.uint8)])
        dark = [float(tone) for tone in 0.42 * self.lit * self.STONE.mean(axis=0) / 255]
        for number in range(len(middles)):
            part = cv2.compare(self.parts, number, cv2.CMP_EQ)
            x, y, wide, high = cv2.boundingRect(part)
            if not wide:
                continue
            part = cv2.copyMakeBorder(part[y:y + high, x:x + wide], 1, 1, 1, 1, cv2.BORDER_REPLICATE)
            part = cv2.resize(part, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)[2:-2, 2:-2]
            box = np.s_[2 * y:2 * (y + high), 2 * x:2 * (x + wide)]
            mask = cv2.multiply(part, self.shape[box][:2 * high, :2 * wide], scale=1 / 255)
            a, b, wide, high = cv2.boundingRect(mask)
            if wide < 3 or high < 3:
                continue
            x, y, mask = 2 * x + a, 2 * y + b, mask[b:b + high, a:a + wide]
            tile = cv2.multiply(whole[y:y + high, x:x + wide], cv2.merge([mask] * 4), scale=1 / 255)
            # It's thick: you see a dark side of it at the bottom right
            thick = int(np.clip(0.11 * min(wide, high), 2, 9))
            tile = cv2.copyMakeBorder(tile, 1, 1 + thick, 1, 1 + thick, cv2.BORDER_CONSTANT, value=0)
            front = cv2.extractChannel(tile, 3)
            behind = cv2.subtract(cv2.dilate(front, np.eye(thick + 1, dtype=np.uint8), anchor=(thick, thick)), front)
            tile = cv2.add(tile, cv2.merge([cv2.convertScaleAbs(behind, alpha=tone) for tone in (*dark, 1)]))
            at = np.float32([left + x + (wide + thick) / 2, top + y + (high + thick) / 2])
            reach = 0.5 * np.hypot(wide + thick, high + thick) + 2
            low = (self.height - at[1]) / max(1, self.height - top)  # 0 at the bottom, 1 at the top of you
            speed = np.float32([self.rng.normal(0, 55) + 90 * (at[0] - left - w / 2) / w, -self.rng.uniform(0, 90)])
            down = max(0.0, self.height + reach - at[1])  # how far until it's gone, and how long that takes
            takes = (-speed[1] + np.sqrt(speed[1] ** 2 + 2 * self.WEIGHT * down)) / self.WEIGHT
            wait = float(np.clip(0.20 * low + self.rng.uniform(0, 0.09), 0, max(0.0, self.FALL - 0.03 - takes)))
            self.waits[number] = wait
            self.pieces.append((tile, at, reach, speed, self.rng.normal(0, 130), wait))
        self.pieces.sort(key=lambda piece: -piece[1][1])  # those from higher up fall in front of the others

    def _stand(self, picture, spread):
        """Draw the plates that are there already, and haven't fallen yet."""
        left, top, w, h = self.place
        late = self.clock - self.breaks
        if late > self.waits[np.isfinite(self.waits)].max(initial=0):
            return
        shape = self.shape
        if spread < 1.15:
            there = np.clip((spread * 1.05 - self.turns) / 0.05, 0, 1)
            shown = cv2.resize((255 * there).astype(np.uint8)[self.plates], (w, h), interpolation=cv2.INTER_LINEAR)
            shape = cv2.multiply(shape, shown, scale=1 / 255)
            box, shown = np.s_[top:top + h, left:left + w], cv2.cvtColor(shown, cv2.COLOR_GRAY2BGR)
            picture[box] = cv2.add(cv2.multiply(picture[box], cv2.bitwise_not(shown), scale=1 / 255),
                                   cv2.multiply(self.behind[box], shown, scale=1 / 255))  # so you don't stick out
        if late > 0:
            still = cv2.LUT(self.parts, np.where(self.waits > late, 255, 0).astype(np.uint8))
            shape = cv2.multiply(shape, cv2.resize(still, (w, h), interpolation=cv2.INTER_LINEAR), scale=1 / 255)
        wide = float(smoothstep((late + 0.30) / 0.28))  # the cracks get wider
        rock = self.rock if wide <= 0 else cv2.addWeighted(self.rock, 1 - wide, self.cracked, wide, 0)
        if spread < 1.4:  # each plate is brighter when it has just appeared
            fresh = 60 * np.exp(-np.maximum(0, spread - self.turns) / 0.13) * (self.turns < spread)
            fresh = cv2.resize(fresh.astype(np.uint8)[self.plates], (w, h), interpolation=cv2.INTER_LINEAR)
            rock = cv2.add(rock, cv2.cvtColor(fresh, cv2.COLOR_GRAY2BGR))
        shake = np.zeros(2, int) if late < -0.22 or late > 0 else np.round(self.rng.normal(0, 1.3, 2)).astype(int)
        x, y = np.clip((left, top) + shake, 0, (self.width - w, self.height - h))
        box = np.s_[y:y + h, x:x + w]
        shape = cv2.cvtColor(shape, cv2.COLOR_GRAY2BGR)
        picture[box] = cv2.add(cv2.multiply(rock, shape, scale=1 / 255),
                               cv2.multiply(picture[box], cv2.bitwise_not(shape), scale=1 / 255))

    def _drop(self, picture, piece, t):
        """Draw a piece that has been falling for `t` seconds."""
        tile, at, reach, speed, spin, _ = piece
        x, y = at + speed * max(0.0, t)
        y += 0.5 * self.WEIGHT * max(0.0, t) ** 2
        x0, x1 = max(0, int(x - reach)), min(self.width, int(x + reach) + 1)
        y0, y1 = max(0, int(y - reach)), min(self.height, int(y + reach) + 1)
        if t <= 0 or x0 >= x1 or y0 >= y1:
            return
        middle = tile.shape[1] / 2 - 0.5, tile.shape[0] / 2 - 0.5
        turn = cv2.getRotationMatrix2D(middle, spin * t, 1.0)
        turn[:, 2] += x - middle[0] - x0, y - middle[1] - y0
        tile = cv2.warpAffine(tile, turn, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=0)
        around = cv2.cvtColor(cv2.bitwise_not(cv2.extractChannel(tile, 3)), cv2.COLOR_GRAY2BGR)
        part = picture[y0:y1, x0:x1]
        picture[y0:y1, x0:x1] = cv2.add(cv2.multiply(part, around, scale=1 / 255),
                                        cv2.cvtColor(tile, cv2.COLOR_BGRA2BGR))

    def _stir(self):
        """The small stones, and the cloud of dust."""
        left, top, w, h = self.place
        starts = np.float32(self.hands) if len(self.hands) else np.float32([(left + w / 2, top + 0.8 * h)])
        inside = self.seeds[np.nonzero(self.inside)[0]] * 2 + (left, top)
        first, later = 36, 90
        at = np.concatenate([starts[self.rng.integers(0, len(starts), first)],
                             inside[self.rng.integers(0, len(inside), later)]])
        way = self.rng.uniform(0, 2 * np.pi, first + later)
        fast = np.concatenate([self.rng.uniform(150, 620, first), self.rng.uniform(20, 260, later)])
        self.stones = np.stack([*at.T, fast * np.cos(way), fast * np.sin(way) - 120, np.concatenate([
            np.full(first, self.starts), self.breaks + self.rng.uniform(0, 0.25, later)]),
            self.rng.uniform(1.0, 3.6, first + later), self.rng.uniform(0.35, 1.0, first + later)], 1)
        small = cv2.resize(self.shape, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
        cloud = np.zeros((self.height // 8, self.width // 8), np.float32)
        y, x = top // 8, left // 8
        small = small[:cloud.shape[0] - y, :cloud.shape[1] - x]
        cloud[y:y + small.shape[0], x:x + small.shape[1]] = small / 255
        self.cloud = [cv2.GaussianBlur(cloud, (0, 0), blur) for blur in (4, 11)]
        self.swirl = ripples(self.rng, 256, self.width // 8, 14, 18)

    def _pebbles(self, picture):
        for x, y, vx, vy, since, size, tone in self.stones:
            t = self.clock - since
            y += vy * t + 0.5 * self.WEIGHT * t * t
            x += vx * t
            if t > 0 and -4 < x < self.width + 4 and -4 < y < self.height + 4:
                colour = self.lit * (0.45 * self.STONE[0] + (self.STONE[1] - 0.45 * self.STONE[0]) * tone)
                colour = tuple(float(c) for c in colour)
                cv2.circle(picture, (int(8 * x), int(8 * y)), int(8 * size), colour, -1, cv2.LINE_AA, 3)

    def _dusty(self, picture):
        late = self.clock - self.breaks
        if late <= -0.1:
            return
        thick = float(smoothstep((late + 0.1) / 0.35) * (1 - smoothstep((late - 0.25) / (self.FALL - 0.27))))
        wider = float(smoothstep(late / 0.7))
        at = int(self.clock * 60) + np.arange(self.cloud[0].shape[0])
        dust = (self.cloud[0] * (1 - wider) + 1.5 * self.cloud[1] * wider) * (1.5 * self.swirl[at % 256] - 0.15)
        dust = np.clip(190 * thick * dust, 0, 200).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(dust)
        if w and h:
            box = np.s_[8 * y:8 * (y + h), 8 * x:8 * (x + w)]
            dust = cv2.resize(dust[y:y + h, x:x + w], (8 * w, 8 * h), interpolation=cv2.INTER_LINEAR)
            dust = cv2.cvtColor(dust, cv2.COLOR_GRAY2BGR)
            picture[box] = cv2.add(cv2.multiply(picture[box], cv2.bitwise_not(dust), scale=1 / 255),
                                   cv2.multiply(dust, np.array([*self.DUST, 0]) * self.lit, scale=1 / 255))


class Web(Vanishing):
    """A web flies from your hand to the camera and sticks to it. When it falls off, nobody's there."""

    FLIES, STAYS, FALLS = 0.14, 0.62, 0.42  # seconds until it hits, until it comes off, and until it's gone
    ENDS = FLIES + STAYS + FALLS  # how long it takes after the shot
    THREADS, STRANDS = 1500, 19  # thin ones, and thick ones that hold on to the edges of the picture
    MARGIN = np.array([160, 200])  # pixels that it's larger than the picture on each side, or its edges look cut
    PRECISE = cv2.LINE_AA, 4  # for OpenCV: soft edges, and places in 16ths of a pixel

    def __init__(self, room, person, side, shoots=0.2, seed=None, rest=0.0):
        """The web is shot at `shoots` seconds."""
        super().__init__(room, person, side, shoots + self.ENDS, seed)
        self.shoots, self.rest, self.person, self.web = shoots, rest, person, None
        self.size = self.width + 2 * int(self.MARGIN[0]), self.height + 2 * int(self.MARGIN[1])
        self.work = [self._spin, self._tie]  # one for each picture, so that it doesn't stop for long

    @property
    def finished(self):
        return self.clock >= self.seconds + max(0.1, self.rest)

    def step(self, frame, person, dt):
        """The next picture. `person` is only needed until the web is shot."""
        self.clock += dt
        late = self.clock - self.shoots
        if self.clock >= self.seconds:
            return self.room.copy()
        if self.needs_person:
            self.person = self.person if person is None else person
        if late < 0:
            if self.work:
                self.work.pop(0)()
            return frame
        if self.needs_person:
            self.needs_person, self.frozen = False, frame
            self.person = self._with_arms(self.person)
            self._cut_out(frame, self.person)
            self.work += [self._close, self._weigh]
        elif self.work:
            self.work.pop(0)()
        while self.work and late > self.FLIES - 0.05:
            self.work.pop(0)()
        if late < self.FLIES:
            picture = self.frozen.copy()
            self._fly(picture, late / self.FLIES)
        else:  # you're behind the web, and that's when you go
            settle = float(smoothstep((late - self.FLIES) / 0.25))
            picture = cv2.addWeighted(self.behind, 1 - settle, self.room, settle, 0)
            self._stick(picture, late - self.FLIES)
        return picture

    def _with_arms(self, person):
        """The outline of a person often leaves out a raised hand and the arm below it, and you'd see them through
        the web. The arm is added wider than it is, because a wrist can be bent."""
        person = person.copy()
        for flat in self.fingers:
            palm = float(np.clip(palm_length(flat), 12, 300))
            flat = np.clip(flat, -2000, 3000).astype(np.float32)
            down = (flat[0] - flat[9]) / max(1.0, float(np.linalg.norm(flat[0] - flat[9])))
            cv2.fillConvexPoly(person, np.int32(cv2.convexHull(flat)), 1.0)
            for far in np.linspace(0, 2.8, 8):
                spot = np.int32(flat[0] + far * palm * down).tolist()
                cv2.circle(person, spot, int((0.45 + 0.3 * far) * palm), 1.0, -1)
        return person

    # -- the web: `net` is where it is, and `thread` how light it is there

    def _lines(self, points, thick, light):
        points = [np.round(16 * (np.float32(line) + self.MARGIN)).astype(np.int32) for line in points]
        cv2.polylines(self.net, points, False, 255, thick, *self.PRECISE)
        cv2.polylines(self.thread, points, False, light, thick, *self.PRECISE)

    def _threads(self, starts, ways, lengths, lights):
        """Thin threads, slightly bent. The lighter ones lie on top."""
        ends = starts + lengths * ways
        bent = (starts + ends) / 2 + self.rng.normal(0, 0.09, starts.shape) * lengths
        lines = np.stack([starts, bent, ends], axis=1)
        for light, some in zip(lights, np.array_split(lines, len(lights))):
            for thick in (1, 2, 3):
                self._lines(some[thick - 1::3], thick, light)

    def _spin(self):
        """Hundreds of thin threads in all directions, but most of them lead away from the spot where it hits."""
        rng, many = self.rng, self.THREADS
        columns = self.person.sum(axis=0)
        you = float((columns * np.arange(self.width)).sum() / columns.sum()) if columns.any() else self.width / 2
        self.hit = np.float32([0.75 * you + 0.125 * self.width, 0.5 * self.height])
        self.net = np.zeros(self.size[::-1], np.uint8)
        self.thread = np.full_like(self.net, 136)
        angles, far = rng.uniform(0, 2 * np.pi, many), 0.44 * self.width * rng.random((many, 1)) ** 0.7
        starts = self.hit + far * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        angles += rng.normal(0, 0.6, many)
        ways = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        self._threads(starts, ways, self.width * rng.uniform(0.04, 0.17, (many, 1)), (104, 158, 182, 204, 224, 244))

    def _tie(self):
        """Thick strands that hold on to the edges of the picture, and threads that sag between them."""
        rng, along = self.rng, np.linspace(0, 940, 7)
        angles = 2 * np.pi * (np.arange(self.STRANDS) + rng.uniform(-0.3, 0.3, self.STRANDS)) / self.STRANDS
        self.ways = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        strands = [self.hit + way * along[:, None] + np.float32([-way[1], way[0]]) * rng.normal(0, 16, (7, 1))
                   * np.sin(along / 333)[:, None] for way in self.ways]
        for far in 90 * 1.30 ** np.arange(9):
            spots = [np.float32([np.interp(far * rng.uniform(0.93, 1.07), along, strand[:, i]) for i in (0, 1)])
                     for strand in strands]
            for a, b in zip(spots, spots[1:] + spots[:1]):
                if rng.random() < 0.88:
                    middle, inwards = (a + b) / 2, self.hit - (a + b) / 2
                    self._lines([[a, 0.55 * a + 0.45 * middle + 0.07 * inwards, middle + 0.10 * inwards,
                                  0.55 * b + 0.45 * middle + 0.07 * inwards, b]], int(rng.integers(3, 7)), 244)
        for strand in strands:
            for a, b, thick in zip(strand, strand[1:], (15, 12, 10, 8, 6, 4)):
                self._lines([[a, b]], thick, 255)

    def _close(self):
        """There are no gaps in front of you or around the spot where it hits."""
        rng, (left, top) = self.rng, self.MARGIN // 8
        you = cv2.resize(self.person, (self.width // 8, self.height // 8), interpolation=cv2.INTER_AREA)
        you = cv2.copyMakeBorder((you > 0.03).astype(np.uint8), top, top, left, left, cv2.BORDER_REPLICATE)
        you[:top // 2], you[-top // 2:] = 0, 0  # it goes on a bit beyond the picture, but not to its own edge
        blob = self.hit + self.ways * rng.uniform(0.16, 0.30, (self.STRANDS, 1)) * self.width + self.MARGIN
        cv2.fillPoly(you, [np.int32(blob / 8)], 1)
        near = cv2.dilate(you, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        # Beyond that its edge is ragged, and doesn't have your outline
        ragged = cv2.GaussianBlur(near.astype(np.float32), (0, 0), 6)
        ragged += cv2.resize(rng.uniform(-0.25, 0.25, (16, 24)).astype(np.float32), near.shape[::-1],
                             interpolation=cv2.INTER_CUBIC)
        near = cv2.max(near, (ragged > 0.38).astype(np.uint8))
        closed = cv2.resize(cv2.GaussianBlur(255 * near, (0, 0), 0.8), self.size, interpolation=cv2.INTER_CUBIC)
        # Loose threads all along that edge
        edges = np.concatenate([edge[:, 0] for edge in cv2.findContours(
            near, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]])
        edges = 8.0 * edges[rng.integers(0, len(edges), 420)] + rng.uniform(-4, 12, (420, 2)) - self.MARGIN
        out = edges - self.hit
        out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-6) + rng.normal(0, 0.5, out.shape)
        self.net = cv2.max(self.net, closed)
        self._threads(edges - 40 * out, out, rng.uniform(50, 135, (len(out), 1)), (150, 190, 220, 244))

    def _weigh(self):
        """Give the threads some depth, and make them darker in a dark room."""
        lit = float(np.clip(0.5 + self.frozen[::8, ::8].mean() / 220, 0.6, 1.0))
        soft = cv2.GaussianBlur(cv2.addWeighted(self.thread, 0.7, self.net, 0.3, 0), (0, 0), 1.5)
        moved = cv2.warpAffine(soft, np.float32([[1, 0, 3], [0, 1, 4]]), self.size,
                               borderMode=cv2.BORDER_REPLICATE)
        clumps = self.rng.integers(96, 160, (14, 21), dtype=np.uint8)
        clumps = cv2.resize(clumps, self.size, interpolation=cv2.INTER_CUBIC)
        light = cv2.addWeighted(cv2.addWeighted(soft, 1.0, moved, -1.0, 128), 1.0, clumps, 0.35, -45)
        light = cv2.addWeighted(self.thread, 1.0, light, 1.0, -132)
        colours = [cv2.multiply(light, self.net, scale=tone * lit / 255) for tone in (1.0, 0.99, 0.97)]
        self.web = cv2.merge(colours), cv2.merge([self.net] * 3)

    # -- where it goes

    def _fly(self, picture, flown):
        """It comes from your wrist, and a strand still ties it to you."""
        x, y, w, h = self.box if self.still is not None else (self.width // 2, self.height // 2, 0, 0)
        start = np.float32(self.fingers[0][0]) if len(self.fingers) else np.float32([x + w / 2, y + 0.6 * h])
        size, there = 0.03 + 0.97 * flown ** 2.2, start + (self.hit - start) * flown ** 1.5
        strand = np.linspace(start, there, 6) + 14 * np.sin(np.linspace(0, 3.1, 6))[:, None] * np.float32([0, 1])
        for a, b, thick in zip(strand, strand[1:], np.linspace(3, 4 + 30 * size, 5)):
            a, b = (np.round(16 * end).astype(int).tolist() for end in (a, b))
            cv2.line(picture, a, b, (226, 224, 220), round(thick), *self.PRECISE)
        if self.web is not None:
            self._draw(picture, there, size, 0.5 * (1 - flown))

    def _stick(self, picture, since):
        """It hits the camera, stays there for a moment while it starts to sag, and falls off."""
        off = max(0.0, (since - self.STAYS) / self.FALLS)
        size = (1 + 0.07 * np.exp(-since / 0.035)) * (1 - 0.18 * off)
        sag = 0.02 * min(1.0, since / self.STAYS) ** 2
        there = self.hit + np.float32([0.03 * self.side * self.width * off, (sag + 1.5 * off ** 2) * self.height])
        self._draw(picture, there, size, 0.10 * self.side * off, blur=int(70 * off) + 1 if off > 0.25 else 1)

    def _draw(self, picture, there, size, turn, blur=1):
        """With the spot where it hits at `there`."""
        c, s = size * np.cos(turn), size * np.sin(turn)
        x, y = self.hit + self.MARGIN
        move = np.float32([[c, -s, there[0] - c * x + s * y], [s, c, there[1] - s * x - c * y]])
        light, net = (cv2.warpAffine(layer, move, (self.width, self.height)) for layer in self.web)
        if blur > 1:
            light, net = (cv2.blur(layer, (1, blur)) for layer in (light, net))
        cv2.multiply(picture, cv2.bitwise_not(net), picture, scale=1 / 255)
        cv2.add(picture, light, picture)


def measure(face):
    """The middle between someone's eyes, the ways across and down their face, and how far apart their eyes are."""
    (x0, y0), (x1, y1), _, _, ear, other = face.tolist()
    apart = math.hypot(x1 - x0, y1 - y0)
    x, y = ((x1 - x0) / apart, (y1 - y0) / apart) if apart else (1.0, 0.0)
    return (np.float32([(x0 + x1) / 2, (y0 + y1) / 2]), np.float32([(x, y), (-y, x)]),
            max(2.0, apart, 0.42 * math.dist(ear, other)))


def irises(frame, face):
    """Where someone's irises are, and how sure that is, from 0 to 1. The eyes of `face` are only close to them.

    An iris is darker than what's beside and below it, and eyes are less red than skin, whatever colour that has. A
    brow is like that too if the eye below it is closed, but then there's the dark line of the lashes."""
    _, axes, wide = measure(face)
    size, reach, rim = 40, 15, 9  # there are `size` pixels between the eyes in the pictures where they're looked for
    many, steps = 2 * reach + 1, np.arange(-reach, reach + 1, dtype=np.float32) / size
    off = steps ** 2 + (steps[:, None] + 0.10) ** 2  # those points are usually a bit too low
    turn, looks = axes * (2 * size / wide), []

    def beside(picture, x, y):
        return picture[rim + y:rim + y + many, rim + x:rim + x + many]

    def usual(picture, share):  # that much of it is less than this. NumPy's own ways take a lot longer
        return float(np.partition(picture, int(share * picture.size), axis=None)[int(share * picture.size)])
    for eye in face[:2]:
        move = np.column_stack([turn, 2 * (reach + rim) + 0.5 - turn @ eye]).astype(np.float32)
        part = cv2.warpAffine(frame, move, (2 * (many + 2 * rim),) * 2, borderMode=cv2.BORDER_REPLICATE)
        part = cv2.resize(part, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
        grey, red = part @ np.float32([0.114, 0.587, 0.299]), np.log((part[..., 2] + 9) / (part[..., 1] + 9))
        grey /= max(20.0, usual(grey, 0.8))
        spot, soft = beside(cv2.GaussianBlur(grey, (5, 5), 1.4), 0, 0), cv2.blur(grey, (3, 3))
        low = cv2.blur(grey, (7, 3))
        whites = np.minimum(beside(soft, -6, 0), beside(soft, 6, 0)) - spot
        dark = np.minimum(whites, beside(low, 0, 7) - spot + 0.35 * np.maximum(0, whites))
        pale = usual(red, 0.5) - beside(cv2.blur(red, (15, 5)), 0, 0)
        lines = np.minimum(low[:-8], low[8:]) - low[4:-4]
        looks.append((dark, pale, lines, np.minimum(dark, 0.35) + np.clip(pale, -0.1, 0.2) - 1.2 * off))
    # Both are away from the points of the face in a similar way
    near = np.maximum.reduce([
        cv2.dilate(looks[1][3], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * far + 1,) * 2))
        - 1.5 * (far / size) ** 2 for far in (0, 2, 4, 6, 8)])
    y, x = np.unravel_index(np.argmax(looks[0][3] + near), off.shape)
    apart = (steps - steps[x]) ** 2 + (steps[:, None] - steps[y]) ** 2
    v, u = np.unravel_index(np.argmax(looks[1][3] - 1.5 * apart), off.shape)
    spots, sure = [], []
    for (dark, pale, lines, _), (x, y), eye in zip(looks, ((x, y), (u, v)), face[:2]):
        part = np.s_[max(0, y - 3):y + 4, max(0, x - 3):x + 4]  # more exactly than in whole pixels
        much = np.maximum(0, dark[part] - 0.6 * dark[y, x]) + 1e-6
        at = np.float32([(much * steps[part[1]]).sum(), (much * steps[part[0], None]).sum()]) / much.sum()
        spots.append(eye + wide * at @ axes)
        lashes = lines[rim + y + 3:rim + y + 14, rim + x - 2:rim + x + 3].max(initial=0)
        sure.append(smoothstep((dark[y, x] - 0.03) / 0.06) * smoothstep((pale[y, x] - 0.01) / 0.04)
                    * smoothstep((0.42 - np.sqrt(off[y, x])) / 0.08)
                    * (smoothstep((0.06 - lashes) / 0.03) if dark[y, x] < 0.2 else 1))  # or it's a pair of glasses
    return np.float32(spots), float(min(sure))


class Skin:
    """Finds someone's skin by its colour. What it looks like in this light is learned from their own face, neck and
    hands, and what isn't skin from their hair, their clothes and the room behind them.

    Colours are looked up in a picture of a quarter of the size, and one of half the size gives the borders. The ovals
    on a face are counted from the middle between the eyes, in times the distance between them: how far across and
    down they are, and how far they reach both ways."""

    LEVELS = 40  # of blue, green and red in the tables. They're closer together for dark colours
    NOISE = 9.0  # is added to every colour, so that small differences in the dark don't matter
    SKIN, REST = (0.10, 0.36), (0.085, 0.40)  # how much colours vary, in their tint and in how bright they are
    STRANGE = 12.0  # a colour that's like nothing here is as unlike the rest as this
    TYPICAL = (165, 185, 225), (105, 135, 180), (65, 90, 140), (35, 50, 85)  # when there's nothing to learn from
    CHEEKS, EYES = (0, 0.60, 0.60, 0.42), ((-0.5, 0, 0.30, 0.17), (0.5, 0, 0.30, 0.17))
    FOREHEAD, THROAT = (0, -0.55, 0.42, 0.22), (0, 2.0, 0.45, 0.22)
    HAIR = (0, -1.45, 1.15, 0.65), (-1.55, -0.2, 0.28, 0.8), (1.55, -0.2, 0.28, 0.8)
    HEAD, BODY = (0, 0, 1.2, 1.2), (0, 5.0, 3.0, 2.0)
    FACE, NECK, ABOVE = (0, 0.40, 1.12, 1.50), (0, 2.1, 0.85, 0.85), (0, -2.0, 2.0, 0.80)
    # How likely skin is before you look at the colour: anywhere, above a forehead, in a face, on a neck and on a hand
    LIKELY = -1.0, -2.5, 0.8, 1.6, 1.6
    BONES = (0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (0, 17, 18, 19, 20), (5, 9, 13, 17)
    PERSON = (255 * np.clip((np.arange(256) / 255 - 0.15) / 0.35, 0, 1)).astype(np.uint8)
    CALM = (0.6 * np.exp(-(np.arange(256) / 5.0) ** 2)).astype(np.float32)  # how much of the last picture stays
    REACH, STEEP = 4, 12.0  # how far away borders are looked for, and how clear they have to be

    def __init__(self):
        fine = np.log((np.arange(256) + 12) / 12) / np.log(267 / 12) * (self.LEVELS - 0.01)
        level = fine.astype(np.uint16)
        self.places = np.stack([level * self.LEVELS ** 2, level * self.LEVELS, level], -1)[None]
        tones = np.interp(np.arange(self.LEVELS) + 0.5, fine, np.arange(256)).astype(np.float32)
        self.colours = self._split(np.stack(np.meshgrid(tones, tones, tones, indexing="ij"), -1).reshape(-1, 3))
        self.tables = self.tone = self.last = None
        self.sure, self.hands = False, 0  # whether it has seen their face, and how many hands

    def _split(self, colours):
        """Two numbers for the tint of each colour, and one for how bright it is."""
        blue, green, red = np.moveaxis(np.float32(colours), -1, 0)
        bright = 0.114 * blue + 0.587 * green + 0.299 * red
        return np.stack([np.log((red + self.NOISE) / (green + self.NOISE)),
                         np.log((blue + self.NOISE) / (green + self.NOISE)), np.log(bright + self.NOISE)], -1)

    def _unlike(self, colours, known, spread):
        """How far away the nearest of the `known` colours is from each of these."""
        away = np.full(len(colours), 99, np.float32)
        tint = spread[0] ** 2 + 0.05 / (np.exp(colours[:, 2]) - self.NOISE + 4)  # dark colours are less exact
        for one in known:
            off = colours - one
            away = np.minimum(away, (off[:, 0] ** 2 + off[:, 1] ** 2) / tint + (off[:, 2] / spread[1]) ** 2)
        return away

    def _tones(self, frame, where, many, usual=None):
        """The `many` colours that most of these pixels have. Those that are too far from the usual one don't count."""
        colours = self._split(frame[where])
        colours = colours[::len(colours) // 500 + 1]
        if usual and len(colours):
            off = np.linalg.norm((colours - np.median(colours, axis=0)) * (1, 1, usual[0]), axis=1)
            colours = colours[off < max(0.12, usual[1] * np.median(off))]
        if len(colours) < 8:
            return np.zeros((0, 3), np.float32)
        weight = np.float32([1, 1, 0.35])
        cv2.setRNGSeed(2)
        _, which, middles = cv2.kmeans(np.float32(colours * weight), many, None, (3, 8, 0.01), 1,
                                       cv2.KMEANS_PP_CENTERS)
        return middles[np.bincount(which[:, 0], minlength=many) > 0.03 * len(colours)] / weight

    @staticmethod
    def _ovals(picture, face, *ovals, tone=255):
        middle, axes, wide = measure(face)
        angle = float(np.degrees(np.arctan2(axes[0, 1], axes[0, 0])))
        for x, y, across, down in ovals:
            at = middle + wide * (np.float32([x, y]) @ axes)
            cv2.ellipse(picture, tuple(int(8 * v) for v in at), (int(8 * across * wide), int(8 * down * wide)),
                        angle, 0, 360, tone, -1, cv2.LINE_8, 3)
        return picture

    @staticmethod
    def _arms(picture, hands):
        """Each hand, and where the arm behind it is if you hold it straight."""
        for flat in hands:
            back = flat[0] - flat[9]
            cv2.fillConvexPoly(picture, cv2.convexHull(flat.round().astype(np.int32)), 255)
            cv2.line(picture, *(tuple(int(v) for v in at) for at in (flat[0], flat[0] + 2.6 * back)), 255,
                     max(2, int(np.linalg.norm(back))))
        return picture

    def learn(self, frame, person, face, hands=()):
        """`person` is where they are, from 0 to 255. Without a `face` or `hands` it makes do with typical colours."""
        nothing = np.zeros_like(person)
        there = (person > 200) & (cv2.dilate(self._arms(nothing.copy(), hands), np.ones((5, 5), np.uint8)) == 0)
        held = []  # each hand is in its own light
        for flat in hands:
            thick = max(1, int(0.13 * np.linalg.norm(flat[9] - flat[0])))
            lines = cv2.polylines(nothing.copy(), [flat[list(bone)].round().astype(np.int32) for bone in self.BONES],
                                  False, 1, thick)
            held.append(self._tones(frame, (lines > 0) & (person > 100), 2, (0, 1.0)))
        cheeks = hair = clothes = np.zeros((0, 3), np.float32)
        held = np.concatenate([cheeks, *held])
        if face is not None:
            where = self._ovals(self._ovals(nothing.copy(), face, self.CHEEKS), face, *self.EYES, tone=0) > 0
            cheeks = self._tones(frame, where & there, 3, (0.3, 2.2))
        self.sure, self.hands = len(cheeks) > 0, len(hands)
        if self.sure:
            self.tone = np.median(frame[where & there], axis=0)
            darkest, skin = cheeks[:, 2].min(), [cheeks]

            def alike(tones, tint, darker):  # what's too far from the colour of the cheeks is something else
                off = np.linalg.norm(tones[:, None, :2] - cheeks[None, :, :2], axis=2).min(axis=1)
                return tones[(off < tint) & (tones[:, 2] > darkest - darker)]
            for oval, tint in ((self.FOREHEAD, 0.13), (self.THROAT, 0.25)):
                skin.append(alike(self._tones(frame, (self._ovals(nothing.copy(), face, oval) > 0) & there, 2),
                                  tint, 0.28))
            skin, held = np.concatenate([*skin, alike(held, 0.12, 0.5)]), alike(held, 0.32, 0.5)
            where = self._ovals(self._ovals(nothing.copy(), face, *self.HAIR), face, self.HEAD, tone=0) > 0
            hair = self._tones(frame, where & there, 4)
            hair = hair[self._unlike(hair, skin, self.SKIN) > 1.2]
            clothes = self._tones(frame, (self._ovals(nothing.copy(), face, self.BODY) > 0) & there, 5)
            off = self._unlike(clothes, skin, self.SKIN)
            if np.any(off > 1.5):  # or it's a shirt in the colour of skin, because nobody is that bare
                clothes = clothes[off > 0.5]
        else:
            skin = held
        if not len(skin):
            skin = self._split(self.TYPICAL)
        around = cv2.dilate(cv2.compare(person, 100, cv2.CMP_GT), np.ones((25, 25), np.uint8))
        room = self._tones(frame, (around > 0) & (person < 30), 6)
        room = room[self._unlike(room, skin, self.SKIN) > 1]
        rest = np.minimum(self._unlike(self.colours, np.concatenate([hair, clothes]), self.REST),
                          self._unlike(self.colours, room, self.REST) + 2)
        skin = self._unlike(self.colours, skin, self.SKIN)
        # In other light, a hand can look like a white shirt, so its colours don't count anywhere else
        held = np.minimum(skin, self._unlike(self.colours, held, self.SKIN))
        self.tables = np.zeros((len(self.LIKELY), 1 << 16), np.uint8)
        for table, likely, one in zip(self.tables, self.LIKELY, (skin, skin, skin, skin, held)):
            unlike = (one - np.minimum(rest, self.STRANGE)) / 2 - likely
            table[:len(unlike)] = 255 / (1 + np.exp(np.clip(unlike, -30, 30)))
        self.has_hair = len(hair) > 0
        found = cv2.LUT(self._look_up(frame), self.tables[0])[person > 200]
        yes, no = (np.float32(frame[person > 200][which]) for which in (found > 200, found < 55))
        if not self.sure:
            self.tone = np.median(yes, axis=0) if len(yes) > 20 else np.float32(self.TYPICAL[1])
        # Which mix of blue, green and red shows the borders of skin best
        way = np.float32([0.114, 0.587, 0.299])
        if len(yes) > 20 and len(no) > 20:
            vary = np.cov(yes.T) + np.cov(no.T) + 60 * np.eye(3)
            way = np.float32(np.linalg.solve(vary, yes.mean(axis=0) - no.mean(axis=0)))
        low, high = np.minimum(way, 0).sum(), np.maximum(way, 0).sum()
        self.way = np.float32([[*way, -255 * low]]) / (high - low)

    def _look_up(self, frame):
        """Where each pixel's colour is in the tables."""
        return cv2.transform(cv2.LUT(frame, self.places), np.ones((1, 3), np.float32))

    def find(self, half, small, person, face, hands=()):
        """Where skin is in the picture of half the size, as x, y, width and height, and how much of each pixel there,
        from 0 to 1. The rest is for `small`, the one of a quarter of the size."""
        at = self._look_up(small)
        skin = cv2.LUT(at, self.tables[0])
        zones, soft = [], 5
        if face is not None:
            soft = 2 * max(1, round(0.12 * measure(face)[2])) + 1
            zones = [(self._ovals(np.zeros_like(skin), face, oval), table) for oval, table in
                     zip((self.ABOVE, self.FACE, self.NECK), self.tables[1:]) if self.has_hair or oval != self.ABOVE]
        if len(hands):
            zones.append((self._arms(np.zeros_like(skin), hands), self.tables[4]))
        for zone, table in zones:
            x, y, w, h = cv2.boundingRect(zone)
            part = np.s_[max(0, y - soft):y + h + soft, max(0, x - soft):x + w + soft]
            share = cv2.blur(zone[part], (soft, soft))
            skin[part] = cv2.add(cv2.multiply(cv2.LUT(at[part], table), share, scale=1 / 255),
                                 cv2.multiply(skin[part], cv2.bitwise_not(share), scale=1 / 255))
        skin = cv2.multiply(cv2.medianBlur(skin, 3), cv2.LUT(person, self.PERSON), scale=1 / 255)
        guide = cv2.transform(small, self.way)
        if self.last is not None:  # it's calmer where the picture hasn't changed
            still = cv2.LUT(cv2.blur(cv2.absdiff(guide, self.last[1]), (5, 5)), self.CALM)
            skin = cv2.blendLinear(self.last[0], skin, still, 1 - still)
        self.last = skin, guide
        x, y, w, h = cv2.boundingRect(cv2.compare(skin, 40, cv2.CMP_GT))
        if not w:
            return (0, 0, 0, 0), None
        x0, y0 = max(0, x - 2 * self.REACH), max(0, y - 2 * self.REACH)
        x1, y1 = (min(end, at + 2 * self.REACH) for end, at in zip(skin.shape[::-1], (x + w, y + h)))
        part, size = np.s_[y0:y1, x0:x1], (2 * self.REACH + 1,) * 2
        box, wide = (2 * x0, 2 * y0, 2 * (x1 - x0), 2 * (y1 - y0)), (2 * (x1 - x0), 2 * (y1 - y0))
        # A guided filter: around each spot, skin is `slope` times the picture plus `base`
        guide, skin = np.float32(guide[part]), cv2.multiply(skin[part], 1 / 255, dtype=cv2.CV_32F)
        light, much = cv2.blur(guide, size), cv2.blur(skin, size)
        slope = (cv2.blur(guide * skin, size) - light * much) / (
            cv2.blur(guide * guide, size) - light * light + self.STEEP ** 2)
        base = (cv2.blur(much - slope * light, size) - 0.10) / 0.70  # nothing's left where there's hardly any
        slope, base = cv2.resize(cv2.blur(slope, size) / 0.70, wide), cv2.resize(base, wide)
        sharp = cv2.transform(half[2 * y0:2 * y1, 2 * x0:2 * x1], self.way)
        share = cv2.add(cv2.multiply(slope, sharp, slope, dtype=cv2.CV_32F), base, base)
        return box, np.clip(share, 0, 1, out=share)


def clip(corners, at, inside):
    """The part of a shape that's on the `inside` of the line through `at`."""
    past, kept = (corners - at) @ inside, []
    for i in range(len(corners)):
        here, before = past[i], past[i - 1]
        if (here >= 0) != (before >= 0):
            kept.append(corners[i - 1] + before / (before - here) * (corners[i] - corners[i - 1]))
        if here >= 0:
            kept.append(corners[i])
    return np.float32(kept).reshape(-1, 2)


def eighths(points):
    """OpenCV can place corners this precisely, with a shift of 3."""
    return (points * 8).round().astype(np.int32)


class Smash(Vanishing):
    """You tear your shirt open: your eyes light up, your skin turns green, and the camera comes closer. You stay like
    that until you slam your fists down. Then cracks race from there to every edge of the glass, and it falls down in
    pieces, with nobody behind them. If you never do, you calm down again."""

    needs_face = wants_hands = waiting = True
    LUMA = np.float32([0.114, 0.587, 0.299])  # how much blue, green and red count for how bright a colour is
    # What your skin turns into: how bright a spot of it is, in times the usual, and the colour in BGR. Shadows are
    # cooler, and light on you nearly stays white
    GREEN = (0, 0.51, 1, 0.44), (0.45, 0.50, 1, 0.54), (1, 0.52, 1, 0.70), (1.5, 0.68, 1, 0.85), (2.3, 0.92, 1, 0.96)
    LIGHT_UP, SPREAD = 0.20, 1.10  # seconds until your eyes shine, and until all of your skin is green
    CLOSER = 0.12  # how much closer the camera comes meanwhile, so that you look bigger
    WAITS, CALMS = 20.0, 1.5  # seconds that you stay like that without a slam, and that it takes to turn back
    SOON = 2.2  # seconds until it goes on by itself if you only try the effect
    SCALE, MAP, ORIGIN = 56, (9, 7), (4.5, 2.5)  # of the map that says when, in times the distance between your eyes
    SOFT = 0.22  # how much of the time a spot takes to turn green
    CRACKS = 0.20  # seconds after the slam until the cracks are everywhere
    FALL = 1.0  # seconds from when it breaks until the last piece is out of the picture
    WEIGHT = 2600.0  # pixels a second that a falling piece gets faster, each second
    RINGS = 30, 80, 155, 270, 440, 700, 1700  # of cracks around the spot that you hit, in pixels...
    RAYS = 11, 11, 22, 22, 22, 44, 44  # ...and how many cracks go outwards from each of them
    GLINT = np.float32([238, 246, 236])

    def __init__(self, room, person, side, breaks=0.45, seed=None, rest=0.0, face=None):
        """The glass falls down `breaks` seconds after the slam."""
        super().__init__(room, person, side, np.inf, seed)
        self.breaks, self.rest, self.person = breaks, rest, person
        self.slammed, self.fury = None, 0.0  # when you did, and how far you've changed, from 0 to 1
        self.face = self.frozen = None
        self.aim(face)
        _, x0, x1, y0, y1 = self._extent(person)
        wide = float(np.clip((y1 - y0) / 6, 20, 200))  # where your face could be, if it's never found
        self.place = np.float32([(x0 + x1) / 2, y0 + 1.5 * wide]), np.eye(2, dtype=np.float32), wide
        size = np.float32([self.width, self.height])  # the camera comes closer to your eyes
        middle = size * (0.5, 0.35) if self.face is None else self.face[:2].mean(axis=0)
        self.middle = np.clip(middle, size * (0.3, 0.2), size * (0.7, 0.5))
        self.turns, (self.glow, self.lids) = None, self._draw_eyes()
        self.eyes, self.strange, self.awake = np.zeros((2, 2), np.float32), 0, 0.0
        self.canvas = np.zeros_like(room)  # new memory for each picture takes time
        self.shine = float(np.clip(0.35 + room[::8, ::8].mean() / 130, 0.45, 1))  # glass is duller in the dark
        self.edge = tuple(float(tone) for tone in self.shine * self.GLINT)
        self.skin, self.again = Skin(), 0.0
        # A bit in each picture, or it jerks
        self.work = [self._learn, self._grow_veins, self._crack, self._throw, self._draw_lines, self._bend]
        self.shards, self.rays, self.rings = [], [], []

    def go_on(self):
        """You've slammed your fists down."""
        self.waiting, self.slammed = False, self.clock
        self.seconds = self.clock + self.breaks + self.FALL

    def aim(self, face):
        """Follow your face. It has the pixels of the eyes, nose, mouth and ears, or is None."""
        if face is not None:
            face = np.float32(face)
            jump = self.face is None or np.linalg.norm(face[0] - self.face[0]) > np.linalg.norm(face[0] - face[1])
            self.face = face if jump else self.face + 0.6 * (face - self.face)

    def behind(self, hands):
        """Your hands turn green too, and they can be in other light than your face."""
        self.fingers = [hand[3] for hand in hands.values()]

    @property
    def calm(self):
        """You never slammed your fists down, and look like yourself again."""
        return self.waiting and self.clock > self.WAITS and self.fury == 0

    @property
    def finished(self):
        return self.calm or self.clock >= self.seconds + max(0.1, self.rest)

    def step(self, frame, person, dt):
        """The next picture. `person` is only needed until the glass falls down, and until then you can move."""
        self.clock += dt
        if self.clock >= self.seconds:
            return self.room.copy()
        if self.frozen is None:
            if self.waiting:
                change = dt / self.SPREAD if self.clock < self.WAITS else -dt / self.CALMS
            else:
                change = dt / self.breaks  # if you slammed right away, the rest of you hurries
            self.fury = float(np.clip(self.fury + change, 0, 1))
            if self.calm:
                return frame.copy()
            self.person = self.person if person is None else person
            quarter = self.width // 4, self.height // 4
            self.half = cv2.resize(frame, (self.width // 2, self.height // 2), interpolation=cv2.INTER_AREA)
            self.small = cv2.resize(self.half, quarter, interpolation=cv2.INTER_AREA)
            self.outline = cv2.convertScaleAbs(cv2.resize(self.person, quarter), alpha=255)
            more = self.face is not None and not self.skin.sure or len(self.fingers) > self.skin.hands
            if not self.work and more and self.clock > self.again:
                self._learn()
            for _ in range(len(self.work) if self.slammed is not None else 1 if dt < 0.05 else 2):
                if self.work:  # there's more time if the webcam is slow
                    self.work.pop(0)()
            picture = self._shake(self._turn_green(frame))
            if self.slammed is None:
                return picture
            late = self.clock - self.slammed
            picture = self._draw_cracks(picture, late)
            if late < self.breaks:
                return picture
            self.frozen, self.needs_person, self.needs_face = picture, False, False
        return self._fall(self.clock - self.slammed - self.breaks)

    # -- until it breaks

    def _small_places(self):
        """Your face and hands in a picture of a quarter of the size."""
        return None if self.face is None else self.face / 4, [np.float32(flat) / 4 for flat in self.fingers]

    def _learn(self):
        """What your skin looks like, and which colours it turns into."""
        self.again = self.clock + 0.2
        self.skin.learn(self.small, self.outline, *self._small_places())
        tone = np.maximum(10, self.skin.tone)
        light = float(tone @ self.LUMA)
        blue, green, red = np.eye(3, dtype=np.float32) / tone
        grey, redder, bluer = self.LUMA / light, red - green, blue - green
        # This gives 100 for the usual colour of your skin. Lips and knuckles get darker instead of redder, and blue
        # light on you stays a bit blue
        self.mix = 100 * np.float32([grey - 0.20 * redder + 0.35 * bluer, grey - 0.20 * redder, grey - 0.05 * redder])
        at, stops = np.arange(256) / 100, np.float32(self.GREEN).T
        tones = np.stack([np.interp(at, stops[0], stop) for stop in stops[1:]], -1)
        tones **= 1 + 0.45 * np.clip((115 - light) / 65, 0, 1)  # dark colours need more green, or they look grey
        bright = np.where(at < 1, at ** 1.2, 1 + 1.2 * (at - 1)) * (36 * (1 - np.exp(-light / 40)) + 0.45 * light)
        self.green = np.clip(tones / (tones @ self.LUMA)[:, None] * bright[:, None], 0, 255).astype(np.uint8)[None]

    def _grow_veins(self):
        """When each spot of your skin turns green, as a map of your face that moves with it. It starts on your hands
        and in the veins of your neck, spreads from them, and your forehead is last."""
        rng, scale, (wide, tall) = self.rng, self.SCALE, self.MAP
        lines = np.full((tall * scale, wide * scale), 255, np.uint8)
        veins = [(np.float32([x, 3.0]), 0.35 * x - np.pi / 2, 4.6, 3) for x in np.linspace(-0.9, 0.9, 7)]
        while veins:
            start, way, far, thick = veins.pop()
            many = max(2, int(far / 0.12))
            ways = way + np.convolve(rng.normal(0, 0.9, many + 4), np.ones(5) / 5, "valid")
            line = start + 0.12 * np.cumsum(np.stack([np.cos(ways), np.sin(ways)], 1), axis=0)
            cv2.polylines(lines, [eighths(scale * (line + self.ORIGIN))], False, 0, thick, cv2.LINE_8, 3)
            for i in rng.integers(1, many, (0, 0, 4, 8)[thick]):
                aside = rng.choice((-1, 1)) * rng.uniform(0.5, 0.9)
                veins.append((line[i], ways[i] + aside, far * rng.uniform(0.25, 0.5), thick - 1))
        away = np.sqrt(np.minimum(1, cv2.distanceTransform(lines, cv2.DIST_L2, 3) / (0.30 * scale)))
        x = np.abs(np.arange(wide * scale, dtype=np.float32) / scale - self.ORIGIN[0])
        y = np.arange(tall * scale, dtype=np.float32)[:, None] / scale - self.ORIGIN[1]
        beside = smoothstep((x - 1.3) / 0.5)  # that isn't your face any more
        cloud = cv2.resize(ripples(rng, 64, 64, 6, 6), lines.shape[::-1], interpolation=cv2.INTER_CUBIC)
        turns = 0.50 * np.clip((2.6 - y) / 3.6, 0, 1) + 0.35 * away + 0.15 * cloud
        self.turns = np.clip(255 * (turns + (0.4 * cloud - turns) * beside), 0, 255).astype(np.uint8)

    def _draw_eyes(self):
        """The light of both eyes, and what's not skin around them. There are 64 pixels between them."""
        x, y = np.float32(np.meshgrid(np.arange(-77, 78), np.arange(-39, 40))) / 64
        x = np.abs(x) - 0.5
        far = np.hypot(x, y)
        iris = np.exp(-(np.hypot(x, 1.1 * y) / 0.085) ** 4) * smoothstep((y + 0.10) / 0.05)  # under your upper lid
        bloom = 0.38 * np.exp(-(far / 0.15) ** 2) + 0.17 * np.exp(-(far / 0.40) ** 2)
        bloom *= smoothstep((0.6 - far) / 0.25)
        glow = iris[..., None] * np.float32([55, 165, 60]) + bloom[..., None] * np.float32([40, 225, 60])
        lids = smoothstep((1 - np.hypot(x / 0.19, y / 0.075)) / 0.35)
        return np.clip(glow, 0, 255).astype(np.uint8), lids

    def _look_for_eyes(self, frame):
        """Where your eyes are now, counted from the points of your face. If that isn't sure, or if you close them,
        they go out."""
        sure = 0.0
        if self.face is not None:
            spots, sure = irises(frame, self.face)
            moved = (spots - self.face[:2]) / measure(self.face)[2] - self.eyes
            strange = self.awake > 0.1 and np.linalg.norm(moved, axis=1).max() > 0.09
            self.strange = self.strange + 1 if strange and sure > 0.5 else 0
            if sure <= 0.5 or strange and self.strange < 4:  # they don't jump, so it's probably something else
                sure = 0.0
            else:
                self.eyes += moved * (0.5 if self.awake > 0.1 and not strange else 1)
        self.awake += (0.4 if sure > self.awake else 0.3) * (sure - self.awake)
        self.shows = self.awake * float(smoothstep(self.fury * self.SPREAD / self.LIGHT_UP))

    def _place_eyes(self):
        """The light of your eyes and what's not skin there, and the left and top edge of both in the picture."""
        right, left = self.face[:2] + self.eyes * measure(self.face)[2]
        across = (left - right) / 64
        move = np.float32([[across[0], -across[1], 0], [across[1], across[0], 0]])
        move[:, 2] = (right + left) / 2 - move[:, :2] @ (77, 39)
        ends = np.float32([(0, 0, 1), (154, 0, 1), (0, 78, 1), (154, 78, 1)]) @ move.T
        x0, y0 = np.maximum(0, np.floor(ends.min(axis=0))).astype(int)
        x1, y1 = np.minimum((self.width, self.height), np.ceil(ends.max(axis=0))).astype(int)
        if x1 - x0 < 1 or y1 - y0 < 1:
            return None
        move[:, 2] -= x0, y0
        size = int(x1 - x0), int(y1 - y0)
        return int(x0), int(y0), cv2.warpAffine(self.glow, move, size), cv2.warpAffine(self.lids, move, size)

    def _turn_green(self, frame):
        """Your skin and the light in your eyes."""
        self._look_for_eyes(frame)
        there = self._place_eyes() if self.shows > 0.02 else None
        picture = self.canvas
        np.copyto(picture, frame)
        if self.turns is not None:
            (x, y, w, h), share = self.skin.find(self.half, self.small, self.outline, *self._small_places())
            if w:  # what changes is added to the picture, so it stays as sharp as it is
                before = self.half[y:y + h, x:x + w]
                share = self._spread(share, x, y, w, h)
                if there:  # your eyes aren't skin
                    left, top, lids = there[0] // 2 - x, there[1] // 2 - y, there[3][::2, ::2]
                    part = share[max(0, top):max(0, top + len(lids)), max(0, left):max(0, left + lids.shape[1])]
                    part *= 1 - self.awake * lids[max(0, -top):, max(0, -left):][:part.shape[0], :part.shape[1]]
                green = cv2.addWeighted(cv2.transform(before, self.mix), 1, self._shape(x, y, w, h), 1, -128)
                green = cv2.blendLinear(cv2.LUT(green, self.green), before, share, cv2.subtract(1.0, share))
                more = cv2.resize(cv2.subtract(green, before, dtype=cv2.CV_16S), (2 * w, 2 * h))
                part = picture[2 * y:2 * (y + h), 2 * x:2 * (x + w)]
                cv2.add(part, more, part, dtype=cv2.CV_8U)
        if there:
            x, y, glow, lids = there
            part = picture[y:y + len(lids), x:x + lids.shape[1]]
            cv2.add(part, cv2.convertScaleAbs(glow, alpha=self.shows), part)
        return picture

    def _spread(self, share, x, y, w, h):
        """How green each pixel of this box in the picture of half the size is by now, if this much of it is skin."""
        if self.fury == 1:
            return share
        middle, axes, wide = self.place if self.face is None else measure(self.face)
        turn = axes.T * wide / (2 * self.SCALE)
        move = np.column_stack([turn, middle / 2 - (x, y) - turn @ self.ORIGIN * self.SCALE]).astype(np.float32)
        when = cv2.warpAffine(self.turns, move, (w, h), borderMode=cv2.BORDER_REPLICATE)
        shown = smoothstep((self.fury - self.LEVELS * (1 - self.SOFT)) / self.SOFT).astype(np.float32)
        return cv2.multiply(share, cv2.LUT(when, shown))

    def _shape(self, x, y, w, h):
        """Lights and shadows on you, compared with what's around them, so that they get stronger. 128 is neither."""
        box = np.s_[y // 2:(y + h) // 2, x // 2:(x + w) // 2]
        wide = (self.place if self.face is None else measure(self.face))[2]
        size = (2 * max(1, round(0.05 * wide)) + 1,) * 2
        skin = cv2.multiply(self.skin.last[0][box], 1 / 255, dtype=cv2.CV_32F)
        grey = cv2.transform(self.small[box], self.mix[1:2]).astype(np.float32)
        around = cv2.blur(grey * skin, size) / (cv2.blur(skin, size) + 0.05)
        shape = np.clip(128 + 1.1 * (grey - around) * skin, 0, 255).astype(np.uint8)
        return cv2.resize(cv2.merge([shape] * 3), (w, h))

    def _shake(self, picture):
        """The camera trembles while you roar, and comes closer. The slam makes it jump."""
        now, size, jump = self.clock, 1 + self.CLOSER * float(smoothstep(self.fury)), 0.0
        tremble = 5 * float(smoothstep(now / 0.1) * smoothstep((2.2 - now) / 0.9))
        if self.slammed is not None:
            late = now - self.slammed
            jolt, tremble = np.exp(-late / 0.10), 3
            size, jump = size + 0.03 * jolt, 26 * jolt * np.cos(late * 55)
        dx, dy = self.rng.uniform(-tremble, tremble, 2)
        x, y = self.middle
        move = np.float32([[size, 0, x * (1 - size) + dx], [0, size, y * (1 - size) + dy + jump]])
        return cv2.warpAffine(picture, move, (self.width, self.height), borderMode=cv2.BORDER_REPLICATE)

    def _draw_cracks(self, picture, late):
        """They run from the spot that you hit to every edge. Each piece bends the light once they've gone around it."""
        run = 1 - (1 - min(1.0, late / self.CRACKS)) ** 1.5
        bent = cv2.remap(picture, *self.maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        bent = cv2.multiply(bent, self.shades, scale=1 / 255)
        if run == 1:
            return cv2.add(cv2.multiply(bent, self.dark, scale=1 / 255), self.light)
        around = np.zeros(256, np.uint8)
        around[1:len(self.shards) + 1] = 255 * (self.starts < run)
        cv2.copyTo(bent, cv2.LUT(self.which, around), picture)
        shown = 255 * np.clip((1.08 * run - self.LEVELS) / 0.08, 0, 1)
        shown = cv2.merge([cv2.LUT(self.reached, shown.astype(np.uint8))] * 3)
        dark = cv2.bitwise_not(cv2.multiply(cv2.bitwise_not(self.dark), shown, scale=1 / 255))
        return cv2.add(cv2.multiply(picture, dark, scale=1 / 255), cv2.multiply(self.light, shown, scale=1 / 255))

    # -- the glass

    def _crack(self):
        """Where the glass breaks: rays from the spot that you hit, more of them further out, and rings around it."""
        rng, size, full = self.rng, np.float32([self.width, self.height]), 2 * np.pi
        self.spot = np.float32([self.middle[0], 0.6 * self.height] + rng.normal(0, 25, 2))
        ways = full / self.RAYS[0] * (np.arange(self.RAYS[0]) + rng.uniform(-0.27, 0.27, self.RAYS[0]))
        nodes = []
        for far, many in zip(self.RINGS, self.RAYS):
            if many > len(ways):
                between = (ways + np.append(ways[1:], ways[0] + full)) / 2
                ways = np.stack([ways, between], 1).ravel()
            ways = ways + rng.normal(0, 0.5 / many, many)  # no ray is quite straight
            away = far * rng.uniform(0.84, 1.16, many)
            nodes.append(np.float32(self.spot + away[:, None] * np.stack([np.cos(ways), np.sin(ways)], 1)))
        corner, across, down = np.float32([(0, 0), (1, 0), (0, 1)])
        for ring, (inner, outer) in enumerate(zip(nodes, nodes[1:])):
            more = len(outer) // len(inner)
            for ray, start in enumerate(inner):
                after = inner[(ray + 1) % len(inner)]
                beyond = outer[np.arange(more * ray, more * ray + more + 1) % len(outer)]
                self.rays.append((ring, np.float32([start, beyond[0]])))
                self.rings.append(np.float32([start, after]))
                if ring < 4 and rng.random() < 0.5:  # it branches
                    turn, along = rng.choice((-1, 1)) * rng.uniform(0.35, 0.8), beyond[0] - start
                    turn = np.float32([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
                    start = start + rng.uniform(0.2, 0.7) * along
                    self.rays.append((ring, np.float32([start, start + rng.uniform(0.3, 0.6) * along @ turn])))
                shard = np.concatenate([inner[[ray]], beyond, [after]])
                for at, inside in ((corner, across), (corner, down), (size, -across), (size, -down)):
                    shard = clip(shard, at, inside)
                if len(shard) > 2 and cv2.contourArea(shard) > 90:
                    self.shards.append(shard)

    def _draw_lines(self):
        """All the cracks: how dark and how bright they are, and when they get to each spot, from 0 to 255."""
        dark, light, later = np.zeros((3, self.height, self.width), np.uint8)
        thin, thick = ([eighths(ends) for ring, ends in self.rays if (ring < 4) == near] for near in (False, True))
        rings = [eighths(ends) for ends in self.rings]
        for lines, wide, tone in ((rings + thin, 1, 180), (thick, 2, 235)):
            cv2.polylines(dark, [line + 14 for line in lines], False, 150, wide + 2, cv2.LINE_AA, 3)
            cv2.polylines(light, lines, False, tone * self.shine, wide, cv2.LINE_AA, 3)
        for way in self.rng.uniform(0, 2 * np.pi, 46):  # it's crushed where you hit it
            ends = self.spot + self.rng.uniform(0, self.RINGS[0], (2, 1)) * np.float32([[np.cos(way), np.sin(way)]])
            cv2.polylines(light, [eighths(ends)], False, 215 * self.shine, 2, cv2.LINE_AA, 3)
        self.dark, self.light = cv2.merge([cv2.bitwise_not(dark)] * 3), cv2.merge([light] * 3)
        cv2.polylines(later, rings, False, 24, 5, cv2.LINE_8, 3)  # the rings follow the rays
        x, y = np.meshgrid(np.arange(1, self.width, 4) - self.spot[0], np.arange(1, self.height, 4) - self.spot[1])
        way, waves = np.arctan2(y, x), self.rng.uniform(0, 2 * np.pi, 3)
        uneven = 1 + sum(high * np.sin(n * way + wave) for n, high, wave in zip((3, 7, 13), (0.10, 0.08, 0.06), waves))
        far = np.hypot(x, y) * uneven
        self.reached = cv2.add(cv2.resize((225 / far.max() * far).astype(np.uint8), (self.width, self.height)), later)

    def _bend(self):
        """How each piece bends the light and how dark it is, and when the cracks have gone around it."""
        bends = np.zeros((256, 3), np.float32)
        bends[1:len(self.shards) + 1] = self.rng.uniform(-1, 1, (len(self.shards), 3)) * (7, 7, 1)
        across = cv2.LUT(self.which, bends[:, 0]) + np.arange(self.width, dtype=np.float32)
        down = cv2.LUT(self.which, bends[:, 1]) + np.arange(self.height, dtype=np.float32)[:, None]
        self.maps = cv2.convertMaps(across, down, cv2.CV_16SC2)
        self.shades = cv2.merge([cv2.LUT(self.which, (237 + 18 * bends[:, 2]).astype(np.uint8))] * 3)
        edge = np.int32([self.width - 1, self.height - 1])
        self.starts = np.array([self.reached[tuple(np.clip(shard.astype(int), 0, edge).T[::-1])].max() / 255
                                for shard in self.shards])

    def _throw(self):
        """Where each piece goes when the glass breaks."""
        many, rng = len(self.shards), self.rng
        self.at = np.float32([shard.mean(axis=0) for shard in self.shards])
        self.corners = [shard - at for shard, at in zip(self.shards, self.at)]
        self.size = np.float32([np.linalg.norm(corners, axis=1).max() for corners in self.corners])
        off = self.at - self.spot
        far = np.linalg.norm(off, axis=1)
        hard = 620 * np.exp(-far / 330) + 60
        self.speed = off / (far[:, None] + 1) * hard[:, None] * rng.uniform(0.6, 1.3, (many, 1))
        self.speed[:, 1] -= rng.uniform(20, 150, many)
        self.nearer = rng.uniform(0.0, 0.9, many) * (0.5 + np.exp(-far / 300))  # how quickly it comes at you
        down = np.maximum(0, self.height + self.size * (1 + self.nearer) - self.at[:, 1])
        takes = (-self.speed[:, 1] + np.sqrt(self.speed[:, 1] ** 2 + 2 * self.WEIGHT * down)) / self.WEIGHT
        waits = 0.13 * far / 700 + rng.uniform(0, 0.09, many)
        self.waits = np.clip(waits, 0, np.maximum(0, self.FALL - 0.02 - takes))
        self.tips = rng.uniform(0, 2 * np.pi, many)  # the axis that it turns over
        self.turning = rng.normal(0, 3.2, many) * np.clip(130 / self.size, 0.4, 1.6), rng.normal(0, 1.5, many)
        self.glints = rng.uniform(-1, 1, many)
        self.order = np.argsort(self.nearer)
        self.which = np.zeros((self.height, self.width), np.uint8)  # the number of the piece at each pixel, from 1
        for number, shard in enumerate(self.shards, 1):
            cv2.fillConvexPoly(self.which, eighths(shard), number, cv2.LINE_8, 3)
        way, fast = rng.uniform(0, 2 * np.pi, 150), rng.uniform(80, 900, 150)
        self.grains = [*np.repeat(self.spot[:, None], 150, axis=1), fast * np.cos(way), fast * np.sin(way) - 160,
                       rng.uniform(2.5, 8, 150), rng.uniform(0, 2 * np.pi, 150), rng.normal(0, 9, 150),
                       rng.uniform(0.5, 1, 150)]

    def _fall(self, late):
        """The room, and in front of it the pieces of the last picture."""
        picture = cv2.convertScaleAbs(self.room, alpha=0.62 + 0.38 * float(smoothstep(late / 0.45)))
        waiting = self.waits > late
        still = np.zeros(256, np.uint8)
        still[1:len(waiting) + 1] = 255 * waiting
        cv2.copyTo(self.frozen, cv2.LUT(self.which, still), picture)
        since = late - self.waits
        size, spin, over = 1 + self.nearer * since, self.turning[1] * since, self.turning[0] * since
        at = self.at + self.speed * since[:, None]
        at[:, 1] += 0.5 * self.WEIGHT * since ** 2
        glint = np.maximum(0, np.cos(2 * over + self.glints)) ** 10 * np.minimum(self.shine, since / 0.1)
        for i in self.order:
            if waiting[i]:
                cv2.polylines(picture, [eighths(self.shards[i])], True, self.edge, 1, cv2.LINE_AA, 3)
            elif at[i, 1] - self.size[i] * size[i] < self.height:
                self._draw_shard(picture, i, at[i], np.cos(over[i]), spin[i], size[i], glint[i])
        self._draw_grains(picture, late)
        flash = 70 * self.shine * (1 - late / 0.07)
        return cv2.convertScaleAbs(picture, beta=flash) if flash > 0 else picture

    def _draw_shard(self, picture, i, at, over, spin, size, glint):
        """A flat piece that turns over, so it looks narrower. Its back is darker."""
        c, s, thin = np.cos(self.tips[i]), np.sin(self.tips[i]), over if abs(over) > 0.04 else 0.04
        turn = np.float32([[np.cos(spin), -np.sin(spin)], [np.sin(spin), np.cos(spin)]])
        shape = size * turn @ (np.eye(2, dtype=np.float32) + (thin - 1) * np.float32([[c * c, c * s], [c * s, s * s]]))
        corners = self.corners[i] @ shape.T + at
        low = np.maximum(0, np.floor(corners.min(axis=0)) - 1).astype(int)
        high = np.minimum((self.width, self.height), np.ceil(corners.max(axis=0)) + 2).astype(int)
        if np.any(high - low < 2):
            return
        move = np.column_stack([shape, at - shape @ self.at[i] - low]).astype(np.float32)
        wide, tall = (int(n) for n in high - low)
        tile = cv2.warpAffine(self.frozen, move, (wide, tall), borderMode=cv2.BORDER_REPLICATE)
        light = (0.80 + 0.25 * abs(over)) * (1 if over > 0 else 0.6)
        tile = cv2.convertScaleAbs(tile, alpha=float(light), beta=float(80 * glint))
        mask = np.zeros((tall, wide), np.uint8)
        cv2.fillConvexPoly(mask, eighths(corners - low), 255, cv2.LINE_8, 3)
        cv2.copyTo(tile, mask, picture[low[1]:high[1], low[0]:high[0]])
        cv2.polylines(picture, [eighths(corners)], True, self.edge, 2 if size > 1.25 else 1, cv2.LINE_AA, 3)

    def _draw_grains(self, picture, late):
        """The splinters from where you hit it."""
        x, y, vx, vy, size, turned, turning, tone = self.grains
        x, y, turned = x + vx * late, y + vy * late + 0.5 * self.WEIGHT * late ** 2, turned + turning * late
        for i in np.nonzero((x > -9) & (x < self.width + 9) & (y > -9) & (y < self.height + 9))[0]:
            way = turned[i] + np.float32([0, 2.2, 4.0])
            corners = np.stack([x[i] + size[i] * np.cos(way), y[i] + size[i] * np.sin(way) * np.cos(3 * way[0])], 1)
            cv2.fillConvexPoly(picture, eighths(corners), tuple(float(c * tone[i]) for c in self.edge), cv2.LINE_AA, 3)


class Shockwave(Vanishing):
    """Rings of violet light fall into the spot where your arms cross, faster and faster, and light you up. Then it
    all bursts out in a shock wave that carries you off as light, and behind it the room is empty."""

    PULSES = 0.09, 0.39, 0.59, 0.77, 0.91  # when a ring arrives, in shares of the time until it bursts
    FALL = 0.42  # seconds that each of them takes
    HOLD = 0.10  # seconds before the burst that you stand still, to get everything ready
    SWEEP = 0.55  # seconds after it until the wave has left the picture...
    ENDS = 0.95  # ...and until all of it is over
    TRAIL = 90.0  # pixels behind the wave where you can still be seen, as light
    SPARKS = 420
    LIGHT = np.float32([235, 80, 158])  # its colour, in BGR...
    GLOW = shades((0, 0, 0, 0, 0), (0.30, 118, 22, 62, 0), (0.60, 250, 92, 172, 0), (0.80, 255, 178, 224, 0),
                  (1, 255, 250, 255, 0))[:, None, :3].astype(np.uint8)  # ...and from dark to bright
    GLOW = GLOW[np.round(255 * (1 - np.exp(-6 * Vanishing.LEVELS ** 2))).astype(int)]

    def __init__(self, room, person, side, bursts=1.4, seed=None, rest=0.0, heart=None):
        """It bursts at `bursts` seconds. `heart` has the pixels where your arms cross, if that's known."""
        super().__init__(room, person, side, bursts + self.ENDS, seed)
        self.bursts, self.rest, self.person, self.frozen = bursts, rest, person, None
        _, x0, x1, y0, y1 = self._extent(person)
        heart = ((x0 + x1) / 2, y0 + 0.62 * (y1 - y0)) if heart is None else heart
        size = np.float32([self.width, self.height])
        self.heart = np.float32(np.clip(heart, size * (0.1, 0.2), size * (0.9, 0.95)))
        streaks = ripples(self.rng, 128, 1024, 40, 11)
        self.streaks = np.concatenate([streaks, streaks]).ravel()  # by the distance, and then the direction
        uneven = ripples(self.rng, 1, 1024, 1, 60) - 0.5, ripples(self.rng, 1, 1024, 1, 9) - 0.5
        self.uneven = 1 + 0.07 * uneven[0][0] + 0.02 * uneven[1][0]  # so that no ring is quite round
        self.half, self.quarter = self._around(2), self._around(4)
        self.away = np.arange(self.half.spots.max() + 1, dtype=np.float32)  # every distance from the heart, in pixels
        self.reach = 1.06 * float(self.away[-1])
        self.work = [self._cut, self._scatter]  # for just before it bursts

    def _around(self, scale):
        """For each spot of a picture that's this much smaller: its pixels in the big one, the direction from the
        heart, how far it's away from there, and where it is in the streaks."""
        x, y = np.meshgrid(*(np.arange(scale / 2, length, scale, dtype=np.float32)
                             for length in (self.width, self.height)))
        right, down = x - self.heart[0], y - self.heart[1]
        far = cv2.magnitude(right, down) + 1e-3
        turn = (np.arctan2(down, right) * (1024 / (2 * np.pi))).astype(np.int32) & 1023
        spots = (far * self.uneven[turn]).astype(np.int32)
        return SimpleNamespace(x=x, y=y, right=right / far, down=down / far, spots=spots,
                               streaks=(spots // 9 & 127) * 1024 + turn)

    @property
    def finished(self):
        return self.clock >= self.seconds + max(0.1, self.rest)

    def step(self, frame, person, dt):
        """The next picture. `person` is only needed until just before it bursts, and until then you can move."""
        self.clock += dt
        if self.clock >= self.seconds:
            return self.room.copy()
        if self.frozen is None:
            self.person = self.person if person is None else person
            if self.clock >= self.bursts - self.HOLD:
                self.frozen, self.needs_person = frame.copy(), False
        elif self.work:
            self.work.pop(0)()  # one at a time, so that no picture takes long
        if self.clock < self.bursts:
            return self._gather(frame if self.frozen is None else self.frozen)
        while self.work:
            self.work.pop(0)()
        return self._sweep(self.clock - self.bursts, dt)

    def _streaks(self, size, along):
        """Streaks that run towards the heart, or away from it, from 0 to 1."""
        return self.streaks[size.streaks + (int(along) & 127) * 1024]

    def _shine(self, bright):
        """The colour of this much light."""
        return cv2.applyColorMap(cv2.convertScaleAbs(cv2.sqrt(cv2.max(bright, 0)), alpha=127.5), self.GLOW)

    # -- until it bursts

    def _gather(self, frame):
        now, full, spots, away = self.clock, (self.width, self.height), self.quarter.spots, self.away
        strong = float(smoothstep(1.15 * now / self.bursts))
        gone = float(np.clip(1 - (self.bursts - now) / 0.07, 0, 1))  # just before the end, it shrinks to a point
        beat = 0.0  # it flares up whenever a ring arrives
        steady = np.zeros_like(away)
        for arrives in self.PULSES:
            fallen = 1 + (now - arrives * self.bursts) / self.FALL
            if 0 < fallen < 1:
                radius, thick = 780 * (1 - fallen) ** 1.25, 6 + 18 * (1 - fallen)
                steady += (0.2 + 1.3 * fallen) * np.exp(-((away - radius) / thick) ** 2)
            elif fallen >= 1:
                beat = max(beat, float(np.exp((1 - fallen) * self.FALL / 0.10)))
        core = (0.25 + 0.75 * strong) * (0.7 + 0.5 * beat)
        size = (8 + 22 * strong + 14 * beat) * (1 - 0.6 * gone)
        steady += 2.2 * core * np.exp(-(away / size) ** 2) + 0.75 * core * (1 - gone) * np.exp(-away / (3.6 * size))
        beams = 0.9 * strong * (1 - gone) * np.exp(-((away - 230) / 210) ** 2)
        streaks = self._streaks(self.quarter, 34 * now + 26 * now * now)
        bright = steady[spots] + beams[spots] * np.clip(2.6 * streaks - 1.5, 0, 1)

        you = cv2.resize(self.person, spots.shape[::-1], interpolation=cv2.INTER_AREA)
        soft = cv2.GaussianBlur(you, (0, 0), 3.5)
        rim = (1 - gone) * strong * (0.5 + 0.5 * beat) * np.exp(-away / 420)
        bright += 4 * soft * (1 - soft) * (0.35 + 0.9 * streaks) * rim[spots]
        light = (1 - gone) * strong * (0.5 + 0.4 * beat) * np.exp(-(away / (150 + 130 * strong)) ** 1.3)
        light = you * light[spots]
        light = cv2.resize(cv2.merge([cv2.convertScaleAbs(light, alpha=float(tone)) for tone in self.LIGHT]), full)
        picture = cv2.convertScaleAbs(frame, alpha=1 - 0.40 * strong - 0.25 * gone)
        cv2.add(picture, cv2.multiply(frame, light, scale=1 / 105), picture)
        cv2.add(picture, cv2.resize(self._shine(bright), full), picture)
        dx, dy = self.rng.uniform(-1, 1, 2) * (0.4 + 5.5 * (now / self.bursts) ** 3)
        zoom, (x, y) = 1.014 + 0.02 * gone, self.heart
        move = np.float32([[zoom, 0, x * (1 - zoom) + dx], [0, zoom, y * (1 - zoom) + dy]])
        return cv2.warpAffine(picture, move, full, borderMode=cv2.BORDER_REPLICATE)

    def _cut(self):
        """You as light, half as large."""
        self._cut_out(self.frozen, self.person)
        self.you, self.ends = None, 0.0  # and how far you reach from the heart
        if self.still is not None:
            (you, solid), (x, y, w, h) = self.still, self.box
            whole = np.zeros((self.height, self.width, 4), np.uint8)
            whole[y:y + h, x:x + w] = cv2.merge([*cv2.split(you), cv2.convertScaleAbs(solid, alpha=255)])
            whole = cv2.resize(whole, (self.width // 2, self.height // 2), interpolation=cv2.INTER_AREA)
            self.solid = whole[..., 3]
            grey = cv2.cvtColor(whole, cv2.COLOR_BGRA2GRAY) * np.float32(0.9) + self.solid * np.float32(0.22)
            violet = cv2.merge([cv2.convertScaleAbs(grey, alpha=float(tone) / 250) for tone in self.LIGHT])
            glow = cv2.addWeighted(cv2.cvtColor(whole, cv2.COLOR_BGRA2BGR), 0.3, violet, 1, 0)
            self.you = cv2.GaussianBlur(glow, (0, 0), 5)  # so that no torn face can be made out
            self.ends = float(self.half.spots[self.solid > 40].max(initial=0))

    def _scatter(self):
        """The sparks that fly off you when the wave reaches them: when, and then what `_add_sparks` needs."""
        self.unlit = np.zeros((0, 10), np.float32)
        ys, xs = np.nonzero(self.solid[::3, ::3] > 128) if self.you is not None else ((), ())
        if not len(xs):
            return
        pick = self.rng.integers(0, len(xs), self.SPARKS)
        at = 3 * ys[pick], 3 * xs[pick]

        def between(low, high):
            return self.rng.uniform(low, high, self.SPARKS)
        when = self.SWEEP * (self.half.spots[at] / self.reach) ** (1 / 0.72)
        speed, aside, right, down = between(300, 1150), between(-90, 90), self.half.right[at], self.half.down[at]
        tones = np.clip(0.5 * self.you[at] + 0.5 * self.LIGHT + between(0, 90)[:, None], 0, 255)
        self.unlit = np.column_stack([
            when, self.half.x[at] + between(-3, 3), self.half.y[at] + between(-3, 3), right * speed - down * aside,
            down * speed + right * aside, between(0.3, 0.85), tones, between(0.5, 1.3)]).astype(np.float32)

    # -- and then

    def _sweep(self, late, dt):
        half, full, part = self.half, (self.width, self.height), late / self.SWEEP
        front = self.reach * min(1.3, part) ** 0.72  # it slows down a little
        away, past = self.away, front - self.away  # how far the wave is past each distance
        fade = 1 - float(smoothstep((late - 0.45 * self.SWEEP) / (self.ENDS - 0.45 * self.SWEEP)))
        streaks = self._streaks(half, -95 * late)

        picture = self.room
        if part < 1:
            shake = 13 * float(np.exp(-late / 0.13))
            bend = 30 * (1 - 0.4 * part) * np.exp(-((past - 8) / 46) ** 2) + away * shake / 420  # as glass would
            empty = np.where(past > bend[np.abs(past).argmin()], 255, 0).astype(np.uint8)[half.spots]
            picture = cv2.copyTo(cv2.addWeighted(self.behind, 1 - part, self.room, part, 0),
                                 cv2.resize(empty, full, interpolation=cv2.INTER_NEAREST), self.frozen.copy())
            near, (dx, dy) = self.quarter, self.rng.uniform(-shake, shake, 2) - 0.5
            bend = bend[near.spots]
            picture = cv2.remap(picture, cv2.resize(near.x - near.right * bend + float(dx), full),
                                cv2.resize(near.y - near.down * bend + float(dy), full), cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        picture = cv2.convertScaleAbs(picture, alpha=1 - 0.4 * fade)

        lit = min(1.0, 3.2 * fade)
        glow = lit * (0.35 + 0.65 * fade) * (past > 0) * np.exp(-np.maximum(past, 0) / (52 + 140 * late))
        steady = 2.3 * lit * (0.35 + 0.65 * fade) * np.exp(-((past - 2) / (6 + 10 * late)) ** 2) + 0.12 * glow
        steady += 0.34 * lit * fade * np.exp(-((past - 92 - 240 * late) / 12) ** 2)
        steady += 2.2 * float(np.exp(-late / 0.045)) * np.exp(-away / 480)
        beams = 0.75 * glow + 0.17 * lit * fade * float(1 - np.exp(-late / 0.08)) * np.minimum(1, away / 90)
        light = self._shine(steady[half.spots] + beams[half.spots] * streaks)
        if self.you is not None and front - self.TRAIL < self.ends:
            # The wave sweeps you up: what it has passed is squeezed together right behind it
            push = 1.5 * np.clip(past, 0, self.TRAIL)[half.spots]
            taken = cv2.remap(self.you, (half.x - half.right * push - 1) / 2, (half.y - half.down * push - 1) / 2,
                              cv2.INTER_LINEAR)
            left = np.where(past > 0, np.clip(1 - past / self.TRAIL, 0, 1), 0)[half.spots]
            left = np.clip(1.9 * left - 1.1 * streaks, 0, 1)
            cv2.add(light, cv2.multiply(taken, cv2.merge([left] * 3), dtype=cv2.CV_8U), light)
        cv2.add(picture, cv2.resize(light, full), picture)

        now = self.unlit[:, 0] <= late
        if now.any():
            _, x, y, vx, vy, life, *tones, bright = self.unlit[now].T
            self._add_sparks(x, y, vx, vy, life, np.stack(tones, 1), bright)
            self.unlit = self.unlit[~now]
        self._move_sparks(dt, 500)
        self.sparks[:, 2:4] *= 0.08 ** dt
        self._glow(picture, np.zeros((self.height // 4, self.width // 4, 3), np.float32))
        return picture


class Shield:
    """A round metal shield: a red, a silver and another red ring around a steel middle with a blue star."""

    RED, SILVER, BLUE, STEEL = (42, 32, 178), (206, 208, 204), (146, 66, 24), (172, 174, 170)
    RINGS = (0.955, RED), (0.758, SILVER), (0.562, RED), (0.365, STEEL)  # how far each reaches: equally wide
    LAMP = np.float32([-0.42, -0.62, -0.66]) / np.linalg.norm([0.42, 0.62, 0.66])  # from the shield to the light
    GLINT = (LAMP - np.float32([0, 0, 1])) / np.linalg.norm(LAMP - np.float32([0, 0, 1]))  # halfway to the camera
    DOME = 0.45  # how much it's curved
    POLAR = cv2.INTER_LINEAR | cv2.WARP_FILL_OUTLIERS  # or the pixels outside would be anything

    def __init__(self, rng, size, turned):
        """`size` is how many pixels its largest picture has, and `turned` how far it turns while the camera takes
        a picture, in radians."""
        self.rng, self.size, self.turned, self.half, self.radius = rng, size, turned, size / 2, size / 2 - 4
        self.sharp, self.blurred = [], []  # each picture is half as large as the one before
        # One at a time, so that no picture takes long
        self.work = [self._paint, self._grain, self._brush, self._finish, self._cut, self._turn, self._spin]

    def _circle(self, far, tone, thick=None, at=(0, 0)):
        spot = tuple(round(16 * (self.half + self.radius * n)) for n in at)
        cv2.circle(self.paint, spot, round(16 * self.radius * far), tone, self._wide(thick), cv2.LINE_AA, 4)

    def _wide(self, share):
        return -1 if share is None else max(1, round(share * self.radius))

    def _paint(self):
        self.paint = np.zeros((self.size, self.size, 3), np.uint8)
        for far in np.linspace(1, self.RINGS[0][0], 9):  # the rim is round
            light = 0.62 + 0.68 * np.sin(np.pi * (1.002 - far) / (1.004 - self.RINGS[0][0]))
            self._circle(far, [min(255.0, light * tone) for tone in self.STEEL])
        for far, tone in self.RINGS:
            self._circle(far, tone)
        for far, tone in self.RINGS:  # a groove between them
            self._circle(far, [0.35 * n for n in tone], 0.010)
            self._circle(far - 0.010, [min(255.0, 1.3 * n + 26) for n in tone], 0.006)

    def _grain(self):
        """Fine circles, as on all metal that was turned on a lathe."""
        grain = self.rng.normal(128, 10, (20, 330)) + self.rng.normal(0, 7, (1, 330))
        grain = cv2.resize(grain.astype(np.float32), (350, 360), interpolation=cv2.INTER_CUBIC)
        grain = cv2.convertScaleAbs(np.concatenate([grain, grain[::-1]]))  # it has to fit where it closes
        half = self.size // 2
        grain = cv2.warpPolar(grain, (half, half), (half / 2, half / 2), half / 2, self.POLAR | cv2.WARP_INVERSE_MAP)
        self.grain = cv2.resize(grain, (self.size, self.size), interpolation=cv2.INTER_CUBIC)

    def _brush(self):
        self.paint = cv2.multiply(self.paint, cv2.merge([self.grain] * 3), scale=1 / 128)

    def _finish(self):
        for turn in np.arange(18) * np.pi / 9:
            at = 0.660 * np.cos(turn), 0.660 * np.sin(turn)  # the middle of the silver ring
            for far, tone in ((0.0225, 84), (0.0185, 164), (0.0120, 212), (0.0060, 246)):
                self._circle(far, (tone, tone + 2, tone), at=at)
        turns, far = np.arange(10) * np.pi / 5 - np.pi / 2, np.where(np.arange(10) % 2, 0.112, 0.293)
        star = np.stack([far * np.cos(turns), far * np.sin(turns)], axis=1)
        star = [np.round(16 * (self.half + self.radius * star)).astype(np.int32)]
        for thick, tone in ((0.029, 78), (0.016, 244)):  # a groove around it, and a bright edge
            cv2.polylines(self.paint, star, True, (tone, tone + 2, tone), self._wide(thick), cv2.LINE_AA, 4)
        cv2.fillPoly(self.paint, star, self.BLUE, cv2.LINE_AA, 4)

    def _cut(self):
        covers = np.zeros(self.paint.shape[:2], np.uint8)
        cv2.circle(covers, (round(16 * self.half),) * 2, round(16 * self.radius), 255, -1, cv2.LINE_AA, 4)
        self.sharp = self._smaller(cv2.merge([*cv2.split(self.paint), covers]))

    def _turn(self):
        """What the camera sees of it while it spins, first as if it was rolled out."""
        rows, half = 720, self.size / 2
        blur = max(1, round(rows * self.turned / (2 * np.pi)))
        around = cv2.warpPolar(self.sharp[0], (self.size // 2, rows), (half, half), half, self.POLAR)
        self.around = cv2.blur(np.concatenate([around[-blur:], around, around[:blur]]), (1, blur))[blur:-blur]

    def _spin(self):
        half, covers = self.size / 2, self.sharp[0][..., 3]
        around = cv2.warpPolar(self.around, (self.size,) * 2, (half, half), half, self.POLAR | cv2.WARP_INVERSE_MAP)
        around = cv2.min(around, cv2.merge([covers] * 4))  # nothing sticks out past its edge
        around[..., 3] = covers
        self.blurred = self._smaller(around)

    @staticmethod
    def _smaller(level):
        levels = []
        while len(level) > 40:
            levels.append(level)
            level = cv2.resize(level, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        return levels

    @staticmethod
    def reach(size, tilt, way):
        """How far it reaches to the side and up."""
        thin = np.cos(tilt)
        return np.float32([size * np.hypot(np.cos(way), thin * np.sin(way)),
                           size * np.hypot(np.sin(way), thin * np.cos(way))])

    def _light(self, tilt, way, small=56):
        """How bright each spot of it is, and how much it shines, when it's tilted around the direction `way`."""
        y, x = (np.mgrid[:small, :small].astype(np.float32) + 0.5) * 2 / small - 1
        c, s, a, b = np.cos(tilt), np.sin(tilt), np.cos(way), np.sin(way)
        across, down = np.float32([a, b, 0]), np.float32([-b * c, a * c, -s])
        out = np.float32([b * s, -a * s, -c]) + self.DOME * (x[..., None] * across + y[..., None] * down)
        out /= np.linalg.norm(out, axis=2, keepdims=True)
        ring = (x[..., None] * down - y[..., None] * across) / (np.hypot(x, y)[..., None] + 1e-6)
        faces, along = np.maximum(0, out @ self.GLINT), 1 - np.minimum(1, (ring @ self.GLINT) ** 2)
        bright = 0.50 + 0.52 * np.maximum(0, out @ self.LAMP) + 0.30 * along ** 7 * faces ** 4
        return cv2.convertScaleAbs(bright, alpha=128), cv2.convertScaleAbs(along ** 40 * faces ** 9, alpha=255)

    def draw(self, picture, places, turned, tilt, way, lit=1.0, person=None):
        """`places` has where it is and how large. 8 or 16 of them blur together, as it moves while the camera
        takes the picture. It has `turned` this far, and is tilted around the direction `way`. With a `person`,
        it's behind them."""
        places, levels = np.float32(places), self.blurred
        coarse = {1: 1, 8: 2, 16: 4}[len(places)]  # the more it's blurred, the fewer pixels it needs
        at, sizes = places[:, :2], places[:, 2:]
        reach = sizes * self.reach(1.0, tilt, way)
        low = np.maximum(0, np.floor((at - reach).min(axis=0)) - 2).astype(int)
        end = np.minimum(picture.shape[1::-1], np.ceil((at + reach).max(axis=0)) + 3).astype(int)
        if np.any(end - low < 2):
            return
        wide, tall = (int(n) for n in end - low)
        box, tile = np.s_[low[1]:end[1], low[0]:end[0]], (-(-wide // coarse), -(-tall // coarse))

        def turn(angle):
            return np.float32([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])

        def place(source, shape, spot, border=cv2.BORDER_CONSTANT):  # `shape` goes from its pixels to ours
            shape, spot = shape / coarse, (spot - low + 0.5) / coarse - 0.5
            move = np.column_stack([shape, spot - shape @ np.full(2, len(source) / 2 - 0.5, np.float32)])
            return cv2.warpAffine(source, move, tile, borderMode=border)
        flat, tiles = turn(way) @ np.diag(np.float32([1, np.cos(tilt)])), []
        for spot, size in zip(at, sizes[:, 0]):
            level = int(np.log2(self.radius * coarse / (size * max(0.5, abs(np.cos(tilt))))))
            level = min(len(levels) - 1, max(0, level))
            tiles.append(place(levels[level], flat @ turn(turned - way) * (size * 2 ** level / self.radius), spot))
        while len(tiles) > 1:
            tiles = [cv2.addWeighted(a, 0.5, b, 0.5, 0) for a, b in zip(tiles[::2], tiles[1::2])]
        *colours, covers = cv2.split(tiles[0])
        spot, (size,) = at.mean(axis=0), sizes.mean(axis=0)
        bright, shine = (place(part, flat * (2.04 * size / len(part)), spot, cv2.BORDER_REPLICATE)
                         for part in self._light(tilt, way))
        colours = cv2.multiply(cv2.merge(colours), cv2.merge([bright] * 3), scale=lit / 128)
        colours = cv2.add(colours, cv2.merge([cv2.multiply(shine, covers, scale=0.45 * lit / 255)] * 3))
        if coarse > 1:
            colours, covers = (cv2.resize(part, None, fx=coarse, fy=coarse)[:tall, :wide]
                               for part in (colours, covers))
        if person is not None:
            shown = (255 * smoothstep((0.75 - person[box]) / 0.45)).astype(np.uint8)
            colours = cv2.multiply(colours, cv2.merge([shown] * 3), scale=1 / 255)
            covers = cv2.multiply(covers, shown, scale=1 / 255)
        around = cv2.multiply(picture[box], cv2.merge([cv2.bitwise_not(covers)] * 3), scale=1 / 255)
        picture[box] = cv2.add(around, colours)


class Throw(Vanishing):
    """A shield flies in from the side and past behind you. Then it comes back in front of you. It passes the camera so
    closely that it slows down and covers everything for a moment, and flies on the same way. Nobody's behind it."""

    # Where it is behind you: when (in shares of the time until it hits the camera), x and y (in shares of the
    # picture), how large it is in pixels, how far it's tilted and around which direction
    PATH = np.float64([(0.02, -0.09, 0.52, 88, 1.16, -0.10), (0.34, 0.50, 0.36, 116, 1.04, -0.32),
                       (0.62, 1.20, 0.46, 215, 0.86, 0.05)])
    TURNS = 0.62  # there it's outside of the picture: from behind you to in front of you
    CLOSE = 0.22  # seconds from when it hits the camera until it's right in front of it
    SLOW, HURRY = 0.42, 1.7  # shares of the picture that it moves in a second there, and how much faster it gets
    RISES, LARGE = 0.08, 860  # how steep its way is, and how large it is there, in pixels
    LEANS = 1.06, 0.35  # radians that it's tilted a second before and after that, and around which direction
    ENDS = CLOSE + 0.72  # seconds from the hit until it's gone
    SPIN, SHUTTER = 8.0, 0.5 / 30  # radians a second, and seconds that the camera takes for a picture

    def __init__(self, room, person, side, hits=1.5, seed=None, rest=0.0):
        """It hits the camera after `hits` seconds."""
        super().__init__(room, person, side, hits + self.ENDS, seed)
        self.hits, self.rest, self.person = hits, rest, person
        self.shield, self.larger = (Shield(self.rng, size, self.SPIN * self.SHUTTER) for size in (400, 1400))
        for work in self.shield.work:
            work()
        self.lit = float(np.clip(0.55 + room[::16, ::16].mean() / 230, 0.6, 1.0))
        spots, times, rows = self.PATH[:, 1:].copy(), self.PATH[:, :1], np.nonzero(person.max(axis=1) > 0.5)[0]
        if len(rows):  # it passes behind your head, however high that is
            spots[:, 1] += np.clip(rows[0] / self.height + 0.15, 0.22, 0.60) - spots[1, 1]
        self.path = self._near(spots)
        self.bends = np.concatenate([self.path[1:2] - self.path[:1], self.path[2:] - self.path[:-2],
                                     self.path[-1:] - self.path[-2:-1]])
        self.bends /= np.concatenate([times[1:2] - times[:1], times[2:] - times[:-2], times[-1:] - times[-2:-1]])

    @property
    def finished(self):
        return self.clock >= self.seconds + max(0.1, self.rest)

    def step(self, frame, person, dt):
        """The next picture. `person` is only needed while the shield is behind you."""
        self.clock += dt
        if self.clock >= self.seconds:
            return self.room.copy()
        self.person = self.person if person is None else person
        self.needs_person = self.clock < self.TURNS * self.hits
        if self.larger.work:  # the small one will do until it gets closer
            self.larger.work.pop(0)()
            if not self.larger.work:
                self.shield = self.larger
        picture = (frame if self.clock < self.hits + self.CLOSE else self.room).copy()
        if self.clock > self.PATH[0, 0] * self.hits:
            self._fly(picture)
        return picture

    def _near(self, spots):
        """It flies through a real room, so what counts is how close it is: then it seems to get large faster and
        faster."""
        x, y, size, *turns = np.float64(spots).T
        return np.stack([x * self.width / size, y * self.height / size, 1 / size, *turns], axis=-1)

    def _where(self, t):
        """Where it is at a moment, how large, how tilted and around which direction."""
        share, times = max(t / self.hits, self.PATH[0, 0]), self.PATH[:, 0]
        if share < self.TURNS:
            i = min(int(np.searchsorted(times, share, "right")) - 1, len(times) - 2)
            long = times[i + 1] - times[i]
            u = (share - times[i]) / long
            x, y, near, tilt, way = (
                (1 + 2 * u) * (1 - u) ** 2 * self.path[i] + u * (1 - u) ** 2 * long * self.bends[i]
                + u * u * (3 - 2 * u) * self.path[i + 1] + u * u * (u - 1) * long * self.bends[i + 1])
            x, y = x / near, y / near
        else:  # in a straight line past the camera. If it hits it early, it has to be faster until then
            late = max(0.0, t - self.hits)
            when = (late or (t - self.hits) * max(1.0, 1.5 / self.hits)) - self.CLOSE
            far = self.SLOW * when + self.HURRY * when ** 3
            x, y = (0.5 - far) * self.width, (0.5 - self.RISES * far) * self.height
            near = 1 / self.LARGE + (0.0257 * when ** 4 if when < 0 else 0.0019 * when ** 2)
            tilt, way = -self.LEANS[0] * when, self.LEANS[1]
            y += 14 * np.exp(-late / 0.09) * np.sin(48 * late)  # it shakes when it hits the camera
        return (x if self.side > 0 else self.width - x), y, 1 / near, tilt, (way if self.side > 0 else np.pi - way)

    def _fly(self, picture):
        now = self.clock
        begin = max(now - self.SHUTTER, max(when for when in (0.0, self.TURNS * self.hits) if when <= now))
        *here, tilt, way = self._where(now)
        far = np.abs(np.subtract(self._where(begin)[:3], here)).sum()
        many = 16 if far > 110 else 8 if far > 9 else 1
        self.shield.draw(picture, [self._where(t)[:3] for t in np.linspace(begin, now, many + 1)[1:]],
                         self.side * self.SPIN * (now - self.hits - self.CLOSE), tilt, way, self.lit,
                         self.person if self.needs_person else None)


class Portal(Vanishing):
    """A ring of orange sparks opens where you drew it, and it's a way to another place. It grows until it's behind all
    of you. Then you're on the other side, you walk away, and it closes."""

    DRAWN, OPENS, BEHIND = 0.28, 0.45, 1.10  # seconds until it's a whole ring, until it grows, and until you're in it
    CLOSES, FALL = 0.80, 0.75  # seconds that it takes to close, and in which the last sparks fall
    AWAY = 0.50  # your size when it has closed
    DIMS = 0.22  # how much darker everything else gets meanwhile
    SPARKS, SHUTTER = 3000, 0.8 / 30  # a second, and seconds that the camera takes for a picture
    WEIGHT = 1100.0  # pixels a second that a spark falls faster, each second
    HEAT = (95, 208, 255), (24, 146, 255), (6, 100, 255), (0, 66, 232), (0, 30, 150)  # as they cool down
    THREADS = ((0, 58, 225), 8, 3.0), ((0, 92, 255), 5, 4.5), ((12, 122, 255), 3, 6.0), ((112, 214, 255), 2, 2.5)
    YOU = (255 * smoothstep((Vanishing.LEVELS - 0.15) / 0.60)).astype(np.uint8)
    GLIDE = 0.26  # how much closer the ground in front of the camera gets
    NEARER = 0.10  # how much larger any other picture gets instead
    SHINES, WRAPS, TINTS = 0.40, 0.28, 0.35  # how much light from there falls on the room, on your edge, and on you
    BLOWS = 170  # flakes a second that the wind blows out

    def __init__(self, room, person, side, place, far=None, air=None, shuts=2.2, seed=None, rest=0.0, circle=None):
        """`place` is a picture of where it goes, `far` is the point in it that's furthest away, in shares of its size,
        and `air` is the colour of what's in the wind there. Without these two it can be any picture, in any size. It
        has closed after `shuts` seconds. `circle` is what you drew: its middle and radius in pixels, 1 if it went
        clockwise or else -1, and at which angle your finger is."""
        super().__init__(room, person, side, shuts + self.FALL, seed)
        self.shuts, self.rest, self.person, self.burst = shuts, rest, person, False
        self.waves = self.rng.uniform(0, 2 * np.pi, (len(self.THREADS), 3))
        self.flakes = np.zeros((0, 6), np.float32)  # x y, how fast they get closer, age, life, size
        self.memory = {}
        self._plan(person, circle)
        # A photo is sharper than a webcam, and in a dark room it would be too bright
        lit = float(np.clip(0.60 + room[::16, ::16].mean() / 210, 0.70, 1.0))
        self.any = far is None
        if self.any:
            place, self.far = self._fitted(place), tuple(self.large[:2])
        else:
            place = cv2.resize(place, (self.width, self.height), interpolation=cv2.INTER_AREA)
            self.far = round(far[0] * self.width), round(far[1] * self.height)
        self.place = cv2.convertScaleAbs(cv2.GaussianBlur(place, (0, 0), 0.9), alpha=lit)
        self.shine = cv2.resize(self.place, (self.width // 16, self.height // 16), interpolation=cv2.INTER_AREA)
        light = self.shine.reshape(-1, 3).mean(axis=0) + 12
        self.tint = (light / light.mean() - 1) * self.TINTS
        if air is None:  # dust, in the light that's there
            air = tuple((0.55 + 0.45 * light / light.max()) * min(240, 110 + light.max()))
        self.air = air

    @property
    def finished(self):
        return self.clock >= self.seconds + max(0.1, self.rest)

    @property
    def needs_hands(self):  # the outline of a person often lacks a hand that's held up
        return self.clock < self.BEHIND

    def behind(self, hands):
        """Your hands are only needed for your outline."""

    def step(self, frame, person, dt):
        """The next picture. `person` is only needed until the ring has closed."""
        self.clock += dt
        now = self.clock
        if now >= self.seconds:
            return self.room.copy()
        self.person = self.person if person is None else person
        self.needs_person = now < self.shuts
        inside = float(smoothstep((now - self.BEHIND + 0.05) / 0.22))  # you're in there, so it's empty around the ring
        picture = self.room.copy() if inside == 1 else cv2.addWeighted(frame, 1 - inside, self.room, inside, 0)
        hidden = None
        if now < self.shuts:
            solid = cv2.LUT(cv2.convertScaleAbs(self.person, alpha=255), self.YOU)
            self._look_through(picture, frame, solid)
            if inside < 1:  # the ring is still behind you
                hidden = cv2.convertScaleAbs(solid, alpha=inside - 1, beta=255)
        self._blow(picture, dt)
        self._spark(dt)
        return self._shine(picture, hidden)

    # -- the ring

    def _plan(self, person, circle):
        """Where the ring starts, how large it has to be to have all of you in it, and where it closes."""
        w, h = self.width, self.height
        solid, x0, x1, y0, _ = self._extent(person)
        middle = float(x0 + x1) / 2
        if circle is None:
            circle = middle + self.side * 0.27 * w, 0.40 * h, 0.15 * h, self.side, -np.pi / 2
        x, y, radius, self.turn, self.first = circle
        self.small = np.array([np.clip(x, 0.08 * w, 0.92 * w), np.clip(y, 0.1 * h, 0.9 * h),
                               np.clip(radius, 0.10 * h, 0.30 * h)])
        ys, xs = (axis * 8 for axis in np.nonzero(solid[::8, ::8]))
        high = 0.45 * y0 + 0.55 * h  # the middle of what can be seen of you
        far = np.percentile(np.hypot(xs - middle, ys - high), 98) if len(xs) else 0
        self.large = np.array([middle, high, np.clip(1.08 * far, 0.45 * h, 0.49 * w)])
        self.last = np.array([middle, h - self.AWAY * 0.72 * (h - y0)])
        self.cut = [edge.mean() > 0.04 for edge in (solid[:, 4], solid[:, -5], solid[4])]  # left, right and above

    def _fitted(self, picture):
        """Any picture, so that you see as much of it as the ring has room for. Beside that it goes on as in a mirror,
        because the ring may start there."""
        (x, y, radius), (high, wide) = self.large, picture.shape[:2]
        left, right, bottom = max(0, x - radius), min(self.width, x + radius), min(self.height, y + radius)
        top = max(0, y - radius)
        size = max((right - left) / wide, (bottom - top) / high)
        wide, high = max(1, round(size * wide)), max(1, round(size * high))
        picture = cv2.resize(picture, (wide, high), interpolation=cv2.INTER_AREA if size < 1 else cv2.INTER_CUBIC)
        # If it's too high, more is cut off below, because that's where you are
        move = np.float32([[1, 0, round((left + right - wide) / 2)], [0, 1, round(top - (high - bottom + top) / 3)]])
        return cv2.warpAffine(picture, move, (self.width, self.height), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_REFLECT)

    def _size(self, now):
        """How large you are: you walk away from the camera. But where the picture cuts you off mustn't be seen in the
        ring, so there you only get smaller as it closes."""
        walked = float(smoothstep((now - self.BEHIND + 0.05) / (self.shuts - self.BEHIND)))
        size, (x, y, radius), middle = 1 / (1 + (1 / self.AWAY - 1) * walked), self._ring(now), self.large[0]
        room = (x - radius) / middle, (self.width - x - radius) / (self.width - middle), (y - radius) / self.height
        return min(1.0, max([size, *(1 - space for space, cut in zip(room, self.cut) if cut)]))

    def _ring(self, now):
        """Its middle and its radius."""
        grown = float(smoothstep((now - self.OPENS) / (self.BEHIND - self.OPENS)))
        shut = float(np.clip((now - self.shuts + self.CLOSES) / self.CLOSES, 0, 1))
        x, y, radius = self.small + (self.large - self.small) * grown
        down = float(smoothstep(shut))
        x, y = x + (self.last[0] - x) * down, y + (self.last[1] - y) * down
        return x, y, radius * (1 - shut ** 1.7)

    def _open(self, now):
        """How far you can see through it, in pixels from its middle."""
        return self._ring(now)[2] * float(smoothstep((now - 0.6 * self.DRAWN) / (self.OPENS - 0.6 * self.DRAWN)))

    def _new(self, what, height=None, width=None):
        """A picture to write into. Getting the memory for a new one each time takes longer than filling it."""
        if what not in self.memory:
            self.memory[what] = np.empty(3 * self.height * self.width, np.uint8)
        height, width = height or self.height, width or self.width
        return self.memory[what][:3 * height * width].reshape(height, width, 3)

    def _part(self, picture, share, into=None):
        """This share of a picture, from 0 to 255."""
        share = cv2.cvtColor(share, cv2.COLOR_GRAY2BGR, dst=self._new("share", *share.shape))
        return cv2.multiply(picture, share, dst=into, scale=1 / 255)

    def _there(self, left, top, right, bottom):
        """The other place. The camera glides into it, so the ground comes closer, but not what's far away."""
        view, (x, y) = self._new("view", bottom - top, right - left), self.far
        if self.any:  # nobody knows what's ground in it, and bent, it would look odd
            size = 1 + self.NEARER * self.clock / self.shuts
            move = np.float32([[size, 0, (1 - size) * x - left], [0, size, (1 - size) * y - top]])
            return cv2.warpAffine(self.place, move, (right - left, bottom - top), dst=view,
                                  borderMode=cv2.BORDER_REPLICATE)
        above = int(np.clip(y - top, 0, bottom - top))
        view[:above] = self.place[top:top + above, left:right]
        if above < bottom - top:
            near = self.GLIDE * self.clock / self.shuts / (self.height - y)
            here, there = np.float64([[1, 0, x - left], [0, 1, y - top - above], [0, 0, 1]]), np.eye(3)
            there[:2, 2] = -x, -y
            bend = np.float64([[1, 0, 0], [0, 1, 0], [0, -near, 1]])
            cv2.warpPerspective(self.place, here @ bend @ there, (right - left, bottom - top - above),
                                dst=view[above:], borderMode=cv2.BORDER_REPLICATE)
        return view

    def _look_through(self, picture, frame, solid):
        """The other place in the ring, and you in front of it."""
        (x, y, whole), radius = self._ring(self.clock), self._open(self.clock)
        left, right = int(max(0, x - whole)), int(min(self.width, x + whole + 1))
        top, bottom = int(max(0, y - whole)), int(min(self.height, y + whole + 1))
        if radius < 2 or right - left < 8 or bottom - top < 8:
            return
        view = self._there(left, top, right, bottom)
        self._in_front(view, left, top, frame, solid)
        ring = np.zeros(view.shape[:2], np.uint8)
        cv2.circle(ring, (round(16 * (x - left)), round(16 * (y - top))), round(16 * radius), 255, -1, shift=4)
        here, soft = picture[top:bottom, left:right], 0.3 * (whole - radius)
        if soft > 0.8:  # while it opens
            ring = cv2.GaussianBlur(ring, (0, 0), soft)
            here[:] = cv2.add(self._part(view, ring), self._part(here, cv2.bitwise_not(ring)))
        else:
            cv2.copyTo(view, ring, here)

    def _in_front(self, view, left, top, frame, solid):
        """Puts you in front of the other place, with its light around your edge. This view of it has its corner at
        `left` and `top`."""
        x0, y0, wide, high = cv2.boundingRect(solid)
        size, part = self._size(self.clock), np.s_[y0:y0 + high, x0:x0 + wide]
        # You get smaller towards the lower edge of the picture, so that nobody sees where you're cut off
        across, down = (1 - size) * self.large[0] + size * x0, (1 - size) * (self.height + 2) + size * y0
        x1, x2 = max(left, int(across)), min(left + view.shape[1], int(np.ceil(across + size * wide)))
        y1, y2 = max(top, int(down)), min(top + view.shape[0], int(np.ceil(down + size * high)))
        if min(x2 - x1, y2 - y1) < 8:
            return
        solid = solid[part]
        # Without the wall that shines through your edge, and the colours already have the share that they cover
        wall = self._part(self.room[part], cv2.bitwise_not(solid), self._new("wall", high, wide))
        you = cv2.copyTo(cv2.subtract(frame[part], wall, dst=wall), solid)
        if size < 1:
            move = np.float32([[size, 0, across - x1], [0, size, down - y1]])
            you, solid = (cv2.warpAffine(one, move, (x2 - x1, y2 - y1)) for one in (you, solid))
            tint = 255 * self.LEVELS[:, None] * (1 + self.tint * (1 - size) / (1 - self.AWAY))
            you = cv2.LUT(you, np.clip(tint, 0, 255).astype(np.uint8)[None])
        else:
            you, solid = (one[y1 - y0:y2 - y0, x1 - x0:x2 - x0] for one in (you, solid))
        here = view[y1 - top:y2 - top, x1 - left:x2 - left]
        small, there = (cv2.resize(one, ((x2 - x1) // 4, (y2 - y1) // 4)) for one in (solid, here))
        light = cv2.GaussianBlur(self._part(there, cv2.bitwise_not(small)), (0, 0), 2)
        light = self._part(light, cv2.convertScaleAbs(small, alpha=self.WRAPS))
        behind = self._part(here, cv2.bitwise_not(solid))
        here[:] = cv2.add(cv2.add(behind, you, dst=behind), cv2.resize(light, (x2 - x1, y2 - y1)), dst=behind)

    def _blow(self, picture, dt):
        """The wind blows flakes out of there. They come towards the camera, so they fly apart."""
        now, (x, y, _) = self.clock, self._ring(self.clock)
        f = self.flakes
        f[:, 3] += dt
        f[:, :2] += (f[:, :2] - self.far) * (f[:, 2:3] * dt)
        f[:, 1] += 40 * dt
        many = self.rng.poisson(self.BLOWS * dt) if now < self.shuts else 0
        new = np.zeros((many, 6), np.float32)
        ways, out = self.rng.uniform(0, 2 * np.pi, many), 0.95 * self._open(now) * np.sqrt(self.rng.random(many))
        new[:, 0], new[:, 1] = x + out * np.cos(ways), y + out * np.sin(ways)
        new[:, 2], new[:, 4] = self.rng.uniform(0.8, 2.6, many), self.rng.uniform(0.4, 1.0, many)
        new[:, 5] = self.rng.uniform(0.6, 1.6, many)
        f = np.concatenate([f, new])
        self.flakes = f = f[(f[:, 3] < f[:, 4]) & (np.abs(f[:, :2]).max(axis=1) < 3000)]
        size = f[:, 5] * (1 + f[:, 2] * f[:, 3]) * np.minimum(1, 4 * (1 - f[:, 3] / f[:, 4]))
        long = (f[:, :2] - self.far) * f[:, 2:3] * self.SHUTTER / 3
        lines = np.stack([f[:, :2] - np.clip(long, -7, 7), f[:, :2]], axis=1)
        lines, size = np.round(16 * lines).astype(np.int32), np.clip(np.round(size), 0, 4).astype(int)
        for thick in range(1, 5):
            cv2.polylines(picture, list(lines[size == thick]), False, self.air, thick, cv2.LINE_AA, 4)

    # -- the sparks

    def _spark(self, dt):
        """They fly off the ring the way it turns, and when it has closed they burst out of where it was."""
        now, (x, y, radius) = self.clock, self._ring(self.clock)
        if now < self.shuts:
            many, drawn = self.rng.poisson(self.SPARKS * dt), min(1.0, now / self.DRAWN)
            ways = self.first + self.turn * 2 * np.pi * drawn * self.rng.random(many) ** (1 if drawn == 1 else 0.4)
            fast = 120 + self.rng.gamma(2.0, 230, many)
            out, along = fast * self.rng.normal(0.22, 0.30, many), self.turn * fast
            moves = np.subtract((x, y), self._ring(now - 0.02)[:2]) / 0.02
            vx = out * np.cos(ways) - along * np.sin(ways) + 0.4 * moves[0]
            vy = out * np.sin(ways) + along * np.cos(ways) + 0.4 * moves[1]
            life = np.minimum(self.rng.gamma(2.2, 0.13, many), self.seconds - now)
        elif not self.burst:
            self.burst, many, radius = True, 260, 4.0
            ways, fast = self.rng.uniform(0, 2 * np.pi, many), self.rng.gamma(2.0, 210, many)
            vx, vy = fast * np.cos(ways), fast * np.sin(ways) - 160
            life = self.rng.uniform(0.2, 0.95 * self.FALL, many)
        else:
            many = 0
        if many:
            self._add_sparks(x + radius * np.cos(ways), y + radius * np.sin(ways), vx, vy, life, (0, 0, 0), 1.0)
        self._move_sparks(dt, 0, self.WEIGHT)

    def _threads(self, light):
        """The ring itself: burning threads that waver, with gaps that are never in the same place."""
        now, (x, y, radius) = self.clock, self._ring(self.clock)
        drawn = min(1.0, now / self.DRAWN)
        ways = self.first + self.turn * np.linspace(0, 2 * np.pi * drawn, 129)
        for (colour, thick, far), (one, two, three) in zip(self.THREADS, self.waves):
            wave = (np.sin(5 * ways + one - 11 * self.turn * now) + 0.6 * np.sin(11 * ways + two + 17 * now)
                    + 0.5 * np.sin(24 * ways + three - 31 * self.turn * now))
            out = radius + far * min(1.0, radius / 80) * wave
            line = np.round(16 * np.stack([x + out * np.cos(ways), y + out * np.sin(ways)], axis=1)).astype(np.int32)
            pieces = [line[i:i + 5] for i in range(0, 128, 4)]
            keep = self.rng.random(len(pieces)) < (1.0 if thick > 5 else 0.8)
            pieces = [piece for piece, on in zip(pieces, keep) if on]
            cv2.polylines(light, pieces, False, colour, thick, cv2.LINE_AA, 4)

    def _shine(self, picture, hidden):
        """Everything that burns, with a glow around it that can also be seen in front of a white wall."""
        now, light = self.clock, self._new("light")
        light.fill(0)
        if now < self.shuts:
            self._threads(light)
        s = self.sparks
        if len(s):
            lines = np.round(16 * np.stack([s[:, :2] - self.SHUTTER * s[:, 2:4], s[:, :2]], axis=1)).astype(np.int32)
            cold = np.minimum(len(self.HEAT) * s[:, 4] / s[:, 5], len(self.HEAT) - 1).astype(int)
            for i, colour in enumerate(self.HEAT):
                cv2.polylines(light, list(lines[cold == i]), False, colour, 1 if i else 2, cv2.LINE_AA, 4)
        if hidden is not None:
            self._part(light, hidden, light)
        small = light
        for less in 2, 4:
            small = cv2.resize(small, (self.width // less, self.height // less), interpolation=cv2.INTER_AREA)
        far = cv2.resize(small, self.shine.shape[1::-1], interpolation=cv2.INTER_AREA)
        far = cv2.resize(cv2.GaussianBlur(far, (0, 0), 2.2), small.shape[1::-1])
        glow = cv2.addWeighted(cv2.GaussianBlur(small, (0, 0), 1.5), 0.8, far, 1.1, 0)
        if now < self.shuts:
            glow = cv2.add(glow, self._daylight(small.shape[1::-1], hidden))
        glow = cv2.resize(glow, (self.width, self.height), dst=self._new("glow"))
        cv2.max(light, glow, dst=light)  # added, it would turn yellow
        dims = self.DIMS * float(min(smoothstep(now / 0.3), 1 - smoothstep((now - self.shuts) / (0.9 * self.FALL))))
        covers = cv2.cvtColor(cv2.extractChannel(light, 2), cv2.COLOR_GRAY2BGR, dst=glow)
        cv2.addWeighted(picture, 1 - dims, covers, -0.7, 0, dst=picture)
        return cv2.add(picture, light, dst=picture)

    def _daylight(self, size, hidden):
        """The light that comes through the ring and falls on the wall around it."""
        ring, (x, y, _) = np.zeros(self.shine.shape[:2], np.uint8), self._ring(self.clock)
        cv2.circle(ring, (round(x), round(y)), round(self._open(self.clock)), 255, -1, cv2.LINE_AA, 4)
        light = cv2.GaussianBlur(self._part(self.shine, ring), (0, 0), 3.5)
        light = self._part(light, cv2.convertScaleAbs(ring, alpha=-self.SHINES, beta=255 * self.SHINES))
        light = cv2.resize(light, size)
        return light if hidden is None else self._part(light, cv2.resize(hidden, size, interpolation=cv2.INTER_AREA))


class Glyph:
    """A round sign of green light with an open middle. It's made like the face of a clock: a star with twelve points,
    two rows of letters that nobody can read, and two hands. It's drawn once, and then only turned."""

    SIZE, WHOLE = 620, 1.30  # the radius that it's drawn with, in pixels, and how far its glow reaches, in times that
    LEVELS = 0, 60, 130, 200, 255  # its light from faint to bright, and its colours then, in blue, green and red
    COLOURS = (0, 38, 92, 165, 232), (0, 62, 158, 240, 255), (0, 6, 30, 120, 215)
    CIRCLES = (1.0, 6, 235), (0.975, 2, 150), (0.955, 2, 110), (0.79, 2, 140), (0.765, 4, 205)  # radius, width, light
    ROWS = (0.805, 0.862, 60), (0.880, 0.940, 72)  # of letters: from where to where, and how many
    STAR = (0.752, 4, 225), (0.690, 2, 135)  # each line of it is a double one
    MIDDLE = (0.376, 4, 210), (0.345, 2, 120)
    HANDS = (1, 0.56, 0.026), (12, 0.735, 0.018)  # how often each goes round in twelve hours, how long, how wide
    COVERS = 0.6  # how much darker it gets behind the light, or nobody would see it in front of a white wall

    def __init__(self, seed=8):
        rng = np.random.default_rng(seed)
        self.half = int(self.WHOLE * self.SIZE)
        parts = self._ring(rng), self._star()
        worn = 0.42 + 0.73 * self._clouds(rng, 34)
        self.parts = [[np.clip(part * worn, 0, 255).astype(np.uint8)] for part in parts]
        for sizes in self.parts:  # small ones too, or it would flicker when it's far away
            for _ in range(3):
                sizes.append(cv2.resize(sizes[-1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        self.smoke = self._smoke(rng)
        colours = np.stack([np.interp(np.arange(256), self.LEVELS, one) for one in self.COLOURS], axis=1)
        self.colours = colours.astype(np.uint8)[:, None]
        self.dims = (255 * (1 - self.COVERS * np.clip(np.arange(256) / 160, 0, 1))).astype(np.uint8)

    # -- drawing it once

    def _spot(self, way, far):
        return self.half + far * self.SIZE * np.array([np.sin(way), -np.cos(way)])

    @staticmethod
    def _line(light, spots, thick, tone, closed=False):
        cv2.polylines(light, [np.round(16 * np.array(spots)).astype(np.int32)], closed, tone, thick, cv2.LINE_AA, 4)

    def _circles(self, light, circles):
        for far, thick, tone in circles:
            cv2.circle(light, (16 * self.half,) * 2, round(16 * far * self.SIZE), tone, thick, cv2.LINE_AA, 4)

    def _clouds(self, rng, size):
        few = rng.random((2 * self.half // size + 2,) * 2).astype(np.float32)
        return cv2.normalize(cv2.resize(few, (2 * self.half,) * 2, interpolation=cv2.INTER_CUBIC), None, 0, 1,
                             cv2.NORM_MINMAX)

    def _ring(self, rng):
        light = np.zeros((2 * self.half,) * 2, np.uint8)
        self._circles(light, self.CIRCLES)
        for row, (near, far, many) in enumerate(self.ROWS):
            for i in range(many):
                if rng.random() < 0.06:
                    continue
                # A stroke over some of nine points
                way, wide = 2 * np.pi * (i + 0.5 * row) / many, 0.62 * np.pi / many
                spots = [self._spot(way + across * wide, near + up * (far - near)) for up in (0, 0.5, 1)
                         for across in (-1, 0, 1)]
                at = [int(rng.integers(9))]
                for _ in range(int(rng.integers(3, 6))):
                    at.append(int(rng.choice([n for n in range(9) if n != at[-1] and abs(n // 3 - at[-1] // 3) < 2])))
                self._line(light, [spots[n] for n in at], 3, int(rng.integers(120, 215)))
        for hour in range(12):
            way = np.pi * hour / 6
            self._line(light, [self._spot(way, 0.79), self._spot(way, 0.955)], 4 if hour % 3 else 8, 190)
        return light

    def _star(self):
        light = np.zeros((2 * self.half,) * 2, np.uint8)
        for hour in range(12):
            for far, thick, tone in self.STAR:
                self._line(light, [self._spot(np.pi * (hour + n) / 6, far) for n in (0, 4)], thick, tone)
            way = np.pi * (hour + 0.5) / 6
            self._line(light, [self._spot(way + across, far) for across, far in (
                (0, 0.655), (-0.045, 0.70), (0, 0.745), (0.045, 0.70))], 2, 150, True)
        self._circles(light, self.MIDDLE)
        return light

    def _smoke(self, rng):
        size = self.half // 2
        noise = sum(share * cv2.resize(rng.random((few, few)).astype(np.float32), (size, size),
                                       interpolation=cv2.INTER_CUBIC)
                    for few, share in ((5, 0.5), (11, 0.3), (23, 0.2)))
        far = np.hypot(*(np.mgrid[:size, :size] - (size - 1) / 2)) / (self.SIZE / 4)
        there = np.exp(-((far - 0.80) / 0.26) ** 2) + 0.35 * np.exp(-(far / 0.45) ** 2)
        there *= np.clip((noise - 0.42) / 0.30, 0, 1) * np.clip((self.WHOLE - far) / 0.2, 0, 1)
        return np.clip(105 * there, 0, 255).astype(np.uint8)

    # -- in each picture

    def draw(self, picture, at, radius, turned, hours, bright, clock=0.0):
        """Puts it into the picture. `turned` is in radians, clockwise, `hours` is the time that its hands show, and
        `clock` moves the smoke."""
        reach, (high, wide) = self.WHOLE * radius, picture.shape[:2]
        left, top = (int(max(0, n - reach)) for n in at)
        size = tuple(int(min(end, n + reach) - start) // 4 * 4 for n, end, start in zip(at, (wide, high), (left, top)))
        if min(size) < 8 or bright <= 0.01:
            return
        middle = np.subtract(at, (left, top))

        def put(texture, turn, scale, into, half):
            c, s = scale * np.cos(turn), scale * np.sin(turn)
            x, y = middle * into[0] / size[0]
            move = np.float32([[c, -s, x - c * half + s * half], [s, c, y - s * half - c * half]])
            return cv2.warpAffine(texture, move, into)
        smaller = int(np.clip(np.log2(self.SIZE / radius), 0, 3))
        scale, half = radius / self.SIZE * 2 ** smaller, (self.half + 0.5) / 2 ** smaller - 0.5
        ring, star = (put(part[smaller], turn, scale, size, half)
                      for part, turn in zip(self.parts, (turned, -0.7 * turned)))
        light = cv2.add(ring, star, dst=ring)
        for often, long, broad in self.HANDS:
            way = turned + often * hours * np.pi / 6
            ahead, aside = np.array([np.sin(way), -np.cos(way)]), np.array([np.cos(way), np.sin(way)])
            shape = [0.36 * ahead, 0.44 * ahead + broad * aside, long * ahead, 0.44 * ahead - broad * aside]
            shape = np.round(16 * (radius * np.array(shape) + middle)).astype(np.int32)
            cv2.fillConvexPoly(light, shape, 255, cv2.LINE_AA, 4)
        few = size[0] // 4, size[1] // 4
        small = cv2.resize(light, few, interpolation=cv2.INTER_AREA)
        glow = cv2.addWeighted(cv2.GaussianBlur(small, (0, 0), 1.3), 0.8,
                               cv2.GaussianBlur(small, (0, 0), float(np.clip(0.011 * radius, 1.6, 9))), 1.1, 0)
        one, two = (put(self.smoke, turn, larger * radius / self.SIZE, few, self.smoke.shape[0] / 2 - 0.5)
                    for turn, larger in ((0.25 * clock, 1.0), (2 - 0.4 * clock, 1.1)))
        glow = cv2.resize(cv2.add(glow, cv2.multiply(one, two, scale=1 / 60)), size)
        light = cv2.addWeighted(light, bright, glow, bright, 0)
        part = picture[top:top + size[1], left:left + size[0]]
        cv2.multiply(part, cv2.cvtColor(cv2.LUT(light, self.dims), cv2.COLOR_GRAY2BGR), dst=part, scale=1 / 255)
        cv2.add(part, cv2.applyColorMap(light, self.colours), dst=part)


class Rewind(Vanishing):
    """Time turns back to before you came in. A green glyph turns with your hand. Then it grows over the whole picture,
    and in it you come in backwards, slower and slower. You're gone at the last tick of a clock."""

    needs_person = False
    GROWS, FADES = (0.30, 1.15), 0.60  # seconds when it starts to grow and when it's large, and how long it fades
    LARGE, FULL, FAINT = 0.85, 1.0, 0.45  # its radius then, in picture heights, and its light before and after that
    SLOWS = 3  # how many times slower everything is at the last tick than at the beginning
    TURNS, BACK = np.radians(380), 2.0  # how far it turns in that time, and how many hours its hands go back
    FLASH = 0.35  # how much brighter it gets with a tick
    TRAIL = 0.35  # how much of each picture can still be seen in the next one
    TINT = np.array((0.92, 1.0, 0.82))  # blue, green and red meanwhile

    def __init__(self, room, person, side, film, ticks, glyph, hand=None, hours=10.2, bright=0.0, seed=None, rest=0.0):
        """`film` is how you came in: `picture` tells what it shows after some seconds, from when it `begins` until it's
        `long` seconds long, and its `room` is the empty one from when it begins. It's what stays when you've left, at
        the last of the `ticks`. `hand` is the `TurningHand` that the glyph is in front of, and `bright` is how much of
        it can be seen already."""
        empty = self._lit(film.room, self._gain(room, film.room, person))
        super().__init__(empty, person, side, ticks[-1] + self.FADES, seed)
        # The webcam got used to the light again as you came in
        self.gains = [self._gain(room, film.picture(at), person) for at in (film.begins, film.long)]
        self.film, self.ticks, self.glyph, self.hand = film, np.array(ticks), glyph, hand
        self.hours, self.bright, self.rest, self.last = hours, bright, rest, None
        if hand is None:
            _, x0, x1, *_ = self._extent(person)
            self.at, self.turned = np.array([(x0 + x1) / 2 + side * 0.27 * self.width, 0.42 * self.height]), 0.0
            self.radius, self.way = 0.30 * self.height, -1
        else:
            self.way = 1 if hand.turned > 0 else -1
            self.at, self.radius, self.turned = np.array(hand.at, float), self.around(hand, self.height), hand.angle

    @staticmethod
    def around(hand, height):
        """How large the glyph is in front of a hand."""
        return float(np.clip(2.0 * hand.size, 0.17 * height, 0.45 * height))

    @staticmethod
    def _gain(room, past, person):
        """How much brighter blue, green and red have to be in a picture of the film, for today's light."""
        now, then, you = (cv2.resize(one, (80, 45), interpolation=cv2.INTER_AREA).astype(np.float32)
                          for one in (room, past, person))
        clear = cv2.dilate(you, np.ones((5, 5))) < 0.1
        ratio = ((now + 4) / (then + 4))[clear if clear.mean() > 0.1 else np.ones_like(clear)]
        return np.clip(np.median(ratio, axis=0), 0.4, 1.7)

    @staticmethod
    def _lit(picture, gain):
        return cv2.LUT(picture, np.clip(np.arange(256)[:, None] * gain, 0, 255).astype(np.uint8)[None])

    @property
    def finished(self):
        return self.clock >= self.seconds + max(0.1, self.rest)

    @property
    def needs_hands(self):
        return self.hand is not None and self.clock < self.GROWS[0] + 0.15

    def behind(self, hands):
        """The glyph follows your hand until it's a lot larger."""
        flats = [hand[3] for hand in (hands or {}).values()]
        near = min(flats, key=self.hand.away, default=None)
        if near is not None and self.hand.away(near) < self.hand.size:
            self.hand.follow(near)

    def step(self, frame, person, dt):
        self.clock += dt
        now = self.clock
        if now >= self.seconds:
            return self.room.copy()
        starts, large = self.GROWS
        grown = float(smoothstep((now - starts) / (large - starts)))
        over = float(smoothstep((now - self.ticks[-1]) / self.FADES))
        self._move(now, dt)
        at = self.at + (np.array([self.width / 2, self.height / 2]) - self.at) * grown
        radius = self.radius * (self.LARGE * self.height / self.radius) ** grown
        picture = self._look_back(frame, now, at, radius, grown, over)
        spell = float(smoothstep((now - starts) / 0.5)) * (1 - over)
        if spell > 0:
            shades = np.arange(256)[:, None] * (1 - spell * (1 - self.TINT))
            picture = cv2.LUT(picture, shades.astype(np.uint8)[None])
        passed = self._passed(now)
        self.bright = min(1.0, self.bright + dt / 0.15)
        light = self.bright * (self.FULL + (self.FAINT - self.FULL) * grown) * (1 + self._flash(now)) * (1 - over)
        self.glyph.draw(picture, at, radius, self.turned + self.way * passed * self.TURNS,
                        self.hours - passed * self.BACK, light, now)
        return picture

    def _move(self, now, dt):
        """The glyph's own place, before it grows. It goes on turning by itself, whatever your hand does now."""
        if self.hand is None:
            return
        soon = 1 - np.exp(-dt / 0.05)  # it doesn't tremble with every picture
        self.at += (self.hand.at - self.at) * soon
        if now < self.GROWS[0]:
            self.radius += (self.around(self.hand, self.height) - self.radius) * soon

    def _passed(self, now):
        """How much of the way back is done: 1 at the last tick. It only ever gets slower, and never stops."""
        return float(np.log1p(now / self.ticks[-1] * (self.SLOWS - 1)) / np.log(self.SLOWS))

    def _flash(self, now):
        """How much brighter it is because of the last tick. The quick ones at the beginning don't do much."""
        i = int(np.searchsorted(self.ticks, now, "right")) - 1
        if i < 1:
            return 0.0
        return self.FLASH * min(1.0, (self.ticks[i] - self.ticks[i - 1]) / 0.4) * np.exp(-(now - self.ticks[i]) / 0.09)

    def _look_back(self, frame, now, at, radius, grown, over):
        """The past, inside the glyph. Outside of it, it's still now."""
        if now <= self.GROWS[0]:
            return frame.copy()
        begins, film = self._passed(self.GROWS[0]), self.film
        left = max(0.0, 1 - (self._passed(now) - begins) / (1 - begins))
        past = self._lit(film.picture(film.begins + left * (film.long - film.begins)),
                         self.gains[0] + left * (self.gains[1] - self.gains[0]))
        if self.last is not None and left > 0:
            past = cv2.addWeighted(past, 1 - self.TRAIL, self.last, self.TRAIL, 0)
        self.last = past
        if over > 0:  # it's already the same, except if nobody was recognised in the film
            past = cv2.addWeighted(past, 1 - over, self.room, over, 0)
        if grown == 1:
            return past.copy()
        inside = np.zeros((self.height // 4, self.width // 4), np.float32)
        cv2.circle(inside, tuple(round(4 * n) for n in at), round(4 * radius * (1 + 0.6 * grown ** 3)), 1.0, -1,
                   shift=4)
        inside = cv2.resize(cv2.GaussianBlur(inside, (0, 0), max(1.0, 0.012 * radius)), (self.width, self.height))
        return cv2.blendLinear(past, frame, inside, 1 - inside)


class Slices(Vanishing):
    """Two quick cuts go right through the picture, like an X. For a moment nothing happens, and you can still move.
    Then it turns out to be only a photo: its four pieces slide off each other and fall, and nobody's behind them."""

    needs_person = False
    CUTS = 0.42, 0.68  # seconds until each blade is halfway through the picture
    SWEEP, FADES = 0.09, 0.15  # seconds that a blade takes to go through it, and until its light is gone
    WIDE, JOLT = 15, 7  # pixels: how wide that light is, and how far the camera is jolted
    LEAN = 0.52, 0.64  # radians that the cuts may lean
    APART = 1.12  # seconds from when it slides apart until the last piece is out of the picture
    WAITS = 0.0, 0.05, 0.13, 0.28  # ...and until the left, right, upper and lower one starts to
    ORDER = 3, 0, 1, 2  # the lower one is the furthest back
    CREEPS, FALLS = 60.0, 1750.0  # pixels a second at first. After a second, it has fallen this much further
    PAPER = (246, 249, 250)

    def __init__(self, room, person, side, falls=1.6, seed=None, rest=0.0, spot=None):
        """It slides apart after `falls` seconds. The cuts cross at `spot`, in pixels, or on your chest."""
        super().__init__(room, person, side, falls + self.APART, seed)
        self.falls, self.rest, self.frozen = falls, rest, None
        self._plan(person, spot)
        self.middles = np.float32([piece.mean(axis=0) for piece in self.pieces])
        self.marks = [self._mark(line) for line in self.lines]
        self.shine = float(np.clip(0.45 + room[::8, ::8].mean() / 150, 0.6, 1))  # paper isn't bright in the dark

    def _plan(self, person, spot):
        """Where the cuts are, the pieces between them, and how each of them moves."""
        size, rng = np.float32([self.width, self.height]), self.rng
        if spot is None:
            _, x0, x1, y0, y1 = self._extent(person)
            spot = (x0 + x1) / 2, y0 + 0.6 * (y1 - y0)
        self.spot = np.clip(np.float32(spot), size * (0.36, 0.48), size * (0.64, 0.68))
        # The first cut goes down to the side that everything moves to, and the second one to the other side
        lean = rng.uniform(*self.LEAN, 2)
        self.ways = np.float32([(self.side * np.cos(lean[0]), np.sin(lean[0])),
                                (-self.side * np.cos(lean[1]), np.sin(lean[1]))])
        self.lines = [self._through(way, self.spot) for way in self.ways]
        left, right = self.ways[np.argsort(self.ways[:, 0])]  # the ways down to each side
        above = np.float32([(-left[1], left[0]), (right[1], -right[0])])  # each cut's side that's further up
        corners = np.float32([(0, 0), (self.width, 0), (self.width, self.height), (0, self.height)])
        self.pieces = [clip(clip(corners, self.spot, one * above[0]), self.spot, other * above[1])
                       for one, other in ((1, -1), (-1, 1), (1, 1), (-1, -1))]
        self.moves = np.float32([left, right, (0, 1), (0, 1)])  # the outer two slide down along the cuts
        self.turns = np.float32([-0.42, 0.42, *rng.choice((-1, 1), 2) * rng.uniform(0.10, 0.22, 2)])
        self.tips = rng.uniform(0.35, 0.75, 4)  # how far each one tips over, in radians

    @property
    def finished(self):
        return self.clock >= self.seconds + max(0.1, self.rest)

    def step(self, frame, person, dt):
        """The next picture. Until it slides apart you can still move, and `person` is never needed."""
        self.clock += dt
        if self.clock >= self.seconds:
            return self.room.copy()
        if self.clock < self.falls:
            return self._cut(frame)
        if self.frozen is None:
            self.frozen = frame.copy()
        return self._fall(self.clock - self.falls)

    def _through(self, way, spot):
        """Both ends of a cut through this spot, a bit outside of the picture."""
        far = [(edge - at) / step for edge, at, step in zip((self.width, self.height), spot, way)]
        far += [-at / step for at, step in zip(spot, way)]
        return spot + np.float32([[max(f for f in far if f < 0) - 60], [min(f for f in far if f > 0) + 60]]) * way

    def _mark(self, line):
        """The pixels of a hairline, and how much of it is in each."""
        mark = np.zeros((self.height, self.width), np.uint8)
        cv2.line(mark, *(tuple(int(n) for n in end) for end in eighths(line)), 255, 1, cv2.LINE_AA, 3)
        spots = np.nonzero(mark)
        return spots, mark[spots][:, None] / np.float32(255)

    def _cut(self, frame):
        """The hairlines that the blades leave, and their light."""
        picture = frame.copy()
        for when, way, (spots, much) in zip(self.CUTS, self.ways, self.marks):
            late = self.clock - when + self.SWEEP / 2
            if late <= 0:
                continue
            if late < 0.12:  # the camera feels it
                x, y = self.JOLT * np.exp(-late / 0.04) * way
                picture = cv2.warpAffine(picture, np.float32([[1, 0, x], [0, 1, y]]), (self.width, self.height),
                                         borderMode=cv2.BORDER_REPLICATE)
            if late >= self.SWEEP:
                picture[spots] = (picture[spots] * (1 - 0.45 * much) + 0.45 * much * 235 * self.shine).astype(np.uint8)
        self._add_light(picture)
        return picture

    def _add_light(self, picture):
        """What the blades look like while they go through it, and shortly afterwards."""
        light = None
        for when, line, way in zip(self.CUTS, self.lines, self.ways):
            head = (self.clock - when) / self.SWEEP + 0.5
            fade = float(1 - smoothstep((head - 1) * self.SWEEP / self.FADES))
            if head > 0 and fade > 0:
                light = np.zeros((self.height // 4, self.width // 4, 3), np.float32) if light is None else light
                self._draw_light(picture, light, line, way, min(1.0, head), max(0.0, 0.8 * head - 0.7), fade)
        if light is None and len(self.sparks):
            light = np.zeros((self.height // 4, self.width // 4, 3), np.float32)
        if light is not None:
            self._glow(picture, light)

    def _draw_light(self, picture, light, line, way, head, tail, fade):
        """A thin blade of light from `tail` to `head`, which are shares of the way through the picture."""
        along = np.linspace(tail, head, 26)[:, None]
        thick = self.WIDE * fade * np.sin(np.pi * np.linspace(0, 1, 26)[:, None] ** 1.5) ** 0.8
        middle, out = line[0] + along * (line[1] - line[0]), np.float32([(-way[1], way[0])])
        shape = np.concatenate([middle + thick / 2 * out, (middle - thick / 2 * out)[::-1]])
        cv2.fillConvexPoly(picture, eighths(shape), (255, 253, 250), cv2.LINE_AA, 3)
        wide = np.concatenate([middle + 1.6 * thick * out, (middle - 1.6 * thick * out)[::-1]]) / 4
        cv2.fillConvexPoly(light, eighths(wide), (190 * fade, 172 * fade, 160 * fade), cv2.LINE_AA, 3)

    def _fall(self, late):
        """The room, and in front of it the pieces of the photo with their shadows."""
        picture = cv2.convertScaleAbs(self.room, alpha=0.72 + 0.28 * float(smoothstep(late / 0.6)))
        for i in self.ORDER:
            self._draw_piece(picture, i, *self._place(i, max(0.0, late - self.WAITS[i])))
        return picture

    def _place(self, i, since):
        """Where the middle of a piece is by then, how far it has turned and tipped over, and its size."""
        at = self.middles[i] + (self.CREEPS * since + self.FALLS * since ** 3) * self.moves[i]
        return at, self.turns[i] * since ** 2, self.tips[i] * since ** 2, 1.0

    def _draw_piece(self, picture, i, at, turned, tipped, size):
        """A piece of paper whose middle is `at`, turned a bit, and tipped over, so that it looks less high."""
        c, s = np.cos(turned), np.sin(turned)
        shape = np.float32([[c, -s * np.cos(tipped)], [s, c * np.cos(tipped)]]) * size
        corners = (self.pieces[i] - self.middles[i]) @ shape.T + at
        low = np.maximum(0, np.floor(corners.min(axis=0)) - 3).astype(int)
        high = np.minimum((self.width, self.height), np.ceil(corners.max(axis=0)) + 34).astype(int)
        if np.any(high - low < 8):
            return
        wide, tall = (int(n) for n in high - low)
        part = picture[low[1]:high[1], low[0]:high[0]]
        shadow = np.zeros((tall // 4 + 1, wide // 4 + 1), np.uint8)
        cv2.fillConvexPoly(shadow, eighths((corners - low + (9, 15)) / 4), 118, cv2.LINE_AA, 3)
        shadow = cv2.resize(cv2.GaussianBlur(shadow, (0, 0), 2.6), (wide, tall), interpolation=cv2.INTER_LINEAR)
        cv2.multiply(part, cv2.merge([cv2.bitwise_not(shadow)] * 3), part, scale=1 / 255)
        move = np.column_stack([shape, at - shape @ self.middles[i] - low]).astype(np.float32)
        tile = cv2.warpAffine(self.frozen, move, (wide, tall), borderMode=cv2.BORDER_REPLICATE)
        if tipped > 0.02:
            tile = cv2.convertScaleAbs(tile, alpha=float(1 - 0.35 * np.sin(tipped)))
        mask = np.zeros((tall, wide), np.uint8)
        cv2.fillConvexPoly(mask, eighths(corners - low), 255, cv2.LINE_8, 3)
        cv2.copyTo(tile, mask, part)
        edge = tuple(self.shine * n for n in self.PAPER)
        cv2.polylines(part, [eighths(corners - low)], True, edge, 3, cv2.LINE_AA, 3)


class Slashes(Slices):
    """Three slashes tear through the picture side by side, the way that your fist went. It's only a photo here too: the
    four strips of it fly apart right away, and nobody's behind them."""

    CUTS = 0.12, 0.10, 0.14  # seconds until each slash is halfway through the picture, from the upper one down
    SWEEP, FADES, WIDE, JOLT = 0.10, 0.20, 13, 16
    GAP, FAN = 0.135, 0.030  # how far apart they are, in picture heights, and by how many radians they spread
    STEEP = 0.17, 0.66  # radians that they go down or up, at least and at most
    APART = 1.0
    WAITS, ORDER = (0.03, 0.01, 0.0, 0.0), (3, 2, 1, 0)  # from the upper strip down
    ALONG = -160, 520, -260, 240  # pixels a second that each strip flies along the slashes...
    AWAY = -330, -150, 120, 330  # ...and away from them
    NEARER = 0.10, 0.45, 0.60, 0.25  # how much larger it gets in a second, because it comes at you
    WEIGHT = 3500.0  # pixels a second that it falls faster, each second
    SPARKS, SPARK = 700, (150, 214, 255)  # a second at the tip of each slash, and their colour
    SHUTTER = 0.022  # seconds that the camera takes for a picture, so each spark is a short line

    def __init__(self, room, person, side, falls=0.27, seed=None, rest=0.0, path=None, face=None):
        """`path` is where your fist was, and where it went, in pixels. `face` are the pixels of your eyes, nose, mouth
        and ears, or None."""
        self.face = face
        super().__init__(room, person, side, falls, seed, rest, path)

    def _plan(self, person, path):
        high, rng = self.height, self.rng
        _, x0, x1, y0, y1 = self._extent(person)
        if path is None:  # from one side to the other then, and down
            path = np.float32([(self.side, -0.5), (-self.side, 0.5)]) + ((x0 + x1) / 2, y0 + 0.65 * (y1 - y0))
        path = np.float32(path)
        way = path[1] - path[0]
        across, down = 1 if way[0] >= 0 else -1, 1 if way[1] >= 0 else -1
        lean = np.clip(np.arctan2(abs(way[1]), abs(way[0])), *self.STEEP) + self.FAN * np.array([-1, 0, 1])
        self.ways = np.float32([(across * np.cos(one), down * np.sin(one)) for one in lean])
        out = np.float32([-across * self.ways[1][1], across * self.ways[1][0]])  # away from them, downwards
        # Your face stays in one piece, or that would be creepy. So this is how far down the upper one has to be
        if self.face is None:
            middle, wide, tall = ((x0 + x1) / 2, y0 + 0.28 * (y1 - y0)), 0.13 * (y1 - y0), 0.25 * (y1 - y0)
        else:
            eyes, mouth = np.mean(self.face[:2], axis=0), np.float32(self.face[3])
            middle, tall = (eyes + mouth) / 2, 1.25 * np.linalg.norm(mouth - eyes)
            wide = max(1.2 * np.linalg.norm(np.subtract(*self.face[:2])), tall)
        chin = np.float32(middle) @ out + np.hypot(wide * out[0], tall * out[1])
        lowest = max(corner @ out for corner in np.float32([(0, high), (self.width, high)])) - 0.13 * high
        gap = float(np.clip((lowest - chin) / 2, 0.09 * high, self.GAP * high))
        at = float(np.clip(path.mean(axis=0) @ out, min(chin + gap, lowest - gap), lowest - gap))
        self.spot = np.float32([self.width / 2, 0])
        self.spot[1] = (at - self.spot[0] * out[0]) / out[1]  # where the middle one crosses the middle of the picture
        spots = [self.spot + (0, n * gap / out[1]) for n in (-1, 0, 1)]
        self.lines = [self._through(one, spot) for one, spot in zip(self.ways, spots)]
        rest, self.pieces = np.float32([(0, 0), (self.width, 0), (self.width, high), (0, high)]), []
        for (x, y), spot in zip(self.ways, spots):
            below = np.float32([-across * y, across * x])
            self.pieces.append(clip(rest, spot, -below))
            rest = clip(rest, spot, below)
        self.pieces.append(rest)
        self.moves = np.float32([along * self.ways[1] + away * out for along, away in zip(self.ALONG, self.AWAY)])
        self.moves *= rng.uniform(0.85, 1.15, (4, 1))
        self.turns = across * np.float32([-0.45, 1.3, -1.1, 0.6]) * rng.uniform(0.8, 1.2, 4)
        self.tips = np.float32([0.6, 1.5, 1.3, 0.9]) * rng.uniform(0.8, 1.2, 4)

    def step(self, frame, person, dt):
        self._strike(dt)
        return super().step(frame, person, dt)

    def _strike(self, dt):
        """Sparks fly off the tips of the slashes."""
        self._move_sparks(dt, 0, 1500)
        rng = self.rng
        for when, line, way in zip(self.CUTS, self.lines, self.ways):
            head = np.clip((np.float32([self.clock, self.clock + dt]) - when) / self.SWEEP + 0.5, 0, 1)
            at = line[0] + rng.uniform(*head, (rng.poisson(self.SPARKS * self.SWEEP * float(head[1] - head[0])), 1)) \
                * (line[1] - line[0])
            at = at[np.all((at > 5) & (at < (self.width - 6, self.height - 6)), axis=1)]
            many = len(at)
            if many:
                fast, aside = rng.gamma(3, 260, many), rng.normal(0, 0.35, many)
                vx, vy = (fast * (np.cos(aside) * one + np.sin(aside) * other)
                          for one, other in zip(way, (-way[1], way[0])))
                self._add_sparks(*at.T, vx, vy, rng.uniform(0.12, 0.42, many), self.SPARK, rng.uniform(0.5, 1, many))

    def _add_light(self, picture):
        s = self.sparks
        if len(s):
            lines = np.stack([s[:, :2] - self.SHUTTER * s[:, 2:4], s[:, :2]], axis=1)
            for line, much in zip(eighths(lines), s[:, 9] * (1 - smoothstep(s[:, 4] / s[:, 5]))):
                if much > 0.15:
                    shade = tuple(float(255 - much * (255 - c)) for c in self.SPARK)
                    cv2.polylines(picture, [line], False, shade, 2 if much > 0.6 else 1, cv2.LINE_AA, 3)
        super()._add_light(picture)

    def _fall(self, late):
        picture = super()._fall(late)
        self._add_light(picture)
        return picture

    def _place(self, i, since):
        fallen = np.float32([0, self.WEIGHT / 2 * since ** 2])
        return (self.middles[i] + self.moves[i] * since + fallen, self.turns[i] * since, self.tips[i] * since,
                1 + self.NEARER[i] * since)


def soften(layer, much):
    """A blur that's quick, however strong it is."""
    few = layer
    while much > 6 and min(few.shape[:2]) > 24:
        few, much = cv2.resize(few, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), much / 2
    few = cv2.GaussianBlur(few, (0, 0), much)
    return few if few.shape == layer.shape else cv2.resize(few, layer.shape[1::-1])


def about(way, angle):
    """Turns things in space about this direction, by an angle in radians. To the right, down and away from the camera
    are positive, so about `AWAY` it's clockwise in the picture."""
    return cv2.Rodrigues(np.float64(way) * angle)[0]


RIGHT, AWAY = (1, 0, 0), (0, 0, 1)


class Card:
    """An ace of spades that's charged with pink light. Both sides are drawn once, and then only turned."""

    TALL, WIDE, BEND = 704, 504, 36  # pixels that it's drawn with, and how round its corners are
    PAPER, INK, PINK = (232, 243, 248), (34, 24, 30), (214, 62, 255)
    FIELD, LINES = (82, 30, 60), (178, 132, 196)  # the colours of its back
    THICK, THIN = 0.012, (2.0, 5.0)  # how thick it is, compared to its height, and in pixels at least and at most.
    # Nobody could see a real one from its edge
    LENS = 1000.0  # how strong the perspective is: pixels that a thing seems large if it's as far as it's large

    def __init__(self):
        covers = self._sheet()
        self.sides = [self._levels(*side, covers) for side in (self._face(), self._back())]
        half = np.float64([self.WIDE / self.TALL, 1]) / 2
        corners, bend = np.float64([(-1, -1), (1, -1), (1, 1), (-1, 1)]), self.BEND / self.TALL
        ways = np.pi + np.pi / 2 * (np.arange(4)[:, None] + np.linspace(0, 1, 5))
        round_ = (corners * (half - bend))[:, None] + bend * np.stack([np.cos(ways), np.sin(ways)], axis=2)
        self.outline = np.concatenate([corners * half, round_.reshape(-1, 2)])  # its corners, and its round edge

    def _face(self):
        """An ace of spades, and where it shines when it's charged."""
        face = np.full((self.TALL, self.WIDE, 3), self.PAPER, np.uint8)
        middle = np.float32([self.WIDE, self.TALL]) / 2
        light = np.zeros((self.TALL, self.WIDE), np.uint8)
        for picture, tone, thick in ((face, self.INK, None), (light, 255, 5)):
            self._spade(picture, middle, 128, 1, tone, thick)
            for way in (1, -1):
                corner = middle - way * (middle - (62, 74))
                self._letter(picture, corner, 34, way, tone, thick)
                self._spade(picture, corner + way * np.float32([0, 84]), 27, way, tone, thick)
        cv2.rectangle(face, (13, 13), (self.WIDE - 14, self.TALL - 14), (196, 208, 214), 2, cv2.LINE_AA)
        return face, light

    def _back(self):
        """A lattice with a flower in the middle. It looks the same if it's turned around or mirrored."""
        back, middle = np.full((self.TALL, self.WIDE, 3), self.PAPER, np.uint8), np.float32([self.WIDE, self.TALL]) / 2
        inside, lattice = np.zeros((2, self.TALL, self.WIDE), np.uint8)
        ends = [((n, n), (self.WIDE - 1 - n, self.TALL - 1 - n)) for n in (34, 48)]
        cv2.rectangle(inside, *ends[1], 255, -1)
        cv2.rectangle(back, *ends[0], self.FIELD, -1)
        for n in range(-14, 15):
            for way in (1, -1):
                line = middle + np.float32([(n * 58, 0)]) + np.float32([(-0.7 * way, -1), (0.7 * way, 1)]) * self.TALL
                cv2.polylines(lattice, [eighths(line)], False, 255, 4, cv2.LINE_AA, 3)
        lattice = cv2.min(lattice, inside)
        for picture, tone, thick in ((lattice, 0, -1), (lattice, 255, 5)):
            cv2.circle(picture, tuple(int(n) for n in eighths(middle)), 112 * 8, tone, thick, cv2.LINE_AA, 3)
        for i in range(8):
            leaf = np.linspace(0, 2 * np.pi, 40, endpoint=False)
            leaf = np.stack([56 + 40 * np.cos(leaf), 17 * np.sin(leaf)], axis=1) @ about(AWAY, i * np.pi / 4)[:2, :2].T
            cv2.polylines(lattice, [eighths(middle + leaf)], True, 255, 5, cv2.LINE_AA, 3)
        cv2.rectangle(lattice, *ends[1], 255, 4, cv2.LINE_AA)
        return mix(back, np.full_like(back, self.LINES), lattice), lattice

    def _levels(self, side, light, covers):
        """One of its sides in more and more sizes, or it would flicker when it's far away."""
        edge = 255 * np.exp(-(cv2.distanceTransform(covers, cv2.DIST_L2, 5) / 26) ** 1.2)
        light = np.clip(cv2.GaussianBlur(light, (0, 0), 7) * 1.7 + light + edge + 78, 0, 255).astype(np.uint8)
        whole = cv2.merge([*cv2.split(cv2.multiply(side, cv2.merge([covers] * 3), scale=1 / 255)), covers])
        levels = [(whole, cv2.min(light, covers))]
        while len(levels[-1][0]) > 100:
            levels.append(tuple(cv2.resize(part, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                                for part in levels[-1]))
        return levels

    def _sheet(self):
        """What it covers, with round corners."""
        covers, bend = np.zeros((self.TALL, self.WIDE), np.uint8), self.BEND
        (left, top), (right, bottom) = (1, 1), (self.WIDE - 2, self.TALL - 2)
        for x in (left + bend, right - bend):
            for y in (top + bend, bottom - bend):
                cv2.circle(covers, (x, y), bend, 255, -1, cv2.LINE_AA)
        cv2.rectangle(covers, (left + bend, top), (right - bend, bottom), 255, -1)
        cv2.rectangle(covers, (left, top + bend), (right, bottom - bend), 255, -1)
        return covers

    @staticmethod
    def _spade(picture, at, size, way, tone, thick):
        t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        leaf = np.stack([16 * np.sin(t) ** 3,
                         13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)], axis=1)
        foot = np.float32([(-.07, .30), (-.10, .62), (-.20, .84), (-.38, .98)])
        foot = np.concatenate([foot, foot[::-1] * (-1, 1)])
        shapes = [eighths(np.float32(at) + way * size * shape) for shape in (leaf * (1, 1.08) / 17 - (0, 0.1), foot)]
        if thick is None:
            for shape in shapes:
                cv2.fillPoly(picture, [shape], tone, cv2.LINE_AA, 3)
        else:
            cv2.polylines(picture, shapes, True, tone, thick, cv2.LINE_AA, 3)

    @staticmethod
    def _letter(picture, at, size, way, tone, thick):
        for line in (((-.62, 1), (0, -1), (.62, 1)), ((-.38, .32), (.38, .32)), ((-.86, 1), (-.38, 1)),
                     ((.38, 1), (.86, 1))):
            cv2.polylines(picture, [eighths(np.float32(at) + way * size * np.float32(line))], False, tone,
                          thick or round(0.26 * size), cv2.LINE_AA, 3)

    def corners(self, at, tall, lies):
        """Where its corners are in the picture, the points of its round edge, and how far away they are: first on its
        face, then on its back. It's this many pixels tall, and `lies` has the directions of its width, of its height
        and through it, as columns."""
        thick = float(np.clip(self.THICK * tall, *self.THIN)) / 2
        spots = np.concatenate([np.insert(self.outline * tall, 2, deep, axis=1) for deep in (-thick, thick)]) @ lies.T
        spots[:, :2] = at + spots[:, :2] / np.maximum(0.2, 1 + spots[:, 2:] / self.LENS)
        return spots

    @staticmethod
    def blurs(before, now):
        """At how many moments it's drawn if it moves this far while the camera looks."""
        far = np.abs(now - before)[:, :2].max()
        return next((many for many, most in ((1, 6), (2, 24), (4, 72), (8, 160)) if far < most), 16)

    def draw(self, picture, shapes, charge, front=None, shows=1.0):
        """`shapes` has its corners for 1, 2, 4, 8 or 16 moments that blur together. `charge` is how much it glows,
        from 0 to 1 and more. `front` is what's in front of it: a mask from 0 to 255, and its corner in the picture."""
        spots, size = np.concatenate(shapes)[:, :2], picture.shape[1::-1]
        low = np.clip(np.floor(spots.min(axis=0)) - 2, 0, size).astype(int)
        end = np.clip(np.ceil(spots.max(axis=0)) + 3, 0, size).astype(int)
        if np.any(end - low < 2):
            return
        size, coarse = tuple(int(n) for n in end - low), min(4, len(shapes))  # a blurred one can be less fine
        few = tuple(-(-n // coarse) for n in size)
        tiles = [self._tile((shape - (*low, 0)) / coarse, few) for shape in shapes]
        while len(tiles) > 1:
            tiles = [[cv2.addWeighted(one, 0.5, other, 0.5, 0) for one, other in zip(*two)]
                     for two in zip(tiles[::2], tiles[1::2])]
        tile, light = tiles[0] if len(shapes) < 16 else (cv2.GaussianBlur(part, (0, 0), 2) for part in tiles[0])
        *colours, covers = cv2.split(tile)
        # If it's turned away it gets less light, and a bit more from above
        through = np.cross(shapes[-1][1] - shapes[-1][0], shapes[-1][3] - shapes[-1][0])
        through *= np.sign(through[2]) / (np.linalg.norm(through) + 1e-9)
        colours = cv2.convertScaleAbs(cv2.merge(colours), alpha=min(1.0, 0.84 + 0.16 * through[2] + 0.10 * through[1]))
        if charge > 0.01:
            shine = cv2.merge([cv2.convertScaleAbs(light, alpha=min(1.6, charge) * tone / 255) for tone in self.PINK])
            white = cv2.convertScaleAbs(cv2.max(light, 94), alpha=0.75 * charge, beta=-70 * charge)
            colours = cv2.add(cv2.convertScaleAbs(colours, alpha=1 - 0.42 * min(1, charge)), shine)
            colours = cv2.min(cv2.add(colours, cv2.merge([white] * 3)), cv2.merge([covers] * 3))
        if coarse > 1:
            colours, covers = (cv2.resize(part, size) for part in (colours, covers))
        if front is not None:
            shown = cv2.bitwise_not(self._in_front(front, low, covers.shape))
            colours = cv2.multiply(colours, cv2.merge([shown] * 3), scale=1 / 255)
            covers = cv2.multiply(covers, shown, scale=1 / 255)
        if shows < 1:
            colours, covers = (cv2.convertScaleAbs(part, alpha=shows) for part in (colours, covers))
        part = picture[low[1]:end[1], low[0]:end[0]]
        cv2.add(cv2.multiply(part, cv2.merge([cv2.bitwise_not(covers)] * 3), scale=1 / 255), colours, dst=part)

    def _tile(self, shape, size):
        """What's seen of it at one moment, in a picture of its own, and where that shines."""
        covers, spots = np.zeros(size[::-1], np.uint8), np.float32(shape[:, :2])
        cv2.fillConvexPoly(covers, cv2.convexHull(eighths(spots)), 255, cv2.LINE_AA, 3)
        across, down = spots[1:3] - spots[[0, 3]], spots[2:4] - spots[[1, 0]]
        wide, tall = (max(np.linalg.norm(side, axis=1).max(), 1e-3) for side in (across, down))
        area = (across.mean(axis=0) * down.mean(axis=0)[::-1] * (1, -1)).sum()  # negative if its back is seen
        if abs(area) < 1.5 * max(wide, tall):  # only its edge
            return [cv2.merge([cv2.convertScaleAbs(covers, alpha=tone / 255) for tone in (*self.PAPER, 255)]), covers]
        sizes = sorted((wide / self.WIDE, tall / self.TALL))
        level = min(np.log2(sizes[1] / sizes[0]) * 0.6, 1.5) - np.log2(sizes[1])  # coarser if it's seen from the side
        levels, spots = self.sides[int(area < 0)], spots[:4] if area > 0 else spots[len(self.outline):][:4]
        whole, light = levels[int(np.clip(level, 0, len(levels) - 1))]
        source = np.float32([(0, 0), (1, 0), (1, 1), (0, 1)]) * np.float32(whole.shape[1::-1])
        move = cv2.getPerspectiveTransform(source, spots)
        whole, light = (cv2.warpPerspective(part, move, size) for part in (whole, light))
        edge = cv2.subtract(covers, cv2.extractChannel(whole, 3))
        whole = cv2.add(whole, cv2.merge([cv2.convertScaleAbs(edge, alpha=tone / 255) for tone in (*self.PAPER, 255)]))
        return [whole, cv2.add(light, edge)]

    @staticmethod
    def _in_front(front, low, size):
        hides, (mask, corner) = np.zeros(size, np.uint8), front
        x, y = (int(n) for n in corner - low)
        left, top = max(0, x), max(0, y)
        right, bottom = min(size[1], x + mask.shape[1]), min(size[0], y + mask.shape[0])
        if right > left and bottom > top:
            hides[top:bottom, left:right] = mask[top - y:bottom - y, left - x:right - x]
        return hides

    def shine(self, picture, corners, charge):
        """The light around it, which also falls on what's near it."""
        corners = corners[:4, :2]
        middle, long = corners.mean(axis=0), max(np.linalg.norm(corners[i] - corners[i - 1]) for i in range(4))
        low = np.maximum(0, (middle - 1.5 * long).astype(int) // 4 * 4)
        end = np.minimum(picture.shape[1::-1], (middle + 1.5 * long).astype(int) // 4 * 4 + 4)
        if np.any(end - low < 16) or charge <= 0.01:
            return
        part = picture[low[1]:end[1], low[0]:end[0]]
        size = part.shape[1::-1]
        small = np.zeros((size[1] // 4, size[0] // 4), np.uint8)
        spots = eighths((corners - low) / 4 - 0.375)
        cv2.fillConvexPoly(small, spots, 255, cv2.LINE_AA, 3)
        cv2.polylines(small, [spots], True, 255, max(1, round(0.025 * long)), cv2.LINE_AA, 3)  # from its edge too
        near, far = (soften(small, float(np.clip(share * long / 4, 0.8, 24))) for share in (0.055, 0.22))
        glow = cv2.addWeighted(near, 0.62 * charge, far, 0.80 * charge, 0)
        # In front of a white wall, light alone couldn't be seen
        left = cv2.merge([cv2.convertScaleAbs(glow, alpha=0.8 * (1 - tone / 300)) for tone in self.PINK])
        glow = cv2.merge([cv2.convertScaleAbs(glow, alpha=tone / 255) for tone in self.PINK])
        cv2.multiply(part, cv2.bitwise_not(cv2.resize(left, size)), dst=part, scale=1 / 255)
        cv2.add(part, cv2.resize(glow, size), dst=part)


class HeldCard:
    """The card between your fingertips, in the picture that others see before you leave. It gets charged there. When it
    appears it faces the camera, and from then on it turns exactly like your hand, also until its edge or its back is
    seen. In a throw your hand is often too quick to be recognised. Then the card flies on until the throw is certain."""

    SIZE = 1280, 720  # pixels, of the whole picture
    TALL, BELOW = 0.098, 0.24  # metres that it's tall, and how much of it is below your fingertips
    SETTLES = 0.25  # seconds after it has appeared until it's fixed to your hand
    EASES, SPINS = (0.35, 0.85), 14.0  # which share of the way it turns in each picture, if that's short or long, so
    # that it's steady, but not late. And how many radians in a second at most
    POPS, GLOWS, GOES = 0.15, 0.9, 0.14  # seconds until it's there, until it's charged, and until it's gone again
    QUICK = 3.0  # palm lengths a second. If your hand is faster and your fingers seem folded, they're mistaken
    DRIFTS, FAST, EDGE = 0.08, 9.0, 0.07  # seconds until it's a third as fast without your hand, how many times its
    # own length it flies in a second then at most, and how close to the edge
    LOST = 0.22, 0.40  # seconds without your hand until it goes away: if that was moving, and if it only turned

    def __init__(self, card):
        self.card = card
        self.reset()

    def reset(self):
        self.at = self.when = self.seen = self.front = self.shape = self.hand = None
        self.there = self.charge = 0.0

    def follow(self, when, since, hand=None):
        """`since` is when the card appeared, or None if there isn't one now. `hand` is what's seen of the hand now."""
        dt = 0.0 if self.when is None else min(0.1, when - self.when)
        self.when, self.front = when, None
        if since is not None:
            self.charge = float(smoothstep((when - since - 0.1) / self.GLOWS))
            if hand is not None and (hand.holds or self._moves(hand) < self.QUICK):
                self._hold(hand, dt, when - since)
                self.seen, self.front = when, hand.flat if hand.together else hand.fits
            self.hand = hand or self.hand
        if self.at is None:
            return
        if self.seen < when:
            self.at = self.at + self.speed * dt
            self.speed = self.speed * np.exp(-dt / self.DRIFTS)
            if since is not None:
                self.at = np.clip(self.at, np.multiply(self.EDGE, self.SIZE), np.multiply(1 - self.EDGE, self.SIZE))
        still = np.linalg.norm(self.speed) < self.tall
        stays = since is not None and when - self.seen < self.LOST[int(still)]
        self.there = float(np.clip(self.there + dt * (1 / self.POPS if stays else -1 / self.GOES), 0, 1))
        if since is None and self.there == 0:
            self.reset()

    def _moves(self, hand):
        """How fast, in palm lengths a second."""
        if self.hand is None or hand.when <= self.hand.when:
            return 0.0
        return np.linalg.norm(hand.at - self.hand.at) / hand.size / (hand.when - self.hand.when)

    def _hold(self, hand, dt, since):
        tips, lies = self._place(hand)
        tall, before = self.TALL * hand.steady, self.at
        if before is None or since < self.SETTLES:
            self.fixed = lies.T @ self._facing(lies[:, 1])
        lies = lies @ self.fixed
        if before is None:
            self.lies, self.tall, self.speed = lies, tall, np.zeros(2)
        else:
            way = cv2.Rodrigues(lies @ self.lies.T)[0].ravel()
            far = np.linalg.norm(way) + 1e-9
            share = 1 - (1 - np.clip(far / 0.5, *self.EASES)) ** (30 * dt)
            self.lies = about(way / far, min(share * far, self.SPINS * dt)) @ self.lies
            self.tall += 0.35 * (tall - self.tall)
        self.at = tips - (0.5 - self.BELOW) * self.tall * self.lies[:2, 1]
        if before is not None:
            far = np.linalg.norm(self.at - before)
            self.at = before + float(np.clip(far / (0.06 * hand.size), 0.35, 1)) * (self.at - before)
            if dt > 0:
                self.speed = 0.5 * self.speed + 0.5 * (self.at - before) / dt
                self.speed *= min(1.0, self.FAST * self.tall / (np.linalg.norm(self.speed) + 1e-6))

    @staticmethod
    def _place(hand):
        """Where your fingertips are, and how your hand lies. If your fingers are seen well, they show exactly which way
        the card points in the picture, unless it's towards the camera."""
        if not hand.together:
            return hand.fits[[8, 12]].mean(axis=0), hand.lies
        (x, y), down = hand.flat[[5, 9]].mean(axis=0) - hand.tips, hand.lies[:2, 1]
        off = np.arctan2(down[0] * y - down[1] * x, down @ (x, y))
        return hand.tips, about(AWAY, off * float(smoothstep((np.linalg.norm(down) - 0.35) / 0.35))) @ hand.lies

    @staticmethod
    def _facing(down):
        """How a card lies that points along your fingers and faces the camera as far as that lets it."""
        beside = np.float64([down[1], -down[0], 0]) if np.hypot(*down[:2]) > 1e-3 else np.float64([1, 0, 0])
        beside /= np.linalg.norm(beside)
        behind = np.cross(beside, down)
        return np.stack([beside, np.cross(behind, beside), behind], axis=1)

    @property
    def turn(self):
        """How far it's turned clockwise in the picture."""
        return float(np.arctan2(-self.lies[0, 1], self.lies[1, 1]))

    def draw(self, frame):
        if self.at is None or self.there <= 0.01:
            self.shape = None
            return frame
        picture, shows = frame.copy(), float(smoothstep(self.there))
        tall = self.tall * (0.55 + 0.45 * shows)
        before, self.shape = self.shape, self.card.corners(self.at, tall, self.lies)
        before = self.shape if before is None else (before + self.shape) / 2
        many = self.card.blurs(before, self.shape)
        shapes = [before + (self.shape - before) * (i + 1) / many for i in range(many)]
        self.card.shine(picture, self.shape, self.charge * shows)
        # The card is between both fingers, so one of them is in front of it: if its back is seen, the other one
        front = None if self.front is None else one_finger(frame, self.front, 8 if self.lies[2, 2] > 0 else 12)
        self.card.draw(picture, shapes, self.charge, front, shows)
        return picture


class CardThrow(Vanishing):
    """A charged card leaves your hand, flies at the camera and bursts into light. When that fades, nobody's there.
    It flies like a real one, only slower, so that it can be seen: almost edge-on, it spins around its middle like a
    frisbee, always equally fast. Because the air lifts its front edge, it also rolls over to one side."""

    needs_person = False
    HITS, FADES = 0.60, 0.95  # seconds until it hits the camera, and from then until the last light has gone
    LARGE, HALF = 2500, 240  # pixels that it's tall when it hits, and halfway at least, if your hand is far away
    SPINS = 3.0  # how often it turns around until it hits
    ROLLS = 1.0  # after this share of its way it's halfway to standing on its edge. A real one takes 0.24 seconds
    OPEN, STANDS = np.radians(27), 0.80  # how far from edge-on it is, and from which share of the time on it stands
    # up, so that it hits the camera with its face
    FLICK = 0.16  # seconds until it lies in the air, and not like in your hand any more
    SWERVE, SHUTTER, TRAIL = 0.05, 0.5 / 30, 0.17  # shares of the picture, and seconds
    REACHES = 0.86  # after this share of the time it's in the middle
    BITS, SCRAPS = 150, 26

    def __init__(self, room, person, side, hits=HITS, held=None, rest=0.0, seed=None):
        """`held` is the card in your hand."""
        super().__init__(room, person, side, hits + self.FADES, seed)
        self.hits, self.rest, self.card = hits, rest, held.card if held else Card()
        self.middle = np.float64([self.width, self.height]) / 2
        if held and held.at is not None:
            self.at, tall, turn, lies = held.at, held.tall, held.turn, held.lies
            self.speed, self.charge, self.there = held.speed, held.charge, held.there
        else:  # you've only clicked a button to see it
            self.at, tall, turn, lies = self.middle * (1 + 0.36 * side, 1.1), 0.15 * self.height, 0.0, np.eye(3)
            self.speed, self.charge, self.there = np.zeros(2), 1.0, 0.0
        self.first, self.last = 1 / max(30.0, tall), 720 / (self.LARGE * self.height)
        half = (self.first - 720 / (self.HALF * self.height)) / (self.first - self.last)
        self.hurries = 2 * np.log(half / (1 - half)) if half > 0.501 else 0.0
        self.bank = float(np.clip(turn, -0.7, 0.7))
        self.turn, self.flick = turn - self.bank, np.zeros(3)
        self.flick = cv2.Rodrigues(lies @ self._lies(0.0).T)[0].ravel()
        self.work = [self._rays, self._flash, self._bits]  # one at a time, so that no picture takes long

    @property
    def finished(self):
        return self.clock >= self.seconds + max(0.1, self.rest)

    def _lies(self, t):
        """The directions of its width, of its height and through it. Seen from above, a right hand spins it clockwise.
        That's on the left side of the picture, and then its left edge rises."""
        u = float(np.clip(t / self.hits, 0, 1))
        rolls = -self.side * np.pi / 2 + (self.bank + self.side * np.pi / 2) * 0.5 ** (u / self.ROLLS)
        opens = self.OPEN + (np.pi / 2 - self.OPEN) * float(smoothstep((u - self.STANDS) / (1 - self.STANDS)))
        spins = self.turn + self.side * 2 * np.pi * self.SPINS * u
        flies = about(AWAY, rolls) @ about(RIGHT, np.pi / 2 - opens) @ about(AWAY, spins)
        return cv2.Rodrigues(self.flick * (1 - float(smoothstep(t / self.FLICK))))[0] @ flies

    def _tall(self, u):
        """It comes at a constant speed, so it grows faster and faster. From far away it's quicker at first."""
        if self.hurries:
            u = (1 - np.exp(-self.hurries * u)) / (1 - np.exp(-self.hurries))
        return 1 / (self.first + (self.last - self.first) * u)

    def _where(self, t):
        """Its middle at a moment, and how tall it is."""
        u = float(np.clip(t / self.hits, 0, 1))
        there = min(1.0, u / self.REACHES)
        way = (self.middle - self.at) / (np.linalg.norm(self.middle - self.at) + 1e-6)
        at = self.at + (self.middle - self.at) * float(smoothstep(there))
        at = at + np.float64([way[1], -way[0]]) * self.side * self.SWERVE * self.width * np.sin(np.pi * there)
        # At first it goes on like in your hand
        at = at + self.speed * HeldCard.DRIFTS * (1 - np.exp(-t / HeldCard.DRIFTS)) * (1 - float(smoothstep(there)))
        return at, self._tall(u)

    def _corners(self, t):
        return self.card.corners(*self._where(max(0.0, t)), self._lies(max(0.0, t)))

    def step(self, frame, person, dt):
        self.clock += dt
        if self.clock >= self.seconds:
            return self.room.copy()
        while self.work:
            self.work.pop(0)()
            if self.clock < self.hits:
                break
        if self.clock >= self.hits:
            return self._burst(self.clock - self.hits, dt)
        picture, shows = frame.copy(), min(1.0, self.there + self.clock / 0.1)
        if self._where(self.clock)[1] < 1.5 * self.height:  # later it's hidden behind the card
            self._trail(picture)
        shape, before = self._corners(self.clock), self._corners(self.clock - self.SHUTTER)
        many = self.card.blurs(before, shape)
        shapes = [self._corners(self.clock - self.SHUTTER * (1 - (i + 1) / many)) for i in range(many)]
        charge = self.charge + (1.35 - self.charge) * float(smoothstep(self.clock / self.hits))
        self.card.shine(picture, shape, charge * shows)
        self.card.draw(picture, shapes, charge, shows=shows)
        return picture

    def _trail(self, picture):
        light = np.zeros((self.height // 4, self.width // 4), np.uint8)
        times = np.linspace(max(0.0, self.clock - self.TRAIL), self.clock, 9)
        ways = [self._where(t) for t in times]
        for t, (one, tall), (other, _) in zip(times, ways, ways[1:]):
            fresh = max(0.0, 1 - (self.clock - t) / self.TRAIL)
            thick = max(1, round(0.42 * tall * (0.35 + 0.65 * fresh) / 4))
            cv2.line(light, *(tuple(int(n) for n in eighths(at / 4)) for at in (one, other)), int(150 * fresh ** 1.5),
                     thick, cv2.LINE_AA, 3)
        light = soften(light, 1.2 + 0.009 * ways[-1][1])
        light = cv2.merge([cv2.convertScaleAbs(light, alpha=tone / 255) for tone in Card.PINK])
        cv2.add(picture, cv2.resize(light, (self.width, self.height)), dst=picture)

    def _rays(self):
        y, x = np.mgrid[:self.height // 4, :self.width // 4].astype(np.float32)
        x, y = x * 4 - self.middle[0], y * 4 - self.middle[1]
        self.far, way = np.hypot(x, y) / self.height, np.arctan2(y, x)
        rays = np.zeros(720, np.float32)
        for many, share in ((26, 1.0), (64, 0.8), (150, 0.5)):
            knots = self.rng.random(many).astype(np.float32)
            rays += share * np.interp(np.arange(720) * many / 720, np.arange(many + 1), np.append(knots, knots[0]))
        rays = np.clip((rays - 1.0) / 0.9, 0, 1) ** 1.4
        self.rays = rays[((way + np.pi) * 359.9 / np.pi).astype(int) % 720]

    def _flash(self):
        """White in the middle and pink around it. Then it's all pink."""
        white = np.exp(-(self.far / 0.62) ** 2)[..., None]
        self.flash = [cv2.resize(np.uint8(np.float32(edge) * (1 - white) + np.float32(middle) * white),
                                 (self.width, self.height))
                      for edge, middle in (((240, 140, 255), (255, 246, 255)), ((226, 70, 250), (246, 150, 255)))]

    def _away(self, many):
        """This many ways out of the middle."""
        way = self.rng.uniform(0, 2 * np.pi, many)
        return np.stack([np.cos(way), np.sin(way)], axis=1)

    def _bits(self):
        rng, tall, n = self.rng, self.height, self.BITS
        ways, speed = self._away(n), tall * rng.gamma(2.2, 0.45, (n, 1))
        spots = self.middle + rng.normal(0, 0.05 * tall, (n, 2)) + 0.10 * speed * ways
        colours = np.float32([Card.PINK]) * rng.uniform(0.7, 1.0, (n, 1)) + rng.uniform(0, 60, (n, 1))
        self._add_sparks(*spots.T, *(speed * ways).T, rng.uniform(0.45, 0.9, n), np.minimum(255, colours),
                         rng.uniform(0.5, 1.0, n))
        n = self.SCRAPS  # of the card
        ways, corners = self._away(n), np.arange(4) * np.pi / 2 + rng.uniform(-0.45, 0.45, (n, 4))
        self.places = self.middle + ways * tall * rng.uniform(0.05, 0.35, (n, 1))
        self.speeds = ways * tall * rng.uniform(0.5, 2.0, (n, 1))
        self.turns, self.flips = rng.uniform(0, 2 * np.pi, (2, n))
        self.spins, self.tumbles = rng.uniform(-9, 9, n), rng.uniform(5, 14, n)
        self.shapes = np.stack([np.cos(corners), np.sin(corners)], axis=2) * rng.uniform(0.6, 1.1, (n, 4, 1))
        self.shapes *= tall * rng.uniform(0.013, 0.038, (n, 1, 1))
        self.tones = [Card.INK if one < 0.18 else Card.PAPER for one in rng.random(n)]

    def _burst(self, t, dt):
        fades = 1 - float(smoothstep((t - 0.55 * self.FADES) / (0.42 * self.FADES)))
        picture = self.room.copy()
        # A ring of light that runs outwards, and rays
        ring = 0.12 + 1.35 * (1 - np.exp(-t / 0.24))
        light = 210 * np.exp(-((self.far - ring) / (0.05 + 0.25 * t)) ** 2) * np.exp(-t / 0.22)
        light += 235 * self.rays * np.exp(-(self.far / (0.35 + 2.2 * t)) ** 2) * np.exp(-t / 0.20)
        light += 200 * np.exp(-(self.far / 0.5) ** 2) * np.exp(-t / 0.18)
        light = np.clip(light * fades, 0, 255).astype(np.uint8)
        light = np.float32(cv2.merge([cv2.convertScaleAbs(light, alpha=tone / 255) for tone in Card.PINK]))
        self.sparks[:, 2:4] *= np.exp(-2.6 * dt)
        self._move_sparks(dt, 60.0, gravity=260.0)
        self._scraps(picture, dt, fades)
        self._glow(picture, light)
        cover = 1 - float(smoothstep((t - 0.06) / 0.42))
        if cover > 0.004:
            pink = float(smoothstep((t - 0.03) / 0.20))
            flash = cv2.addWeighted(self.flash[0], 1 - pink, self.flash[1], pink, 0)
            picture = cv2.addWeighted(flash, cover, picture, 1 - cover, 0)
        return picture

    def _scraps(self, picture, dt, fades):
        """The card is in pieces, and they burn up."""
        self.speeds *= np.exp(-2.8 * dt)
        self.speeds[:, 1] += 0.72 * self.height * dt
        self.places += self.speeds * dt
        self.turns += self.spins * dt
        self.flips += self.tumbles * dt
        if fades < 0.03:
            return
        for at, turn, flip, shape, own in zip(self.places, self.turns, self.flips, self.shapes, self.tones):
            c, s = np.cos(turn), np.sin(turn)
            shape = shape * (1, np.cos(flip)) * (0.35 + 0.65 * fades) @ np.float64([(c, s), (-s, c)])
            bright = fades * (0.72 + 0.28 * abs(np.cos(flip)))
            tone = [int(bright * one + (1 - fades) * pink) for one, pink in zip(own, Card.PINK)]
            cv2.fillConvexPoly(picture, eighths(at + shape), tone, cv2.LINE_AA, 3)
            cv2.polylines(picture, [eighths(at + shape)], True, Card.PINK, 2, cv2.LINE_AA, 3)


def unit(way):
    return way / (np.linalg.norm(way) + 1e-9)


class Flower:
    """A small white flower. It's modelled in space, so that it can be seen from any side: first a closed bud on a stem
    with two leaves, and then it opens."""

    PETALS, FINE = 5, 2  # it's drawn this many times larger first, so that its edges are smooth
    INSIDE, OUTSIDE, BASE = (250, 247, 253), (222, 200, 250), (128, 220, 206)  # blue, green and red of its petals
    GREEN, STEM, YELLOW, THREAD = (62, 138, 92), (58, 124, 96), (40, 188, 250), (150, 226, 214)
    LIGHT = unit(np.array((-0.42, -0.70, -0.58)))  # where it comes from: the left, above, and the camera
    LEAVES = (1, 5), (-1, 8)  # their side, and after how many of the 12 parts of its stem

    def __init__(self, seed=None):
        rng, n = np.random.default_rng(seed), self.PETALS
        self.turns = 2 * np.pi * np.arange(n) / n + rng.normal(0, 0.07, n)
        self.sizes, self.waves = 1 + rng.normal(0, 0.04, n), rng.uniform(0, 2 * np.pi, n)
        # The yellow dots in the middle, evenly like the seeds of a sunflower
        self.around, self.far = 2.4 * np.arange(13) + rng.normal(0, 0.2, 13), np.sqrt((np.arange(13) + 0.5) / 13)

    @staticmethod
    def bends(out, sway=0.0):
        """Where its stem goes if it's 1 long: first `out` (to the right, down, and away from the camera), then up."""
        out = unit(out)
        return 0.45 * out, 0.42 * out + 0.62 * unit(np.array((0.10 + sway, -1.0, -0.42)))

    def draw(self, picture, root, out, size, tall, opened, sway=0.0, there=1.0, light=1.0, hides=()):
        """Draws it into the picture, growing out at `root`. `size` is how long its stem gets in pixels, `tall` how
        much of it there is, and `opened` how far its bud is open, both from 0 to 1. `hides` are what can be in front
        of it: points in space, seen from `root`, and how thick the line between them is."""
        if tall <= 0.02 or there <= 0.01:
            return
        t = np.linspace(0, 1, 13)[:, None]
        knee, end = (size * tall * one for one in self.bends(out, sway))
        stem = 2 * t * (1 - t) * knee + t * t * end
        axis = unit(unit(end - knee) - (0, 0, 0.75 * opened))  # the blossom looks at the camera
        across = unit(np.cross(axis, (0.2, 0.1, 1.0)))
        frame = np.stack([across, np.cross(axis, across), axis])
        long = 0.50 * size * (0.35 + 0.65 * min(1.0, 1.1 * tall)) * (0.62 + 0.38 * opened)  # each petal
        faces = [*self._stem(stem, size * (0.5 + 0.5 * tall)), *self._leaves(stem, size, tall)]
        for i in range(self.PETALS):
            mine = float(smoothstep(1.2 * opened - 0.05 * i))
            petal = self._petal(self.turns[i], (58 - 26 * mine, -64 + 156 * mine), self.sizes[i], 0.40, self.waves[i],
                                thick=1 + 0.025 * i)
            faces.append(self._faces(petal @ frame * long + end, self.OUTSIDE, self.INSIDE, self.BASE, 0.10))
            green = self._petal(self.turns[i] + 0.6, (66 + 16 * mine, -6 + 120 * mine), 0.40, 0.11, points=(6, 3),
                                notch=0, thick=1.06)
            faces.append(self._faces(green @ frame * long + end - 0.02 * long * axis, self.GREEN))
        corners, colours = (np.concatenate(both) for both in zip(*faces))
        self._paint(picture, np.float64(root), corners, np.clip(light * colours, 0, 255),
                    self._threads(frame, long, end, opened), long, there, light, hides)

    @staticmethod
    def _petal(turn, leans, long, wide, wave=0.0, points=(9, 7), thick=1.0, notch=0.05, tip=0.46):
        """Its points in space: to two sides, and along the blossom's axis. It `leans` away from that by these degrees
        at its beginning and at its end."""
        s = np.sin(np.linspace(0, np.pi / 2, points[0])) ** 1.3  # closer together at the round end
        lean, steps = np.radians(leans[0] + (leans[1] - leans[0]) * s), long * np.diff(s)
        away, high = (np.concatenate([[0], np.cumsum((one[1:] + one[:-1]) / 2 * steps)])
                      for one in (np.sin(lean), np.cos(lean)))
        across = np.linspace(-1, 1, points[1])
        half = wide * np.where(s > 1 - tip, np.sqrt(np.maximum(0, 1 - ((s - 1 + tip) / tip) ** 2)),
                               0.22 + 0.78 * smoothstep(s / (1 - tip)))
        bent = np.arctan2(half, np.maximum(away, 0.09))[:, None] * across + turn
        shorter = 1 - notch * np.exp(-(across / 0.25) ** 2) * s[:, None] ** 4
        radius = (0.05 + away[:, None]) * thick * shorter
        up = high[:, None] * shorter + 0.03 * long * np.sin(3 * across + wave) * s[:, None] ** 2
        return np.stack([radius * np.cos(bent), radius * np.sin(bent), up], axis=2)

    def _faces(self, points, colour, inner=None, base=None, rim=0.0):
        """The four corners of each piece of a surface in space, and its colour in this light."""
        a, b, c, d = points[:-1, :-1], points[1:, :-1], points[1:, 1:], points[:-1, 1:]
        across = np.cross(c - a, d - b)
        across /= np.linalg.norm(across, axis=2, keepdims=True) + 1e-9
        light = 0.74 + 0.30 * np.abs(across @ self.LIGHT) - 0.12 * (1 - np.abs(across[..., 2]))
        light[:, [0, -1]] -= rim  # or the petals couldn't be told apart
        light[-1] -= rim
        colour = np.broadcast_to(np.float32(colour), across.shape)
        if inner is not None:  # the side that's inside of the bud has another colour
            colour = np.where((across[..., 2] < 0)[..., None], np.float32(inner), colour)
        if base is not None:
            low = np.clip(1.25 - 3.4 * (np.arange(len(a)) + 0.5) / len(a), 0, 1)[:, None, None]
            colour = colour * (1 - low) + np.float32(base) * low
        return np.stack([a, b, c, d], axis=2).reshape(-1, 4, 3), (colour * light[..., None]).reshape(-1, 3)

    def _stem(self, points, size):
        """Three strips beside each other, and the one that's further away from the light is darker."""
        wide = size * np.linspace(0.040, 0.026, len(points))[:, None]
        along = np.gradient(points, axis=0)
        beside = np.stack([along[:, 1], -along[:, 0], 0 * along[:, 0]], axis=1)
        beside /= np.linalg.norm(beside, axis=1, keepdims=True) + 1e-9
        for low, high, light in ((-1, -0.2, 1.18), (-0.2, 0.45, 0.95), (0.45, 1, 0.66)):
            one, other = points + low * wide * beside, points + high * wide * beside
            corners = np.stack([one[:-1], one[1:], other[1:], other[:-1]], axis=1)
            yield corners, np.full((len(corners), 3), np.float32(self.STEM) * light)

    def _leaves(self, stem, size, tall):
        for side, at in self.LEAVES:
            grown = float(smoothstep((tall - 0.30 - 0.04 * at) / 0.4))
            if grown > 0.05:
                way = unit(np.array((0.85 * side, -0.40, -0.35 * side)))
                flat = unit(np.cross(way, (0.15 * side, 0.6, -0.8)))
                leaf = self._petal(0, (88, 96), 1.0, 0.24, points=(8, 5), notch=0, tip=0.62)
                x, y = leaf[..., 0], leaf[..., 1]
                leaf = np.stack([x, y, -0.35 * np.abs(y) - 0.22 * x * x], axis=2)  # it hangs down a bit
                leaf = leaf @ np.stack([way, flat, np.cross(way, flat)])
                yield self._faces(0.36 * size * grown * leaf + stem[at], self.GREEN)

    def _threads(self, frame, long, end, opened):
        """The yellow dots in the middle: where their threads begin, and where each one ends."""
        there = float(smoothstep((opened - 0.35) / 0.4))
        if not there:
            return None
        lean = np.radians(8 + 46 * self.far * opened)
        ends = np.stack([np.sin(lean) * np.cos(self.around), np.sin(lean) * np.sin(self.around), np.cos(lean)], axis=1)
        ends *= 0.34 * there * (0.8 + 0.2 * self.far)[:, None]
        return end + 0.05 * long * frame[2:], end + ends @ frame * long

    def _paint(self, picture, root, corners, colours, threads, long, there, light, hides):
        flat = corners[..., :2] + root
        low = np.maximum(np.int32(np.floor(flat.min(axis=(0, 1)))) - 3, 0)
        high = np.minimum(np.int32(np.ceil(flat.max(axis=(0, 1)))) + 3, picture.shape[1::-1])
        if (high - low).min() < 4:
            return
        canvas = np.zeros((*(self.FINE * (high - low))[::-1], 4), np.uint8)
        places, many = eighths(self.FINE * (flat - low)), len(colours)
        colours = np.column_stack([colours, np.full(many, 255)]).tolist()
        deep = np.concatenate([corners[..., 2].mean(axis=1), [part[:, 2].mean() for part, _ in hides],
                               [] if threads is None else [threads[1][:, 2].mean() - 0.1 * long]])
        for i in np.argsort(-deep):  # what's further away first
            if i < many:
                cv2.fillConvexPoly(canvas, places[i], colours[i], cv2.LINE_8, 3)
            elif i < many + len(hides):  # there it's behind your hand
                part, thick = hides[i - many]
                part = eighths(self.FINE * (part[:, :2] + root - low))
                if len(part) > 2:
                    cv2.fillConvexPoly(canvas, part, (0, 0, 0, 0), cv2.LINE_8, 3)
                cv2.polylines(canvas, [part], len(part) > 2, (0, 0, 0, 0), max(1, round(self.FINE * thick)),
                              cv2.LINE_8, 3)
            else:
                self._dots(canvas, *(self.FINE * (one[:, :2] + root - low) for one in threads),
                           self.FINE * long, light)
        canvas = cv2.resize(cv2.blur(canvas, (3, 3)), (high - low).tolist(), interpolation=cv2.INTER_AREA)
        canvas = canvas if there >= 1 else cv2.convertScaleAbs(canvas, alpha=there)
        part, rest = picture[low[1]:high[1], low[0]:high[0]], cv2.bitwise_not(cv2.merge([canvas[..., 3]] * 3))
        part[:] = cv2.add(cv2.multiply(part, rest, scale=1 / 255), canvas[..., :3])

    def _dots(self, canvas, start, ends, long, light):
        thread, shade, yellow = ([much * light * tone for tone in colour] + [255] for much, colour in
                                 ((1, self.THREAD), (0.72, self.YELLOW), (1, self.YELLOW)))
        for one in ends:
            cv2.line(canvas, *(eighths(at).tolist() for at in (start[0], one)), thread, max(1, int(0.022 * long)),
                     cv2.LINE_8, 3)
        for one in ends:
            cv2.circle(canvas, eighths(one).tolist(), int(8 * 0.040 * long), shade, -1, cv2.LINE_8, 3)
            cv2.circle(canvas, eighths(one - 0.012 * long).tolist(), int(8 * 0.028 * long), yellow, -1, cv2.LINE_8, 3)


class HeldFlower:
    """The flower that grows out of your hand while it opens, in the picture that others see before you leave. It's on
    the side of your hand that can be seen, and where your fingers are in front of it, they hide it."""

    TALL = 1.35  # palm lengths that its stem gets long
    LOST, WILTS, HURRIES = 0.2, 0.3, 0.2  # seconds that it waits for your hand, until it's gone after that, and until
    # it's fully grown at least
    FOLLOWS, TURNS = 0.04, 0.14  # seconds until it has mostly followed your hand, and until it has turned with it
    SURE = 0.25  # the other side of your hand must be this much easier to see, or it stays on this one
    FINGERS = (1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)
    PALM = [0, 1, 5, 9, 13, 17]
    THICK = 0.30, 0.27, 0.23  # palm lengths, for each part of a finger

    def __init__(self, flower):
        self.flower = flower
        self.reset()

    def reset(self):
        self.when = self.seen = self.at = None
        self.grown = self.sway = 0.0

    def follow(self, when, hand):
        """`hand` is what's known of the one that opens now, or None."""
        dt = 0.0 if self.when is None else min(0.1, when - self.when)
        self.when = when
        if hand is not None:
            self.seen = when
            self.grown += float(np.clip(hand.grown - self.grown, -dt / self.WILTS, dt / self.HURRIES))
        elif self.seen is not None and when - self.seen > self.LOST:
            self.grown = max(0.0, self.grown - dt / self.WILTS)
        if self.grown == 0:
            self.at = None
        elif hand is not None:
            self._hold(hand, dt)

    def _hold(self, hand, dt):
        lies = hand.points - hand.points[self.PALM].mean(axis=0)
        deep = lies[:, 2] * hand.size / np.linalg.norm(hand.points[9] - hand.points[0])
        out = self._side(hand.points)
        if self.at is None:
            self.at, self.size, self.out, self.deep, self.speed = hand.at, hand.size, out, deep, 0.0
        near, turn, before = 1 - np.exp(-dt / self.FOLLOWS), 1 - np.exp(-dt / self.TURNS), self.at
        self.at = self.at + near * (hand.at - self.at)
        self.size += turn * (hand.size - self.size)
        self.out = unit(self.out + turn * (out - self.out))
        self.deep = self.deep + max(near, 0.5) * (deep - self.deep)
        if dt:  # it bends a little when your hand moves, and in the air
            self.speed += turn * ((self.at - before)[0] / dt / self.size - self.speed)
        self.sway = 0.05 * np.sin(1.9 * self.when) - float(np.clip(0.16 * self.speed, -0.4, 0.4))
        self.parts = np.column_stack([hand.flat, self.deep])

    def _side(self, points):
        """The direction that the palm or the back of your hand faces: the one towards the camera, or the upper one."""
        across = unit(np.cross(points[5] - points[0], points[17] - points[0]))
        seen = across @ (0, -0.9, -1.0)
        if self.at is not None and abs(seen) < self.SURE:
            seen = across @ self.out
        return across if seen > 0 else -across

    @property
    def root(self):
        """Where it grows out of your skin, and not out of the middle of your hand."""
        return self.at + 0.10 * self.size * self.out[:2]

    @property
    def top(self):
        """Where its blossom is."""
        return self.root + self.TALL * self.size * self.flower.bends(self.out, self.sway)[1][:2]

    def draw(self, frame, there=1.0):
        if self.grown <= 0:
            return frame
        picture, root = frame.copy(), self.root
        light = np.percentile(frame[::16, ::16].max(axis=2), 92) / 235  # it's as bright as your room
        spots, hides = self.parts - (*root, 0.10 * self.size * self.out[2]), []
        for finger in self.FINGERS:
            for one, other, thick in zip(finger, finger[1:], self.THICK):  # its side that's closer to the camera
                hides.append((spots[[one, other]] - (0, 0, 0.08 * self.size), thick * self.size))
        hides.append((spots[self.PALM], 0.20 * self.size))
        self.flower.draw(picture, root, self.out, self.TALL * self.size, float(smoothstep(self.grown / 0.75 + 0.12)),
                         float(smoothstep((self.grown - 0.42) / 0.58)), self.sway, there,
                         float(np.clip(0.50 + 0.55 * light, 0.66, 1.0)), hides)
        return picture


class Branches:
    """Woven branches in layers, each growing over the ones before it. For every pixel of a layer there's its colour,
    how much the branch covers there, and when it has grown there."""

    LAYERS, ALL = 6, 240  # after this many steps it's closed

    def __init__(self, folder):
        self.layers = []
        for i in range(self.LAYERS):
            colour, more = (cv2.imdecode(np.fromfile(folder / f"{i}.{kind}", np.uint8), cv2.IMREAD_COLOR)
                            for kind in ("jpg", "png"))
            self.layers.append((colour, more[..., 0].copy(), more[..., 1].copy()))


class Nest(Vanishing):
    """Branches grow in from all sides, first behind you and then around you, and weave together until you're inside of
    a nest. Only little glowing seeds give light in there, and the first ones fly out of the flower in your hand. Then
    the branches pull back, and your chair is empty."""

    CLOSES = 2.0  # seconds until it's closed
    OPENS, GONE, FADES = 0.45, 1.25, 0.55  # seconds from then until it opens, until the branches are gone, and after
    # that until the last light has gone out
    SMALL = 320, 180  # pixels of the pictures for light and shadows
    SOFT = 5  # steps in which a pixel appears
    SHADE, BRIGHT, INSIDE, MOST = 0.55, 1.0, 0.62, 1.6  # how dark the shadows are, how bright the wood is at first,
    # and when it's closed, and how bright at most beside a light
    SEEDS, FIRST = 52, 14  # how many there are, and how many of them come out of the flower
    CORE, HALO = (190, 250, 255), (42, 122, 160)  # blue, green and red of a seed, and of the light around it
    SIZES = (1.5, 9), (2.1, 14), (2.9, 21)  # pixels, of both

    def __init__(self, room, person, side, closes=CLOSES, rest=0.0, wood=None, flower=None, seed=None):
        """`flower` is the one in your hand, if there is one."""
        super().__init__(room, person, side, closes + self.GONE + self.FADES, seed)
        self.closes, self.rest, self.flower = closes, rest, flower
        size, mirrored = (self.width, self.height), self.rng.random() < 0.5
        self.layers = [[cv2.flip(one, 1) if mirrored else one for one in
                        (one if one.shape[1::-1] == size else cv2.resize(one, size) for one in layer)]
                       for layer in wood.layers]
        self.first = [int(when.min()) for _, _, when in self.layers]
        self.canvas, self.steps = np.zeros_like(room), None
        self.you = np.zeros(self.SMALL[::-1], np.float32)
        x, y = np.meshgrid(*(np.linspace(-1, 1, n, dtype=np.float32) for n in self.SMALL))
        self.middle = 1 - np.minimum(1, np.hypot(x, y))
        self._sow()

    @property
    def finished(self):
        return self.clock >= self.seconds + max(0.0, self.rest)

    @property
    def needs_person(self):
        return self.clock < 0.8 * self.closes  # later there's nothing left to see of you

    def _sow(self):
        """The seeds: where and when each one appears, how it drifts, how large it is, and how it flickers."""
        n, many, rng = self.SEEDS, self.FIRST, self.rng
        self.at = np.stack([rng.uniform(0.04, 0.96, n) * self.width, rng.uniform(0.10, 1.0, n) * self.height], axis=1)
        self.born = rng.uniform(0.25, 1.0, n) * self.closes
        self.drift = np.stack([rng.normal(0, 14, n), rng.uniform(-46, -14, n)], axis=1)
        if self.flower is not None:
            self.at[:many] = self.flower.top + rng.normal(0, 0.10 * self.flower.size, (many, 2))
            self.born[:many] = rng.uniform(0.02, 0.45, many)
            self.drift[:many] = np.stack([rng.normal(0, 210, many), rng.uniform(-330, 60, many)], axis=1)
        self.large, self.phase = rng.choice(len(self.SIZES), n, p=(0.45, 0.35, 0.20)), rng.uniform(0, 2 * np.pi, n)
        self.ends = self.closes + self.GONE + rng.uniform(-0.45, self.FADES, n)
        self.lamps = []
        for core, halo in self.SIZES:
            y, x = np.mgrid[-2.4 * halo:2.4 * halo + 1, -2.4 * halo:2.4 * halo + 1].astype(np.float32)
            far = (x * x + y * y)[..., None]
            lamp = np.exp(-far / (0.77 * halo ** 2)) * np.float32(self.HALO)
            self.lamps.append(np.uint8(np.minimum(255, lamp + np.exp(-far / (2 * core ** 2)) * np.float32(self.CORE))))
        y, x = np.mgrid[-24:25, -24:25].astype(np.float32)
        self.shine = np.exp(-(x * x + y * y) / 180)

    def _grown(self, t):
        """How far it has grown, from 0 to 1. It gets quicker, and it pulls back faster than it came."""
        opens = self.closes + self.OPENS
        if t < opens:
            u = min(1.0, t / self.closes)
            return 1.03 * (0.62 * u + 0.38 * u ** 2.2)
        return 1.0 - 1.03 * min(1.0, (t - opens) / (self.GONE - self.OPENS)) ** 1.4

    def step(self, frame, person, dt):
        self.clock += dt
        t = self.clock
        if t >= self.seconds:
            return self.room.copy()
        if person is not None and t < self.closes:
            self.you = cv2.resize(person, self.SMALL, interpolation=cv2.INTER_AREA)
        picture, grown, lit = (frame if t < self.closes else self.room).copy(), self._grown(t), self._lit(t)
        if self.flower is not None and t < 0.5:
            picture = self.flower.draw(picture, 1 - float(smoothstep((t - 0.08) / 0.40)))
        if grown > 0:
            picture = self._weave(picture, grown, lit)
        for at, large, much in lit:
            place, lamp = self._overlap(picture, self.lamps[large], at)
            if place is not None:
                place[:] = cv2.add(place, cv2.convertScaleAbs(lamp, alpha=much))
        return picture

    def _lit(self, t):
        """Every seed that can be seen now: where, how large, and how bright."""
        age = np.maximum(t - self.born, 0)
        much = np.minimum(age / 0.25, 1) * np.clip((self.ends - t) / 0.4, 0, 1)
        much *= 0.78 + 0.22 * np.sin(self.phase + 6 * t)
        at = self.at + self.drift * (0.47 * (1 - np.exp(-1.6 * age)) + 0.25 * age)[:, None]  # it slows down
        at[:, 0] += 9 * np.sin(self.phase + 1.7 * t)
        return [(at[i], self.large[i], float(much[i])) for i in np.nonzero(much > 0.02)[0]]

    @staticmethod
    def _overlap(picture, patch, at):
        """The part of the picture that this square patch covers with its middle there, and which part of it does."""
        x, y = (int(round(n)) - len(patch) // 2 for n in at)
        left, right = max(0, x), min(picture.shape[1], x + len(patch))
        top, bottom = max(0, y), min(picture.shape[0], y + len(patch))
        if left >= right or top >= bottom:
            return None, None
        return picture[top:bottom, left:right], patch[top - y:bottom - y, left - x:right - x]

    def _weave(self, picture, grown, lit):
        """The branches as far as they've grown, with their shadows, around you and behind you."""
        steps = grown * Branches.ALL
        if steps != self.steps:  # they stay the same as long as the nest is closed
            self._grow(steps)
        shut = float(smoothstep((grown - 0.45) / 0.5))
        light = np.full(self.SMALL[::-1], self.BRIGHT + (self.INSIDE - self.BRIGHT) * shut, np.float32)
        for at, large, much in lit:
            place, shine = self._overlap(light, self.shine, at * self.SMALL / (self.width, self.height))
            if place is not None:
                place += (0.16 + 0.12 * large) * much * shine
        dark = 1 - 0.985 * smoothstep((grown - 0.52 - 0.32 * self.middle) / 0.20)  # it gets dark between them
        wood, rest = (cv2.resize(np.uint8(one), (self.width, self.height)) for one in
                      (np.minimum(light / self.MOST, 1) * self.light, dark * self.dim))
        wood = cv2.multiply(wood, self.cover, scale=1 / 255)
        rest = cv2.multiply(rest, cv2.bitwise_not(self.cover), scale=1 / 255)
        return cv2.add(cv2.multiply(self.canvas, cv2.merge([wood] * 3), scale=self.MOST / 255),
                       cv2.multiply(picture, cv2.merge([rest] * 3), scale=1 / 255))

    def _grow(self, steps):
        """`cover` is how much of the picture the branches hide, `light` how much light gets to them, and `dim` how
        much gets past them."""
        self.steps, self.cover = steps, np.zeros((self.height, self.width), np.uint8)
        self.light, self.dim = (np.full(self.SMALL[::-1], 255, np.uint8) for _ in range(2))
        table = np.uint8(255 * np.clip((steps - np.arange(256)) / self.SOFT, 0, 1))
        free = np.uint8(255 * (1 - np.clip(1.2 * self.you, 0, 1) * (self.clock < self.closes)))
        for i, (colour, covers, when) in enumerate(self.layers):
            if steps <= self.first[i]:
                continue
            there = cv2.multiply(cv2.LUT(when, table), covers, scale=1 / 255)
            if i == 0:  # these ones are behind you
                there = cv2.multiply(there, cv2.resize(free, (self.width, self.height)), scale=1 / 255)
            small = cv2.resize(there, self.SMALL, interpolation=cv2.INTER_AREA)
            shade = cv2.warpAffine(cv2.blur(cv2.blur(small, (9, 9)), (9, 9)), np.float32([[1, 0, 2], [0, 1, 5]]),
                                   self.SMALL)
            shade = cv2.multiply(shade, free, scale=1 / 255) if i == 0 else shade
            shade = cv2.bitwise_not(cv2.convertScaleAbs(shade, alpha=self.SHADE))
            self.dim = cv2.multiply(self.dim, shade, scale=1 / 255)
            self.light = cv2.max(cv2.multiply(self.light, shade, scale=1 / 255), small)
            cv2.copyTo(colour, there, self.canvas)
            self.cover = cv2.max(self.cover, there)
