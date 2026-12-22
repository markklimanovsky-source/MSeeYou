"""The visuals: remembering the empty room, and the ways a person can disappear into it."""
import cv2
import numpy as np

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
        self.visible = visible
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

    def mismatch(self, frame, person):
        """Average difference from the stored room. High means the camera has been moved."""
        relit = self._relit(self.picture.astype(np.uint8), frame, person)
        if not np.any(self.visible):
            return 0.0
        return float(np.mean(cv2.mean(cv2.absdiff(relit, frame), self.visible)[:3]))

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

    def __init__(self, room, person, side, seconds, seed=None):
        """`room` is the empty background. `side` is -1 or +1: which way things move."""
        self.room, self.side, self.seconds = room, side, seconds
        self.height, self.width = room.shape[:2]
        self.rng = np.random.default_rng(seed)
        self.clock = 0.0

    def _noise(self, *cells):
        total = np.zeros((self.height, self.width), np.float32)
        weight = 1.0
        for n in cells:
            grid = self.rng.random((n * 9 // 16 + 2, n + 2), dtype=np.float32)
            total += weight * cv2.resize(grid, (self.width, self.height),
                                         interpolation=cv2.INTER_CUBIC)
            weight *= 0.55
        return total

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
        self.sparks = np.zeros((0, 8), np.float32)  # x y vx vy age life gold brightness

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
        self._rise(dt)
        if now < 1 or len(self.sparks):
            self._glow(picture, light)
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
        new = np.zeros((n, 8), np.float32)
        new[:, 0], new[:, 1] = xs[pick] * 4, ys[pick] * 4
        new[:, 2], new[:, 3] = rng.normal(0, 45, n) + 25 * self.side, -rng.uniform(30, 190, n)
        new[:, 5] = rng.uniform(0.25, 0.85, n)
        new[:, 6], new[:, 7] = rng.random(n) < 0.35, rng.uniform(0.4, 1.0, n)
        self.sparks = np.concatenate([self.sparks, new])

    def _rise(self, dt):
        s = self.sparks
        s[:, 4] += dt
        s = s[(s[:, 4] < s[:, 5]) & (s[:, 0] > 4) & (s[:, 0] < self.width - 5) & (s[:, 1] > 4)
              & (s[:, 1] < self.height - 5)]
        s[:, 0:2] += s[:, 2:4] * dt
        s[:, 2] += self.rng.normal(0, 260, len(s)) * dt
        self.sparks = s[(s[:, 0] > 4) & (s[:, 0] < self.width - 5) & (s[:, 1] > 4)]

    def _glow(self, picture, light):
        """Add the light and the sparks, with a soft bloom around them."""
        colour = self.GREEN * 0.85 + self.GOLD * 0.15
        layer = light[..., None] * colour
        s = self.sparks
        if len(s):
            fade = (s[:, 7] * (1 - smoothstep(s[:, 4] / s[:, 5])))[:, None]
            shade = (self.GREEN + (self.GOLD - self.GREEN) * s[:, 6:7]) * fade
            np.add.at(layer, (s[:, 1].astype(int) // 4, s[:, 0].astype(int) // 4), 0.8 * shade)
        bloom = cv2.GaussianBlur(layer, (0, 0), 6) * 0.8 + cv2.GaussianBlur(layer, (0, 0), 1) * 0.8
        bloom = cv2.resize(np.clip(bloom, 0, 255).astype(np.uint8), (self.width, self.height),
                           interpolation=cv2.INTER_LINEAR)
        cv2.add(picture, bloom, picture)
        if len(s):  # a bright point in the middle of each spark
            size = np.where(s[:, 7] > 0.75, 2, 1)
            for oy in range(2):
                for ox in range(2):
                    on = size > max(ox, oy)
                    at = s[on, 1].astype(int) + oy, s[on, 0].astype(int) + ox
                    lit = picture[at] + 0.6 * shade[on] + 110 * fade[on]
                    picture[at] = np.minimum(255, lit).astype(np.uint8)
