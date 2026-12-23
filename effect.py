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

    needs_person = True  # in each step, where you are in the picture
    needs_face = False  # ...and where your face is, with `aim`
    behind = still = None  # the picture without you, and you, once you're cut out
    hands = ()  # the pixels where your hands were, first the one that made the gesture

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


class OpticBlast(Vanishing):
    """Your eyes light up and a red beam bursts out of them, down past the edge of the picture. Then
    it swings up right into the camera, which sees nothing else any more, and you're gone."""

    needs_person, needs_face = False, True  # you're there until the light covers everything
    SWING = 0.65  # seconds it takes from the edge to the camera
    BLIND = 0.15  # seconds that its middle shines right into the camera
    AFTER = 0.55  # seconds in which the last light fades
    WHITE, PINK, RED = (np.float32(c) for c in ([250, 240, 255], [215, 120, 255], [38, 26, 250]))

    def __init__(self, room, person, side, fires=0.4, ends=2.6, seed=None, rest=0.0, face=None):
        """The beam fires at `fires` seconds. At `ends` it has filled the picture, and you're gone."""
        super().__init__(room, person, side, ends + self.AFTER, seed)
        self.fires, self.ends, self.rest = fires, ends, rest
        _, x0, x1, y0, _ = self._extent(person)
        if x1 <= x0:
            x0, x1, y0 = 0.3 * self.width, 0.7 * self.width, 0.2 * self.height
        apart, middle = 0.11 * (x1 - x0), (x0 + x1) / 2  # a guess, for when your face isn't found
        eyes = y0 + 1.9 * apart
        self.face = np.float32([(middle - apart / 2, eyes), (middle + apart / 2, eyes),
                                (middle, eyes + 0.6 * apart)])
        self.found = False
        self.aim(face)
        self.y, self.x = (np.mgrid[0:self.height // 4, 0:self.width // 4] * 4 + 2).astype(np.float32)
        cloud = np.tile(self.rng.random((1, 512), dtype=np.float32), 3)  # so that its ends fit
        self.cloud = cv2.GaussianBlur(cloud, (0, 0), 3)[0, 512:1024]
        self.cloud = (self.cloud - self.cloud.mean()) / self.cloud.std()

    def aim(self, face):
        """Follow your eyes. `face` has the pixels of both eyes and the nose first, or is None."""
        if face is not None:
            face = np.float32(face[:3])
            self.face = self.face + 0.6 * (face - self.face) if self.found else face
            self.found = True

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
            dark = 0.25 * glow + 0.20 * firing  # everything else gets darker, and red
            picture = cv2.multiply(picture, (1 - 1.3 * dark, 1 - 1.3 * dark, 1 - 0.5 * dark, 0))
            self._eyes(picture, glow)
            if firing > 0:
                self._beam(picture, firing)
                self._throw(dt)
        self._move_sparks(dt, jitter=200, gravity=160)
        if len(self.sparks):
            self._glow(picture, np.zeros((self.height // 4, self.width // 4, 3), np.float32))
        after = t - self.ends  # the white of the beam cools down to red
        flash = 0.0 if after < 0 else 1 - float(smoothstep(after / self.AFTER))
        if flash > 0.01:
            cool = float(np.clip(1 - after / (0.6 * self.AFTER), 0, 1)) ** 1.5
            light = np.full_like(picture, (self.RED + cool * (self.WHITE - self.RED)).astype(np.uint8))
            picture = cv2.addWeighted(picture, 1 - flash, light, flash, 0)
        shake = (7 * float(np.exp(-max(0.0, t - self.fires) / 0.5)) + 8 * self._swung()) \
            * (self.fires < t < self.ends)
        if shake > 0.6:
            dx, dy = self.rng.uniform(-shake, shake, 2)
            picture = cv2.warpAffine(picture, np.float32([[1, 0, dx], [0, 1, dy]]),
                                     (self.width, self.height), borderMode=cv2.BORDER_REPLICATE)
        return picture

    def _size(self):
        return max(24.0, float(np.linalg.norm(self.face[1] - self.face[0])))

    def _eyes(self, picture, glow):
        """The light in your eyes, which joins up into one line, like his visor."""
        size, middle = self._size(), self.face[:2].mean(axis=0)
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
        layer = np.clip(light + halo, 0, 1)[..., None] * self.RED \
            + np.clip(light - 0.45, 0, 1)[..., None] * (self.WHITE - self.RED)
        part = picture[y0:y1, x0:x1]
        layer = cv2.resize(np.clip(layer, 0, 255).astype(np.uint8), (x1 - x0, y1 - y0))
        cv2.add(part, layer, part)

    def _swung(self):
        """How far the beam has turned: 0 is down, 1 is with its middle right at the camera."""
        start = self.ends - self.BLIND - self.SWING
        return float(np.clip((self.clock - start) / self.SWING, 0, 1)) ** 1.2

    def _heading(self):
        """The direction of the beam in the picture: down, and a bit to where your nose points."""
        turned = (self.face[2][0] - self.face[:2, 0].mean()) / self._size()
        way = np.float32([1.2 * np.clip(turned, -0.5, 0.5), 1])
        return way / np.linalg.norm(way)

    @staticmethod
    def _disc(ahead, side, past):
        """A beam in perspective is a row of discs that look larger the closer they are. `past` is how
        far from the camera it goes by, as seen at your distance. For each pixel, this finds the disc
        that covers it best (1 is at your eye, 0 at the camera) and how far from its middle it is."""
        ahead = ahead + past
        disc = np.clip(ahead * past / (ahead * ahead + side * side + 1e-3), 0, 1)
        return disc, cv2.sqrt((ahead * disc - past) ** 2 + (side * disc) ** 2)

    def _beam(self, picture, firing):
        """A white strip from each eye, in one red glow. Once a beam goes by the camera at less than
        its own radius, the camera is inside it. At the end that's true for the strips as well, so
        they fill the picture, and it isn't over before that."""
        size, swung, heading = self._size(), self._swung(), self._heading()
        middle = self.face[:2].mean(axis=0)
        radius = float(max(60.0, 1.45 * size) * (0.6 + 0.4 * firing) * (1 + 0.03 * np.sin(self.clock * 31)))
        far = 1.2 * self.width  # it looks twice as large when it's twice as close, at a steady pace
        past = float(far * (0.02 * radius / far) ** swung)
        part = np.s_[:]
        if past > 4 * radius:  # until it opens up, there's nothing far above your head
            above = int(np.clip((middle[1] - 4 * size) / 4, 0, self.height // 4 - 1))
            part, picture = np.s_[above:], picture[above * 4:]
        x, y = self.x[part] - float(middle[0]), self.y[part] - float(middle[1])
        hx, hy = float(heading[0]), float(heading[1])
        ahead, side = x * hx + y * hy, y * hx - x * hy
        disc, across = self._disc(ahead, side, past)
        across, side = across / radius, side * disc
        strip = None
        for eye in self.face[:2] - middle:
            forward, aside = float(eye @ heading), float(eye[1] * hx - eye[0] * hy)
            _, away = self._disc(ahead - forward, side / np.maximum(disc, 1e-3) - aside, past)
            strip = away if strip is None else np.minimum(strip, away)
        strip = strip / radius
        # Fine threads in the red, which race along the beam
        thread = self.cloud[(side / radius * 90).astype(np.int32) & 511]
        rush = self.cloud[(ahead * 0.12 - self.clock * 700 + 40 * thread).astype(np.int32) & 511]
        shown = np.clip((firing * 1.3 * self.width - ahead) / 90, 0, 1)
        red = shown * cv2.exp(-(across * across) ** 2)
        # You show through it near your eyes, until it turns towards the camera
        thick = 0.40 + 0.52 * smoothstep(ahead / (1.8 * size))
        solid = red * (thick + (1 - thick) * swung)
        core = (strip / (0.11 + 0.009 * rush * (1 - swung))) ** 2
        white, pink = shown * cv2.exp(-core * core), shown * cv2.exp(-(strip / 0.22) ** 2)
        for eye in self.face[:2] - middle:
            white = np.maximum(white, 1.2 * firing * cv2.exp(
                -((x - float(eye[0])) ** 2 + (y - float(eye[1])) ** 2) / (0.28 * size) ** 2))
        line = cv2.exp(-(y / (0.035 * size + 2)) ** 2) * np.clip(1 - np.abs(x) / (4.4 * size), 0, 1)
        white = np.clip(white + 0.45 * firing * line * (1 - swung), 0, 1)
        light = np.clip(1 + (0.05 * thread + 0.04 * rush) * (1 - white), 0.6, 1.3)
        colour = (self.RED * light[..., None] * (1 - pink[..., None]) + self.PINK * pink[..., None])
        colour += white[..., None] * (self.WHITE - colour)
        solid = np.maximum(solid, np.clip(np.maximum(white, 0.9 * pink), 0, 1))
        glow = shown * cv2.exp(-1.3 * across) * (1 - solid) * 0.8
        layer = colour * solid[..., None] + glow[..., None] * self.RED
        size = picture.shape[1::-1]
        layer = cv2.resize(np.clip(layer, 0, 255).astype(np.uint8), size, interpolation=cv2.INTER_LINEAR)
        dim = cv2.merge([cv2.resize(((1 - solid) * 255).astype(np.uint8), size)] * 3)
        picture[:] = cv2.add(cv2.multiply(picture, dim, scale=1 / 255), layer)

    def _throw(self, dt):
        """Embers that fly along with the beam. The last ones are still falling when you're gone."""
        n = self.rng.poisson((240 + 900 * (self.clock > self.ends - 0.3)) * dt)
        if n:
            rng, size, heading = self.rng, self._size(), self._heading()
            at = self.face[:2].mean(axis=0) + heading * rng.uniform(0.3 * size, 0.8 * self.height, (n, 1))
            at += rng.normal(0, 1.1 * size + 0.25 * self.height * self._swung(), (n, 2))
            at = at[((at > 5) & (at < (self.width - 6, self.height - 6))).all(axis=1)]
            n = len(at)
            speed = heading * rng.uniform(30, 500, (n, 1)) + rng.normal(0, 90, (n, 2))
            hot = rng.random((n, 1)) ** 2
            self._add_sparks(at[:, 0], at[:, 1], speed[:, 0], speed[:, 1], rng.uniform(0.3, 0.9, n),
                             np.float32([30, 60, 255]) + hot * np.float32([90, 150, 0]),
                             rng.uniform(0.4, 1.0, n))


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

    WIDE, HIGH = 480, 270  # the glass is worked out in a smaller picture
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
        if self.order is None:
            self._plan()
        if person is not self.latest:
            self._notice(frame, person)
        front = 1.15 * (self.clock - self.starts) / self.SPREAD
        glass = cv2.LUT(self.order, np.clip((front - self.LEVELS) * 2550, 0, 255).astype(np.uint8))
        picture = self._behind(frame, glass, float(smoothstep((front - 0.2) / 0.9)))
        self._cast(picture, glass, front)
        return picture

    def _plan(self):
        """When each part of you turns to glass, from 0 to 255: the nearer to a hand, the sooner."""
        solid, x0, x1, y0, y1 = self._extent(self.person)
        starts = np.float32(self.hands) * self.WIDE / self.width if len(self.hands) \
            else [(x0 + part * (x1 - x0), y0 + 0.75 * (y1 - y0)) for part in (0.12, 0.88)]
        self.rows, self.columns = np.mgrid[:self.HIGH, :self.WIDE].astype(np.float32)
        away = np.min([cv2.magnitude(self.columns - float(x), self.rows - float(y)) for x, y in starts], axis=0)
        rough = cv2.resize(self.rng.random((5, 8), np.float32), (self.WIDE, self.HIGH), interpolation=cv2.INTER_CUBIC)
        self.order = cv2.convertScaleAbs(self._evenly(away / self.HIGH + 0.12 * rough, solid), alpha=255)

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

    def _behind(self, frame, glass, settle):
        """The empty room where you're glass already, and still the webcam elsewhere."""
        if settle >= 1:
            return self.room.copy()
        around = cv2.dilate(cv2.convertScaleAbs(self.person, alpha=400), np.ones((9, 9), np.uint8))
        gone = cv2.add(cv2.multiply(glass, around, scale=1 / 255),
                       cv2.convertScaleAbs(around, alpha=-settle, beta=255 * settle))  # what's around you
        gone = cv2.resize(cv2.blur(gone, (5, 5)), (self.width, self.height))
        return self._mix(frame, self.room, gone)

    @staticmethod
    def _mix(under, over, share):
        """`over` covers this share of `under`, from 0 to 255."""
        share = cv2.cvtColor(share, cv2.COLOR_GRAY2BGR)
        return cv2.add(cv2.multiply(over, share, scale=1 / 255),
                       cv2.multiply(under, cv2.bitwise_not(share), scale=1 / 255))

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
            seen = self._mix(picture[box], seen, cover)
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


class Rocks(Vanishing):
    """The punch stops you in place. Orange plates of rock spread over you from your hands, until they crack
    and all of it comes down, out of the picture."""

    SPREAD = 0.50  # seconds until all of you is rock
    FALL = 1.0  # seconds from when it breaks until the last piece is out of the picture
    WEIGHT = 2600.0  # pixels a second that a falling piece gets faster, each second
    PIECES = 64
    MARGIN = 10  # pixels that the rock can be larger than you
    DARK, BRIGHT = np.float32([30, 74, 160]), np.float32([84, 158, 240])
    DUST = 150, 178, 204

    def __init__(self, room, person, side, starts=0.05, breaks=0.9, seed=None, rest=0.0, face=None):
        """The rock starts to spread at `starts` seconds and breaks at `breaks`. `face` has the pixels of the
        eyes, nose, mouth and ears."""
        super().__init__(room, person, side, breaks + self.FALL, seed)
        self.starts, self.breaks, self.rest, self.person, self.face = starts, breaks, rest, person, face
        self.work, self.pieces, self.stones, self.rock = [], [], (), None
        self.waits = np.full(256, np.inf, np.float32)  # how long after it breaks each piece starts to fall

    @property
    def finished(self):
        return self.clock >= self.seconds + max(0.1, self.rest)

    def step(self, frame, person, dt):
        """The next picture. `person` is only needed until the rock starts to spread."""
        self.clock += dt
        if self.clock < self.starts:
            self.person = self.person if person is None else person
            return frame
        if self.needs_person:
            self._cut_out(frame, self.person if person is None else person)
            self.needs_person, self.frozen = False, frame
            self.lit = float(np.clip(0.5 + frame[::8, ::8].mean() / 220, 0.6, 1.0))  # darker in a dark room
            if self.still is not None:
                self.work = [self._carve, self._break_up, self._stir]
        elif self.work:  # one after the other, so the picture doesn't stop for long
            self.work.pop(0)()
        if self.clock >= self.seconds:
            return self.room.copy()
        while self.work and self.clock > self.breaks - 0.2:
            self.work.pop(0)()
        spread = (self.clock - self.starts) / self.SPREAD
        settle = float(smoothstep(1.2 * (self.clock - self.breaks) / self.FALL))
        around = float(smoothstep((spread - 0.3) / 0.7))  # where your edges stick out of the rock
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
        """Divide you into plates, and work out how they look."""
        x, y, w, h = self.box
        left, top = max(0, x - self.MARGIN), max(0, y - self.MARGIN)
        w, h = min(self.width, x + w + self.MARGIN) - left, min(self.height, y + h + self.MARGIN) - top
        solid = np.zeros((h, w), np.float32)
        solid[y - top:y - top + self.box[3], x - left:x - left + self.box[2]] = self.still[1]
        w, h = w // 2 * 2, h // 2 * 2
        self.place = left, top, w, h
        size = w // 2, h // 2  # it's worked out at half the size
        solid = cv2.resize(solid[:h, :w], size, interpolation=cv2.INTER_AREA)
        body = cv2.dilate((solid > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8))
        gap = float(np.clip(np.sqrt(np.count_nonzero(body)) / 13, 9, 30))  # from plate to plate
        seeds = self._seeds(size, gap)
        spots = np.ones(size[::-1], np.uint8)
        spots[seeds[:, 1], seeds[:, 0]] = 0
        plates = cv2.distanceTransformWithLabels(spots, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
        self.seeds = np.zeros((len(seeds) + 1, 2), np.float32)
        self.seeds[plates[seeds[:, 1], seeds[:, 0]]] = seeds
        rows, columns = np.mgrid[:size[1], :size[0]].astype(np.float32)
        wobble = [cv2.resize(self.rng.uniform(-1, 1, (round(size[1] / gap * 2) + 2, round(size[0] / gap * 2) + 2))
                             .astype(np.float32), size, interpolation=cv2.INTER_CUBIC) for _ in range(2)]
        plates = cv2.remap(plates.astype(np.uint16), columns + 0.16 * gap * wobble[0],
                           rows + 0.16 * gap * wobble[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        self.plates = cv2.medianBlur(plates, 5)  # each spot goes to whichever plate has most around it

        crack = np.zeros(size[::-1], np.uint8)
        crack[:, 1:] |= self.plates[:, 1:] != self.plates[:, :-1]
        crack[1:] |= self.plates[1:] != self.plates[:-1]
        deep = cv2.GaussianBlur(cv2.distanceTransform(1 - crack, cv2.DIST_L2, 3), (0, 0), 0.8)
        grain = cv2.GaussianBlur(self.rng.normal(0, 1, size[::-1]).astype(np.float32), (0, 0), 1.1)
        height = 1 - (1 - np.clip(deep / (0.30 * gap), 0, 1)) ** 2 + 0.22 * grain
        right, below = (cv2.Sobel(height, cv2.CV_32F, *way, ksize=3, scale=1 / 8) for way in ((1, 0), (0, 1)))
        light = 0.52 + 0.42 * np.clip(0.30 * gap * (0.55 * right + 0.83 * below), -1, 1)  # from the top left
        light += self.rng.normal(0, 0.085, len(self.seeds)).astype(np.float32)[self.plates]
        light = light * self._features(self.frozen[top:top + h, left:left + w], solid, size)
        edge = cv2.distanceTransform(body, cv2.DIST_L2, 3)
        light *= 0.62 + 0.38 * np.clip(edge / (0.45 * gap), 0, 1)  # you're round
        if self.face is not None:
            around, eyes, there = self._look(size)
            light *= around

        shades = np.linspace(0, 1.6, 256)[:, None]
        shades = self.DARK * shades * 1.7 + (self.BRIGHT - self.DARK) * np.clip(shades * 1.5 - 0.35, 0, 1.25)
        shades = np.clip(self.lit * shades, 0, 255).astype(np.uint8)[:, None]

        def rock(width):
            shade = light * (0.12 + 0.88 * smoothstep(deep / width))
            colour = cv2.applyColorMap(cv2.convertScaleAbs(shade, alpha=255 / 1.6), shades)
            return cv2.resize(colour, (w, h), interpolation=cv2.INTER_CUBIC)
        self.rock, self.cracked = rock(0.07 * gap + 0.6), rock(0.24 * gap + 1.2)
        if self.face is not None:  # they close when it cracks
            there = cv2.cvtColor(there, cv2.COLOR_GRAY2BGR)
            self.rock = cv2.add(cv2.multiply(self.rock, cv2.bitwise_not(there), scale=1 / 255),
                                cv2.multiply(eyes, there, scale=1 / 255))
        self.shape = cv2.resize(cv2.GaussianBlur(body * 255, (3, 3), 0), (w, h), interpolation=cv2.INTER_LINEAR)

        # The nearer a plate is to your hands, the sooner it's there
        starts = (np.float32(self.hands) - (left, top)) / 2 if len(self.hands) else np.float32([(size[0] / 2, size[1])])
        away = np.min([np.hypot(*(self.seeds - start).T) for start in starts], axis=0)
        inside = np.zeros(len(self.seeds), bool)
        inside[np.unique(self.plates[body > 0])] = True
        self.turns = 0.85 * away / max(1.0, away[inside].max()) + self.rng.uniform(0, 0.12, len(away))
        self.inside = inside

    def _seeds(self, size, gap):
        """The middles of the plates: about as far from each other everywhere, but smaller ones in your face."""
        fine = 0.8 * gap
        spots = np.stack(np.meshgrid(np.arange(0, size[0] / fine + 1), np.arange(0, size[1] / fine + 1)), -1)
        spots = fine * (spots.reshape(-1, 2) + self.rng.uniform(-0.5, 0.5, (spots.shape[0] * spots.shape[1], 2)))
        spots = np.unique(np.round(spots).astype(int), axis=0)
        spots = spots[np.all((spots >= 0) & (spots < size), axis=1)]
        spots = self.rng.permutation(spots) if len(spots) else np.int64([(size[0] // 2, size[1] // 2)])
        space = np.full(len(spots), 1.15 * gap)
        if self.face is not None:
            middle = (self.face[:4].mean(axis=0) - self.place[:2]) / 2
            wide = 0.75 * np.linalg.norm(self.face[4] - self.face[5]) / 2
            space[np.hypot(*(spots - middle).T) < wide] = 0.75 * gap
        kept, places, near = [0], np.full(len(spots), np.inf, np.complex64), spots @ np.complex64([1, 1j])
        for i, spot in enumerate(near):
            if i and np.abs(places[:len(kept)] - spot).min() > space[i]:
                kept.append(i)
            places[len(kept) - 1] = near[kept[-1]]
        return spots[kept]

    def _look(self, size):
        """The Thing's blue eyes, under a brow of rock. Returns how light it is around them, their picture, and how
        much of it covers the rock."""
        left, top, w, h = self.place
        across = self.face[1] - self.face[0]
        wide = max(np.linalg.norm(across), 0.42 * np.linalg.norm(self.face[4] - self.face[5]))
        tilt = float(np.degrees(np.arctan2(across[1], across[0])))
        up = np.float32([across[1], -across[0]]) / max(1e-3, np.linalg.norm(across))

        def oval(picture, middle, high, tall, tone=255, shrink=1):
            middle, axes = (middle - (left, top)) / shrink, wide * np.float32([high, tall]) / shrink
            cv2.ellipse(picture, [int(16 * v) for v in middle], [max(1, int(16 * v)) for v in axes], tilt, 0, 360,
                        tone, -1, cv2.LINE_AA, 4)
        eyes, there = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.uint8)
        dark, bright = np.zeros(size[::-1], np.uint8), np.zeros(size[::-1], np.uint8)
        for eye in self.face[:2]:
            oval(there, eye, 0.21, 0.10)
            for high, tall, tone, higher in ((0.3, 0.3, (150, 172, 190), 0), (0.115, 0.115, (92, 58, 26), 0),
                                             (0.095, 0.095, (222, 150, 66), 0), (0.045, 0.045, (18, 14, 12), 0),
                                             (0.022, 0.022, (255, 255, 255), 0.035)):
                oval(eyes, eye + higher * wide * up, high, tall, tone)
            oval(dark, eye + 0.05 * wide * up, 0.36, 0.23, shrink=2)
            oval(bright, eye + 0.42 * wide * up, 0.48, 0.13, shrink=2)
        if not len(self.hands) or min(np.linalg.norm(hand - self.face[3]) for hand in self.hands) > 1.4 * wide:
            oval(dark, self.face[3], 0.44, 0.07, shrink=2)  # your mouth, unless your hands are in front of it
        there = cv2.GaussianBlur(there, (0, 0), 0.012 * wide + 0.4)
        dark, bright = (cv2.GaussianBlur(part, (0, 0), 0.03 * wide + 0.4) / np.float32(255)
                        for part in (dark, bright))
        return (1 - 0.88 * dark) * (1 + 0.30 * bright), eyes, there

    @staticmethod
    def _features(frame, solid, size):
        """How light each part of you is compared to the rest, whatever you wear, and your eyes, nose and
        mouth. So it's still you."""
        grey = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA) \
            .astype(np.float32)

        def smooth(blur, smaller=1):
            parts = cv2.merge([grey * solid, solid])
            parts = cv2.resize(parts, None, fx=1 / smaller, fy=1 / smaller, interpolation=cv2.INTER_AREA)
            parts = cv2.GaussianBlur(parts, (0, 0), blur / smaller)
            return cv2.resize(parts[..., 0] / (parts[..., 1] + 0.02), size, interpolation=cv2.INTER_LINEAR)
        fine, coarse = smooth(1.3), smooth(11, 4)
        you = solid > 0.6
        low, high = np.percentile(coarse[you], (4, 96)) if np.any(you) else (0, 255)
        detail = fine - coarse
        detail = np.clip(detail / (2.2 * float(np.std(detail[you])) + 6), -1, 1) if np.any(you) else detail
        return 0.80 + 0.34 * np.clip((coarse - low) / (high - low + 25), 0, 1) + 0.36 * detail

    def _break_up(self):
        """Which plates stay together when it breaks, and where each piece goes."""
        left, top, w, h = self.place
        inside = np.nonzero(self.inside)[0]
        middles = self.seeds[self.rng.permutation(inside)[:self.PIECES]]
        nearest = np.argmin(np.linalg.norm(self.seeds[:, None] - middles[None], axis=2), axis=1).astype(np.uint8)
        self.parts = nearest[self.plates]
        whole = cv2.merge([*cv2.split(self.cracked), np.full((h, w), 255, np.uint8)])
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
            tile = cv2.copyMakeBorder(tile, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            at = np.float32([left + x + wide / 2, top + y + high / 2])
            reach = 0.5 * np.hypot(wide, high) + 2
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
        if late > 0:
            still = cv2.LUT(self.parts, np.where(self.waits > late, 255, 0).astype(np.uint8))
            shape = cv2.multiply(shape, cv2.resize(still, (w, h), interpolation=cv2.INTER_LINEAR), scale=1 / 255)
        wide = float(smoothstep((late + 0.30) / 0.28))  # the cracks get wider
        rock = self.rock if wide <= 0 else cv2.addWeighted(self.rock, 1 - wide, self.cracked, wide, 0)
        if spread < 1.4:  # each plate is brighter when it has just appeared
            fresh = 90 * np.exp(-np.maximum(0, spread - self.turns) / 0.13) * (self.turns < spread)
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
                colour = self.lit * (self.DARK * 0.5 + (self.BRIGHT - self.DARK * 0.5) * tone)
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
