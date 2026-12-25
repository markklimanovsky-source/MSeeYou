"""Smoke that bursts out of you, and what's left when it clears."""
import cv2
import numpy as np

from effect import Vanishing, ripples, smoothstep


def billows(rng, sizes, kinds=3):
    """Round puffs of smoke of these sizes: how solid they are, and how light."""
    across = np.linspace(-1, 1, 96, dtype=np.float32)
    far, made = np.hypot(across[None], across[:, None]), []
    for _ in range(kinds):
        rough = np.zeros_like(far)
        for wide, high in ((9, 0.30), (4, 0.12)):
            bumps = cv2.GaussianBlur(rng.normal(0, 1, far.shape).astype(np.float32), (0, 0), wide)
            rough += bumps * (high / float(np.abs(bumps).max()))
        solid = smoothstep((0.80 - far + rough) / 0.75).astype(np.float32)
        ball = cv2.GaussianBlur(np.sqrt(np.maximum(0, 1 - far * far)) + 0.55 * rough, (0, 0), 2.5)
        right, below = (48 * cv2.Sobel(ball, cv2.CV_32F, *way, scale=1 / 8) for way in ((1, 0), (0, 1)))
        light = np.clip(0.44 + 0.10 * right + 0.17 * below, 0, 1)  # it comes from the left and from above
        made.append([tuple(cv2.resize(part, (2 * size, 2 * size), interpolation=cv2.INTER_AREA)
                           for part in (solid, light)) for size in sizes])
    return made


class Puff(Vanishing):
    """Dark smoke with embers in it bursts out of you and covers you at once. When it clears, you're gone."""

    WIDE, HIGH = 320, 180  # the smoke is worked out in a smaller picture
    COVERS, CLEARS = 0.20, 0.55  # seconds until you can't be seen, and how long it takes to clear at the end
    MANY, SIZES = 100, range(3, 63, 3)
    DARK, LIGHT, EMBER = np.float32([(12, 8, 10), (196, 188, 186), (30, 120, 255)])

    def __init__(self, room, person, side, starts=0.05, lasts=1.5, seed=None, rest=0.0):
        """It bursts out of you at `starts` seconds, and has cleared after `lasts` more."""
        super().__init__(room, person, side, starts + lasts, seed)
        self.starts, self.lasts, self.rest = starts, lasts, rest
        self.billows = None

    @property
    def finished(self):
        return self.clock >= self.seconds + self.rest

    def step(self, frame, person, dt):
        """The next picture. `person` can be None once it has started."""
        self.clock += dt
        if self.clock < self.starts:
            return frame
        if self.clock >= self.seconds:
            return self.room.copy()
        if self.billows is None:
            self._start(frame, person)
        late = self.clock - self.starts
        if late < self.COVERS:
            picture = self.frozen.copy()
        else:  # you're behind the smoke, and that's when you go
            settle = float(smoothstep((late - self.COVERS) / 0.4))
            picture = cv2.addWeighted(self.behind, 1 - settle, self.room, settle, 0)
        fire = self._draw(picture, late, dt)
        self._move_sparks(dt, jitter=900, gravity=260)
        self._glow(picture, fire)
        return picture

    def _start(self, frame, person):
        self.needs_person, self.frozen = False, frame.copy()
        self._cut_out(frame, person)
        size, rng = (self.WIDE, self.HIGH), self.rng
        self.lit = float(np.clip(0.30 + frame[::8, ::8].mean() / 170, 0.40, 1.0))
        self.tones = (self.lit * (self.DARK + self.LEVELS[:, None] * (self.LIGHT - self.DARK))).astype(np.uint8)[None]
        self.rows, self.columns = np.mgrid[:self.HIGH, :self.WIDE].astype(np.float32)
        you = np.zeros((self.HIGH, self.WIDE), np.float32)
        if self.still is not None:
            you = cv2.resize(person, size, interpolation=cv2.INTER_AREA)
        else:  # there's nobody, so it's a puff in the middle
            cv2.circle(you, (self.WIDE // 2, 6 * self.HIGH // 10), self.HIGH // 5, 1.0, -1)
        x, y, w, h = cv2.boundingRect((you > 0.5).astype(np.uint8))
        middle = np.float32([x + 0.5 * w, y + 0.45 * h])
        self.shape = cv2.GaussianBlur(cv2.dilate(you, np.ones((5, 5), np.uint8)), (0, 0), 1.0) \
            if self.still is not None else np.zeros_like(you)
        far = np.hypot(self.columns - middle[0], self.rows - middle[1])
        self.turns = far / max(1.0, float(far[you > 0.5].max()))
        self.sway = [ripples(rng, 512, self.WIDE, 27, 27).astype(np.float32) - 0.5 for _ in range(2)]

        # Every puff starts somewhere on you, flies away from the middle, and slows down while it grows
        self.billows = billows(rng, self.SIZES)
        spots = np.argwhere(you > 0.5)
        starts = spots[rng.integers(0, len(spots), self.MANY)]
        self.at = starts[:, ::-1].astype(np.float32)
        wide = float(np.sqrt(len(spots)))
        away = (self.at - middle) / (np.linalg.norm(self.at - middle, axis=1, keepdims=True) + 1)
        away += rng.normal(0, 0.45, away.shape)
        self.speed = (wide * away * rng.uniform(0.3, 2.9, (self.MANY, 1))).astype(np.float32)
        self.size = wide * rng.uniform(0.15, 0.33, self.MANY)
        self.born = 0.8 * self.COVERS * np.minimum(1, self.turns[starts[:, 0], starts[:, 1]])
        self.life = rng.uniform(0.55, 1.35, self.MANY) * (self.lasts - 0.25)
        self.kind = rng.integers(0, len(self.billows), self.MANY)

        down, across = spots[rng.integers(0, len(spots), 170)].T * self.width / self.WIDE
        angle, fast = rng.uniform(0, 2 * np.pi, 170), rng.uniform(120, 1000, 170)
        self._add_sparks(across, down, fast * np.cos(angle), fast * np.sin(angle) - 160,
                         rng.uniform(0.35, 1.05, 170), self.EMBER, rng.uniform(0.4, 1.0, 170))

    def _draw(self, picture, late, dt):
        """Returns the fire that shines through the smoke at first, a quarter as large as the picture."""
        age = late - self.born
        self.at += self.speed * (dt * np.exp(-np.maximum(age, 0) / 0.20) * (age > 0)).astype(np.float32)[:, None]
        self.at[:, 1] -= 11 * dt
        cover, light = np.zeros((self.HIGH, self.WIDE), np.float32), np.full((self.HIGH, self.WIDE), 0.3, np.float32)
        size = self.size * (0.35 + 0.75 * smoothstep(age / 0.22) + 0.45 * np.clip(age, 0, 1.5))
        strong = 0.9 * smoothstep(age / 0.06) * (1 - smoothstep((age - 0.25 * self.life) / (0.75 * self.life)))
        which = np.clip(np.round((size - self.SIZES[0]) / self.SIZES.step), 0, len(self.SIZES) - 1).astype(int)
        for i in np.flatnonzero((age > 0) & (strong > 0.01)):
            solid, shade = self.billows[self.kind[i]][which[i]]
            half = self.SIZES[which[i]]
            x, y = (int(n) - half for n in self.at[i])
            x0, y0, x1, y1 = max(0, x), max(0, y), min(self.WIDE, x + 2 * half), min(self.HIGH, y + 2 * half)
            if x0 < x1 and y0 < y1:
                here, there = np.s_[y0:y1, x0:x1], np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
                share = float(strong[i]) * solid[there]
                cover[here] += share * (1 - cover[here])
                light[here] += share * (shade[there] - light[here])

        # Whirls pull it into wisps, more and more
        down = np.arange(self.HIGH) + int(40 * late)
        strong = 4 + 15 * min(late, 1.2)
        x, y = (at + strong * sway[down % 512] for at, sway in zip((self.columns, self.rows), self.sway))
        cover, light = (cv2.remap(part, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        for part in (cover, light))
        if late < self.COVERS + 0.05:  # nothing of you may be seen through it
            front = np.clip((1.6 * late / self.COVERS - self.turns) / 0.35, 0, 1) * self.shape
            cover = np.maximum(cover, front)
        cover *= 1 - float(smoothstep((late - self.lasts + self.CLEARS) / self.CLEARS))

        full = self.width, self.height
        # The smoke with its share already in its colours, so that it can be made larger and added in one go
        share = cv2.merge([cv2.convertScaleAbs(cover, alpha=255)] * 3)
        tones = cv2.LUT(cv2.merge([cv2.convertScaleAbs(light, alpha=255)] * 3), self.tones)
        tones = cv2.resize(cv2.multiply(tones, share, scale=1 / 255), full, interpolation=cv2.INTER_LINEAR)
        clear = cv2.resize(cv2.bitwise_not(share), full, interpolation=cv2.INTER_LINEAR)
        cv2.multiply(picture, clear, picture, scale=1 / 255)
        cv2.add(picture, tones, picture)

        hot = cover * np.maximum(0, 0.60 - light) ** 2 * (7.0 * float(np.exp(-late / 0.16)))
        hot = cv2.resize(hot, (self.width // 4, self.height // 4), interpolation=cv2.INTER_LINEAR)
        return hot[..., None] * self.EMBER
