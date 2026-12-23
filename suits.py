"""Suits that spread over you in tiny parts, and what their owners do next."""
import cv2
import numpy as np

from effect import Covering, smoothstep
from hands import palm_length

PRECISE = cv2.LINE_AA, 4  # for OpenCV: soft edges, and places in 16ths of a pixel


def at(points):
    return np.round(16 * np.float32(points)).astype(np.int32)


def curve(*parts):
    """Spots along an outline. Each part of it is (start, what it bends towards, end)."""
    along = np.linspace(0, 1, 9)[:, None]
    return np.concatenate([(1 - along) ** 2 * np.float32(a) + 2 * along * (1 - along) * np.float32(b)
                           + along ** 2 * np.float32(c) for a, b, c in parts]).astype(np.float32)


def tinted(mask, colour):
    return cv2.merge([cv2.convertScaleAbs(mask, alpha=tone / 255) for tone in colour])


def three(mask):
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)


def blend(under, over, share):
    """`share` has how much of `over` there is, from 0 to 255, for each colour."""
    return cv2.add(cv2.multiply(over, share, scale=1 / 255),
                   cv2.multiply(under, cv2.bitwise_not(share), scale=1 / 255))


class Suit(Covering):
    """It starts at your chest, and its mask closes last. It's made to fit your head and your hands and not your
    outline, or it would have the shape of your hair and your headset.

    Distances are in `unit`: how far apart your eyes are when you look straight ahead."""

    LIGHT = 0.46, 0.62, 0.63  # it comes from the left, from above and from the front
    SUN, SHADE = 1.14, 0.25  # how bright it is in the light and out of it
    CROWN, WIDE = 1.92, 1.30  # from the eyes to the top of the head, and half its width
    METAL, SPARK = (84, 74, 68), (70, 165, 255)  # what's under it, and the edge where it's still growing

    def __init__(self, room, person, side, starts, closes, seconds, seed=None, rest=0.0, face=None):
        """It starts at `starts` seconds, and `closes` is when the mask has closed."""
        super().__init__(room, person, side, starts, seconds, seed, rest, face)
        self.closes, self.ready = closes, None

    # -- where it goes

    def _fit(self):
        """What the suit covers: your head, neck, body and hands, each as a mask."""
        self._measure_head()
        self.lit = float(np.clip(0.34 + self.frozen[::8, ::8].mean() / 190, 0.42, 1.0))
        down = np.linspace(-1, 1, 25)
        egg = np.concatenate([np.stack([way * self._half(down[::way]) + self.aside,
                                        self.egg[0] + self.egg[1] * down[::way]], axis=1) for way in (1, -1)])
        egg = self.middle + self.unit * np.float32(egg) @ self.axes
        self.size, self.solid = size, solid = self._surround(egg)
        left, top = self.place[:2]
        self.columns = 2 * np.arange(size[0], dtype=np.float32)[None] + 0.5 + left
        self.rows = 2 * np.arange(size[1], dtype=np.float32)[:, None] + 0.5 + top
        self.egg_line, unit = egg - (left, top), self.unit

        # The neck ends where your shoulders begin. A raised arm isn't a shoulder
        shoulders = []
        for way in (-1, 1):
            near = np.abs(self.columns[0] - self.chin[0] - way * 2.3 * unit) < 0.4 * unit
            part = solid[:, near] > 0.5
            tops = np.argmax(part, axis=0)[part.any(axis=0)]
            shoulders.append(2 * float(np.median(tops)) + top if len(tops) > 0.4 * part.shape[1] else -1e4)
        if max(shoulders) < self.chin[1] - 0.6 * unit:
            shoulders = [self.chin[1] + 0.75 * unit] * 2
        shoulders = np.clip(shoulders, self.chin[1] - 0.1 * unit, self.chin[1] + 1.7 * unit)
        if np.ptp(shoulders) > 0.7 * unit:
            shoulders[:] = shoulders.max()
        lean = 0.25 * self.axes[1] + (0, 0.75)
        self.neck = x, y = np.float32([self.chin[0] + unit * lean[0], shoulders.mean() - 0.30 * unit])

        def area(*points):
            mask = np.zeros(size[::-1], np.uint8)
            cv2.fillPoly(mask, [at((np.float32(points) - (left, top)) / 2)], 255, *PRECISE)
            return mask
        self.head = area(*egg)
        jaw = self.chin - 0.55 * unit * self.axes[1]
        neck = area((jaw[0] - 0.82 * unit, jaw[1]), (jaw[0] + 0.82 * unit, jaw[1]), (x + 0.92 * unit, y + 0.35 * unit),
                    (x - 0.92 * unit, y + 0.35 * unit))
        # Beside the head and neck, there's only hair and such
        beside = area((x - 2.4 * unit, -4000), (x + 2.4 * unit, -4000), (x + 2.4 * unit, shoulders[1] - 0.05 * unit),
                      (x + unit, shoulders[1] - 0.42 * unit), (x - unit, shoulders[0] - 0.42 * unit),
                      (x - 2.4 * unit, shoulders[0] - 0.05 * unit))
        self.gloves = [self._glove((np.float32(flat) - (left, top)) / 2) for flat in self.fingers[1::-1]]
        you = (255 * solid).astype(np.uint8)
        body = cv2.min(you, cv2.bitwise_not(beside))
        thin = max(1, round(0.065 * unit)) * 2 + 1  # strings of a hoodie, for example
        body = cv2.morphologyEx(body, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thin, thin)))
        for hand, arm, *_ in self.gloves:
            body = cv2.max(body, cv2.min(you, cv2.max(hand, arm)))
        body = cv2.GaussianBlur(cv2.max(body, neck), (0, 0), 0.035 * unit + 0.6)
        self.body = cv2.convertScaleAbs(cv2.subtract(body, 96), alpha=4)  # smooth, and with a clear edge
        self.shape = cv2.max(self.body, self.head)
        for hand, *_ in self.gloves:
            self.shape = cv2.max(self.shape, hand)

    def _measure_head(self):
        """How large your head is, which way it's turned, and where its chin is."""
        if self.face is None:  # it's probably at the top
            solid = self.still[1] > 0.5
            size = float(np.clip(np.sqrt(np.count_nonzero(solid)) / 6, 10, 120))
            columns = solid[:int(3 * size)].sum(axis=0)
            x = self.box[0] + float((columns * np.arange(len(columns))).sum() / max(1, columns.sum()))
            self.face = size * np.float32([(-0.5, 0), (0.5, 0), (0, 0.6), (0, 1.1), (-1.2, 0.2), (1.2, 0.2)])
            self.face += np.float32([x, self.box[1] + self.CROWN * size])
        self._measure_face()
        eyes = max(4.0, float(np.linalg.norm(self.face[1] - self.face[0])))
        ears = float((self.face[4:6].mean(axis=0) - self.middle) @ self.axes[0])
        self.turn = -float(np.clip(np.arctan(ears / (1.25 * eyes)), -0.8, 0.8))
        mouth = float((self.face[3] - self.middle) @ self.axes[1])
        self.unit = float(np.clip(max(eyes / np.cos(self.turn), 0.86 * mouth), 8, 200))
        self.aside = -self.WIDE * np.sin(self.turn)  # the middle of the head, from the middle of the eyes
        chin = float(np.clip(mouth / self.unit + 0.74, 1.65, 2.15))
        self.egg = (chin - self.CROWN) / 2, (chin + self.CROWN) / 2  # its middle and half its height
        self.chin = self.middle + self.unit * np.float32([self.aside, chin]) @ self.axes

    def _half(self, t):
        """Half the width of the head, from its top at -1 to the chin at 1."""
        return self.WIDE * np.maximum(0, 1 - np.abs(t) ** 2.3) ** 0.47 * (1 - 0.15 * t)

    def _on_head(self, turned, down):
        """Pixels in `place` of spots on the head: how far around it they are, in radians from the nose, and how far
        down. Also whether you can see them."""
        turned, down = np.float32(turned) + self.turn, np.float32(down)
        across = np.sin(turned) * self._half((down - self.egg[0]) / self.egg[1]) + self.aside
        spots = np.stack(np.broadcast_arrays(across, down), axis=-1).astype(np.float32)
        return self.middle + self.unit * spots @ self.axes - self.place[:2], np.cos(turned) > 0.05

    def _on_face(self, points):
        """The same for spots on a face that looks straight at you, counted from the middle of the eyes."""
        across, down = np.float32(points).T
        wide = self._half((down - self.egg[0]) / self.egg[1])
        return self._on_head(np.arcsin(np.clip(across / np.maximum(wide, 1e-3), -1, 1)), down)[0]

    def _on_chest(self, points, way=1):
        """Pixels in `place` of spots counted from the middle of the neck, where it ends. -1 mirrors them."""
        return self.neck + self.unit * np.float32(points) * (way, 1) - self.place[:2]

    def _glove(self, flat):
        """A hand and the arm behind it: their masks, how far the hand sticks out, its points, its size, and which way
        the arm goes."""
        palm = float(np.clip(palm_length(flat), 4, 200))
        flat = np.clip(flat, -2000, 3000).astype(np.float32)
        back = (flat[0] - flat[9]) / max(1e-3, np.linalg.norm(flat[0] - flat[9]))
        across = palm * np.float32([-back[1], back[0]])
        hand, arm = (np.zeros(self.size[::-1], np.uint8) for _ in range(2))
        self._draw_hand(hand, flat, palm, across, 255)
        start, end = flat[0] - 0.1 * palm * back, flat[0] + 2.6 * palm * back
        cv2.fillConvexPoly(arm, at([start - 0.31 * across, start + 0.31 * across, end + 0.50 * across,
                                    end - 0.50 * across]), 255, *PRECISE)
        # Each finger is round, and the palm is round at its edges
        thick = np.zeros(hand.shape, np.float32)
        x, y, w, h = cv2.boundingRect(hand)
        if w and h:
            part = (hand[y:y + h, x:x + w] > 127).astype(np.uint8)
            edge = cv2.distanceTransform(part, cv2.DIST_L2, 3) / (0.16 * palm)
            high = 0.12 + 0.10 * np.sqrt(np.minimum(edge, 1))
            for finger in self.FINGERS:
                line = np.ones((h, w), np.uint8)
                cv2.polylines(line, [np.int32(flat[list(finger)] - (x, y))], False, 0)
                away = np.minimum(cv2.distanceTransform(line, cv2.DIST_L2, 3) / (0.14 * palm), 9)
                high = np.maximum(high, 0.14 + 0.18 * np.sqrt(np.maximum(1 - away * away, 0)))
            thick[y:y + h, x:x + w] = palm * high
        return hand, arm, thick, flat, palm, back

    def _draw_hand(self, on, flat, palm, across, colour):
        for finger in self.FINGERS:
            cv2.polylines(on, [at(flat[list(finger)])], False, colour, max(2, round(0.25 * palm)), *PRECISE)
        wrist = [flat[0] + 0.20 * across, flat[0] - 0.20 * across]
        hull = at(cv2.convexHull(np.float32([*flat[[1, 2, 5, 9, 13, 17]], *wrist])))
        cv2.fillConvexPoly(on, hull, colour, *PRECISE)
        cv2.polylines(on, [hull], True, colour, max(2, round(0.20 * palm)), *PRECISE)

    def _swell(self):
        """How far every spot of it sticks out."""
        unit = self.unit / 2
        height = self._round((self.body > 127).astype(np.uint8), unit)
        # The neck is a pillar, and the head is an egg with a hint of a nose and a brow
        beside = (self.columns - self.neck[0]) / (0.95 * self.unit)
        ends = 1 - smoothstep((self.rows - self.neck[1]) / (0.9 * self.unit))
        height += 0.55 * unit * np.sqrt(np.clip(1 - beside * beside, 0, 1)) * ends
        x, y, w, h = cv2.boundingRect(self.head)
        if w and h:
            box = np.s_[y:y + h, x:x + w]
            across, down = self._from_eyes(box)
            t = np.clip((down - self.egg[0]) / self.egg[1], -1, 1)
            s = np.clip((across - self.aside) / np.maximum(self._half(t), 1e-3), -1, 1)
            egg = 0.7 + 1.30 * np.sqrt((1 - t * t) * (1 - s * s))
            nose = 0.8 * self.nose[0]
            egg += 0.12 * np.exp(-((across - nose) / 0.16) ** 2 - ((down - 0.42) / 0.34) ** 2)
            egg += 0.05 * np.exp(-((down + 0.42) / 0.16) ** 2) * (1 - smoothstep((np.abs(across) - 0.7) / 0.4))
            egg -= 0.05 * np.exp(-((down - 0.80) / 0.14) ** 2 - ((across - nose) / 0.5) ** 2)
            on = self.head[box].astype(np.float32) / 255
            height[box] += on * (0.6 * float(height[box].mean()) + unit * egg - height[box])
        for hand, arm, thick, _, palm, _ in self.gloves:
            soft = (int(0.22 * palm) + 1,) * 2
            height += 0.34 * palm / 255 * cv2.blur(cv2.blur(arm, soft), soft)
            under = cv2.blur(height, (int(palm) + 1,) * 2) + 0.22 * palm
            height = np.where(hand > 127, under + thick, height)
        self.relief = height

    def _from_eyes(self, box=np.s_[:, :]):
        """How far across and down every spot is, from the middle of your eyes."""
        u = (self.columns[:, box[1]] - self.middle[0]) / self.unit
        v = (self.rows[box[0]] - self.middle[1]) / self.unit
        return (float(a) * u + float(b) * v for a, b in self.axes)

    # -- what it looks like

    def _paint(self):
        """Fill in `paint`, its colours in full light, `lines`, its dark lines, `bumps`, what sticks out of it, and
        `glows`, the light that it gives off."""
        raise NotImplementedError

    def _light(self):
        """Put light on it."""
        size, (left, top, w, h) = self.size, self.place
        height = cv2.GaussianBlur(self.relief + self.bumps, (0, 0), 0.9)
        right, below = (cv2.Sobel(height, cv2.CV_32F, *way, ksize=3, scale=1 / 8) for way in ((1, 0), (0, 1)))
        steep = 1 / np.sqrt(1 + right * right + below * below)
        a, b, c = self.LIGHT
        light = np.clip((a * right + b * below + c) * steep, 0, 1)
        shine = np.clip((0.255 * right + 0.344 * below + 0.904) * steep, 0, 1)
        edge = np.clip((-0.80 * right + 0.10 * below + 0.12) * steep, 0, 1)
        shadow = np.zeros_like(height)
        for far in (2, 4, 7, 11, 16):  # what stands between a spot and the light
            moved = cv2.warpAffine(height, np.float32([[1, 0, 0.6 * far], [0, 1, 0.8 * far]]), size,
                                   borderMode=cv2.BORDER_REPLICATE)
            shadow = cv2.max(shadow, cv2.subtract(moved, height) - 0.85 * far)
        shadow = 1 - 0.55 * np.minimum(1, shadow / (0.10 * self.unit))
        small = cv2.resize(height, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        hollow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 0.04 * self.unit), size) - height
        around = np.clip(1 - hollow / (0.30 * self.unit), 0.45, 1.1)
        whole = (self.SHADE * around + self.SUN * light * shadow) * self._folds()
        # Metal mirrors the room around it, and most of all at its edges
        small = cv2.GaussianBlur(cv2.resize(self.room, (80, 45), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
        x = (self.columns / self.width + 0.55 * right * steep) * 79
        y = (self.rows / self.height + 0.55 * below * steep) * 44
        mirror = cv2.remap(small, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        fresh = (0.10 + 0.45 * (1 - steep) ** 2) * shadow
        gleam = (130 * cv2.pow(shine, 40) + 26 * cv2.pow(shine, 8)) * shadow
        rim = 90 * edge * edge
        extra = [np.clip(self.lit * (gleam * tone + rim * cool) + fresh * mirror[..., i], 0, 255).astype(np.uint8)
                 for i, (tone, cool) in enumerate(((0.86, 1.0), (0.84, 0.85), (1.0, 0.70)))]
        extra = cv2.resize(cv2.merge(extra), (w, h), interpolation=cv2.INTER_LINEAR)
        light = cv2.resize(cv2.convertScaleAbs(self.lit * whole, alpha=128), (w, h), interpolation=cv2.INTER_LINEAR)
        # Up close you can see that it's made of tiny parts
        part = max(2, round(0.045 * self.unit))
        parts = self.rng.integers(123, 134, (h // part + 1, w // part + 1), dtype=np.uint8)
        parts = cv2.resize(parts, None, fx=part, fy=part, interpolation=cv2.INTER_NEAREST)[:h, :w]
        uneven = three(cv2.multiply(light, parts, scale=1 / 128))
        suit = cv2.add(cv2.multiply(self.paint, uneven, scale=1 / 128), extra)
        clear = cv2.bitwise_not(cv2.convertScaleAbs(self.lines, alpha=0.8))
        self.suit = cv2.add(cv2.multiply(suit, three(clear), scale=1 / 255), self.glows)
        self.under = cv2.add(cv2.merge([cv2.convertScaleAbs(light, alpha=tone / 128) for tone in self.METAL]), extra)

    def _folds(self):
        """How light every part of you is compared to the rest, so that your arms stay visible, and your fingers."""
        left, top, w, h = self.place
        frozen = self.frozen[top:top + h, left:left + w]
        folds = self._features(frozen, self.solid, self.size)
        if self.gloves:
            grey = cv2.cvtColor(cv2.resize(frozen, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        for hand, *_ in self.gloves:  # skin is the same all over, so its light shows how your fingers bend
            x, y, w, h = cv2.boundingRect(hand)
            if w and h:
                box = np.s_[y:y + h, x:x + w]
                usual = max(20.0, cv2.mean(grey[box], cv2.compare(hand[box], 200, cv2.CMP_GT))[0])
                share = cv2.blur(cv2.erode(hand[box], np.ones((3, 3), np.uint8)), (3, 3)).astype(np.float32) / 255
                folds[box] += share * (np.clip(1.2 * grey[box] / usual - 0.3, 0.35, 1.1) - folds[box])
        return folds

    def _weave(self):
        """When every spot of it appears, from 0 to 1, in small parts and not evenly."""
        size, unit, (left, top, w, h) = self.size, self.unit, self.place
        heart = self.neck + unit * np.float32([0, 1.9])
        turns = 0.03 + 0.085 * np.hypot(self.columns - heart[0], self.rows - heart[1]) / unit
        for hand, arm, _, flat, palm, back in self.gloves:  # it reaches a hand through its arm
            x, y = (self.columns - left) / 2 - flat[0][0], (self.rows - top) / 2 - flat[0][1]
            along = 0.68 - 0.10 * np.clip((back[0] * x + back[1] * y) / palm, -2, 2.6)
            reach = np.ones((round(0.06 * palm) * 2 + 1,) * 2, np.uint8)
            turns = np.where(cv2.dilate(cv2.max(hand, arm), reach) > 127, along, turns)
        across, down = self._from_eyes()
        away = np.hypot((across - 0.4 * self.nose[0]) / 1.25, (down - 0.25) / 1.75)  # from the middle of the face
        near = 1 - smoothstep((away - 1.0) / 0.5)
        turns += near * (0.94 - 0.40 * np.clip(away, 0, 1.2) - 0.10 * np.clip(down / 1.8, -1, 1) - turns)
        slow = self.rng.uniform(-1, 1, (size[1] // 26 + 3, size[0] // 26 + 3)).astype(np.float32)
        turns += 0.045 * cv2.resize(slow, size, interpolation=cv2.INTER_CUBIC) * (1 - 0.6 * near)
        turns = cv2.resize(np.clip(turns, 0.0, 0.955).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        cell = max(3, round(0.055 * unit))
        cells = self.rng.uniform(-0.03, 0.03, (h // cell + 2, w // cell + 3)).astype(np.float32)
        cells = cv2.resize(cells, None, fx=cell, fy=cell, interpolation=cv2.INTER_NEAREST)
        for row in range(cell, h, 2 * cell):  # like bricks
            cells[row:row + cell, :-cell] = cells[row:row + cell, cell // 2:-cell + cell // 2]
        self.turns = np.clip(255 * (turns + cells[:h, :w]), 0, 254).astype(np.uint8)
        self.whole = three(cv2.resize(self.shape, (w, h), interpolation=cv2.INTER_LINEAR))
        slant = np.arange(w, dtype=np.float32)[None] / w + 0.6 * np.arange(h, dtype=np.float32)[:, None] / h
        self.slant = (255 / 1.6 * slant).astype(np.uint8)

    # -- each picture

    def _wear(self, picture):
        """Draw as much of the suit as there is by now. Where it is, nothing of you is left."""
        self.ready = self.clock if self.ready is None else self.ready
        spread = 1.1 * (self.clock - self.ready) / max(0.1, self.closes - self.ready)
        left, top, w, h = self.place
        box = np.s_[top:top + h, left:left + w]
        steps = np.arange(256, dtype=np.float32) / 255
        if spread >= 1.1:
            suit = self.suit
            if spread < 1.5:  # light runs over it once it's complete
                light = 95 * np.exp(-((steps - 4 * (spread - 1.1) + 0.1) / 0.07) ** 2)
                light = three(cv2.LUT(self.slant, light.astype(np.uint8)))
                suit = cv2.add(suit, cv2.multiply(suit, light, scale=1 / 90))
            picture[box] = blend(self.behind[box], suit, self.whole)
            return
        late = spread - steps
        there = three(cv2.LUT(self.turns, np.where(late > 0, 255, 0).astype(np.uint8)))
        done = three(cv2.LUT(self.turns, np.clip(255 * (late - 0.05) / 0.03, 0, 255).astype(np.uint8)))
        hot = np.where(late > 0, np.exp(-np.maximum(late, 0) / 0.022), 0)
        sparks = tinted(cv2.LUT(self.turns, (255 * hot).astype(np.uint8)), self.SPARK)
        suit = cv2.add(blend(self.under, self.suit, done), sparks)
        without = blend(picture[box], self.behind[box], there)
        picture[box] = blend(without, suit, cv2.multiply(self.whole, there, scale=1 / 255))


class WovenSuit(Suit):
    """The sign with your index and little finger puts a suit of plates and woven threads on you. Then a web shoots at
    the camera and covers the picture. Once it has come off, you're gone."""

    FLIES, STAYS, FALLS = 0.10, 0.24, 0.30  # seconds until the web hits, until it comes off, and until it's gone
    BASE, PLATE, TRIM, RIM = (92, 76, 14), (150, 170, 180), (40, 92, 178), (26, 24, 20)
    GLASS = (30, 150, 240)
    ENDS = FLIES + STAYS + FALLS  # how long it lasts after the shot
    STRANDS = 19  # of the web
    # The right half of its plates, in `unit`: across and down from the middle of the neck
    SHOULDER = (1.20, 0.30), (2.10, 0.30), (3.20, 0.75), (3.85, 1.75), (3.10, 2.10), (2.45, 1.45), (1.55, 1.05)
    BREAST = (0.07, 1.45), (1.30, 1.60), (2.05, 2.35), (1.70, 3.50), (0.07, 4.60)
    KNOT = (0, -0.50), (0.36, 0), (0, 0.50), (-0.36, 0), (0, -0.50)  # there are two that overlap
    # ...and from the middle of the eyes: the visor, the ridge above it, and the seams below it
    VISOR = curve(((-1.08, -0.20), (0, -0.52), (1.08, -0.20)), ((1.08, -0.20), (1.00, 0.30), (0.34, 0.34)),
                  ((0.34, 0.34), (0.12, 0.40), (0, 0.62)), ((0, 0.62), (-0.12, 0.40), (-0.34, 0.34)),
                  ((-0.34, 0.34), (-1.00, 0.30), (-1.08, -0.20)))
    RIDGE = (-0.20, -0.56), (0.20, -0.56), (0.34, -1.20), (0.18, -1.84), (-0.18, -1.84), (-0.34, -1.20)
    SEAMS = ((0, 0.72), (0, 1.85)), ((0.42, 0.50), (0.62, 0.95), (0.55, 1.55)), ((0, 1.30), (0.35, 1.24), (0.62, 0.95))

    def __init__(self, room, person, side, starts=0.05, shoots=1.6, seed=None, rest=0.0, face=None):
        """The suit starts at `starts` seconds, and the web is shot at `shoots`."""
        super().__init__(room, person, side, starts, max(starts + 0.4, shoots - 0.42),
                         shoots + self.ENDS, seed, rest, face)
        self.shoots, self.web, self.aims = shoots, None, None

    def step(self, frame, person, dt):
        self.clock += dt
        if not self._stopped(frame, person, self._fit, self._swell, self._paint, self._light, self._brighten,
                             self._weave, self._spin, self._thread, self._weigh):
            return frame
        if self.clock >= self.seconds:
            return self.room.copy()
        while self.work and self.clock > self.shoots - 0.1:
            self.work.pop(0)()
        late = self.clock - self.shoots
        if late >= self.FLIES:  # you're behind the web, and that's when you go
            settle = float(smoothstep((late - self.FLIES) / self.STAYS))
            picture = cv2.addWeighted(self.behind, 1 - settle, self.room, settle, 0)
        else:
            picture = self.frozen.copy()
            if self.still is not None and len(self.work) < 4:
                aim = float(smoothstep((late + 0.17) / 0.08))
                if aim > 0 and self.aims:
                    box, usual, bright = self.aims
                    self.suit[box] = cv2.addWeighted(usual, 1 - aim, bright, aim, 0)
                self._wear(picture)
        if self.web is not None and late > 0:
            self._shoot(picture, late)
        return picture

    def _paint(self):
        w, h = self.place[2:]
        unit, chest = self.unit, self._on_chest
        self.thin = max(1, round(0.022 * unit)), int(255 * np.clip(0.022 * unit, 0.45, 1))
        self.paint = np.full((h, w, 3), self.BASE, np.uint8)
        self.lines = np.zeros((h, w), np.uint8)
        self.trims, self.plates, self.rims, lens = (np.zeros(self.size[::-1], np.uint8) for _ in range(4))

        # Threads that cross each other, with plates on top of them
        for way in (1, -1):
            for far in np.arange(-12, 12, 0.46):
                self._line(self.lines, chest([(far - 5, -1), (far + 5, 13)], way))
        for way in (1, -1):
            self._plate(chest(self.SHOULDER, way))
            self._plate(chest(self.BREAST, way))
        for aside in (-0.20, 0.20):
            self._trim(chest(np.float32(self.KNOT) + (aside, 2.7)), 0.09 * unit)

        # The neck and the mask
        jaw, x, y = self.chin - 0.6 * unit * self.axes[1] - self.place[:2], *chest((0, 0))
        collar = np.float32([(jaw[0] - 0.95 * unit, jaw[1]), (jaw[0] + 0.95 * unit, jaw[1]),
                             (x + 0.95 * unit, y + 0.2 * unit), (x, y + 0.5 * unit),
                             (x - 0.95 * unit, y + 0.2 * unit)])
        for part in (collar, self.egg_line):
            for on, tone, scale in ((self.paint, self.BASE, 1), (self.lines, 0, 1), (self.trims, 0, 0.5),
                                    (self.plates, 0, 0.5)):
                cv2.fillPoly(on, [at(scale * part)], tone, *PRECISE)
        self._trim(collar[1:], 0.07 * unit)
        self._plate(self._on_face(self.RIDGE))
        for way in (1, -1):
            for seam in self.SEAMS:
                self._line(self.lines, self._on_face(np.float32(seam) * (way, 1)))
        visor = self._on_face(self.VISOR)
        for on, tone, scale in ((self.paint, self.RIM, 1), (self.lines, 0, 1), (self.rims, 255, 0.5)):
            cv2.fillPoly(on, [at(scale * visor)], tone, *PRECISE)
            cv2.polylines(on, [at(scale * visor)], True, tone, max(1, round(scale * 0.17 * unit)), *PRECISE)
        cv2.fillPoly(self.paint, [at(visor)], self.GLASS, *PRECISE)
        cv2.fillPoly(lens, [at(visor / 2)], 255, *PRECISE)
        for hand, arm, _, flat, palm, back in self.gloves:
            over = cv2.max(hand, arm)
            lens, self.rims, self.trims, self.plates = (cv2.min(part, cv2.bitwise_not(over))
                                                        for part in (lens, self.rims, self.trims, self.plates))
            self._paint_glove(over, 2 * flat, 2 * palm, back)

        lines = cv2.resize(self.lines, self.size, interpolation=cv2.INTER_AREA)
        parts = self.trims, self.plates, self.rims, lens, lines
        self.bumps = unit / 255 * sum(high * cv2.GaussianBlur(part, (0, 0), 0.8).astype(np.float32)
                                      for high, part in zip((0.055, 0.07, 0.045, -0.03, -0.008), parts))
        self.visor = cv2.resize(lens, (w, h), interpolation=cv2.INTER_LINEAR)
        self.glows = tinted(self.visor, [0.45 * self.lit * tone for tone in self.GLASS])

    def _line(self, on, points):
        cv2.polylines(on, [at(points)], False, self.thin[1], self.thin[0], *PRECISE)

    def _trim(self, points, thick):
        cv2.polylines(self.paint, [at(points)], False, self.TRIM, max(1, round(thick)), *PRECISE)
        cv2.polylines(self.trims, [at(points / 2)], False, 255, max(1, round(thick / 2)), *PRECISE)

    def _plate(self, points):
        for on, tone, scale in ((self.paint, self.PLATE, 1), (self.lines, 0, 1), (self.plates, 255, 0.5)):
            cv2.fillPoly(on, [at(scale * points)], tone, *PRECISE)
        self._trim(np.concatenate([points, points[:1]]), 0.05 * self.unit)

    def _paint_glove(self, over, flat, palm, back):
        """Plain, with a plate around the arm and a seam at every joint."""
        across, (w, h) = palm * np.float32([-back[1], back[0]]), self.place[2:]
        over = cv2.resize(over, (w, h), interpolation=cv2.INTER_LINEAR)
        x, y, wide, high = cv2.boundingRect(over)
        if not wide or not high:
            return
        box, seams = np.s_[y:y + high, x:x + wide], np.zeros((h, w), np.uint8)
        part, wrist = np.full((high, wide, 3), self.BASE, np.uint8), flat[0] - (x, y)
        for near, far, colour in ((0.45, 0.57, self.TRIM), (0.57, 1.90, self.PLATE), (1.90, 2.02, self.TRIM)):
            cv2.fillConvexPoly(part, at([wrist + palm * end * back + way * 0.9 * across
                                         for end, way in ((near, -1), (near, 1), (far, 1), (far, -1))]),
                               colour, *PRECISE)
        self.paint[box] = blend(self.paint[box], part, three(over[box]))
        for finger in (5, 9, 13, 17):
            self._line(seams, [flat[0] + 0.3 * (flat[finger] - flat[0]), flat[finger]])
            if np.linalg.norm(flat[finger + 3] - flat[0]) > np.linalg.norm(flat[finger + 1] - flat[0]):
                for a, b in zip(flat[finger:finger + 3], flat[finger + 1:finger + 4]):  # not on fingers that are bent
                    aside = 0.12 * palm * np.float32([a[1] - b[1], b[0] - a[0]]) / max(1.0, np.linalg.norm(b - a))
                    self._line(seams, [a - aside, a + aside])
        self.lines = cv2.max(cv2.subtract(self.lines, over), cv2.min(seams, over))

    def _brighten(self):
        """How the visor looks when it aims."""
        x, y, w, h = cv2.boundingRect(self.visor)
        if w and h:
            box = np.s_[y:y + h, x:x + w]
            usual = self.suit[box].copy()
            self.aims = box, usual, cv2.add(usual, tinted(self.visor[box], (90, 120, 110)))

    def _spin(self):
        """Draw the web that hits the camera: `net` is where it is, and `thread` how light it is there."""
        size, rng = (self.height, self.width), self.rng
        left, top, w, h = self.place
        self.hit = np.float32([0.75 * self.neck[0] + 0.125 * self.width, 0.52 * self.height])
        # It's closed in front of you, and all around the spot that it hits
        net, self.thread = np.zeros(size, np.uint8), np.full(size, 205, np.uint8)
        you = cv2.max(self.shape, (255 * self.solid).astype(np.uint8))
        net[top:top + h, left:left + w] = cv2.resize(you, (w, h), interpolation=cv2.INTER_LINEAR)
        small = cv2.resize(net, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
        angles = 2 * np.pi * (np.arange(self.STRANDS) + rng.uniform(-0.3, 0.3, self.STRANDS)) / self.STRANDS
        self.ways = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        blob = self.hit + self.ways * rng.uniform(0.16, 0.30, (self.STRANDS, 1)) * self.width
        cv2.fillPoly(small, [np.int32(blob / 8)], 255)
        small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        self.net = cv2.resize(cv2.GaussianBlur(small, (0, 0), 1.0), size[::-1], interpolation=cv2.INTER_CUBIC)
        # What it's made of: hundreds of thin threads, mostly away from the middle
        many = 700
        angles, far = rng.uniform(0, 2 * np.pi, many), self.width * rng.uniform(0, 0.42, (many, 1))
        starts = self.hit + far * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        angles += rng.normal(0, 0.45, many)
        ways = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        ends = starts + self.width * rng.uniform(0.04, 0.20, (many, 1)) * ways
        lines = np.stack([starts, (starts + ends) / 2 + rng.normal(0, 16, (many, 2)), ends], axis=1)
        for light, some in zip((140, 168, 232, 246, 254), np.array_split(lines, 5)):
            for thick in (1, 2, 3):
                for on, tone in ((self.net, 255), (self.thread, light)):
                    cv2.polylines(on, at(some[thick - 1::3]), False, tone, thick, *PRECISE)

    def _thread(self):
        """Thick strands that hold on to the edges of the picture, and threads that sag between them."""
        rng, along = self.rng, np.linspace(0, 1000, 7)

        def draw(points, thick, light):
            for on, tone in ((self.net, 255), (self.thread, light)):
                cv2.polylines(on, [at(points)], False, tone, thick, *PRECISE)
        strands = [self.hit + way * along[:, None] + np.float32([-way[1], way[0]]) * rng.normal(0, 16, (7, 1))
                   * np.sin(along / 333)[:, None] for way in self.ways]
        for far in 90 * 1.32 ** np.arange(9):
            spots = [np.float32([np.interp(far * rng.uniform(0.93, 1.07), along, strand[:, i]) for i in (0, 1)])
                     for strand in strands]
            for a, b in zip(spots, spots[1:] + spots[:1]):
                if rng.random() < 0.88:
                    middle, inwards = (a + b) / 2, self.hit - (a + b) / 2
                    draw([a, 0.55 * a + 0.45 * middle + 0.07 * inwards, middle + 0.10 * inwards,
                          0.55 * b + 0.45 * middle + 0.07 * inwards, b], int(rng.integers(3, 7)), 244)
        for strand in strands:
            for a, b, thick in zip(strand, strand[1:], (15, 12, 10, 9, 8, 7)):
                draw([a, b], thick, 255)

    def _weigh(self):
        """Give the threads of the web some depth."""
        soft = cv2.GaussianBlur(cv2.addWeighted(self.thread, 0.7, self.net, 0.3, 0), (0, 0), 1.5)
        moved = cv2.warpAffine(soft, np.float32([[1, 0, 3], [0, 1, 4]]), soft.shape[::-1],
                               borderMode=cv2.BORDER_REPLICATE)
        clumps = cv2.resize(self.rng.integers(96, 160, (10, 17), dtype=np.uint8), soft.shape[::-1],
                            interpolation=cv2.INTER_CUBIC)
        light = cv2.addWeighted(cv2.addWeighted(soft, 1.0, moved, -1.0, 128), 1.0, clumps, 0.35, -45)
        light = cv2.addWeighted(self.thread, 1.0, light, 1.0, -132)
        self.web = cv2.merge([cv2.multiply(light, self.net, scale=tone * (0.35 + 0.65 * self.lit) / 255)
                              for tone in (1.0, 0.99, 0.97)]), three(self.net)

    def _shoot(self, picture, late):
        """The web flies from your wrist to the camera, stays there for a moment, and falls off."""
        light, net = self.web
        flown, off = late / self.FLIES, (late - self.FLIES - self.STAYS) / self.FALLS
        if flown < 1:
            start = np.float32(self.fingers[0][0]) if len(self.fingers) else self.neck + (0, 2.5 * self.unit)
            size, turn = 0.03 + 0.97 * flown ** 2.2, 0.5 * (1 - flown)
            there = start + (self.hit - start) * flown ** 1.5
            strand = np.linspace(start, there, 6) + 14 * np.sin(np.linspace(0, 3.1, 6))[:, None] * np.float32([0, 1])
            for a, b, thick in zip(strand, strand[1:], np.linspace(3, 4 + 30 * size, 5)):
                cv2.line(picture, at(a).tolist(), at(b).tolist(), (226, 224, 220), round(thick), *PRECISE)
        else:
            fallen = max(0.0, off)
            size = 1 + 0.07 * np.exp(-(late - self.FLIES) / 0.035) if off <= 0 else 1 - 0.22 * fallen
            turn = 0.10 * self.side * fallen
            there = self.hit + np.float32([0.03 * self.side * self.width * fallen, 1.35 * self.height * fallen ** 2])
        c, s = size * np.cos(turn), size * np.sin(turn)
        move = np.float32([[c, -s, there[0] - c * self.hit[0] + s * self.hit[1]],
                           [s, c, there[1] - s * self.hit[0] - c * self.hit[1]]])
        light, net = (cv2.warpAffine(layer, move, (self.width, self.height)) for layer in (light, net))
        if off > 0.25:  # it's fast by now
            light, net = (cv2.blur(layer, (1, int(70 * off) + 1)) for layer in (light, net))
        cv2.multiply(picture, cv2.bitwise_not(net), picture, scale=1 / 255)
        cv2.add(picture, light, picture)


class CrystalSuit(Suit):
    """Crossed arms put a suit of crystal on you. Its edges light up, and a ring of light bursts out of your chest and
    takes you with it."""

    SWEEPS = 0.55  # seconds until the ring has left the picture
    ENDS = SWEEPS + 0.20  # how long it lasts after the burst
    ROSE, MINT, GLOW = np.float32([(112, 52, 158), (132, 150, 62), (190, 255, 150)])
    GLOVE = 84, 34, 122
    # The right half, in `unit`: across and down from the middle of the eyes. An eye, and half the stone on the brow
    EYE = (0.20, 0.12), (0.95, -0.20), (1.00, 0.04), (0.42, 0.25)
    STONE = (0, -1.15), (0.20, -0.78), (0, -0.42)

    def __init__(self, room, person, side, starts=0.05, bursts=1.5, seed=None, rest=0.0, face=None):
        """The suit starts at `starts` seconds, and the ring at `bursts`."""
        super().__init__(room, person, side, starts, max(starts + 0.4, bursts - 0.40), bursts + self.ENDS, seed, rest,
                         face)
        self.bursts, self.usual, self.far = bursts, None, None

    def step(self, frame, person, dt):
        self.clock += dt
        if not self._stopped(frame, person, self._fit, self._swell, self._paint, self._light, self._weave):
            return frame
        if self.clock >= self.seconds:
            return self.room.copy()
        late = self.clock - self.bursts
        while self.work and late > -0.1:
            self.work.pop(0)()
        picture = self.frozen.copy()
        if self.still is not None and not self.work:
            self.usual = self.suit if self.usual is None else self.usual
            strong = float(smoothstep((late + 0.38) / 0.34))
            self.suit = cv2.addWeighted(self.usual, 1, self.edges, 0.75 * strong, 0) if strong else self.usual
            self._wear(picture)
        if late > 0:
            self._sweep(picture, late)
        return picture

    def _paint(self):
        w, h = self.place[2:]
        unit, rng, (across, down) = self.unit, self.rng, self.size
        self.paint, self.lines = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.uint8)
        cuts, bumps = np.zeros((h, w), np.uint8), np.zeros((down, across), np.float32)

        # Every facet has its own colour, and stands out a bit more or less than the ones around it
        many = int(np.clip(w * h / (0.62 * unit) ** 2, 30, 420))
        plan = cv2.Subdiv2D((-9, -9, w + 18, h + 18))
        plan.insert([(float(x), float(y)) for x, y in rng.uniform((0, 0), (w, h), (many, 2))])
        thin = max(1, round(0.024 * unit))
        for facet in plan.getVoronoiFacetList([])[0]:
            facet, mix = np.clip(facet, -4000, 4000), rng.beta(0.7, 0.7)
            colour = (self.ROSE + mix * (self.MINT - self.ROSE)) * rng.uniform(0.62, 1.12)
            cv2.fillConvexPoly(self.paint, at(facet), np.clip(colour, 0, 255).tolist(), *PRECISE)
            cv2.fillConvexPoly(bumps, np.int32(facet / 2), float(rng.uniform(0, 0.11 * unit)))
            cv2.polylines(cuts, [at(facet)], True, 255, thin, *PRECISE)

        shine, rims = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
        stone = np.float32([*self.STONE, (-self.STONE[1][0], self.STONE[1][1])])
        for part in (np.float32(self.EYE), np.float32(self.EYE) * (-1, 1), stone):
            part = [at(self._on_face(part))]
            cv2.polylines(rims, part, True, 255, max(2, round(0.16 * unit)), *PRECISE)
            cv2.fillPoly(rims, part, 255, *PRECISE)
            cv2.fillPoly(shine, part, 255, *PRECISE)
        for hand, arm, *_ in self.gloves:  # smooth and darker, so that you can see your arms on your chest
            over = cv2.resize(cv2.max(hand, arm), (w, h), interpolation=cv2.INTER_LINEAR)
            plain = cv2.addWeighted(self.paint, 0.25, np.full_like(self.paint, self.GLOVE), 0.75, 0)
            self.paint, bumps = blend(self.paint, plain, three(over)), np.where(hand > 127, 0.04 * unit, bumps)
            shine, rims, cuts = (cv2.min(part, cv2.bitwise_not(over)) for part in (shine, rims, cuts))
            cv2.polylines(cuts, [at(2 * edge.astype(np.float32)) for edge in
                                 cv2.findContours(hand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]], True, 255,
                          thin, *PRECISE)
        self.paint = blend(self.paint, np.full_like(self.paint, (44, 34, 40)), three(rims))
        cuts = cv2.subtract(cuts, rims)
        small = cv2.resize(rims, self.size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        self.bumps = bumps * (1 - small) + 0.05 * unit * small
        self.glows = tinted(cv2.max(cv2.convertScaleAbs(cuts, alpha=0.22), shine), 0.8 * self.lit * self.GLOW)
        self.edges = tinted(cv2.max(cv2.max(cuts, shine), cv2.blur(cuts, (int(0.16 * unit) + 1,) * 2)), self.GLOW)

    def _sweep(self, picture, late):
        """A ring of light grows from your chest. Behind it, the room is empty, and it bends what's in front."""
        if self.far is None:
            self.heart = self.neck + (0, 1.5 * self.unit) if self.still is not None \
                else np.float32([0.5 * self.width, 0.6 * self.height])
            across, down = (np.arange(n, dtype=np.float32) - middle for n, middle in
                            zip((self.width, self.height), self.heart))
            far = np.hypot(across[None], down[:, None])
            self.far = cv2.convertScaleAbs(far, alpha=255 / float(far.max()))
        now = 1.12 * (late / self.SWEEPS) ** 0.85
        inside = np.clip((now - self.LEVELS) / 0.05, 0, 1)
        ring = np.exp(-((self.LEVELS - now) / 0.045) ** 2)
        settle = float(smoothstep(late / self.ENDS))
        empty = cv2.addWeighted(self.behind, 1 - settle, self.room, settle, 0)
        gone, band, bright = (cv2.LUT(self.far, (255 * share).astype(np.uint8)) for share in
                              (inside, ring, ring ** 3 * min(1.0, 1.6 - 1.2 * now)))
        picture[:] = blend(picture, empty, three(gone))
        x, y = self.heart
        larger = cv2.warpAffine(picture, np.float32([[1.06, 0, -0.06 * x], [0, 1.06, -0.06 * y]]),
                                (self.width, self.height), borderMode=cv2.BORDER_REPLICATE)
        picture[:] = cv2.add(blend(picture, larger, three(band)), tinted(bright, 0.85 * self.GLOW))
