"""How you came in, for those who turn back time: filming it, keeping it, and looking back at it."""
import logging
import os
import zipfile
from collections import deque

import cv2
import numpy as np

log = logging.getLogger("mseeyou")


def _cells(picture):
    """What's left of it without noise and small things."""
    return cv2.resize(picture, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32) + 8


def _changed(before, now):
    """How much of the picture is something else now, from 0 to 1. Other light doesn't count, and neither does what's
    narrow, because a chair goes on turning after you've got up."""
    before = before * np.median(now / before, axis=(0, 1))
    much = np.abs(now - before).max(axis=2) > np.clip(0.1 * np.median(now), 5, 12)
    return float(cv2.morphologyEx(much.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).mean())


class Film:
    """Pictures and when each of them was taken. They're read one by one, because all of them together would need a lot
    of memory."""

    LEAD, LEAST = 0.25, 1.5  # seconds that it begins before you come in, and that are left of it at least
    STEP, BACK = 0.1, 5  # seconds between those that are compared for that, and with how many before
    CALM = 0.015  # how much of the picture may always change from one to the other

    def __init__(self, path):
        self.file, self.recent, self.asked = zipfile.ZipFile(path), {}, 0.0
        self.names = sorted(self.file.namelist())
        self.times = np.array([int(name.removesuffix(".jpg")) for name in self.names]) / 1000
        self.begins, self.long = float(self.times[1]), float(self.times[-1])
        self.room = self._read(0)  # the empty one, from when you had just left it
        self.checked = False  # whether the camera is still where it was

    def begin_empty(self, sees):
        """Let it begin just before any bit of you comes into the picture, however long you've waited beside it. The
        empty room is from then too. It has the same light, and your chair stands the same way, so nothing has to fade
        when you're gone. `sees` tells where somebody is in a picture, from 0 to 1. It doesn't notice only an arm."""
        nobody = np.mean(sees(self.room) > 0.5)  # a coat on a chair looks like somebody
        times, cells, changes, before = np.arange(self.begins, self.long, self.STEP), [], [], False
        for i, at in enumerate(times):
            picture = self.picture(at)
            cells.append(_cells(picture))
            changes.append(_changed(cells[max(0, i - self.BACK)], cells[i]))
            if i % 2 == 0:
                there = np.mean(sees(picture) > 0.5) > nobody + 0.005
                if there and before:
                    break
                before = there
        else:
            return
        calm = max(self.CALM, 2 * np.percentile(changes[1:], 25))
        last = next((i for i in range(len(changes) - 1, 0, -1) if changes[i] <= calm), 0)
        begins = min(times[last] - self.LEAD, self.long - self.LEAST)
        number = max(1, int(np.searchsorted(self.times, begins, "right")) - 1)
        self.begins, self.room = float(self.times[number]), self._read(number)

    def picture(self, at):
        """What could be seen this many seconds after it began. In slow motion it's a mix of the two pictures around
        that moment, or it would jerk."""
        after = min(max(1, int(np.searchsorted(self.times, at))), len(self.times) - 1)
        before = after - 1
        share = float(np.clip((at - self.times[before]) / (self.times[after] - self.times[before]), 0, 1))
        slow, self.asked = abs(at - self.asked) < self.times[after] - self.times[before], at
        if not slow or not 0.1 < share < 0.9:
            return self._read(after if share >= 0.5 else before)
        # Time runs back, so the later one is still known from the last time
        return cv2.addWeighted(self._read(after), share, self._read(before), 1 - share, 0)

    def _read(self, number):
        if number not in self.recent:
            data = np.frombuffer(self.file.read(self.names[number]), np.uint8)
            self.recent = dict([*self.recent.items()][-1:])  # only two at a time
            self.recent[number] = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return self.recent[number]

    def close(self):
        self.file.close()


def load(path, width, height, sees=None):
    """The film in this file, or None if there's none that can be used. With `sees`, it begins when you come in, see
    `Film.begin_empty`."""
    if not path.exists():
        return None
    film = None
    try:
        film = Film(path)
        if film.room.shape == (height, width, 3) and film.long > 0:
            if sees:
                film.begin_empty(sees)
            return film
        problem = "it has another size"
    except Exception as error:
        problem = error
    log.warning("Can't use %s (%s)", path.name, problem)
    if film:
        film.close()
    return None


def save(path, pictures):
    """`pictures` are times in seconds and JPEGs. The old film stays until the new one is complete."""
    part = path.with_suffix(".part")
    with zipfile.ZipFile(part, "w") as file:
        for at, jpeg in pictures:
            file.writestr(f"{round(1000 * at):06}.jpg", jpeg)
    os.replace(part, path)


class Entrance:
    """Films how you come in. First it waits until nobody's there, then it films until you sit still."""

    EMPTY, SEEN = 1.0, 0.02  # seconds that nobody may be seen first, and how much of the picture isn't somebody yet
    PATIENCE = 40  # seconds, until you've left, and then until you come back
    CALM, LEAD = 0.02, 4.0  # how much of the picture always counts as calm, and how long you take to be seen at most
    EARLIER = 1.2  # seconds that it keeps from before the last calm moment
    AFTER = 0.3  # seconds that it keeps from when you sat still
    SITS, LONGEST, SHORTEST = 1.3, 15.0, 1.0  # seconds that you sit still at the end, and of all of it
    BACK = 0.4  # seconds between two pictures that are compared, to see what moves
    QUALITY = 90

    def __init__(self, now):
        self.state, self.since, self.clear = "leave", now, None  # then "come", "film" and "over"
        self.problem, self.pictures = "", []  # times and JPEGs
        self.lately, self.moved, self.waiting, self.empty = deque(), deque(), deque(), deque(maxlen=9)
        self.still, self.here, self.seen, self.nobody, self.beeps = None, False, 0, 0.0, False

    @property
    def text(self):
        return {"leave": "Step out of the picture", "come": "Now come in and sit down",
                "film": "Filming you. Sit still for a moment when you're there"}.get(self.state, self.problem)

    def look(self, now, frame, person):
        """`person` is where somebody is in the picture, from 0 to 1. `beeps` is True once, when you can come in."""
        there = float(np.mean(person > 0.5))
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (80, 45), interpolation=cv2.INTER_AREA)
        small = small.astype(np.int16)
        self.lately.append((now, small))
        while now - self.lately[0][0] > self.BACK and len(self.lately) > 2:
            self.lately.popleft()
        before = self.lately[0][1] + 4
        light = np.median((small + 4) / before)  # that isn't a movement
        self.moved.append((now, np.mean(np.abs(small + 4 - light * before) > 10)))
        while now - self.moved[0][0] > 3:
            self.moved.popleft()
        self.beeps = False
        if self.state == "leave":
            self._leave(now, frame, there)
        elif self.state == "come":
            self._come(now, frame, there)
        elif self.state == "film":  # measured: up to 0.02 changes when you sit calmly, and from 0.06 when you don't
            moves = np.mean(np.abs(small - self.lately[0][1]) > 6) > max(0.01, 0.07 * there)
            self._film(now, frame, there, moves)

    def _leave(self, now, frame, there):
        if there > self.SEEN:
            self.clear, self.nobody = None, 0.0
            self.empty.clear()
            self.moved.clear()
            if now - self.since > self.PATIENCE:
                self._end("I could still see someone. Step out of the picture, then try it again")
            return
        self.clear, self.nobody = self.clear or now, max(self.nobody, there)  # a coat on a chair looks like somebody
        self.empty.append(frame)
        if now - self.clear >= self.EMPTY:
            self.first = np.median(np.stack(self.empty), axis=0).astype(np.uint8)
            self.empty.clear()
            self.state, self.since, self.beeps = "come", now, True

    def _come(self, now, frame, there):
        """The film begins a bit before the last calm moment without you. Until then, you may wait beside the picture,
        and the webcam may get used to the light. `Film.begin_empty` takes the empty room from there."""
        self.waiting.append((now, self._jpeg(frame)))
        moved = [share for _, share in self.moved]
        calm = moved[-1] < max(self.CALM, 1.5 * np.percentile(moved, 25))  # your chair may still turn meanwhile
        while self.waiting[0][0] < now - (self.EARLIER if calm else self.LEAD):
            self.waiting.popleft()
        self.seen = self.seen + 1 if there > self.nobody + 0.005 else 0
        if self.seen == 2:
            self.pictures, self.state, self.since, self.still = [*self.waiting], "film", now, now
        elif now - self.since > self.PATIENCE:
            self._end("Nobody came in. Try it again")

    def _film(self, now, frame, there, moves):
        self.pictures.append((now, self._jpeg(frame)))
        self.here = there > 2 * self.SEEN
        if moves or not self.here:
            self.still = now
        if now - self.still >= self.SITS or now - self.pictures[0][0] >= self.LONGEST:
            self.stop(now)

    def stop(self, now):
        """You've come in, or you don't want to any more."""
        if self.state != "film" or now - self.since < self.SHORTEST:
            self._end("Stopped")
        elif not self.here:
            self._end("You weren't there at the end. Try it again")
        else:
            begins, ends = self.pictures[0][0] - 1 / 30, max(self.still + self.AFTER, self.since + self.SHORTEST)
            film = [(at - begins, jpeg) for at, jpeg in self.pictures if at <= ends]
            self.pictures = [(0.0, self._jpeg(self.first)), *film]
            self._end("")

    def _end(self, problem):
        self.state, self.problem = "over", problem
        self.pictures = [] if problem else self.pictures

    def _jpeg(self, frame):
        return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.QUALITY])[1].tobytes()
