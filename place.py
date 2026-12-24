"""Your own picture behind Doctor Strange's ring: asking for it, reading it from any file, and keeping it."""
import logging
import os

import cv2
import numpy as np

import winbits

# What you can choose from. Nobody knows every ending, so the second one shows all files
KINDS = (("Pictures", "*.jpg;*.jpeg;*.jfif;*.png;*.webp;*.gif;*.bmp;*.tif;*.tiff;*.heic;*.heif;*.avif;*.jxl;*.jp2"),
         ("All files", "*.*"))
WIDTH, HEIGHT = 1280, 720  # what it has to fill, and more isn't needed
LONG = 2  # times as wide as it's high, or the other way round. The ring never shows more of a picture
LARGEST = 300_000_000  # bytes. No picture has so many, but a film that's chosen by mistake would fill the memory
log = logging.getLogger("mseeyou")


def choose(window, path):
    """Ask for a picture, in front of this window, and keep it at `path`. It waits for you, so it needs a thread of its
    own. Returns the picture, or None, and what's wrong with it if you've chosen something else."""
    try:
        file = winbits.ask_for_file(window, "Choose a picture for the portal", KINDS)
        if not file:
            return None, ""
        picture = read(file)
        if picture is None:
            return None, "That can't be read. Save it as a JPG or PNG, then choose that"
        keep(picture, path)
        return picture, ""
    except Exception:  # it's any file, and anybody's program that opens it for Windows
        log.exception("The picture for the portal")
        return None, "That didn't work. Try it again, or choose another picture"


def read(file):
    """The picture in this file, without what the portal has no use for, or None if nobody can read it."""
    picture = _decoded(np.fromfile(file, np.uint8)) if os.path.getsize(file) <= LARGEST else None
    if picture is None:
        found = winbits.picture_of(file, LONG * WIDTH)
        if found is None:
            return None
        wide, high, colours = found
        picture = np.frombuffer(colours, np.uint8).reshape(high, wide, 4)[..., :3]
    h, w = picture.shape[:2]
    high, wide = min(h, LONG * w), min(w, LONG * h)
    top, left = (h - high) // 3, (w - wide) // 2
    picture = picture[top:top + high, left:left + wide]
    size = max(WIDTH / wide, HEIGHT / high)
    if size >= 1:
        return picture.copy()
    return cv2.resize(picture, (round(size * wide), round(size * high)), interpolation=cv2.INTER_AREA)


def _decoded(data):
    """What OpenCV makes of a file, or None. Where you can see through a picture it's black, or light if the rest of it
    is dark."""
    try:
        whole = None if data[:2].tobytes() == b"\xff\xd8" else cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if whole is None or whole.ndim < 3 or whole.shape[2] < 4:
            return cv2.imdecode(data, cv2.IMREAD_COLOR)  # this also turns it the way that the camera was held
        if whole.dtype != np.uint8:
            whole = cv2.convertScaleAbs(whole, alpha=1 / 257)
        solid = cv2.cvtColor(whole[..., 3], cv2.COLOR_GRAY2BGR)
        picture = cv2.multiply(whole[..., :3], solid, scale=1 / 255)
        dark = picture.mean() < 70 / 255 * solid.mean()
        return cv2.addWeighted(picture, 1, cv2.bitwise_not(solid), 0.85 if dark else 0, 0)
    except cv2.error:
        return None


def keep(picture, path):
    """Save it, so that it doesn't matter what happens to the file that it came from."""
    new = path.with_suffix(".new")
    cv2.imencode(".jpg", picture, (cv2.IMWRITE_JPEG_QUALITY, 95))[1].tofile(new)
    os.replace(new, path)


def load(path):
    """The one that was kept, or None."""
    return _decoded(np.fromfile(path, np.uint8)) if path.exists() else None
