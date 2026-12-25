"""Playing the characters' sounds, on your speakers and also into the VB-CABLE that the call listens
to, if there is one. Thanos' snap and whoosh are made here from scratch; others are in `sounds`.
"""
import logging

import numpy as np

RATE = 48000
STEP = 0.05  # seconds, for measuring loudness
TAIL = 0.3  # seconds the whoosh lasts after the body has gone
LOUDNESS = 0.06  # of the whoosh at its peak, well below the snap
log = logging.getLogger("mseeyou")


def _band(noise, low, high):
    """Keep only the frequencies between `low` and `high`, with soft edges."""
    f = np.fft.rfftfreq(noise.shape[-1], 1 / RATE)
    shape = 1 / (1 + (low / np.maximum(f, 1)) ** 6) / (1 + (f / high) ** 6)
    out = np.fft.irfft(np.fft.rfft(noise) * shape, noise.shape[-1])
    return out / (out.std() + 1e-9)


def make(seconds, side, seed=7):
    """Stereo samples of one whoosh. It drifts to the side the wind blows: -1 left, +1 right."""
    rng = np.random.default_rng(seed)
    n = int((seconds + TAIL) * RATE)
    x = np.arange(n) / n
    # A single swell. Steady noise, or noise with a low rumble, sounds like standing in the wind
    swell = np.where(x < 0.35, np.sin(np.pi / 2 * x / 0.35) ** 2,
                     np.cos(np.pi / 2 * (x - 0.35) / 0.65) ** 2)
    pitch = np.log2(450) + 1.7 * swell  # rises to about 1500 Hz as it passes, then sinks again
    whoosh = np.zeros((2, n))
    for centre in np.geomspace(350, 3000, 8):
        near = np.exp(-((np.log2(centre) - pitch) / 0.6) ** 2)
        whoosh += near * _band(rng.normal(size=(2, n)), centre / 1.25, centre * 1.25)
    whoosh *= swell
    lean = 0.6 * side * x
    whoosh *= np.stack([1 - np.maximum(0, lean), 1 + np.minimum(0, lean)])
    loudest = np.sqrt((whoosh[:, int(0.25 * n):int(0.45 * n)] ** 2).mean())
    return (LOUDNESS * whoosh / loudest).T.astype(np.float32)


def make_snap(seed=3):
    """Mono: a sharp click with a metallic ring, a deep boom and a big empty room around it."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(2.6 * RATE)) / RATE
    click = np.exp(-t / 0.004) * _band(rng.normal(size=len(t)), 1200, 7000)
    for pitch, last, loud in ((1350, 0.012, 1.2), (2300, 0.009, 0.9)):  # the hollow of the palm
        click += loud * np.exp(-t / last) * np.sin(2 * np.pi * pitch * t)
    ring = sum(np.exp(-t / last) * np.sin(2 * np.pi * pitch * t) for pitch, last in
               ((523, 0.5), (1187, 0.38), (1931, 0.3), (2875, 0.22), (4210, 0.15)))
    boom = np.exp(-t / 0.55) * np.sin(2 * np.pi * (34 * t + 2.5 * (1 - np.exp(-t / 0.06))))
    room = np.exp(-t / 0.45) * _band(rng.normal(size=len(t)), 250, 3500)
    size = 2 * len(t)
    echo = np.fft.irfft(np.fft.rfft(click, size) * np.fft.rfft(room, size), size)[:len(t)]
    mix = click / np.abs(click).max() + 0.05 * ring + 0.35 * boom + 0.22 * echo / np.abs(echo).max()
    return (mix / np.abs(mix).max() * np.clip((t[-1] - t) / 0.4, 0, 1)).astype(np.float32)


def load(path, longest=6.0, trim=True):
    """Stereo samples from an MP3, WAV or M4A, read by Windows. Starts right on the sound, if you `trim` it."""
    import cv2
    reader = cv2.VideoCapture(str(path), cv2.CAP_MSMF, [
        cv2.CAP_PROP_AUDIO_STREAM, 0, cv2.CAP_PROP_VIDEO_STREAM, -1,
        cv2.CAP_PROP_AUDIO_DATA_DEPTH, cv2.CV_16S])
    try:
        if not reader.isOpened():
            raise ValueError("Windows can't read it")
        first, count, rate = (int(reader.get(p)) for p in (
            cv2.CAP_PROP_AUDIO_BASE_INDEX, cv2.CAP_PROP_AUDIO_TOTAL_CHANNELS,
            cv2.CAP_PROP_AUDIO_SAMPLES_PER_SECOND))
        parts, length = [], 0
        while length < 60 * rate and reader.grab():
            parts.append(np.stack([reader.retrieve(flag=first + i)[1].ravel()
                                   for i in range(count)], 1))
            length += len(parts[-1])
    finally:
        reader.release()
    samples = np.concatenate(parts).astype(np.float32) if parts else np.zeros((1, 1), np.float32)
    samples = samples[:, [0, -1 if count == 2 else 0]]
    peak = np.abs(samples).max()
    if peak < 1:
        raise ValueError("it's silent")
    samples = samples[np.argmax(np.abs(samples).max(axis=1) > 0.05 * peak) if trim else 0:] / peak
    at = np.arange(int(min(len(samples) / rate, longest) * RATE)) * rate / RATE
    samples = np.stack([np.interp(at, np.arange(len(samples)), side) for side in samples.T], 1)
    fade = min(len(samples), RATE // 2)
    samples[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return samples.astype(np.float32)


def cut(samples, seconds, fade):
    """The first `seconds` of it. If that cuts something off, it fades out over the last `fade`."""
    size, fade = round(seconds * RATE), round(fade * RATE)
    if len(samples) <= size:
        return samples
    samples = samples[:size].copy()
    fade = min(size, fade)
    samples[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
    return samples


def wind_up(samples, seconds):
    """The start of a sound played backwards, louder and higher towards the end. Then it can start."""
    x = np.linspace(0, 1, round(seconds * RATE))
    speed = 0.55 + 1.1 * x
    back = np.cumsum(speed[::-1])[::-1]
    at = np.arange(len(samples))
    return np.stack([np.interp(back, at, side, right=0) * x ** 1.6 for side in samples.T], 1).astype(np.float32)


def levels(samples):
    """How loud it is in each STEP."""
    size = int(RATE * STEP)
    whole = samples[:max(1, len(samples) // size) * size].mean(axis=1)
    return np.sqrt((whole.reshape(-1, min(size, len(whole))) ** 2).mean(axis=1))


def ticks(samples):
    """When something short can be heard, such as the ticks of a clock, in seconds."""
    size, near = RATE // 200, 13
    level = np.convolve(samples.mean(axis=1) ** 2, np.ones(2 * size) / (2 * size), "same")[::size]
    level = np.pad(np.sqrt(np.maximum(0, level)), near)
    found = []
    for i in np.nonzero(level > 0.22 * level.max())[0]:
        before, after = level[i - near:i], level[i + 1:i + 1 + near]
        # It's the loudest there, and quieter both before and after it. A hum isn't
        if level[i] >= max(before.max(), after.max()) and max(before.min(), after.min()) < 0.6 * level[i]:
            found.append(i - near)
    return np.array(found) * size / RATE


def yours(folder, name):
    """Your own sound if `folder` has a snap.mp3, for example, or else None."""
    for path in sorted(folder.glob(f"{name}.*")):
        if path.suffix.lower() in (".mp3", ".wav", ".m4a"):
            try:
                samples = load(path)
                log.info("Your own sound: %s", path.name)
                return samples
            except Exception as problem:
                log.warning("Couldn't use %s (%s). Using the built-in one", path.name, problem)
    return None


def built_in_snap():
    return np.repeat(make_snap()[:, None], 2, axis=1)


def together(snap, dust, pause):
    """The snap, and the dust starting `pause` seconds after it."""
    start = int(pause * RATE)
    mix = np.zeros((max(len(snap), start + len(dust)), 2), np.float32)
    mix[:len(snap)] += 0.8 * snap
    mix[start:start + len(dust)] += dust
    return mix * min(1.0, 0.8 / np.abs(mix).max())


# ------------------------------------------------- devices

_streams = []


def refresh():
    """Look for sound devices again: PortAudio only sees those that were there when it started.
    Nothing may be recording."""
    stop()  # an open stream wouldn't survive this
    try:
        import sounddevice as sd
        sd._terminate()
        sd._initialize()
    except Exception as problem:
        log.warning("Couldn't look for sound devices (%s)", problem)


def _find(kind, wanted):
    """The first Windows (WASAPI) device whose name fits, or None."""
    import sounddevice as sd
    for i, device in enumerate(sd.query_devices()):
        if "WASAPI" in sd.query_hostapis(device["hostapi"])["name"] \
                and device[f"max_{kind}_channels"] > 0 and wanted(device["name"]):
            return i
    return None


def cable():
    """The end of VB-CABLE that sound goes into, or None if it isn't installed."""
    return _find("output", lambda name: name.startswith("CABLE Input"))


def microphone():
    """The normal microphone, never the cable, even if that has become Windows' default."""
    import sounddevice as sd
    if not sd.query_devices(kind="input")["name"].startswith("CABLE"):
        return sd.default.device[0]
    return _find("input", lambda name: not name.startswith("CABLE"))


def _start(samples, device):
    import sounddevice as sd
    at = 0

    def fill(out, frames, *_):
        nonlocal at
        part = samples[at:at + frames]
        out[:len(part)] = part
        out[len(part):] = 0
        at += frames
        if len(part) < frames:
            raise sd.CallbackStop

    settings = None if device is None else sd.WasapiSettings(auto_convert=True)
    stream = sd.OutputStream(samplerate=RATE, channels=2, dtype="float32", device=device,
                             callback=fill, extra_settings=settings)
    _streams.append(stream)
    stream.start()


def play(samples, volume, to_call, to_you=True):
    """Play on your speakers, to the call if there's a cable to it, or both."""
    stop()
    for where in ("speakers",) * to_you + ("call",) * to_call:
        try:
            device = None if where == "speakers" else cable()
            if where == "speakers" or device is not None:
                _start(samples * volume, device)
        except Exception as problem:
            log.warning("Couldn't play the sound on the %s (%s)", where, problem)


def stop():
    while _streams:
        try:
            _streams.pop().close()
        except Exception as problem:
            log.warning("Couldn't stop the sound (%s)", problem)
