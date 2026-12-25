"""Your voice turning to dust: the microphone's level breaks up and dies away as you do.

Windows has one level per microphone, shared by every program, so this really does turn the
microphone down for a few seconds. With VB-CABLE, that's still your own microphone and not the cable,
so that the call keeps hearing the dust. The normal level is written to a file first, and put back when
the effect ends, when MSeeYou closes, or the next time it starts if it was cut off.
"""
import ctypes
import json
import logging
import os
import random
import threading
import time
from ctypes import wintypes as wt

import winbits
from winbits import _call, _guid, _release, ole32

P, PP = ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
log = logging.getLogger("mseeyou")
ole32.CoTaskMemFree.argtypes = [P]
ole32.PropVariantClear.argtypes = [P]


def _open(obj, slot, iid):
    """`obj.Activate(iid)` or `obj.QueryInterface(iid)`; None if it isn't available."""
    out = P()
    hr = _call(obj, 3, _guid(iid), 1, None, ctypes.byref(out), types=(P, wt.DWORD, P, PP)) \
        if slot == 3 else _call(obj, 0, _guid(iid), ctypes.byref(out), types=(P, PP))
    return out if hr == 0 else None


class Microphones:
    """Windows' microphone levels. Use it on one thread and close it there."""

    def __init__(self):
        ole32.CoInitializeEx(None, 0)
        self.finder = P()
        hr = ole32.CoCreateInstance(_guid("BCDE0395-E52F-467C-8E3D-C4579291692E"), None, 1,
                                    _guid("A95664D2-9614-4F35-A746-DE8DB63617E6"),
                                    ctypes.byref(self.finder))
        if hr != 0:
            raise OSError(f"Windows audio isn't available (0x{hr & 0xFFFFFFFF:08X})")

    def close(self):
        _release(self.finder)

    def used_by(self, pids):
        """IDs of the microphones these programs are recording from."""
        return self._which(lambda device: self._recorded_by(device, pids))

    def carrying_voice_to(self, pids):
        """IDs of the real microphones these programs hear you through. If they listen to a
        virtual cable, that's the one MSeeYou is listening to itself, or else all of them."""
        used, cables = self.used_by(pids), self.cables()
        real = [name for name in used if name not in cables]
        if len(real) == len(used):
            return real
        return real or [name for name in self.used_by([os.getpid()]) if name not in cables] \
            or [name for name in self.everything() if name not in cables]

    def everything(self):
        return self._which(lambda device: True)

    def cables(self):
        return self._which(lambda device: self._title(device).startswith("CABLE"))

    @staticmethod
    def _title(device):
        """The name Windows shows, such as "CABLE Output (VB-Audio Virtual Cable)"."""
        store, value = P(), (ctypes.c_uint64 * 3)()
        if _call(device, 4, 0, ctypes.byref(store), types=(wt.DWORD, PP)):
            return ""
        key = (ctypes.c_byte * 20)()
        ctypes.memmove(key, _guid("A45C254E-DF1C-4EFD-8020-67D146A850E0"), 16)
        key[16] = 14
        title = ""
        if _call(store, 5, key, value, types=(P, P)) == 0:
            if value[0] & 0xFFFF == 31 and value[1]:  # 31 = text
                title = ctypes.wstring_at(value[1])
            ole32.PropVariantClear(value)
        _release(store)
        return title

    def _which(self, wanted):
        found, devices, count = [], P(), wt.UINT()
        if _call(self.finder, 3, 1, 1, ctypes.byref(devices), types=(wt.DWORD, wt.DWORD, PP)):
            return found
        _call(devices, 3, ctypes.byref(count), types=(P,))
        for i in range(count.value):
            device, name = P(), P()
            if _call(devices, 4, i, ctypes.byref(device), types=(wt.UINT, PP)):
                continue
            if wanted(device) and \
                    _call(device, 5, ctypes.byref(name), types=(PP,)) == 0:
                found.append(ctypes.wstring_at(name.value))
                ole32.CoTaskMemFree(name)
            _release(device)
        _release(devices)
        return found

    def _recorded_by(self, device, pids):
        manager = _open(device, 3, "77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F")
        if not manager:
            return False
        sessions, count, found = P(), ctypes.c_int(), False
        if _call(manager, 5, ctypes.byref(sessions), types=(PP,)) == 0:
            _call(sessions, 3, ctypes.byref(count), types=(P,))
            for i in range(count.value):
                session, pid, state = P(), wt.DWORD(), ctypes.c_int()
                if _call(sessions, 4, i, ctypes.byref(session), types=(ctypes.c_int, PP)):
                    continue
                control = _open(session, 0, "BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D")
                if control:
                    _call(control, 14, ctypes.byref(pid), types=(P,))
                    _call(control, 3, ctypes.byref(state), types=(P,))
                    found |= pid.value in pids and state.value == 1  # 1 = recording now
                    _release(control)
                _release(session)
            _release(sessions)
        _release(manager)
        return found

    def _level(self, name):
        device = P()
        if _call(self.finder, 5, name, ctypes.byref(device), types=(wt.LPCWSTR, PP)):
            return None
        control = _open(device, 3, "5CDF2C82-841E-4546-9722-0CF74078229A")
        _release(device)
        return control

    def get(self, name):
        control, level = self._level(name), ctypes.c_float()
        if not control:
            return None
        _call(control, 9, ctypes.byref(level), types=(P,))
        _release(control)
        return level.value

    def set(self, name, level):
        control = self._level(name)
        if not control:
            return False
        hr = _call(control, 7, level, None, types=(ctypes.c_float, P))
        _release(control)
        return hr == 0


def crumble(progress, dice):
    """Voice level, 1 to 0. It sinks as you go, with more and longer gaps torn out of it."""
    if progress >= 1:
        return 0.0
    if dice.random() < 0.75 * progress:
        return 0.0
    return (1 - progress) ** 1.2


class VoiceDust(threading.Thread):
    """Breaks up the voice that these calls hear over `seconds`, then holds silence until `restore`."""

    STEP = 0.07  # about the length of a speech sound, so words shatter instead of just fading

    def __init__(self, calls, seconds, record, microphones=Microphones):
        super().__init__(daemon=True)
        self.calls, self.seconds, self.record, self.microphones = calls, seconds, record, microphones
        self.done = threading.Event()

    def run(self):
        try:
            mics = self.microphones()
        except OSError as problem:
            log.warning("Voice effect skipped: %s", problem)
            return
        try:
            normal = {name: mics.get(name) for name in mics.carrying_voice_to(winbits.pids_of(self.calls))}
            normal = {name: level for name, level in normal.items() if level}
            if not normal:
                log.info("Voice effect skipped: %s uses no microphone", " and ".join(self.calls))
                return
            self.record.write_text(json.dumps(normal), encoding="utf-8")
            try:
                start, dice, now = time.perf_counter(), random.Random(), 0.0
                while now < 1 and not self.done.wait(self.STEP):
                    now = (time.perf_counter() - start) / self.seconds
                    level = crumble(now, dice)
                    for name, full in normal.items():
                        mics.set(name, full * level)
                self.done.wait(30)  # whatever happens, never stay muted for long
            finally:
                put_back(self.record, mics)
        finally:
            mics.close()

    def restore(self):
        self.done.set()
        if self.is_alive():
            self.join(timeout=2)


def put_back(record, mics=None):
    """Restore the levels in `record`, if an effect was cut short or has just ended."""
    if not record.exists():
        return
    own = mics is None
    mics = Microphones() if own else mics
    try:
        normal = json.loads(record.read_text(encoding="utf-8"))
        if all([mics.set(name, level) for name, level in normal.items()]):
            record.unlink()
            log.info("Microphone back to normal")
        else:
            log.warning("Couldn't restore the microphone level. Check it in Windows Settings")
    finally:
        if own:
            mics.close()
