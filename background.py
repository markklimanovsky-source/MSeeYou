"""Waits quietly for Discord or Zoom. While one of them is open, MSeeYou runs without a window, and when they've
closed, so does MSeeYou. Windows starts this at sign-in if you've turned that on in Settings."""
import subprocess
import time

import winbits
from version import VERSION


def run_app():
    return subprocess.run(winbits.command("--background"), env=winbits.fresh()).returncode


def stay_off(sleep):
    """You chose Quit, so wait until one of them is opened again."""
    old = set(winbits.open_for_calls())
    while old:
        sleep(3)
        now = set(winbits.open_for_calls())
        if now - old:
            return
        old = now


def watch(turned_off, run=run_app, sleep=time.sleep):
    """`turned_off` tells whether you chose Quit since the last time it was asked."""
    while winbits.starts_with_windows():
        if turned_off():
            stay_off(sleep)
        if winbits.is_open() or not winbits.open_for_calls():
            sleep(3)
        elif run() not in (0, winbits.ALREADY_OPEN):
            sleep(20)  # the camera is taken, for example: try again in a while


def main():
    winbits.Instance(f"MSeeYouBackground {VERSION}")  # so that other versions can tell
    if winbits.Instance("MSeeYouBackground").first:
        watch(winbits.Instance(winbits.OFF).asked_to_show)
