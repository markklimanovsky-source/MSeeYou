"""Waits quietly for Discord. While Discord is open MSeeYou runs without a window; when Discord
closes, so does MSeeYou. Windows starts this at sign-in if it's been turned on (key 4)."""
import subprocess
import sys
import time
from pathlib import Path

import winbits

APP = [winbits.PYTHONW, str(Path(__file__).resolve().parent / "app.py"), "--background"]


def watch(run=lambda: subprocess.run(APP).returncode, sleep=time.sleep):
    while winbits.starts_with_windows():
        if not winbits.discord_running():
            sleep(3)
            continue
        result = run()
        if result == winbits.TURNED_OFF:
            while winbits.discord_running():  # stay off until Discord is restarted
                sleep(3)
        elif result != 0:
            sleep(20)  # already open, or the camera is taken: try again in a while


if __name__ == "__main__":
    if "--on" in sys.argv:
        winbits.start_with_windows(True)
    if winbits.Instance("MSeeYouBackground").first:
        watch()
