"""Waits quietly for Discord. While Discord is open MSeeYou runs without a window; when Discord
closes, so does MSeeYou. Windows starts this at sign-in if it's been turned on (key 4)."""
import subprocess
import time

import winbits


def run_app():
    return subprocess.run(winbits.command("--background"), env=winbits.fresh()).returncode


def watch(run=run_app, sleep=time.sleep):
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


def main():
    if winbits.Instance("MSeeYouBackground").first:
        watch()
