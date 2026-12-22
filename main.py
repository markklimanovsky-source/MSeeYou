"""Starts MSeeYou, or with --watch the small program that waits for Discord."""
import sys

if __name__ == "__main__":
    if "--watch" in sys.argv:
        import background
        background.main()
    else:
        import app
        app.main()
