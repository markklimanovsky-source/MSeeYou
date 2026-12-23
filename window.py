"""MSeeYou's window: the picture, the everyday buttons, and pages for the characters and settings."""
import ctypes
import logging
import time
import tkinter as tk

import cv2
import numpy as np

import winbits
from version import VERSION

BACK, PANEL, RAISED, TEXT, DIM = "#17121f", "#241c31", "#3b2e52", "#f3effa", "#a79dba"
PURPLE, GREEN, RED = "#be96f5", "#5fd46b", "#e87878"
SPACE, ESC, BACKSPACE = 0x20, 0x1B, 0x08
log = logging.getLogger("mseeyou")


def bgr(colour):
    return tuple(int(colour[i:i + 2], 16) for i in (5, 3, 1))


class Window:
    """Hidden until `open`. Buttons call the app; `show` keeps what they say up to date.

    Nothing here may wait for you, such as a menu or a message box: Discord's picture would freeze.
    """

    ACROSS = 3  # characters in a row

    def __init__(self, app, icon=None):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on high-resolution screens
        except OSError:
            pass
        self.app, self.visible, self.capturing, self.drawn = app, False, False, None
        self.shown, self.odd, self.pressing = {}, False, ""
        self.under_mouse = None  # Hide or Quit, which are explained while you point at them
        self.root = tk.Tk(className="MSeeYou")
        self.root.withdraw()
        self.root.title("MSeeYou")
        self.root.configure(bg=BACK)
        self.root.resizable(False, False)
        self.root.report_callback_exception = lambda *error: log.error("Window", exc_info=error)
        self.root.protocol("WM_DELETE_WINDOW", app.quit)
        self.root.bind("<KeyPress>", self._key)
        self.root.bind("<FocusOut>", lambda event: self.capture(False))
        if icon:
            self.root.iconbitmap(default=str(icon))
        self.scale = min(1.5, max(1.0, self.root.winfo_fpixels("1i") / 96))
        self.size = self.px(640), self.px(360)
        self.switches = {on: self._switch_picture(on) for on in (False, True)}
        self.main, self.picker, self.settings = self.pages = [
            tk.Frame(self.root, bg=BACK) for _ in range(3)]
        for page in self.pages:
            page.grid(row=0, column=0, sticky="nsew")
        self._build_main()
        self._build_picker()
        self._build_settings()
        self.turn_to(self.main)
        self.root.update_idletasks()
        self.handler = winbits.block_alt_menu(self.handle)
        dark = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(self.handle, 20, ctypes.byref(dark), 4)

    # -- building

    def px(self, n):
        return round(n * self.scale)

    def font(self, size, weight="normal"):
        return "Segoe UI", -self.px(size), weight

    def _button(self, parent, text, action, colour=RAISED, ink=TEXT):
        # Not reachable with Tab: Space would press it, and Space must always mean stop
        return tk.Button(parent, text=text, command=action, bg=colour, fg=ink, relief="flat", bd=0,
                         activebackground=PURPLE, activeforeground=BACK, takefocus=0, cursor="hand2",
                         font=self.font(14), padx=self.px(16), pady=self.px(8))

    def _switch_picture(self, on):
        w, h, k = self.px(42), self.px(22), 8  # drawn 8 times larger, for smooth edges
        big = np.full((h * k, w * k, 3), bgr(PANEL), np.uint8)
        r = h * k // 2
        colour = bgr(GREEN if on else "#5a4f6e")
        cv2.rectangle(big, (r, 0), (w * k - r, h * k), colour, -1)
        for x in (r, w * k - r):
            cv2.circle(big, (x, r), r, colour, -1)
        cv2.circle(big, (w * k - r if on else r, r), round(r * 0.74), (255, 255, 255), -1)
        small = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
        return tk.PhotoImage(master=self.root, data=cv2.imencode(".png", small)[1].tobytes())

    def _build_main(self):
        page, gap, now = self.main, self.px(12), time.perf_counter
        self.photo = tk.PhotoImage(master=self.root, width=self.size[0], height=self.size[1])
        self.picture = tk.Label(page, image=self.photo, bd=0, bg=BACK)
        self.picture.pack()
        self.status = tk.Label(page, bg=BACK, fg=TEXT, font=self.font(15), anchor="w",
                               justify="left", wraplength=self.size[0] - 3 * gap)
        self.status.pack(fill="x", padx=gap, pady=(gap, 0))

        self.save = self._button(page, "Save background", lambda: self.app.save_background(now()),
                                 PURPLE, BACK)
        self.enable = self._button(page, "Turn gestures back on", self.app.toggle_enabled, PURPLE, BACK)
        self.film = self._button(page, "", lambda: self.app.film_entrance(now()))
        self.chosen = tk.Frame(page, bg=PANEL, cursor="hand2")
        self.chosen.pack(fill="x", padx=gap, pady=(gap, 0))
        self.change = self._button(self.chosen, "Change character", lambda: self.turn_to(self.picker))
        self.change.pack(side="right", padx=gap)
        self.chosen_name, self.chosen_gesture = self._title_and_text(self.chosen)
        for part in (self.chosen, self.chosen_name, self.chosen_gesture):
            part.bind("<Button-1>", lambda event: self.turn_to(self.picker))

        tk.Label(page, text=f"Version {VERSION}", bg=BACK, fg=DIM, font=self.font(11)
                 ).pack(side="bottom", anchor="e", padx=gap, pady=(0, self.px(6)))
        self.foot = tk.Frame(page, bg=BACK)
        self.foot.pack(side="bottom", fill="x", padx=gap, pady=(gap, self.px(6)))
        self.everyday = tk.Frame(self.foot, bg=BACK)
        self.practice = self._button(self.everyday, "", lambda: self.app.practice(now()))
        self.practice.pack(side="left")
        self._button(self.everyday, "Try the effect", lambda: self.app.try_effect(now())
                     ).pack(side="left", padx=gap)
        self.hide_button = self._button(self.everyday, "Hide", self.app.hide)
        self.quit_button = self._button(self.everyday, "Quit", self.app.quit)
        self.quit_button.pack(side="right")
        self.hide_button.pack(side="right", padx=gap)
        self._button(self.everyday, "Settings", lambda: self.turn_to(self.settings)
                     ).pack(side="right")
        for button in (self.hide_button, self.quit_button):
            button.bind("<Enter>", lambda event: self._point_at(event.widget), add=True)
            button.bind("<Leave>", lambda event: self._point_at(None), add=True)
        self.stop = self._button(self.foot, "", lambda: self.app.stop(now()), RED, BACK)

    def _title_and_text(self, box, title="", text="", wrap=0):
        gap = self.px(12)
        title = tk.Label(box, text=title, bg=PANEL, fg=TEXT, font=self.font(15, "bold"))
        text = tk.Label(box, text=text, bg=PANEL, fg=DIM, font=self.font(12), justify="left",
                        wraplength=wrap)
        title.pack(anchor="w", padx=gap, pady=(self.px(6), 0))
        text.pack(anchor="w", padx=gap, pady=(0, self.px(7)))
        return title, text

    def _head(self, page, title):
        gap = self.px(12)
        head = tk.Frame(page, bg=BACK)
        head.pack(fill="x", padx=gap, pady=gap)
        self._button(head, "Back", lambda: self.turn_to(self.main)).pack(side="left")
        tk.Label(head, text=title, bg=BACK, fg=TEXT, font=self.font(18, "bold")
                 ).pack(side="left", padx=gap)

    def _build_picker(self):
        self._head(self.picker, "Characters")
        gap = self.px(12)
        cards = tk.Frame(self.picker, bg=BACK)
        cards.pack(fill="x", padx=gap // 2)
        for column in range(self.ACROSS):
            cards.columnconfigure(column, weight=1, uniform="cards")
        self.card = {}
        for i, (name, character) in enumerate(self.app.characters.items()):
            card = tk.Frame(cards, bg=PANEL, cursor="hand2", highlightthickness=self.px(2))
            card.grid(row=i // self.ACROSS, column=i % self.ACROSS, sticky="nsew",
                      padx=gap // 2, pady=(0, gap))
            parts = self._title_and_text(card, character.name, character.gesture,
                                         self.size[0] // self.ACROSS - 4 * gap)
            for part in (card, *parts):
                part.bind("<Button-1>", lambda event, name=name: self.pick(name))
            self.card[name] = card

    def _build_settings(self):
        page, gap = self.settings, self.px(12)
        self._head(page, "Settings")

        def row(title, about):
            line = tk.Frame(page, bg=PANEL)
            line.pack(fill="x", padx=gap, pady=(0, self.px(5)))
            words = tk.Frame(line, bg=PANEL)
            words.pack(side="left", padx=gap, pady=self.px(5))
            tk.Label(words, text=title, bg=PANEL, fg=TEXT, font=self.font(14)).pack(anchor="w")
            below = tk.Label(words, text=about, bg=PANEL, fg=DIM, font=self.font(12))
            below.pack(anchor="w")
            return line, below

        def button(line, text, action):
            made = self._button(line, text, action)
            made.pack(side="right", padx=gap)
            return made

        def switch(line, action):
            made = tk.Label(line, bg=PANEL, cursor="hand2")
            made.bind("<Button-1>", lambda event: action())
            made.pack(side="right", padx=gap)
            return made

        line, _ = row("Enabled", "When it's off, gestures do nothing and Discord just gets your webcam")
        self.enabled = switch(line, self.app.toggle_enabled)
        line, self.background = row("Empty background", "")
        button(line, "Save", self._save_background)
        line, _ = row("Start with Discord", "Opens by itself, without a window, whenever Discord is open")
        self.automatic = switch(line, self.app.toggle_automatic)
        line, self.key_help = row("Key to show MSeeYou", "")
        self.key_button = button(line, "", lambda: self.capture(not self.capturing))
        line, _ = row("In the Start menu", "Search for MSeeYou to open it")
        self.start_menu = switch(line, self.app.toggle_start_menu)
        line, _ = row("Sound in the call", "Plays it only into the call, to test VB-CABLE")
        button(line, "Test", self.app.test_call_sound)
        self.note = tk.Label(page, bg=BACK, fg=TEXT, font=self.font(13), anchor="w",
                             justify="left", wraplength=self.size[0] - 3 * gap)
        self.note.pack(fill="x", padx=gap, pady=(self.px(4), gap))

    # -- what you do

    def turn_to(self, page):
        self.capture(False)
        self.page = page
        page.tkraise()

    def pick(self, name):
        self.app.pick(name)
        self.turn_to(self.main)

    def _point_at(self, button):
        self.under_mouse = button

    def _explained(self):
        """What the button under the mouse does, or ""."""
        if self.under_mouse is self.hide_button:
            key = f" or {winbits.spell(self.app.show_key)}" if self.app.show_key else ""
            return f"Keeps running. The icon by the clock{key} brings it back"
        if self.under_mouse is self.quit_button:
            return "Like the red X. " + ("It opens again the next time you start Discord"
                                         if self.app.automatic
                                         else "Gestures stop working until you open it again")
        return ""

    def _save_background(self):
        self.turn_to(self.main)  # where you can see the countdown and yourself
        self.app.save_background(time.perf_counter())

    def _key(self, event):
        if self.capturing:
            self._captured(event.keycode)
        elif event.keycode == SPACE:
            self.app.stop(time.perf_counter())
        elif event.keycode == ESC:
            if self.page is not self.main:
                self.turn_to(self.main)
            else:
                self.app.hide()
        return "break"

    def capture(self, on):
        """Wait for the new key combination. The old one is off meanwhile, so you can press it."""
        if on != self.capturing:
            self.capturing, self.pressing = on, ""
            self.app.stop_listening() if on else self.app.listen()

    def _captured(self, code):
        held = winbits.held_keys()
        name = winbits.key_name(code)
        if code == ESC:
            self.capture(False)
        elif code == BACKSPACE:
            self.app.set_show_key("")
            self.capture(False)
        elif code in winbits.MODIFIER_CODES:
            self.pressing = winbits.spell("+".join(held)) + " + ..."
        elif name is None:
            self.app.say("Use a letter, a number or an F-key")
        elif self.app.set_show_key("+".join([*held, name])):
            self.capture(False)

    # -- what you see

    @property
    def handle(self):
        return ctypes.c_void_p(int(self.root.wm_frame(), 16))

    def open(self):
        """Show the window, in front of the others."""
        self.refresh(time.perf_counter())
        self.root.deiconify()
        self.root.lift()
        self.visible = True
        self.root.update_idletasks()
        winbits.to_front(self.handle)
        self.root.focus_force()

    def hide(self):
        self.turn_to(self.main)
        self.root.withdraw()
        self.visible, self.under_mouse = False, None

    def show(self, picture, now):
        """Draw the newest picture and handle clicks. Needed while hidden too, or Windows thinks
        that the program hangs."""
        if self.visible:
            self.odd = not self.odd  # the effects need the time more than this small copy does
            if self.page is self.main and (self.odd or self.app.state != "leaving"):
                self._draw(picture)
            self.refresh(now)
        self.root.update()

    def _draw(self, picture):
        if picture is None:
            if self.drawn is None:
                return
            view = np.full((self.size[1], self.size[0], 3), bgr(PANEL)[::-1], np.uint8)
        else:
            view = cv2.flip(cv2.resize(picture, self.size, interpolation=cv2.INTER_AREA), 1)
            view = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
        self.drawn = None if picture is None else True
        self.photo.configure(data=b"P6 %d %d 255 " % self.size + view.tobytes(), format="PPM")

    def _set(self, part, **options):
        """Change a part only if it's different, because that takes time."""
        if self.shown.get(part) != options:
            self.shown[part] = options
            part.configure(**options)

    def _place(self, part, on, **where):
        if bool(part.winfo_manager()) != on:
            part.pack(**where) if on else part.pack_forget()

    def refresh(self, now):
        app, gap = self.app, self.px(12)
        busy = app.state in ("leaving", "gone") or bool(app.filming)
        self._set(self.status, text=not busy and self._explained() or app.status(now))
        self._set(self.note, text=app.message if now < app.message_until else "")
        above = dict(before=self.chosen, fill="x", padx=gap, pady=(gap, 0))
        self._place(self.save, app.enabled and not app.room.saved and not app.filming, **above)
        self._place(self.enable, not app.enabled, **above)
        self._place(self.film, app.enabled and hasattr(app.character, "film") and not busy, **above)
        self._set(self.film, text="Record yourself coming in" + (
            " again" if getattr(app.character, "film", None) else ", to turn back time"))
        self._set(self.chosen_name, text=app.character.name)
        self._set(self.chosen_gesture, text=app.character.gesture)
        for name, card in self.card.items():
            edge = PURPLE if name == app.choice else PANEL
            self._set(card, highlightbackground=edge, highlightcolor=edge)
        on = now < app.practice_until
        self._set(self.practice, text="Practice is on" if on else "Practice",
                  bg=GREEN if on else RAISED, fg=BACK if on else TEXT)
        self._place(self.stop, busy, fill="x")
        self._place(self.everyday, not busy, fill="x")
        self._set(self.stop, text="Stop and stay in the call (Space)" if app.for_real and not app.filming
                  else "Stop (Space)")

        self._set(self.background, text="Saved. Do it again if the camera or the light changes"
                  if app.room.saved else "Not saved yet, so you'll leave a smudge behind")
        self._set(self.enabled, image=self.switches[app.enabled])
        self._set(self.automatic, image=self.switches[app.automatic])
        self._set(self.start_menu, image=self.switches[app.in_start_menu])
        self._set(self.key_button, text=(self.pressing or "Press the keys...") if self.capturing
                  else winbits.spell(app.show_key) or "None", bg=PURPLE if self.capturing else RAISED,
                  fg=BACK if self.capturing else TEXT)
        self._set(self.key_help, text="Esc cancels, Backspace removes it" if self.capturing
                  else "Brings this window back while it's hidden")

    def destroy(self):
        self.root.destroy()
