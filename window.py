"""MSeeYou's window: the picture, the everyday buttons, and pages for the characters and settings."""
import ctypes
import logging
import time
import tkinter as tk

import cv2
import numpy as np

import winbits
from characters import SECRET
from version import VERSION

BACK, PANEL, RAISED, TEXT, DIM = "#17121f", "#241c31", "#3b2e52", "#f3effa", "#a79dba"
PURPLE, GREEN, RED, KNOB = "#be96f5", "#5fd46b", "#e87878", "#5a4f6e"
SPACE, ESC, BACKSPACE = 0x20, 0x1B, 0x08
ROWS = {0x26: -1, 0x28: 1, 0x21: -4, 0x22: 4, 0x24: -1000, 0x23: 1000}  # up, down, page up and down, home, end
log = logging.getLogger("mseeyou")


def bgr(colour):
    return tuple(int(colour[i:i + 2], 16) for i in (5, 3, 1))


class Window:
    """Hidden until `open`. Buttons call the app; `show` keeps what they say up to date.

    Nothing here may wait for you, such as a menu or a message box: the others would see you freeze.
    """

    ACROSS, DOWN = 3, 4  # characters in a row, and rows that fill the page. You scroll to the others
    CODE = 0x26, 0x26, 0x28, 0x28, 0x25, 0x27, 0x25, 0x27, 0x42, 0x41  # up up down down left right left right B A

    def __init__(self, app, icon=None):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on high-resolution screens
        except OSError:
            pass
        self.app, self.visible, self.capturing, self.drawn = app, False, False, None
        self.shown, self.odd, self.pressing = {}, False, ""
        self.typed = ()  # the last keys, in case they're the code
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
        self.main, self.picker, self.settings, self.secret = self.pages = [
            tk.Frame(self.root, bg=BACK) for _ in range(4)]
        for page in self.pages:
            page.grid(row=0, column=0, sticky="nsew")
        self.card = {}
        self._build_main()
        self._build_picker()
        self._build_settings()
        self._build_secret()
        self.turn_to(self.main)
        self.root.update_idletasks()
        self.handler = winbits.block_alt_menu(self.handle)
        # Letters are only keys here. When you write Japanese, for example, Windows would make words of them instead
        ctypes.windll.imm32.ImmAssociateContextEx(ctypes.c_void_p(self.root.winfo_id()), None, 0)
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
        colour = bgr(GREEN if on else KNOB)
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
        self.spells = tk.Frame(page, bg=BACK)  # only for Doctor Strange
        self.film = self._button(self.spells, "", lambda: self.app.film_entrance(now()))
        self.place = self._button(self.spells, "", self.app.choose_place)
        for button in (self.film, self.place):
            button.pack(side="left", fill="x", expand=True, padx=(0 if button is self.film else self.px(9), 0))
        self.no_place = self._button(self.spells, "Remove it", self.app.forget_place)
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

    def _title_and_text(self, box, title="", text="", wrap=0, size=15):
        gap = self.px(12)
        title = tk.Label(box, text=title, bg=PANEL, fg=TEXT, font=self.font(size, "bold"))
        text = tk.Label(box, text=text, bg=PANEL, fg=DIM, font=self.font(size - 3), justify="left",
                        wraplength=wrap)
        title.pack(anchor="w", padx=gap, pady=(self.px(size - 9), 0))
        text.pack(anchor="w", padx=gap, pady=(0, self.px(7)))
        return title, text

    def _head(self, page, title):
        gap = self.px(12)
        head = tk.Frame(page, bg=BACK)
        head.pack(fill="x", padx=gap, pady=gap)
        self._button(head, "Back", lambda: self.turn_to(self.main)).pack(side="left")
        tk.Label(head, text=title, bg=BACK, fg=TEXT, font=self.font(18, "bold")
                 ).pack(side="left", padx=gap)

    def _build_cards(self, cards, names):
        """A box for each of these characters. Returns how many rows they fill."""
        between = self.px(9)
        for i, name in enumerate(names):
            character = self.app.characters[name]
            card = tk.Frame(cards, bg=PANEL, cursor="hand2", highlightthickness=self.px(2))
            card.grid(row=i // self.ACROSS, column=i % self.ACROSS, sticky="nsew", padx=(0, between),
                      pady=(0, between))
            parts = self._title_and_text(card, character.name, character.gesture,
                                         self.size[0] // self.ACROSS - 4 * self.px(12), 16)
            for part in (card, *parts):
                part.bind("<Button-1>", lambda event, name=name: self.pick(name))
            self.card[name] = card
        for column in range(self.ACROSS):
            cards.columnconfigure(column, weight=1, uniform="cards")
        return i // self.ACROSS + 1

    def _build_picker(self):
        self._head(self.picker, "Characters")
        gap, between, wide = self.px(12), self.px(9), self.px(8)
        body = tk.Frame(self.picker, bg=BACK)
        body.pack(fill="both", expand=True, padx=(gap, self.px(3)))
        # Windows' own scroll bar would hold everything up while you drag it, also what the others see
        self.bar = tk.Canvas(body, bg=PANEL, bd=0, highlightthickness=0, width=wide, height=1, cursor="hand2")
        self.bar.pack(side="right", fill="y", pady=(0, between))
        self.thumb = self.bar.create_rectangle(0, 0, 0, 0, width=0, fill=KNOB)
        self.view = tk.Canvas(body, bg=BACK, bd=0, highlightthickness=0, height=self.DOWN * self.px(120),
                              width=self.size[0] - gap - self.px(3) - wide)
        self.view.pack(side="left", fill="both", expand=True)
        cards = tk.Frame(self.view, bg=BACK)
        self.cards = self.view.create_window(0, 0, anchor="nw", window=cards)
        self.known = [name for name in self.app.characters if name not in SECRET]
        self.rows = max(self.DOWN, self._build_cards(cards, self.known))
        for row in range(self.rows):
            cards.rowconfigure(row, weight=1, uniform="cards")
        self.above = self.wanted = 0.0  # rows that you can't see any more, and how many there will be in a moment
        self.held = None  # where you hold the scroll bar, in rows from its upper end
        self.view.bind("<Configure>", lambda event: self._fit_cards())
        self.bar.bind("<Configure>", lambda event: self._move_cards())
        self.root.bind("<MouseWheel>", self._wheel)
        self.bar.bind("<Button-1>", self._grab)
        self.bar.bind("<B1-Motion>", self._drag)
        for what in ("<ButtonRelease-1>", "<Enter>", "<Leave>"):
            self.bar.bind(what, self._release if "Release" in what else self._light_up)
        self._fit_cards()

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

        line, _ = row("Enabled", "When it's off, gestures do nothing and the others just see your webcam")
        self.enabled = switch(line, self.app.toggle_enabled)
        line, self.background = row("Empty background", "")
        button(line, "Save", self._save_background)
        line, _ = row("Start by itself", "Runs without a window whenever Discord or Zoom is open")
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

    def _build_secret(self):
        """Nothing leads here but CODE, and nothing may give it away."""
        page, gap, between = self.secret, self.px(12), self.px(9)
        self._head(page, "MSeeYou's own heroes")
        cards = tk.Frame(page, bg=BACK, height=self.px(120))
        cards.pack(fill="x", padx=(gap, gap - between))
        self._build_cards(cards, SECRET)
        cards.rowconfigure(0, weight=1)
        cards.grid_propagate(False)  # they're as large as the others
        tk.Label(page, text="These three aren't from the MCU. No button leads here, so enter the code again to come "
                 "back", bg=BACK, fg=DIM, font=self.font(13), anchor="w", justify="left",
                 wraplength=self.size[0] - 3 * gap).pack(fill="x", padx=gap)

    # -- what you do

    def turn_to(self, page):
        self.capture(False)
        if page is self.picker and self.app.choice in self.known:  # you can see the one that you have
            row = self.known.index(self.app.choice) // self.ACROSS
            self.scroll_to(min(max(self.wanted, row + 1 - self.DOWN), row), True)
        self.page = page
        page.tkraise()

    def scroll_to(self, rows, at_once=False):
        """Have this many rows of characters above the page."""
        self.wanted = min(max(0.0, rows), self.rows - self.DOWN)
        if at_once:
            self.above = self.wanted
            self._move_cards()

    def _wheel(self, event):
        if self.page is self.picker:
            self.scroll_to(self.wanted - event.delta / 120)

    def _grab(self, event):
        """Take hold of the scroll bar. If you click beside it, it comes to you."""
        at = event.y * self.rows / self.bar.winfo_height()
        self.held = at - self.above if 0 <= at - self.above <= self.DOWN else self.DOWN / 2
        self._drag(event)

    def _drag(self, event):
        self.scroll_to(event.y * self.rows / self.bar.winfo_height() - self.held, True)

    def _release(self, event):
        self.held = None
        self._light_up(event)

    def _light_up(self, event):
        near = 0 <= event.x < self.bar.winfo_width() and 0 <= event.y < self.bar.winfo_height()
        self.bar.itemconfigure(self.thumb, fill=PURPLE if near or self.held is not None else KNOB)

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
            return "Like the red X. " + ("It opens again with Discord or Zoom"
                                         if self.app.automatic
                                         else "Gestures stop working until you open it again")
        return ""

    def _save_background(self):
        self.turn_to(self.main)  # where you can see the countdown and yourself
        self.app.save_background(time.perf_counter())

    def _key(self, event):
        if not self.capturing and event.keycode not in winbits.MODIFIER_CODES:  # with Shift, it's the same key
            self.typed = (*self.typed, event.keycode)[-len(self.CODE):]
        if self.capturing:
            self._captured(event.keycode)
        elif self.typed == self.CODE:
            self.typed = ()
            self.turn_to(self.secret)
        elif event.keycode == SPACE:
            self.app.stop(time.perf_counter())
        elif event.keycode == ESC:
            if self.page is not self.main:
                self.turn_to(self.main)
            else:
                self.app.hide()
        elif event.keycode in ROWS and self.page is self.picker:
            self.scroll_to(self.wanted + ROWS[event.keycode])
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
            if self.above != self.wanted:
                self._glide()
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

    def _fit_cards(self):
        """Make the boxes so tall that `DOWN` rows of them fill the page."""
        wide, high = (max(size) for size in ((self.view.winfo_width(), self.view.winfo_reqwidth()),
                                             (self.view.winfo_height(), self.view.winfo_reqheight())))
        high = round(high * self.rows / self.DOWN)
        self.view.itemconfigure(self.cards, width=wide, height=high)
        self.view.configure(scrollregion=(0, 0, wide, high))
        self._move_cards()

    def _glide(self):
        """One step closer to where you've scrolled to."""
        left = self.wanted - self.above
        self.above = self.wanted if abs(left) < 0.02 else self.above + 0.4 * left
        self._move_cards()

    def _move_cards(self):
        self.view.yview_moveto(self.above / self.rows)
        high = self.bar.winfo_height() / self.rows
        self.bar.coords(self.thumb, 0, round(high * self.above), self.bar.winfo_reqwidth(),
                        round(high * (self.above + self.DOWN)))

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
        self._place(self.spells, app.enabled and hasattr(app.character, "film") and not busy, **above)
        yours = getattr(app.character, "own", None) is not None
        self._set(self.film, text="Record yourself coming in" + (
            " again" if getattr(app.character, "film", None) else "" if yours else ", to turn back time"))
        self._set(self.place, text=f"{'Change' if yours else 'Choose'} the portal's picture")
        self._place(self.no_place, yours, side="left", padx=(self.px(9), 0))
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
