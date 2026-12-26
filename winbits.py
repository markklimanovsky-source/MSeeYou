"""Windows-only plumbing: camera names, leaving a call, and "who's watching?"."""
import contextlib
import ctypes
import os
import subprocess
import sys
import threading
import time
import uuid
import winreg
from ctypes import wintypes as wt

VCAM_NAME = "OBS Virtual Camera"
VCAM_SECTION = "OBSVirtualCamVideo"  # shared memory the virtual camera's frames travel through

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
u32 = ctypes.WinDLL("user32", use_last_error=True)
ntdll = ctypes.WinDLL("ntdll")
kernelbase = ctypes.WinDLL("kernelbase")
ole32 = ctypes.WinDLL("ole32")
oleaut32 = ctypes.WinDLL("oleaut32")


# ---------------------------------------------------------------- camera list

def _guid(text):
    return (ctypes.c_ubyte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)


def _call(obj, slot, *args, types=()):
    """Call method number `slot` of a COM object."""
    vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    proto = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *types)
    return proto(vtable[slot])(obj, *args)


def _release(obj):
    if obj:
        _call(obj, 2)


class _VARIANT(ctypes.Structure):
    _fields_ = [("vt", ctypes.c_ushort), ("r", ctypes.c_ushort * 3),
                ("ptr", ctypes.c_void_p), ("pad", ctypes.c_void_p)]


def list_cameras():
    """DirectShow camera names, in the same order OpenCV's CAP_DSHOW numbers them."""
    ole32.CoInitializeEx(None, 0)
    names = []
    dev_enum, monikers = ctypes.c_void_p(), ctypes.c_void_p()
    pp = ctypes.POINTER(ctypes.c_void_p)
    hr = ole32.CoCreateInstance(
        _guid("62BE5D10-60EB-11d0-BD3B-00A0C911CE86"), None, 1,
        _guid("29840822-5B84-11D0-BD3B-00A0C911CE86"), ctypes.byref(dev_enum))
    if hr != 0:
        raise OSError(f"Could not list cameras (0x{hr & 0xFFFFFFFF:08X})")
    try:
        # ICreateDevEnum::CreateClassEnumerator; returns S_FALSE when there are no cameras
        hr = _call(dev_enum, 3, _guid("860BB310-5D01-11d0-BD3B-00A0C911CE86"),
                   ctypes.byref(monikers), 0, types=(ctypes.c_void_p, pp, wt.DWORD))
        if hr != 0:
            return names
        while True:
            moniker = ctypes.c_void_p()
            if _call(monikers, 3, 1, ctypes.byref(moniker), None,
                     types=(wt.ULONG, pp, ctypes.c_void_p)) != 0:
                break
            bag, name = ctypes.c_void_p(), ""
            # IMoniker::BindToStorage -> IPropertyBag::Read("FriendlyName")
            if _call(moniker, 9, None, None, _guid("55272A00-42CB-11CE-8135-00AA004BB851"),
                     ctypes.byref(bag),
                     types=(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, pp)) == 0:
                var = _VARIANT()
                if _call(bag, 3, "FriendlyName", ctypes.byref(var), None,
                         types=(wt.LPCWSTR, ctypes.POINTER(_VARIANT), ctypes.c_void_p)) == 0:
                    name = ctypes.wstring_at(var.ptr)
                    oleaut32.VariantClear(ctypes.byref(var))
                _release(bag)
            names.append(name)
            _release(moniker)
    finally:
        _release(monikers)
        _release(dev_enum)
    return names


# --------------------------------------------------------------------- hotkey

class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _INPUT(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("ki", _KEYBDINPUT), ("pad", ctypes.c_ubyte * 32)]
    _anonymous_ = ("u",)
    _fields_ = [("type", wt.DWORD), ("u", _U)]


_KEYS = {"ctrl": 0xA2, "shift": 0xA0, "alt": 0xA4, "win": 0x5B}
_KEYS.update({f"f{n}": 0x6F + n for n in range(1, 25)})


def parse_hotkey(text):
    """'ctrl+shift+alt+l' -> virtual-key codes. These don't depend on the typing language."""
    codes = []
    for part in text.lower().replace(" ", "").split("+"):
        if part in _KEYS:
            codes.append(_KEYS[part])
        elif len(part) == 1 and part.isascii() and part.isalnum():
            codes.append(ord(part.upper()))
        else:
            raise ValueError(f"Unknown key '{part}' in hotkey '{text}'")
    return codes


def press_hotkey(text):
    codes = parse_hotkey(text)

    def send(vk, up):
        item = _INPUT(type=1)
        item.ki = _KEYBDINPUT(vk, u32.MapVirtualKeyW(vk, 0), 2 if up else 0, 0, 0)
        if u32.SendInput(1, ctypes.byref(item), ctypes.sizeof(_INPUT)) != 1:
            raise ctypes.WinError(ctypes.get_last_error())

    pressed = []
    try:
        for vk in codes:
            send(vk, False)
            pressed.append(vk)
            time.sleep(0.02)
        time.sleep(0.15)  # long enough for programs that only look now and then
    finally:
        for vk in reversed(pressed):  # never leave Ctrl or Alt stuck down
            send(vk, True)
            time.sleep(0.01)


# ---------------------------------------------- the key that shows the window

_MODIFIERS = {"ctrl": (2, 0x11), "shift": (4, 0x10), "alt": (1, 0x12), "win": (8, 0x5B)}
MODIFIER_CODES = {0x10, 0x11, 0x12, 0x5B, 0x5C, *range(0xA0, 0xA6)}
u32.RegisterHotKey.argtypes = [wt.HWND, ctypes.c_int, wt.UINT, wt.UINT]
u32.GetMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT]
u32.PeekMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT, wt.UINT]
u32.PostThreadMessageW.argtypes = [wt.DWORD, wt.UINT, wt.WPARAM, wt.LPARAM]
u32.GetAsyncKeyState.restype = ctypes.c_short
u32.SetForegroundWindow.argtypes = [wt.HWND]


def held_keys():
    """Which of Ctrl, Shift, Alt and Win are down."""
    return [name for name, (_, code) in _MODIFIERS.items()
            if u32.GetAsyncKeyState(code) < 0 or name == "win" and u32.GetAsyncKeyState(0x5C) < 0]


def key_name(code):
    """The name of a letter, digit or F-key, or None for the others."""
    if 0x30 <= code <= 0x39 or 0x41 <= code <= 0x5A:
        return chr(code).lower()
    return f"f{code - 0x6F}" if 0x70 <= code <= 0x87 else None


def spell(text):
    """'ctrl+shift+m' -> 'Ctrl + Shift + M'"""
    return " + ".join(part.capitalize() for part in text.split("+") if part)


def _combination(text):
    """(modifiers, key) in the way Windows wants them."""
    parts = text.lower().replace(" ", "").split("+")
    keys = [part for part in parts if part not in _MODIFIERS]
    modifiers = sum(_MODIFIERS[part][0] for part in set(parts) - set(keys))
    return modifiers, parse_hotkey(keys[0])[0] if len(keys) == 1 else None


def show_key_problem(text, leave):
    """Why this can't be the key that shows the window, or "" if it can."""
    try:
        modifiers, key = _combination(text)
        if (modifiers, key) == _combination(leave):  # Discord would never get to see it
            return f"{spell(text)} already leaves the call"
    except ValueError as problem:
        return str(problem)
    if key is None:
        return "Use one letter, number or F-key"
    if key < 0x70 and modifiers.bit_count() < 2:  # or you couldn't type it, or copy, anywhere
        return "Hold at least two of Ctrl, Shift and Alt, or use an F-key"
    return ""


class Listener(threading.Thread):
    """Calls `pressed` whenever the combination is pressed, whichever program is in front.

    It has a thread of its own because Windows tells the thread that asked, and the window would
    throw such messages away."""

    def __init__(self, text, pressed):
        super().__init__(daemon=True)
        self.combination, self.pressed = _combination(text), pressed
        self.works, self.ready = False, threading.Event()
        self.start()
        self.ready.wait(5)

    def run(self):
        message, self.number = wt.MSG(), k32.GetCurrentThreadId()
        u32.PeekMessageW(ctypes.byref(message), None, 0, 0, 0)  # from now on it can get messages
        modifiers, key = self.combination
        self.works = bool(u32.RegisterHotKey(None, 1, modifiers | 0x4000, key))  # no repeats
        self.ready.set()
        if self.works:
            while u32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                if message.message == 0x0312:  # WM_HOTKEY
                    self.pressed()
            u32.UnregisterHotKey(None, 1)

    def stop(self):
        u32.PostThreadMessageW(self.number, 0x0012, 0, 0)  # WM_QUIT
        self.join(5)


def to_front(window):
    u32.SetForegroundWindow(window)


_HANDLER = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM,
                              ctypes.c_size_t, ctypes.c_size_t)


def _handle_messages(window, takes):
    """Let `takes(message, w, l)` see the window's messages first. It returns True for those that
    end there. Keep what this returns for as long as the window exists."""
    comctl = ctypes.WinDLL("comctl32")
    comctl.DefSubclassProc.restype = ctypes.c_ssize_t
    comctl.DefSubclassProc.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
    comctl.SetWindowSubclass.argtypes = [wt.HWND, _HANDLER, ctypes.c_size_t, ctypes.c_size_t]

    @_HANDLER
    def handle(window, message, w, l, *_):
        return 0 if takes(message, w, l) else comctl.DefSubclassProc(window, message, w, l)
    comctl.SetWindowSubclass(window, handle, 1, 0)
    return handle


def block_alt_menu(window):
    """Alt would open the menu of the title bar, and everything would wait until it's closed."""
    return _handle_messages(window, lambda message, w, l:  # WM_SYSCOMMAND, SC_KEYMENU
                            message == 0x0112 and w & 0xFFF0 == 0xF100)


# ------------------------------------------------------ the icon by the clock

shell32 = ctypes.WinDLL("shell32")


class _NOTIFYICONDATAW(ctypes.Structure):
    _fields_ = [("size", wt.DWORD), ("window", wt.HWND), ("number", wt.UINT), ("flags", wt.UINT),
                ("message", wt.UINT), ("icon", wt.HICON), ("tip", wt.WCHAR * 128),
                ("state", wt.DWORD), ("mask", wt.DWORD), ("info", wt.WCHAR * 256),
                ("version", wt.UINT), ("title", wt.WCHAR * 64), ("infoflags", wt.DWORD),
                ("guid", ctypes.c_ubyte * 16), ("balloon", wt.HICON)]


shell32.Shell_NotifyIconW.argtypes = [wt.DWORD, ctypes.POINTER(_NOTIFYICONDATAW)]
u32.CreateWindowExW.restype = wt.HWND
u32.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, *[ctypes.c_int] * 4,
                                wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID]
u32.DestroyWindow.argtypes = [wt.HWND]
u32.DispatchMessageW.argtypes = [ctypes.POINTER(wt.MSG)]
u32.DispatchMessageW.restype = ctypes.c_ssize_t
u32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
u32.LoadImageW.restype = u32.LoadIconW.restype = wt.HICON
u32.LoadImageW.argtypes = [wt.HINSTANCE, wt.LPCWSTR, wt.UINT, ctypes.c_int, ctypes.c_int, wt.UINT]
u32.LoadIconW.argtypes = [wt.HINSTANCE, ctypes.c_void_p]
u32.DestroyIcon.argtypes = [wt.HICON]
u32.CreatePopupMenu.restype = wt.HMENU
u32.AppendMenuW.argtypes = [wt.HMENU, wt.UINT, ctypes.c_size_t, wt.LPCWSTR]
u32.SetMenuDefaultItem.argtypes = [wt.HMENU, wt.UINT, wt.UINT]
u32.DestroyMenu.argtypes = [wt.HMENU]
u32.TrackPopupMenu.argtypes = [wt.HMENU, wt.UINT, *[ctypes.c_int] * 3, wt.HWND, ctypes.c_void_p]


class Tray(threading.Thread):
    """The icon by the clock. A click calls `clicked`, and a right click opens a menu with what
    `menu()` returns: (text, whether it's ticked, what to call).

    It has a window and a thread of its own, because everything in that thread waits while the menu
    is open. So what it calls runs in that thread too."""

    CLICK, WINDOW = 0x8001, "MSeeYou by the clock"

    def __init__(self, icon, clicked, menu):
        super().__init__(daemon=True)
        self.icon, self.clicked, self.menu = icon, clicked, menu
        self.works, self.ready = False, threading.Event()
        self.start()
        self.ready.wait(5)

    def run(self):
        self.number = k32.GetCurrentThreadId()
        # An ordinary window that's never shown: others don't hear that the taskbar has restarted
        self.window = u32.CreateWindowExW(0, "STATIC", self.WINDOW, 0, 0, 0, 0, 0, None, None, None, None)
        self.restarted = u32.RegisterWindowMessageW("TaskbarCreated")
        handler = _handle_messages(self.window, self._takes)
        size = u32.GetSystemMetrics(49), u32.GetSystemMetrics(50)
        picture = self.icon and u32.LoadImageW(None, str(self.icon), 1, *size, 0x10)  # from a file
        self.data = _NOTIFYICONDATAW(ctypes.sizeof(_NOTIFYICONDATAW), self.window, 1, 7, self.CLICK,
                                     picture or u32.LoadIconW(None, 32512), "MSeeYou")
        self._add()
        self.ready.set()
        message = wt.MSG()
        while u32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
            u32.DispatchMessageW(ctypes.byref(message))
        shell32.Shell_NotifyIconW(2, ctypes.byref(self.data))
        u32.DestroyWindow(self.window)
        if picture:
            u32.DestroyIcon(picture)
        del handler

    def _add(self):
        self.works = bool(shell32.Shell_NotifyIconW(0, ctypes.byref(self.data)))

    def _takes(self, message, w, l):
        if message == self.restarted:
            self._add()
        elif message == self.CLICK and l == 0x0202:  # left button up
            self.clicked()
        elif message == self.CLICK and l == 0x0205:  # right button up
            self._open_menu()
        return message == self.CLICK

    def _open_menu(self):
        items, menu, mouse = self.menu(), u32.CreatePopupMenu(), wt.POINT()
        for number, (text, ticked, _) in enumerate(items, 1):
            u32.AppendMenuW(menu, 8 if ticked else 0, number, text)
        u32.SetMenuDefaultItem(menu, 1, 0)  # bold: it's what a click does
        u32.GetCursorPos(ctypes.byref(mouse))
        u32.SetForegroundWindow(self.window)  # or it wouldn't close when you click elsewhere
        chosen = u32.TrackPopupMenu(menu, 0x0182, mouse.x, mouse.y, 0, self.window, None)
        u32.PostMessageW(self.window, 0, 0, 0)
        u32.DestroyMenu(menu)
        if chosen:
            items[chosen - 1][2]()

    def stop(self):
        u32.PostThreadMessageW(self.number, 0x0012, 0, 0)  # WM_QUIT
        self.join(5)


# -------------------------------------------------------------- who's watching?

class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("pid", wt.DWORD),
                ("heap", ctypes.c_size_t), ("module", wt.DWORD), ("threads", wt.DWORD),
                ("parent", wt.DWORD), ("pri", wt.LONG), ("flags", wt.DWORD),
                ("exe", wt.WCHAR * 260)]


k32.OpenFileMappingW.restype = wt.HANDLE
k32.OpenFileMappingW.argtypes = [wt.DWORD, wt.BOOL, wt.LPCWSTR]
k32.CreateToolhelp32Snapshot.restype = wt.HANDLE
k32.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
k32.Process32FirstW.argtypes = k32.Process32NextW.argtypes = [
    wt.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
k32.OpenProcess.restype = wt.HANDLE
k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
k32.CloseHandle.argtypes = [wt.HANDLE]
ntdll.NtQueryObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.ULONG,
                                ctypes.c_void_p]
ntdll.NtQueryInformationProcess.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.ULONG,
                                            ctypes.c_void_p]
k32.GetCurrentProcess.restype = wt.HANDLE
k32.DuplicateHandle.argtypes = [wt.HANDLE, wt.HANDLE, wt.HANDLE, ctypes.POINTER(wt.HANDLE),
                                wt.DWORD, wt.BOOL, wt.DWORD]
kernelbase.CompareObjectHandles.argtypes = [wt.HANDLE, wt.HANDLE]


def fix_vcam_formats(width, height, fps):
    """Make the virtual camera usable in Discord and Zoom even when nothing is feeding it.

    On its own it takes its picture size from a file that OBS writes the first time OBS's virtual
    camera is started. Without that file it claims to have no formats, and Discord gives up on it.
    """
    path = os.path.join(os.environ["APPDATA"], "obs-virtualcam.txt")
    if not os.path.exists(path):
        with open(path, "w", encoding="ascii") as file:
            file.write(f"{width}x{height}x{10_000_000 // fps}")


def vcam_readers():
    """How many programs are pulling frames from the virtual camera right now.

    Each one holds a handle to the shared memory while it plays the camera and closes it when
    it stops. Two handles are always ours: the one that sends frames and the one opened here.
    """
    handle = k32.OpenFileMappingW(0x0004, False, VCAM_SECTION)
    if not handle:
        return 0
    try:
        info = (wt.ULONG * 14)()
        if ntdll.NtQueryObject(handle, 0, info, ctypes.sizeof(info), None) != 0:
            return 0
        return max(0, info[2] - 2)
    finally:
        k32.CloseHandle(handle)


def _processes(name):
    """(name, process ID, the ID of what started it) of every program whose name starts like this, or like one of
    these if it's a tuple."""
    snap = k32.CreateToolhelp32Snapshot(2, 0)
    entry, found = _PROCESSENTRY32W(dwSize=ctypes.sizeof(_PROCESSENTRY32W)), []
    more = k32.Process32FirstW(snap, ctypes.byref(entry))
    while more:
        if entry.exe.lower().startswith(name):
            found.append((entry.exe.lower(), entry.pid, entry.parent))
        more = k32.Process32NextW(snap, ctypes.byref(entry))
    k32.CloseHandle(snap)
    return found


# The programs for calls. The names of their helpers start in the same way
CALLS = {"Discord": ("discord.exe", "discordptb.exe", "discordcanary.exe"), "Zoom": ("zoom.exe",)}


def pids_of(calls):
    """The process IDs of these programs and their helpers."""
    return [pid for _, pid, _ in _processes(tuple(call.lower() for call in calls))]


def open_for_calls():
    """Which programs for calls are open, also in the tray. Their helper services don't count, and neither does Zoom
    when it only looks for updates. Windows starts it for that every hour."""
    running = {name for name, pid, _ in _processes(tuple(call.lower() for call in CALLS))
               if name != "zoom.exe" or "--action=update" not in _command_line(pid).lower()}
    return [call for call, names in CALLS.items() if running.intersection(names)]


class _HANDLEENTRY(ctypes.Structure):
    _fields_ = [("value", ctypes.c_size_t), ("handles", ctypes.c_size_t),
                ("pointers", ctypes.c_size_t), ("access", wt.ULONG), ("kind", wt.ULONG),
                ("attributes", wt.ULONG), ("reserved", wt.ULONG)]


def _open_handles(process):
    """Everything a process has open, or [] if Windows won't say."""
    size, needed = 1 << 18, wt.ULONG()
    while size < 1 << 25:
        buffer = ctypes.create_string_buffer(size)
        status = ntdll.NtQueryInformationProcess(process, 51, buffer, size, ctypes.byref(needed))
        if status == 0:
            count = ctypes.c_size_t.from_buffer(buffer).value
            return (_HANDLEENTRY * count).from_buffer(buffer, 2 * ctypes.sizeof(ctypes.c_size_t))
        if status & 0xFFFFFFFF != 0xC0000004:  # anything but "the buffer is too small"
            break
        size *= 4
    return []


def is_watching_vcam(pid):
    """Whether this very program is pulling frames from the virtual camera."""
    ours = k32.OpenFileMappingW(0x0004, False, VCAM_SECTION)
    if not ours:
        return False
    me, process = k32.GetCurrentProcess(), k32.OpenProcess(0x0440, False, pid)
    try:
        kind = next((h.kind for h in _open_handles(me) if h.value == ours), None)
        for item in _open_handles(process) if process else []:
            if item.kind != kind:
                continue
            copy = wt.HANDLE()
            if k32.DuplicateHandle(process, item.value, me, ctypes.byref(copy), 0x0004, False, 0):
                same = kernelbase.CompareObjectHandles(ours, copy)
                k32.CloseHandle(copy)
                if same:
                    return True
        return False
    finally:
        k32.CloseHandle(ours)
        if process:
            k32.CloseHandle(process)


class CallWatcher(threading.Thread):
    """Keeps `video_on` up to date: the programs for calls that are showing the virtual camera right now."""

    def __init__(self, interval=0.4):
        super().__init__(daemon=True)
        self.interval, self.video_on = interval, []

    def check(self):
        if not vcam_readers():
            return []
        return [call for call in CALLS if any(is_watching_vcam(pid) for pid in pids_of([call]))]

    def run(self):
        while True:
            try:
                self.video_on = self.check()
            except OSError:
                self.video_on = []  # can't tell, so never leave a call by mistake
            time.sleep(self.interval)


# ------------------------------------------------------ leaving a Zoom meeting

# The windows that a meeting is in, in new and older versions of Zoom. While it's minimised or you share your screen,
# they're hidden, and a small window or a bar takes their place. The last one asks before you leave
MEETING = ("ConfMultiTabContentWndClass", "ZPContentViewWndClass")
SMALL, QUESTION = ("ZPFloatVideoWndClass", "ZPToolBarParentWndClass"), ("zLeaveWndClass",)
_EACH = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
u32.EnumWindows.argtypes = [_EACH, wt.LPARAM]
u32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
u32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
u32.IsWindowVisible.argtypes = [wt.HWND]


def windows_of(pids, kinds, hidden=False):
    """The windows of these processes that are of these kinds: the ones that are showing, or the hidden ones."""
    found = []

    @_EACH
    def look(window, _):
        kind, pid = ctypes.create_unicode_buffer(100), wt.DWORD()
        u32.GetClassNameW(window, kind, 100)
        if kind.value in kinds and bool(u32.IsWindowVisible(window)) != hidden:
            u32.GetWindowThreadProcessId(window, ctypes.byref(pid))
            if pid.value in pids:
                found.append(window)
        return True
    u32.EnumWindows(look, 0)
    return found


def leave_zoom():
    """Close the meeting's window, like its red X does. So it doesn't matter which program is in front, and no keys can
    go to a wrong one. If Zoom asks something first, that's for you to answer: a host can end it for everyone."""
    zoom = pids_of(["Zoom"])
    if windows_of(zoom, QUESTION):
        return
    windows = windows_of(zoom, MEETING)
    if not windows and windows_of(zoom, SMALL):  # or there's no meeting, and the hidden ones are for the next one
        windows = windows_of(zoom, MEETING, hidden=True)
    for window in windows:
        u32.PostMessageW(window, 0x0010, 0, 0)  # WM_CLOSE. Zoom asks only once, even if there are two


# ------------------------------------------------- running in the background

k32.SetProcessInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]


def full_speed(on):
    """Windows slows down programs whose window is hidden, which made every picture take twice as long.
    Ask it not to while the webcam is on, and leave it to Windows the rest of the time."""
    for what in (5, 1):  # how fast it runs and how exactly it can wait. Windows 10 only knows the first
        state = (wt.ULONG * 3)(1, what if on else 0, 0)
        if k32.SetProcessInformation(k32.GetCurrentProcess(), 4, state, ctypes.sizeof(state)):
            return


PACKED = getattr(sys, "frozen", False)  # running as MSeeYou.exe
ALREADY_OPEN = 4  # exit code
OFF = "MSeeYouOff"  # the signal that background.py waits for
_RUN, _RUN_NAME = r"Software\Microsoft\Windows\CurrentVersion\Run", "MSeeYou"

k32.CreateEventW.restype = wt.HANDLE
k32.CreateEventW.argtypes = [ctypes.c_void_p, wt.BOOL, wt.BOOL, wt.LPCWSTR]
k32.OpenEventW.restype = wt.HANDLE
k32.OpenEventW.argtypes = [wt.DWORD, wt.BOOL, wt.LPCWSTR]
k32.SetEvent.argtypes = [wt.HANDLE]
k32.CloseHandle.argtypes = [wt.HANDLE]
k32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]


class Instance:
    """Makes sure only one copy runs. A second copy can ask the first to show its window."""

    def __init__(self, name):
        ctypes.set_last_error(0)
        self.signal = k32.CreateEventW(None, False, False, "Local\\" + name)
        self.first = ctypes.get_last_error() != 183  # 183: it already existed

    def ask_to_show(self):
        u32.AllowSetForegroundWindow(-1)  # let the first copy come to the front
        k32.SetEvent(self.signal)

    def asked_to_show(self):
        return k32.WaitForSingleObject(self.signal, 0) == 0

    def close(self):
        k32.CloseHandle(self.signal)


def is_open(name="MSeeYou"):
    """Whether a copy with this name is running."""
    handle = k32.OpenEventW(0x100000, False, "Local\\" + name)
    if handle:
        k32.CloseHandle(handle)
    return bool(handle)


# ------------------------------------------------- another version that's open

u32.FindWindowW.restype = wt.HWND
u32.FindWindowW.argtypes = [wt.LPCWSTR, wt.LPCWSTR]
u32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
k32.TerminateProcess.argtypes = [wt.HANDLE, wt.UINT]


def _command_line(pid):
    """What a program was started with, or "" if Windows doesn't tell."""
    process = k32.OpenProcess(0x1000, False, pid)
    if not process:
        return ""
    try:
        answer = (ctypes.c_void_p * 9000)()  # its length in bytes, where the text starts, and the text
        if ntdll.NtQueryInformationProcess(process, 60, answer, ctypes.sizeof(answer), None) != 0 or not answer[1]:
            return ""
        return ctypes.wstring_at(answer[1], ((answer[0] or 0) & 0xFFFF) // 2)
    finally:
        k32.CloseHandle(process)


def _other_copies(helpers, name="mseeyou"):
    """The process IDs of other MSeeYou.exe's, and of what started each: only the ones that wait for a call, or
    only the apps themselves."""
    return {pid: parent for _, pid, parent in _processes(name) if pid not in (os.getpid(), os.getppid())
            and ("--watch" in _command_line(pid)) == helpers}


def _end(copies, patience=5.0):
    """Stop these processes. A packed program is two of them, and the first tidies up when the second ends. So
    only that one is stopped, unless the first then stays."""
    handles = {pid: k32.OpenProcess(0x100001, False, pid) for pid in copies}
    handles = {pid: handle for pid, handle in handles.items() if handle}
    for pids in filter(None, ([pid for pid in handles if copies[pid] in copies], list(handles))):
        for pid in pids:
            k32.TerminateProcess(handles[pid], 0)
        ends = time.perf_counter() + patience
        for handle in handles.values():
            k32.WaitForSingleObject(handle, max(0, round(1000 * (ends - time.perf_counter()))))
    for handle in handles.values():
        k32.CloseHandle(handle)


def end_helpers():
    """Stop the small programs of other versions that wait for a call, because each starts its own version."""
    _end(_other_copies(helpers=True))


def take_over(instance, name="MSeeYou", patience=10.0):
    """Close the other version that's open, like its red X does, so that this one can run. Returns a new
    `Instance`."""
    instance.close()
    end_helpers()  # first, or it would open the other version again
    ends, asked = time.perf_counter() + patience, 0.0
    while is_open(name) and time.perf_counter() < ends:
        window = u32.FindWindowW("TkTopLevel", name)
        if window and time.perf_counter() > asked + 2:
            asked = time.perf_counter()
            u32.PostMessageW(window, 0x0010, 0, 0)  # WM_CLOSE
        time.sleep(0.05)
    if is_open(name):  # it hangs
        _end(_other_copies(helpers=False))
    time.sleep(0.3)  # until the virtual camera is free
    return Instance(name)


def stay_off():
    """Tell background.py, if it's running, not to start MSeeYou until Discord or Zoom is opened again."""
    handle = k32.OpenEventW(0x0002, False, "Local\\" + OFF)
    if handle:
        k32.SetEvent(handle)
        k32.CloseHandle(handle)


def command(*options):
    """How to start MSeeYou again with these options."""
    if PACKED:
        return [sys.executable, *options]
    return [os.path.join(os.path.dirname(sys.executable), "pythonw.exe"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.py"), *options]


def fresh():
    """Surroundings for another copy, so that a packed one unpacks its own files."""
    return {**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"}


def starts_with_windows():
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN) as key:
            return bool(winreg.QueryValueEx(key, _RUN_NAME)[0])
    except OSError:
        return False


def start_with_windows(on):
    """Add or remove the sign-in entry, which Task Manager also lists under Startup apps."""
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN, 0, winreg.KEY_SET_VALUE) as key:
        if on:
            winreg.SetValueEx(key, _RUN_NAME, 0, winreg.REG_SZ, 
                              subprocess.list2cmdline(command("--watch")))
        else:
            try:
                winreg.DeleteValue(key, _RUN_NAME)
            except FileNotFoundError:
                pass


# ---------------------------------------------------------------- Start menu

SHORTCUT = os.path.join(os.environ.get("APPDATA", ""),
                        r"Microsoft\Windows\Start Menu\Programs\MSeeYou.lnk")


def _shortcut(work):
    """Call `work` with a new Windows shortcut, as its (link, file) interfaces."""
    ole32.CoInitializeEx(None, 0)
    link, file = ctypes.c_void_p(), ctypes.c_void_p()
    hr = ole32.CoCreateInstance(
        _guid("00021401-0000-0000-C000-000000000046"), None, 1,
        _guid("000214F9-0000-0000-C000-000000000046"), ctypes.byref(link))
    if hr != 0:
        raise OSError(f"Could not make a shortcut (0x{hr & 0xFFFFFFFF:08X})")
    try:
        _call(link, 0, _guid("0000010B-0000-0000-C000-000000000046"), ctypes.byref(file),
              types=(ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)))
        return work(link, file)
    finally:
        _release(file)
        _release(link)


def _opens():
    """What the MSeeYou in the Start menu opens: (program, options), or None if there isn't one."""
    def read(link, file):
        if _call(file, 5, SHORTCUT, 0, types=(wt.LPCWSTR, wt.DWORD)) != 0:  # Load
            return "", ""
        program, options = (ctypes.create_unicode_buffer(1024) for _ in range(2))
        _call(link, 3, program, 1024, None, 0,
              types=(wt.LPWSTR, ctypes.c_int, ctypes.c_void_p, wt.DWORD))  # GetPath
        _call(link, 10, options, 1024, types=(wt.LPWSTR, ctypes.c_int))  # GetArguments
        return program.value, options.value
    return _shortcut(read) if os.path.exists(SHORTCUT) else None


def in_start_menu():
    """Whether MSeeYou itself is there, and not, say, a shortcut to its folder."""
    try:
        program, options = _opens() or ("", "")
    except OSError:
        return False
    return "mseeyou.exe" in program.lower() or "main.py" in options.lower()


def put_in_start_menu(on):
    if not on:
        if in_start_menu():
            os.remove(SHORTCUT)
        return
    if os.path.exists(SHORTCUT) and not in_start_menu():  # somebody else's: keep it
        os.replace(SHORTCUT, SHORTCUT.replace("MSeeYou.lnk", "MSeeYou (old).lnk"))
    program, *options = command()
    folder = os.path.dirname(program if PACKED else options[0])

    def write(link, file):
        text = (wt.LPCWSTR,)
        _call(link, 20, program, types=text)  # SetPath
        _call(link, 11, subprocess.list2cmdline(options), types=text)  # SetArguments
        _call(link, 9, folder, types=text)  # SetWorkingDirectory
        _call(link, 7, "Leave a video call like in the films", types=text)  # SetDescription
        _call(link, 17, program if PACKED else os.path.join(folder, "icon.ico"), 0,
              types=(wt.LPCWSTR, ctypes.c_int))  # SetIconLocation
        hr = _call(file, 6, SHORTCUT, True, types=(wt.LPCWSTR, wt.BOOL))  # Save
        if hr != 0:
            raise OSError(f"Could not save the shortcut (0x{hr & 0xFFFFFFFF:08X})")
    _shortcut(write)


# ---------------------------------------------------------------- choosing a picture

comdlg32 = ctypes.WinDLL("comdlg32")
gdi32 = ctypes.WinDLL("gdi32")


class _OPENFILENAMEW(ctypes.Structure):
    _fields_ = [("size", wt.DWORD), ("owner", wt.HWND), ("instance", wt.HINSTANCE), ("kinds", wt.LPCWSTR),
                ("own_kind", wt.LPWSTR), ("own_size", wt.DWORD), ("kind", wt.DWORD), ("file", wt.LPWSTR),
                ("file_size", wt.DWORD), ("name", wt.LPWSTR), ("name_size", wt.DWORD), ("folder", wt.LPCWSTR),
                ("title", wt.LPCWSTR), ("flags", wt.DWORD), ("name_at", wt.WORD), ("ending_at", wt.WORD),
                ("ending", wt.LPCWSTR), ("data", wt.LPARAM), ("hook", ctypes.c_void_p), ("template", wt.LPCWSTR),
                ("reserved", ctypes.c_void_p), ("reserved_too", wt.DWORD), ("more_flags", wt.DWORD)]


@contextlib.contextmanager
def _with_com():
    """What Windows' dialogs and its programs for pictures need in each thread."""
    works = ole32.CoInitializeEx(None, 6) >= 0
    try:
        yield
    finally:
        if works:
            ole32.CoUninitialize()


def ask_for_file(window, title, kinds):
    """Let you choose a file in Windows' own dialog, in front of `window`. `kinds` are the name and the endings of each
    kind. It waits for you, so it needs a thread of its own. Returns the path, or None if you've changed your mind."""
    with _with_com():
        # Each part ends with a zero, and the list with another one
        names = ctypes.create_unicode_buffer("".join(f"{part}\0" for kind in kinds for part in kind))
        file, folder = ctypes.create_unicode_buffer(32768), ctypes.create_unicode_buffer(260)
        shell32.SHGetFolderPathW(None, 0x27, None, 0, folder)  # your pictures
        ask = _OPENFILENAMEW(size=ctypes.sizeof(_OPENFILENAMEW), owner=window, kind=1, title=title,
                             kinds=ctypes.cast(names, wt.LPCWSTR), folder=folder.value or None,
                             file=ctypes.cast(file, wt.LPWSTR), file_size=len(file),
                             flags=0x8180C)  # it has to exist, no "read-only", and we stay in our own folder
        if comdlg32.GetOpenFileNameW(ctypes.byref(ask)):
            return file.value
        problem = comdlg32.CommDlgExtendedError()
        if problem:
            raise OSError(f"Windows couldn't ask for a file (0x{problem:04X})")
        return None


class _BITMAP(ctypes.Structure):
    _fields_ = [("kind", wt.LONG), ("width", wt.LONG), ("height", wt.LONG), ("bytes_in_row", wt.LONG),
                ("planes", wt.WORD), ("bits", wt.WORD), ("data", ctypes.c_void_p)]


u32.GetDC.restype = wt.HDC
u32.GetDC.argtypes = [wt.HWND]
u32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
gdi32.GetObjectW.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p]
gdi32.GetDIBits.argtypes = [wt.HDC, wt.HANDLE, wt.UINT, wt.UINT, ctypes.c_void_p, ctypes.c_void_p, wt.UINT]
gdi32.DeleteObject.argtypes = [wt.HANDLE]


def picture_of(path, size):
    """What the Explorer shows for this file, up to `size` pixels wide and high: its width, its height, and blue,
    green, red and another byte for each pixel. Windows knows more kinds of pictures than OpenCV, such as an iPhone's.
    It's None if there's only an icon for it."""
    item, bitmap = ctypes.c_void_p(), ctypes.c_void_p()
    with _with_com():
        if shell32.SHCreateItemFromParsingName(
                os.path.abspath(path), None, _guid("BCC18B79-BA16-442F-80C4-8A59C30C463B"), ctypes.byref(item)) != 0:
            return None
        there = _call(item, 3, wt.SIZE(size, size), 8, ctypes.byref(bitmap),  # GetImage, and 8 means no icon
                      types=(wt.SIZE, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))) == 0
        _release(item)
    if not there:
        return None
    screen = u32.GetDC(None)
    try:
        about = _BITMAP()
        gdi32.GetObjectW(bitmap, ctypes.sizeof(about), ctypes.byref(about))
        wide, high = about.width, about.height
        colours = ctypes.create_string_buffer(max(1, 4 * wide * high))
        head = (ctypes.c_int32 * 10)(40, wide, -high, 1 | 32 << 16)  # rows from above, with 32 bits for a pixel
        rows = gdi32.GetDIBits(screen, bitmap, 0, high, colours, head, 0)
        return (wide, high, colours.raw) if rows and rows == high else None
    finally:
        u32.ReleaseDC(None, screen)
        gdi32.DeleteObject(bitmap)
