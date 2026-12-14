"""
keymap.py -- shared keybinding reference, imported by both scripts.
Prints a formatted table to terminal and provides overlay text for CV windows.
"""

LKAS_KEYS = [
    # (key,         description,                          category)
    ("SPACE",       "Toggle LKAS on / off",               "LKAS"),
    ("W / S",       "Throttle / Brake",                   "DRIVE"),
    ("A / D",       "Steer left / right",                 "DRIVE"),
    ("R / F",       "Reverse / Drive gear",               "DRIVE"),
    ("V",           "Switch video: CARLA cam <-> Webcam", "VIDEO"),
    ("B",           "Cycle webcam device index (0-3)",    "VIDEO"),
    ("A",           "Start passive auto-tuner",           "TUNE"),
    ("C",           "Cancel auto-tuner",                  "TUNE"),
    ("S",           "Save tuner config to JSON",          "TUNE"),
    ("T",           "Reset tuner to defaults",            "TUNE"),
    ("N  /  ]",     "Debug window: next stage",           "DEBUG"),
    ("P  /  [",     "Debug window: prev stage",           "DEBUG"),
    ("0 - 9",       "Debug window: jump to stage",        "DEBUG"),
    ("Q",           "Quit",                               "SYS"),
]

HOOD_KEYS = [
    ("F",           "Toggle fullscreen",                  "WINDOW"),
    ("W",           "Toggle always-on-top",               "WINDOW"),
    ("+ / -",       "Resize window larger / smaller",     "WINDOW"),
    ("Q",           "Close hood cam display",             "SYS"),
]

_CAT_COLORS = {
    "LKAS":   "\033[92m",   # bright green
    "DRIVE":  "\033[94m",   # bright blue
    "VIDEO":  "\033[96m",   # cyan
    "TUNE":   "\033[93m",   # yellow
    "DEBUG":  "\033[95m",   # magenta
    "WINDOW": "\033[96m",   # cyan
    "SYS":    "\033[91m",   # red
}
_RESET = "\033[0m"
_BOLD  = "\033[1m"
_DIM   = "\033[2m"


def print_keymap(keys, title="KEYBINDINGS"):
    w = 62
    print()
    print(f"{_BOLD}{'─'*w}{_RESET}")
    print(f"{_BOLD}  {title:<{w-2}}{_RESET}")
    print(f"{_BOLD}{'─'*w}{_RESET}")
    cur_cat = None
    for key, desc, cat in keys:
        if cat != cur_cat:
            cur_cat = cat
            col = _CAT_COLORS.get(cat, "")
            print(f"  {col}{_BOLD}[{cat}]{_RESET}")
        col = _CAT_COLORS.get(cat, "")
        print(f"    {col}{key:<14}{_RESET}  {_DIM}{desc}{_RESET}")
    print(f"{_BOLD}{'─'*w}{_RESET}")
    print()


def overlay_lines(keys):
    """Return list of short 'KEY -- desc' strings for CV overlay panels."""
    return [f"{k:<12}  {d}" for k, d, _ in keys]
