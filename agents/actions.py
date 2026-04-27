"""
Action helpers for NeuralOS agents
====================================
High-level composites that translate human-readable intents (type a string,
press a shortcut, scroll) into the low-level WebSocket action format understood
by the NeuralOS dispatcher.

All helpers are *pure functions* that produce lists of action dicts which can
be replayed through ``BaseAgent.execute_actions()``, or you can call them
indirectly through the ``BaseAgent`` / ``TerminalAgent`` APIs.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence


# ──────────────────────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Action:
    """A single frame of input to send to the NeuralOS dispatcher."""
    x: int = 256
    y: int = 192
    is_left_click: bool = False
    is_right_click: bool = False
    keys_down: List[str] = field(default_factory=list)
    keys_up: List[str] = field(default_factory=list)
    wheel_delta_x: int = 0
    wheel_delta_y: int = 0
    # Optional: seconds to wait *after* this action before continuing.
    # Used by BaseAgent.execute_actions() for pacing.
    delay: float = 0.05


# ──────────────────────────────────────────────────────────────────────────────
# Keyboard helpers
# ──────────────────────────────────────────────────────────────────────────────

# Characters that require Shift on a US layout keyboard
_SHIFT_CHARS = set('~!@#$%^&*()_+{}|:"<>?ABCDEFGHIJKLMNOPQRSTUVWXYZ')

# Mapping from printable character to the key name understood by the model
_CHAR_TO_KEY = {
    "\t": "tab", "\n": "enter", "\r": "enter", " ": "space",
    "!": "1", "@": "2", "#": "3", "$": "4", "%": "5",
    "^": "6", "&": "7", "*": "8", "(": "9", ")": "0",
    "_": "-", "+": "=", "{": "[", "}": "]", "|": "\\",
    ":": ";", '"': "'", "<": ",", ">": ".", "?": "/",
    "~": "`",
}


def char_to_actions(char: str, x: int = 256, y: int = 192) -> List[Action]:
    """
    Convert a single character into a list of :class:`Action` objects
    (keydown, then keyup; with Shift pressed for upper-case / symbols).
    """
    actions: List[Action] = []

    need_shift = char in _SHIFT_CHARS
    key = _CHAR_TO_KEY.get(char, char.lower())

    if need_shift:
        actions.append(Action(x=x, y=y, keys_down=["shiftleft"], delay=0.02))

    actions.append(Action(x=x, y=y, keys_down=[key], delay=0.02))
    actions.append(Action(x=x, y=y, keys_up=[key], delay=0.02))

    if need_shift:
        actions.append(Action(x=x, y=y, keys_up=["shiftleft"], delay=0.02))

    return actions


def type_text(text: str, x: int = 256, y: int = 192) -> List[Action]:
    """
    Convert a string into a sequence of :class:`Action` objects.

    Example::

        actions = type_text("ls -la\\n")
    """
    actions: List[Action] = []
    for char in text:
        actions.extend(char_to_actions(char, x=x, y=y))
    return actions


def key_shortcut(*keys: str, x: int = 256, y: int = 192) -> List[Action]:
    """
    Press a keyboard shortcut (all keys down, then all keys up).

    Example::

        key_shortcut("ctrl", "alt", "t")   # Ctrl+Alt+T
        key_shortcut("ctrl", "c")          # Ctrl+C
    """
    keys_list = [k.lower() for k in keys]
    return [
        Action(x=x, y=y, keys_down=list(keys_list), delay=0.05),
        Action(x=x, y=y, keys_up=list(keys_list), delay=0.05),
    ]


def press_key(key: str, x: int = 256, y: int = 192) -> List[Action]:
    """Press and release a single named key."""
    return [
        Action(x=x, y=y, keys_down=[key.lower()], delay=0.02),
        Action(x=x, y=y, keys_up=[key.lower()], delay=0.02),
    ]


# ──────────────────────────────────────────────────────────────────────────────
# Mouse helpers
# ──────────────────────────────────────────────────────────────────────────────

def move_to(
    x: int,
    y: int,
    steps: int = 1,
    start_x: int = 0,
    start_y: int = 0,
) -> List[Action]:
    """
    Smoothly move the cursor from *(start_x, start_y)* to *(x, y)*.

    *steps* controls how many intermediate frames are generated.  Use
    ``steps=1`` for instant teleportation.

    Parameters
    ----------
    x, y : int
        Destination coordinates.
    steps : int
        Number of animation frames.
    start_x, start_y : int
        Starting cursor position.  Pass the agent's ``_current_x`` /
        ``_current_y`` for smooth motion.
    """
    if steps <= 1:
        return [Action(x=x, y=y, delay=0.05)]

    actions: List[Action] = []
    for i in range(1, steps + 1):
        frac = i / steps
        actions.append(Action(
            x=int(round(start_x + (x - start_x) * frac)),
            y=int(round(start_y + (y - start_y) * frac)),
            delay=0.03,
        ))
    return actions


def left_click(x: int, y: int) -> List[Action]:
    """Move to *(x, y)* and perform a left-click."""
    return [
        Action(x=x, y=y, delay=0.05),
        Action(x=x, y=y, is_left_click=True, delay=0.1),
        Action(x=x, y=y, delay=0.05),
    ]


def right_click(x: int, y: int) -> List[Action]:
    """Move to *(x, y)* and perform a right-click."""
    return [
        Action(x=x, y=y, delay=0.05),
        Action(x=x, y=y, is_right_click=True, delay=0.1),
        Action(x=x, y=y, delay=0.05),
    ]


def double_click(x: int, y: int) -> List[Action]:
    """Move to *(x, y)* and perform a double-click."""
    return [
        Action(x=x, y=y, delay=0.05),
        Action(x=x, y=y, is_left_click=True, delay=0.08),
        Action(x=x, y=y, delay=0.05),
        Action(x=x, y=y, is_left_click=True, delay=0.08),
        Action(x=x, y=y, delay=0.05),
    ]


def scroll(x: int, y: int, delta_y: int = -3) -> List[Action]:
    """
    Scroll at *(x, y)*.  Negative *delta_y* scrolls down; positive scrolls up.
    """
    return [Action(x=x, y=y, wheel_delta_y=delta_y, delay=0.05)]


# ──────────────────────────────────────────────────────────────────────────────
# Compound helpers
# ──────────────────────────────────────────────────────────────────────────────

def click_and_type(x: int, y: int, text: str) -> List[Action]:
    """Click at *(x, y)* to focus, then type *text*."""
    return left_click(x, y) + type_text(text, x=x, y=y)


# ──────────────────────────────────────────────────────────────────────────────
# XFCE desktop layout constants (512 × 384)
# ──────────────────────────────────────────────────────────────────────────────

class XFCELayout:
    """
    Approximate pixel coordinates for common XFCE desktop UI elements at the
    512 × 384 resolution used by NeuralOS.

    These are best-effort estimates based on a standard XFCE layout with a
    bottom panel.  The neural simulation may not perfectly reproduce every
    interaction, so agents should use OCR verification where precision matters.
    """

    SCREEN_WIDTH = 512
    SCREEN_HEIGHT = 384

    # Bottom panel (taskbar)
    PANEL_Y = 370
    PANEL_HEIGHT = 14          # approximate height

    # Applications menu button (far left of panel)
    APPS_MENU_X = 30
    APPS_MENU_Y = 376

    # Desktop centre (safe area for right-clicking to get context menu)
    DESKTOP_CENTER_X = 256
    DESKTOP_CENTER_Y = 150

    # Right-click desktop context menu items (appear near the click position)
    # Approximate offsets from the click point for standard XFCE menus
    CONTEXT_MENU_OPEN_TERMINAL_OFFSET_Y = 22   # "Open Terminal Here" → first item
    CONTEXT_MENU_ITEM_HEIGHT = 22

    # File manager icon position (varies; use desktop centre for right-click)
    FILE_MANAGER_ICON_X = 30
    FILE_MANAGER_ICON_Y = 30

    @staticmethod
    def context_menu_item(click_x: int, click_y: int, item_index: int) -> tuple:
        """
        Estimate the position of the *item_index*-th entry in the XFCE
        desktop right-click context menu, given that the menu was triggered
        by a right-click at *(click_x, click_y)*.

        Item 0 = first menu entry.
        """
        offset_y = 10 + item_index * XFCELayout.CONTEXT_MENU_ITEM_HEIGHT
        return click_x + 60, click_y + offset_y
