"""
BaseAgent
=========
The ``BaseAgent`` class wraps :class:`~agents.client.NeuralOSClient` and
exposes a clean, high-level API for autonomous agents to control the NeuralOS
virtual machine.

Every public method corresponds to one or more rendered frames and blocks
until a frame is received (or a timeout is hit).

Usage
-----
>>> import asyncio
>>> from agents import BaseAgent
>>>
>>> async def main():
...     async with BaseAgent() as agent:
...         await agent.wait_until_active()
...         frame = await agent.mouse_move(256, 192)
...         frame = await agent.left_click(100, 50)
...         frame = await agent.type_text("hello world\\n")
...
>>> asyncio.run(main())
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import List, Optional

from PIL import Image

from .actions import (
    Action,
    XFCELayout,
    click_and_type,
    double_click,
    key_shortcut,
    left_click as _lc,
    move_to,
    press_key,
    right_click as _rc,
    scroll,
    type_text,
)
from .client import NeuralOSClient
from .screen import find_text_in_image, ocr_image, read_terminal

logger = logging.getLogger(__name__)


class BaseAgent:
    """
    High-level agent wrapper around :class:`~agents.client.NeuralOSClient`.

    Parameters
    ----------
    url : str, optional
        WebSocket URL of the NeuralOS dispatcher.
    action_delay : float
        Seconds to pause between consecutive actions.  Increase if the model
        needs more time to settle between inputs.
    client : NeuralOSClient, optional
        Supply a pre-constructed client (useful for testing).
    """

    DEFAULT_ACTION_DELAY = 0.15

    def __init__(
        self,
        url: str = "wss://neural-os.com/ws",
        action_delay: float = DEFAULT_ACTION_DELAY,
        client: Optional[NeuralOSClient] = None,
    ):
        self._client = client or NeuralOSClient(url=url)
        self._action_delay = action_delay
        self._current_x: int = XFCELayout.DESKTOP_CENTER_X
        self._current_y: int = XFCELayout.DESKTOP_CENTER_Y

    # ── Context-manager ───────────────────────────────────────────────────────

    async def __aenter__(self) -> "BaseAgent":
        await self._client.connect()
        return self

    async def __aexit__(self, *_) -> None:
        await self._client.close()

    # ── Session control ───────────────────────────────────────────────────────

    async def wait_until_active(self, timeout: float = 300.0) -> None:
        """Block until a GPU worker has been assigned to this session."""
        await self._client.wait_until_active(timeout=timeout)

    async def reset(self) -> None:
        """Reset the NeuralOS simulation to the initial XFCE desktop."""
        await self._client.reset()

    @property
    def last_frame(self) -> Optional[Image.Image]:
        """The most recently received frame."""
        return self._client.last_frame

    @property
    def client(self) -> NeuralOSClient:
        """Direct access to the underlying :class:`NeuralOSClient`."""
        return self._client

    # ── Low-level action execution ────────────────────────────────────────────

    async def execute_actions(
        self,
        actions: List[Action],
        wait_last: bool = True,
    ) -> Optional[Image.Image]:
        """
        Execute a list of :class:`~agents.actions.Action` objects sequentially.

        Parameters
        ----------
        actions : list[Action]
            Sequence of actions to send.
        wait_last : bool
            If True, wait for a rendered frame after the *last* action.

        Returns
        -------
        PIL.Image or None
            The frame rendered after the last action (if *wait_last=True*).
        """
        frame: Optional[Image.Image] = None
        for i, action in enumerate(actions):
            is_last = i == len(actions) - 1
            frame = await self._client.send_action(
                x=action.x,
                y=action.y,
                is_left_click=action.is_left_click,
                is_right_click=action.is_right_click,
                keys_down=action.keys_down,
                keys_up=action.keys_up,
                wheel_delta_x=action.wheel_delta_x,
                wheel_delta_y=action.wheel_delta_y,
                wait_for_frame=is_last and wait_last,
            )
            delay = max(action.delay, self._action_delay)
            await asyncio.sleep(delay)
        return frame

    # ── Mouse actions ─────────────────────────────────────────────────────────

    async def mouse_move(self, x: int, y: int, steps: int = 1) -> Optional[Image.Image]:
        """Move the cursor to *(x, y)*."""
        start_x, start_y = self._current_x, self._current_y
        self._current_x, self._current_y = x, y
        return await self.execute_actions(
            move_to(x, y, steps=steps, start_x=start_x, start_y=start_y)
        )

    async def left_click(self, x: int, y: int) -> Optional[Image.Image]:
        """Move to *(x, y)* and left-click."""
        self._current_x, self._current_y = x, y
        return await self.execute_actions(_lc(x, y))

    async def right_click(self, x: int, y: int) -> Optional[Image.Image]:
        """Move to *(x, y)* and right-click."""
        self._current_x, self._current_y = x, y
        return await self.execute_actions(_rc(x, y))

    async def double_click(self, x: int, y: int) -> Optional[Image.Image]:
        """Move to *(x, y)* and double-click."""
        self._current_x, self._current_y = x, y
        return await self.execute_actions(double_click(x, y))

    async def scroll(self, x: int, y: int, delta_y: int = -3) -> Optional[Image.Image]:
        """Scroll at *(x, y)*.  Negative *delta_y* scrolls down."""
        return await self.execute_actions(scroll(x, y, delta_y=delta_y))

    # ── Keyboard actions ──────────────────────────────────────────────────────

    async def type_text(self, text: str) -> Optional[Image.Image]:
        """
        Type *text* at the current cursor position.

        Sends characters one by one so the model can track state transitions.
        """
        return await self.execute_actions(
            type_text(text, x=self._current_x, y=self._current_y)
        )

    async def press_key(self, key: str) -> Optional[Image.Image]:
        """Press and release a single named key (e.g. ``"enter"``, ``"escape"``)."""
        return await self.execute_actions(
            press_key(key, x=self._current_x, y=self._current_y)
        )

    async def key_shortcut(self, *keys: str) -> Optional[Image.Image]:
        """
        Press a keyboard shortcut.  All keys go down simultaneously then up.

        Example::

            await agent.key_shortcut("ctrl", "alt", "t")   # open terminal
            await agent.key_shortcut("ctrl", "c")          # interrupt
        """
        return await self.execute_actions(
            key_shortcut(*keys, x=self._current_x, y=self._current_y)
        )

    # ── Screen reading ────────────────────────────────────────────────────────

    def get_screen(self) -> Optional[Image.Image]:
        """Return the last rendered frame (no new action sent)."""
        return self._client.last_frame

    def read_screen_text(self) -> str:
        """Run OCR on the last frame and return the extracted text."""
        frame = self.get_screen()
        if frame is None:
            return ""
        return ocr_image(frame)

    def screen_contains(self, text: str, case_sensitive: bool = False) -> bool:
        """Return True if *text* appears in the current screen (via OCR)."""
        frame = self.get_screen()
        if frame is None:
            return False
        return find_text_in_image(frame, text, case_sensitive=case_sensitive)

    # ── Waiting helpers ───────────────────────────────────────────────────────

    async def wait_for_text(
        self,
        text: str,
        timeout: float = 30.0,
        poll_action: Optional[Action] = None,
        case_sensitive: bool = False,
    ) -> bool:
        """
        Wait until *text* appears on screen (as detected by OCR).

        Parameters
        ----------
        text : str
            Text to wait for.
        timeout : float
            Maximum seconds to wait.
        poll_action : Action, optional
            If given, send this action each poll cycle to generate new frames.
            Defaults to a no-op mouse movement at the current position.
        case_sensitive : bool
            Case-sensitive OCR match.

        Returns
        -------
        bool
            True if the text appeared before the timeout.
        """
        if poll_action is None:
            poll_action = Action(x=self._current_x, y=self._current_y)

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            await self.execute_actions([poll_action])
            if self.screen_contains(text, case_sensitive=case_sensitive):
                return True
            await asyncio.sleep(0.5)
        return False

    async def wait_for_prompt(self, timeout: float = 30.0) -> bool:
        """
        Wait until a shell prompt (``$``, ``#``, ``❯``) appears on screen.

        Useful for waiting for a command to finish executing in the terminal.
        """
        return await self.wait_for_text("$", timeout=timeout)

    async def idle(self, seconds: float) -> None:
        """
        Keep the connection alive for *seconds* without issuing any meaningful
        actions (sends no-op mouse moves to stay in the session).
        """
        end = time.monotonic() + seconds
        noop = Action(x=self._current_x, y=self._current_y)
        while time.monotonic() < end:
            await self.execute_actions([noop])
            await asyncio.sleep(1.0)

    # ── Convenience shortcuts ─────────────────────────────────────────────────

    async def click_and_type(self, x: int, y: int, text: str) -> Optional[Image.Image]:
        """Click at *(x, y)* to focus, then type *text*."""
        self._current_x, self._current_y = x, y
        return await self.execute_actions(click_and_type(x, y, text))
