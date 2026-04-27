"""
TerminalAgent
=============
An agent that opens an Xfce Terminal inside the NeuralOS simulation and
provides a CLI-like interface for executing shell commands.

Key capabilities
----------------
* ``open_terminal()``       – Open an Xfce Terminal window.
* ``run_command(cmd)``      – Type *cmd* + Enter and wait for the prompt.
* ``run_and_read(cmd)``     – Run *cmd* and return OCR-extracted output.
* ``interactive_shell()``   – Async context manager giving a persistent shell.

Strategy for opening a terminal
---------------------------------
The agent tries the following in order, stopping as soon as a dark terminal
background is detected:

1. **Ctrl+Alt+T** – common keyboard shortcut on Ubuntu.
2. **Right-click desktop → "Open Terminal Here"** – standard XFCE option.
3. **Panel Applications menu → System → Xfce Terminal** – fallback via menu.

Usage
-----
>>> import asyncio
>>> from agents import TerminalAgent
>>>
>>> async def main():
...     async with TerminalAgent() as agent:
...         await agent.wait_until_active()
...         await agent.open_terminal()
...         output = await agent.run_and_read("uname -a")
...         print(output)
...
>>> asyncio.run(main())
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional

from PIL import Image

from .actions import (
    XFCELayout,
    left_click,
    right_click,
    press_key,
    type_text,
    key_shortcut,
    Action,
)
from .base_agent import BaseAgent
from .screen import is_dark_background, read_terminal, last_prompt_line

logger = logging.getLogger(__name__)

# Region assumed to be occupied by an open maximised terminal window
_TERMINAL_REGION = (0, 20, 512, 355)


class TerminalAgent(BaseAgent):
    """
    Extends :class:`~agents.base_agent.BaseAgent` with terminal-specific
    capabilities.

    Parameters
    ----------
    url : str, optional
        WebSocket URL of the NeuralOS dispatcher.
    action_delay : float
        Seconds to pause between consecutive actions.
    """

    def __init__(self, url: str = "wss://neural-os.com/ws", action_delay: float = 0.15):
        super().__init__(url=url, action_delay=action_delay)
        self._terminal_open: bool = False

    # ── Terminal detection ────────────────────────────────────────────────────

    def _terminal_is_visible(self) -> bool:
        """
        Heuristic: assume a terminal is visible if the centre of the screen
        has a dark background typical of a terminal window.
        """
        frame = self.get_screen()
        if frame is None:
            return False
        return is_dark_background(frame, _TERMINAL_REGION)

    # ── Opening the terminal ──────────────────────────────────────────────────

    async def open_terminal(self, timeout: float = 20.0) -> bool:
        """
        Open an Xfce Terminal window using one of several strategies.

        Returns
        -------
        bool
            True if a terminal appears to have opened successfully.
        """
        if self._terminal_is_visible():
            logger.info("Terminal already visible.")
            self._terminal_open = True
            return True

        # Strategy 1 – Ctrl+Alt+T
        logger.info("Trying Ctrl+Alt+T to open terminal …")
        await self.key_shortcut("ctrl", "alt", "t")
        await asyncio.sleep(1.5)
        if self._terminal_is_visible():
            logger.info("Terminal opened via Ctrl+Alt+T.")
            self._terminal_open = True
            return True

        # Strategy 2 – right-click desktop → "Open Terminal Here"
        logger.info("Trying right-click → Open Terminal Here …")
        cx, cy = XFCELayout.DESKTOP_CENTER_X, XFCELayout.DESKTOP_CENTER_Y
        await self.right_click(cx, cy)
        await asyncio.sleep(0.8)

        # The menu appears near the click.  "Open Terminal Here" is typically
        # the first or second entry in the XFCE desktop right-click menu.
        for item_index in range(0, 6):
            item_x, item_y = XFCELayout.context_menu_item(cx, cy, item_index)
            await self.left_click(item_x, item_y)
            await asyncio.sleep(1.5)
            if self._terminal_is_visible():
                logger.info("Terminal opened via right-click menu (item %d).", item_index)
                self._terminal_open = True
                return True

        # Strategy 3 – Applications panel menu
        logger.info("Trying Applications menu …")
        await self.left_click(XFCELayout.APPS_MENU_X, XFCELayout.APPS_MENU_Y)
        await asyncio.sleep(0.8)
        # Navigate: System (typically second category) → Terminal
        # Approximate menu traversal using arrow keys
        await self.press_key("down")
        await asyncio.sleep(0.3)
        await self.press_key("down")
        await asyncio.sleep(0.3)
        await self.press_key("enter")
        await asyncio.sleep(0.8)
        await self.press_key("down")
        await asyncio.sleep(0.3)
        await self.press_key("enter")
        await asyncio.sleep(2.0)

        if self._terminal_is_visible():
            logger.info("Terminal opened via Applications menu.")
            self._terminal_open = True
            return True

        logger.warning("Could not confirm terminal opened after all strategies.")
        return False

    async def close_terminal(self) -> None:
        """Close the terminal window with Alt+F4."""
        await self.key_shortcut("alt", "f4")
        await asyncio.sleep(0.5)
        self._terminal_open = False

    # ── Command execution ─────────────────────────────────────────────────────

    async def run_command(
        self,
        command: str,
        timeout: float = 30.0,
        extra_delay: float = 0.5,
    ) -> Optional[Image.Image]:
        """
        Type *command* in the terminal and press Enter.

        Waits for a shell prompt to re-appear (up to *timeout* seconds) before
        returning, giving the command time to finish.

        Parameters
        ----------
        command : str
            Shell command string (do **not** include a trailing newline).
        timeout : float
            Seconds to wait for the prompt to return.
        extra_delay : float
            Additional seconds to wait after the prompt appears, so that the
            neural simulation has time to fully render any remaining output.

        Returns
        -------
        PIL.Image or None
            The final rendered frame.
        """
        if not self._terminal_open:
            raise RuntimeError(
                "Terminal is not open.  Call open_terminal() first."
            )

        # Click inside the terminal to make sure it has keyboard focus
        tx, ty = 256, 190   # centre of the terminal area
        await self.left_click(tx, ty)
        await asyncio.sleep(0.2)

        # Type the command + Enter
        full_command = command + "\n"
        await self.execute_actions(type_text(full_command, x=tx, y=ty))

        # Wait for the prompt to reappear
        logger.info("Waiting for prompt after: %r", command)
        appeared = await self.wait_for_prompt(timeout=timeout)
        if not appeared:
            logger.warning("Prompt did not reappear within %ss for: %r", timeout, command)

        if extra_delay > 0:
            await asyncio.sleep(extra_delay)

        return self.get_screen()

    async def run_and_read(
        self,
        command: str,
        timeout: float = 30.0,
    ) -> str:
        """
        Run *command* and return the terminal output as a string (via OCR).

        Note: OCR accuracy depends on the visual quality of the neural
        simulation.  For best results use short, simple commands with clear
        text output.

        Parameters
        ----------
        command : str
            Shell command to execute.
        timeout : float
            Seconds to wait for the command to finish.

        Returns
        -------
        str
            OCR-extracted text from the terminal region.
        """
        frame = await self.run_command(command, timeout=timeout)
        if frame is None:
            return ""
        try:
            raw = read_terminal(frame, region=_TERMINAL_REGION)
            from .screen import command_output
            return command_output(raw, command)
        except ImportError:
            logger.warning("pytesseract not available; returning empty output string.")
            return ""

    async def clear_terminal(self) -> None:
        """Send ``clear`` to clear the terminal buffer."""
        await self.run_command("clear", timeout=5.0)

    # ── Interactive shell context manager ─────────────────────────────────────

    @asynccontextmanager
    async def interactive_shell(
        self,
        timeout: float = 300.0,
    ) -> AsyncGenerator["TerminalAgent", None]:
        """
        Async context manager that ensures a terminal is open for the duration
        of the block and closes it (via ``exit``) on exit.

        Usage::

            async with agent.interactive_shell():
                await agent.run_command("python3 --version")
                output = await agent.run_and_read("ls -la /home")
        """
        opened = await self.open_terminal(timeout=timeout)
        if not opened:
            raise RuntimeError("Failed to open terminal.")
        try:
            yield self
        finally:
            try:
                await self.run_command("exit", timeout=5.0)
            except Exception:
                pass

    # ── Convenience helpers ───────────────────────────────────────────────────

    async def run_script(
        self,
        script: str,
        timeout_per_line: float = 30.0,
    ) -> list[str]:
        """
        Execute a multi-line shell script, running each non-empty line as a
        separate command.

        Returns a list of OCR-extracted outputs, one entry per command.
        """
        outputs: list[str] = []
        for line in script.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            output = await self.run_and_read(line, timeout=timeout_per_line)
            outputs.append(output)
        return outputs

    async def install_package(self, package: str) -> str:
        """
        Install a Debian/Ubuntu package with ``apt-get install -y``.

        Requires the simulated OS to have sudo/root access (the NeuralOS
        training environment runs as root inside the container).
        """
        cmd = f"apt-get install -y {package}"
        return await self.run_and_read(cmd, timeout=120.0)

    async def run_python(self, code: str, timeout: float = 30.0) -> str:
        """
        Execute a single-line Python expression in the terminal and return the
        output.

        For multi-line scripts write a ``.py`` file first using
        ``echo``/``cat`` and then ``python3 <file>``.
        """
        # Use double-quoted argument to avoid single-quote escaping issues.
        # Escape only double-quotes and backslashes inside the code string.
        safe_code = code.replace("\\", "\\\\").replace('"', '\\"')
        cmd = f'python3 -c "{safe_code}"'
        return await self.run_and_read(cmd, timeout=timeout)
