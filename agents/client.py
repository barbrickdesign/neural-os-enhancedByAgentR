"""
NeuralOSClient
==============
WebSocket client for the NeuralOS demo at https://neural-os.com.

The dispatcher uses a JSON-over-WebSocket protocol:
  - Inbound  (agent → server): mouse/keyboard actions or control messages.
  - Outbound (server → agent): base-64-encoded PNG frames or status messages.

Typical interaction
-------------------
>>> import asyncio
>>> from agents.client import NeuralOSClient
>>>
>>> async def main():
...     async with NeuralOSClient() as client:
...         frame = await client.send_action(x=256, y=192)
...         # frame is a PIL.Image (512×384)
...
>>> asyncio.run(main())
"""

import asyncio
import base64
import io
import json
import logging
import time
from typing import Any, Callable, Dict, Optional

import websockets
from PIL import Image

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
DEFAULT_URL = "wss://neural-os.com/ws"
SCREEN_WIDTH = 512
SCREEN_HEIGHT = 384

HEARTBEAT_INTERVAL = 20  # seconds between keep-alive pings
FRAME_TIMEOUT = 60        # seconds to wait for a frame response


class NeuralOSClient:
    """
    Manages a persistent WebSocket connection to the NeuralOS dispatcher.

    Parameters
    ----------
    url : str
        WebSocket URL.  Defaults to ``wss://neural-os.com/ws``.
    on_queue_update : callable, optional
        Called with the raw queue-update dict when the session is waiting for a
        GPU worker.
    """

    def __init__(
        self,
        url: str = DEFAULT_URL,
        on_queue_update: Optional[Callable[[Dict], None]] = None,
    ):
        self.url = url
        self.on_queue_update = on_queue_update

        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._is_active = False            # True once a GPU worker is assigned
        self._last_frame: Optional[Image.Image] = None
        self._recv_task: Optional[asyncio.Task] = None
        self._frame_event = asyncio.Event()
        self._pending_result: Optional[Dict] = None
        self._heartbeat_task: Optional[asyncio.Task] = None

    # ── Context-manager helpers ───────────────────────────────────────────────

    async def __aenter__(self) -> "NeuralOSClient":
        await self.connect()
        return self

    async def __aexit__(self, *_) -> None:
        await self.close()

    # ── Connection lifecycle ──────────────────────────────────────────────────

    async def connect(self) -> None:
        """Open the WebSocket connection and start background tasks."""
        logger.info("Connecting to %s …", self.url)
        self._ws = await websockets.connect(
            self.url,
            ping_interval=None,   # we manage heartbeats manually
            open_timeout=30,
        )
        self._recv_task = asyncio.create_task(self._receive_loop())
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        logger.info("Connected.")

    async def close(self) -> None:
        """Close the WebSocket connection and cancel background tasks."""
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
        if self._recv_task:
            self._recv_task.cancel()
        if self._ws:
            await self._ws.close()
        logger.info("Connection closed.")

    # ── Sending ───────────────────────────────────────────────────────────────

    async def send_action(
        self,
        x: int = 256,
        y: int = 192,
        is_left_click: bool = False,
        is_right_click: bool = False,
        keys_down: Optional[list] = None,
        keys_up: Optional[list] = None,
        wheel_delta_x: int = 0,
        wheel_delta_y: int = 0,
        wait_for_frame: bool = True,
        timeout: float = FRAME_TIMEOUT,
    ) -> Optional[Image.Image]:
        """
        Send a mouse/keyboard action and optionally wait for a rendered frame.

        Parameters
        ----------
        x, y : int
            Mouse cursor position (clamped to [0, SCREEN_WIDTH-1] × [0, SCREEN_HEIGHT-1]).
        is_left_click : bool
            True if a left mouse button click should be issued.
        is_right_click : bool
            True if a right mouse button click should be issued.
        keys_down : list[str]
            Keys that transitioned to pressed this frame.
        keys_up : list[str]
            Keys that were released this frame.
        wheel_delta_x, wheel_delta_y : int
            Scroll wheel deltas.
        wait_for_frame : bool
            When True, block until the server returns a rendered frame and
            return a ``PIL.Image``.  When False, return None immediately.
        timeout : float
            Maximum seconds to wait for a frame.

        Returns
        -------
        PIL.Image or None
        """
        if self._ws is None:
            raise RuntimeError("Not connected.  Call connect() or use as async context manager.")

        payload: Dict[str, Any] = {
            "x": max(0, min(x, SCREEN_WIDTH - 1)),
            "y": max(0, min(y, SCREEN_HEIGHT - 1)),
            "is_left_click": is_left_click,
            "is_right_click": is_right_click,
            "keys_down": keys_down or [],
            "keys_up": keys_up or [],
            "wheel_delta_x": wheel_delta_x,
            "wheel_delta_y": wheel_delta_y,
        }

        if wait_for_frame:
            self._frame_event.clear()

        await self._ws.send(json.dumps(payload))

        if not wait_for_frame:
            return None

        try:
            await asyncio.wait_for(self._frame_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("Timed out waiting for frame after %ss", timeout)
            return self._last_frame

        return self._last_frame

    async def send_control(
        self,
        message_type: str,
        wait_for_frame: bool = False,
        timeout: float = 10.0,
        **kwargs,
    ) -> Optional[Dict]:
        """
        Send a control message (``reset``, ``update_sampling_steps``, etc.).

        Returns the server's JSON response dict.
        """
        if self._ws is None:
            raise RuntimeError("Not connected.")

        payload = {"type": message_type, **kwargs}

        if wait_for_frame:
            self._frame_event.clear()

        await self._ws.send(json.dumps(payload))

        if not wait_for_frame:
            # Give the server a moment to process
            await asyncio.sleep(0.2)
            return self._pending_result

        try:
            await asyncio.wait_for(self._frame_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("Timed out waiting for control response.")

        return self._pending_result

    async def reset(self) -> None:
        """Reset the NeuralOS simulation to its initial desktop state."""
        logger.info("Resetting session …")
        await self.send_control("reset")
        self._last_frame = None

    # ── Frame access ──────────────────────────────────────────────────────────

    @property
    def last_frame(self) -> Optional[Image.Image]:
        """The most recently received rendered frame, or None."""
        return self._last_frame

    @property
    def is_active(self) -> bool:
        """True once the session has been assigned a GPU worker."""
        return self._is_active

    async def wait_until_active(self, timeout: float = 300.0, poll: float = 2.0) -> None:
        """
        Block until the session is assigned a GPU worker (leaves the queue).

        Raises ``TimeoutError`` if *timeout* seconds elapse without becoming active.
        """
        deadline = time.monotonic() + timeout
        while not self._is_active:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Session not active after {timeout}s. Still in queue.")
            await asyncio.sleep(poll)
        logger.info("Session is now active (GPU worker assigned).")

    # ── Internal background tasks ─────────────────────────────────────────────

    async def _receive_loop(self) -> None:
        """Continuously receive messages from the server."""
        try:
            async for raw in self._ws:
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    logger.warning("Received non-JSON message: %r", raw[:80])
                    continue

                await self._handle_message(msg)
        except websockets.exceptions.ConnectionClosed:
            logger.info("WebSocket connection closed by server.")
        except asyncio.CancelledError:
            pass

    async def _handle_message(self, msg: Dict) -> None:
        """Dispatch an incoming server message."""
        msg_type = msg.get("type")

        # ── Rendered frame ────────────────────────────────────────────────────
        if "image" in msg and msg_type != "error":
            self._is_active = True
            try:
                img_data = base64.b64decode(msg["image"])
                self._last_frame = Image.open(io.BytesIO(img_data)).convert("RGB")
            except Exception as exc:
                logger.error("Failed to decode frame image: %s", exc)
            self._pending_result = msg
            self._frame_event.set()
            return

        # ── Queue status ──────────────────────────────────────────────────────
        if msg_type == "queue_update":
            position = msg.get("position", "?")
            estimated = msg.get("estimated_wait", "?")
            logger.info("In queue – position %s, estimated wait %ss", position, estimated)
            if self.on_queue_update:
                self.on_queue_update(msg)
            return

        # ── Session became active ─────────────────────────────────────────────
        if msg_type == "session_started":
            self._is_active = True
            logger.info("Session started – GPU worker assigned.")
            return

        # ── Heartbeat ─────────────────────────────────────────────────────────
        if msg_type == "heartbeat_response":
            return

        # ── Control responses ─────────────────────────────────────────────────
        if msg_type in {"reset_confirmed", "steps_updated", "rnn_updated", "settings", "activity_reset"}:
            self._pending_result = msg
            self._frame_event.set()
            return

        # ── Errors ────────────────────────────────────────────────────────────
        if msg_type == "error":
            logger.error("Server error: %s", msg.get("message", msg))
            self._pending_result = msg
            self._frame_event.set()
            return

        # ── Worker failure → session is back in queue ─────────────────────────
        if msg_type == "worker_failure":
            logger.warning("Worker failed, re-queuing: %s", msg.get("message", ""))
            self._is_active = False
            return

        logger.debug("Unhandled message type %r: %s", msg_type, msg)

    async def _heartbeat_loop(self) -> None:
        """Send periodic heartbeat pings to keep the connection alive."""
        try:
            while True:
                await asyncio.sleep(HEARTBEAT_INTERVAL)
                if self._ws and not self._ws.closed:
                    await self._ws.send(json.dumps({"type": "heartbeat"}))
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("Heartbeat loop error: %s", exc)
