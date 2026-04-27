# NeuralOS Autonomous Agent Framework

This directory contains the **autonomous agent framework** that allows software
agents to connect to the [NeuralOS](https://neural-os.com) simulation and use
it as a virtual machine for computing tasks.

Agents interact with the simulated Ubuntu XFCE desktop by sending
mouse/keyboard events over a WebSocket connection and reading back rendered
screen frames.

---

## Architecture

```
agents/
├── __init__.py          # Package exports
├── client.py            # WebSocket client (NeuralOSClient)
├── actions.py           # Action primitives and XFCE layout constants
├── screen.py            # Frame reading and OCR helpers
├── base_agent.py        # BaseAgent – mouse, keyboard, wait helpers
├── terminal_agent.py    # TerminalAgent – open terminal, run CLI commands
├── task_agent.py        # TaskAgent – autonomous multi-step task execution
└── README.md            # This file

examples/
├── system_info.py       # Print system info from the NeuralOS VM
├── run_commands.py      # Run an explicit list of shell commands
└── autonomous_task.py   # LLM-driven autonomous task execution (needs OpenAI key)
```

### Class hierarchy

```
NeuralOSClient            ← raw WebSocket protocol
     ↑
  BaseAgent               ← mouse / keyboard / OCR actions
     ↑
  TerminalAgent           ← open terminal, run commands, read output
     ↑
  TaskAgent               ← high-level task planning & execution
```

---

## WebSocket Protocol

The NeuralOS dispatcher speaks JSON over WebSockets at `wss://neural-os.com/ws`.

### Client → Server (action message)

```json
{
  "x": 256,
  "y": 192,
  "is_left_click": false,
  "is_right_click": false,
  "keys_down": [],
  "keys_up": [],
  "wheel_delta_x": 0,
  "wheel_delta_y": 0
}
```

### Client → Server (control messages)

| `"type"` value         | Purpose                                  |
|------------------------|------------------------------------------|
| `"heartbeat"`          | Keep-alive ping                          |
| `"reset"`              | Reset simulation to initial desktop      |
| `"update_sampling_steps"` | Change diffusion sampling steps       |
| `"update_use_rnn"`     | Toggle RNN-only fast inference mode      |
| `"get_settings"`       | Request current settings                 |

### Server → Client

| Field / type            | Description                              |
|-------------------------|------------------------------------------|
| `{"image": "<base64>"}` | PNG-encoded rendered frame (512 × 384)   |
| `{"type": "queue_update", "position": N, ...}` | Queue status  |
| `{"type": "session_started"}` | GPU worker assigned              |
| `{"type": "reset_confirmed"}` | Reset acknowledged               |
| `{"type": "heartbeat_response"}` | Response to heartbeat         |
| `{"type": "error", "message": "..."}` | Error from server          |

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements-agents.txt
```

For OCR support (reading terminal output):
```bash
pip install pytesseract
# Ubuntu / Debian:
sudo apt-get install -y tesseract-ocr
# macOS:
brew install tesseract
```

### 2. Run the system-info example

```bash
python examples/system_info.py
```

### 3. Run a custom command sequence

```python
import asyncio
from agents import TerminalAgent

async def main():
    async with TerminalAgent() as agent:
        await agent.wait_until_active()   # wait for GPU worker
        await agent.open_terminal()

        output = await agent.run_and_read("uname -a")
        print("OS:", output)

        output = await agent.run_and_read("df -h /")
        print("Disk:", output)

asyncio.run(main())
```

### 4. Autonomous multi-step execution

```python
import asyncio
from agents import TaskAgent

async def main():
    async with TaskAgent() as agent:
        await agent.wait_until_active()
        result = await agent.run_task(
            "Collect system information",
            commands=[
                "uname -a",
                "cat /etc/os-release",
                "free -h",
                "df -h",
            ],
        )
        print(result)

asyncio.run(main())
```

### 5. LLM-driven autonomous agent (requires OpenAI API key)

```python
import asyncio, os
from agents import TaskAgent

async def main():
    async with TaskAgent(openai_api_key=os.environ["OPENAI_API_KEY"]) as agent:
        await agent.wait_until_active()
        result = await agent.run_task(
            "Find the 5 largest files in /usr/bin and show their sizes"
        )
        print(result)

asyncio.run(main())
```

---

## Key Classes

### `NeuralOSClient`

Low-level WebSocket client. Use if you need full protocol control.

```python
async with NeuralOSClient("wss://neural-os.com/ws") as client:
    await client.wait_until_active()
    frame = await client.send_action(x=100, y=100, is_left_click=True)
    # frame is a PIL.Image (512×384)
```

### `BaseAgent`

Wraps `NeuralOSClient` with ergonomic action methods.

```python
async with BaseAgent() as agent:
    await agent.wait_until_active()
    await agent.left_click(256, 192)
    await agent.type_text("hello world\n")
    await agent.key_shortcut("ctrl", "c")
    text = agent.read_screen_text()  # OCR of current frame
```

### `TerminalAgent`

Opens an Xfce Terminal and runs CLI commands.

```python
async with TerminalAgent() as agent:
    await agent.wait_until_active()
    await agent.open_terminal()
    output = await agent.run_and_read("python3 --version")

    async with agent.interactive_shell():
        outputs = await agent.run_script("""
            echo "Hello from NeuralOS"
            ls /tmp
            date
        """)
```

### `TaskAgent`

High-level task execution with optional LLM planning.

```python
async with TaskAgent(openai_api_key="sk-...") as agent:
    await agent.wait_until_active()

    # Scripted task
    result = await agent.run_task("Check disk space", commands=["df -h"])

    # LLM-planned task
    result = await agent.run_task(
        "Set up a Python virtual environment and install numpy"
    )
    print(result)

    # Collect system info shortcut
    result = await agent.system_info()
    print(result)
```

---

## Action Primitives (`agents/actions.py`)

```python
from agents.actions import (
    type_text,       # str → List[Action]
    key_shortcut,    # *keys → List[Action]
    press_key,       # key → List[Action]
    left_click,      # (x, y) → List[Action]
    right_click,     # (x, y) → List[Action]
    double_click,    # (x, y) → List[Action]
    scroll,          # (x, y, delta_y) → List[Action]
    move_to,         # (x, y, steps) → List[Action]
    click_and_type,  # (x, y, text) → List[Action]
    XFCELayout,      # XFCE desktop coordinate constants
)
```

---

## Notes and Limitations

1. **NeuralOS is a neural simulation** – it is not a real VM.  The model
   predicts what the screen *should* look like; it may not perfectly simulate
   all interactions, especially fast typing or complex application state.

2. **OCR accuracy** – the rendered frames are neural hallucinations and may
   contain visual artefacts that degrade Tesseract accuracy.  For best
   results: use short commands with clear text output, increase the OCR scale
   factor, or verify outputs with multiple reads.

3. **Session queue** – `neural-os.com` serves multiple users from a pool of
   GPU workers.  Your session may spend time in a queue before a GPU worker is
   assigned.  Use `wait_until_active()` to block until your session becomes
   active.

4. **Stateless simulation** – the simulation has no persistent filesystem
   between sessions.  Any files written are lost when the session ends.

5. **Screen dimensions** – always 512 × 384 pixels.
