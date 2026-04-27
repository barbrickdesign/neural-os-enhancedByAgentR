"""
TaskAgent
=========
A high-level autonomous agent that can plan and execute multi-step computing
tasks inside the NeuralOS virtual machine.

The agent uses the :class:`~agents.terminal_agent.TerminalAgent` as its
primary interface for executing shell commands and combines it with an
optional LLM planner for deciding which commands to run.

Usage – without LLM (scripted tasks)
--------------------------------------
>>> import asyncio
>>> from agents import TaskAgent
>>>
>>> async def main():
...     async with TaskAgent() as agent:
...         await agent.wait_until_active()
...         result = await agent.run_task(
...             "List all running processes and save to /tmp/procs.txt",
...             commands=["ps aux > /tmp/procs.txt", "cat /tmp/procs.txt"],
...         )
...         print(result)
...
>>> asyncio.run(main())

Usage – with OpenAI LLM planner
--------------------------------
>>> import asyncio, os
>>> from agents import TaskAgent
>>>
>>> async def main():
...     async with TaskAgent(openai_api_key=os.environ["OPENAI_API_KEY"]) as agent:
...         await agent.wait_until_active()
...         result = await agent.run_task(
...             "Find the 5 largest files in /usr/bin"
...         )
...         print(result)
...
>>> asyncio.run(main())
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional

from .terminal_agent import TerminalAgent

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Simple result container
# ──────────────────────────────────────────────────────────────────────────────

class TaskResult:
    """Container for the outcome of a :meth:`TaskAgent.run_task` call."""

    def __init__(
        self,
        task: str,
        commands: List[str],
        outputs: List[str],
        success: bool,
        elapsed: float,
        notes: str = "",
    ):
        self.task = task
        self.commands = commands
        self.outputs = outputs
        self.success = success
        self.elapsed = elapsed
        self.notes = notes

    def __str__(self) -> str:
        lines = [
            f"Task     : {self.task}",
            f"Success  : {self.success}",
            f"Elapsed  : {self.elapsed:.1f}s",
        ]
        for cmd, out in zip(self.commands, self.outputs):
            lines.append(f"\n  $ {cmd}")
            if out:
                for oline in out.splitlines()[:20]:   # cap display to 20 lines
                    lines.append(f"    {oline}")
        if self.notes:
            lines.append(f"\nNotes: {self.notes}")
        return "\n".join(lines)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "commands": self.commands,
            "outputs": self.outputs,
            "success": self.success,
            "elapsed": self.elapsed,
            "notes": self.notes,
        }


# ──────────────────────────────────────────────────────────────────────────────
# LLM planner (optional)
# ──────────────────────────────────────────────────────────────────────────────

class LLMPlanner:
    """
    Very thin wrapper around the OpenAI Chat Completions API for generating
    shell command plans.

    Parameters
    ----------
    api_key : str
        OpenAI API key.
    model : str
        Model name (e.g. ``"gpt-4o"``).
    max_commands : int
        Maximum number of commands to generate per plan.
    """

    SYSTEM_PROMPT = (
        "You are an autonomous agent controlling an Ubuntu XFCE desktop "
        "via a terminal.  Given a task description you produce a JSON list "
        "of shell commands that accomplishes the task.  "
        "Output ONLY a JSON array of strings (the commands), nothing else.  "
        "Example output: [\"ls -la\", \"cat /etc/os-release\"]"
    )

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        max_commands: int = 20,
    ):
        self._api_key = api_key
        self._model = model
        self._max_commands = max_commands

    async def plan(self, task: str, context: str = "") -> List[str]:
        """
        Generate a list of shell commands to accomplish *task*.

        Parameters
        ----------
        task : str
            Natural-language description of the computing task.
        context : str
            Optional additional context (e.g. previous command outputs).

        Returns
        -------
        list[str]
            Ordered list of shell commands.
        """
        try:
            import openai  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "openai package is required for LLM planning.  "
                "Install with: pip install openai"
            ) from exc

        messages = [{"role": "system", "content": self.SYSTEM_PROMPT}]
        user_content = f"Task: {task}"
        if context:
            user_content += f"\n\nContext (previous outputs):\n{context}"
        messages.append({"role": "user", "content": user_content})

        client = openai.AsyncOpenAI(api_key=self._api_key)
        response = await client.chat.completions.create(
            model=self._model,
            messages=messages,
            max_tokens=512,
            temperature=0.2,
        )

        raw = response.choices[0].message.content.strip()
        try:
            commands = json.loads(raw)
            if not isinstance(commands, list):
                raise ValueError("Expected a JSON list")
            return [str(c) for c in commands[: self._max_commands]]
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("LLM returned non-JSON plan (%s).  Treating as single command.", exc)
            return [raw]


# ──────────────────────────────────────────────────────────────────────────────
# TaskAgent
# ──────────────────────────────────────────────────────────────────────────────

class TaskAgent(TerminalAgent):
    """
    High-level autonomous agent for executing computing tasks inside the
    NeuralOS virtual machine.

    Parameters
    ----------
    url : str, optional
        WebSocket URL of the NeuralOS dispatcher.
    action_delay : float
        Seconds between consecutive actions.
    openai_api_key : str, optional
        OpenAI API key.  When provided, :meth:`run_task` can generate command
        plans automatically via GPT.
    llm_model : str
        OpenAI model to use for planning.
    """

    def __init__(
        self,
        url: str = "wss://neural-os.com/ws",
        action_delay: float = 0.15,
        openai_api_key: Optional[str] = None,
        llm_model: str = "gpt-4o",
    ):
        super().__init__(url=url, action_delay=action_delay)
        self._planner: Optional[LLMPlanner] = None
        if openai_api_key:
            self._planner = LLMPlanner(api_key=openai_api_key, model=llm_model)

    # ── Core task runner ──────────────────────────────────────────────────────

    async def run_task(
        self,
        task: str,
        commands: Optional[List[str]] = None,
        timeout_per_command: float = 60.0,
        open_terminal: bool = True,
    ) -> TaskResult:
        """
        Execute a computing task in the NeuralOS terminal.

        Parameters
        ----------
        task : str
            Natural-language description of the task (used for logging and
            LLM planning).
        commands : list[str], optional
            Explicit list of shell commands to run.  If omitted and an
            ``openai_api_key`` was provided, the LLM planner generates the
            commands automatically.
        timeout_per_command : float
            Maximum seconds to wait for each command to finish.
        open_terminal : bool
            If True, ensure a terminal is open before executing commands.

        Returns
        -------
        TaskResult
        """
        start = time.monotonic()
        logger.info("Starting task: %s", task)

        # ── Ensure terminal is open ───────────────────────────────────────────
        if open_terminal and not self._terminal_open:
            opened = await self.open_terminal()
            if not opened:
                return TaskResult(
                    task=task, commands=[], outputs=[], success=False,
                    elapsed=time.monotonic() - start,
                    notes="Failed to open terminal.",
                )

        # ── Generate commands if not provided ─────────────────────────────────
        if commands is None:
            if self._planner is None:
                return TaskResult(
                    task=task, commands=[], outputs=[], success=False,
                    elapsed=time.monotonic() - start,
                    notes=(
                        "No commands provided and no LLM planner configured.  "
                        "Pass commands=[] or provide openai_api_key."
                    ),
                )
            logger.info("Generating plan via LLM …")
            commands = await self._planner.plan(task)
            logger.info("Generated %d commands: %s", len(commands), commands)

        # ── Execute commands ──────────────────────────────────────────────────
        executed_commands: List[str] = []
        outputs: List[str] = []

        for cmd in commands:
            logger.info("Executing: %r", cmd)
            try:
                output = await self.run_and_read(cmd, timeout=timeout_per_command)
                executed_commands.append(cmd)
                outputs.append(output)
                logger.info("Output snippet: %r", output[:200])
            except Exception as exc:
                logger.error("Error executing %r: %s", cmd, exc)
                executed_commands.append(cmd)
                outputs.append(f"[ERROR: {exc}]")

        elapsed = time.monotonic() - start
        result = TaskResult(
            task=task,
            commands=executed_commands,
            outputs=outputs,
            success=True,
            elapsed=elapsed,
        )
        logger.info("Task complete in %.1fs.", elapsed)
        return result

    # ── Convenience task presets ──────────────────────────────────────────────

    async def system_info(self) -> TaskResult:
        """Collect basic system information from the simulated OS."""
        return await self.run_task(
            "Collect system information",
            commands=[
                "uname -a",
                "cat /etc/os-release",
                "df -h",
                "free -h",
                "nproc",
            ],
        )

    async def list_files(self, path: str = "/home") -> str:
        """List files at *path* and return the output."""
        return await self.run_and_read(f"ls -la {path}")

    async def write_file(self, path: str, content: str) -> None:
        """
        Write *content* to *path* inside the NeuralOS virtual machine.

        Uses base64 encoding to sidestep all shell-quoting issues.
        """
        import base64 as _b64
        encoded = _b64.b64encode(content.encode()).decode()
        cmd = f"echo {encoded} | base64 -d > {path}"
        await self.run_command(cmd)

    async def read_file(self, path: str) -> str:
        """Return the contents of *path* as an OCR-extracted string."""
        return await self.run_and_read(f"cat {path}")

    async def run_python_file(self, path: str, timeout: float = 60.0) -> str:
        """Run a Python script at *path* and return its output."""
        return await self.run_and_read(f"python3 {path}", timeout=timeout)

    async def download_file(self, url: str, dest: str = "/tmp/") -> str:
        """Download a file using ``wget`` or ``curl``."""
        return await self.run_and_read(f"wget -q -O {dest} {url}", timeout=120.0)

    # ── Continuous autonomous loop ────────────────────────────────────────────

    async def autonomous_loop(
        self,
        tasks: List[str],
        timeout_per_task: float = 120.0,
        save_results: bool = True,
    ) -> List[TaskResult]:
        """
        Run a sequence of tasks autonomously, one after the other.

        Parameters
        ----------
        tasks : list[str]
            Natural-language task descriptions.  Requires an LLM planner.
        timeout_per_task : float
            Per-task timeout in seconds.
        save_results : bool
            If True, append each result as JSON to ``/tmp/task_results.jsonl``
            inside the virtual machine.

        Returns
        -------
        list[TaskResult]
        """
        results: List[TaskResult] = []

        async with self.interactive_shell():
            for i, task in enumerate(tasks):
                logger.info("Task %d/%d: %s", i + 1, len(tasks), task)
                result = await self.run_task(
                    task,
                    timeout_per_command=timeout_per_task,
                    open_terminal=False,  # already inside interactive_shell
                )
                results.append(result)

                if save_results:
                    try:
                        import base64 as _b64
                        json_line = json.dumps(result.as_dict())
                        encoded = _b64.b64encode(json_line.encode()).decode()
                        await self.run_command(
                            f"echo {encoded} | base64 -d >> /tmp/task_results.jsonl",
                            timeout=5.0,
                        )
                    except Exception as exc:
                        logger.warning("Could not save result: %s", exc)

        return results
