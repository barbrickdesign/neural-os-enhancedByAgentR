"""
Example: Run an explicit list of shell commands inside the NeuralOS VM.

Usage
-----
    python examples/run_commands.py --commands "uname -a" "ls /tmp" "date"
    python examples/run_commands.py --script my_script.sh
    python examples/run_commands.py  # uses the built-in demo commands
"""

import argparse
import asyncio
import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents import TaskAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)

# Default demo commands if none are provided
DEMO_COMMANDS = [
    "uname -a",
    "cat /etc/os-release | head -5",
    "whoami",
    "pwd",
    "ls -la /home",
    "free -h",
    "df -h /",
    "date",
]


async def main(url: str, commands: list[str]) -> None:
    print("=" * 60)
    print("NeuralOS Command Runner")
    print("=" * 60)
    print(f"Commands to execute ({len(commands)}):")
    for cmd in commands:
        print(f"  $ {cmd}")
    print()

    async with TaskAgent(url=url) as agent:
        print(f"Connecting to {url} …")
        await agent.wait_until_active(timeout=300.0)
        print("Session active!\n")

        result = await agent.run_task(
            task="Run provided command sequence",
            commands=commands,
            timeout_per_command=60.0,
        )

    print("\n" + "=" * 60)
    print("Results")
    print("=" * 60)
    print(result)


def cli() -> None:
    parser = argparse.ArgumentParser(description="NeuralOS command runner")
    parser.add_argument(
        "--url",
        default="wss://neural-os.com/ws",
        help="WebSocket URL of the NeuralOS dispatcher",
    )
    parser.add_argument(
        "--commands",
        nargs="*",
        help="Shell commands to run (space-separated quoted strings)",
    )
    parser.add_argument(
        "--script",
        help="Path to a shell script file whose non-comment lines will be run",
    )
    args = parser.parse_args()

    commands: list[str] = []
    if args.script:
        with open(args.script) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    commands.append(line)
    elif args.commands:
        commands = args.commands
    else:
        commands = DEMO_COMMANDS

    asyncio.run(main(args.url, commands))


if __name__ == "__main__":
    cli()
