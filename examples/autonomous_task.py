"""
Example: Autonomous LLM-driven task execution inside the NeuralOS VM.

Requires an OpenAI API key (set OPENAI_API_KEY environment variable or
pass --api-key).

Usage
-----
    export OPENAI_API_KEY=sk-...
    python examples/autonomous_task.py "Find the 5 largest files in /usr/bin"
    python examples/autonomous_task.py --tasks tasks.txt   # one task per line
"""

import argparse
import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents import TaskAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)

DEMO_TASKS = [
    "Show the current date and time",
    "List all running processes sorted by CPU usage (top 10)",
    "Check how much free disk space is available",
    "Find all Python files in /usr/lib/python3 (show first 10)",
]


async def main(url: str, api_key: str, tasks: list[str]) -> None:
    print("=" * 60)
    print("NeuralOS Autonomous Agent")
    print("=" * 60)
    print(f"Tasks ({len(tasks)}):")
    for i, t in enumerate(tasks, 1):
        print(f"  {i}. {t}")
    print()

    async with TaskAgent(url=url, openai_api_key=api_key) as agent:
        print(f"Connecting to {url} …")
        await agent.wait_until_active(timeout=300.0)
        print("Session active!\n")

        results = await agent.autonomous_loop(
            tasks=tasks,
            timeout_per_task=90.0,
            save_results=True,
        )

    print("\n" + "=" * 60)
    print("All tasks complete")
    print("=" * 60)
    for result in results:
        print()
        print(result)
        print("-" * 40)


def cli() -> None:
    parser = argparse.ArgumentParser(description="NeuralOS autonomous task agent")
    parser.add_argument(
        "task",
        nargs="?",
        help="Single task description",
    )
    parser.add_argument(
        "--url",
        default="wss://neural-os.com/ws",
        help="WebSocket URL of the NeuralOS dispatcher",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", ""),
        help="OpenAI API key (defaults to OPENAI_API_KEY env var)",
    )
    parser.add_argument(
        "--tasks",
        help="Path to a text file with one task per line",
    )
    args = parser.parse_args()

    if not args.api_key and not args.tasks:
        # No scripted tasks file and no API key: LLM planning required for demo tasks
        print("ERROR: An OpenAI API key is required for LLM-driven demo tasks.")
        print("       Set OPENAI_API_KEY, pass --api-key, or supply --tasks <file>.")
        sys.exit(1)

    tasks: list[str] = []
    if args.tasks:
        with open(args.tasks) as f:
            tasks = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    elif args.task:
        tasks = [args.task]
    else:
        tasks = DEMO_TASKS

    asyncio.run(main(args.url, args.api_key, tasks))


if __name__ == "__main__":
    cli()
