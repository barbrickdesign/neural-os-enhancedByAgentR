"""
Example: Print system information from the NeuralOS virtual machine.

Usage
-----
    python examples/system_info.py [--url wss://neural-os.com/ws]
"""

import argparse
import asyncio
import logging
import sys
import os

# Ensure the repo root is on the path when running as a script
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents import TaskAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)


async def main(url: str) -> None:
    print("=" * 60)
    print("NeuralOS System Information Agent")
    print("=" * 60)

    async with TaskAgent(url=url) as agent:
        print(f"\nConnecting to {url} …")
        print("Waiting for GPU worker (may take a moment if queue is busy) …\n")
        await agent.wait_until_active(timeout=300.0)

        print("Session active!  Opening terminal …\n")
        opened = await agent.open_terminal()
        if not opened:
            print("ERROR: Could not open terminal.")
            return

        result = await agent.system_info()
        print("\n" + str(result))


def cli() -> None:
    parser = argparse.ArgumentParser(description="NeuralOS system-info agent")
    parser.add_argument(
        "--url",
        default="wss://neural-os.com/ws",
        help="WebSocket URL of the NeuralOS dispatcher",
    )
    args = parser.parse_args()
    asyncio.run(main(args.url))


if __name__ == "__main__":
    cli()
