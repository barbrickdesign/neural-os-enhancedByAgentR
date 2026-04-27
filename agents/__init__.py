"""
NeuralOS Autonomous Agent Framework
====================================
Allows autonomous agents to connect to the NeuralOS simulation at
https://neural-os.com and use it as a virtual machine for computing tasks.

The framework exposes:
  - NeuralOSClient      : Low-level WebSocket client
  - BaseAgent           : Mouse + keyboard action primitives
  - TerminalAgent       : Opens a terminal and runs CLI commands
  - TaskAgent           : High-level autonomous task executor
"""

from .client import NeuralOSClient
from .base_agent import BaseAgent
from .terminal_agent import TerminalAgent
from .task_agent import TaskAgent

__all__ = [
    "NeuralOSClient",
    "BaseAgent",
    "TerminalAgent",
    "TaskAgent",
]
