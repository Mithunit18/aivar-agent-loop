import json
import logging
import os
from datetime import datetime

class AgentLogger:
    def __init__(self, log_file: str = "logs/agent.jsonl"):
        self.log_file = log_file
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        
        # Standard logger for console/info
        self.console_logger = logging.getLogger("AgentConsole")
        self.console_logger.setLevel(logging.INFO)
        if not self.console_logger.handlers:
            ch = logging.StreamHandler()
            ch.setFormatter(logging.Formatter('%(levelname)s - %(message)s'))
            self.console_logger.addHandler(ch)

    def log_step(self, iteration: int, step: str, input_summary: str, output_summary: str, latency_ms: int = 0, error: str = None, tokens: dict = None, memory_count: int = 0):
        """Log a single step in the agentic loop to JSONL."""
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "iteration": iteration,
            "step": step,
            "input_summary": input_summary[:200] + ("..." if len(input_summary) > 200 else ""),
            "output_summary": output_summary[:200] + ("..." if len(output_summary) > 200 else ""),
            "latency_ms": latency_ms,
            "memory_retrieved": memory_count,
            "token_usage": tokens if tokens else {},
            "error": error
        }
        
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def info(self, message: str):
        """Log general info."""
        self.console_logger.info(message)
        
    def warning(self, message: str):
        """Log warning."""
        self.console_logger.warning(message)
        
    def error(self, message: str):
        """Log error."""
        self.console_logger.error(message)
