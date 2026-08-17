import os
import argparse
import yaml
from dotenv import load_dotenv
from google import genai

from agent.loop import run_agent
from agent.memory_manager import MemoryManager
from agent.harness import LLMHarness
from agent.logger import AgentLogger

def load_document(filepath: str) -> str:
    if filepath.endswith('.pdf'):
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(filepath)
            text = ""
            for page in doc:
                text += page.get_text()
            return text
        except ImportError:
            print("PyMuPDF not installed. Cannot read PDF. Please install it.")
            exit(1)
    else:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()

def main():
    parser = argparse.ArgumentParser(description="Policy Simplifier Agent")
    parser.add_argument('--file', type=str, default='examples/sample_policy.txt', help='Path to policy document')
    args = parser.parse_args()

    load_dotenv()
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY environment variable not set. Check .env file.")
        exit(1)

    print("==================================================")
    print("POLICY SIMPLIFIER AGENT")
    print("==================================================")

    # Load Config
    try:
        with open("config.yaml", "r") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        config = {"agent": {"max_iterations": 5}, "model": {"name": "gemini-3.5-flash"}}

    # Initialize Logger
    logger = AgentLogger(log_file=config.get("logging", {}).get("file", "logs/agent.jsonl"))

    # Initialize Gemini client
    client = genai.Client(api_key=api_key)
    model_name = config.get("model", {}).get("name", "gemini-3.5-flash")
    max_iterations = config.get("agent", {}).get("max_iterations", 10)
    
    # Initialize Harness
    harness = LLMHarness(config)
    
    # Initialize Memory
    embedding_model = config.get("memory", {}).get("embedding_model", "gemini-embedding-001")
    persist = config.get("memory", {}).get("persist", False)
    persist_dir = config.get("memory", {}).get("directory", "memory_store") if persist else None
    
    memory_manager = MemoryManager(client, embedding_model=embedding_model, persist_dir=persist_dir)
    
    policy_text = load_document(args.file)
    logger.info(f"\nLoaded policy from {args.file} ({len(policy_text)} characters)")

    result = run_agent(
        client, model_name, policy_text, 
        max_iterations=max_iterations, 
        memory_manager=memory_manager,
        harness=harness,
        logger=logger
    )
    
    if result.get("status") == "COMPLETE":
        print("\n=== FINAL SIMPLIFIED POLICY ===")
        print(result.get("final_policy"))
    else:
        print("\n=== BEST PARTIAL SIMPLIFIED POLICY ===")
        print(result.get("final_policy"))

if __name__ == "__main__":
    main()
