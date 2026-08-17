# Policy Simplifier Agent

## Project
**Policy Simplifier Agent**
A lightweight, agentic AI project designed to rewrite complex corporate policies into simple, understandable language while strictly preserving semantic meaning, deadlines, exceptions, and rules.

## Problem
Standard Large Language Models acting as generic summarizers tend to lose critical policy nuances (like exceptions, deadlines, and strict conditions) when tasked with simplifying dense text. 

## Solution
This project implements an agentic architecture from scratch (no LangChain, CrewAI, AutoGen, etc.) using the `google-genai` SDK. The agent simplifies the text, validates the result against the original policy, and refines it iteratively if any constraints or meanings are lost.

## Architecture
```text
Perceive → Reason → Act → Reflect
                    ↓
                  Memory
                    ↓
              Next iteration
```
- **Perceive**: Extracts context, intent, and constraints from the input.
- **Reason**: Decides whether to simplify, validate, refine, or finish.
- **Act**: Executes the selected tool.
- **Reflect**: Evaluates the tool result, checks for issues, and determines if the agent is done.

## Why Agentic?
A simple `policy → LLM → simplified policy` flow cannot reliably verify whether important constraints were preserved. 
The agent instead follows: `simplify → validate → reflect → refine`, ensuring iterative self-correction based on a structured agent loop.

## Agentic Pattern
This project uses **ReAct** and **Reflexion**. See [PATTERNS.md](PATTERNS.md) for details.

## Tools
1. **simplify_policy**: Rewrites the text while maintaining all semantic rules.
2. **validate_policy**: Compares the new text to the original to detect missing constraints or changed deadlines.
3. **refine_policy**: Refines an existing draft based on feedback to fix issues.
4. **finish**: Terminates the loop when the policy meets all requirements.

## Memory
Implements semantic memory using FAISS (or simple list search fallback). Stores validation failures and reflections to prevent repeating the same mistakes in subsequent iterations. See [MEMORY.md](MEMORY.md) for details.

## Harness
Includes exponential backoff with jitter for network/rate limit issues, malformed JSON recovery, and guardrails like an infinite loop (stuck) detector. See [HARNESS.md](HARNESS.md) for details.

## Running
### Setup
1. Clone the repository
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and add your `GEMINI_API_KEY`

### Execution
Run the end-to-end demo:
```bash
python main.py
```
Or test a specific file:
```bash
python main.py --file examples/sample_policy.txt
```

## Configuration
Edit `config.yaml` to adjust model settings, iteration limits, retry delays, and logging paths.

## Limitations
- PDF parsing uses PyMuPDF, which is lightweight but might struggle with complex tables.
- Token tracking uses exact counts from the Gemini SDK when available, but falls back to estimation if missing.
- The evaluation of semantic preservation relies on the LLM itself acting as the validator (LLM-based validation).

## Future Improvements
- Implement programmatic/deterministic constraint checking (e.g. regex for dates and amounts).
- Add human-in-the-loop approval for high-risk policies.
- Introduce section-level traceability and citations.
- Production-grade vector DB integration.
