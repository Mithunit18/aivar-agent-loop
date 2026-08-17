# Solution PDF Outline

*Note: Per the hiring challenge instructions, this document only outlines the structure of the final PDF. The actual narrative must be written by the candidate to reflect their own thinking and experience.*

## 1. Introduction
- Brief overview of the Policy Simplifier Agent.
- Summary of the problem: LLMs losing constraints when simplifying.
- Goal: Demonstrate a from-scratch agentic architecture to solve this.

## 2. Architecture & Design Decisions
- Explanation of the core modules: Perceive, Reason, Act, Reflect.
- Diagram of the loop.
- **Pattern Selection:**
  - Why ReAct (Tool use).
  - Why Reflexion (Iterative improvement).
  - Why Tree of Thoughts / LATS were excluded (Over-engineering for this specific use case).

## 3. Tool Implementation
- Description of `simplify_policy`.
- Description of `validate_policy`.
- How JSON schemas enforce tool boundaries.

## 4. Memory Integration
- How the agent retains context across iterations.
- The use of FAISS (or fallback list).
- Example of Memory N -> Memory N+1.

## 5. Harness & Guardrails
- Handling LLM unpredictability.
- Retry logic, exponential backoff, jitter.
- Infinite loop (Stuck) detection.
- Handling malformed JSON.

## 6. Demo & Results
- Trace output analysis of the sample policy run.
- Observations on how the agent successfully iteratively preserved deadlines and exceptions.

## 7. Future Work
- What would be added for a production-ready v2.0 (e.g., human-in-the-loop, deterministic regex checkers, better PDF chunking).
