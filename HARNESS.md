# Harness Engineering

The agentic loop is wrapped in a robust harness designed to prevent the entire application from crashing due to transient errors, API limits, or unpredictable LLM outputs.

| Failure | Handling | Engineering Reasoning |
| :--- | :--- | :--- |
| **Rate limit** | Exponential backoff + jitter | APIs often implement strict rate limits. Exponential backoff prevents overwhelming the server, while random jitter prevents thundering herd problems if multiple agents are running. |
| **Timeout** | Retry | Network timeouts are transient. A simple retry mechanism via the harness usually resolves them. |
| **Malformed JSON** | Simplified retry prompt | The harness catches `JSONDecodeError`, retries the prompt, and appends a strict reminder to output *only* valid JSON. If it fails repeatedly, it returns a structured fallback error rather than crashing. |
| **Tool failure** | Graceful error result | Tools catch internal exceptions and return `{"success": False, "error": "..."}`. The agent observes this in the `Reflect` step and can adapt its plan. |
| **Memory failure** | Continue without memory | If FAISS is not installed or embedding fails, the memory manager logs a warning but falls back to returning the most recent text memories, allowing the loop to proceed. |
| **Max iterations** | `PARTIAL` result | Prevents infinite spending. If `max_iterations` is reached without a `finish` state, the agent gracefully returns the best partial result it achieved. |
| **Repeated reflection (Stuck)** | `STUCK` termination | If the agent generates the exact same reflection issues twice consecutively, a guardrail detects the loop via hashing and terminates early to save tokens. |
| **Token budget** | Warning / termination | Tracked abstractly via iteration limits (and logging) to ensure the agent doesn't blow past operational budgets on a single document. |
