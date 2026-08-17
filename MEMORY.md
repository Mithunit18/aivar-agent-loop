# Memory Architecture

## Overview
The Policy Simplifier Agent uses a lightweight vector store (FAISS) coupled with the Gemini embedding model to store and recall important contextual information across iterations.

## What is stored
At the end of every agent iteration, the `reflect` module generates a summary of the action taken, the quality score, and any unresolved issues (e.g., validation failures). This reflection object is stored in memory.
Examples of stored data:
- "Validation failed because the 30-day deadline was removed."
- "Exceptions regarding international travel were not preserved."

## Why it is stored
In a purely stateless loop, the agent might repeatedly make the same mistake (e.g., repeatedly generating a summary that drops a specific clause). By storing reflections, the agent can "remember" past failures and explicitly adjust its instructions in subsequent reasoning steps.

## How recall works
At the beginning of every `reason()` step, the agent takes the current `observation` (which describes the current state of the text and the intent) and queries the memory manager. The memory manager embeds the observation and performs a similarity search against past stored reflections, returning the top K most relevant historical insights.

## When save happens
The `save()` operation occurs precisely at the end of the `reflect` step, ensuring that the final judgment of the iteration is permanently recorded before the next iteration begins.

## Example
**Iteration N:**
1. Agent simplifies the policy.
2. `validate_policy` tool detects that the "Section 4 exception" is missing.
3. `reflect` generates an issue: "Section 4 exception must be preserved."
4. Memory Manager `save()` stores this reflection.

**Iteration N+1:**
1. The new observation triggers Memory Manager `recall()`.
2. The memory returns the previous issue: "Section 4 exception must be preserved."
3. The `reason` module reads this and explicitly decides to run `refine_policy`, passing specific instructions to ensure Section 4 is not dropped again.
