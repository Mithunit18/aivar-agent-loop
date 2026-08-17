# Agentic Patterns

1. **ReAct**: An agentic pattern where the model alternates between reasoning about what to do and taking an action. This allows the model to form a plan, execute a tool, and observe the result before planning the next step.
2. **Reflexion**: A pattern where the agent evaluates its own past actions and outcomes, generating verbal feedback or "reflections" to improve its strategy in subsequent iterations.
3. **Chain-of-Thought (CoT)**: A prompting technique where the model is encouraged to explicitly generate intermediate reasoning steps before arriving at a final answer, helping it solve complex logic problems.
4. **Tree of Thoughts (ToT)**: An advanced reasoning framework where the agent explores multiple reasoning paths simultaneously (as branches), evaluating and pruning them to find the optimal solution path.
5. **Language Agent Tree Search (LATS)**: Combines Tree of Thoughts reasoning with Monte Carlo Tree Search, allowing the agent to simulate outcomes, estimate values, and backtrack across a search space to find the optimal sequence of actions.

### Selected Patterns

This project intentionally uses **ReAct** and **Reflexion**.
- **Why ReAct**: Policy simplification requires using discrete tools (like `simplify_policy` and `validate_policy`). ReAct provides a clean separation where the agent can decide which tool is appropriate based on the current state.
- **Why Reflexion**: After validation, the agent must evaluate if the simplified policy lost critical meaning. Reflexion allows the agent to analyze the validator's feedback and explicitly decide what to fix in the next iteration.

### Excluded Patterns
- **Tree of Thoughts & LATS**: These were intentionally NOT selected. Policy simplification, while nuanced, is typically a linear iterative refinement process (draft → check → revise). Exploring branching multi-path searches would introduce unnecessary complexity, token overhead, and latency without providing significant benefits for this specific use case. 
- **Chain-of-Thought**: Private chain-of-thought is excluded; instead, we use concise reasoning traces explicitly requested in the ReAct prompt structure to maintain transparency without exposing raw, hidden model thoughts.
