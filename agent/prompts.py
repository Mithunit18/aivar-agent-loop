import json

PERCEIVE_PROMPT = """
You are the PERCEIVE module of the Policy Simplifier Agent.
Your job is to analyze the input policy text (and any iteration context) and extract important details.
Keep perception lightweight. Identify intent, context, constraints, requirements, and signals.

Return a valid JSON object exactly matching this structure:
{{
    "intent": "What is the goal? (e.g. Simplify policy)",
    "context": "Brief context of the text.",
    "constraints": ["List of deadlines, dates, limits, amounts..."],
    "policy_requirements": ["List of obligations, permissions, exceptions..."],
    "signals": ["e.g. ambiguity flagged, legal implication detected..."],
    "iteration_context": "Has this been simplified before? Note previous issues if any."
}}

INPUT DATA:
{input_data}
"""

REASON_PROMPT = """
You are the REASON module of the Policy Simplifier Agent.
Based on the current observation and past memory, decide which tool to execute next.

Relevant memories from previous iterations:
{memory}

You MUST use previous validation/reflection feedback to guide your action and correct previous mistakes.

CRITICAL SEMANTIC RULE:
A policy simplification is NEVER complete until it has been explicitly validated against the original using the "validate_policy" tool, and no semantic issues remain.
If a simplification exists but has not yet been validated, you MUST choose "validate_policy" next.

Possible actions:
- "simplify_policy": Rewrite the complex policy into simpler language (Use this first if no simplified draft exists).
- "validate_policy": Compare the original policy against a newly simplified version to catch missing constraints.
- "refine_policy": Like simplify_policy, but specifically addressing validation failures.
- "finish": Use this ONLY if validation has explicitly passed with no remaining issues.

Return a valid JSON object exactly matching this structure:
{{
    "action": "one of the possible actions",
    "parameters": {{}},
    "reasoning_trace": "A short 1-sentence explanation.",
    "expected_output": "A short 1-sentence expectation.",
    "confidence": 0.95
}}

CRITICAL: DO NOT include the policy text or any long text in parameters. Keep reasoning_trace under 20 words.

OBSERVATION:
{observation}
"""

SIMPLIFY_PROMPT = """
You are an expert policy simplifier.
Your task is to rewrite the provided policy into clear, simple language while preserving ALL requirements, conditions, exceptions, dates, numbers, permissions, and prohibitions.

Return the simplified policy as plain text. Be as concise as possible while preserving semantic meaning. Do not output JSON. Do not include introductory text like "Here is the simplified policy".

POLICY TEXT:
{policy_text}

TARGET AUDIENCE:
{target_audience}
"""

VALIDATE_PROMPT = """
You are a meticulous compliance and policy validator.
Compare the ORIGINAL policy against the SIMPLIFIED policy.
Check for: missing requirements, changed numbers/dates/deadlines, missing exceptions, changed permissions/prohibitions, and semantic inconsistencies.

Return a valid JSON object exactly matching this structure:
{{
    "valid": true or false,
    "score": 0.0 to 1.0,
    "issues": ["short bullet points of semantic changes"],
    "missing_requirements": ["short bullet points of missed constraints"],
    "changed_constraints": ["short bullet points of altered constraints"],
    "recommendation": "1-sentence what to do next"
}}

CRITICAL: Keep bullet points extremely short and concise (under 15 words each).

ORIGINAL POLICY:
{original_policy}

SIMPLIFIED POLICY:
{simplified_policy}
"""

REFLECT_PROMPT = """
You are the REFLECT module of the Policy Simplifier Agent.
Your job is to evaluate the result of the last action.
Determine if the agent is done, or if it needs to continue refining the policy based on validation results or its own quality check.

CRITICAL DISTINCTION:
A "good simplification" is NOT the same as a "validated simplification".
If the last action was "simplify_policy" or "refine_policy", you MUST NOT set is_done to true. You must instruct the agent to validate the text next.
Evaluate: readability, preservation of numbers, dates/deadlines, conditions, exceptions, approval requirements, obligations, permissions, prohibitions, scope, and documentation requirements.

Return a valid JSON object exactly matching this structure:
{{
    "is_done": true or false,
    "quality_score": 0.0 to 1.0,
    "issues": ["Short list of unresolved issues. If validation hasn't happened, say 'Validation required'"],
    "next_instruction": "Short 1-sentence instruction for next iteration",
    "reason": "Short 1-sentence reason"
}}

CRITICAL: Keep issues and instructions extremely short to save tokens.

ACTION TAKEN:
{action}

TOOL RESULT:
{result}

OBSERVATION:
{observation}
"""
