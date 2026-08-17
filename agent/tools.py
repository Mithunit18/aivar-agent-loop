import json
from typing import Any
from agent.prompts import SIMPLIFY_PROMPT, VALIDATE_PROMPT

SIMPLIFY_POLICY_TOOL = {
    "name": "simplify_policy",
    "description": "Rewrite a policy section into clear, simple language while preserving all requirements, conditions, exceptions, dates, numbers, permissions and prohibitions.",
    "input_schema": {
        "type": "object",
        "properties": {
            "policy_text": {
                "type": "string",
                "description": "Policy text that needs simplification."
            },
            "target_audience": {
                "type": "string",
                "description": "Audience for the simplified policy."
            }
        },
        "required": ["policy_text"]
    }
}

VALIDATE_POLICY_TOOL = {
    "name": "validate_policy",
    "description": "Compare the original policy against the simplified policy to check for missing requirements, changed numbers, missed exceptions, or semantic inconsistencies.",
    "input_schema": {
        "type": "object",
        "properties": {
            "original_policy": {
                "type": "string",
                "description": "The original complex policy text."
            },
            "simplified_policy": {
                "type": "string",
                "description": "The newly simplified policy text."
            }
        },
        "required": ["original_policy", "simplified_policy"]
    }
}

def simplify_policy_handler(client, model_name: str, parameters: dict[str, Any], harness=None) -> dict[str, Any]:
    """Handler for simplify_policy tool."""
    policy_text = parameters.get("policy_text", "")
    target_audience = parameters.get("target_audience", "general employees")
    
    prompt = SIMPLIFY_PROMPT.format(
        policy_text=policy_text,
        target_audience=target_audience
    )
    
    if harness:
        response = harness.execute_with_retry(
            client.models.generate_content,
            model=model_name,
            contents=prompt
        )
    else:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt
        )
    
    return {
        "success": True,
        "tool": "simplify_policy",
        "output": response.text,
        "metadata": {}
    }

def validate_policy_handler(client, model_name: str, parameters: dict[str, Any], harness=None) -> dict[str, Any]:
    """Handler for validate_policy tool."""
    original_policy = parameters.get("original_policy", "")
    simplified_policy = parameters.get("simplified_policy", "")
    
    prompt = VALIDATE_PROMPT.format(
        original_policy=original_policy,
        simplified_policy=simplified_policy
    )
    
    if harness:
        output_json = harness.generate_json_with_retry(
            client, model_name, prompt, simplified_prompt_on_retry=True
        )
        if "error" in output_json:
            # Fallback structure
            output_json = {
                "valid": False,
                "score": 0.0,
                "issues": [f"Validation failed: {output_json.get('error')}"],
                "missing_requirements": [],
                "changed_constraints": [],
                "recommendation": "Retry validation or proceed with caution"
            }
    else:
        # Fallback to direct client call if no harness (for simple testing)
        response = client.models.generate_content(model=model_name, contents=prompt)
        raw_text = response.text.strip()
        if raw_text.startswith("```json"):
            raw_text = raw_text[7:]
        if raw_text.endswith("```"):
            raw_text = raw_text[:-3]
        try:
            output_json = json.loads(raw_text)
        except json.JSONDecodeError:
            output_json = {
                "valid": False,
                "score": 0.0,
                "issues": ["Failed to parse validation output"],
                "missing_requirements": [],
                "changed_constraints": [],
                "recommendation": "Retry validation"
            }
    
    return {
        "success": True,
        "tool": "validate_policy",
        "output": output_json,
        "metadata": {}
    }

TOOLS_REGISTRY = {
    "simplify_policy": {
        "definition": SIMPLIFY_POLICY_TOOL,
        "handler": simplify_policy_handler
    },
    "validate_policy": {
        "definition": VALIDATE_POLICY_TOOL,
        "handler": validate_policy_handler
    },
    "refine_policy": {
        "definition": SIMPLIFY_POLICY_TOOL,  # Same schema as simplify
        "handler": simplify_policy_handler   # Same handler, just different intent from the reasoning step
    },
    "finish": {
        "definition": {
             "name": "finish",
             "description": "Finish the task.",
             "input_schema": {"type": "object", "properties": {}, "required": []}
        },
        "handler": lambda client, model, params, harness=None: {"success": True, "tool": "finish", "output": "Task complete.", "metadata": {}}
    }
}
