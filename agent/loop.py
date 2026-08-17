import json
from typing import Any
import logging
import time

from agent.prompts import PERCEIVE_PROMPT, REASON_PROMPT, REFLECT_PROMPT
from agent.tools import TOOLS_REGISTRY

# Temporary dummy memory until Phase 2
class DummyMemory:
    def recall(self, query: str):
        return []
    def save(self, data: dict):
        pass

def _parse_json_response(raw_text: str) -> dict:
    raw_text = raw_text.strip()
    if raw_text.startswith("```json"):
        raw_text = raw_text[7:]
    elif raw_text.startswith("```"):
        raw_text = raw_text[3:]
    if raw_text.endswith("```"):
        raw_text = raw_text[:-3]
    try:
        return json.loads(raw_text.strip())
    except json.JSONDecodeError:
        logging.error(f"Failed to parse JSON: {raw_text}")
        return {}

def perceive(client, model_name: str, input_data: str, harness=None) -> dict:
    prompt = PERCEIVE_PROMPT.format(input_data=input_data)
    if harness:
        return harness.generate_json_with_retry(client, model_name, prompt)
    response = client.models.generate_content(model=model_name, contents=prompt)
    return _parse_json_response(response.text)

def reason(client, model_name: str, observation: dict, memory: list, harness=None) -> dict:
    prompt = REASON_PROMPT.format(
        observation=json.dumps(observation, indent=2),
        memory=json.dumps(memory, indent=2)
    )
    if harness:
        return harness.generate_json_with_retry(client, model_name, prompt)
    response = client.models.generate_content(model=model_name, contents=prompt)
    return _parse_json_response(response.text)

def act(client, model_name: str, plan: dict, harness=None) -> dict:
    action = plan.get("action")
    parameters = plan.get("parameters", {})
    
    if not action or action not in TOOLS_REGISTRY:
        return {
            "success": False,
            "error": f"Unknown tool or missing action: {action}"
        }
        
    tool_entry = TOOLS_REGISTRY[action]
    handler = tool_entry["handler"]
    
    try:
        result = handler(client, model_name, parameters, harness=harness)
        return result
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

def reflect(client, model_name: str, result: dict, observation: dict, plan: dict, harness=None) -> dict:
    prompt = REFLECT_PROMPT.format(
        action=json.dumps(plan, indent=2),
        result=json.dumps(result, indent=2),
        observation=json.dumps(observation, indent=2)
    )
    if harness:
        return harness.generate_json_with_retry(client, model_name, prompt)
    response = client.models.generate_content(model=model_name, contents=prompt)
    return _parse_json_response(response.text)

def run_agent(client, model_name: str, input_data: str, max_iterations: int = 10, token_budget: int = 20000, memory_manager=None, harness=None, logger=None) -> dict:
    if memory_manager is None:
        memory_manager = DummyMemory()
        
    # The agent maintains the current working state of the text
    current_input = input_data
    best_partial_result = None
    
    # We might want to retain the original text for validation steps
    original_text = input_data
    
    # Infinite loop detection state
    previous_reflection_hash = None
    reflection = None
    
    for iteration in range(1, max_iterations + 1):
        if logger:
            logger.info(f"\nIteration {iteration}\n-----------")
        else:
            print(f"\nIteration {iteration}\n-----------")
        
        # Token Budget Check
        if harness and harness.total_tokens >= token_budget:
            if logger:
                logger.warning(f"\n[GUARDRAIL] Token budget exceeded ({harness.total_tokens} >= {token_budget}). Terminating.")
            return {
                "status": "PARTIAL",
                "final_policy": best_partial_result if best_partial_result else current_input,
                "iterations": iteration,
                "reason": "TOKEN_BUDGET"
            }

        # 1. PERCEIVE
        t0 = time.perf_counter()
        # To save tokens, only perceive the full text on the first run, otherwise perceive the feedback
        if not best_partial_result:
            perceive_input = current_input
            observation = perceive(client, model_name, perceive_input, harness=harness)
            base_observation = observation.copy()
        else:
            perceive_input = f"FEEDBACK TO ADDRESS:\n{reflection.get('next_instruction', '')}"
            observation = base_observation.copy()
            observation["iteration_context"] = perceive_input
            observation["draft_exists"] = True
            
        t1 = time.perf_counter()
        perceive_latency = int((t1 - t0) * 1000)

        # Store metadata about original text, but NOT the text itself to save tokens
        observation["original_policy_length"] = len(original_text)
        if reflection:
            observation["validation_status"] = reflection.get("issues", [])
            observation["previous_feedback"] = reflection.get("next_instruction", "")
        
        if logger:
            logger.log_step(iteration, "PERCEIVE", f"Input: {perceive_input[:50]}...", json.dumps(observation), latency_ms=perceive_latency, tokens=harness.get_token_usage() if harness else None)
            logger.info(f"[PERCEIVE]\nIntent: {observation.get('intent', 'N/A')}\nConstraints detected: {len(observation.get('constraints', []))}")
        else:
            print("[PERCEIVE]")
            print(f"Intent: {observation.get('intent', 'N/A')}")
            print(f"Constraints detected: {len(observation.get('constraints', []))}")
        
        # 2. REASON
        # Fetch relevant memory (we use a summary of observation to query)
        memory_context = memory_manager.recall(json.dumps(observation))
        
        t0 = time.perf_counter()
        plan = reason(client, model_name, observation, memory_context, harness=harness)
        t1 = time.perf_counter()
        reason_latency = int((t1 - t0) * 1000)
        
        if logger:
            logger.log_step(iteration, "REASON", f"Obs: {observation.get('intent')}", json.dumps(plan), latency_ms=reason_latency, tokens=harness.get_token_usage() if harness else None, memory_count=len(memory_context))
            logger.info(f"\n[REASON]\nSelected action: {plan.get('action')}\nReasoning: {plan.get('reasoning_trace')}")
        else:
            print("\n[REASON]")
            print(f"Selected action: {plan.get('action')}")
            print(f"Reasoning: {plan.get('reasoning_trace')}")
        
        # We need to make sure parameters have what they need if the LLM forgot or wasn't supposed to output it
        if plan.get("action") in ["simplify_policy", "refine_policy"]:
            plan.setdefault("parameters", {})
            # Refine needs the working draft, simplify uses original text
            if plan.get("action") == "refine_policy" and best_partial_result:
                plan["parameters"]["policy_text"] = best_partial_result
            else:
                plan["parameters"]["policy_text"] = original_text
                
        if plan.get("action") == "validate_policy":
            plan.setdefault("parameters", {})
            plan["parameters"]["original_policy"] = original_text
            # If simplified_policy is missing, we use the best partial result we have
            if "simplified_policy" not in plan["parameters"] and best_partial_result:
                plan["parameters"]["simplified_policy"] = best_partial_result
                
        # 3. ACT
        t0 = time.perf_counter()
        result = act(client, model_name, plan, harness=harness)
        t1 = time.perf_counter()
        act_latency = int((t1 - t0) * 1000)
        
        if logger:
            logger.log_step(iteration, "ACT", json.dumps(plan), json.dumps(result)[:500], latency_ms=act_latency, tokens=harness.get_token_usage() if harness else None)
            logger.info(f"\n[ACT]\nTool executed: {result.get('tool')}")
        else:
            print("\n[ACT]")
            print(f"Tool executed: {result.get('tool')}")
        
        if result.get("success") and result.get("tool") in ["simplify_policy", "refine_policy"]:
            best_partial_result = result.get("output")
            
        # 4. REFLECT
        t0 = time.perf_counter()
        # Pass a compact version of the result to REFLECT to save tokens
        compact_result = result.copy()
        if "output" in compact_result and isinstance(compact_result["output"], str) and len(compact_result["output"]) > 500:
            compact_result["output"] = f"[Text updated, length: {len(compact_result['output'])}]. Check validation for details."
            
        compact_plan = plan.copy()
        if "parameters" in compact_plan:
            compact_plan["parameters"] = {k: f"[Data injected, length: {len(v)}]" if isinstance(v, str) and len(v) > 500 else v for k, v in compact_plan["parameters"].items()}
            
        reflection = reflect(client, model_name, compact_result, observation, compact_plan, harness=harness)
        t1 = time.perf_counter()
        reflect_latency = int((t1 - t0) * 1000)
        
        if logger:
            logger.log_step(iteration, "REFLECT", "Result of act", json.dumps(reflection), latency_ms=reflect_latency, tokens=harness.get_token_usage() if harness else None)
            logger.info(f"\n[REFLECT]\nQuality: {reflection.get('quality_score', 0)}\nStatus: {'DONE' if reflection.get('is_done') else 'CONTINUE'}")
            if reflection.get("issues"):
                logger.info(f"Issues: {reflection.get('issues')}")
        else:
            print("\n[REFLECT]")
            print(f"Quality: {reflection.get('quality_score', 0)}")
            print(f"Status: {'DONE' if reflection.get('is_done') else 'CONTINUE'}")
            if reflection.get("issues"):
                print(f"Issues: {reflection.get('issues')}")
                
        # 5. MEMORY SAVE (Guaranteed to happen before STUCK termination)
        memory_entry = {
            "iteration": iteration,
            "action": plan.get("action"),
            "quality": reflection.get("quality_score"),
            "issues": reflection.get("issues"),
            "next_instruction": reflection.get("next_instruction"),
            "is_done": reflection.get("is_done")
        }
        memory_manager.save(memory_entry)
        
        # STUCK DETECTION
        current_reflection_hash = hash(json.dumps(reflection.get("issues", [])) + reflection.get("next_instruction", ""))
        if previous_reflection_hash == current_reflection_hash and not reflection.get("is_done"):
            if logger:
                logger.warning("\n[GUARDRAIL] STUCK detected: identical reflection issues in consecutive iterations. Terminating.")
            else:
                print("\n[GUARDRAIL] STUCK detected: identical reflection issues in consecutive iterations. Terminating.")
            return {
                "status": "PARTIAL",
                "final_policy": best_partial_result if best_partial_result else current_input,
                "iterations": iteration,
                "reason": "STUCK"
            }
        previous_reflection_hash = current_reflection_hash
        
        if reflection.get("is_done") or plan.get("action") == "finish":
            if logger:
                logger.info("\nFINAL STATUS: COMPLETE")
            else:
                print("\nFINAL STATUS: COMPLETE")
            return {
                "status": "COMPLETE",
                "final_policy": best_partial_result if best_partial_result else current_input,
                "iterations": iteration
            }
            
        # Prepare next input based on reflection
        # We don't need to feed the whole text back as current_input, we retain it in best_partial_result.
        current_input = f"FEEDBACK TO ADDRESS:\n{reflection.get('next_instruction', '')}"

    if logger:
        logger.warning("\nFINAL STATUS: PARTIAL (Max iterations reached)")
    else:
        print("\nFINAL STATUS: PARTIAL (Max iterations reached)")
    return {
        "status": "PARTIAL",
        "final_policy": best_partial_result if best_partial_result else current_input,
        "iterations": max_iterations
    }
