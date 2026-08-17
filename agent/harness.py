import time
import random
import logging
import json
from google.genai.errors import APIError

class LLMHarness:
    """
    Harness for executing LLM calls with retry logic, exponential backoff, and jitter.
    Also handles JSON parsing fallbacks.
    """
    def __init__(self, config: dict):
        self.max_attempts = config.get("retry", {}).get("max_attempts", 3)
        self.base_delay = config.get("retry", {}).get("base_delay", 1)
        self.max_delay = config.get("retry", {}).get("max_delay", 10)
        
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0

    def get_token_usage(self) -> dict:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens
        }

    def _track_usage(self, response):
        """Track token usage from response or approximate if missing."""
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            self.input_tokens += getattr(response.usage_metadata, "prompt_token_count", 0)
            self.output_tokens += getattr(response.usage_metadata, "candidates_token_count", 0)
            self.total_tokens += getattr(response.usage_metadata, "total_token_count", 0)
        elif hasattr(response, "text"):
            # Fallback estimation based on text length (approx 4 chars per token)
            estimated_out = len(response.text) // 4 if response.text else 0
            self.output_tokens += estimated_out
            self.total_tokens += estimated_out

    def execute_with_retry(self, func, *args, **kwargs):
        """Execute a function with exponential backoff and jitter."""
        attempt = 0
        while attempt < self.max_attempts:
            try:
                result = func(*args, **kwargs)
                self._track_usage(result)
                return result
            except Exception as e:
                # We catch broad Exception here to handle network, rate limits, timeouts, API issues
                attempt += 1
                if attempt >= self.max_attempts:
                    logging.error(f"Function {func.__name__} failed after {self.max_attempts} attempts. Error: {e}")
                    raise
                
                # Exponential backoff: base_delay * (2 ^ attempt) + random_jitter
                delay = min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))
                jitter = random.uniform(0, 0.5)
                total_delay = delay + jitter
                
                logging.warning(f"Error calling {func.__name__}: {e}. Retrying in {total_delay:.2f} seconds...")
                time.sleep(total_delay)

    def generate_json_with_retry(self, client, model_name: str, prompt: str, simplified_prompt_on_retry: bool = True) -> dict:
        """Helper to specifically generate and parse JSON, handling malformed output."""
        attempt = 0
        current_prompt = prompt
        
        while attempt < self.max_attempts:
            try:
                response = self.execute_with_retry(
                    client.models.generate_content,
                    model=model_name,
                    contents=current_prompt
                )
                
                # Fallback input token estimation if it wasn't tracked by execute_with_retry
                if not hasattr(response, "usage_metadata") or not response.usage_metadata:
                    estimated_in = len(current_prompt) // 4
                    self.input_tokens += estimated_in
                    self.total_tokens += estimated_in

                raw_text = response.text.strip()
                if raw_text.startswith("```json"):
                    raw_text = raw_text[7:]
                elif raw_text.startswith("```"):
                    raw_text = raw_text[3:]
                if raw_text.endswith("```"):
                    raw_text = raw_text[:-3]
                    
                return json.loads(raw_text.strip())
                
            except json.JSONDecodeError as e:
                attempt += 1
                logging.warning(f"Malformed JSON received. Attempt {attempt}/{self.max_attempts}. Error: {e}")
                
                if attempt >= self.max_attempts:
                    logging.error("Failed to get valid JSON from LLM.")
                    # Return a structured failure to avoid crashing the whole agent loop
                    return {
                        "error": "MALFORMED_JSON",
                        "raw_text": raw_text if 'raw_text' in locals() else ""
                    }
                
                if simplified_prompt_on_retry:
                    # Append a strong reminder to just output JSON
                    current_prompt += "\n\nCRITICAL: You MUST return ONLY valid JSON. Do not include markdown or explanations."
                    
            except Exception as e:
                # The execute_with_retry should already handle timeouts/rate limits
                # But if it exhausts retries and raises, we return graceful error here
                logging.error(f"LLM call failed completely: {e}")
                return {
                    "error": "LLM_FAILURE",
                    "message": str(e)
                }
