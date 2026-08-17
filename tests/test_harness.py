import pytest
from unittest.mock import MagicMock
from agent.harness import LLMHarness
import json

def test_harness_retry_success_after_failure():
    harness = LLMHarness({"retry": {"max_attempts": 3, "base_delay": 0.01}})
    mock_func = MagicMock(side_effect=[Exception("fail"), Exception("fail"), "success"])
    mock_func.__name__ = "mock_func"
    
    result = harness.execute_with_retry(mock_func)
    
    assert result == "success"
    assert mock_func.call_count == 3

def test_harness_retry_failure():
    harness = LLMHarness({"retry": {"max_attempts": 2, "base_delay": 0.01}})
    mock_func = MagicMock(side_effect=Exception("fail"))
    mock_func.__name__ = "mock_func"
    
    with pytest.raises(Exception):
        harness.execute_with_retry(mock_func)
        
    assert mock_func.call_count == 2

def test_generate_json_with_retry_malformed():
    harness = LLMHarness({"retry": {"max_attempts": 2, "base_delay": 0.01}})
    mock_client = MagicMock()
    
    mock_response = MagicMock()
    mock_response.text = "Not JSON at all"
    mock_client.models.generate_content.return_value = mock_response
    
    result = harness.generate_json_with_retry(mock_client, "model", "prompt")
    
    assert result["error"] == "MALFORMED_JSON"
    assert mock_client.models.generate_content.call_count == 2

def test_harness_token_tracking():
    harness = LLMHarness({})
    
    mock_response = MagicMock()
    mock_response.usage_metadata.prompt_token_count = 10
    mock_response.usage_metadata.candidates_token_count = 20
    mock_response.usage_metadata.total_token_count = 30
    
    mock_func = MagicMock(return_value=mock_response)
    mock_func.__name__ = "mock_func"
    
    harness.execute_with_retry(mock_func)
    
    usage = harness.get_token_usage()
    assert usage["input_tokens"] == 10
    assert usage["output_tokens"] == 20
    assert usage["total_tokens"] == 30
