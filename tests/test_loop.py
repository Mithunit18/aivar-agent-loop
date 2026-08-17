import pytest
from unittest.mock import MagicMock
from agent.loop import _parse_json_response

def test_parse_json_response_clean():
    raw = '{"intent": "test"}'
    res = _parse_json_response(raw)
    assert res["intent"] == "test"

def test_parse_json_response_markdown():
    raw = "```json\n{\"intent\": \"test\"}\n```"
    res = _parse_json_response(raw)
    assert res["intent"] == "test"

def test_parse_json_response_invalid():
    raw = "This is not JSON"
    res = _parse_json_response(raw)
    assert res == {}

def test_loop_token_budget():
    from agent.loop import run_agent
    
    mock_client = MagicMock()
    mock_harness = MagicMock()
    # Simulate a harness that has already exhausted the budget
    mock_harness.total_tokens = 25000
    
    result = run_agent(mock_client, "model", "test", max_iterations=2, token_budget=20000, harness=mock_harness)
    
    assert result["status"] == "PARTIAL"
    assert result["reason"] == "TOKEN_BUDGET"
    assert result["iterations"] == 1
