import pytest
from unittest.mock import MagicMock
from agent.tools import simplify_policy_handler, validate_policy_handler

def test_simplify_policy_handler_with_harness():
    mock_client = MagicMock()
    mock_harness = MagicMock()
    
    mock_response = MagicMock()
    mock_response.text = "Simplified text."
    mock_harness.execute_with_retry.return_value = mock_response
    
    result = simplify_policy_handler(mock_client, "test-model", {"policy_text": "Complex text."}, harness=mock_harness)
    
    assert result["success"] is True
    assert result["output"] == "Simplified text."
    assert result["tool"] == "simplify_policy"

def test_validate_policy_handler_with_harness():
    mock_client = MagicMock()
    mock_harness = MagicMock()
    
    mock_harness.generate_json_with_retry.return_value = {
        "valid": True,
        "score": 0.9,
        "issues": []
    }
    
    result = validate_policy_handler(mock_client, "test-model", {"original_policy": "O", "simplified_policy": "S"}, harness=mock_harness)
    
    assert result["success"] is True
    assert result["output"]["valid"] is True
    assert result["output"]["score"] == 0.9

def test_validate_policy_handler_malformed_json():
    mock_client = MagicMock()
    mock_harness = MagicMock()
    
    mock_harness.generate_json_with_retry.return_value = {
        "error": "MALFORMED_JSON"
    }
    
    result = validate_policy_handler(mock_client, "test-model", {"original_policy": "O", "simplified_policy": "S"}, harness=mock_harness)
    
    assert result["success"] is True
    assert result["output"]["valid"] is False
    assert "Validation failed" in result["output"]["issues"][0]
