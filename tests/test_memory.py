import pytest
from unittest.mock import MagicMock
from agent.memory_manager import MemoryManager

def test_memory_fallback_without_faiss():
    # If FAISS is not used or fails, it falls back to list memory
    mock_client = MagicMock()
    manager = MemoryManager(mock_client)
    manager.enabled = False # Force disabled
    
    manager.save({"info": "test1"})
    manager.save({"info": "test2"})
    
    results = manager.recall("query", top_k=1)
    
    # Without FAISS, recall returns the most recent memories
    assert len(results) == 1
    assert results[0]["info"] == "test2"

def test_memory_save_and_recall_with_mocked_faiss():
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_vector = MagicMock()
    mock_vector.values = [0.1, 0.2, 0.3]
    mock_response.embeddings = [mock_vector]
    mock_client.models.embed_content.return_value = mock_response
    
    manager = MemoryManager(mock_client)
    # If FAISS is installed on the machine, we can test it loosely
    if not manager.enabled:
        pytest.skip("FAISS not installed")
        
    manager.save({"test": "data"})
    results = manager.recall("query")
    
    assert len(results) == 1
    assert results[0]["test"] == "data"

def test_memory_persistence_graceful_fallback(tmp_path):
    mock_client = MagicMock()
    # Provide a directory but FAISS will fail if not initialized properly
    manager = MemoryManager(mock_client, persist_dir=str(tmp_path))
    
    if not manager.enabled:
        pytest.skip("FAISS not installed")
        
    # Manually corrupt the index file to test graceful fallback
    index_file = tmp_path / "index.faiss"
    index_file.write_text("corrupted data")
    
    # Initialize again, should catch exception and start fresh
    manager2 = MemoryManager(mock_client, persist_dir=str(tmp_path))
    assert manager2.memories == []
    assert manager2.index is None
