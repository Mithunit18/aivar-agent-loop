import json
import logging
import numpy as np
import os

class MemoryManager:
    """
    Lightweight vector store for agent memory using FAISS.
    Stores and retrieves string representations of past validations and reflections.
    """
    def __init__(self, client, embedding_model="text-embedding-004", persist_dir=None):
        self.client = client
        self.embedding_model = embedding_model
        self.persist_dir = persist_dir
        
        self.memories = [] # List of dicts
        self.index = None
        self.dimension = None
        
        try:
            import faiss
            self.faiss = faiss
            self.enabled = True
        except ImportError:
            logging.warning("FAISS not installed. Memory will degrade to simple text search or be disabled.")
            self.enabled = False

        if self.persist_dir and self.enabled:
            os.makedirs(self.persist_dir, exist_ok=True)
            self._load_memory()

    def _load_memory(self):
        index_path = os.path.join(self.persist_dir, "index.faiss")
        metadata_path = os.path.join(self.persist_dir, "metadata.json")
        try:
            if os.path.exists(index_path) and os.path.exists(metadata_path):
                self.index = self.faiss.read_index(index_path)
                with open(metadata_path, "r", encoding="utf-8") as f:
                    self.memories = json.load(f)
                self.dimension = self.index.d
                logging.info(f"Loaded {self.index.ntotal} memories from disk.")
        except Exception as e:
            logging.warning(f"Failed to load persisted memory: {e}. Starting fresh.")
            self.index = None
            self.memories = []
            
    def _save_memory_to_disk(self):
        if not self.persist_dir or not self.enabled or self.index is None:
            return
        index_path = os.path.join(self.persist_dir, "index.faiss")
        metadata_path = os.path.join(self.persist_dir, "metadata.json")
        try:
            self.faiss.write_index(self.index, index_path)
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(self.memories, f, indent=2)
        except Exception as e:
            logging.warning(f"Failed to persist memory to disk: {e}")

    def _get_embedding(self, text: str) -> np.ndarray:
        try:
            response = self.client.models.embed_content(
                model=self.embedding_model,
                contents=text
            )
            # The structure for google-genai is typically response.embeddings[0].values
            # Depending on the exact sdk version it might differ, but this is the standard pattern
            if hasattr(response, 'embeddings') and len(response.embeddings) > 0:
                vector = response.embeddings[0].values
            else:
                # Fallback based on typical raw dictionary structure
                vector = response.embedding
            return np.array([vector], dtype=np.float32)
        except Exception as e:
            logging.error(f"Embedding failed: {e}")
            return None

    def save(self, data: dict):
        """Save a new memory entry."""
        if not self.enabled:
            self.memories.append(data)
            return
            
        content_str = json.dumps(data)
        vector = self._get_embedding(content_str)
        
        if vector is None:
            self.memories.append(data)
            return

        if self.index is None:
            self.dimension = vector.shape[1]
            try:
                self.index = self.faiss.IndexFlatL2(self.dimension)
            except Exception as e:
                logging.warning(f"Failed to initialize FAISS index: {e}")
                self.memories.append(data)
                return
            
        try:
            self.index.add(vector)
            self.memories.append(data)
            self._save_memory_to_disk()
            logging.info("Memory saved successfully.")
        except Exception as e:
            logging.warning(f"Failed to add to FAISS index: {e}")
            self.memories.append(data)

    def recall(self, query: str, top_k: int = 3) -> list:
        """Retrieve relevant past memories based on the query."""
        if not self.memories:
            return []
            
        if not self.enabled or self.index is None or self.index.ntotal == 0:
            # Fallback: just return the most recent memories
            return self.memories[-top_k:]
            
        vector = self._get_embedding(query)
        if vector is None:
            return self.memories[-top_k:]
            
        k = min(top_k, self.index.ntotal)
        try:
            distances, indices = self.index.search(vector, k)
        except Exception as e:
            logging.warning(f"FAISS search failed: {e}. Falling back to recent memories.")
            return self.memories[-top_k:]
        
        results = []
        for idx in indices[0]:
            if idx < len(self.memories) and idx != -1:
                results.append(self.memories[idx])
                
        return results

    def clear(self):
        """Clear all memories."""
        self.memories = []
        if self.enabled and self.dimension is not None:
            try:
                self.index = self.faiss.IndexFlatL2(self.dimension)
            except Exception:
                self.index = None
                
        if self.persist_dir:
            try:
                index_path = os.path.join(self.persist_dir, "index.faiss")
                metadata_path = os.path.join(self.persist_dir, "metadata.json")
                if os.path.exists(index_path): os.remove(index_path)
                if os.path.exists(metadata_path): os.remove(metadata_path)
            except Exception as e:
                logging.warning(f"Failed to clear persistent memory: {e}")
