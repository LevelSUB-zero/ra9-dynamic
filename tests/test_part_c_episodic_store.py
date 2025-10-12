"""
Comprehensive tests for Part C - Episodic Store + Vector Index.

Tests all components including chunking, embedding, vector indexing,
job processing, and end-to-end workflows.
"""

import pytest
import tempfile
import os
import time
from datetime import datetime
from typing import List, Dict, Any

from ra9.memory.part_c import (
    EpisodicStore, EpisodicItem, Chunk, WriteResult, SearchResult,
    VectorIndex, Chunker, ChunkingConfig, ChunkingStrategy,
    EmbeddingService, EmbeddingModel, JobQueue, ConsentFlags,
    ItemStatus, VectorStatus, JobStatus
)


class TestChunker:
    """Test the chunking functionality."""
    
    def test_semantic_chunking(self):
        """Test semantic chunking strategy."""
        chunker = Chunker()
        config = ChunkingConfig(strategy=ChunkingStrategy.SEMANTIC, target_size=100)
        
        text = "This is the first sentence. This is the second sentence. This is the third sentence."
        chunks = chunker.chunk(text, config)
        
        assert len(chunks) >= 1
        assert all('chunk_order' in chunk for chunk in chunks)
        assert all('token_count' in chunk for chunk in chunks)
        assert all('strategy' in chunk for chunk in chunks)
    
    def test_fixed_size_chunking(self):
        """Test fixed-size chunking strategy."""
        chunker = Chunker()
        config = ChunkingConfig(strategy=ChunkingStrategy.FIXED_SIZE, target_size=50)
        
        text = "This is a longer text that should be split into multiple chunks based on the target size."
        chunks = chunker.chunk(text, config)
        
        assert len(chunks) >= 2
        for chunk in chunks:
            assert chunk['token_count'] <= config.target_size + 10  # Allow some tolerance
    
    def test_code_aware_chunking(self):
        """Test code-aware chunking strategy."""
        chunker = Chunker()
        config = ChunkingConfig(strategy=ChunkingStrategy.CODE_AWARE, target_size=100)
        
        text = """
        Here's some regular text.
        
        ```python
        def hello():
            print("Hello, world!")
        ```
        
        More regular text here.
        """
        
        chunks = chunker.chunk(text, config)
        
        assert len(chunks) >= 1
        # Should preserve code blocks
        code_chunks = [chunk for chunk in chunks if '```' in chunk['text']]
        assert len(code_chunks) >= 1
    
    def test_empty_text(self):
        """Test handling of empty text."""
        chunker = Chunker()
        chunks = chunker.chunk("")
        assert chunks == []
        
        chunks = chunker.chunk("   ")
        assert chunks == []
    
    def test_token_estimation(self):
        """Test token count estimation."""
        chunker = Chunker()
        
        text = "This is a test sentence with multiple words."
        tokens = chunker.estimate_tokens(text)
        
        assert tokens > 0
        assert tokens <= len(text.split())  # Should be reasonable
    
    def test_health(self):
        """Test chunker health check."""
        chunker = Chunker()
        health = chunker.health()
        
        assert health['status'] == 'healthy'
        assert 'default_strategy' in health
        assert 'supported_strategies' in health


class TestEmbeddingService:
    """Test the embedding service."""
    
    def test_embed_texts(self):
        """Test embedding generation."""
        service = EmbeddingService()
        
        texts = ["Hello world", "Test embedding"]
        embeddings = service.embed(texts)
        
        assert len(embeddings) == 2
        assert all(len(emb) > 0 for emb in embeddings)
        assert all(isinstance(emb, list) for emb in embeddings)
    
    def test_embed_empty_text(self):
        """Test embedding empty text."""
        service = EmbeddingService()
        
        embeddings = service.embed([""])
        assert len(embeddings) == 1
        assert len(embeddings[0]) > 0  # Should return zero vector
    
    def test_model_management(self):
        """Test model registration and retrieval."""
        service = EmbeddingService()
        
        # List models
        models = service.list_models()
        assert len(models) >= 1
        
        # Get specific model
        model = service.get_model(models[0].full_name)
        assert model is not None
        assert model.full_name == models[0].full_name
    
    def test_cache_functionality(self):
        """Test embedding cache."""
        service = EmbeddingService()
        
        text = "Test caching"
        
        # First call - should miss cache
        embeddings1 = service.embed([text])
        
        # Second call - should hit cache
        embeddings2 = service.embed([text])
        
        assert embeddings1 == embeddings2
        
        # Check cache stats
        stats = service.get_cache_stats()
        assert stats['cache_hits'] > 0
        assert stats['hit_rate'] > 0
    
    def test_health(self):
        """Test embedding service health."""
        service = EmbeddingService()
        health = service.health()
        
        assert health['status'] == 'healthy'
        assert 'models_loaded' in health
        assert 'cache_stats' in health


class TestVectorIndex:
    """Test the vector index."""
    
    def test_add_and_search(self):
        """Test adding vectors and searching."""
        with tempfile.TemporaryDirectory() as temp_dir:
            index_path = os.path.join(temp_dir, "test.index")
            index = VectorIndex(index_path, dimension=128)
            
            # Add test vectors
            vector1 = [0.1] * 128
            vector2 = [0.2] * 128
            
            vector_id1 = index.add(vector1, "chunk1", {"user_id": "user1"})
            vector_id2 = index.add(vector2, "chunk2", {"user_id": "user1"})
            
            assert vector_id1 is not None
            assert vector_id2 is not None
            
            # Search
            query_vector = [0.15] * 128
            results = index.search(query_vector, k=2, user_id="user1")
            
            assert len(results) >= 1
            assert all('chunk_id' in result for result in results)
            assert all('score' in result for result in results)
    
    def test_remove_vector(self):
        """Test removing vectors."""
        with tempfile.TemporaryDirectory() as temp_dir:
            index_path = os.path.join(temp_dir, "test.index")
            index = VectorIndex(index_path, dimension=128)
            
            vector = [0.1] * 128
            vector_id = index.add(vector, "chunk1", {})
            
            # Remove
            success = index.remove("chunk1")
            assert success
            
            # Should not find in search
            results = index.search(vector, k=1)
            chunk_ids = [r['chunk_id'] for r in results]
            assert "chunk1" not in chunk_ids
    
    def test_rebuild_index(self):
        """Test index rebuilding."""
        with tempfile.TemporaryDirectory() as temp_dir:
            index_path = os.path.join(temp_dir, "test.index")
            index = VectorIndex(index_path, dimension=128)
            
            # Add some vectors
            for i in range(5):
                vector = [float(i)] * 128
                index.add(vector, f"chunk{i}", {})
            
            # Rebuild
            count = index.rebuild()
            assert count >= 5
    
    def test_stats_and_health(self):
        """Test index statistics and health."""
        with tempfile.TemporaryDirectory() as temp_dir:
            index_path = os.path.join(temp_dir, "test.index")
            index = VectorIndex(index_path, dimension=128)
            
            stats = index.get_stats()
            assert 'total_vectors' in stats
            assert 'dimension' in stats
            
            health = index.health()
            assert health['status'] == 'healthy'
            assert 'stats' in health


class TestJobQueue:
    """Test the job queue."""
    
    def test_enqueue_and_dequeue(self):
        """Test job enqueueing and dequeuing."""
        queue = JobQueue()
        
        # Create test job
        job = EmbedJob(
            job_id="test_job",
            chunk_id="chunk1",
            chunk_text="test text",
            embedding_model="test-model"
        )
        
        # Enqueue
        job_id = queue.enqueue(job)
        assert job_id is not None
        
        # Check status
        status = queue.get_status(job_id)
        assert status in [JobStatus.PENDING, JobStatus.RUNNING]
        
        # Get job data
        job_data = queue.get_job(job_id)
        assert job_data is not None
        assert job_data['job_id'] == job_id
    
    def test_job_completion(self):
        """Test job completion flow."""
        queue = JobQueue()
        
        job = EmbedJob(
            job_id="test_job",
            chunk_id="chunk1",
            chunk_text="test text",
            embedding_model="test-model"
        )
        
        job_id = queue.enqueue(job)
        
        # Complete job
        queue.complete_job(job_id, {"result": "success"})
        
        status = queue.get_status(job_id)
        assert status == JobStatus.COMPLETED
    
    def test_job_failure_and_retry(self):
        """Test job failure and retry logic."""
        queue = JobQueue(max_retries=2)
        
        job = EmbedJob(
            job_id="test_job",
            chunk_id="chunk1",
            chunk_text="test text",
            embedding_model="test-model",
            max_retries=2
        )
        
        job_id = queue.enqueue(job)
        
        # Fail job
        queue.fail_job(job_id, "Test error")
        
        # Should be retrying
        status = queue.get_status(job_id)
        assert status in [JobStatus.RETRYING, JobStatus.PENDING]
    
    def test_queue_stats(self):
        """Test queue statistics."""
        queue = JobQueue()
        
        # Add some jobs
        for i in range(3):
            job = EmbedJob(
                job_id=f"job{i}",
                chunk_id=f"chunk{i}",
                chunk_text=f"text{i}",
                embedding_model="test-model"
            )
            queue.enqueue(job)
        
        stats = queue.get_stats()
        assert stats['total_jobs'] >= 3
        assert stats['pending_jobs'] >= 0
    
    def test_health(self):
        """Test queue health."""
        queue = JobQueue()
        health = queue.health()
        
        assert health['status'] in ['healthy', 'degraded']
        assert 'stats' in health
        assert 'worker_thread_alive' in health


class TestEpisodicStore:
    """Test the main episodic store."""
    
    def test_write_and_get(self):
        """Test writing and retrieving episodic items."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "test.db")
            index_path = os.path.join(temp_dir, "test.index")
            
            store = EpisodicStore(db_path=db_path, vector_index_path=index_path)
            
            # Write item
            text = "My favorite color is blue and I love pizza."
            metadata = {"source": "test"}
            privacy_flags = ConsentFlags(can_persist=True)
            
            result = store.write("user1", text, metadata, privacy_flags)
            
            assert result.status == ItemStatus.COMMITTED
            assert result.chunk_count > 0
            assert result.memory_id is not None
            
            # Get item
            item = store.get(result.memory_id)
            assert item is not None
            assert item.text == text
            assert item.user_id == "user1"
            assert item.status == ItemStatus.COMMITTED
    
    def test_search_functionality(self):
        """Test semantic search."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "test.db")
            index_path = os.path.join(temp_dir, "test.index")
            
            store = EpisodicStore(db_path=db_path, vector_index_path=index_path)
            
            # Write test items
            texts = [
                "I love pizza and Italian food.",
                "My favorite color is blue.",
                "I enjoy reading books and watching movies."
            ]
            
            memory_ids = []
            for text in texts:
                result = store.write("user1", text)
                memory_ids.append(result.memory_id)
            
            # Search
            results = store.search("user1", "food preferences", k=3)
            
            assert len(results) >= 1
            assert all(isinstance(r, SearchResult) for r in results)
            assert all(r.score > 0 for r in results)
    
    def test_delete_functionality(self):
        """Test deleting episodic items."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "test.db")
            index_path = os.path.join(temp_dir, "test.index")
            
            store = EpisodicStore(db_path=db_path, vector_index_path=index_path)
            
            # Write item
            result = store.write("user1", "Test item to delete")
            memory_id = result.memory_id
            
            # Verify it exists
            item = store.get(memory_id)
            assert item is not None
            
            # Delete
            success = store.delete(memory_id)
            assert success
            
            # Verify it's gone
            item = store.get(memory_id)
            assert item is None
    
    def test_privacy_enforcement(self):
        """Test privacy flag enforcement."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "test.db")
            index_path = os.path.join(temp_dir, "test.index")
            
            store = EpisodicStore(db_path=db_path, vector_index_path=index_path)
            
            # Try to write without consent
            privacy_flags = ConsentFlags(can_persist=False)
            result = store.write("user1", "Sensitive data", privacy_flags=privacy_flags)
            
            assert result.status == ItemStatus.FAILED
            assert "consent" in result.message.lower()
    
    def test_empty_text_handling(self):
        """Test handling of empty text."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "test.db")
            index_path = os.path.join(temp_dir, "test.index")
            
            store = EpisodicStore(db_path=db_path, vector_index_path=index_path)
            
            result = store.write("user1", "")
            assert result.status == ItemStatus.FAILED
            assert "empty" in result.message.lower()
    
    def test_health_check(self):
        """Test store health check."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "test.db")
            index_path = os.path.join(temp_dir, "test.index")
            
            store = EpisodicStore(db_path=db_path, vector_index_path=index_path)
            
            health = store.health()
            assert health['status'] == 'healthy'
            assert 'total_items' in health
            assert 'total_chunks' in health
            assert 'embedding_service' in health
            assert 'vector_index' in health


class TestIntegration:
    """Integration tests for Part C."""
    
    def test_end_to_end_workflow(self):
        """Test complete end-to-end workflow."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "test.db")
            index_path = os.path.join(temp_dir, "test.index")
            
            store = EpisodicStore(db_path=db_path, vector_index_path=index_path)
            
            # Write multiple items
            items = [
                "I love pizza and Italian food.",
                "My favorite programming language is Python.",
                "I enjoy hiking and outdoor activities.",
                "I work as a software engineer."
            ]
            
            memory_ids = []
            for item in items:
                result = store.write("user1", item)
                assert result.status == ItemStatus.COMMITTED
                memory_ids.append(result.memory_id)
            
            # Search for different types of information
            searches = [
                ("food preferences", "pizza"),
                ("programming", "Python"),
                ("hobbies", "hiking"),
                ("work", "engineer")
            ]
            
            for query, expected_keyword in searches:
                results = store.search("user1", query, k=2)
                assert len(results) >= 1
                
                # Check that results contain expected keywords
                found_keyword = any(expected_keyword.lower() in r.snippet.lower() 
                                  for r in results)
                assert found_keyword, f"Expected keyword '{expected_keyword}' not found in results for query '{query}'"
    
    def test_chunking_integration(self):
        """Test chunking integration with episodic store."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "test.db")
            index_path = os.path.join(temp_dir, "test.index")
            
            store = EpisodicStore(db_path=db_path, vector_index_path=index_path)
            
            # Write a long text that should be chunked
            long_text = """
            This is a very long text that should be split into multiple chunks.
            It contains multiple sentences and paragraphs to test the chunking functionality.
            The chunker should split this text intelligently based on semantic boundaries.
            Each chunk should be properly indexed and searchable.
            This allows for better retrieval of specific parts of longer memories.
            """
            
            result = store.write("user1", long_text)
            assert result.status == ItemStatus.COMMITTED
            assert result.chunk_count > 1
            
            # Verify chunks were created
            item = store.get(result.memory_id)
            assert len(item.chunk_ids) > 1
    
    def test_embedding_model_consistency(self):
        """Test embedding model consistency across operations."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "test.db")
            index_path = os.path.join(temp_dir, "test.index")
            
            store = EpisodicStore(db_path=db_path, vector_index_path=index_path)
            
            # Write items
            texts = ["First item", "Second item", "Third item"]
            memory_ids = []
            
            for text in texts:
                result = store.write("user1", text)
                memory_ids.append(result.memory_id)
            
            # Search should work consistently
            results = store.search("user1", "items", k=3)
            assert len(results) >= 1
            
            # All results should have valid scores
            assert all(r.score > 0 for r in results)


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
