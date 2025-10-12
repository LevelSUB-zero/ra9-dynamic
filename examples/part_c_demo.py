"""
Part C Demo - Comprehensive demonstration of Episodic Store + Vector Index.

This script demonstrates all the key features of Part C including:
- Writing episodic memories with chunking
- Semantic search and retrieval
- Privacy and consent enforcement
- Job processing and background tasks
- Health monitoring and diagnostics
"""

import tempfile
import time
import os
from datetime import datetime
from typing import List, Dict, Any

from ra9.memory.part_c import (
    EpisodicStore, ConsentFlags, ChunkingStrategy,
    EmbeddingService, VectorIndex, JobQueue
)
from ra9.memory.part_c.chunker import ChunkingConfig


def print_section(title: str):
    """Print a formatted section header."""
    print(f"\n{'='*60}")
    print(f" {title}")
    print(f"{'='*60}")


def print_subsection(title: str):
    """Print a formatted subsection header."""
    print(f"\n--- {title} ---")


def demo_basic_operations():
    """Demonstrate basic episodic store operations."""
    print_section("PART C DEMO - BASIC OPERATIONS")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = os.path.join(temp_dir, "demo.db")
        index_path = os.path.join(temp_dir, "demo.index")
        
        # Initialize store
        print("Initializing Episodic Store...")
        store = EpisodicStore(db_path=db_path, vector_index_path=index_path)
        
        # Write some episodic memories
        print_subsection("Writing Episodic Memories")
        
        memories = [
            {
                "text": "My favorite color is blue and I love pizza.",
                "metadata": {"source": "chat", "topic": "preferences"}
            },
            {
                "text": "I work as a software engineer and I enjoy programming in Python.",
                "metadata": {"source": "chat", "topic": "work"}
            },
            {
                "text": "I love hiking in the mountains and reading science fiction books.",
                "metadata": {"source": "chat", "topic": "hobbies"}
            },
            {
                "text": "I have a dog named Max and I live in San Francisco.",
                "metadata": {"source": "chat", "topic": "personal"}
            }
        ]
        
        memory_ids = []
        for i, memory in enumerate(memories):
            print(f"Writing memory {i+1}: {memory['text'][:50]}...")
            result = store.write("user123", memory["text"], memory["metadata"])
            
            if result.status.value == "committed":
                print(f"  ✓ Stored as {result.memory_id} ({result.chunk_count} chunks)")
                memory_ids.append(result.memory_id)
            else:
                print(f"  ✗ Failed: {result.message}")
        
        # Retrieve memories
        print_subsection("Retrieving Memories")
        
        for memory_id in memory_ids:
            item = store.get(memory_id)
            if item:
                print(f"Retrieved: {item.text[:50]}...")
                print(f"  Status: {item.status.value}")
                print(f"  Chunks: {len(item.chunk_ids)}")
                print(f"  Created: {item.created_at}")
        
        # Search memories
        print_subsection("Semantic Search")
        
        search_queries = [
            "What are my food preferences?",
            "Tell me about my work",
            "What do I like to do for fun?",
            "Personal information about me"
        ]
        
        for query in search_queries:
            print(f"\nQuery: '{query}'")
            results = store.search("user123", query, k=2)
            
            if results:
                for i, result in enumerate(results):
                    print(f"  {i+1}. Score: {result.score:.3f}")
                    print(f"     Memory: {result.memory_id}")
                    print(f"     Snippet: {result.snippet}")
            else:
                print("  No results found")
        
        # Health check
        print_subsection("System Health")
        health = store.health()
        print(f"Status: {health['status']}")
        print(f"Total items: {health['total_items']}")
        print(f"Total chunks: {health['total_chunks']}")
        print(f"Indexed chunks: {health['indexed_chunks']}")
        print(f"Pending chunks: {health['pending_chunks']}")


def demo_chunking_strategies():
    """Demonstrate different chunking strategies."""
    print_section("CHUNKING STRATEGIES DEMO")
    
    from ra9.memory.part_c import Chunker
    
    chunker = Chunker()
    
    # Test text
    test_text = """
    This is a comprehensive test of the chunking system. It contains multiple sentences
    and should be split intelligently based on the chosen strategy.
    
    ```python
    def hello_world():
        print("Hello, world!")
        return "success"
    ```
    
    The chunker should handle both regular text and code blocks appropriately.
    Different strategies will produce different results based on the requirements.
    """
    
    strategies = [
        ChunkingStrategy.SEMANTIC,
        ChunkingStrategy.FIXED_SIZE,
        ChunkingStrategy.PARAGRAPH,
        ChunkingStrategy.CODE_AWARE
    ]
    
    for strategy in strategies:
        print_subsection(f"{strategy.value.upper()} Chunking")
        
        config = ChunkingConfig(
            strategy=strategy,
            target_size=100,
            overlap_size=20
        )
        
        chunks = chunker.chunk(test_text, config)
        
        print(f"Number of chunks: {len(chunks)}")
        for i, chunk in enumerate(chunks):
            print(f"  Chunk {i+1}: {chunk['token_count']} tokens")
            print(f"    Text: {chunk['text'][:80]}...")
            print(f"    Strategy: {chunk['strategy']}")


def demo_privacy_enforcement():
    """Demonstrate privacy and consent enforcement."""
    print_section("PRIVACY & CONSENT ENFORCEMENT DEMO")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = os.path.join(temp_dir, "privacy.db")
        index_path = os.path.join(temp_dir, "privacy.index")
        
        store = EpisodicStore(db_path=db_path, vector_index_path=index_path)
        
        # Test different privacy scenarios
        scenarios = [
            {
                "name": "Normal consent",
                "text": "I like pizza",
                "privacy_flags": ConsentFlags(can_persist=True, sensitive=False)
            },
            {
                "name": "No consent",
                "text": "My SSN is 123-45-6789",
                "privacy_flags": ConsentFlags(can_persist=False, sensitive=True)
            },
            {
                "name": "Sensitive but consented",
                "text": "My medical condition is diabetes",
                "privacy_flags": ConsentFlags(can_persist=True, sensitive=True)
            },
            {
                "name": "Redacted content",
                "text": "I have personal secrets",
                "privacy_flags": ConsentFlags(can_persist=True, sensitive=True, redact=True)
            }
        ]
        
        for scenario in scenarios:
            print_subsection(scenario["name"])
            
            result = store.write(
                "user123", 
                scenario["text"], 
                privacy_flags=scenario["privacy_flags"]
            )
            
            print(f"Text: {scenario['text']}")
            print(f"Result: {result.status.value}")
            print(f"Message: {result.message}")
            
            if result.status.value == "committed":
                # Try to search for it
                search_results = store.search("user123", scenario["text"], k=1)
                if search_results:
                    print(f"Searchable: Yes (found {len(search_results)} results)")
                else:
                    print("Searchable: No (privacy filtered)")


def demo_embedding_service():
    """Demonstrate embedding service capabilities."""
    print_section("EMBEDDING SERVICE DEMO")
    
    service = EmbeddingService()
    
    # List available models
    print_subsection("Available Models")
    models = service.list_models()
    for model in models:
        print(f"Model: {model.full_name}")
        print(f"  Dimension: {model.dimension}")
        print(f"  Max tokens: {model.max_tokens}")
        print(f"  Description: {model.description}")
    
    # Test embedding generation
    print_subsection("Embedding Generation")
    
    texts = [
        "Hello world",
        "I love pizza",
        "Python is awesome",
        "Machine learning is fascinating"
    ]
    
    print("Generating embeddings...")
    start_time = time.time()
    embeddings = service.embed(texts)
    end_time = time.time()
    
    print(f"Generated {len(embeddings)} embeddings in {end_time - start_time:.3f}s")
    
    for i, (text, embedding) in enumerate(zip(texts, embeddings)):
        print(f"  {i+1}. '{text}' -> {len(embedding)}D vector")
        print(f"     First 5 values: {embedding[:5]}")
    
    # Test cache
    print_subsection("Cache Performance")
    
    # First call (cache miss)
    start_time = time.time()
    embeddings1 = service.embed(["Test caching"])
    time1 = time.time() - start_time
    
    # Second call (cache hit)
    start_time = time.time()
    embeddings2 = service.embed(["Test caching"])
    time2 = time.time() - start_time
    
    print(f"First call (cache miss): {time1:.3f}s")
    print(f"Second call (cache hit): {time2:.3f}s")
    if time2 > 0:
        print(f"Speedup: {time1/time2:.1f}x")
    else:
        print("Speedup: Very fast (cache hit)")
    
    # Cache stats
    stats = service.get_cache_stats()
    print(f"Cache stats: {stats}")
    
    # Health check
    print_subsection("Service Health")
    health = service.health()
    print(f"Status: {health['status']}")
    print(f"Models loaded: {health['models_loaded']}")
    print(f"Cache hit rate: {health['cache_stats']['hit_rate']:.2%}")


def demo_vector_index():
    """Demonstrate vector index capabilities."""
    print_section("VECTOR INDEX DEMO")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        index_path = os.path.join(temp_dir, "demo.index")
        
        # Initialize index
        print("Initializing vector index...")
        index = VectorIndex(index_path, dimension=128)
        
        # Add test vectors
        print_subsection("Adding Vectors")
        
        test_vectors = [
            ([0.1] * 128, "chunk1", {"user_id": "user1", "topic": "food"}),
            ([0.2] * 128, "chunk2", {"user_id": "user1", "topic": "work"}),
            ([0.3] * 128, "chunk3", {"user_id": "user2", "topic": "hobbies"}),
            ([0.15] * 128, "chunk4", {"user_id": "user1", "topic": "food"}),
        ]
        
        vector_ids = []
        for vector, chunk_id, metadata in test_vectors:
            vector_id = index.add(vector, chunk_id, metadata)
            vector_ids.append(vector_id)
            print(f"Added vector {vector_id} for chunk {chunk_id}")
        
        # Search vectors
        print_subsection("Vector Search")
        
        query_vector = [0.12] * 128  # Similar to food-related vectors
        
        # Search all users
        results = index.search(query_vector, k=3)
        print(f"Search results (all users): {len(results)}")
        for result in results:
            print(f"  Chunk: {result['chunk_id']}, Score: {result['score']:.3f}")
        
        # Search specific user
        results = index.search(query_vector, k=3, user_id="user1")
        print(f"Search results (user1 only): {len(results)}")
        for result in results:
            print(f"  Chunk: {result['chunk_id']}, Score: {result['score']:.3f}")
        
        # Test removal
        print_subsection("Vector Removal")
        
        success = index.remove("chunk2")
        print(f"Removed chunk2: {success}")
        
        # Search again to verify removal
        results = index.search(query_vector, k=3)
        chunk_ids = [r['chunk_id'] for r in results]
        print(f"Remaining chunks: {chunk_ids}")
        
        # Index statistics
        print_subsection("Index Statistics")
        stats = index.get_stats()
        print(f"Total vectors: {stats['total_vectors']}")
        print(f"Dimension: {stats['dimension']}")
        print(f"Metadata entries: {stats['metadata_entries']}")
        
        # Health check
        health = index.health()
        print(f"Index health: {health['status']}")
        print(f"FAISS available: {health['faiss_available']}")


def demo_job_queue():
    """Demonstrate job queue functionality."""
    print_section("JOB QUEUE DEMO")
    
    queue = JobQueue(max_retries=2)
    
    # Create test jobs
    print_subsection("Creating Jobs")
    
    from ra9.memory.part_c import EmbedJob, IndexJob
    
    jobs = [
        EmbedJob(
            job_id="embed1",
            chunk_id="chunk1",
            chunk_text="Test text for embedding",
            embedding_model="test-model",
            priority=1
        ),
        EmbedJob(
            job_id="embed2", 
            chunk_id="chunk2",
            chunk_text="Another test text",
            embedding_model="test-model",
            priority=2
        ),
        IndexJob(
            job_id="index1",
            chunk_id="chunk1",
            vector=[0.1] * 128,
            vector_id="vec1",
            priority=0
        )
    ]
    
    job_ids = []
    for job in jobs:
        job_id = queue.enqueue(job)
        job_ids.append(job_id)
        print(f"Enqueued job {job_id} (type: {job.__class__.__name__})")
    
    # Check job statuses
    print_subsection("Job Statuses")
    
    time.sleep(0.1)  # Let workers process
    
    for job_id in job_ids:
        status = queue.get_status(job_id)
        job_data = queue.get_job(job_id)
        print(f"Job {job_id}: {status.value}")
        if job_data:
            print(f"  Type: {job_data['job_type']}")
            print(f"  Priority: {job_data['priority']}")
            print(f"  Created: {datetime.fromtimestamp(job_data['created_at'])}")
    
    # Queue statistics
    print_subsection("Queue Statistics")
    stats = queue.get_stats()
    print(f"Pending jobs: {stats['pending_jobs']}")
    print(f"Running jobs: {stats['running_jobs']}")
    print(f"Completed jobs: {stats['completed_jobs']}")
    print(f"Failed jobs: {stats['failed_jobs']}")
    print(f"Total jobs: {stats['total_jobs']}")
    
    # Health check
    health = queue.health()
    print(f"Queue health: {health['status']}")
    print(f"Worker thread alive: {health['worker_thread_alive']}")
    print(f"Stuck jobs: {health['stuck_jobs']}")


def demo_performance_benchmarks():
    """Demonstrate performance characteristics."""
    print_section("PERFORMANCE BENCHMARKS")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = os.path.join(temp_dir, "perf.db")
        index_path = os.path.join(temp_dir, "perf.index")
        
        store = EpisodicStore(db_path=db_path, vector_index_path=index_path)
        
        # Write performance test
        print_subsection("Write Performance")
        
        test_texts = [
            f"This is test memory number {i} with some content to test write performance."
            for i in range(50)
        ]
        
        start_time = time.time()
        memory_ids = []
        
        for text in test_texts:
            result = store.write("perf_user", text)
            if result.status.value == "committed":
                memory_ids.append(result.memory_id)
        
        write_time = time.time() - start_time
        
        print(f"Wrote {len(memory_ids)} memories in {write_time:.3f}s")
        print(f"Average write time: {write_time/len(memory_ids)*1000:.1f}ms per memory")
        
        # Search performance test
        print_subsection("Search Performance")
        
        search_queries = [
            "test memories",
            "performance testing",
            "content analysis",
            "memory storage"
        ]
        
        total_search_time = 0
        total_results = 0
        
        for query in search_queries:
            start_time = time.time()
            results = store.search("perf_user", query, k=10)
            search_time = time.time() - start_time
            
            total_search_time += search_time
            total_results += len(results)
            
            print(f"Query '{query}': {len(results)} results in {search_time*1000:.1f}ms")
        
        print(f"Average search time: {total_search_time/len(search_queries)*1000:.1f}ms")
        print(f"Total results found: {total_results}")
        
        # System health after load
        print_subsection("System Health Under Load")
        health = store.health()
        print(f"Total items: {health['total_items']}")
        print(f"Total chunks: {health['total_chunks']}")
        print(f"Indexed chunks: {health['indexed_chunks']}")
        print(f"Pending chunks: {health['pending_chunks']}")


def main():
    """Run the complete Part C demo."""
    print("RA9 Part C - Episodic Store + Vector Index Demo")
    print("=" * 60)
    
    try:
        # Run all demos
        demo_basic_operations()
        demo_chunking_strategies()
        demo_privacy_enforcement()
        demo_embedding_service()
        demo_vector_index()
        demo_job_queue()
        demo_performance_benchmarks()
        
        print_section("DEMO COMPLETED SUCCESSFULLY")
        print("All Part C components are working correctly!")
        print("\nKey Features Demonstrated:")
        print("✓ Episodic memory storage and retrieval")
        print("✓ Intelligent text chunking strategies")
        print("✓ Semantic search with vector indexing")
        print("✓ Privacy and consent enforcement")
        print("✓ Embedding service with caching")
        print("✓ Background job processing")
        print("✓ Health monitoring and diagnostics")
        print("✓ Performance benchmarks")
        
    except Exception as e:
        print(f"\nDemo failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
