"""
Day 2 - Knowledge Base Module
=============================

A simple in-memory knowledge base for storing and retrieving documents.
This is used by the RAG agent to store context for answering questions.

In a production system, you'd use a vector database like:
- Pinecone
- Weaviate
- Chroma
- FAISS

But for this demo, we'll use an in-memory approach.
"""

from typing import List, Dict, Optional
import hashlib
import json


class KnowledgeBase:
    """
    A simple in-memory knowledge base for storing text chunks.

    This provides a basic interface for:
    - Adding documents
    - Querying for similar chunks
    - Getting statistics
    """

    def __init__(self, collection_name: str = "default"):
        """
        Initialize the knowledge base.

        Args:
            collection_name: Name for this collection of documents
        """
        self.collection_name = collection_name
        self.documents = []
        self.chunks = []
        self.metadata = []

        # Configuration
        self.chunk_size = 500
        self.chunk_overlap = 50

        print(f"✅ Knowledge base initialized: {collection_name}")

    def add_document(self, text: str, metadata: Optional[Dict] = None) -> bool:
        """
        Add a document to the knowledge base.

        Args:
            text: The text content to add
            metadata: Optional metadata about the document

        Returns:
            bool: True if successful
        """
        if not text or not text.strip():
            print("⚠️  Empty text provided, skipping...")
            return False

        # Create metadata if not provided
        if metadata is None:
            metadata = {}

        # Generate a unique ID
        doc_id = hashlib.md5(text.encode()).hexdigest()[:8]

        # Store the document
        doc_data = {
            'id': doc_id,
            'text': text,
            'metadata': metadata,
            'char_count': len(text),
            'word_count': len(text.split())
        }

        self.documents.append(doc_data)

        # Create chunks from the text
        chunks = self._create_chunks(text, metadata, doc_id)
        self.chunks.extend(chunks)

        return True

    def _create_chunks(self, text: str, metadata: Dict, doc_id: str) -> List[Dict]:
        """
        Split text into smaller chunks for better retrieval.

        Args:
            text: Text to chunk
            metadata: Document metadata
            doc_id: Document ID

        Returns:
            List of chunk dictionaries
        """
        chunks = []

        # Simple chunking by paragraphs first
        paragraphs = text.split('\n\n')

        current_chunk = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # If adding this paragraph would exceed chunk size, save current chunk
            if len(current_chunk) + len(para) > self.chunk_size and current_chunk:
                chunks.append({
                    'id': f"{doc_id}_{len(chunks)}",
                    'text': current_chunk.strip(),
                    'metadata': metadata.copy(),
                    'doc_id': doc_id
                })
                current_chunk = para + "\n\n"
            else:
                current_chunk += para + "\n\n"

        # Don't forget the last chunk
        if current_chunk.strip():
            chunks.append({
                'id': f"{doc_id}_{len(chunks)}",
                'text': current_chunk.strip(),
                'metadata': metadata.copy(),
                'doc_id': doc_id
            })

        return chunks

    def query(self, query_text: str, top_k: int = 3) -> List[Dict]:
        """
        Query the knowledge base for relevant chunks.

        In a real implementation, this would use:
        - Semantic embeddings (e.g., from Gemini or sentence-transformers)
        - Vector similarity search

        For this simple implementation, we'll use keyword matching.

        Args:
            query_text: The query to search for
            top_k: Number of results to return

        Returns:
            List of relevant chunks with metadata
        """
        if not self.chunks:
            return []

        # Simple keyword-based scoring
        query_words = set(query_text.lower().split())

        scored_chunks = []

        for chunk in self.chunks:
            chunk_words = set(chunk['text'].lower().split())

            # Calculate simple overlap score
            overlap = query_words.intersection(chunk_words)

            if overlap:
                score = len(overlap) / len(query_words.union(chunk_words))
            else:
                score = 0.0

            scored_chunks.append({
                'text': chunk['text'],
                'metadata': chunk['metadata'],
                'similarity': score,
                'id': chunk['id']
            })

        # Sort by score and return top_k
        scored_chunks.sort(key=lambda x: x['similarity'], reverse=True)

        return scored_chunks[:top_k]

    def get_stats(self) -> Dict:
        """
        Get statistics about the knowledge base.

        Returns:
            Dictionary with stats
        """
        return {
            'collection_name': self.collection_name,
            'total_documents': len(self.documents),
            'total_chunks': len(self.chunks),
            'embedding_model': 'keyword matching (simple)',
            'embedding_dimension': 0
        }

    def clear(self) -> None:
        """Clear all documents and chunks from the knowledge base."""
        self.documents = []
        self.chunks = []
        print("✅ Knowledge base cleared")


# ============================================================================
# Demo
# ============================================================================

def demo():
    print("\n" + "="*70)
    print("KNOWLEDGE BASE DEMO")
    print("="*70 + "\n")

    # Create knowledge base
    kb = KnowledgeBase("gdg_demo")

    # Add some sample documents
    print("Adding sample documents...\n")

    kb.add_document(
        "GDG events are free to attend! We never charge any registration fee. "
        "All workshops, talks, and networking sessions are completely free.",
        metadata={'source': 'FAQ', 'type': 'registration'}
    )

    kb.add_document(
        "GDG workshops are beginner-friendly. You don't need any prior experience. "
        "Just bring your laptop and enthusiasm to learn!",
        metadata={'source': 'FAQ', 'type': 'beginners'}
    )

    kb.add_document(
        "Our events are governed by the GDG Code of Conduct. "
        "We expect all attendees to be respectful and inclusive.",
        metadata={'source': 'Guidelines', 'type': 'conduct'}
    )

    # Print stats
    stats = kb.get_stats()
    print(f"Collection: {stats['collection_name']}")
    print(f"Documents: {stats['total_documents']}")
    print(f"Chunks: {stats['total_chunks']}\n")

    # Query examples
    print("-" * 70)
    print("QUERY DEMO")
    print("-" * 70 + "\n")

    queries = [
        "Is it free to attend?",
        "I'm a beginner, can I come?",
        "What's the code of conduct?"
    ]

    for query in queries:
        print(f"Query: '{query}'")
        results = kb.query(query, top_k=2)

        for i, result in enumerate(results, 1):
            print(f"  Result {i} (score: {result['similarity']:.2f})")
            print(f"  Text: {result['text'][:100]}...")
            print()

    print("✅ Demo complete!")


if __name__ == "__main__":
    demo()

