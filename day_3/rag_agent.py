import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from day_3.gemmini_wrapper import GeminiWrapper
from day_2.knowledge_base import KnowledgeBase
from typing import List, Dict


class RAGAgent:

    def __init__(
        self,
        gemini_api_key: str,
        knowledge_base: KnowledgeBase = None,
        temperature: float = 0.3
    ):
        print("🚀 Initializing RAG Agent...\n")

        # ✅ FIX 1
        self.llm = GeminiWrapper(
            api_key=gemini_api_key,
            model_name="gemini-2.5-flash",
            temperature=temperature
        )

        self.llm.set_persona(
            "You are a helpful AI assistant with access to a knowledge base. "
            "When answering questions, you ALWAYS cite the source documents you used. "
            "If you don't find relevant information in the knowledge base, you say so honestly. "
            "You are accurate, helpful, and always provide context from the documents. "
            "You never make up information - you only use what's in the provided context."
        )

        self.knowledge_base = knowledge_base

        print("✅ RAG Agent ready!\n")

    def set_knowledge_base(self, knowledge_base: KnowledgeBase):

        # ✅ FIX 2
        self.knowledge_base = knowledge_base
        stats = knowledge_base.get_stats()

        print(f"✅ Knowledge base connected!")
        print(f"   Collection: {stats['collection_name']}")
        print(f"   Chunks available: {stats['total_chunks']}\n")

    def retrieve_context(self, query: str, top_k: int = 3) -> List[Dict]:

        # ✅ FIX 3
        if not self.knowledge_base:
            print("⚠️  No knowledge base connected!")
            return []

        # ✅ FIX 4
        results = self.knowledge_base.query(query, top_k=top_k)
        return results

    def build_prompt_with_context(self, query: str, context_chunks: List[Dict]) -> str:

        # ✅ FIX 5
        if not context_chunks:
            return f"""The user asked: "{query}"

You don't have any relevant information in your knowledge base to answer this question.
Please respond honestly that you don't have this information available."""

        context_text = "=== KNOWLEDGE BASE CONTEXT ===\n\n"
        context_text += "Here are relevant excerpts from the knowledge base:\n\n"

        # ✅ FIX 6
        for i, chunk in enumerate(context_chunks, 1):
            source = chunk['metadata'].get('source', 'Unknown Source')
            context_text += f"[Source {i}: {source}]\n"
            context_text += f"{chunk['text']}\n\n"

        # ✅ FIX 7
        prompt = f"""{context_text}
=== USER QUESTION ===

{query}

=== INSTRUCTIONS ===

Answer using ONLY the provided context.
Cite sources like: "According to Source 1..."
Do NOT make up information.

Your answer:"""

        return prompt

    def answer(self, query: str, top_k: int = 3, verbose: bool = True) -> Dict:

        # ✅ FIX 8
        context_chunks = self.retrieve_context(query, top_k=top_k)

        # ✅ FIX 9
        prompt = self.build_prompt_with_context(query, context_chunks)

        # ✅ FIX 10
        answer = self.llm.generate(prompt)

        # ✅ FIX 11
        result = {
            'query': query,
            'answer': answer,
            'sources': [
                {
                    'text': chunk['text'][:300] + '...' if len(chunk['text']) > 300 else chunk['text'],
                    'metadata': chunk['metadata'],
                    'similarity': chunk.get('similarity', 0)
                }
                for chunk in context_chunks
            ],
            'num_sources': len(context_chunks),
            'has_sources': len(context_chunks) > 0
        }

        return result

    def interactive_mode(self):

        print("\nAsk me anything! Type 'quit' to exit.\n")

        while True:
            try:
                # ✅ FIX 12
                question = input("You: ").strip()

                # ✅ FIX 13
                if question.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break

                if not question:
                    continue

                result = self.answer(question, verbose=False)
                print(f"\n🤖 Agent: {result['answer']}\n")

            except KeyboardInterrupt:
                print("\n👋 Interrupted. Goodbye!")
                break
