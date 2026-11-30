"""
Basic usage example of the AI Agent.
"""
import asyncio
from pathlib import Path
import sys

# Add the parent directory to the path so we can import the package
sys.path.insert(0, str(Path(__file__).parent.parent))

from ai_agent import AIAgent

async def main():
    # Initialize the agent with default settings
    agent = AIAgent()
    
    # Example 1: Ask a question to multiple providers
    print("\n=== Example 1: Asking a question ===")
    question = "What are the latest advancements in AI as of 2025?"
    print(f"Question: {question}")
    
    responses = await agent.ask_async(question)
    
    for provider, outcome in responses["results"].items():
        print(f"\n--- {provider.upper()} ---")
        print(outcome["response"]["content"] if outcome["success"] else outcome["error"])
    
    # Example 2: Save information to the knowledge base
    print("\n=== Example 2: Saving to knowledge base ===")
    content = """
    The AI Agent is a powerful tool that can query multiple AI services 
    and maintain a knowledge base of information. It's designed to be 
    extensible and easy to use.
    """
    
    item_id = agent.remember(content, source="example")
    print(f"Saved to knowledge base with ID: {item_id}")
    
    # Example 3: Search the knowledge base
    print("\n=== Example 3: Searching the knowledge base ===")
    results = agent.search_knowledge("What is the AI Agent?")
    
    if results:
        print(f"Found {len(results)} relevant items:")
        for i, item in enumerate(results, 1):
            print(f"\n{i}. Similarity: {item['similarity']:.2f}")
            print(f"   Content: {item['content'][:100]}...")
    else:
        print("No results found.")

if __name__ == "__main__":
    asyncio.run(main())
