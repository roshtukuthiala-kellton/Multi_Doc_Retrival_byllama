"""
Multi-Document Agent using Google Gemini
Converted from the original OpenAI version to use Google's Gemini API
Updated for LlamaIndex 0.10.57+
"""

import nest_asyncio
from pathlib import Path
from helper import get_google_api_key
from utils import get_doc_tools
import google.generativeai as genai
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings
from llama_index.core.agent import ReActAgent
from llama_index.core import VectorStoreIndex
from llama_index.core.objects import ObjectIndex

# Apply nest_asyncio to allow nested event loops
nest_asyncio.apply()

# Get API key
GOOGLE_API_KEY = get_google_api_key()

# Configure Google API
genai.configure(api_key=GOOGLE_API_KEY)

# Configure Gemini LLM and embeddings
print("Initializing Gemini models...")
print("Note: Using HuggingFace embeddings (free, runs locally)")

# Use Gemini for LLM
llm = Gemini(model_name="models/gemini-1.5-flash", api_key=GOOGLE_API_KEY)

# Use HuggingFace for embeddings (free alternative)
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Set global settings
Settings.llm = llm
Settings.embed_model = embed_model

print("Setup complete!\n")


def setup_agent_for_3_papers():
    """Setup an agent over 3 papers."""
    print("=" * 60)
    print("PART 1: Setting up agent for 3 papers")
    print("=" * 60)
    
    papers = [
        "metagpt.pdf",
        "longlora.pdf",
        "selfrag.pdf",
    ]
    
    # Create tools for each paper
    paper_to_tools_dict = {}
    for paper in papers:
        print(f"\nGetting tools for paper: {paper}")
        vector_tool, summary_tool = get_doc_tools(paper, Path(paper).stem)
        paper_to_tools_dict[paper] = [vector_tool, summary_tool]
    
    # Get all initial tools
    initial_tools = [t for paper in papers for t in paper_to_tools_dict[paper]]
    print(f"\nTotal tools created: {len(initial_tools)}")
    
    # Create agent using ReActAgent
    print("\nCreating agent...")
    agent = ReActAgent.from_tools(
        initial_tools, 
        llm=llm, 
        verbose=True
    )
    
    # Test queries
    print("\n" + "-" * 60)
    print("Query 1: LongLoRA evaluation")
    print("-" * 60)
    response = agent.query(
        "Tell me about the evaluation dataset used in LongLoRA, "
        "and then tell me about the evaluation results"
    )
    print(f"\nResponse: {response}\n")
    
    print("-" * 60)
    print("Query 2: Compare papers")
    print("-" * 60)
    response = agent.query("Give me a summary of both Self-RAG and LongLoRA")
    print(f"\nResponse: {response}\n")
    
    return agent


def setup_agent_for_11_papers():
    """Setup an agent over 11 papers with tool retrieval."""
    print("\n" + "=" * 60)
    print("PART 2: Setting up agent for 11 papers with tool retrieval")
    print("=" * 60)
    
    papers = [
        "metagpt.pdf",
        "longlora.pdf",
        "loftq.pdf",
        "swebench.pdf",
        "selfrag.pdf",
        "zipformer.pdf",
        "values.pdf",
        "finetune_fair_diffusion.pdf",
        "knowledge_card.pdf",
        "metra.pdf",
        "vr_mcl.pdf"
    ]
    
    # Note: You need to download these papers first
    print("\nNote: Make sure all PDF files are in the same directory!")
    print("Available papers should include:", papers)
    
    # Check which papers exist
    available_papers = [p for p in papers if Path(p).exists()]
    print(f"\nFound {len(available_papers)} papers: {available_papers}")
    
    if not available_papers:
        print("\nERROR: No PDF files found! Please download the papers first.")
        print("You can download them from the URLs in the original notebook.")
        return None
    
    # Create tools for each paper
    paper_to_tools_dict = {}
    for paper in available_papers:
        print(f"\nGetting tools for paper: {paper}")
        try:
            vector_tool, summary_tool = get_doc_tools(paper, Path(paper).stem)
            paper_to_tools_dict[paper] = [vector_tool, summary_tool]
        except Exception as e:
            print(f"Error processing {paper}: {e}")
    
    # Get all tools
    all_tools = [t for paper in available_papers for t in paper_to_tools_dict[paper]]
    print(f"\nTotal tools created: {len(all_tools)}")
    
    # Create object index for tool retrieval
    print("\nCreating object index for tool retrieval...")
    obj_index = ObjectIndex.from_objects(
        all_tools,
        index_cls=VectorStoreIndex,
    )
    
    obj_retriever = obj_index.as_retriever(similarity_top_k=3)
    
    # Test the retriever
    print("\nTesting tool retriever...")
    tools = obj_retriever.retrieve(
        "Tell me about the eval dataset used in MetaGPT and SWE-Bench"
    )
    print(f"Retrieved {len(tools)} tools")
    if tools:
        print(f"First tool metadata: {tools[0].metadata}")
    
    # Create agent with tool retrieval using ReActAgent
    print("\nCreating agent with tool retrieval...")
    agent = ReActAgent.from_tools(
        tool_retriever=obj_retriever,
        llm=llm,
        verbose=True
    )
    
    # Test queries
    print("\n" + "-" * 60)
    print("Query 1: Compare MetaGPT and SWE-Bench")
    print("-" * 60)
    response = agent.query(
        "Tell me about the evaluation dataset used "
        "in MetaGPT and compare it against SWE-Bench"
    )
    print(f"\nResponse: {response}\n")
    
    print("-" * 60)
    print("Query 2: Compare LoRA papers")
    print("-" * 60)
    response = agent.query(
        "Compare and contrast the LoRA papers (LongLoRA, LoftQ). "
        "Analyze the approach in each paper first. "
    )
    print(f"\nResponse: {response}\n")
    
    return agent


if __name__ == "__main__":
    print("Multi-Document Agent with Google Gemini")
    print("=" * 60)
    
    # You can choose which part to run:
    
    # Part 1: Agent for 3 papers (simpler)
    agent_3 = setup_agent_for_3_papers()
    
    # Part 2: Agent for 11 papers with tool retrieval (more complex)
    # Uncomment the line below to run this part
    # agent_11 = setup_agent_for_11_papers()
    
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)