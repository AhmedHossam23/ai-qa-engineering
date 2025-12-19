"""
PDF Summarization Examples

Demonstrates PDF text extraction and summarization capabilities.
"""

import asyncio
import os
from dotenv import load_dotenv

from ai_tool_invoke.services import OpenAILLMProvider
from ai_tool_invoke.orchestrator import ToolRegistry

load_dotenv()


async def example_extract_pdf_text():
    """Example: Extract text from a PDF file."""
    print("\n=== PDF Text Extraction Example ===\n")

    # Setup
    api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")
    llm_provider = OpenAILLMProvider(api_key=api_key)
    orchestrator = ToolRegistry.create_orchestrator(llm_provider)

    # Example PDF path (replace with your PDF)
    pdf_path = "ai_tool_invoke/examples/sample.pdf"

    print(f"Extracting text from: {pdf_path}")

    result = await orchestrator.execute_tool("extract_pdf_text", source=pdf_path)

    if result["success"]:
        data = result["data"]
        print(f"\nPages extracted: {data['num_pages']}")
        print(f"\nFirst 500 characters:")
        print(data["extracted_text"][:500])
        print("...")
    else:
        print(f"Error: {result['error']}")


async def example_summarize_pdf():
    """Example: Summarize a PDF document."""
    print("\n=== PDF Summarization Example ===\n")

    # Setup
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your-api-key-here":
        print("Error: Please set OPENAI_API_KEY in .env file")
        return

    llm_provider = OpenAILLMProvider(api_key=api_key)
    orchestrator = ToolRegistry.create_orchestrator(llm_provider)

    # Example PDF (replace with your PDF)
    pdf_path = "ai_tool_invoke/examples/sample.pdf"

    print(f"Summarizing PDF: {pdf_path}")

    result = await orchestrator.execute_tool(
        "summarize_pdf",
        source=pdf_path,
        chunk_size=2000,
    )

    if result["success"]:
        data = result["data"]
        print(f"\nDocument Summary ({data['num_chunks']} chunks):")
        print("-" * 60)
        print(data["final_summary"])
        print("-" * 60)

        print(f"\nMetadata:")
        print(f"  Pages: {result['metadata']['num_pages']}")
        print(f"  Chunks: {result['metadata']['total_chunks']}")
    else:
        print(f"Error: {result['error']}")


async def example_summarize_pdf_from_url():
    """Example: Summarize a PDF from a URL."""
    print("\n=== PDF URL Summarization Example ===\n")

    # Setup
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your-api-key-here":
        print("Error: Please set OPENAI_API_KEY in .env file")
        return

    llm_provider = OpenAILLMProvider(api_key=api_key)
    orchestrator = ToolRegistry.create_orchestrator(llm_provider)

    # Example: A publicly accessible PDF URL
    pdf_url = "https://example.com/sample.pdf"  # Replace with real URL

    print(f"Summarizing PDF from URL: {pdf_url}")

    result = await orchestrator.execute_tool(
        "summarize_pdf",
        source=pdf_url,
        chunk_size=2000,
    )

    if result["success"]:
        print("\nSummary:")
        print(result["data"]["final_summary"])
    else:
        print(f"Error: {result['error']}")


async def example_pdf_with_language_detection():
    """Example: Extract PDF and detect its language."""
    print("\n=== PDF Language Detection Example ===\n")

    # Setup
    api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")
    llm_provider = OpenAILLMProvider(api_key=api_key)
    orchestrator = ToolRegistry.create_orchestrator(llm_provider)

    pdf_path = "ai_tool_invoke/examples/sample.pdf"

    # Step 1: Extract text
    print("Step 1: Extracting text...")
    extract_result = await orchestrator.execute_tool(
        "extract_pdf_text",
        source=pdf_path,
    )

    if not extract_result["success"]:
        print(f"Error: {extract_result['error']}")
        return

    extracted_text = extract_result["data"]["extracted_text"]

    # Step 2: Detect language
    print("Step 2: Detecting language...")
    lang_result = await orchestrator.execute_tool(
        "detect_language",
        text=extracted_text[:1000],  # Use first 1000 chars
    )

    if lang_result["success"]:
        language = lang_result["data"]["language"]
        print(f"\nDetected language: {language}")
        print(f"Pages: {extract_result['data']['num_pages']}")
    else:
        print(f"Error: {lang_result['error']}")


async def main():
    """Run PDF examples."""
    print("=" * 60)
    print("AI Tool Invocation - PDF Summarization Examples")
    print("=" * 60)

    # Note about sample PDFs
    print("\nNote: These examples use 'sample.pdf'")
    print("Replace with your own PDF file path for testing.\n")

    try:
        # Examples that work without API key
        await example_extract_pdf_text()
        await example_pdf_with_language_detection()

        # Examples that require API key
        if os.getenv("OPENAI_API_KEY") and os.getenv("OPENAI_API_KEY") != "your-api-key-here":
            await example_summarize_pdf()
            # await example_summarize_pdf_from_url()  # Uncomment with valid URL
        else:
            print("\n=== Skipping summarization examples (no API key) ===")

    except Exception as e:
        print(f"\nError: {e}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
