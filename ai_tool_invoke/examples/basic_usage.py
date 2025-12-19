"""
Basic usage examples for the AI Tool Invocation system.

This demonstrates how to use individual tools and the orchestrator.
"""

import asyncio
import os
from dotenv import load_dotenv

from ai_tool_invoke.services import OpenAILLMProvider
from ai_tool_invoke.orchestrator import ToolRegistry

# Load environment variables
load_dotenv()


async def example_text_summarization():
    """Example: Summarize text using LLM."""
    print("\n=== Text Summarization Example ===\n")

    # Setup
    api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")
    llm_provider = OpenAILLMProvider(api_key=api_key)
    orchestrator = ToolRegistry.create_orchestrator(llm_provider)

    # Sample text to summarize
    text = """
    Artificial Intelligence (AI) has become one of the most transformative technologies
    of the 21st century. From healthcare to transportation, finance to entertainment,
    AI is revolutionizing how we live and work. Machine learning algorithms can now
    diagnose diseases, drive cars, predict market trends, and even create art.
    However, with great power comes great responsibility. Questions about AI ethics,
    bias, privacy, and the future of employment are critical discussions that society
    must address as we continue to integrate AI into our daily lives.
    """

    # Execute summarization
    result = await orchestrator.execute_tool(
        "summarize_text",
        text=text,
        max_length=50,
    )

    if result["success"]:
        print("Summary:", result["data"]["summary"])
        print("\nMetadata:", result["data"]["metadata"])
    else:
        print("Error:", result["error"])


async def example_language_detection():
    """Example: Detect language of text."""
    print("\n=== Language Detection Example ===\n")

    # Setup
    api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")
    llm_provider = OpenAILLMProvider(api_key=api_key)
    orchestrator = ToolRegistry.create_orchestrator(llm_provider)

    # Test different languages
    texts = {
        "English": "Hello, how are you today?",
        "Spanish": "Hola, ¿cómo estás hoy?",
        "French": "Bonjour, comment allez-vous aujourd'hui?",
        "German": "Hallo, wie geht es dir heute?",
    }

    for expected_lang, text in texts.items():
        result = await orchestrator.execute_tool("detect_language", text=text)

        if result["success"]:
            detected = result["data"]["language"]
            print(f"{expected_lang}: Detected as '{detected}'")
        else:
            print(f"Error detecting language: {result['error']}")


async def example_weather_fetching():
    """Example: Fetch weather data."""
    print("\n=== Weather Fetching Example ===\n")

    # Setup
    api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")
    weather_key = os.getenv("OPENWEATHER_API_KEY")  # Optional
    llm_provider = OpenAILLMProvider(api_key=api_key)
    orchestrator = ToolRegistry.create_orchestrator(
        llm_provider,
        weather_api_key=weather_key,
    )

    # Fetch weather for multiple cities
    cities = ["London", "Tokyo", "New York"]

    for city in cities:
        result = await orchestrator.execute_tool(
            "fetch_weather",
            city=city,
            units="metric",
        )

        if result["success"]:
            weather = result["data"]["weather"]
            print(f"\n{weather['city']}:")
            print(f"  Temperature: {weather['temperature']}°C")
            print(f"  Conditions: {weather['conditions']}")
            print(f"  Wind Speed: {weather['wind_speed']} m/s")
        else:
            print(f"Error fetching weather for {city}: {result['error']}")


async def example_exchange_rate():
    """Example: Fetch exchange rates."""
    print("\n=== Exchange Rate Example ===\n")

    # Setup
    api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")
    llm_provider = OpenAILLMProvider(api_key=api_key)
    orchestrator = ToolRegistry.create_orchestrator(llm_provider)

    # Fetch various exchange rates
    pairs = [
        ("USD", "EUR"),
        ("GBP", "USD"),
        ("EUR", "JPY"),
    ]

    for base, target in pairs:
        result = await orchestrator.execute_tool(
            "fetch_exchange_rate",
            base_currency=base,
            target_currency=target,
        )

        if result["success"]:
            rate_data = result["data"]["exchange_rate"]
            print(
                f"{rate_data['base']} → {rate_data['target']}: {rate_data['rate']:.4f}"
            )
        else:
            print(f"Error: {result['error']}")


async def example_llm_driven_invocation():
    """Example: Let LLM choose which tool to invoke based on user prompt."""
    print("\n=== LLM-Driven Tool Invocation Example ===\n")

    # Setup
    api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")
    llm_provider = OpenAILLMProvider(api_key=api_key)
    orchestrator = ToolRegistry.create_orchestrator(llm_provider)

    # User prompts that should trigger different tools
    prompts = [
        "What language is 'Buongiorno' in?",
        "What's the weather like in Paris?",
        "What's the exchange rate from USD to GBP?",
    ]

    for prompt in prompts:
        print(f"\nUser: {prompt}")

        result = await orchestrator.invoke_from_prompt(prompt)

        if result["success"]:
            tool_call = result["tool_call"]
            print(f"Tool selected: {tool_call['tool_name']}")
            print(f"Parameters: {tool_call['parameters']}")
            print(f"Reasoning: {tool_call['reasoning']}")

            if "execution" in result and result["execution"]["success"]:
                print(f"Result: {result['execution']['data']}")
        else:
            print(f"Error: {result['error']}")


async def main():
    """Run all examples."""
    print("=" * 60)
    print("AI Tool Invocation - Basic Usage Examples")
    print("=" * 60)

    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\nWarning: OPENAI_API_KEY not set in environment.")
        print("Some examples may not work correctly.")
        print("Create a .env file with: OPENAI_API_KEY=your-key-here\n")

    try:
        # Run examples
        await example_language_detection()
        await example_weather_fetching()
        await example_exchange_rate()

        # These require valid OpenAI API key
        if os.getenv("OPENAI_API_KEY") and os.getenv("OPENAI_API_KEY") != "your-api-key-here":
            await example_text_summarization()
            await example_llm_driven_invocation()
        else:
            print("\n=== Skipping LLM-dependent examples (no API key) ===")

    except Exception as e:
        print(f"\nError running examples: {e}")

    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
