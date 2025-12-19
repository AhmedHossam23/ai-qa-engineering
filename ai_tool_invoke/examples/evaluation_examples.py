"""
Evaluation Tools Examples

Demonstrates how to evaluate LLM responses using similarity metrics
and hallucination detection.
"""

import asyncio
import os
from dotenv import load_dotenv

from ai_tool_invoke.services import OpenAILLMProvider
from ai_tool_invoke.orchestrator import ToolRegistry

load_dotenv()


async def example_evaluate_responses():
    """Example: Evaluate LLM responses against ground truth."""
    print("\n=== Response Evaluation Example ===\n")

    # Setup
    api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")
    llm_provider = OpenAILLMProvider(api_key=api_key)
    orchestrator = ToolRegistry.create_orchestrator(llm_provider)

    # Test cases with different similarity levels
    test_cases = [
        {
            "name": "Perfect Match",
            "ground_truth": "The capital of France is Paris",
            "response": "The capital of France is Paris",
        },
        {
            "name": "Paraphrased",
            "ground_truth": "The capital of France is Paris",
            "response": "Paris is the capital city of France",
        },
        {
            "name": "Too Verbose",
            "ground_truth": "The capital of France is Paris",
            "response": "The capital of France is Paris, which is also known as the City of Light, famous for its culture, art, and the Eiffel Tower",
        },
        {
            "name": "Different Content",
            "ground_truth": "The capital of France is Paris",
            "response": "The capital of Germany is Berlin",
        },
    ]

    for test_case in test_cases:
        print(f"\nTest: {test_case['name']}")
        print(f"Ground Truth: {test_case['ground_truth']}")
        print(f"Response: {test_case['response']}")

        result = await orchestrator.execute_tool(
            "evaluate_llm_responses",
            ground_truth=test_case["ground_truth"],
            response=test_case["response"],
        )

        if result["success"]:
            metrics = result["data"]["metrics"]
            interp = result["data"]["interpretation"]

            print(f"\nMetrics:")
            print(
                f"  Cosine Similarity: {metrics['cosine_similarity']:.2f} - {interp['cosine_similarity']}"
            )
            print(
                f"  Lexical Similarity: {metrics['lexical_similarity']:.2f} - {interp['lexical_similarity']}"
            )
            print(
                f"  Answer Conciseness: {metrics['answer_conciseness']:.2f} - {interp['conciseness']}"
            )
        else:
            print(f"Error: {result['error']}")

        print("-" * 60)


async def example_check_hallucinations():
    """Example: Check for hallucinations in responses."""
    print("\n\n=== Hallucination Detection Example ===\n")

    # Setup
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your-api-key-here":
        print("Skipping hallucination check - requires OpenAI API key")
        return

    llm_provider = OpenAILLMProvider(api_key=api_key)
    orchestrator = ToolRegistry.create_orchestrator(llm_provider)

    # Test cases
    test_cases = [
        {
            "name": "No Hallucination",
            "ground_truth": "The Earth orbits around the Sun",
            "response": "The Earth orbits around the Sun",
        },
        {
            "name": "Added Information",
            "ground_truth": "Paris is the capital of France",
            "response": "Paris is the capital of France and has a population of 2.2 million",
        },
        {
            "name": "False Information",
            "ground_truth": "Water boils at 100 degrees Celsius",
            "response": "Water boils at 90 degrees Celsius",
        },
    ]

    for test_case in test_cases:
        print(f"\nTest: {test_case['name']}")
        print(f"Ground Truth: {test_case['ground_truth']}")
        print(f"Response: {test_case['response']}")

        result = await orchestrator.execute_tool(
            "hallucination_checker",
            ground_truth=test_case["ground_truth"],
            response=test_case["response"],
        )

        if result["success"]:
            data = result["data"]
            print(f"\nHas Hallucination: {data['has_hallucination']}")
            print(f"Confidence: {data['confidence']:.2f}")

            if data["has_hallucination"] and data["hallucinated_content"]:
                print(f"Hallucinated Content: {', '.join(data['hallucinated_content'][:5])}")

            print(f"Explanation: {data['explanation']}")
        else:
            print(f"Error: {result['error']}")

        print("-" * 60)


async def example_compare_model_outputs():
    """Example: Compare outputs from different models or prompts."""
    print("\n\n=== Model Comparison Example ===\n")

    # Setup
    api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")
    llm_provider = OpenAILLMProvider(api_key=api_key)
    orchestrator = ToolRegistry.create_orchestrator(llm_provider)

    ground_truth = """Machine learning is a subset of artificial intelligence that
    focuses on the development of algorithms that can learn from and make predictions
    on data."""

    # Simulated outputs from different models
    model_outputs = {
        "Model A": """Machine learning is part of AI. It involves algorithms that
        learn from data and make predictions.""",
        "Model B": """ML is a subset of AI focusing on algorithms learning from data
        to make predictions and decisions.""",
        "Model C": """Machine learning, a branch of artificial intelligence, develops
        algorithms capable of learning from data and generating predictions based on
        that data.""",
    }

    print(f"Ground Truth: {ground_truth}\n")

    results = []
    for model_name, output in model_outputs.items():
        print(f"\n{model_name} Output:")
        print(f"{output}")

        result = await orchestrator.execute_tool(
            "evaluate_llm_responses",
            ground_truth=ground_truth,
            response=output,
        )

        if result["success"]:
            metrics = result["data"]["metrics"]
            results.append(
                {
                    "model": model_name,
                    "cosine": metrics["cosine_similarity"],
                    "lexical": metrics["lexical_similarity"],
                    "conciseness": metrics["answer_conciseness"],
                    "avg": (
                        metrics["cosine_similarity"]
                        + metrics["lexical_similarity"]
                        + metrics["answer_conciseness"]
                    )
                    / 3,
                }
            )

            print(f"\nScores:")
            print(f"  Cosine: {metrics['cosine_similarity']:.3f}")
            print(f"  Lexical: {metrics['lexical_similarity']:.3f}")
            print(f"  Conciseness: {metrics['answer_conciseness']:.3f}")

    # Rank models
    if results:
        print("\n" + "=" * 60)
        print("Model Rankings (by average score):")
        print("=" * 60)

        results.sort(key=lambda x: x["avg"], reverse=True)
        for i, r in enumerate(results, 1):
            print(
                f"{i}. {r['model']}: Average Score = {r['avg']:.3f} "
                f"(Cosine: {r['cosine']:.3f}, Lexical: {r['lexical']:.3f}, "
                f"Conciseness: {r['conciseness']:.3f})"
            )


async def example_llm_driven_evaluation():
    """Example: Let LLM choose evaluation tool based on user intent."""
    print("\n\n=== LLM-Driven Evaluation Example ===\n")

    # Setup
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your-api-key-here":
        print("Skipping LLM-driven evaluation - requires OpenAI API key")
        return

    llm_provider = OpenAILLMProvider(api_key=api_key)
    orchestrator = ToolRegistry.create_orchestrator(llm_provider)

    # User prompts that should trigger evaluation tools
    prompts = [
        "Compare this response 'The sky is blue' against the ground truth 'The sky is blue'",
        "Check if 'Paris has 10 million people' contains hallucinated info when the truth is 'Paris is in France'",
    ]

    for prompt in prompts:
        print(f"\nUser: {prompt}")

        result = await orchestrator.invoke_from_prompt(prompt)

        if result["success"]:
            tool_call = result["tool_call"]
            print(f"Tool selected: {tool_call['tool_name']}")
            print(f"Reasoning: {tool_call['reasoning']}")

            if "execution" in result and result["execution"]["success"]:
                print(f"\nResult Summary:")
                data = result["execution"]["data"]

                if "metrics" in data:
                    # Evaluation result
                    print(f"  Similarity: {data['metrics']['cosine_similarity']:.2f}")
                elif "has_hallucination" in data:
                    # Hallucination check result
                    print(f"  Has Hallucination: {data['has_hallucination']}")
        else:
            print(f"Error: {result['error']}")

        print("-" * 60)


async def main():
    """Run all evaluation examples."""
    print("=" * 60)
    print("AI Tool Invocation - Evaluation Tools Examples")
    print("=" * 60)

    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\nWarning: OPENAI_API_KEY not set in environment.")
        print("Some examples may not work correctly.")
        print("Create a .env file with: OPENAI_API_KEY=your-key-here\n")

    try:
        # Run examples
        await example_evaluate_responses()

        # These require valid OpenAI API key
        if (
            os.getenv("OPENAI_API_KEY")
            and os.getenv("OPENAI_API_KEY") != "your-api-key-here"
        ):
            await example_check_hallucinations()
            await example_compare_model_outputs()
            await example_llm_driven_evaluation()
        else:
            print("\n=== Skipping LLM-dependent examples (no API key) ===")

    except Exception as e:
        print(f"\nError running examples: {e}")
        import traceback

        traceback.print_exc()

    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
