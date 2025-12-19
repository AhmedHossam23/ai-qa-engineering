"""
Evaluation tool implementations for LLM response quality assessment.
"""

from typing import Any, Dict
from ai_tool_invoke.interfaces import ITool, ToolResult, IResponseEvaluator, IHallucinationChecker


class EvaluateLLMResponsesTool(ITool):
    """
    Tool for evaluating LLM responses against ground truth.
    Calculates cosine similarity, lexical similarity, and answer conciseness.
    Dependency Inversion: Depends on IResponseEvaluator interface.
    """

    def __init__(self, evaluator: IResponseEvaluator):
        self.evaluator = evaluator

    @property
    def name(self) -> str:
        return "evaluate_llm_responses"

    @property
    def description(self) -> str:
        return "Evaluates an LLM response against ground truth using multiple similarity metrics"

    def get_schema(self) -> Dict[str, Any]:
        """Return JSON schema for LLM function calling."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    "ground_truth": {
                        "type": "string",
                        "description": "The expected/correct response to compare against",
                    },
                    "response": {
                        "type": "string",
                        "description": "The actual LLM response to evaluate",
                    },
                },
                "required": ["ground_truth", "response"],
            },
        }

    async def execute(self, ground_truth: str, response: str) -> ToolResult:
        """Execute response evaluation."""
        result = self.evaluator.evaluate(ground_truth, response)

        return ToolResult(
            success=result.get("success", False),
            data={
                "metrics": result.get("metrics", {}),
                "interpretation": result.get("interpretation", {}),
                "metadata": result.get("metadata", {}),
            }
            if result.get("success")
            else None,
            error=result.get("error"),
            metadata={
                "evaluation_type": "similarity_and_conciseness",
            },
        )


class HallucinationCheckerTool(ITool):
    """
    Tool for detecting hallucinations in LLM responses.
    Uses an LLM to identify information not present in ground truth.
    Dependency Inversion: Depends on IHallucinationChecker interface.
    """

    def __init__(self, checker: IHallucinationChecker):
        self.checker = checker

    @property
    def name(self) -> str:
        return "hallucination_checker"

    @property
    def description(self) -> str:
        return "Checks if an LLM response contains hallucinated information not present in the ground truth"

    def get_schema(self) -> Dict[str, Any]:
        """Return JSON schema for LLM function calling."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    "ground_truth": {
                        "type": "string",
                        "description": "The source of truth containing verified information",
                    },
                    "response": {
                        "type": "string",
                        "description": "The LLM response to check for hallucinations",
                    },
                },
                "required": ["ground_truth", "response"],
            },
        }

    async def execute(self, ground_truth: str, response: str) -> ToolResult:
        """Execute hallucination checking."""
        result = await self.checker.check(ground_truth, response)

        return ToolResult(
            success=result.get("success", False),
            data={
                "has_hallucination": result.get("has_hallucination", False),
                "confidence": result.get("confidence", 0.0),
                "hallucinated_content": result.get("hallucinated_content", []),
                "explanation": result.get("explanation", ""),
            }
            if result.get("success")
            else None,
            error=result.get("error"),
            metadata=result.get("metadata", {}),
        )
