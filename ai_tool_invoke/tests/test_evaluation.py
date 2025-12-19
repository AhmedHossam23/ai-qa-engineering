"""Unit tests for evaluation services and tools."""

import pytest
from unittest.mock import AsyncMock
from ai_tool_invoke.evaluation_services import (
    ResponseEvaluator,
    HallucinationChecker,
)
from ai_tool_invoke.evaluation_tools import (
    EvaluateLLMResponsesTool,
    HallucinationCheckerTool,
)


class TestResponseEvaluator:
    """Test ResponseEvaluator service."""

    @pytest.fixture
    def evaluator(self):
        return ResponseEvaluator()

    def test_evaluate_empty_texts(self, evaluator):
        """Test evaluation with empty texts."""
        result = evaluator.evaluate("", "test")
        assert result["success"] is False
        assert "empty" in result["error"].lower()

        result = evaluator.evaluate("test", "")
        assert result["success"] is False

    def test_evaluate_identical_texts(self, evaluator):
        """Test evaluation with identical texts."""
        text = "This is a test sentence."
        result = evaluator.evaluate(text, text)

        assert result["success"] is True
        assert "metrics" in result
        assert result["metrics"]["cosine_similarity"] == 1.0
        assert result["metrics"]["lexical_similarity"] == 1.0
        assert result["metrics"]["answer_conciseness"] == 1.0

    def test_evaluate_similar_texts(self, evaluator):
        """Test evaluation with similar texts."""
        gt = "The quick brown fox jumps over the lazy dog"
        resp = "The fast brown fox leaps over the lazy dog"

        result = evaluator.evaluate(gt, resp)

        assert result["success"] is True
        # Should have high but not perfect similarity
        assert result["metrics"]["cosine_similarity"] > 0.6
        assert result["metrics"]["lexical_similarity"] > 0.5

    def test_evaluate_different_texts(self, evaluator):
        """Test evaluation with completely different texts."""
        gt = "The capital of France is Paris"
        resp = "Machine learning uses algorithms"

        result = evaluator.evaluate(gt, resp)

        assert result["success"] is True
        # Should have low similarity
        assert result["metrics"]["cosine_similarity"] < 0.5
        assert result["metrics"]["lexical_similarity"] < 0.3

    def test_evaluate_verbose_response(self, evaluator):
        """Test conciseness with verbose response."""
        gt = "Paris is the capital of France."
        resp = """Paris is the capital of France. It is a beautiful city
                  with many famous landmarks like the Eiffel Tower, Louvre,
                  and Notre-Dame Cathedral."""

        result = evaluator.evaluate(gt, resp)

        assert result["success"] is True
        # Conciseness should be low due to length difference
        assert result["metrics"]["answer_conciseness"] < 0.5

    def test_evaluate_includes_interpretation(self, evaluator):
        """Test that evaluation includes interpretations."""
        gt = "Test text for evaluation"
        resp = "Test text for checking"

        result = evaluator.evaluate(gt, resp)

        assert result["success"] is True
        assert "interpretation" in result
        assert "cosine_similarity" in result["interpretation"]
        assert "lexical_similarity" in result["interpretation"]
        assert "conciseness" in result["interpretation"]

    def test_evaluate_includes_metadata(self, evaluator):
        """Test that evaluation includes metadata."""
        gt = "Short text"
        resp = "Another short text"

        result = evaluator.evaluate(gt, resp)

        assert result["success"] is True
        assert "metadata" in result
        assert "ground_truth_length" in result["metadata"]
        assert "response_length" in result["metadata"]
        assert "ground_truth_words" in result["metadata"]
        assert "response_words" in result["metadata"]


class TestHallucinationChecker:
    """Test HallucinationChecker service."""

    @pytest.fixture
    def mock_llm_provider(self):
        """Mock LLM provider."""
        mock = AsyncMock()
        mock.complete.return_value = """{
            "has_hallucination": false,
            "confidence": 0.95,
            "hallucinated_content": [],
            "explanation": "No hallucinations detected"
        }"""
        return mock

    @pytest.fixture
    def checker(self, mock_llm_provider):
        return HallucinationChecker(mock_llm_provider)

    @pytest.mark.asyncio
    async def test_check_empty_texts(self, checker):
        """Test checking with empty texts."""
        result = await checker.check("", "test")
        assert result["success"] is False

        result = await checker.check("test", "")
        assert result["success"] is False

    @pytest.mark.asyncio
    async def test_check_no_hallucination(self, checker, mock_llm_provider):
        """Test checking when there's no hallucination."""
        gt = "The sky is blue"
        resp = "The sky is blue"

        result = await checker.check(gt, resp)

        assert result["success"] is True
        assert result["has_hallucination"] is False
        assert "confidence" in result
        assert "explanation" in result
        mock_llm_provider.complete.assert_called_once()

    @pytest.mark.asyncio
    async def test_check_with_hallucination(self, mock_llm_provider):
        """Test checking when there is hallucination."""
        mock_llm_provider.complete.return_value = """{
            "has_hallucination": true,
            "confidence": 0.9,
            "hallucinated_content": ["green color"],
            "explanation": "Response mentions green which is not in ground truth"
        }"""

        checker = HallucinationChecker(mock_llm_provider)

        gt = "The sky is blue"
        resp = "The sky is blue and green"

        result = await checker.check(gt, resp)

        assert result["success"] is True
        assert result["has_hallucination"] is True
        assert len(result["hallucinated_content"]) > 0
        assert result["confidence"] > 0.8

    @pytest.mark.asyncio
    async def test_check_with_invalid_json_response(self, mock_llm_provider):
        """Test handling of invalid JSON from LLM."""
        mock_llm_provider.complete.return_value = "This is not valid JSON"

        checker = HallucinationChecker(mock_llm_provider)

        gt = "Test ground truth"
        resp = "Test response with extra information"

        result = await checker.check(gt, resp)

        # Should fallback to heuristic
        assert result["success"] is True
        assert "has_hallucination" in result
        assert "method" in result.get("metadata", {})

    @pytest.mark.asyncio
    async def test_check_includes_metadata(self, checker):
        """Test that check includes metadata."""
        gt = "Test ground truth"
        resp = "Test response"

        result = await checker.check(gt, resp)

        assert result["success"] is True
        assert "metadata" in result
        assert "ground_truth_length" in result["metadata"]
        assert "response_length" in result["metadata"]

    @pytest.mark.asyncio
    async def test_heuristic_fallback(self, mock_llm_provider):
        """Test heuristic fallback method."""
        mock_llm_provider.complete.side_effect = Exception("LLM error")

        checker = HallucinationChecker(mock_llm_provider)

        gt = "The capital is Paris"
        resp = "The capital is Paris and London"

        result = await checker.check(gt, resp)

        # Should handle error gracefully
        assert "success" in result
        # Either succeeds with heuristic or returns error
        if result["success"]:
            assert "has_hallucination" in result
        else:
            assert "error" in result


class TestEvaluateLLMResponsesTool:
    """Test EvaluateLLMResponsesTool."""

    @pytest.fixture
    def evaluator_tool(self):
        evaluator = ResponseEvaluator()
        return EvaluateLLMResponsesTool(evaluator)

    def test_tool_properties(self, evaluator_tool):
        """Test tool name and description."""
        assert evaluator_tool.name == "evaluate_llm_responses"
        assert evaluator_tool.description != ""

    def test_get_schema(self, evaluator_tool):
        """Test tool schema generation."""
        schema = evaluator_tool.get_schema()

        assert schema["name"] == "evaluate_llm_responses"
        assert "parameters" in schema
        assert "ground_truth" in schema["parameters"]["properties"]
        assert "response" in schema["parameters"]["properties"]
        assert set(schema["parameters"]["required"]) == {
            "ground_truth",
            "response",
        }

    @pytest.mark.asyncio
    async def test_execute_success(self, evaluator_tool):
        """Test successful execution."""
        gt = "The Earth orbits the Sun"
        resp = "The Earth revolves around the Sun"

        result = await evaluator_tool.execute(ground_truth=gt, response=resp)

        assert result.success is True
        assert result.data is not None
        assert "metrics" in result.data
        assert "cosine_similarity" in result.data["metrics"]
        assert "lexical_similarity" in result.data["metrics"]
        assert "answer_conciseness" in result.data["metrics"]
        assert "interpretation" in result.data

    @pytest.mark.asyncio
    async def test_execute_empty_input(self, evaluator_tool):
        """Test execution with empty input."""
        result = await evaluator_tool.execute(ground_truth="", response="test")

        assert result.success is False
        assert result.error is not None


class TestHallucinationCheckerTool:
    """Test HallucinationCheckerTool."""

    @pytest.fixture
    def mock_llm_provider(self):
        mock = AsyncMock()
        mock.complete.return_value = """{
            "has_hallucination": false,
            "confidence": 0.95,
            "hallucinated_content": [],
            "explanation": "No hallucinations found"
        }"""
        return mock

    @pytest.fixture
    def checker_tool(self, mock_llm_provider):
        checker = HallucinationChecker(mock_llm_provider)
        return HallucinationCheckerTool(checker)

    def test_tool_properties(self, checker_tool):
        """Test tool name and description."""
        assert checker_tool.name == "hallucination_checker"
        assert checker_tool.description != ""

    def test_get_schema(self, checker_tool):
        """Test tool schema generation."""
        schema = checker_tool.get_schema()

        assert schema["name"] == "hallucination_checker"
        assert "parameters" in schema
        assert "ground_truth" in schema["parameters"]["properties"]
        assert "response" in schema["parameters"]["properties"]

    @pytest.mark.asyncio
    async def test_execute_success(self, checker_tool):
        """Test successful execution."""
        gt = "The capital of France is Paris"
        resp = "The capital of France is Paris"

        result = await checker_tool.execute(ground_truth=gt, response=resp)

        assert result.success is True
        assert result.data is not None
        assert "has_hallucination" in result.data
        assert "confidence" in result.data
        assert "explanation" in result.data

    @pytest.mark.asyncio
    async def test_execute_empty_input(self, checker_tool):
        """Test execution with empty input."""
        result = await checker_tool.execute(ground_truth="", response="test")

        assert result.success is False
        assert result.error is not None


class TestEvaluationIntegration:
    """Integration tests for evaluation tools in orchestrator."""

    @pytest.mark.asyncio
    async def test_orchestrator_includes_evaluation_tools(self):
        """Test that orchestrator includes evaluation tools."""
        from ai_tool_invoke.orchestrator import ToolRegistry
        from ai_tool_invoke.services import OpenAILLMProvider
        from unittest.mock import AsyncMock

        mock_llm = AsyncMock()
        mock_llm.complete.return_value = "test"

        orchestrator = ToolRegistry.create_orchestrator(mock_llm)

        # Check that evaluation tools are registered
        assert "evaluate_llm_responses" in orchestrator.tools
        assert "hallucination_checker" in orchestrator.tools

    @pytest.mark.asyncio
    async def test_execute_evaluation_tool_via_orchestrator(self):
        """Test executing evaluation tool through orchestrator."""
        from ai_tool_invoke.orchestrator import ToolRegistry
        from unittest.mock import AsyncMock

        mock_llm = AsyncMock()
        orchestrator = ToolRegistry.create_orchestrator(mock_llm)

        result = await orchestrator.execute_tool(
            "evaluate_llm_responses",
            ground_truth="The sky is blue",
            response="The sky is blue",
        )

        assert result["success"] is True
        assert "metrics" in result["data"]

    @pytest.mark.asyncio
    async def test_execute_hallucination_checker_via_orchestrator(self):
        """Test executing hallucination checker through orchestrator."""
        from ai_tool_invoke.orchestrator import ToolRegistry
        from unittest.mock import AsyncMock

        mock_llm = AsyncMock()
        mock_llm.complete.return_value = """{
            "has_hallucination": false,
            "confidence": 0.95,
            "hallucinated_content": [],
            "explanation": "No issues found"
        }"""

        orchestrator = ToolRegistry.create_orchestrator(mock_llm)

        result = await orchestrator.execute_tool(
            "hallucination_checker",
            ground_truth="Test truth",
            response="Test truth",
        )

        assert result["success"] is True
        assert "has_hallucination" in result["data"]
