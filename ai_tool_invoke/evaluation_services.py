"""
Evaluation services for LLM responses.
Implements similarity metrics and hallucination detection.
"""

from typing import Any, Dict
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from difflib import SequenceMatcher
from ai_tool_invoke.interfaces import (
    IResponseEvaluator,
    IHallucinationChecker,
    ILLMProvider,
)


class ResponseEvaluator(IResponseEvaluator):
    """
    Evaluates LLM responses against ground truth.
    Calculates cosine similarity, lexical similarity, and conciseness.
    Single Responsibility: Response evaluation only.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer()

    def evaluate(self, ground_truth: str, response: str) -> Dict[str, Any]:
        """
        Evaluate response against ground truth.

        Args:
            ground_truth: The expected/correct response
            response: The actual LLM response

        Returns:
            Dict with similarity scores and conciseness metrics
        """
        if not ground_truth or not response:
            return {
                "success": False,
                "error": "Both ground_truth and response must be non-empty",
            }

        try:
            # Calculate Cosine Similarity (semantic similarity)
            cosine_sim = self._calculate_cosine_similarity(
                ground_truth, response
            )

            # Calculate Lexical Similarity (word overlap)
            lexical_sim = self._calculate_lexical_similarity(
                ground_truth, response
            )

            # Calculate Answer Conciseness
            conciseness = self._calculate_conciseness(ground_truth, response)

            return {
                "success": True,
                "metrics": {
                    "cosine_similarity": round(cosine_sim, 4),
                    "lexical_similarity": round(lexical_sim, 4),
                    "answer_conciseness": round(conciseness, 4),
                },
                "interpretation": {
                    "cosine_similarity": self._interpret_cosine(cosine_sim),
                    "lexical_similarity": self._interpret_lexical(lexical_sim),
                    "conciseness": self._interpret_conciseness(conciseness),
                },
                "metadata": {
                    "ground_truth_length": len(ground_truth),
                    "response_length": len(response),
                    "ground_truth_words": len(ground_truth.split()),
                    "response_words": len(response.split()),
                },
            }

        except Exception as e:
            return {
                "success": False,
                "error": f"Evaluation failed: {str(e)}",
            }

    def _calculate_cosine_similarity(
        self, ground_truth: str, response: str
    ) -> float:
        """
        Calculate cosine similarity using TF-IDF vectors.
        Measures semantic similarity between texts.
        """
        try:
            # Create TF-IDF vectors
            vectors = self.vectorizer.fit_transform([ground_truth, response])
            # Calculate cosine similarity
            similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
            return float(similarity)
        except Exception:
            # Fallback for very short texts
            return 1.0 if ground_truth.lower() == response.lower() else 0.0

    def _calculate_lexical_similarity(
        self, ground_truth: str, response: str
    ) -> float:
        """
        Calculate lexical similarity using SequenceMatcher.
        Measures word-level overlap and order.
        """
        # Tokenize and normalize
        gt_words = set(ground_truth.lower().split())
        resp_words = set(response.lower().split())

        # Calculate Jaccard similarity (intersection over union)
        if not gt_words and not resp_words:
            return 1.0
        if not gt_words or not resp_words:
            return 0.0

        intersection = len(gt_words.intersection(resp_words))
        union = len(gt_words.union(resp_words))

        return intersection / union if union > 0 else 0.0

    def _calculate_conciseness(self, ground_truth: str, response: str) -> float:
        """
        Calculate answer conciseness.
        Penalizes responses that are much longer or shorter than ground truth.

        Score ranges from 0 to 1:
        - 1.0: Perfect length match
        - <1.0: Penalized for length difference
        """
        gt_length = len(ground_truth.split())
        resp_length = len(response.split())

        if gt_length == 0 and resp_length == 0:
            return 1.0
        if gt_length == 0 or resp_length == 0:
            return 0.0

        # Calculate length ratio
        ratio = min(gt_length, resp_length) / max(gt_length, resp_length)

        # Conciseness score: 1.0 if same length, decreases with difference
        return ratio

    def _interpret_cosine(self, score: float) -> str:
        """Interpret cosine similarity score."""
        if score >= 0.8:
            return "Very high semantic similarity"
        elif score >= 0.6:
            return "High semantic similarity"
        elif score >= 0.4:
            return "Moderate semantic similarity"
        elif score >= 0.2:
            return "Low semantic similarity"
        else:
            return "Very low semantic similarity"

    def _interpret_lexical(self, score: float) -> str:
        """Interpret lexical similarity score."""
        if score >= 0.8:
            return "Very high word overlap"
        elif score >= 0.6:
            return "High word overlap"
        elif score >= 0.4:
            return "Moderate word overlap"
        elif score >= 0.2:
            return "Low word overlap"
        else:
            return "Very low word overlap"

    def _interpret_conciseness(self, score: float) -> str:
        """Interpret conciseness score."""
        if score >= 0.9:
            return "Excellent length match"
        elif score >= 0.7:
            return "Good length match"
        elif score >= 0.5:
            return "Acceptable length match"
        else:
            return "Poor length match - response too verbose or too brief"


class HallucinationChecker(IHallucinationChecker):
    """
    Checks for hallucinations in LLM responses using another LLM.
    Dependency Inversion: Depends on ILLMProvider abstraction.
    Single Responsibility: Hallucination detection only.
    """

    SYSTEM_PROMPT = """You are a precise fact-checker. Your task is to identify if the response contains ANY information that is not present or cannot be inferred from the ground truth.

Instructions:
1. Compare the response against the ground truth carefully
2. Identify any claims, facts, or details in the response that are NOT in the ground truth
3. Be strict: even minor additions count as hallucinations
4. Return a structured analysis

Response format:
{
    "has_hallucination": true/false,
    "confidence": 0.0-1.0,
    "hallucinated_content": ["list", "of", "hallucinated", "items"],
    "explanation": "Brief explanation"
}

Only return valid JSON, no other text."""

    def __init__(self, llm_provider: ILLMProvider):
        self.llm_provider = llm_provider

    async def check(self, ground_truth: str, response: str) -> Dict[str, Any]:
        """
        Check if response contains hallucinations.

        Args:
            ground_truth: The source of truth
            response: The response to check

        Returns:
            Dict with hallucination detection results
        """
        if not ground_truth or not response:
            return {
                "success": False,
                "error": "Both ground_truth and response must be non-empty",
            }

        try:
            # Create user prompt with ground truth and response
            user_prompt = f"""Ground Truth:
{ground_truth}

Response to Check:
{response}

Analyze if the response contains any information not present in the ground truth."""

            # Get LLM analysis
            llm_response = await self.llm_provider.complete(
                system_prompt=self.SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )

            # Parse LLM response
            # Extract JSON from response
            json_start = llm_response.find("{")
            json_end = llm_response.rfind("}") + 1

            if json_start == -1 or json_end == 0:
                # Fallback: simple heuristic check
                return self._heuristic_check(ground_truth, response)

            json_str = llm_response[json_start:json_end]
            analysis = json.loads(json_str)

            return {
                "success": True,
                "has_hallucination": analysis.get("has_hallucination", False),
                "confidence": analysis.get("confidence", 0.0),
                "hallucinated_content": analysis.get("hallucinated_content", []),
                "explanation": analysis.get("explanation", ""),
                "metadata": {
                    "ground_truth_length": len(ground_truth),
                    "response_length": len(response),
                    "llm_raw_response": llm_response,
                },
            }

        except json.JSONDecodeError:
            # Fallback to heuristic check
            return self._heuristic_check(ground_truth, response)
        except Exception as e:
            return {
                "success": False,
                "error": f"Hallucination check failed: {str(e)}",
            }

    def _heuristic_check(
        self, ground_truth: str, response: str
    ) -> Dict[str, Any]:
        """
        Fallback heuristic-based hallucination check.
        Checks if response contains words/phrases not in ground truth.
        """
        # Normalize texts
        gt_lower = ground_truth.lower()
        resp_lower = response.lower()

        # Get words from response not in ground truth
        gt_words = set(gt_lower.split())
        resp_words = set(resp_lower.split())

        # Words in response but not in ground truth
        extra_words = resp_words - gt_words

        # Filter out common words (simple approach)
        common_words = {
            "the",
            "a",
            "an",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "will",
            "would",
            "could",
            "should",
            "may",
            "might",
            "can",
            "of",
            "in",
            "on",
            "at",
            "to",
            "for",
            "with",
            "by",
            "from",
            "and",
            "or",
            "but",
            "not",
            "this",
            "that",
            "these",
            "those",
        }

        extra_words = extra_words - common_words

        # Calculate hallucination score
        has_hallucination = len(extra_words) > len(resp_words) * 0.1

        return {
            "success": True,
            "has_hallucination": has_hallucination,
            "confidence": 0.6,  # Lower confidence for heuristic
            "hallucinated_content": list(extra_words)[:10],  # Top 10
            "explanation": f"Heuristic check: Found {len(extra_words)} potentially hallucinated words",
            "metadata": {
                "method": "heuristic_fallback",
                "extra_words_count": len(extra_words),
                "total_response_words": len(resp_words),
            },
        }
