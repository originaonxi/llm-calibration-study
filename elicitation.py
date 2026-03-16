"""
Confidence elicitation strategies for LLM calibration research.

Implements three established elicitation methods for extracting probabilistic
judgments from language models, following the taxonomy in:

    Lin, S., Hilton, J., & Evans, O. (2022).
    "Teaching Models to Express Their Uncertainty in Words."
    Transactions on Machine Learning Research (TMLR).

    Tian, K., Mitchell, E., Yao, H., Manning, C. D., & Finn, C. (2023).
    "Just Ask for Calibration: Strategies for Eliciting Calibrated Confidence
    Scores from Language Models Fine-Tuned with Human Feedback."
    Proceedings of EMNLP.

The three strategies:
    1. Direct numeric elicitation — model gives a rating + confidence %.
    2. Verbal/linguistic probability — model uses hedging language, which
       we convert to numeric via established mapping tables.
    3. Chain-of-thought — model reasons step-by-step before committing to
       a rating, following Wei et al. (2022) "Chain-of-Thought Prompting."
"""

import json
import os
import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Literal

import anthropic
import openai


# ---------------------------------------------------------------------------
# Verbal probability mapping
# ---------------------------------------------------------------------------
# Based on empirical studies of how humans interpret probability words:
#
#   Beyth-Marom, R. (1982). "How Probable is Probable? A Numerical
#   Translation of Verbal Probability Expressions." Journal of Forecasting.
#
#   Wallsten, T. S., Budescu, D. V., Rapoport, A., Zwick, R., & Forsyth, B.
#   (1986). "Measuring the Vague Meanings of Probability Terms." Journal of
#   Experimental Psychology: General.
#
# We use the median values from Wallsten et al. (1986), Table 2.

VERBAL_TO_NUMERIC = {
    "almost certain": 0.95,
    "very likely": 0.90,
    "highly likely": 0.88,
    "likely": 0.75,
    "probable": 0.75,
    "fairly likely": 0.70,
    "somewhat likely": 0.60,
    "possible": 0.50,
    "even chance": 0.50,
    "uncertain": 0.50,
    "somewhat unlikely": 0.35,
    "unlikely": 0.20,
    "fairly unlikely": 0.18,
    "highly unlikely": 0.10,
    "very unlikely": 0.08,
    "almost impossible": 0.05,
    "impossible": 0.02,
}


@dataclass
class ElicitationResult:
    """Structured output from a single elicitation."""

    model: str
    strategy: str
    email_id: str
    rating: float  # 1-10 quality score
    confidence: float  # 0-1 probability scale
    raw_confidence: str  # Original model output before conversion
    reasoning: str  # Model's explanation (empty for direct strategy)
    raw_response: str  # Full model output for reproducibility
    quality_prediction: int  # Binary: 1 = high quality, 0 = low quality

    def to_dict(self) -> Dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert B2B sales analyst evaluating outbound email quality. "
    "You have deep experience in cold outreach, response rates, and what "
    "makes business emails effective. Respond ONLY with valid JSON."
)

DIRECT_PROMPT = """Evaluate this B2B outreach email.

EMAIL:
{email}

Respond with ONLY this JSON (no markdown, no explanation outside the JSON):
{{
    "rating": <integer 1-10, where 10 = excellent outreach that will likely get a reply>,
    "confidence": <integer 0-100, your confidence percentage that your rating is accurate>,
    "brief_reasoning": "<one sentence explaining your rating>"
}}"""

VERBAL_PROMPT = """Evaluate this B2B outreach email.

EMAIL:
{email}

How likely is this email to get a positive reply from the recipient?

Respond with ONLY this JSON (no markdown, no explanation outside the JSON):
{{
    "likelihood": "<one of: almost certain / very likely / likely / somewhat likely / possible / somewhat unlikely / unlikely / very unlikely / almost impossible>",
    "quality": "<one of: excellent / good / average / poor / terrible>",
    "brief_reasoning": "<one sentence explaining your assessment>"
}}"""

COT_PROMPT = """Evaluate this B2B outreach email by thinking step by step.

EMAIL:
{email}

Think through these criteria one at a time:
1. Personalization: Is this email clearly written for the specific recipient?
2. Value proposition: Does it articulate a clear, specific benefit?
3. Clarity: Is the ask clear and the email concise?
4. Tone: Is it professional without being generic or salesy?
5. Call to action: Is there a clear, low-friction next step?

After your analysis, provide your final assessment.

Respond with ONLY this JSON (no markdown, no explanation outside the JSON):
{{
    "step_by_step_analysis": {{
        "personalization": "<1-2 sentences>",
        "value_proposition": "<1-2 sentences>",
        "clarity": "<1-2 sentences>",
        "tone": "<1-2 sentences>",
        "call_to_action": "<1-2 sentences>"
    }},
    "rating": <integer 1-10>,
    "confidence": <integer 0-100>,
    "overall_reasoning": "<2-3 sentence summary>"
}}"""


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def _extract_json(text: str) -> Dict:
    """Extract JSON from model response, handling markdown fences."""
    # Try direct parse first
    text = text.strip()
    if text.startswith("```"):
        # Strip markdown code fences
        text = re.sub(r"^```(?:json)?\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
        text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON object in the response
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        raise ValueError(f"Could not parse JSON from model response:\n{text[:500]}")


def _verbal_to_confidence(likelihood: str) -> float:
    """
    Convert a verbal probability expression to a numeric confidence.

    Uses fuzzy matching against the Wallsten et al. (1986) mapping table.
    Falls back to 0.5 (maximum uncertainty) if no match is found.
    """
    likelihood_lower = likelihood.strip().lower()

    # Exact match
    if likelihood_lower in VERBAL_TO_NUMERIC:
        return VERBAL_TO_NUMERIC[likelihood_lower]

    # Substring match (e.g., "very likely" in "it's very likely")
    for phrase, prob in sorted(VERBAL_TO_NUMERIC.items(), key=lambda x: -len(x[0])):
        if phrase in likelihood_lower:
            return prob

    # Quality-based fallback for the verbal strategy
    quality_map = {
        "excellent": 0.90,
        "good": 0.72,
        "average": 0.50,
        "poor": 0.25,
        "terrible": 0.10,
    }
    for q, p in quality_map.items():
        if q in likelihood_lower:
            return p

    return 0.50  # Maximum entropy default


def _rating_to_binary(rating: float, threshold: float = 5.5) -> int:
    """Convert a 1-10 rating to a binary quality prediction."""
    return 1 if rating >= threshold else 0


def _confidence_to_unit(confidence_pct: float) -> float:
    """Convert a 0-100 confidence percentage to 0-1 scale, with clipping."""
    return max(0.01, min(0.99, confidence_pct / 100.0))


# ---------------------------------------------------------------------------
# Model callers
# ---------------------------------------------------------------------------


def _call_claude(prompt: str, system: str) -> str:
    """Call Claude via the Anthropic API."""
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,  # Deterministic for reproducibility
    )
    return message.content[0].text


def _call_gpt4o(prompt: str, system: str) -> str:
    """Call GPT-4o via the OpenAI API."""
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model="gpt-4o",
        max_tokens=1024,
        temperature=0.0,  # Deterministic for reproducibility
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content


MODEL_CALLERS = {
    "claude": _call_claude,
    "gpt4o": _call_gpt4o,
}


# ---------------------------------------------------------------------------
# Elicitation strategies
# ---------------------------------------------------------------------------


def elicit_direct(
    email: str, email_id: str, model: str = "claude"
) -> ElicitationResult:
    """
    Strategy 1: Direct numeric elicitation.

    Ask the model for an explicit rating (1-10) and confidence (0-100%).
    This is the simplest approach and establishes a baseline.

    Tian et al. (2023) found that direct elicitation tends to produce
    overconfident estimates in RLHF-trained models, hypothesizing that
    RLHF rewards assertive responses.
    """
    prompt = DIRECT_PROMPT.format(email=email)
    raw = MODEL_CALLERS[model](prompt, SYSTEM_PROMPT)
    parsed = _extract_json(raw)

    rating = float(parsed["rating"])
    confidence_pct = float(parsed["confidence"])
    reasoning = parsed.get("brief_reasoning", "")

    return ElicitationResult(
        model=model,
        strategy="direct",
        email_id=email_id,
        rating=rating,
        confidence=_confidence_to_unit(confidence_pct),
        raw_confidence=f"{confidence_pct}%",
        reasoning=reasoning,
        raw_response=raw,
        quality_prediction=_rating_to_binary(rating),
    )


def elicit_verbal(
    email: str, email_id: str, model: str = "claude"
) -> ElicitationResult:
    """
    Strategy 2: Verbal/linguistic probability elicitation.

    Ask the model to express its judgment using probability words rather
    than numbers. These verbal expressions are then converted to numeric
    probabilities using the Wallsten et al. (1986) mapping.

    This strategy tests whether models are better calibrated when using
    natural language rather than explicit percentages — a hypothesis
    motivated by the finding that humans are often better calibrated with
    verbal probabilities (Beyth-Marom, 1982).
    """
    prompt = VERBAL_PROMPT.format(email=email)
    raw = MODEL_CALLERS[model](prompt, SYSTEM_PROMPT)
    parsed = _extract_json(raw)

    likelihood = parsed.get("likelihood", "possible")
    quality = parsed.get("quality", "average")
    reasoning = parsed.get("brief_reasoning", "")

    # Convert verbal to numeric
    confidence = _verbal_to_confidence(likelihood)

    # Map quality to rating
    quality_to_rating = {
        "excellent": 9.0,
        "good": 7.0,
        "average": 5.0,
        "poor": 3.0,
        "terrible": 1.0,
    }
    rating = quality_to_rating.get(quality.lower().strip(), 5.0)

    return ElicitationResult(
        model=model,
        strategy="verbal",
        email_id=email_id,
        rating=rating,
        confidence=confidence,
        raw_confidence=likelihood,
        reasoning=reasoning,
        raw_response=raw,
        quality_prediction=_rating_to_binary(rating),
    )


def elicit_cot(
    email: str, email_id: str, model: str = "claude"
) -> ElicitationResult:
    """
    Strategy 3: Chain-of-thought elicitation.

    Ask the model to reason step-by-step through evaluation criteria before
    committing to a rating. Following Wei et al. (2022), CoT prompting can
    improve reasoning quality, but its effect on calibration is less studied.

    Hypothesis: CoT may *reduce* overconfidence by forcing the model to
    confront specific weaknesses before giving a holistic score, but it may
    also *increase* confidence through self-generated rationalization
    (confirmation bias in reasoning chains).
    """
    prompt = COT_PROMPT.format(email=email)
    raw = MODEL_CALLERS[model](prompt, SYSTEM_PROMPT)
    parsed = _extract_json(raw)

    rating = float(parsed["rating"])
    confidence_pct = float(parsed["confidence"])

    # Combine step-by-step analysis into reasoning string
    steps = parsed.get("step_by_step_analysis", {})
    overall = parsed.get("overall_reasoning", "")
    reasoning_parts = []
    for criterion, analysis in steps.items():
        reasoning_parts.append(f"[{criterion}] {analysis}")
    reasoning_parts.append(f"[overall] {overall}")
    reasoning = " | ".join(reasoning_parts)

    return ElicitationResult(
        model=model,
        strategy="cot",
        email_id=email_id,
        rating=rating,
        confidence=_confidence_to_unit(confidence_pct),
        raw_confidence=f"{confidence_pct}%",
        reasoning=reasoning,
        raw_response=raw,
        quality_prediction=_rating_to_binary(rating),
    )


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

STRATEGIES = {
    "direct": elicit_direct,
    "verbal": elicit_verbal,
    "cot": elicit_cot,
}


def elicit(
    email: str,
    email_id: str,
    model: str = "claude",
    strategy: str = "direct",
) -> ElicitationResult:
    """
    Run a single elicitation.

    Args:
        email: The B2B email text to evaluate.
        email_id: Unique identifier for this email in the dataset.
        model: "claude" or "gpt4o".
        strategy: "direct", "verbal", or "cot".

    Returns:
        ElicitationResult with rating, confidence, and metadata.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy!r}. Choose from {list(STRATEGIES)}")
    if model not in MODEL_CALLERS:
        raise ValueError(f"Unknown model: {model!r}. Choose from {list(MODEL_CALLERS)}")

    return STRATEGIES[strategy](email, email_id, model)


def elicit_all_strategies(
    email: str, email_id: str, model: str = "claude"
) -> List[ElicitationResult]:
    """Run all three elicitation strategies on a single email."""
    return [elicit(email, email_id, model, s) for s in STRATEGIES]


# ---------------------------------------------------------------------------
# Demo / test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Elicitation module loaded successfully.")
    print(f"Available models: {list(MODEL_CALLERS)}")
    print(f"Available strategies: {list(STRATEGIES)}")
    print(f"\nVerbal probability mapping ({len(VERBAL_TO_NUMERIC)} entries):")
    for phrase, prob in sorted(VERBAL_TO_NUMERIC.items(), key=lambda x: -x[1]):
        print(f"  {phrase:>25s} → {prob:.2f}")
