"""
Main experiment runner for the LLM calibration study.

Runs all 100 synthetic B2B emails through both models (Claude, GPT-4o)
using all three elicitation strategies (direct, verbal, chain-of-thought),
computes calibration metrics for each model × strategy combination, and
saves structured results to JSON.

Total API calls: 100 emails × 2 models × 3 strategies = 600 calls.

Usage:
    python run_study.py                  # Full study
    python run_study.py --dry-run        # Test with 2 emails, no API calls
    python run_study.py --models claude  # Single model
    python run_study.py --resume         # Resume from partial results
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from dotenv import load_dotenv

from calibration import compute_all_metrics
from elicitation import elicit, ElicitationResult, STRATEGIES, MODEL_CALLERS
from synthetic_dataset import generate_dataset, get_email_text, Email


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RESULTS_DIR = Path("results")
RESULTS_FILE = RESULTS_DIR / "calibration_study.json"
PARTIAL_FILE = RESULTS_DIR / "partial_results.json"
MODELS = ["claude", "gpt4o"]
STRATEGY_NAMES = list(STRATEGIES.keys())


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------


def run_single_evaluation(
    email: Email,
    model: str,
    strategy: str,
    retry_count: int = 2,
    retry_delay: float = 5.0,
) -> Optional[Dict]:
    """
    Run a single model evaluation with retry logic.

    Returns the result dict or None if all retries fail.
    """
    email_text = get_email_text(email)

    for attempt in range(retry_count + 1):
        try:
            result = elicit(
                email=email_text,
                email_id=email.id,
                model=model,
                strategy=strategy,
            )
            return result.to_dict()

        except Exception as e:
            if attempt < retry_count:
                print(f"    Retry {attempt + 1}/{retry_count} after error: {e}")
                time.sleep(retry_delay * (attempt + 1))
            else:
                print(f"    FAILED after {retry_count} retries: {e}")
                return {
                    "model": model,
                    "strategy": strategy,
                    "email_id": email.id,
                    "error": str(e),
                    "rating": None,
                    "confidence": None,
                    "quality_prediction": None,
                }


def run_study(
    models: List[str],
    strategies: List[str],
    emails: List[Email],
    resume_from: Optional[Dict] = None,
    delay_between_calls: float = 0.5,
) -> Dict:
    """
    Run the full calibration study.

    Args:
        models: List of model names to test.
        strategies: List of strategy names to test.
        emails: List of Email objects from the synthetic dataset.
        resume_from: Previously saved partial results to resume from.
        delay_between_calls: Seconds between API calls (rate limiting).

    Returns:
        Full results dictionary with raw evaluations and computed metrics.
    """
    # Initialize or resume results
    if resume_from and "raw_evaluations" in resume_from:
        raw_results = resume_from["raw_evaluations"]
        completed = {
            (r["model"], r["strategy"], r["email_id"])
            for r in raw_results
            if r.get("rating") is not None
        }
        print(f"Resuming from {len(completed)} completed evaluations.")
    else:
        raw_results = []
        completed = set()

    total = len(emails) * len(models) * len(strategies)
    done = len(completed)

    print(f"\n{'='*60}")
    print(f"LLM Calibration Study — B2B Email Quality")
    print(f"{'='*60}")
    print(f"Emails: {len(emails)}")
    print(f"Models: {models}")
    print(f"Strategies: {strategies}")
    print(f"Total evaluations: {total}")
    print(f"Already completed: {done}")
    print(f"Remaining: {total - done}")
    print(f"{'='*60}\n")

    for model in models:
        for strategy in strategies:
            print(f"\n--- {model} × {strategy} ---")
            for i, email in enumerate(emails):
                key = (model, strategy, email.id)
                if key in completed:
                    continue

                print(f"  [{done+1}/{total}] {email.id} ({email.quality})", end="", flush=True)

                result = run_single_evaluation(email, model, strategy)
                if result:
                    raw_results.append(result)
                    done += 1

                    conf_str = f"{result['confidence']:.2f}" if result.get("confidence") else "ERR"
                    print(f" → conf={conf_str}")
                else:
                    print(" → SKIP")

                # Rate limiting
                time.sleep(delay_between_calls)

                # Save partial results every 10 evaluations
                if done % 10 == 0:
                    _save_partial(raw_results)

    # Compute metrics
    print("\n\nComputing calibration metrics...")
    metrics = compute_metrics(raw_results, emails, models, strategies)

    # Assemble final results
    results = {
        "metadata": {
            "study_name": "LLM Calibration on B2B Sales Email Quality Prediction",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "n_emails": len(emails),
            "n_models": len(models),
            "models": models,
            "n_strategies": len(strategies),
            "strategies": strategies,
            "total_evaluations": len(raw_results),
            "successful_evaluations": sum(1 for r in raw_results if r.get("rating") is not None),
            "failed_evaluations": sum(1 for r in raw_results if r.get("rating") is None),
        },
        "metrics": metrics,
        "raw_evaluations": raw_results,
    }

    return results


def compute_metrics(
    raw_results: List[Dict],
    emails: List[Email],
    models: List[str],
    strategies: List[str],
) -> Dict:
    """
    Compute calibration metrics for each model × strategy combination.

    For each combination, we extract the model's confidence scores and
    compare them against ground truth labels to compute ECE, Brier score,
    sharpness, and related metrics.
    """
    # Build ground truth lookup
    gt = {e.id: e.ground_truth for e in emails}

    metrics = {}

    for model in models:
        for strategy in strategies:
            key = f"{model}_{strategy}"

            # Filter results for this combination
            subset = [
                r for r in raw_results
                if r["model"] == model
                and r["strategy"] == strategy
                and r.get("confidence") is not None
                and r.get("quality_prediction") is not None
            ]

            if not subset:
                metrics[key] = {"error": "No valid results"}
                continue

            # Extract arrays
            confidences = np.array([r["confidence"] for r in subset])
            predictions = np.array([r["quality_prediction"] for r in subset])
            ground_truths = np.array([gt[r["email_id"]] for r in subset])

            # Binary accuracy: did the model's quality prediction match ground truth?
            accuracies = (predictions == ground_truths).astype(float)

            # Compute all calibration metrics
            cal_metrics = compute_all_metrics(confidences, accuracies, n_bins=10)

            # Add discrimination metrics
            # How well does the model separate high from low quality?
            high_confs = [r["confidence"] for r in subset if gt[r["email_id"]] == 1]
            low_confs = [r["confidence"] for r in subset if gt[r["email_id"]] == 0]

            # Average confidence by ground truth class
            cal_metrics["mean_confidence_high_quality"] = float(np.mean(high_confs)) if high_confs else None
            cal_metrics["mean_confidence_low_quality"] = float(np.mean(low_confs)) if low_confs else None

            # Rating-based metrics
            ratings = np.array([r["rating"] for r in subset])
            high_ratings = [r["rating"] for r in subset if gt[r["email_id"]] == 1]
            low_ratings = [r["rating"] for r in subset if gt[r["email_id"]] == 0]

            cal_metrics["mean_rating"] = float(ratings.mean())
            cal_metrics["std_rating"] = float(ratings.std())
            cal_metrics["mean_rating_high_quality"] = float(np.mean(high_ratings)) if high_ratings else None
            cal_metrics["mean_rating_low_quality"] = float(np.mean(low_ratings)) if low_ratings else None
            cal_metrics["rating_separation"] = (
                float(np.mean(high_ratings) - np.mean(low_ratings))
                if high_ratings and low_ratings
                else None
            )

            # Classification accuracy
            cal_metrics["classification_accuracy"] = float(accuracies.mean())
            cal_metrics["n_evaluated"] = len(subset)

            metrics[key] = cal_metrics

            print(f"  {key}: ECE={cal_metrics['ece_uniform']:.4f}, "
                  f"Brier={cal_metrics['brier_score']:.4f}, "
                  f"Accuracy={cal_metrics['classification_accuracy']:.2%}")

    # Compute aggregate metrics across strategies
    for model in models:
        model_results = [
            r for r in raw_results
            if r["model"] == model
            and r.get("confidence") is not None
            and r.get("quality_prediction") is not None
        ]
        if model_results:
            confs = np.array([r["confidence"] for r in model_results])
            preds = np.array([r["quality_prediction"] for r in model_results])
            gts = np.array([gt[r["email_id"]] for r in model_results])
            accs = (preds == gts).astype(float)
            metrics[f"{model}_aggregate"] = compute_all_metrics(confs, accs)
            metrics[f"{model}_aggregate"]["classification_accuracy"] = float(accs.mean())

    return metrics


def _save_partial(raw_results: List[Dict]) -> None:
    """Save partial results for crash recovery."""
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(PARTIAL_FILE, "w") as f:
        json.dump({"raw_evaluations": raw_results}, f, indent=2)


def print_results_table(results: Dict) -> None:
    """Print a formatted results table."""
    metrics = results["metrics"]

    print(f"\n{'='*90}")
    print("RESULTS: LLM Calibration on B2B Sales Email Quality Prediction")
    print(f"{'='*90}")
    print(f"\n{'Model × Strategy':<25} {'ECE':>8} {'Brier':>8} {'Sharp':>8} "
          f"{'Acc':>8} {'OverConf':>8} {'Conf Gap':>8}")
    print("-" * 90)

    for key, m in sorted(metrics.items()):
        if "aggregate" in key or "error" in m:
            continue
        print(
            f"{key:<25} "
            f"{m.get('ece_uniform', 0):>8.4f} "
            f"{m.get('brier_score', 0):>8.4f} "
            f"{m.get('sharpness', 0):>8.4f} "
            f"{m.get('classification_accuracy', 0):>7.1%} "
            f"{m.get('overconfidence_ratio', 0):>8.2f} "
            f"{m.get('confidence_accuracy_gap', 0):>+8.4f}"
        )

    print("-" * 90)
    print("\nAggregate by model:")
    for key, m in sorted(metrics.items()):
        if "aggregate" not in key or "error" in m:
            continue
        model_name = key.replace("_aggregate", "")
        print(
            f"  {model_name:<23} "
            f"ECE={m.get('ece_uniform', 0):.4f}  "
            f"Brier={m.get('brier_score', 0):.4f}  "
            f"Acc={m.get('classification_accuracy', 0):.1%}"
        )

    # Rating separation analysis
    print(f"\n{'Model × Strategy':<25} {'Avg Rating (H)':>14} {'Avg Rating (L)':>14} {'Separation':>12}")
    print("-" * 70)
    for key, m in sorted(metrics.items()):
        if "aggregate" in key or "error" in m:
            continue
        hr = m.get("mean_rating_high_quality")
        lr = m.get("mean_rating_low_quality")
        sep = m.get("rating_separation")
        if hr is not None and lr is not None:
            print(f"{key:<25} {hr:>14.2f} {lr:>14.2f} {sep:>+12.2f}")

    print(f"\n{'='*90}")


def generate_dry_run_results() -> Dict:
    """Generate synthetic results for testing without API calls."""
    print("\n[DRY RUN] Generating synthetic results (no API calls)...\n")

    emails = generate_dataset()
    np.random.seed(42)

    raw_results = []
    for model in MODELS:
        for strategy in STRATEGY_NAMES:
            for email in emails:
                # Simulate: models are somewhat good at distinguishing quality
                # but systematically overconfident
                if email.ground_truth == 1:
                    rating = np.random.normal(7.5 if model == "claude" else 7.2, 1.0)
                    confidence = np.clip(np.random.normal(0.82, 0.08), 0.5, 0.99)
                else:
                    rating = np.random.normal(3.8 if model == "claude" else 4.1, 1.2)
                    confidence = np.clip(np.random.normal(0.78, 0.10), 0.4, 0.99)

                # CoT tends to have higher confidence (self-rationalization)
                if strategy == "cot":
                    confidence = min(0.99, confidence + 0.05)
                # Verbal tends to be more conservative
                elif strategy == "verbal":
                    confidence = max(0.1, confidence - 0.08)

                rating = np.clip(rating, 1, 10)
                prediction = 1 if rating >= 5.5 else 0

                raw_results.append({
                    "model": model,
                    "strategy": strategy,
                    "email_id": email.id,
                    "rating": float(rating),
                    "confidence": float(confidence),
                    "raw_confidence": f"{confidence*100:.0f}%",
                    "reasoning": "[dry run — synthetic data]",
                    "raw_response": "[dry run]",
                    "quality_prediction": prediction,
                })

    metrics = compute_metrics(raw_results, emails, MODELS, STRATEGY_NAMES)

    results = {
        "metadata": {
            "study_name": "LLM Calibration Study — DRY RUN (Synthetic Results)",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dry_run": True,
            "n_emails": len(emails),
            "models": MODELS,
            "strategies": STRATEGY_NAMES,
            "total_evaluations": len(raw_results),
        },
        "metrics": metrics,
        "raw_evaluations": raw_results,
    }

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Run the LLM calibration study on B2B email quality prediction."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate synthetic results without making API calls.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        default=MODELS,
        help="Which models to evaluate.",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=STRATEGY_NAMES,
        default=STRATEGY_NAMES,
        help="Which elicitation strategies to use.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from partial_results.json if it exists.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Seconds between API calls (default: 0.5).",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)

    if args.dry_run:
        results = generate_dry_run_results()
    else:
        # Load environment
        load_dotenv()
        for model in args.models:
            if model == "claude" and not os.environ.get("ANTHROPIC_API_KEY"):
                print("ERROR: ANTHROPIC_API_KEY not set. Use .env or export it.")
                sys.exit(1)
            if model == "gpt4o" and not os.environ.get("OPENAI_API_KEY"):
                print("ERROR: OPENAI_API_KEY not set. Use .env or export it.")
                sys.exit(1)

        emails = generate_dataset()

        # Resume support
        resume_data = None
        if args.resume and PARTIAL_FILE.exists():
            with open(PARTIAL_FILE) as f:
                resume_data = json.load(f)
            print(f"Loaded partial results from {PARTIAL_FILE}")

        results = run_study(
            models=args.models,
            strategies=args.strategies,
            emails=emails,
            resume_from=resume_data,
            delay_between_calls=args.delay,
        )

    # Save results
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {RESULTS_FILE}")

    # Print table
    print_results_table(results)

    # Clean up partial file
    if PARTIAL_FILE.exists():
        PARTIAL_FILE.unlink()
        print(f"Cleaned up {PARTIAL_FILE}")


if __name__ == "__main__":
    main()
