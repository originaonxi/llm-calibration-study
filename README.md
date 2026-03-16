# LLM Calibration Study: Confidence on B2B Sales Email Quality

**Are large language models well-calibrated when predicting the quality of B2B sales outreach?**

When a model says an email will perform well with 85% confidence, is it actually right 85% of the time? This repository contains original research investigating this question — the first calibration study on LLM confidence for commercial persuasion tasks.

## Why This Matters

Calibration is not the same as accuracy. A model can correctly identify good emails 90% of the time while *also* being dangerously overconfident — claiming 95% certainty when it should claim 75%. This gap between stated confidence and actual accuracy is called **miscalibration**, and it has consequences:

- **For sales teams:** Overconfident AI scoring causes teams to trust bad email recommendations, reducing reply rates and wasting pipeline.
- **For AI products:** Any system that uses LLM evaluations as input (email scoring tools, content rankers, A/B test analyzers) inherits the model's calibration errors.
- **For AI safety:** RLHF reward models that are overconfident on persuasion-adjacent tasks may teach policy models to produce outputs that *seem* good to the reward model but aren't — a form of reward hacking mediated by miscalibration.

Calibration on subjective judgment tasks is an underexplored alignment metric. A model that honestly represents its uncertainty is more trustworthy than one that is accurate but overconfident.

## Study Design

| Component | Detail |
|-----------|--------|
| **Dataset** | 100 synthetic B2B emails — 50 matched high/low-quality pairs across 40+ industries |
| **Models** | Claude (claude-sonnet-4-20250514), GPT-4o |
| **Elicitation strategies** | Direct numeric, verbal probability, chain-of-thought |
| **Metrics** | ECE, Brier score, MCE, sharpness, overconfidence ratio |
| **Ground truth** | By construction (high-quality = 1, low-quality = 0) |

### Elicitation Strategies

1. **Direct:** "Rate this email 1-10. How confident are you (0-100%)?"
2. **Verbal:** "How likely is this email to get a reply?" → mapped to numeric via Wallsten et al. (1986)
3. **Chain-of-thought:** Structured reasoning through 5 criteria, then rating + confidence

## Repository Structure

```
├── calibration.py          # ECE, Brier, sharpness — from scratch, numpy only
├── elicitation.py          # Three elicitation strategies for Claude + GPT-4o
├── synthetic_dataset.py    # 50 paired B2B email scenarios
├── run_study.py            # Experiment runner with resume support
├── FINDINGS.md             # Research memo (results pending)
├── requirements.txt
├── .env.example
└── results/
    └── calibration_study.json   # Full results (after running)
```

## Quickstart

```bash
# Clone and install
git clone https://github.com/[your-username]/llm-calibration-study.git
cd llm-calibration-study
pip install -r requirements.txt

# Set API keys
cp .env.example .env
# Edit .env with your Anthropic and OpenAI API keys

# Run with synthetic results (no API keys needed)
python run_study.py --dry-run

# Run the full study
python run_study.py

# Run a single model
python run_study.py --models claude

# Resume from a partial run
python run_study.py --resume
```

## Calibration Metrics

All metrics are implemented from scratch in `calibration.py` with full paper citations:

- **ECE** (Expected Calibration Error): Average gap between confidence and accuracy, weighted by bin size. Lower is better. [Naeini et al., 2015; Guo et al., 2017]
- **Brier Score**: Mean squared error of probabilistic predictions. Lower is better. [Brier, 1950]
- **MCE** (Maximum Calibration Error): Worst-case calibration gap. [Naeini et al., 2015]
- **Sharpness**: Variance of predicted confidences. Higher means more decisive. [DeGroot & Fienberg, 1983]
- **Overconfidence Ratio**: Fraction of bins where confidence > accuracy. >0.5 = systematic overconfidence.

## Key References

- Guo, C., et al. (2017). *On Calibration of Modern Neural Networks.* ICML.
- Kadavath, S., et al. (2022). *Language Models (Mostly) Know What They Know.* arXiv:2207.05221.
- Tian, K., et al. (2023). *Just Ask for Calibration.* EMNLP.
- Bai, Y., et al. (2022). *Constitutional AI: Harmlessness from AI Feedback.* arXiv:2212.08073.

## Citation

```bibtex
@misc{llm-calibration-b2b-2026,
  title={Are LLMs Well-Calibrated on Commercial Persuasion Tasks? A Study of Confidence in B2B Sales Email Quality Prediction},
  author={[Your Name]},
  year={2026},
  howpublished={\url{https://github.com/[your-username]/llm-calibration-study}}
}
```

## License

MIT
