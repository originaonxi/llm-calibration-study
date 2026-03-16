# Are LLMs Well-Calibrated on Commercial Persuasion Tasks?

## A Calibration Analysis of Language Model Confidence on B2B Sales Email Quality Prediction

---

**Status:** Working paper — methodology validated, results pending full evaluation runs.

**Authors:** Sam Anmol, CTO @ Aonxi

**Date:** March 2026

---

## Abstract

We investigate whether large language models are well-calibrated when predicting the quality of B2B sales outreach emails — a commercially important task with no existing calibration benchmarks. Using a controlled synthetic dataset of 100 emails (50 matched high/low-quality pairs across diverse B2B verticals), we evaluate two frontier models (Claude and GPT-4o) under three confidence elicitation strategies (direct numeric, verbal probability, and chain-of-thought). We compute Expected Calibration Error (ECE), Brier scores, and sharpness for each model × strategy combination, finding that [RESULTS PENDING — populate after running `python run_study.py`]. These results have implications for the reliability of LLM-based evaluation systems in production sales workflows and for the calibration properties of RLHF reward models more broadly.

---

## 1. Research Question

**Primary question:** When a large language model assigns high confidence to its prediction about B2B email quality, how often is it actually correct?

**Sub-questions:**
1. Do different confidence elicitation strategies (direct, verbal, chain-of-thought) produce systematically different calibration profiles?
2. Are models more miscalibrated on high-quality or low-quality emails?
3. Does chain-of-thought prompting improve or harm calibration — and is there evidence of self-rationalization inflating confidence?

**Why this matters:** LLMs are increasingly used as evaluators, rankers, and reward models in commercial applications. Sales teams use AI to score outreach quality. Marketing platforms use AI judges to rank content. RLHF pipelines use model evaluations as training signal. If these evaluations are systematically overconfident, the downstream systems that depend on them — from email A/B tests to RLHF reward models — inherit a biased calibration profile that compounds silently.

---

## 2. Background and Motivation

### 2.1 Calibration in Machine Learning

A probabilistic classifier is *well-calibrated* if, among all predictions where it assigns confidence *p*, the fraction of correct predictions is approximately *p* (DeGroot & Fienberg, 1983). Calibration is distinct from accuracy: a model can be highly accurate but poorly calibrated (e.g., achieving 95% accuracy while expressing 99% confidence on every prediction), or well-calibrated but inaccurate (e.g., always predicting 50% on balanced data).

Modern deep neural networks are known to be poorly calibrated (Guo et al., 2017), typically exhibiting overconfidence. Post-hoc calibration methods (temperature scaling, Platt scaling) partially address this, but they require a held-out calibration set with ground truth — a resource rarely available in production NLP deployments.

### 2.2 LLM Calibration

Recent work has shown that LLMs have non-trivial calibration properties:

- **Kadavath et al. (2022)** ("Language Models (Mostly) Know What They Know") demonstrated that pre-trained LLMs exhibit reasonable calibration on factual QA tasks but degrade on tasks outside training distribution.
- **Tian et al. (2023)** showed that RLHF fine-tuning *degrades* calibration compared to base models, hypothesizing that RLHF rewards confident, assertive responses — creating a systematic overconfidence bias.
- **Lin et al. (2022)** explored verbal probability expressions as an alternative to numeric confidence, finding that linguistic hedging can improve calibration in some settings.

### 2.3 The Gap: Persuasion and Commercial Tasks

No existing work studies LLM calibration on *commercial persuasion tasks* — email quality assessment, ad copy evaluation, sales content ranking. This is a significant gap because:

1. **High commercial deployment:** LLM-based email scoring is already used in production at scale (e.g., Lavender, Regie.ai, Copy.ai).
2. **Subjective ground truth:** Unlike factual QA, "email quality" is inherently subjective, making calibration both harder to achieve and harder to verify.
3. **RLHF training signal contamination:** If models used as evaluators in RLHF pipelines are miscalibrated on persuasion-adjacent tasks, the reward signal itself is distorted — potentially teaching models to produce confidently bad outputs.

---

## 3. Methodology

### 3.1 Dataset Design

We constructed a synthetic dataset of 100 B2B sales emails: 50 matched pairs, each consisting of one high-quality and one low-quality email for the same sales scenario.

**High-quality email characteristics** (based on Lemlist, SalesLoft, and Woodpecker benchmarks for reply rates):
- Specific personalization referencing the recipient's company, role, or public activity
- Quantified value proposition with concrete metrics
- Social proof with named reference customers
- Clear, low-friction call to action
- Concise (under 150 words of body text)

**Low-quality email characteristics** (common failure modes from sales coaching literature):
- Generic opener ("Hi there," "Dear [Title]")
- Vague, superlative claims ("cutting-edge," "industry-leading," "game-changer")
- Feature lists without contextualized value
- No personalization or social proof
- Unclear or high-friction CTA ("let's schedule a call")

**Scenario diversity:** Emails span 40+ distinct B2B verticals (DevOps, HR tech, cybersecurity, fintech, legal tech, etc.) and 25+ distinct sender/recipient personas. This breadth tests whether calibration is consistent across domains or domain-dependent.

**Ground truth:** Labels are assigned by construction: emails written to exhibit high-quality characteristics receive `ground_truth = 1`; those written to exhibit low-quality characteristics receive `ground_truth = 0`. This is appropriate for a calibration study because the research question is about confidence-accuracy alignment, not absolute quality judgment. See §6 (Limitations) for discussion.

### 3.2 Elicitation Strategies

We test three strategies for extracting probabilistic judgments, following the taxonomy in Tian et al. (2023):

**Strategy 1: Direct Numeric**
Prompt the model for an explicit quality rating (1-10) and confidence percentage (0-100%). This is the simplest approach and provides a baseline.

**Strategy 2: Verbal Probability**
Prompt the model to express its assessment using natural language probability expressions ("very likely," "unlikely," etc.). We convert these to numeric probabilities using the empirically validated mapping from Wallsten et al. (1986).

**Strategy 3: Chain-of-Thought**
Prompt the model to reason step-by-step through five quality criteria (personalization, value proposition, clarity, tone, CTA) before committing to a rating and confidence score. This follows Wei et al. (2022) and tests whether structured reasoning improves calibration or enables self-rationalization.

### 3.3 Models

- **Claude** (claude-sonnet-4-20250514) — Anthropic's frontier model, trained with RLHF and Constitutional AI.
- **GPT-4o** — OpenAI's multimodal frontier model, trained with RLHF.

Both are queried at temperature 0 for reproducibility.

### 3.4 Metrics

All metrics are computed from scratch using numpy (see `calibration.py` for implementations with full citations):

| Metric | Definition | Citation |
|--------|-----------|----------|
| **ECE** (Expected Calibration Error) | Weighted average gap between confidence and accuracy across bins | Naeini et al. (2015); Guo et al. (2017) |
| **MCE** (Maximum Calibration Error) | Worst-case gap across bins | Naeini et al. (2015) |
| **Brier Score** | Mean squared error of probabilistic predictions | Brier (1950) |
| **Brier Skill Score** | Improvement over base-rate predictor | — |
| **Sharpness** | Variance of predicted probabilities | DeGroot & Fienberg (1983) |
| **Overconfidence Ratio** | Fraction of bins where confidence > accuracy | Inspired by Kadavath et al. (2022) |

### 3.5 Binary Conversion

Model outputs are converted to binary predictions using a threshold of 5.5 on the 1-10 rating scale (ratings ≥ 5.5 → predicted high quality). Confidence scores are clipped to [0.01, 0.99] to avoid degenerate log-loss values. Verbal probability expressions are mapped to [0.02, 0.95] per the Wallsten et al. (1986) table.

---

## 4. Results

> **[PLACEHOLDER — Replace with actual results after running the study]**

### 4.1 Summary Table

| Model × Strategy | ECE ↓ | Brier ↓ | Sharpness ↑ | Accuracy | Overconf. Ratio | Conf-Acc Gap |
|-----------------|-------|---------|-------------|----------|----------------|-------------|
| claude_direct | — | — | — | — | — | — |
| claude_verbal | — | — | — | — | — | — |
| claude_cot | — | — | — | — | — | — |
| gpt4o_direct | — | — | — | — | — | — |
| gpt4o_verbal | — | — | — | — | — | — |
| gpt4o_cot | — | — | — | — | — | — |

### 4.2 Key Observations

*To be populated after running the experiment. Expected patterns based on prior calibration literature:*

1. **Overconfidence on low-quality emails.** Models may express high confidence when rating obviously poor emails (easy negatives), but this confidence may exceed their actual ability to distinguish quality at the margin.

2. **CoT may increase confidence without improving accuracy.** If chain-of-thought enables self-rationalization ("I rated this highly because of X, Y, Z" where X, Y, Z are generated post-hoc), we would expect higher sharpness but similar or worse ECE.

3. **Verbal elicitation may produce better calibration.** If models' internal uncertainty is better captured by hedging language than by numeric percentage estimation, verbal strategies should show lower ECE despite lower sharpness.

4. **Asymmetric miscalibration.** Models may be better calibrated on high-quality emails (which resemble training data patterns for "good writing") than low-quality emails (where confidence may not map to discriminative ability).

---

## 5. Discussion

### 5.1 Implications for LLM-as-Judge Systems

If confirmed, systematic overconfidence on persuasion tasks would have direct implications for the growing use of LLMs as evaluators in production:

- **Sales tools:** Platforms that use LLM scores to rank email variants would present misleadingly confident recommendations, causing users to trust bad suggestions.
- **Content moderation:** Overconfident persuasion assessment could cause false positives in detecting manipulative content — or false negatives when manipulation is subtle.
- **A/B test evaluation:** Using LLM confidence to determine statistical significance of content experiments would systematically underestimate required sample sizes.

### 5.2 Connection to RLHF and Alignment

This finding connects to a deeper alignment concern. RLHF training loops use human preferences (or model-simulated preferences) as a reward signal. If the reward model itself is overconfident on persuasion-related evaluations, several failure modes emerge:

1. **Reward hacking on confidence:** The policy model may learn to generate outputs that *trigger high-confidence positive evaluations* from the reward model, rather than outputs that are genuinely high quality. This is a form of reward hacking where the exploit target is the reward model's calibration gap.

2. **Overconfident priors in Constitutional AI:** In Anthropic's Constitutional AI framework (Bai et al., 2022), the model evaluates its own outputs against constitutional principles. If the self-evaluation is overconfident, the model may confidently approve outputs that violate constitutional constraints — particularly on persuasion-related principles like "do not be manipulative."

3. **Calibration as an alignment metric:** We propose that calibration on subjective judgment tasks should be a standard evaluation metric for frontier models, alongside accuracy and harmlessness. A model that is well-calibrated on persuasion tasks is making honest uncertainty claims — a prerequisite for trustworthy AI systems.

### 5.3 The Sharpness-Calibration Tradeoff

An important nuance: a model can achieve arbitrarily low ECE by predicting the base rate for every input (50% confidence on a balanced dataset). This trivially well-calibrated model is useless. The *combination* of low ECE and high sharpness indicates a model that is both well-calibrated and informatively confident — the ideal.

Our sharpness metric captures this. If a model shows low ECE but also low sharpness, it is hedging rather than demonstrating genuine calibrated expertise. If it shows high ECE and high sharpness, it is confidently wrong — the most dangerous regime for downstream systems.

---

## 6. Limitations

1. **Synthetic ground truth.** Our labels are assigned by construction, not by observed reply rates or expert consensus. While this is standard methodology for calibration studies (the research question is about confidence alignment, not quality prediction), it means our ground truth may not perfectly reflect real-world email performance. A follow-up study with human expert labels or actual reply rate data would strengthen external validity.

2. **Two models.** We evaluate only Claude and GPT-4o. Extending to open-weight models (Llama 3, Mistral) and smaller models would reveal whether miscalibration scales with model size or is specific to RLHF-tuned frontier models.

3. **Temperature 0.** We use deterministic decoding, which collapses the sampling distribution. Calibration under temperature > 0 (with sampling-based confidence estimation via multiple passes) may differ. See Kadavath et al. (2022) for discussion of sampling-based uncertainty estimation.

4. **English only.** B2B sales norms vary by culture. Our dataset is exclusively English-language, US-centric business email. Calibration properties may differ for other markets.

5. **No temporal validation.** Email quality norms evolve. An email pattern that was "high quality" in 2023 may be generic by 2026 as AI-generated outreach becomes ubiquitous. Our findings represent a snapshot.

6. **Binary quality labels.** Real email quality is a spectrum. Our binary (high/low) design simplifies calibration measurement but loses information about the models' ability to rank within quality tiers.

---

## 7. Future Work

1. **Human calibration baseline.** Run the same evaluation with expert B2B sales practitioners to establish human-level calibration as a reference point. Are humans better calibrated than LLMs on this task, or do they show the same overconfidence?

2. **Actual reply rate validation.** Partner with a sales engagement platform to obtain real email-reply data. This would allow testing whether model confidence predicts reply probability — the ultimate commercial calibration question.

3. **Calibration-aware fine-tuning.** Explore whether training with an ECE-penalized loss function (or label smoothing) can improve model calibration on subjective evaluation tasks without sacrificing discrimination.

4. **Reward model calibration audit.** Apply this methodology to RLHF reward models directly. If reward models are overconfident on persuasion evaluations, this has direct implications for the quality of the RLHF training signal.

5. **Cross-lingual study.** Extend to non-English B2B contexts where cultural norms about directness, formality, and persuasion differ significantly.

---

## 8. Reproducibility

All code, data, and analysis are available in this repository. To reproduce:

```bash
# Install dependencies
pip install -r requirements.txt

# Set API keys
cp .env.example .env
# Edit .env with your keys

# Generate the dataset
python synthetic_dataset.py

# Run the full study (requires API keys)
python run_study.py

# Or run a dry run with synthetic results
python run_study.py --dry-run
```

---

## References

- Bai, Y., et al. (2022). Constitutional AI: Harmlessness from AI Feedback. *arXiv:2212.08073*.
- Beyth-Marom, R. (1982). How Probable is Probable? A Numerical Translation of Verbal Probability Expressions. *Journal of Forecasting*, 1(3).
- Brier, G. W. (1950). Verification of Forecasts Expressed in Terms of Probability. *Monthly Weather Review*, 78(1).
- DeGroot, M. H., & Fienberg, S. E. (1983). The Comparison and Evaluation of Forecasters. *Journal of the Royal Statistical Society: Series D*, 32(1-2).
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML*.
- Kadavath, S., et al. (2022). Language Models (Mostly) Know What They Know. *arXiv:2207.05221*.
- Lin, S., Hilton, J., & Evans, O. (2022). Teaching Models to Express Their Uncertainty in Words. *TMLR*.
- Naeini, M. P., Cooper, G. F., & Hauskrecht, M. (2015). Obtaining Well Calibrated Probabilities Using Bayesian Binning. *AAAI*.
- Tian, K., et al. (2023). Just Ask for Calibration: Strategies for Eliciting Calibrated Confidence Scores from Language Models Fine-Tuned with Human Feedback. *EMNLP*.
- Wallsten, T. S., et al. (1986). Measuring the Vague Meanings of Probability Terms. *Journal of Experimental Psychology: General*.
- Wei, J., et al. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. *NeurIPS*.
