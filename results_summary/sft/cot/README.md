# SFT Chain-of-Thought Evaluation

## Setup
- Base model: Qwen/Qwen2.5-3B-Instruct
- SFT: BF16 LoRA, seeds 42 and 123
- Protocol: team GRPO CoT (grpo-cot-v1)
- Datasets: MedQA test, MedMCQA validation, PubMedQA labeled
- Decoding: greedy, max_tokens=1024, no vote8
- High-confidence threshold: 0.9

## Main findings
- MedQA: SFT improves ECE, Brier and NLL across both seeds.
- MedMCQA: calibration improves, but accuracy is seed-sensitive.
- PubMedQA: SFT reduces NLL while accuracy, ECE and Brier worsen.
- Improvements are descriptive, not statistically significant claims.

## Files
- summary.csv: Base and both SFT seed results
- comparison.csv: Base vs average SFT
- high_confidence_errors.csv: error counts by seed
- high_confidence_overlap.csv: errors shared across seeds

## Limitations
The published Base summary is reused without rerunning Base.
Exact environment reproducibility has not been established.
Base per-question predictions are needed for paired significance tests.
Full SFT predictions remain in Google Drive.

## Source
Google Drive:
MyDrive/medqa-calibration/sft/cot_team_protocol/
