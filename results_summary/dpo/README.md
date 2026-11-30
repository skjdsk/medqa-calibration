# DPO results

A copy of the DPO run outputs, put here so all methods' results sit in `results_summary/`. The originals are still in `outputs/` (the DPO notebooks read from there). Training and eval code is in `train/dpo/`, and the notebooks are in `notebooks/dpo/`.

## Final selected configuration: `final_training/`

The final experiments are **learning rate 2e-5, beta 0.1, three epochs, seeds 1 and 2**.
See [final_training/README.md](final_training/README.md) for the configuration and
selection table, [summary.csv](final_training/summary.csv) for training metrics,
[validation_by_epoch.csv](final_training/validation_by_epoch.csv) for all epoch
checks, and [seed_comparison.png](final_training/seed_comparison.png) for curves.
Complete small training artifacts are copied into final_training/seed1 and seed2.
The older training_seed1 and temperature_scaling folders below remain historical
lr=1e-5 results. They are not the final two-seed experiment.

## Legacy experiment: `training_seed1/`

One DPO run: bf16 LoRA (r 16, dropout 0.05), lr 1e-5, beta 0.1, 3 epochs, seed 1, batch 8 x grad accum 2. The model was checked on the 500 MedQA validation questions after each epoch (steps 208, 416 and 624).

| File | What's in it |
|---|---|
| `effective_training_config.json`, `run_manifest.json` | full training config and run info |
| `training_metrics.jsonl`, `step_times.jsonl`, `training_summary.json` | per-step training logs and an overall summary |
| `best_validation.json` | the checkpoint with the best validation result and its metrics |
| `validation/step_*_metrics.json` | validation metrics at each epoch |
| `validation/step_*_predictions.csv` | per-question validation predictions |
| `validation/step_*_reliability.csv` | calibration bins for the reliability diagrams |
| `loss_curves.png` | loss, preference accuracy, reward margin and gradient norm over the 3 epochs |

## Legacy calibration: `temperature_scaling/`

Temperature scaling on top of each checkpoint above (direct answer). The 500 validation questions are split in half: 250 to fit the temperature and 250 held out to check it.

| File | What's in it |
|---|---|
| `comparison.csv` | before vs after temperature scaling on the held-out half, for each checkpoint |
| `partition.json` | which questions went into the fit half and the held-out half |
| `step_*/direct/temperature.json` | the fitted temperature and the fit details |
| `step_*/direct/holdout/metrics.*` | held-out metrics before (raw) and after (temperature) |
| `step_*/direct/*predictions.csv` | per-question predictions used for fitting and checking |
| `step_*/direct/holdout/*_reliability.csv` | calibration bins before and after |


## Screenshot-based parameter search

| Experiment | Learning rate | Beta | Epoch budget | Dropout | Seed | MedQA test | MedMCQA validation | PubMedQA labeled |
|---|---|---|---|---|---|---|---|---|
| 1 | 2e-05 | 0.1 | 3 | 0.05 | 1 | 50.90% | 48.65% | 68.20% |
| 2 | 2e-05 | 0.1 | 5 | 0.05 | 1 | 50.20% | 48.55% | 66.70% |
| 3 | 2e-05 | 0.2 | 3 | 0.05 | 1 | 50.51% | 48.17% | 65.70% |
| 4 | 2e-05 | 0.05 | 3 | 0.05 | 1 | 50.04% | 48.36% | 69.00% |
| 5 | 2e-05 | 0.05 | 3 | 0.05 | 2 | 50.27% | 48.77% | 68.20% |
| 6 | 2e-05 | 0.1 | 3 | 0.1 | 2 | 50.98% | 48.43% | 66.20% |

## Colab CoT evaluation

Open `notebooks/dpo/dpo_cot_evaluate.ipynb`. It reads the final runs from outputs,
resolves each validation-selected best_adapter on Drive, and calls the existing
`eval.cot_eval` vLLM scorer with the GRPO CoT protocol. No training is performed.
The default evaluates the base model plus both DPO seeds with greedy CoT and
8-sample voting. Execution is disabled until explicitly enabled. A new Colab GPU
runtime is recommended because this vLLM environment differs from DPO training.

Raw predictions, generation text, metadata, and completion markers stay under
`outputs/dpo_cot_final_v1/`. A completed full run produces the comparison table
`results_summary/dpo/cot_final_v1/comparison.csv`, long-form metrics, and DPO
seed means/standard deviations. A nonzero question limit creates a separate
smoke-test output; it cannot enter the final table. Weights are not in GitHub:
retain the best_adapter directories in Drive or set explicit adapter paths.
