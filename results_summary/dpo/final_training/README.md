# Final DPO training: seeds 1 and 2

Both runs use Qwen2.5-3B-Instruct, unquantized BF16 LoRA, learning rate 2e-5,
beta 0.1, rank 16, alpha 32, dropout 0.05, all-linear targets, three epochs,
batch size 4 and gradient accumulation 4 (16 preference pairs per update),
maximum length 2048, cosine schedule, warmup ratio 0.1, and NVIDIA L4.
The two manifests match on training arguments except for the random seed.
Both use the same frozen 3322 pairs and the same 500 validation questions.

| Seed | Total updates | Mean training loss | Selected epoch / step | Best validation accuracy | Best validation NLL | Recorded total hours | Peak allocated GiB |
|---|---:|---:|---|---:|---:|---:|---:|
| 1 | 624 | 0.4715 | 2 / 416 | 52.20% | 5.4590 | 4.79 | 10.78 |
| 2 | 624 | 0.4743 | 3 / 624 | 51.80% | 5.7603 | 4.83 | 10.78 |

Recorded total hours include setup and training/validation for the saved session;
they exclude final three-dataset Direct evaluation. Mean training loss is the
Trainer's aggregate train_loss, not the final logged mini-batch loss. The selected
adapter maximizes validation accuracy, with NLL breaking ties; it is not always
the last adapter. All metrics here are raw, before temperature scaling.

- summary.csv: configuration, aggregate training metrics, timings, memory, and selection.
- validation_by_epoch.csv: all three epoch evaluations for both seeds.
- seed_comparison.png: unsmoothed training curves and epoch-level validation metrics.
- seed1/ and seed2/: original manifests, logs, summaries, validation predictions,
  calibration bins, and per-seed loss_curves.png.
- provenance.json: source paths and file hashes.

Preference accuracy in the training plots measures whether chosen responses rank
above rejected responses. It is not medical question-answering accuracy.
No model weights or optimizer checkpoints are duplicated here.

Original sources: outputs/dpo_s1_lr2e-05_b0p1_e3 and
outputs/dpo_s2_lr2e-05_b0p1_e3. Final Direct results remain in their direct_eval
subdirectories; the latest temperature reports are in outputs/dpo_temperature_20261129.
The older results_summary/dpo/training_seed1 directory is a separate lr=1e-5
experiment and must not be averaged with these runs.
