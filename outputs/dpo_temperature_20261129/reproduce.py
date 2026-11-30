"""Reproduce the November 29 offline temperature reports from saved predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from eval.temperature import read_frame, fit_artifact, apply_artifact, report
from eval.data_loaders import resolve_source
from eval.metrics import compute_metrics
from train.dpo.validation import write_json

DATASETS = {'medqa': 1273, 'medmcqa': 4183, 'pubmedqa': 1000}


def read_predictions(folder, model, dataset):
    tag = 'medqa4' if dataset == 'medqa' else dataset
    stem = f'preds_{model}_{tag}_direct'
    meta = json.loads((folder / f'{stem}_meta.json').read_text(encoding='utf-8'))
    expected = {'dataset': dataset, 'model_name': model, 'mode': 'direct',
                'prompt_version': 'direct-v1', 'quantization': 'none',
                'compute_dtype': 'torch.bfloat16', 'n_items': DATASETS[dataset],
                'system_prompt': None}
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f'Incompatible evaluation metadata: {key}')
    source = meta.get('hf_source', {})
    options = 4 if dataset == 'medqa' else None
    assert meta.get('medqa_subset') is None
    assert dataset != 'medqa' or meta['num_options'] == 4
    assert resolve_source(dataset, num_options=options, **source) == resolve_source(dataset, num_options=options)
    frame = read_frame(folder / f'{stem}.csv')
    assert len(frame) == DATASETS[dataset] and frame.question_id.is_unique
    assert frame.dataset.eq(dataset).all() and frame.model_name.eq(model).all()
    assert frame.eval_mode.eq('direct').all()
    assert frame.n_options.eq(3 if dataset == 'pubmedqa' else 4).all()
    return frame, meta


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output_dir', type=Path, required=True, help='New directory for reproduced results')
OUT = parser.parse_args().output_dir.resolve()
if OUT.exists() and any(OUT.iterdir()):
    raise ValueError('Use an empty output directory; existing reports are never overwritten.')
RUNS = [ROOT / 'outputs' / f'dpo_s{seed}_lr2e-05_b0p1_e3' for seed in (1, 2)]
split = json.loads((ROOT / 'data/medqa_split_seed42.json').read_text(encoding='utf-8'))
expected_ids = {f'medqa4-{i}' for i in split['val_indices']}
fit_ids = set(np.random.default_rng(42).permutation(sorted(expected_ids))[:250])
records, provenance = [], []
reference_gold = None

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

for run in RUNS:
    manifest = json.loads((run / 'run_manifest.json').read_text())
    arguments = manifest['signature']['arguments']
    seed = arguments['seed']
    destination = OUT / f'seed{seed}'
    if destination.exists():
        raise ValueError('Results already exist; preserve them and choose a new output location.')
    best = json.loads((run / 'best_validation.json').read_text())
    selection = json.loads((run / 'direct_eval/selection.json').read_text())
    assert selection['selected_checkpoint'] == best
    training = json.loads((run / 'training_summary.json').read_text())
    assert not training['stopped_early'] and training['epoch'] == 3
    assert arguments['quantization'] == 'none' and arguments['compute_dtype'] == 'bf16'
    val_path = run / 'validation' / f"step_{best['step']:06d}_predictions.csv"
    validation = read_frame(val_path)
    assert len(validation) == 500 and set(validation.question_id) == expected_ids
    assert validation.model_name.eq(f"step_{best['step']:06d}").all()
    assert validation.dataset.eq('medqa').all() and validation.eval_mode.eq('direct').all()
    assert abs(compute_metrics(validation)['accuracy'] - best['metrics']['accuracy']) < 1e-10
    gold = validation.set_index('question_id').gold.sort_index()
    if reference_gold is None:
        reference_gold = gold
    else:
        assert reference_gold.equals(gold)
    model_label = f"{selection['run']}_best_step{best['step']}"
    frames, sources = {}, []
    for dataset in DATASETS:
        frame, meta = read_predictions(run / 'direct_eval', model_label, dataset)
        assert meta['base_model'] == arguments['model']
        tag = 'medqa4' if dataset == 'medqa' else dataset
        path = run / 'direct_eval' / f'preds_{model_label}_{tag}_direct.csv'
        sources.append({'dataset': dataset, 'path': str(path.relative_to(ROOT)), 'sha256': digest(path), 'metadata': meta})
        frames[dataset] = frame
    # The run selection and metadata establish that the short validation label
    # and the final reporting label refer to the same checkpoint.
    validation = validation.copy()
    validation['model_name'] = model_label
    validation['split'] = 'validation'
    fit = validation[validation.question_id.isin(fit_ids)].copy()
    holdout = validation[~validation.question_id.isin(fit_ids)].copy()
    artifact = fit_artifact(fit)
    artifact.update(source_csv=str(val_path.relative_to(ROOT)), source_sha256=digest(val_path),
                    checkpoint=best['step'], seed=seed,
                    limitation='The full validation set previously selected the checkpoint. Holdout calibration diagnostics are exploratory.')
    write_json(destination / 'temperature.json', artifact)
    fit.to_csv(destination / 'calibration_fit_predictions.csv', index=False)
    holdout.to_csv(destination / 'holdout_raw_predictions.csv', index=False)
    frames = {'validation_holdout': holdout, **frames}
    for dataset, raw in frames.items():
        raw = raw.copy()
        if dataset == 'medqa':
            # Train and test loaders reuse numeric IDs. Qualify the official
            # test IDs using the verified test-split metadata, not row numbers.
            raw['source_question_id'] = raw.question_id
            raw['question_id'] = 'test:' + raw.question_id.astype(str)
            raw['split'] = 'test'
        calibrated = apply_artifact(raw, artifact)
        assert np.array_equal(raw.correct.to_numpy(), calibrated.correct.to_numpy())
        rows = report(raw, calibrated, destination / dataset)
        for row in rows:
            records.append({'seed': seed, 'selected_step': best['step'], 'dataset': dataset,
                            'temperature': artifact['temperature'], **row})
    provenance.append({'seed': seed, 'run': str(run.relative_to(ROOT)), 'selection': best,
                       'validation_source': str(val_path.relative_to(ROOT)), 'validation_sha256': digest(val_path),
                       'test_sources': sources})
comparison = pd.DataFrame(records)
comparison.to_csv(OUT / 'comparison.csv', index=False)
metrics = ['accuracy', 'mean_confidence', 'ece', 'brier', 'nll', 'hc_wrong_rate', 'hc_coverage']
aggregate = comparison.groupby(['dataset', 'variant'])[metrics].agg(['mean', 'std'])
aggregate.columns = ['_'.join(col) for col in aggregate.columns]
aggregate.reset_index().to_csv(OUT / 'across_seeds.csv', index=False)
write_json(OUT / 'provenance.json', {'sources': provenance, 'partition_seed': 42,
    'fit_ids': sorted(fit_ids), 'holdout_ids': sorted(expected_ids - fit_ids),
    'protocol': 'Per-checkpoint scalar fitted on 250 MedQA validation questions; frozen on all reporting datasets.',
    'limitations': ['Validation already selected checkpoints; holdout diagnostics are exploratory.',
                    'Transfer datasets use the MedQA-fitted temperature without target-label fitting.',
                    'Positive temperature preserves accuracy; it does not improve answer correctness.']})
(OUT / 'README.md').write_text('# November 29 temperature scaling\n\n'
    'Run reproduce.py --output_dir PATH from DL_Final, using a new empty output directory. '
    'The two selected checkpoints use separate temperatures fitted on the same 250 MedQA validation IDs. '
    'The other 250 validation rows are exploratory diagnostics because checkpoint selection used all 500. '
    'The fitted temperatures are applied unchanged to MedQA test, MedMCQA validation, and PubMedQA expert labels. '
    'No reporting-set labels are used for fitting. Source CSV files are unchanged. '
    'MedQA test IDs are split-qualified in derived outputs to avoid collisions with train-row IDs. '
    'comparison.csv contains per-seed metrics; across_seeds.csv contains means and sample standard deviations.\n', encoding='utf-8')
print(comparison[['seed','dataset','variant','temperature','accuracy','mean_confidence','ece','nll','brier']].to_string(index=False))
