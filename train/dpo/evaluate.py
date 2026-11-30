"""Post-training direct/CoT evaluation and final cross-method direct reporting.

Use the final-direct subcommand for the three-dataset primary comparison.
Existing option-only invocations retain the MedQA direct/CoT workflow.
"""
from __future__ import annotations

import argparse
import json
import hashlib
import subprocess
import sys

import numpy as np
import pandas as pd

from eval.data_loaders import resolve_source
from eval.metrics import compute_metrics, summarize, prob_matrix
from pathlib import Path

from train.dpo.train import resolve_model
from train.dpo.training_data import (
    DEFAULT_DATA, DEFAULT_SPLIT, DEFAULT_LOCAL_DATA, load_source, read_jsonl,
    require, validate_preferences, object_hash,
)
from train.dpo.validation import evaluate_validation, validation_items, write_json


def load_test(source, local_file, revision):
    if source == 'local':
        return read_jsonl(local_file)
    from datasets import load_dataset
    return list(load_dataset('GBaker/MedQA-USMLE-4-options', split='test', revision=revision))


def posthoc_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=['local', 'hf'], default='hf')
    parser.add_argument('--model')
    parser.add_argument('--revision', default='main')
    parser.add_argument('--dataset_revision', default='main')
    parser.add_argument('--local_train_file', type=Path, default=DEFAULT_LOCAL_DATA)
    parser.add_argument('--local_test_file', type=Path,
                        default=DEFAULT_LOCAL_DATA.with_name('phrases_no_exclude_test.jsonl'))
    parser.add_argument('--data_file', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--split_file', type=Path, default=DEFAULT_SPLIT)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--quantization', choices=['4bit', 'none'], default='4bit')
    parser.add_argument('--compute_dtype', choices=['auto', 'bf16', 'fp16'], default='auto')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--model_name', default='base')
    parser.add_argument('--modes', nargs='+', choices=['direct', 'cot'], default=['direct', 'cot'])
    parser.add_argument('--splits', nargs='+', choices=['validation', 'test'], default=['validation'])
    parser.add_argument('--n', type=int, default=0, help='Limit each split; zero means all questions')
    parser.add_argument('--cot_max_new_tokens', type=int, default=512)
    parser.add_argument('--cot_max_context_tokens', type=int, default=4096)
    args = parser.parse_args(argv)
    require(bool(args.model_name) and all(c.isalnum() or c in '._-' for c in args.model_name) and args.model_name not in {'.', '..'}, 'Use a simple unique model name without path separators')
    require(args.n >= 0, 'Question limit cannot be negative')
    require(args.cot_max_new_tokens > 0 and args.cot_max_context_tokens > 0, 'Token limits must be positive')
    if args.adapter:
        require((args.adapter / 'adapter_config.json').is_file(), 'Adapter config is missing')
        require((args.adapter / 'adapter_model.safetensors').is_file(), 'Adapter weights are missing')
    require(args.batch_size > 0, 'Batch size must be positive')
    require(not args.output_dir.exists() or not any(args.output_dir.iterdir()),
            'Evaluation output already exists. Choose a new output directory.')
    model_name, model_kwargs = resolve_model(args)
    source = load_source(args.source, args.local_train_file, args.dataset_revision)
    _, _, split, audit = validate_preferences(args.data_file, args.split_file, source)
    test = load_test(args.source, args.local_test_file, args.dataset_revision) if 'test' in args.splits else []
    require(bool(test) or 'test' not in args.splits, 'Test split is empty')
    items = {'validation': validation_items(source, split['val_indices']),
             'test': validation_items(test, list(range(len(test))))}
    for item in items['test']:
        item.question_id = item.question_id.replace('medqa4-', 'medqa4-test-')

    items = {name: rows[:args.n] if args.n else rows for name, rows in items.items() if name in args.splits}

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, set_seed
    require(torch.cuda.is_available(), 'CUDA is required for model evaluation')
    bf16 = torch.cuda.is_bf16_supported() if args.compute_dtype == 'auto' else args.compute_dtype == 'bf16'
    require(not bf16 or torch.cuda.is_bf16_supported(), 'The GPU does not support BF16')
    dtype = torch.bfloat16 if bf16 else torch.float16
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(model_name, **model_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = dict(model_kwargs, dtype=dtype, device_map={'': 0}, attn_implementation='sdpa')
    if args.quantization == '4bit':
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
    model.eval()
    manifest = {'model': model_name, 'requested_revision': args.revision,
                'resolved_model_revision': getattr(model.config, '_commit_hash', None),
                'dataset_revision': args.dataset_revision, 'quantization': args.quantization,
                'compute_dtype': str(dtype), 'data_audit': audit, 'test_sha256': object_hash(test),
                'counts': {name: len(rows) for name, rows in items.items()},
                'protocol': 'Direct and/or dpo-cot-v1; full-vocabulary option probabilities',
                'adapter': str(args.adapter) if args.adapter else None,
                'model_name': args.model_name, 'modes': args.modes,
                'cot_max_new_tokens': args.cot_max_new_tokens,
                'cot_max_context_tokens': args.cot_max_context_tokens, 'seed': 42,
                'selection_policy': 'Test metrics are descriptive only; never use them for tuning.'}
    write_json(args.output_dir / 'manifest.json', manifest)
    summary = {}
    for name, rows in items.items():
        summary[name] = {}
        for mode in dict.fromkeys(args.modes):
            summary[name][mode] = evaluate_validation(
                model, tokenizer, rows, args.batch_size, dtype,
                args.output_dir / name / mode, args.model_name, mode=mode,
                cot_max_new_tokens=args.cot_max_new_tokens, cot_max_context_tokens=args.cot_max_context_tokens)
            prediction_file = args.output_dir / name / mode / f'{args.model_name}_predictions.csv'
            import pandas as pd
            frame = pd.read_csv(prediction_file)
            frame['split'] = name
            frame.to_csv(prediction_file, index=False)
            print(name, mode, json.dumps(summary[name][mode]), flush=True)
    write_json(args.output_dir / 'summary.json', summary)


# Final three-dataset direct evaluation and cross-method reporting.
REPO = Path(__file__).resolve().parents[2]
DATASETS = {'medqa': 1273, 'medmcqa': 4183, 'pubmedqa': 1000}
MODEL_NAME = 'dpo_bf16_seed1_step208'
RUN_NAME = 'dpo_bf16_lora_3epochs_seed1_lr1e-5_beta0p1_r16_drop0p05_bs4_ga4'
SFT_MODELS = ['base_bf16', 'sft_seed42', 'sft_seed123']
GRPO_MODELS = ['base', 'grpo_lr1e-4_seed1', 'grpo_lr1e-4_seed2']


def metadata_file(folder, model, dataset):
    tag = 'medqa4' if dataset == 'medqa' else dataset
    return Path(folder) / f'preds_{model}_{tag}_direct_meta.json'


def check_metadata(meta, dataset):
    """Require the primary direct protocol, full reporting split, and BF16 weights."""
    expected = {'dataset': dataset, 'n_items': DATASETS[dataset], 'mode': 'direct',
                'prompt_version': 'direct-v1', 'quantization': 'none',
                'compute_dtype': 'torch.bfloat16', 'system_prompt': None}
    for key, value in expected.items():
        if key not in meta or meta[key] != value:
            raise ValueError(f'Incompatible {dataset} metadata: {key} must equal {value!r}')
    if meta.get('medqa_subset') is not None:
        raise ValueError('MedQA training/validation subsets cannot enter final test tables')
    if dataset == 'medqa' and meta.get('num_options') != 4:
        raise ValueError('Expected four-option MedQA')
    source = meta.get('hf_source', {})
    resolved = resolve_source(dataset, num_options=4 if dataset == 'medqa' else None,
                              hf_name=source.get('hf_name'), hf_config=source.get('hf_config'),
                              split=source.get('split'))
    if resolved != resolve_source(dataset, num_options=4 if dataset == 'medqa' else None):
        raise ValueError('Unexpected final evaluation dataset or split')
    return resolved


def read_predictions(folder, model, dataset):
    meta_path = metadata_file(folder, model, dataset)
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    check_metadata(meta, dataset)
    if meta['model_name'] != model:
        raise ValueError('Prediction model name differs from requested model')
    frame = pd.read_csv(str(meta_path).replace('_meta.json', '.csv'), dtype={'question_id': str})
    if len(frame) != DATASETS[dataset] or frame.question_id.isna().any() or frame.question_id.duplicated().any():
        raise ValueError('Missing or duplicate final evaluation questions')
    for key, value in {'dataset': dataset, 'model_name': model, 'eval_mode': 'direct'}.items():
        if not (frame[key] == value).all():
            raise ValueError(f'Mixed prediction {key}')
    expected_options = 3 if dataset == 'pubmedqa' else 4
    option_letters = list('ABCD')[:expected_options]
    raw_probs = frame[[f'prob_{letter}' for letter in option_letters]].to_numpy(dtype=float)
    if not np.isfinite(raw_probs).all():
        raise ValueError('Missing or nonfinite answer-option probabilities')
    probs, gold = prob_matrix(frame)
    if not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError('Invalid probabilities')
    if not (frame.n_options == expected_options).all():
        raise ValueError('Unexpected number of answer options')
    if not np.allclose(frame.confidence.to_numpy(dtype=float), probs.max(1), atol=1e-6):
        raise ValueError('Stored confidence differs from option probabilities')
    if not np.array_equal(frame.correct.to_numpy(), (probs.argmax(1) == gold).astype(int)):
        raise ValueError('Stored correctness differs from option probabilities')
    compute_metrics(frame)
    return frame, meta


def peer_rows(folder, names, method):
    summary = pd.read_csv(Path(folder) / 'summary.csv')
    records, provenance = [], []
    for name in names:
        for dataset, count in DATASETS.items():
            selected = summary[(summary.model_name == name) & (summary.dataset == dataset)
                               & (summary.eval_mode == 'direct')]
            if len(selected) != 1 or int(selected.iloc[0]['n']) != count:
                raise ValueError(f'Missing or incomplete peer summary: {name}/{dataset}')
            path = metadata_file(folder, name, dataset)
            meta = json.loads(path.read_text(encoding='utf-8'))
            source = check_metadata(meta, dataset)
            if meta['model_name'] != name:
                raise ValueError('Peer metadata model name mismatch')
            values = selected.iloc[0]
            for key in ('accuracy', 'mean_confidence', 'ece', 'brier', 'nll', 'hc_wrong_rate'):
                if not np.isfinite(values[key]) or values[key] < 0:
                    raise ValueError(f'Invalid peer metric: {name}/{dataset}/{key}')
            for key in ('accuracy', 'mean_confidence', 'ece', 'hc_wrong_rate'):
                if values[key] > 1:
                    raise ValueError(f'Peer metric outside [0, 1]: {name}/{dataset}/{key}')
            if not 0 <= values['hc_count'] <= count:
                raise ValueError('Invalid peer high-confidence count')
            records.append({'method': method, **selected.iloc[0].to_dict(), 'source': str(folder),
                            'evidence': 'peer_summary_only'})
            provenance.append({'model': name, 'dataset': dataset, 'resolved_source': source,
                               'metadata_file': str(path), 'metadata': meta,
                               'limitation': 'Raw peer predictions and pinned data/model revisions are unavailable locally.'})
    return records, provenance


def paired_analysis(base, dpo, seed=42):
    """Paired bootstrap and correction/regression counts; never select checkpoints."""
    left = base.set_index('question_id').sort_index()
    right = dpo.set_index('question_id').sort_index()
    if not left.index.equals(right.index) or not left.gold.equals(right.gold):
        raise ValueError('Base/DPO question identities or labels differ')
    b, d = left.correct.to_numpy(dtype=int), right.correct.to_numpy(dtype=int)
    difference = d - b
    rng = np.random.default_rng(seed)
    draws = np.array([difference[rng.integers(0, len(b), len(b))].mean() for _ in range(2000)])
    return {'n': len(b), 'accuracy_delta': float(difference.mean()),
            'delta_ci95_low': float(np.quantile(draws, .025)),
            'delta_ci95_high': float(np.quantile(draws, .975)),
            'corrected': int(((b == 0) & (d == 1)).sum()),
            'regressed': int(((b == 1) & (d == 0)).sum()),
            'bootstrap_seed': seed, 'bootstrap_replicates': 2000}


def build_report(output, report_dir, sft_dir=None, grpo_dir=None):
    """Validate all inputs before writing a complete comparison report."""
    report_dir = Path(report_dir)
    if report_dir.exists() and any(report_dir.iterdir()):
        raise ValueError('Report directory must be empty; choose a new report directory')
    sft_dir = Path(sft_dir or REPO / 'results_summary/sft')
    grpo_dir = Path(grpo_dir or REPO / 'results_summary/grpo/eval_test')
    records, provenance, paired = [], [], []
    local, plot_frames = {}, []
    for method, model, folder in [('Base', 'base_bf16_local', Path(output) / 'base'),
                                  ('DPO', MODEL_NAME, Path(output) / 'dpo')]:
        frames = []
        for dataset in DATASETS:
            frame, meta = read_predictions(folder, model, dataset)
            local[(method, dataset)] = frame
            frames.append(frame)
            records.append({'method': method, 'model_name': model, 'dataset': dataset,
                            'eval_mode': 'direct', **compute_metrics(frame), 'source': str(folder),
                            'evidence': 'local_full_predictions'})
            provenance.append({'model': model, 'dataset': dataset,
                               'resolved_source': check_metadata(meta, dataset), 'metadata': meta})
        plot_frames.append(pd.concat(frames))
    for folder, models, method in [
        (sft_dir, SFT_MODELS, 'SFT'),
        (grpo_dir, GRPO_MODELS, 'GRPO')]:
        rows, sources = peer_rows(folder, models, method)
        for row in rows:
            if row['model_name'] in {'base', 'base_bf16'}:
                row['method'] = f'Base ({method} environment)'
        records.extend(rows)
        provenance.extend(sources)
    for dataset in DATASETS:
        paired.append({'dataset': dataset, **paired_analysis(local[('Base', dataset)], local[('DPO', dataset)])})
        token_tables = [p['metadata']['letter_token_ids'] for p in provenance if p['dataset'] == dataset]
        if any(table != token_tables[0] for table in token_tables[1:]):
            raise ValueError(f'Letter-token definitions differ across models for {dataset}')
    report_dir.mkdir(parents=True, exist_ok=True)
    for frame in plot_frames:
        summarize(frame, out_dir=str(report_dir), plots=True)
    summary = pd.DataFrame(records)
    summary['hc_coverage'] = summary.hc_count / summary.n
    summary.to_csv(report_dir / 'all_direct_results.csv', index=False)
    primary = summary[summary.method.isin(['Base', 'SFT', 'DPO', 'GRPO'])].copy()
    primary.to_csv(report_dir / 'direct_comparison.csv', index=False)
    metrics = ['accuracy', 'mean_confidence', 'ece', 'nll', 'brier', 'hc_wrong_rate', 'hc_coverage']
    grouped = primary.groupby(['dataset', 'method'])[metrics].agg(['mean', 'std'])
    grouped.columns = ['_'.join(x) for x in grouped.columns]
    grouped['n_runs'] = primary.groupby(['dataset', 'method']).size()
    grouped.reset_index().to_csv(report_dir / 'method_summary.csv', index=False)
    pd.DataFrame(paired).to_csv(report_dir / 'dpo_paired_vs_base.csv', index=False)
    # Compare each method against the baseline recorded in its own environment.
    deltas = []
    for method, baseline in [('SFT', 'Base (SFT environment)'), ('GRPO', 'Base (GRPO environment)'), ('DPO', 'Base')]:
        for dataset in DATASETS:
            base = summary[(summary.method == baseline) & (summary.dataset == dataset)].iloc[0]
            for _, row in summary[(summary.method == method) & (summary.dataset == dataset)].iterrows():
                deltas.append({'method': method, 'model_name': row.model_name, 'dataset': dataset,
                               'baseline_model': base.model_name,
                               **{f'delta_{key}': float(row[key] - base[key]) for key in metrics}})
    pd.DataFrame(deltas).to_csv(report_dir / 'deltas_vs_own_base.csv', index=False)
    write_json(report_dir / 'provenance.json', {'protocol': 'direct-v1; BF16 unquantized; ECE 15 bins; high-confidence threshold 0.9',
        'datasets': DATASETS, 'sources': provenance,
        'selection': 'DPO epoch 1 / step 208 selected on MedQA validation before final evaluation.',
        'limitations': ['DPO has one training seed; SFT/GRPO have two.',
                       'Peer results use different hardware/library versions and are reused rather than rerun.',
                       'Legacy metadata does not pin model/dataset revisions; exact identity across peer runs is unverified.',
                       'PubMedQA pqa_labeled train is used only as a held-out transfer evaluation set.',
                       'All metrics are raw; temperature-scaled validation metrics are excluded.']})
    write_json(report_dir / 'summary.json', primary.to_dict(orient='records'))
    (report_dir / 'README.md').write_text(
        '# Final direct evaluation\n\n'
        'MedQA test (1273), MedMCQA validation (4183), and PubMedQA pqa_labeled train (1000). '
        'The latter two are held-out transfer evaluation sets; they are not used for tuning.\n\n'
        'direct_comparison.csv contains base, two SFT seeds, one DPO seed, and two GRPO seeds. '
        'method_summary.csv contains per-method means and sample standard deviations; '
        'single-run standard deviations are intentionally undefined. '
        'all_direct_results.csv also retains peer-environment base results. '
        'deltas_vs_own_base.csv compares methods to their corresponding environment baseline.\n\n'
        'The local base and DPO have full predictions, reliability diagrams, and paired bootstrap results. '
        'SFT/GRPO reuse existing team summaries; raw peer predictions are not available locally. '
        'No new SFT/GRPO training or evaluation is implied. Different environments and unpinned legacy '
        'revisions limit exact cross-run comparability; inspect provenance.json. '
        'These are raw probabilities, not temperature-scaled outputs.\n', encoding='utf-8')
    return primary


def final_direct_main(argv=None):
    parser = argparse.ArgumentParser(description='Run the final Base/SFT/DPO/GRPO direct comparison.')
    parser.add_argument('--model', default=str(REPO.parent / 'Qwen2.5-3B-Instruct'))
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--output_dir', type=Path, default=REPO / 'outputs/dpo_direct_final_20261123')
    parser.add_argument('--report_dir', type=Path, default=REPO / 'results_summary/direct_comparison')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--sft_results', type=Path, default=REPO / 'results_summary/sft')
    parser.add_argument('--grpo_results', type=Path, default=REPO / 'results_summary/grpo/eval_test')
    parser.add_argument('--report_only', action='store_true')
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error('--batch_size must be positive')
    if args.report_dir.exists() and any(args.report_dir.iterdir()):
        parser.error('Use a new report directory to preserve existing results')
    # Fail before expensive inference if the existing team results are incompatible.
    peer_rows(args.sft_results, SFT_MODELS, 'SFT')
    peer_rows(args.grpo_results, GRPO_MODELS, 'GRPO')
    if not args.report_only:
        if args.adapter is None or not (args.adapter / 'adapter_model.safetensors').is_file():
            parser.error('Provide the validation-selected DPO adapter directory')
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            parser.error('Use a new output directory, or --report_only for completed predictions')
        selection_file = REPO / 'outputs' / RUN_NAME / 'best_validation.json'
        if not selection_file.is_file():
            selection_file = REPO / 'results_summary/dpo/training_seed1/best_validation.json'
        selection = json.loads(selection_file.read_text(encoding='utf-8'))
        if selection['step'] != 208:
            parser.error('This reporting protocol expects the previously selected step-208 adapter')
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.output_dir / 'evaluation_plan.json', {
            'model': args.model, 'adapter': str(args.adapter.resolve()), 'selection': selection,
            'adapter_sha256': hashlib.sha256((args.adapter / 'adapter_model.safetensors').read_bytes()).hexdigest(),
            'datasets': {name: resolve_source(name, num_options=4 if name == 'medqa' else None) for name in DATASETS},
            'quantization': 'none', 'compute_dtype': 'bf16', 'mode': 'direct', 'batch_size': args.batch_size,
            'policy': 'Report only; no test-driven checkpoint selection or temperature fitting.'})
        for folder, name, adapter in [('base', 'base_bf16_local', None), ('dpo', MODEL_NAME, args.adapter)]:
            command = [sys.executable, '-B', '-u', '-m', 'eval.evaluate', '--dataset', *DATASETS,
                       '--base_model', args.model, '--model_name', name, '--quantization', 'none',
                       '--compute_dtype', 'bf16', '--batch_size', str(args.batch_size), '--mode', 'direct',
                       '--out_dir', str(args.output_dir / folder), '--check_batch_consistency']
            if adapter:
                command += ['--adapter', str(adapter)]
            process = subprocess.Popen(command, cwd=REPO)
            try:
                if process.wait() != 0:
                    raise RuntimeError(f'Evaluation failed for {name}; inspect logs and retain partial outputs separately')
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                raise
    result = build_report(args.output_dir, args.report_dir, args.sft_results, args.grpo_results)
    print(result[['method', 'model_name', 'dataset', 'n', 'accuracy', 'ece', 'nll']].to_string(index=False))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'final-direct':
        return final_direct_main(argv[1:])
    return posthoc_main(argv)


if __name__ == '__main__':
    main()
