"""Train the fixed text-SID model; actions are disabled by default."""
import argparse
import gc
import os
from pathlib import Path
import shutil
import torch
import generative_feature_ablation as g
import local_sid_recall as e

PROJECT = Path(__file__).resolve().parent
SOURCE = PROJECT / 'outputs/generative_features_20261122_v1/actions_text'
DEFAULT_ROOT = PROJECT / 'outputs/generative_text_no_actions_20261126_v1'


class ImprovedTransformer(g.FusionTransformer):
    def decode(self, target, memory, memory_mask):
        logits = super().decode(target, memory, memory_mask)
        return logits / self.scale if self.output_mode == 'scaled_tied' else logits

    def __init__(self, vocab_size, config, dropout=None):
        super().__init__(vocab_size, config, dropout)
        self.output_mode = config.get('output_mode', 'scaled_tied')


def install():
    g.install()
    e.SIDTransformer = ImprovedTransformer


def prepare(root, use_actions=False, epochs=None, resume_from=None, data_source=None):
    folder = root / 'model'
    if (folder / 'config.json').exists():
        if e.read_json(folder / 'config.json')['use_actions'] != use_actions:
            raise ValueError('Choose a new output directory when changing action features')
        if epochs is not None and e.read_json(folder / 'config.json')['epochs'] != epochs:
            raise ValueError('Choose a new output directory when changing the training budget')
        return folder
    source = resume_from if resume_from is not None else (data_source or SOURCE)
    original = e.read_json(source / 'config.json')
    if resume_from is not None:
        if original.get('use_actions', True) != use_actions:
            raise ValueError('Action features must match the source checkpoint')
        if original.get('use_image', False) or original.get('normalize_text', False):
            raise ValueError('This entry point resumes the linear-text model without images')
        if original.get('output_mode') != 'scaled_tied':
            raise ValueError('The source must use the scaled tied output head')
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'A').mkdir()
    for name in ['samples.pt', 'sample_indices.json', 'candidates.parquet', 'excluded_test_samples.parquet',
                 'A/fixed_sid_map.json', 'A/vocab.json', 'A/trie.npz', 'A/manifest.json']:
        shutil.copyfile(source / name, folder / name)
    keys = ['seed', 'encoder_layers', 'decoder_layers', 'd_model', 'nhead', 'ffn_dim', 'dropout',
            'max_history', 'learning_rate', 'weight_decay', 'batch_size', 'eval_batch_size',
            'epochs', 'beam_size', 'feature_common']
    config = {key: original[key] for key in keys}
    config.update(use_actions=use_actions, output_mode='scaled_tied', checkpoint_metric='Recall@20',
                  model_weight=0.5, temperature=1.0,
                  prior='last_click_code' if use_actions else 'last_event_code')
    for key in ['validation_start_utc', 'test_start_utc', 'test_end_utc']:
        if key in original:
            config[key] = original[key]
    if epochs is not None:
        config['epochs'] = epochs
    if resume_from is not None:
        formal = folder / 'A/formal'
        formal.mkdir()
        for name in ['last.pt', 'best.pt']:
            checkpoint = torch.load(source / 'A/formal' / name, map_location='cpu', weights_only=False)
            # Preserve weights, AdamW moments and RNG; migrate only the new budget
            # and strip unused configuration metadata from the copied checkpoint.
            for key in keys:
                if checkpoint['config'][key] != original[key]:
                    raise ValueError(f'Source checkpoint configuration differs: {key}')
            if checkpoint['config'].get('use_actions', True) != use_actions:
                raise ValueError('Source checkpoint uses different action features')
            if config['epochs'] <= checkpoint['epoch']:
                raise ValueError('The new budget must exceed the saved epoch')
            checkpoint['config'] = config
            torch.save(checkpoint, formal / name)
        shutil.copyfile(source / 'A/formal/training.jsonl', formal / 'training.jsonl')
        for stage in ['overfit', 'smoke']:
            (folder / 'A' / stage).mkdir()
            shutil.copyfile(source / 'A' / stage / 'result.json', folder / 'A' / stage / 'result.json')
    e.save_json(folder / 'config.json', config)
    e.save_json(root / 'uncalibrated_validation_selection.json', {
        'selected': 'model', 'candidates': {'model': {'folder': str(folder.resolve())}}})
    return folder


def train(root, use_actions=False, epochs=None, resume_from=None, patience=10, data_source=None):
    folder = prepare(root, use_actions, epochs, resume_from, data_source)
    diagnostic = folder / 'A/overfit_strict_lr0.0003'
    if not (folder / 'A/overfit/result.json').exists():
        if not (diagnostic / 'result.json').exists():
            e.overfit(folder, 'A', strict=True, diagnostic_lr=0.0003)
        if not e.read_json(diagnostic / 'result.json')['passed']:
            raise RuntimeError('Small-sample free generation failed')
        shutil.copytree(diagnostic, folder / 'A/overfit')
    for stage in ['smoke', 'formal']:
        directory = folder / 'A' / stage
        if not (directory / 'result.json').exists():
            resume = (directory / 'last.pt').exists() or (directory / 'in_progress.pt').exists()
            e.train(folder, 'A', resume=resume, smoke=stage == 'smoke', patience=patience)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'run'])
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--use-actions', action='store_true')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--patience', type=int, default=10, help='Stop after this many epochs without a strict validation improvement')
    parser.add_argument('--resume-from', type=Path, help='Source model folder containing config.json and A/formal/last.pt')
    parser.add_argument('--source', dest='data_source', type=Path, help='Prepared samples, fixed SID and text-cache template directory')
    args = parser.parse_args()
    if args.patience < 1 or (args.epochs is not None and args.epochs < 1):
        parser.error('epochs and patience must be positive')
    if args.resume_from is not None and args.data_source is not None:
        parser.error('Use either --source for fresh training or --resume-from for continuation')
    os.chdir(PROJECT)
    torch.set_num_threads(4)
    install()
    train(args.root, args.use_actions, args.epochs, args.resume_from, args.patience, args.data_source)
    if args.command == 'run':
        import calibrate_sid_prior as c
        c.run(args.root)
