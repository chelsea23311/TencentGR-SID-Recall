"""Train-only SID prefix priors and fixed-weight constrained decoding."""
import argparse
from collections import Counter
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import improve_generative_recall as h
import local_sid_recall as e


class TrainingPrefixPrior:
    def __init__(self, trie, vocab_size, rows, indices, config, output=None):
        self.trie, self.vocab_size = trie, vocab_size
        self.use_actions = config.get('use_actions', True)
        device = trie.leaf_rids.device
        train = [rows['train'][i] for i in indices['train']]
        assert all(r['cutoff'] < config.get('validation_start_utc', 1747440000) for r in train)
        counts = Counter(r['target'] for r in train)
        rids = trie.leaf_rids.cpu().numpy()
        levels = [None] * (trie.length + 1)
        levels[-1] = np.array([counts[int(rid)] + 0.01 for rid in rids], dtype=np.float64)
        for depth in reversed(range(trie.length)):
            table = trie.transitions[depth]
            parents, columns = (table >= 0).nonzero(as_tuple=True)
            children = table[parents, columns].long().cpu().numpy()
            levels[depth] = np.bincount(parents.cpu().numpy(), weights=levels[depth+1][children], minlength=len(table))
        self.masses = [torch.from_numpy(v.astype(np.float32)).to(device) for v in levels]
        self.root_tokens = trie.tokens[0]
        self.root_count = len(self.root_tokens)
        roots = self.root_tokens.cpu().numpy()
        source = np.load(Path(config['feature_common']) / 'train_sources.npy', mmap_mode='r')
        ix = np.asarray(indices['train'], dtype=np.int64)
        tokens = source[ix, ::4, 0]
        positions = np.searchsorted(roots, tokens)
        known = (positions < len(roots)) & (roots[positions.clip(max=len(roots)-1)] == tokens)
        order = np.arange(tokens.shape[1])[None, :]
        last = np.where(known, order, -1).max(1)
        if self.use_actions:
            clicked = np.where(known & (source[ix, ::4, 1] == 2), order, -1).max(1)
            last = np.where(clicked >= 0, clicked, last)
        contexts = np.where(last >= 0, positions[np.arange(len(ix)), last.clip(min=0)], len(roots))
        labels = np.load(Path(config['feature_common']) / 'train_labels.npy')[ix, 0]
        targets = np.searchsorted(roots, labels)
        assert np.array_equal(roots[targets], labels)
        transitions = np.zeros((len(roots)+1, len(roots)), dtype=np.int64)
        np.add.at(transitions, (contexts, targets), 1)
        children = trie.transitions[0][0].long().cpu().numpy()
        base = levels[1][children] / levels[0][0]
        conditional = (transitions + 100.0 * base[None, :]) / (transitions.sum(1, keepdims=True) + 100.0)
        conditional[-1] = base
        self.conditional = torch.from_numpy(conditional.astype(np.float32)).to(device)

    def context(self, source):
        tokens = source[:, ::4, 0]
        positions = torch.searchsorted(self.root_tokens, tokens.contiguous())
        known = (positions < self.root_count) & (self.root_tokens[positions.clamp_max(self.root_count-1)] == tokens)
        order = torch.arange(tokens.shape[1], device=source.device)[None, :]
        last = torch.where(known, order, -1).max(1).values
        if self.use_actions:
            clicked = torch.where(known & source[:, ::4, 1].eq(2), order, -1).max(1).values
            last = torch.where(clicked >= 0, clicked, last)
        chosen = positions.gather(1, last.clamp_min(0)[:, None]).squeeze(1)
        return torch.where(last >= 0, chosen, self.root_count).long()

    def log_prob(self, paths, context, family):
        batch, width, depth = paths.shape
        result = torch.full((batch, width, self.vocab_size), -torch.inf, device=paths.device)
        if depth == self.trie.length:
            result[:, :, e.EOS] = 0
            return result
        states = torch.zeros((batch, width), dtype=torch.long, device=paths.device)
        for j in range(depth):
            columns = torch.searchsorted(self.trie.tokens[j], paths[:, :, j].contiguous())
            states = self.trie.transitions[j][states, columns].long()
        children = self.trie.transitions[depth][states]
        probability = self.masses[depth+1][children.clamp_min(0).long()] / self.masses[depth][states][:, :, None]
        if depth == 0 and family != 'global':
            probability = self.conditional[context][:, None, :].expand(-1, width, -1)
        result[:, :, self.trie.tokens[depth]] = probability.log().masked_fill(children < 0, -torch.inf)
        return result


class CalibratedSearch:
    def __init__(self, prior, setting):
        self.prior, self.setting = prior, setting

    def __call__(self, model, source, trie, beam_size, trace=False):
        weight, temperature = self.setting['model_weight'], self.setting['temperature']
        context = self.prior.context(source)
        memory, mask = model.encode(source) if weight > 0 else (None, None)

        def next_logits(paths):
            batch, width, depth = paths.shape
            prior = self.prior.log_prob(paths, context, self.setting['prior'])
            if weight == 0:
                return prior
            target = torch.cat([torch.full((batch, width, 1), e.BOS, device=source.device), paths], dim=-1)
            logits = model.decode(target.reshape(batch*width, depth+1), memory.repeat_interleave(width, 0),
                                  mask.repeat_interleave(width, 0))[:, -1].reshape(batch, width, -1)
            if weight == 1:
                return logits.float() / temperature
            model_logp = F.log_softmax(logits.float() / temperature, dim=-1)
            return torch.logaddexp(model_logp + math.log(weight), prior + math.log1p(-weight))
        return e.beam_search(next_logits, trie, len(source), beam_size, source.device, trace)


def load_selected(root):
    selected = e.read_json(root / 'uncalibrated_validation_selection.json')
    folder = Path(selected['candidates'][selected['selected']]['folder'])
    data = e.load_model(folder, 'A')
    config, vocab, rows, encoded, indices, checkpoint, model, trie = data
    prior = TrainingPrefixPrior(trie, len(vocab['id_to_token']), rows, indices, config)
    return folder, data, prior


@torch.inference_mode()
def run(root):
    metrics_file = root / 'final_evaluation/metrics.json'
    if metrics_file.exists():
        print(e.read_json(metrics_file), flush=True)
        return e.read_json(metrics_file)
    folder, data, prior = load_selected(root)
    config, vocab, rows, encoded, indices, checkpoint, model, trie = data
    frozen_file = root / 'frozen_selection_before_test.json'
    if frozen_file.exists():
        frozen = e.read_json(frozen_file)
        if frozen['checkpoint_epoch'] != checkpoint['epoch']:
            raise ValueError('Checkpoint changed after freezing the decoding configuration')
    else:
        setting = {key: config[key] for key in ('model_weight', 'temperature', 'prior')}
        e.model_search = CalibratedSearch(prior, setting)
        validation = e.evaluate(model, trie, encoded['validation'], rows['validation'], indices['validation'], config)
        frozen = {'source_folder': str(folder), 'checkpoint_epoch': checkpoint['epoch'],
                  'setting': setting, 'validation': validation}
        e.save_json(frozen_file, frozen)
    e.model_search = CalibratedSearch(prior, frozen['setting'])
    directory = metrics_file.parent
    directory.mkdir(exist_ok=False)
    result = {split: e.evaluate(model, trie, encoded[split], rows[split], indices[split], config,
                               directory / f'{split}_predictions.jsonl') for split in ('validation', 'test')}
    result['checkpoint_epoch'] = checkpoint['epoch']
    result['parameters'] = sum(p.numel() for p in model.parameters())
    e.save_json(metrics_file, result)
    print('FINAL', result, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'evaluate'])
    parser.add_argument('--root', type=Path, default=h.DEFAULT_ROOT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    h.install()
    run(args.root)
