"""Text-feature encoder and loading of the existing fixed-SID samples."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import local_sid_recall as e

BASE_MODEL = e.SIDTransformer


class FusionTransformer(BASE_MODEL):
    def __init__(self, vocab_size, config, dropout=None):
        super().__init__(vocab_size, config, dropout)
        dim = config['d_model']
        self.use_actions = config.get('use_actions', True)
        if self.use_actions:
            self.actions = nn.Embedding(3, dim, padding_idx=0)
        common = Path(config['feature_common'])
        self.text_table = np.load(common / 'text81.npy', mmap_mode='r')
        self.text_present = np.load(common / 'text81_present.npy', mmap_mode='r')
        self.text_projection = nn.Linear(32, dim)
        self.missing_text = nn.Parameter(torch.zeros(dim))

    def encode(self, source):
        tokens = source[:, :, 0]
        # Without actions, source has exactly two columns: SID token, text row.
        feature_ids = source[:, ::4, -1].detach().cpu().numpy()
        hidden = self.embed(tokens)
        if self.use_actions:
            hidden = hidden + self.actions(source[:, :, 1])
        values = torch.from_numpy(np.array(self.text_table[feature_ids], dtype=np.float32)).to(source.device)
        present = torch.from_numpy(np.array(self.text_present[feature_ids])).to(source.device)
        projected = self.text_projection(values)
        projected = torch.where(present[..., None], projected, self.missing_text)
        hidden = hidden + projected.repeat_interleave(4, dim=1)[:, :tokens.shape[1]]
        mask = tokens.eq(e.PAD)
        return self.transformer.encoder(hidden, src_key_padding_mask=mask), mask


def load_data(root, method='A'):
    config = e.read_json(root / 'config.json')
    folder = root / method
    manifest = e.read_json(folder / 'manifest.json')
    vocab = e.read_json(folder / 'vocab.json')
    # These checks prevent loading a checkpoint with a different SID vocabulary.
    for name, key in [('fixed_sid_map.json', 'sid_source_sha256'), ('vocab.json', 'vocab_sha256'), ('trie.npz', 'trie_sha256')]:
        if e.file_hash(folder / name) != manifest[key]:
            raise ValueError(f'Incompatible SID artifact: {name}')
    rows = torch.load(root / 'samples.pt', map_location='cpu', weights_only=False)
    indices = e.read_json(root / 'sample_indices.json')
    common = Path(config['feature_common'])
    if e.read_json(common / 'encoded_complete.json')['sid_sha256'] != manifest['sid_source_sha256']:
        raise ValueError('Encoded samples use a different SID mapping')
    encoded = {}
    for split, samples in rows.items():
        source = np.load(common / f'{split}_sources.npy', mmap_mode='r')
        if not config.get('use_actions', True):
            source = source[:, :, ::2]  # Keep token/text-row; remove the action column.
        lengths = np.load(common / f'{split}_lengths.npy')
        labels = np.load(common / f'{split}_labels.npy')
        encoded[split] = [(source[i, :int(lengths[i])], labels[i].tolist() if labels[i, 0] >= 0 else None)
                          for i in range(len(samples))]
    return config, manifest, vocab, rows, encoded, indices


def model_checks(model, encoded, indices, device):
    model.eval()
    with torch.no_grad():
        source, decoder, labels = e.collate(encoded, indices[:2], device)
        original = model(source, decoder)
        changed = decoder.clone()
        changed[:, -1] = (changed[:, -1] + 1) % model.embedding.num_embeddings
        assert torch.allclose(original[:, :-1], model(source, changed)[:, :-1], atol=2e-5, rtol=1e-4)
        padded = F.pad(source, (0, 0, 0, 1), value=0)
        assert torch.allclose(original, model(padded, decoder), atol=3e-5, rtol=1e-4)
        assert (labels[:, -1] == e.EOS).all()
        assert source.shape[-1] == (3 if model.use_actions else 2)


def install():
    e.SIDTransformer = FusionTransformer
    e.load_data = load_data
    e.model_checks = model_checks
