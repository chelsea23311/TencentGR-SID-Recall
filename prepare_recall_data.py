"""Build samples, A SIDs and text caches from raw TencentGR data in a NEW directory."""
import argparse
import gc
from pathlib import Path
import random
import shutil
import time
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

import local_sid_recall as e
from prepare_tencentgr import midnight_utc, user_samples
import retrain_local_sid_pipeline as q


def collect_samples(shard, base_count, train_count, seed, history_limit, dates):
    users = pq.read_table(shard, columns=['user_id'])['user_id'].to_pylist()
    if len(users) != len(set(users)) or not 1 <= base_count <= train_count <= len(users):
        raise ValueError('Expected unique users and base_users <= train_users <= shard users')
    base_order = [users[i] for i in random.Random(seed).sample(range(len(users)), base_count)]
    base = set(base_order)
    added = set(random.Random(seed).sample(sorted(set(users) - base), train_count - base_count))
    selected = base | added
    selection = pa.array(sorted(selected), type=pa.int64())
    original, extra, base_ads, fit_ads, found = {}, [], set(), set(), set()

    def rows_for(uid, events, train_only=False):
        for split, sample in user_samples(uid, events, *dates):
            if train_only and split != 'train':
                continue
            history = sample['history'][-history_limit:]
            yield split, {'user_id': uid, 'cutoff': sample['cutoff_timestamp'],
                'history': [v['item_id'] for v in history], 'target': sample['target']['item_id'],
                'history_actions': [v['action_type'] for v in history]}

    for batch in pq.ParquetFile(shard).iter_batches(batch_size=512, columns=['user_id', 'seq']):
        chosen = batch.filter(pc.is_in(batch.column('user_id'), value_set=selection))
        for user in chosen.to_pylist():
            uid, events = user['user_id'], user['seq'] or []
            found.add(uid)
            fit_ads.update(v['item_id'] for v in events if v and v['action_type'] in (0, 1)
                           and v['timestamp'] < dates[0])
            if uid in base:
                original[uid] = list(rows_for(uid, events))
                base_ads.update(v['item_id'] for v in events if v and v['action_type'] in (0, 1))
            else:
                extra.extend(row for _, row in rows_for(uid, events, train_only=True))
    if found != selected:
        raise ValueError('Some selected users are absent from the raw sequence shard')
    rows = {split: [] for split in ('train', 'validation', 'test')}
    # Match the original sampled-user order, then append added users in shard order.
    for uid in base_order:
        for split, row in original[uid]:
            rows[split].append(row)
    rows['train'].extend(extra)
    for samples in rows.values():
        for i, row in enumerate(samples):
            row['source_index'] = i
    return rows, selected, base_ads, fit_ads


def pack_features(root, rids, matrix):
    common = root / 'common'
    common.mkdir()
    rows = torch.load(root / 'samples.pt', map_location='cpu', weights_only=False)
    feature_rids = np.array(sorted({rid for samples in rows.values()
                                   for row in samples for rid in row['history']}), dtype=np.int64)
    feature_rids = np.r_[0, feature_rids]
    feature_index = {int(rid): i for i, rid in enumerate(feature_rids)}
    np.save(common / 'feature_rids.npy', feature_rids)
    text = np.zeros((len(feature_rids), 32), dtype=np.float32)
    present = np.zeros(len(text), dtype=bool)
    positions = np.searchsorted(rids, feature_rids[1:])
    safe = positions.clip(max=len(rids)-1)
    found = (positions < len(rids)) & (rids[safe] == feature_rids[1:])
    text[1:][found] = matrix[safe[found]]
    present[1:] = found
    text /= np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-12)
    np.save(common / 'text81.npy', text)
    np.save(common / 'text81_present.npy', present)
    vocab = e.read_json(root / 'A/vocab.json')
    mapping = e.read_json(root / 'A/fixed_sid_map.json')['id_to_sid']
    tokens = {int(rid): [vocab['position_lookup'][d][str(v)] for d, v in enumerate(sid)]
              for rid, sid in mapping.items()}
    max_length = e.read_json(root / 'config.json')['max_history'] * 4
    for split, samples in rows.items():
        source = np.lib.format.open_memmap(common / f'{split}_sources.npy', mode='w+',
                                          dtype=np.int32, shape=(len(samples), max_length, 3))
        source[:] = 0
        lengths = np.empty(len(samples), dtype=np.int16)
        labels = np.full((len(samples), 4), -1, dtype=np.int32)
        for i, row in enumerate(samples):
            lengths[i] = max(1, len(row['history']) * 4)
            for j, (rid, action) in enumerate(zip(row['history'], row['history_actions'])):
                source[i, j*4:j*4+4, 0] = tokens.get(rid, [3, 4, 5, 6])
                source[i, j*4:j*4+4, 1] = action + 1
                source[i, j*4:j*4+4, 2] = feature_index[rid]
            if not row['history']:
                source[i, 0, 0] = e.BOS
            if row['target'] in tokens:
                labels[i] = tokens[row['target']]
        source.flush()
        source._mmap.close()
        del source
        np.save(common / f'{split}_lengths.npy', lengths)
        np.save(common / f'{split}_labels.npy', labels)
    e.save_json(common / 'encoded_complete.json', {
        'sid_sha256': e.file_hash(root / 'A/fixed_sid_map.json')})


def prepare(args):
    data, output = args.data.resolve(), args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    shards = sorted((data / 'seq').glob('part-00000-*.parquet'))
    if len(shards) != 1 or not (data / 'indexer.pkl').is_file():
        raise FileNotFoundError('Provide the first seq shard, indexer.pkl and all five text81 shards')
    dates = (args.validation_start, args.test_start, args.test_end)
    rows, selected, base_ads, fit_ads = collect_samples(
        shards[0], args.base_users, args.train_users, args.seed, args.max_history, dates)
    print('Raw samples:', {s: len(v) for s, v in rows.items()}, flush=True)
    vectors = q.read_text_vectors(data, base_ads | fit_ads)
    rids = np.array(sorted(vectors), dtype=np.int64)
    matrix = np.stack([vectors[int(rid)] for rid in rids])
    del vectors
    gc.collect()
    fit_mask = np.isin(rids, np.array(sorted(fit_ads), dtype=np.int64))
    if fit_mask.sum() < 256:
        raise ValueError('At least 256 training-period ads with valid text vectors are required')
    catalog = set(rids.tolist())
    indices = {'train': [i for i, r in enumerate(rows['train']) if r['target'] in catalog],
               'validation': list(range(len(rows['validation']))),
               'test': [i for i, r in enumerate(rows['test']) if r['target'] in catalog],
               'smoke_validation': list(range(min(32, len(rows['validation']))))}
    config = {'seed': args.seed, 'encoder_layers': 2, 'decoder_layers': 2, 'd_model': 128,
        'nhead': 4, 'ffn_dim': 512, 'dropout': 0.1, 'max_history': args.max_history,
        'learning_rate': 0.0003, 'weight_decay': 0.01, 'batch_size': 128, 'eval_batch_size': 16,
        'epochs': 5, 'beam_size': 32, 'checkpoint_metric': 'Recall@20',
        'feature_common': str(output / 'common'), 'validation_start_utc': dates[0],
        'test_start_utc': dates[1], 'test_end_utc': dates[2]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='prepare_recall_', dir=output.parent) as tmp:
        root, reference = Path(tmp) / 'prepared', Path(tmp) / 'samples'
        root.mkdir(); reference.mkdir()
        e.save_json(reference / 'config.json', config)
        e.save_json(reference / 'sample_indices.json', indices)
        torch.save(rows, reference / 'samples.pt')
        pq.write_table(pa.table({'user_id': sorted(selected)}), reference / 'selected_users.parquet')
        exclusions = [{'source_index': r['source_index'], 'user_id': r['user_id'], 'item_rid': r['target'],
                       'reason': 'no valid text81 / no existing SID'}
                      for r in rows['test'] if r['target'] not in catalog]
        schema = pa.schema([('source_index', pa.int64()), ('user_id', pa.int64()),
                            ('item_rid', pa.int64()), ('reason', pa.string())])
        pq.write_table(pa.Table.from_pylist(exclusions, schema=schema), reference / 'excluded_test_samples.parquet')
        del rows
        gc.collect()
        if args.sid_source is not None:
            source = args.sid_source.resolve() / 'A/fixed_sid_map.json'
            bundle = e.read_json(source)
            if set(map(int, bundle['id_to_sid'])) != catalog:
                raise ValueError('The existing SID mapping must cover exactly the reconstructed candidate catalog')
            (root / 'A').mkdir()
            shutil.copyfile(source, root / 'A/fixed_sid_map.json')
            print('Reusing fixed SID mapping; no quantizer fitting', flush=True)
        else:
            (root / 'quantization').mkdir()
            np.savez(root / 'quantization/vectors.npz', rids=rids, vectors=matrix, fit_mask=fit_mask)
            centers = q.train_kmeans(root, matrix, fit_mask, args.seed)
            q.export_sid(root, 'A', rids, matrix, fit_mask, centers)
        q.prepare_experiment(root, reference, rids)
        manifest = e.read_json(root / 'A/manifest.json')
        manifest['sid_source'] = str(output / 'A/fixed_sid_map.json')
        e.save_json(root / 'A/manifest.json', manifest)
        pack_features(root, rids, matrix)
        gc.collect()
        for attempt in range(10):
            try:
                root.rename(output)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.2)
    print('READY:', output, flush=True)
    print('Usable samples:', {s: len(v) for s, v in e.read_json(output / 'sample_indices.json').items()
                              if s in ('train', 'validation', 'test')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('tencentgr-1m'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--sid-source', type=Path, help='Existing directory with A/fixed_sid_map.json; skips quantizer fitting')
    parser.add_argument('--base-users', type=int, default=5000)
    parser.add_argument('--train-users', type=int, default=20000)
    parser.add_argument('--max-history', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--validation-start', type=midnight_utc, default=midnight_utc('2025-05-17'))
    parser.add_argument('--test-start', type=midnight_utc, default=midnight_utc('2025-05-21'))
    parser.add_argument('--test-end', type=midnight_utc, default=midnight_utc('2025-06-03'))
    args = parser.parse_args()
    if args.max_history < 1 or not args.validation_start < args.test_start < args.test_end:
        parser.error('History length must be positive and time boundaries must be increasing')
    torch.set_num_threads(4)
    prepare(args)
