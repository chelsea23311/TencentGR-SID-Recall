"""Fit A's residual K-means on training-period ads and export fixed SIDs."""
import argparse
from collections import Counter, defaultdict
import gc
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parent / 'outputs/sid_retrain_runtime'))
import joblib
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
import torch
import local_sid_recall as exp
from make_ad_sids import encode_vectors

PROJECT = Path(__file__).resolve().parent


def compact_json(path, value):
    with Path(path).open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def read_text_vectors(data, wanted):
    """Join raw text81 OIDs to the requested behavior RIDs."""
    with (data / 'indexer.pkl').open('rb') as stream:
        indexer = pickle.load(stream)
    oid_to_rid = {str(oid): rid for oid, rid in indexer['i'].items() if rid in wanted}
    del indexer
    gc.collect()
    wanted_oids = pa.array(list(oid_to_rid), type=pa.string())
    vectors = {}
    shards = sorted((data / 'mm_emb/emb_81_32_parquet').glob('*.parquet'))
    if len(shards) != 5:
        raise ValueError('Expected all five text81 Parquet shards')
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(
                batch_size=65536, columns=['anonymous_cid', 'emb']):
            matches = pc.is_in(batch.column('anonymous_cid'), value_set=wanted_oids)
            for row in batch.filter(matches).to_pylist():
                vector = np.asarray(row['emb'], dtype=np.float32)
                if vector.shape == (32,) and np.isfinite(vector).all():
                    vectors[oid_to_rid[row['anonymous_cid']]] = vector
        print('Text vectors loaded:', len(vectors), flush=True)
    return vectors


def load_vectors(root, reference):
    folder = root / 'quantization'
    folder.mkdir(exist_ok=True)
    cache = folder / 'vectors.npz'
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            return data['rids'], data['vectors'], data['fit_mask']
    selected_file = reference / 'selected_users.parquet'
    selected = set(pq.read_table(selected_file, columns=['user_id'])['user_id'].to_pylist())
    assert len(selected) == 20000
    old_catalog = set(pq.read_table(reference / 'candidates.parquet')['item_rid'].to_pylist())
    config = exp.read_json(reference / 'config.json')
    settings = config['training_population_expansion']
    cutoff = settings['new_training_data_only_before']
    shard_name = settings.get('source_shard')
    if shard_name is None:  # Compatibility with the existing prepared data.
        shard_name = exp.read_json(reference / 'data_audit.json')['training_expansion']['source_shard']
    shard = Path(shard_name)
    fit_rids, found = set(), set()
    selection = pa.array(sorted(selected), type=pa.int64())
    # Quantizer fitting sees only exposures/clicks strictly before validation.
    # First observation in these logs is never interpreted as a listing date.
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=512, columns=['user_id', 'seq']):
        chosen = batch.filter(pc.is_in(batch.column('user_id'), value_set=selection))
        for row in chosen.to_pylist():
            found.add(row['user_id'])
            fit_rids.update(e['item_id'] for e in row['seq'] if e and
                            e['action_type'] in (0, 1) and e['timestamp'] < cutoff)
    assert found == selected
    wanted = fit_rids | old_catalog
    print(f'VECTORS requested={len(wanted)} training_period_ads={len(fit_rids)}', flush=True)
    vectors = read_text_vectors(Path('tencentgr-1m'), wanted)
    assert old_catalog <= set(vectors), 'Original catalog must remain fully covered'
    rids = np.array(sorted(vectors), dtype=np.int64)
    matrix = np.stack([vectors[int(rid)] for rid in rids])
    fit_mask = np.isin(rids, np.array(sorted(fit_rids), dtype=np.int64))
    np.savez(cache, rids=rids, vectors=matrix, fit_mask=fit_mask)
    return rids, matrix, fit_mask


def train_kmeans(root, vectors, fit_mask, seed):
    folder = root / 'quantization' / 'A'
    folder.mkdir(exist_ok=True)
    centers_path = folder / 'codebooks.npy'
    if centers_path.exists():
        return np.load(centers_path, allow_pickle=False)
    residual = vectors[fit_mask].copy()
    books, history = [], []
    for level in range(3):
        path = folder / f'level_{level}.joblib'
        started = time.perf_counter()
        if path.exists():
            model = joblib.load(path)
        else:
            model = MiniBatchKMeans(n_clusters=256, random_state=seed + level,
                                    batch_size=4096, n_init=3, max_iter=100,
                                    max_no_improvement=20, reassignment_ratio=0.01)
            with threadpool_limits(limits=4):
                model.fit(residual)
            joblib.dump(model, path)
        with threadpool_limits(limits=4):
            codes = model.predict(residual)
        centers = model.cluster_centers_.astype(np.float32)
        residual -= centers[codes]
        books.append(centers)
        record = {'level': level, 'fit_ads': len(residual), 'residual_mse': float(np.mean(residual ** 2)),
                  'active_centers': len(np.unique(codes)), 'iterations': int(model.n_iter_),
                  'seconds': time.perf_counter() - started}
        history.append(record)
        exp.log(folder / 'training.jsonl', record)
    books = np.stack(books)
    np.save(centers_path, books)
    exp.save_json(folder / 'training.json', {
        'method': 'three sequential residual MiniBatchKMeans levels on training-period ads',
        'seed': seed, 'clusters_per_level': 256, 'levels': 3, 'batch_size': 4096,
        'n_init': 3, 'max_iter': 100, 'max_no_improvement': 20, 'reassignment_ratio': 0.01,
        'initialization': 'fresh k-means++; no old codebooks reused', 'levels_training': history,
    })
    return books


def export_sid(root, method, rids, vectors, fit_mask, centers):
    folder = root / method
    folder.mkdir(exist_ok=True)
    target = folder / 'fixed_sid_map.json'
    if target.exists():
        return
    codes = encode_vectors(vectors, centers)
    suffixes = Counter()
    forward, backward = {}, {}
    for rid, code in zip(rids.tolist(), codes.tolist()):
        prefix = tuple(code)
        sid = [*code, suffixes[prefix]]
        suffixes[prefix] += 1
        forward[str(rid)] = sid
        backward[':'.join(map(str, sid))] = rid
    assert len(forward) == len(backward) == len(rids)
    assert all(backward[':'.join(map(str, sid))] == int(rid) for rid, sid in forward.items())
    compact_json(target, {'training': exp.read_json(root / 'quantization' / method / 'training.json'),
                          'codebooks': centers.tolist(), 'id_to_sid': forward, 'sid_to_id': backward})
    print('SID EXPORTED', method, len(rids), 'ads', flush=True)


def prepare_experiment(root, reference, rids):
    if (root / 'config.json').exists():
        return
    catalog = set(rids.tolist())
    config = exp.read_json(reference / 'config.json')
    rows = torch.load(reference / 'samples.pt', map_location='cpu', weights_only=False)
    indices = exp.read_json(reference / 'sample_indices.json')
    cutoff = config.get('validation_start_utc', config.get('training_population_expansion', {}).get('new_training_data_only_before', 1747440000))
    assert all(r['cutoff'] < cutoff for r in rows['train'])
    indices['train'] = [i for i, r in enumerate(rows['train']) if r['target'] in catalog]
    assert indices['test'] == [i for i, r in enumerate(rows['test']) if r['target'] in catalog]
    groups = defaultdict(set)
    for i in indices['train']:
        row = rows['train'][i]
        groups[tuple(rid if rid in catalog else -1 for rid in row['history'])].add(row['target'])
    shuffled = indices['train'].copy()
    random.Random(config['seed']).shuffle(shuffled)
    diagnostic, seen = [], set()
    for i in shuffled:
        key = tuple(rid if rid in catalog else -1 for rid in rows['train'][i]['history'])
        if key not in seen and len(groups[key]) == 1:
            diagnostic.append(i)
            seen.add(key)
        if len(diagnostic) == 64:
            break
    assert len(diagnostic) == 64
    indices['overfit'] = diagnostic
    indices['smoke_train'] = shuffled[:256]
    shutil.copyfile(reference / 'samples.pt', root / 'samples.pt')
    shutil.copyfile(reference / 'selected_users.parquet', root / 'selected_users.parquet')
    shutil.copyfile(reference / 'excluded_test_samples.parquet', root / 'excluded_test_samples.parquet')
    exp.save_json(root / 'sample_indices.json', indices)
    pq.write_table(pa.table({'item_rid': sorted(catalog)}), root / 'candidates.parquet')
    for method in exp.METHODS:
        folder = root / method
        bundle = exp.read_json(folder / 'fixed_sid_map.json')
        mapping = {int(k): v for k, v in bundle['id_to_sid'].items()}
        assert set(mapping) == catalog
        names = ['PAD', 'BOS', 'EOS', 'UNK_L0', 'UNK_L1', 'UNK_L2', 'UNK_TAIL']
        lookups, stats = [], []
        for depth, label in enumerate(('L0', 'L1', 'L2', 'TAIL')):
            values = sorted({sid[depth] for sid in mapping.values()})
            lookups.append({str(v): len(names) + i for i, v in enumerate(values)})
            names.extend(f'{label}_{v}' for v in values)
            stats.append({'min': min(values), 'max': max(values), 'distinct': len(values)})
        exp.save_json(folder / 'vocab.json', {
            'id_to_token': names, 'token_to_id': {v: i for i, v in enumerate(names)},
            'position_lookup': lookups, 'sid_length': 4, 'PAD': 0, 'BOS': 1, 'EOS': 2,
            'unknown_history_sid_tokens': [3, 4, 5, 6]})
        ordered = sorted(catalog)
        paths = np.array([[lookups[d][str(v)] for d, v in enumerate(mapping[rid])]
                          for rid in ordered], dtype=np.int64)
        trie = exp.PrefixTree.build(paths, np.array(ordered, dtype=np.int64))
        trie.save(folder / 'trie.npz')
        exp.save_json(folder / 'manifest.json', {
            'method': exp.METHODS[method][0], 'sid_source': str((folder / 'fixed_sid_map.json').resolve()),
            'sid_source_sha256': exp.file_hash(folder / 'fixed_sid_map.json'),
            'vocab_sha256': exp.file_hash(folder / 'vocab.json'), 'trie_sha256': exp.file_hash(folder / 'trie.npz'),
            'sid_length': 4, 'positions': stats, 'vocab_size': len(names), 'candidate_count': len(ordered),
            'sid_generation': bundle['training']})
        print('ASSETS', method, 'vocab', len(names), 'positions', stats, flush=True)
    # Config is the preparation completion marker.
    exp.save_json(root / 'config.json', config)
    print('Prepared', len(catalog), 'candidate ads', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare'])
    parser.add_argument('--reference', type=Path, default=Path('outputs/local_sid_recall_20000_v1'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    os.chdir(PROJECT)
    torch.set_num_threads(4)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=args.resume)
    rids, vectors, fit_mask = load_vectors(root, args.reference)
    centers = train_kmeans(root, vectors, fit_mask, 42)
    export_sid(root, 'A', rids, vectors, fit_mask, centers)
    prepare_experiment(root, args.reference, rids)
