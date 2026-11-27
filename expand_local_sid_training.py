"""Expand training users while freezing the reference evaluation set and SID catalog."""

import argparse
from bisect import bisect_left
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

import local_sid_recall as experiment


def prepare_expansion(reference, output, user_count, seed):
    if output.exists():
        raise FileExistsError(output)
    if user_count <= 5000:
        raise ValueError("Choose more than 5000 users")
    config = experiment.read_json(reference / "config.json")
    indices = experiment.read_json(reference / "sample_indices.json")
    rows = torch.load(reference / "samples.pt", map_location="cpu", weights_only=False)
    original_train_count = len(rows["train"])
    original_train_used = len(indices["train"])
    catalog = set(pq.read_table(reference / "candidates.parquet")["item_rid"].to_pylist())
    assert len(catalog) == 220233
    base_user_file = Path("tencentgr-1m/debug_users_5000.parquet")
    original_users = set(pq.read_table(base_user_file, columns=["user_id"])["user_id"].to_pylist())
    assert len(original_users) == 5000
    shard = next(Path("tencentgr-1m/seq").glob("part-00000-*.parquet"))
    source_users = pq.read_table(shard, columns=["user_id"])["user_id"].to_pylist()
    assert len(source_users) == len(set(source_users))
    assert original_users <= set(source_users)
    available_users = sorted(set(source_users) - original_users)
    added_users = set(random.Random(seed).sample(available_users, user_count - len(original_users)))
    selected_users = original_users | added_users
    selection = pa.array(sorted(added_users), type=pa.int64())
    cutoff = config.get("validation_start_utc")
    if cutoff is None:  # Read the original run's stored time boundary.
        metadata = experiment.read_json(reference / "data_audit.json")
        cutoff = int(metadata["splits"]["train"]["metadata"]["validation_start_utc"])
    found_users = set()
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=512, columns=["user_id", "seq"]):
        selected = batch.filter(pc.is_in(batch.column("user_id"), value_set=selection))
        for user in selected.to_pylist():
            uid = user["user_id"]
            assert uid not in original_users and uid not in found_users
            found_users.add(uid)
            events = sorted((e for e in user["seq"] if e and e["action_type"] in (0, 1)),
                            key=lambda e: e["timestamp"])
            timestamps = [e["timestamp"] for e in events]
            for target in events[:bisect_left(timestamps, cutoff)]:
                if target["action_type"] != 1:
                    continue
                end = bisect_left(timestamps, target["timestamp"])
                history = events[max(0, end - config["max_history"]):end]
                assert all(e["timestamp"] < target["timestamp"] < cutoff for e in history)
                row = {"source_index": len(rows["train"]), "user_id": uid,
                       "cutoff": target["timestamp"], "history": [e["item_id"] for e in history],
                       "target": target["item_id"]}
                rows["train"].append(row)
                if row["target"] in catalog:
                    indices["train"].append(row["source_index"])
        if len(found_users) % 2000 < 100 and len(selected):
            print(f"Read {len(found_users):,}/{len(added_users):,} new users; "
                  f"usable new targets={len(indices['train']) - original_train_used:,}", flush=True)
    assert found_users == added_users
    assert len(selected_users) == user_count
    assert all(r["cutoff"] < cutoff and r["user_id"] in added_users
               for r in rows["train"][original_train_count:])
    config["validation_start_utc"] = cutoff
    config["training_population_expansion"] = {
        "reference_run": str(reference.resolve()), "source_shard": str(shard.resolve()),
        "selected_users": user_count, "selection_seed": seed,
        "new_training_data_only_before": cutoff,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "expanded"
        staged.mkdir()
        for filename in ("candidates.parquet", "excluded_test_samples.parquet"):
            shutil.copyfile(reference / filename, staged / filename)
        population = sorted(selected_users)
        pq.write_table(pa.table({"user_id": population}), staged / "selected_users.parquet")
        experiment.save_json(staged / "config.json", config)
        added_indices = indices["train"][original_train_used:]
        assert len(added_indices) >= 128
        indices["smoke_train"] = indices["train"][:128] + added_indices[:128]
        experiment.save_json(staged / "sample_indices.json", indices)
        torch.save(rows, staged / "samples.pt")
        for method in experiment.METHODS:
            folder = staged / method
            folder.mkdir()
            for filename in ("fixed_sid_map.json", "vocab.json", "trie.npz", "manifest.json"):
                shutil.copyfile(reference / method / filename, folder / filename)
                assert experiment.file_hash(folder / filename) == experiment.file_hash(reference / method / filename)
        staged.rename(output)
    print(f"Saved {len(rows['train']):,} training rows to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("outputs/local_sid_recall_20261119_v1"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--users", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_expansion(args.reference, args.output_dir, args.users, args.seed)
