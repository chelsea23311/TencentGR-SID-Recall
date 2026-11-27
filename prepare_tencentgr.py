"""Build local next-click samples with history updated before every click."""

import argparse
from bisect import bisect_left
from contextlib import ExitStack
from datetime import date, datetime, time, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq


CLICK = 1
EXPOSURE = 0
SPLITS = ("train", "validation", "test")
EVENT_TYPE = pa.struct([
    ("item_id", pa.int64()),
    ("action_type", pa.int32()),
    ("timestamp", pa.int64()),
])


def midnight_utc(value: str) -> int:
    day = date.fromisoformat(value)
    return int(datetime.combine(day, time.min, tzinfo=timezone.utc).timestamp())


def user_samples(user_id, events, validation_start, test_start, test_end):
    events = sorted(
        (event for event in (events or []) if event and event["action_type"] in (EXPOSURE, CLICK)),
        key=lambda event: event["timestamp"],
    )
    timestamps = [event["timestamp"] for event in events]
    validation_index = bisect_left(timestamps, validation_start)
    test_index = bisect_left(timestamps, test_start)
    end_index = bisect_left(timestamps, test_end)

    windows = (
        ("train", 0, validation_index),
        ("validation", validation_index, test_index),
        ("test", test_index, end_index),
    )
    for split, start, stop in windows:
        for target in events[start:stop]:
            if target["action_type"] != CLICK:
                continue
            cutoff = target["timestamp"]
            # 每次点击都生成样本；历史只包含严格早于本次点击的行为。
            yield split, {
                "user_id": user_id,
                "cutoff_timestamp": cutoff,
                "history": events[:bisect_left(timestamps, cutoff)],
                "target": target,
            }


def write_samples(args):
    schema = pa.schema(
        [
            ("user_id", pa.int64()),
            ("cutoff_timestamp", pa.int64()),
            ("history", pa.list_(EVENT_TYPE)),
            ("target", EVENT_TYPE),
        ],
        metadata={
            "protocol": "tencentgr-1m local next-click",
            "history_policy": "strictly before each target click",
            "target_policy": "every click in each split",
            "validation_start_utc": str(args.validation_start),
            "test_start_utc": str(args.test_start),
            "test_end_utc": str(args.test_end),
        },
    )
    counts = dict.fromkeys(SPLITS, 0)
    seen_users = set()

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temp_dir:
        staged = Path(temp_dir) / "samples"
        staged.mkdir()
        with ExitStack() as stack:
            writers = {
                split: stack.enter_context(pq.ParquetWriter(staged / f"{split}.parquet", schema))
                for split in SPLITS
            }
            source = pq.ParquetFile(args.input)
            for batch in source.iter_batches(batch_size=512, columns=["user_id", "seq"]):
                rows = {split: [] for split in SPLITS}
                for user in batch.to_pylist():
                    user_id = user["user_id"]
                    if user_id is None or user_id in seen_users:
                        raise ValueError(f"Expected one row per user. Invalid or repeated user_id: {user_id}")
                    seen_users.add(user_id)
                    for split, sample in user_samples(
                        user_id, user["seq"], args.validation_start, args.test_start, args.test_end
                    ):
                        rows[split].append(sample)
                for split, samples in rows.items():
                    if samples:
                        writers[split].write_table(pa.Table.from_pylist(samples, schema=schema))
                        counts[split] += len(samples)
        staged.rename(args.output_dir)

    print(f"Input users: {len(seen_users):,}")
    for split, count in counts.items():
        print(f"{split}: {count:,} samples in {args.output_dir / (split + '.parquet')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Parquet file with user_id and seq")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for the three Parquet files")
    parser.add_argument("--validation-start", required=True, type=midnight_utc, metavar="YYYY-MM-DD")
    parser.add_argument("--test-start", required=True, type=midnight_utc, metavar="YYYY-MM-DD")
    parser.add_argument("--test-end", required=True, type=midnight_utc, metavar="YYYY-MM-DD")
    args = parser.parse_args()

    if not args.validation_start < args.test_start < args.test_end:
        parser.error("Dates must satisfy validation-start < test-start < test-end (midnight UTC)")
    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    if args.output_dir.exists():
        parser.error(f"Choose a new output directory: {args.output_dir}")
    write_samples(args)


if __name__ == "__main__":
    main()

