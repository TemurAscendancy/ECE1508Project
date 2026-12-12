"""Check an externally supplied test pool and replay the team's evaluation schedule."""
import csv
import hashlib
import json


def replay_key(record):
    # The collector restarts its numeric IDs in each new collection. Match the
    # commands that LocalBattle.restore replays even if a checkpoint was renamed.
    commands = [line for line in record["input_log"].splitlines()
                if line.startswith(">") and not line.startswith(">version")]
    if not commands:
        raise ValueError(f"Empty Showdown replay in checkpoint {record['id']!r}")
    replay = "\n".join([record["format"], *commands])
    return hashlib.sha256(replay.encode()).digest()


def check_test_pool(test, development=None):
    if not len(test) or (development is not None and not len(development)):
        raise ValueError("Each supplied dataset must contain uncompressed checkpoint JSONL records.")
    digest = hashlib.sha256()
    test_replays = set()
    for record in test:
        key = replay_key(record)
        test_replays.add(key)
        # Order matters: seeded resets draw a checkpoint by its index in this pool.
        digest.update(json.dumps(record["id"]).encode() + b"\n" + key)
    for record in development or ():
        if replay_key(record) in test_replays:
            raise ValueError(f"Test/development overlap at development checkpoint {record['id']!r}. "
                             "Check the training and tuning data used for these weights.")
    return digest.hexdigest()


def read_schedule(path, test):
    """Read one CSV row per battle, keeping the supplied order and repeated trials."""
    indices = {}
    for index, record in enumerate(test):
        record_id = str(record["id"])
        indices[record_id] = None if record_id in indices else index
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        if "seed" not in fields or (("record_id" in fields) != ("side" in fields)):
            raise ValueError("Supply CSV column seed, optionally with both record_id and side")
        default_mode = "fixed" if "record_id" in fields else "seeded"
        scenarios = []
        for row in reader:
            seed = int(row["seed"])
            if seed < 0:
                raise ValueError(f"Negative seed on schedule line {reader.line_num}")
            mode = row.get("reset_mode", default_mode)
            options = None
            if mode == "fixed":
                index = indices.get(row.get("record_id"))
                if index is None or row.get("side") not in ("p1", "p2"):
                    raise ValueError(f"Unknown/ambiguous checkpoint ID or invalid side on schedule line {reader.line_num}")
                options = {"index": index, "side": row["side"]}
            elif mode != "seeded":
                raise ValueError(f"Invalid reset_mode on schedule line {reader.line_num}")
            scenarios.append((seed, options))
    if not scenarios:
        raise ValueError("The supplied test schedule is empty")
    return scenarios
