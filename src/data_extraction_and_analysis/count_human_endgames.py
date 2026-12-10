# Count the 2v2-or-smaller endgames in vgc-bench's human battle logs.
#
# Logs: https://huggingface.co/datasets/cameronangliss/vgc-battle-logs
#
# just filter for <= 2 pokemon on both sides.
# ignore revivial blessing, ive played for multiple years and never seen it used :D
#
# e.g. call: python count_human_endgames.py ~/vgc_battle_logs

import argparse
import json


from collections import Counter
from pathlib import Path


def parse_battle(log):

    if "|Revival Blessing|" in log:
        return None
    size = {}
    faints = {"p1": 0, "p2": 0}
    names = {}
    ratings = {}
    start = None
    turns = []  # turns: [p1 alive, p2 alive, was anything played]
    winner = None
    forfeit = False
    for line in log.split("\n"):
        p = line.split("|")
        if len(p) < 2:
            continue
        kind = p[1]
        if kind == "player" and len(p) > 3 and p[3] and p[2] not in names:
            names[p[2]] = p[3]
            ratings[p[2]] = int(p[5]) if len(p) > 5 and p[5].isdigit() else None
        elif kind == "teamsize":
            size[p[2]] = int(p[3])
        elif kind == "faint":
            faints[p[2][:2]] += 1
        elif kind == "turn":
            alive = [size[s] - faints[s] for s in ("p1", "p2")]
            if all(1 <= a <= 2 for a in alive):
                start = start or tuple(alive)
                turns.append([*alive, False])
        elif kind in ("move", "cant", "switch") and turns:
            turns[-1][2] = True
        elif kind == "-message" and ("forfeited" in line or " lost " in line):
            forfeit = True
        elif kind in ("win", "tie"):
            winner = p[2] if kind == "win" else None
            break
    loser = next((s for s in names if names[s] != winner), None) if winner else None
    return {
        "start": start,
        "turns": turns,
        "forfeit": forfeit,
        "ratings": [ratings.get("p1"), ratings.get("p2")],
        "ok": forfeit or loser is None or faints[loser] == size[loser],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log_dir", type=Path)
    args = parser.parse_args()

    total, seen = Counter(), set()
    per_format = {}
    for path in sorted(args.log_dir.glob("logs_*.json")):
        c = per_format[path.stem.removeprefix("logs_")] = Counter()
        with path.open(encoding="utf-8") as f:
            logs = json.load(f)
        for battle_id, (_, log) in logs.items():
            if battle_id in seen:
                c["duplicate id"] += 1
                continue
            seen.add(battle_id)
            c["battles"] += 1
            try:
                b = parse_battle(log)
            except (KeyError, ValueError, IndexError):
                c["parse errors"] += 1
                continue
            if b is None:
                c["skipped (revival)"] += 1
                continue
            c["faint check failed"] += not b["ok"]
            if b["start"] is None:
                continue
            played = [t for t in b["turns"] if t[2]]
            c["ENDGAME STARTS (both <=2)"] += 1
            c["  start 2v2"] += b["start"] == (2, 2)
            c["  start 2v1 / 1v2"] += sum(b["start"]) == 3
            c["  start 1v1"] += b["start"] == (1, 1)
            c["starts with >=1 turn played"] += bool(played)
            c["  2v2 with >=1 turn played"] += b["start"] == (2, 2) and bool(played)
            c["  2v2 played and no forfeit/timeout"] += (
                b["start"] == (2, 2) and bool(played) and not b["forfeit"]
            )
            low = min(r or 0 for r in b["ratings"])
            for cut in (1200, 1400):
                c[f"  2v2 start, both rated >={cut}"] += (
                    b["start"] == (2, 2) and low >= cut
                )
            c["turns played in endgames (both <=2)"] += len(played)
            c["  turns played at exactly 2v2"] += sum(t[:2] == [2, 2] for t in played)
        del logs
        total.update(c)

    per_format["TOTAL"] = total
    short = [n.replace("gen9championsvgc2026", "") for n in per_format]
    print(f"{'':40s}" + "".join(f"{n:>12s}" for n in short))
    for key in total:
        print(f"{key:40s}" + "".join(f"{c[key]:12,d}" for c in per_format.values()))


if __name__ == "__main__":
    main()
