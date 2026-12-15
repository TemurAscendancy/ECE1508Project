"""Redraw the four-opponent heatmap from recorded outcomes without a simulator."""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dqn"))
from eval_matrix import players, save_figure


def read_outcomes(path):
    """Require the same ordered reset schedule in every learner/opponent cell."""
    cells = defaultdict(Counter)
    schedules = defaultdict(list)
    positions = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            cell = row["learner"], row["opponent"]
            outcome = row["outcome"]
            if outcome not in ("win", "loss", "tie", "trunc", "error"):
                raise ValueError(f"Unknown outcome {outcome!r}")
            schedules[cell].append((row["seed"], row["reset_mode"]))
            # A simulator error during reset may leave the position unknown.
            if outcome != "error":
                index = len(schedules[cell])
                position = row["record_id"], row["side"]
                if positions.setdefault(index, position) != position:
                    raise ValueError(f"Mismatched position or learner side at trial {index}")
            cells[cell][outcome] += 1
    if not cells:
        raise ValueError("No battles in the outcomes CSV")
    schedule = next(iter(schedules.values()))
    rates = {}
    for learner in dict.fromkeys(name for name, _ in cells):
        for opponent in players:
            key = learner, opponent
            if schedules[key] != schedule:
                raise ValueError(f"Missing or mismatched trials for {key}")
            counts = cells[key]
            played = len(schedule) - counts["error"]
            if not played:
                raise ValueError(f"No successful simulations for {key}")
            rates[key] = counts["win"] / played
    return rates, len(schedule)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcomes", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--figure", required=True, type=Path)
    args = parser.parse_args()
    results, attempts = read_outcomes(args.outcomes)
    labels = {}
    for learner in dict.fromkeys(name for name, _ in results):
        if learner.startswith("reinforce:"):
            labels[learner] = "REINFORCE + baseline"
        elif learner.startswith("a2c:"):
            labels[learner] = "A2C"
        elif learner in ("REINFORCE + baseline", "A2C"):
            labels[learner] = learner
        mean = sum(results[learner, opp] for opp in players) / len(players)
        print(f"{labels.get(learner, learner)}  {mean:.2%}")
    save_figure(results, args.figure, labels, attempts, args.split)


if __name__ == "__main__":
    main()
