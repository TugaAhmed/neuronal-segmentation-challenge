"""Insert or update a team's best/latest leaderboard entry."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

LEADERBOARD = Path(__file__).resolve().parent / "leaderboard" / "leaderboard.csv"
FIELDS = ["rank", "team", "model", "description", "dice_loss",
          "submission_date", "submitter", "pr_number"]


def update(args):
    rows = []
    if LEADERBOARD.exists():
        with LEADERBOARD.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames and reader.fieldnames != FIELDS:
                raise ValueError("Leaderboard CSV has an unexpected header.")
            rows = list(reader)

    # One current entry per team. A new valid submission replaces its previous entry.
    rows = [row for row in rows if row.get("team", "").casefold() != args.team.casefold()]
    rows.append({
        "rank": "",
        "team": args.team,
        "model": args.model,
        "description": args.description,
        "dice_loss": f"{args.dice_loss:.6f}",
        "submission_date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "submitter": args.submitter,
        "pr_number": str(args.pr_number),
    })

    # Lower Dice Loss is better.
    rows.sort(key=lambda row: (float(row["dice_loss"]), row["team"].casefold()))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = str(rank)

    LEADERBOARD.parent.mkdir(parents=True, exist_ok=True)
    with LEADERBOARD.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Leaderboard updated: {args.team} (rank {next(i for i, r in enumerate(rows, 1) if r['team'] == args.team)})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--team", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--description", default="")
    parser.add_argument("--dice-loss", type=float, required=True)
    parser.add_argument("--submitter", default="")
    parser.add_argument("--pr-number", type=int, required=True)
    args = parser.parse_args()

    if not 0.0 <= args.dice_loss <= 1.0:
        raise ValueError("Dice Loss must be between 0 and 1.")
    if len(args.team) > 50 or len(args.model) > 200 or len(args.description) > 2000:
        raise ValueError("Metadata field exceeds its allowed length.")
    update(args)


if __name__ == "__main__":
    main()
