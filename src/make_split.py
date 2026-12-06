"""Create data/splits/split.csv (run once, then commit the file).

    python -m src.make_split            # refuses to overwrite an existing split
    python -m src.make_split --force    # regenerate (tell your teammate first!)
"""
import argparse

from src import config
from src.data import load_raw, make_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing split file")
    args = parser.parse_args()

    if config.SPLIT_FILE.exists() and not args.force:
        print(f"{config.SPLIT_FILE} already exists - not overwriting (use --force).")
        return

    df = load_raw()
    split = make_split(df)
    config.SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(config.SPLIT_FILE, index=False)

    # summary: sizes and default rate per set / fold
    s = split.merge(df[[config.ID_COL, config.TARGET]], on=config.ID_COL)
    print(f"Saved {config.SPLIT_FILE} ({len(split)} rows)\n")
    print(s.groupby("set")[config.TARGET].agg(n="size", default_rate="mean").round(4))
    print()
    print(s[s["set"] == "train"].groupby("fold")[config.TARGET]
          .agg(n="size", default_rate="mean").round(4))


if __name__ == "__main__":
    main()
