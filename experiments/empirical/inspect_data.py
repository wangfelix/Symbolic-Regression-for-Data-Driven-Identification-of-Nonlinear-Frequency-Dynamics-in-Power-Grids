"""Count quality-filtered measurements and complete windows before and after interpolation."""

import argparse

from experiments.empirical.data import interpolate, read_recording, valid_rows


def describe(data):
    valid = valid_rows(data)
    counts = valid.groupby(valid.index.floor("5min")).size()
    complete = counts[counts == 300]
    print(f"  Valid measurements      {len(valid):>12,}")
    print(f"  Complete 5-min windows  {len(complete):>12,}")
    print(f"  Of which 09:00–09:59    {(complete.index.hour == 9).sum():>12,}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Path to a local 1 Hz recording")
    args = parser.parse_args()
    try:
        data = read_recording(args.data)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{data.index.min()} to {data.index.max()}")
    print(f"  Total measurements      {len(data):>12,}")
    print(f"  Missing frequency       {data.freq.isna().sum():>12,}")
    if "QI" in data:
        print(f"  QI != 0                 {data.QI.ne(0).sum():>12,}")
    print("Before interpolation")
    describe(data)
    print("After interpolation and quality flag updates")
    describe(interpolate(data))


if __name__ == "__main__":
    main()
