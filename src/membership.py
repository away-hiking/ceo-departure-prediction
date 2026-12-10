"""S&P 500 membership: provisional ticker counts under different universe rules.

Input: data/<run>/raw/membership/sp500_ticker_start_end.csv (github.com/fja05680/sp500).
Counts are by ticker, not company: renamed tickers are not linked yet.

Usage:
    .venv/Scripts/python.exe -m src.membership --run full
"""

import argparse

import pandas as pd

from src.paths import run_paths

YEARS = range(2012, 2027)


def load_spells(run: str) -> pd.DataFrame:
    path = run_paths(run).root / "raw" / "membership" / "sp500_ticker_start_end.csv"
    # keep_default_na=False: a ticker such as "NA" must not be read as a missing value.
    df = pd.read_csv(path, keep_default_na=False)
    for col in ("start_date", "end_date"):
        df[col] = pd.to_datetime(df[col].replace("", None), format="%Y-%m-%d")
    return df


def member_years(spells: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Ticker-years in the index. rule: 'any' (any day in year) or 'mid' (on July 1)."""
    rows = []
    for year in YEARS:
        first = pd.Timestamp(year, 1, 1) if rule == "any" else pd.Timestamp(year, 7, 1)
        last = pd.Timestamp(year, 12, 31) if rule == "any" else first
        # End dates are treated as the first day out of the index.
        active = (spells["start_date"] <= last) & (
            spells["end_date"].isna() | (spells["end_date"] > first)
        )
        rows += [(t, year) for t in spells.loc[active, "ticker"].unique()]
    return pd.DataFrame(rows, columns=["ticker", "year"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Provisional S&P 500 universe counts.")
    parser.add_argument("--run", required=True)
    args = parser.parse_args()

    spells = load_spells(args.run)
    print(f"{len(spells)} spells, {spells['ticker'].nunique()} tickers")
    print("starts", spells["start_date"].min().date(), "to", spells["start_date"].max().date())
    print("latest end", spells["end_date"].max().date(), "| missing starts:",
          spells["start_date"].isna().sum())
    print("end before start:", (spells["end_date"] < spells["start_date"]).sum(),
          "| exact duplicate rows:", spells.duplicated().sum())
    print("tickers with 2+ spells:", (spells["ticker"].value_counts() > 1).sum())

    for rule in ("any", "mid"):
        my = member_years(spells, rule)
        n_years = my.groupby("ticker").size()
        print(f"\nrule={rule}: {len(n_years)} tickers, {len(my)} ticker-years")
        print("  per year:", my.groupby("year").size().to_dict())
        for minimum in (1, 3, 5, 7):
            keep = n_years[n_years >= minimum].index
            in_index = my["ticker"].isin(keep).sum()
            print(f"  >= {minimum} years: {len(keep)} tickers; index-year rows {in_index}; "
                  f"all-years ceiling {len(keep) * len(YEARS)}")

    start = pd.Timestamp(YEARS[0], 1, 1)
    ends = spells[spells["end_date"] >= start]
    same_day = ends.merge(spells, left_on="end_date", right_on="start_date",
                          suffixes=("_out", "_in"))
    print(f"\nSpells ending since 2012: {len(ends)}; of these, same-day with an addition "
          f"(real replacements or renames): {same_day[['ticker_out', 'end_date_out']].drop_duplicates().shape[0]}")
    for t in ("FB", "META", "DIS", "SBUX", "GOOG", "GOOGL", "ANTM", "ELV", "WLP"):
        print(t, spells.loc[spells["ticker"] == t, ["start_date", "end_date"]]
              .astype(str).values.tolist())


if __name__ == "__main__":
    main()
