#!/usr/bin/env python3
"""Report Table 2 (cohort characteristics) and the year-1 cancer number (section 3.3.3).

Reads the study cohort (data/cohort.csv, 16,345 participants) and the public IDC-780
tables, and writes two aggregate CSVs (no pids, no per-participant rows):

  results/cohort/table2_characteristics.csv   columns: all, lung cancer, no lung cancer
  results/cohort/year1_cancers.csv            cancers diagnosed <= 365 days after T0:
                                              how many followed a positive T0 screen

Variables (IDC-780 data dictionaries, 2021-05-27, in data/external/nlst_780/nlst_780/):
  cohort.csv  age, sex (from prsn gender 1=male), race (1=white), cigsmok (1=current);
              time = days from the T0 scan to diagnosis or last known cancer-free; event
  prsn        scr_res0  official T0 screen result; 4, 5, 6 = positive
              can_scr   screen associated with the first confirmed lung cancer
                        (0 no cancer, 1 positive, 2 negative, 3 missed screen, 4 post-screening)
              cancyr    study year of that cancer; a cancer linked to a positive screen gets
                        that screen's year (0 = T0)
  ctab        one row per abnormality per screen; study_yr 0 = T0;
              sct_ab_desc 51 = non-calcified nodule or mass >= 4 mm, 59 = emphysema
  screen      one row per CT screen; used only to check that every participant has a T0 record,
              so that "no ctab row" means "not recorded by the radiologist", not "not read"

Percentages use the whole column as denominator. Follow-up is the cohort's `time`
(observed time from the T0 scan, to diagnosis for cancers and to the last cancer-free
date otherwise), in years of 365.25 days.

Usage:
    env/.venv/bin/python -m lungcancer.figures.table_cohort    # -> results/cohort/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lungcancer.nlst import COHORT_CSV, PRSN_CSV, PROJECT

EXT = PRSN_CSV.parent
CTAB_CSV = EXT / "nlst_780_ctab_idc_20210527.csv"
SCREEN_CSV = EXT / "nlst_780_screen_idc_20210527.csv"
OUT = PROJECT / "results" / "cohort"

POSITIVE_SCREEN = {4, 5, 6}   # prsn scr_res0
NODULE_4MM, EMPHYSEMA = 51, 59  # ctab sct_ab_desc
CAN_SCR_POSITIVE, CAN_SCR_NEGATIVE = 1, 2
YEAR = 365.25
YEAR1_DAYS = 365


def load(cohort_csv: Path) -> pd.DataFrame:
    c = pd.read_csv(cohort_csv)
    p = pd.read_csv(PRSN_CSV, usecols=["pid", "scr_res0", "can_scr", "cancyr"])
    df = c.merge(p, on="pid", how="left", validate="one_to_one")
    assert df["can_scr"].notna().all(), "cohort participant missing from prsn"
    # outcome consistency: every cohort cancer is a prsn cancer and vice versa
    assert ((df["can_scr"] != 0) == (df["event"] == 1)).all(), "cohort event disagrees with prsn can_scr"

    ab = pd.read_csv(CTAB_CSV, usecols=["pid", "study_yr", "sct_ab_desc"])
    ab0 = ab[ab["study_yr"] == 0]
    for code, col in [(NODULE_4MM, "t0_nodule4"), (EMPHYSEMA, "t0_emphysema")]:
        df[col] = df["pid"].isin(ab0.loc[ab0["sct_ab_desc"] == code, "pid"])

    sc = pd.read_csv(SCREEN_CSV, usecols=["pid", "study_yr"])
    df["t0_screen_record"] = df["pid"].isin(sc.loc[sc["study_yr"] == 0, "pid"])
    df["t0_positive"] = df["scr_res0"].isin(POSITIVE_SCREEN)
    df["years"] = df["time"] / YEAR
    return df


def pct(x: pd.Series) -> str:
    return f"{100 * x.mean():.1f}"


def table2(df: pd.DataFrame) -> pd.DataFrame:
    groups = {"all": df, "lung cancer": df[df["event"] == 1], "no lung cancer": df[df["event"] == 0]}
    rows = {
        "n": lambda g: f"{len(g):,}",
        "age, years, mean (SD)": lambda g: f"{g['age'].mean():.1f} ({g['age'].std():.1f})",
        "male, %": lambda g: pct(g["sex"] == "M"),
        "white, %": lambda g: pct(g["race"] == 1),
        "current smoker, %": lambda g: pct(g["cigsmok"] == 1),
        "T0 screen positive, %": lambda g: pct(g["t0_positive"]),
        "T0 emphysema recorded by the radiologist, %": lambda g: pct(g["t0_emphysema"]),
        "T0 non-calcified nodule >= 4 mm, %": lambda g: pct(g["t0_nodule4"]),
        "follow-up from T0, years, median": lambda g: f"{g['years'].median():.1f}",
        "time to diagnosis from T0, years, median": lambda g: (
            f"{g['years'].median():.1f}" if (g["event"] == 1).all() else ""),
    }
    t = pd.DataFrame({name: {r: f(g) for r, f in rows.items()} for name, g in groups.items()})
    t.index.name = "characteristic"
    return t


def year1(df: pd.DataFrame) -> pd.DataFrame:
    y1 = df[(df["event"] == 1) & (df["time"] <= YEAR1_DAYS)]
    n = len(y1)
    linked_pos = y1["can_scr"] == CAN_SCR_POSITIVE
    rows = [
        ("cancers diagnosed <= 365 days after the T0 scan", n),
        ("followed a positive T0 screen (can_scr = 1, cancyr = 0)", int((linked_pos & (y1["cancyr"] == 0)).sum())),
        ("followed a positive T1 screen (can_scr = 1, cancyr = 1)", int((linked_pos & (y1["cancyr"] == 1)).sum())),
        ("followed a negative screen (can_scr = 2)", int((y1["can_scr"] == CAN_SCR_NEGATIVE).sum())),
        ("other (missed / post-screening, can_scr = 3, 4)", int(y1["can_scr"].isin([3, 4]).sum())),
        ("cross-check: T0 screen result positive (scr_res0 = 4, 5, 6)", int(y1["t0_positive"].sum())),
    ]
    t = pd.DataFrame(rows, columns=["measure", "n"])
    t["percent_of_year1_cancers"] = (100 * t["n"] / n).round(1)
    # the first five rows partition the year-1 cancers
    assert t["n"].iloc[1:5].sum() == n, "can_scr / cancyr categories do not add up"
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default=str(COHORT_CSV))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load(Path(a.cohort))
    print(f"cohort: {len(df):,} participants, {int(df['event'].sum()):,} cancers; "
          f"T0 record in the screen table: {int(df['t0_screen_record'].sum()):,}; "
          f"scr_res0 codes: {df['scr_res0'].value_counts().sort_index().to_dict()}", flush=True)

    t2 = table2(df)
    t2.to_csv(out / "table2_characteristics.csv")
    y1 = year1(df)
    y1.to_csv(out / "year1_cancers.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_colwidth", 80):
        print("\nTable 2 — cohort characteristics\n")
        print(t2.to_string())
        print("\nYear-1 cancers\n")
        print(y1.to_string(index=False))
    print(f"\nwrote {out / 'table2_characteristics.csv'} and {out / 'year1_cancers.csv'}")


if __name__ == "__main__":
    main()
