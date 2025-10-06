import sys
import os
from pathlib import Path

import fastf1
import pandas as pd
import matplotlib.pyplot as plt

def main():
    no_plots = "--no-plots" in sys.argv[1:]
    show_plots = "--show" in sys.argv[1:]

    os.makedirs("cache", exist_ok=True)
    fastf1.Cache.enable_cache("./cache")

    valid_years = [2021, 2022, 2023, 2024]
    print("Available years:")
    print(", ".join(map(str, valid_years)))
    year = int(input("Year: ").strip())

    valid_gps = [
        'Bahrain', 'Saudi Arabia', 'Australia', 'Azerbaijan', 'Miami', 'Monaco',
        'Spain', 'Canada', 'Austria', 'Great Britain', 'Hungary', 'Belgium',
        'Netherlands', 'Italy', 'Singapore', 'Japan', 'Qatar', 'USA',
        'Mexico', 'Brazil', 'Las Vegas', 'Abu Dhabi'
    ]
    print("Available GPs:")
    print(", ".join(valid_gps))
    gp = input("Grand Prix name: ").strip()

    session = fastf1.get_session(year, gp, "R")
    session.load()

    all_drivers = sorted(session.laps["Driver"].dropna().unique().tolist())
    print(f"Available drivers in {gp} {year} [R]: {', '.join(all_drivers)}")

    drv_1 = input("Driver 1 code: ").strip().upper()
    drv_2 = input("Driver 2 code: ").strip().upper()

    if drv_1 not in all_drivers or drv_2 not in all_drivers:
        print(f"One or both drivers are not present in {gp} {year} [R].")
        return

    def clean_driver_laps(code):
        laps = session.laps.pick_driver(code)
        laps = laps[laps["LapTime"].notna()]
        if "PitOutTime" in laps.columns:
            laps = laps[laps["PitOutTime"].isna()]
        if "PitInTime" in laps.columns:
            laps = laps[laps["PitInTime"].isna()]
        if "IsAccurate" in laps.columns:
            laps = laps[laps["IsAccurate"] == True]
        df = laps[["LapNumber", "LapTime"]].copy()
        df["LapTime_s"] = df["LapTime"].dt.total_seconds()
        df.rename(columns={"LapTime_s": f"{code}_LapTime_s"}, inplace=True)
        return df[["LapNumber", f"{code}_LapTime_s"]]

    df_1 = clean_driver_laps(drv_1)
    df_2 = clean_driver_laps(drv_2)

    merged = pd.merge(df_1, df_2, on="LapNumber", how="inner").sort_values("LapNumber")
    if merged.empty:
        print("No overlapping clean laps to compare. Try different drivers or relax filters.")
        return

    merged["Delta_pos_for_drv2"] = merged[f"{drv_1}_LapTime_s"] - merged[f"{drv_2}_LapTime_s"]
    merged["CumDelta_pos_for_drv2"] = merged["Delta_pos_for_drv2"].cumsum()

    pits_1 = sorted(session.laps.pick_driver(drv_1).loc[lambda x: x["PitInTime"].notna(), "LapNumber"].dropna().astype(int).unique())
    pits_2 = sorted(session.laps.pick_driver(drv_2).loc[lambda x: x["PitInTime"].notna(), "LapNumber"].dropna().astype(int).unique())

    laps_count = len(merged)
    drv1_best = merged[f"{drv_1}_LapTime_s"].min()
    drv2_best = merged[f"{drv_2}_LapTime_s"].min()
    total_adv = merged["CumDelta_pos_for_drv2"].iloc[-1]
    winner = drv_2 if total_adv > 0 else drv_1
    print("\nSummary:")
    print(f"Compared clean overlapping laps: {laps_count}")
    print(f"Best lap {drv_1}: {drv1_best:.3f}s | {drv_2}: {drv2_best:.3f}s")
    print(f"Total advantage (+ means {drv_2} ahead): {total_adv:.3f}s → Winner: {winner}")

    outdir = Path("outputs") / f"{year}_{gp}_R_battle"
    outdir.mkdir(parents=True, exist_ok=True)

    csv_path = outdir / f"{year}_{gp}_R_{drv_1}_vs_{drv_2}_battle.csv"
    merged.to_csv(csv_path, index=False)
    print(f"Saved table: {csv_path}")

    if no_plots:
        print("--no-plots: skipping plots.")
        return

    plt.figure(figsize=(11, 5.5))
    colors = ["tab:orange" if v >= 0 else "tab:blue" for v in merged["Delta_pos_for_drv2"]]
    plt.bar(merged["LapNumber"], merged["Delta_pos_for_drv2"], color=colors)
    plt.axhline(0, color='k', linestyle="--", linewidth=1)
    for p in pits_1:
        plt.axvline(p, color="tab:blue", linestyle=":", linewidth=1, alpha=0.7)
    for p in pits_2:
        plt.axvline(p, color="tab:orange", linestyle=":", linewidth=1, alpha=0.7)
    plt.title(f"Per-Lap Delta (+ means {drv_2} faster) — {gp} {year} [R]")
    plt.xlabel("Lap Number")
    plt.ylabel("Δ time per lap (s)")
    plt.tight_layout()
    f1 = outdir / f"{year}_{gp}_R_{drv_1}_vs_{drv_2}_delta_per_lap.png"
    plt.savefig(f1, dpi=200)
    if show_plots:
        plt.show()
    plt.close()

    plt.figure(figsize=(11, 5.5))
    plt.plot(merged["LapNumber"], merged["CumDelta_pos_for_drv2"], marker="o", linewidth=1)
    plt.axhline(0, color="k", linestyle="--", linewidth=1)
    for p in pits_1:
        plt.axvline(p, color="tab:blue", linestyle=":", linewidth=1, alpha=0.7)
    for p in pits_2:
        plt.axvline(p, color="tab:orange", linestyle=":", linewidth=1, alpha=0.7)
    plt.title(f"Cumulative Delta (+ means {drv_2} ahead) — {gp} {year} [R]")
    plt.xlabel("Lap Number")
    plt.ylabel("Σ Δ time (s)")
    plt.tight_layout()
    f2 = outdir / f"{year}_{gp}_R_{drv_1}_vs_{drv_2}_cumulative_delta.png"
    plt.savefig(f2, dpi=200)
    if show_plots:
        plt.show()
    plt.close()

    print(f"Saved plots: {f1} - {f2}")

if __name__ == "__main__":
    main()
