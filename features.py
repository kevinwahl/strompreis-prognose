"""Calendar features for the day-ahead price forecast.

Electricity demand follows human routines: people work on weekdays, sleep at
night, and factories pause on public holidays. Prices follow demand, so the
hour, weekday and holidays are the first features a model should see.

Run this file to build the feature table and to save price_profile.png,
a chart that shows how strongly the price depends on these features.
"""
import holidays
import matplotlib.pyplot as plt
import pandas as pd


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add hour, weekday, month, weekend and holiday columns.

    Expects a DataFrame with a UTC DatetimeIndex (like preise_2025.csv).
    """
    # The data is stored in UTC, but people live by the local clock.
    # Converting to Europe/Berlin also handles daylight saving time:
    # 07:00 local time is 06:00 UTC in winter but 05:00 UTC in summer.
    local = df.index.tz_localize("UTC").tz_convert("Europe/Berlin")

    out = df.copy()
    out["hour"] = local.hour              # 0-23
    out["weekday"] = local.day_of_week    # 0 = Monday ... 6 = Sunday
    out["month"] = local.month            # 1-12
    out["is_weekend"] = (local.day_of_week >= 5).astype(int)

    # Nationwide German public holidays (e.g. Christmas, Easter Monday).
    # Regional holidays such as Corpus Christi are left out on purpose
    # to keep it simple; they could be added later as a refinement.
    de_holidays = holidays.Germany(years=local.year.unique())
    out["is_holiday"] = [int(d in de_holidays) for d in local.date]
    return out


def plot_price_profile(df: pd.DataFrame, path: str = "price_profile.png") -> None:
    """Average price by hour of day, for workdays vs. weekends/holidays."""
    workday = (df["is_weekend"] == 0) & (df["is_holiday"] == 0)
    profile = pd.DataFrame({
        "Workday": df[workday].groupby("hour")["preis"].mean(),
        "Weekend / holiday": df[~workday].groupby("hour")["preis"].mean(),
    })

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(profile.index, profile["Workday"], color="#1f4e79", lw=2, label="Workday")
    ax.plot(profile.index, profile["Weekend / holiday"], color="#9bb7d4", lw=2,
            label="Weekend / holiday")
    ax.set_title("Average day-ahead price by hour (DE-LU 2025, local time)")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("€/MWh")
    ax.set_xticks(range(0, 24, 3))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    prices = pd.read_csv("preise_2025.csv", parse_dates=["zeit"], index_col="zeit")
    df = add_calendar_features(prices)

    print(df.head())
    print("\nAverage price by weekday (0 = Monday):")
    print(df.groupby("weekday")["preis"].mean().round(1))
    print("\nAverage price on holidays vs. other days:")
    print(df.groupby("is_holiday")["preis"].mean().round(1))

    plot_price_profile(df)
    print("\nSaved price_profile.png")
