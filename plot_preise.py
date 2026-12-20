"""Erzeugt price_2025.png aus preise_2025.csv (fuer die README)."""
import pandas as pd
import matplotlib.pyplot as plt

s = pd.read_csv("preise_2025.csv", parse_dates=["zeit"], index_col="zeit")["preis"]
tag = s.resample("1D").mean()

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(s.index, s, color="#9bb7d4", lw=0.5, label="Hourly price")
ax.plot(tag.index, tag, color="#1f4e79", lw=1.5, label="Daily average")
ax.axhline(0, color="grey", lw=0.8)
ax.set_title("Day-ahead electricity price DE-LU 2025")
ax.set_ylabel("€/MWh")
ax.margins(x=0)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper right")
fig.savefig("price_2025.png", dpi=150, bbox_inches="tight")
