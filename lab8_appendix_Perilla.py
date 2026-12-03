
# %% ---------------- CONFIG ----------------
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

warnings.filterwarnings("ignore")

dataset_path = r"spotify_top_1000_tracks.csv"
student_name = "Luke Daniel P Perilla"
student_id = "TUPM-26-1152"

id_num = int(student_id[-3:])                     # 152
color_bar = f"#{(id_num * 7) % 256:02x}{(id_num * 3) % 256:02x}{(id_num * 5) % 256:02x}"
color_line = f"#{(id_num * 2) % 256:02x}{(id_num * 9) % 256:02x}{(id_num * 4) % 256:02x}"
cmap_color = "plasma"                             # any matplotlib cmap: 'viridis', 'magma'...
tag = f"{student_name} ({student_id})"

OUT_DIR = "lab8_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# %% ---------------- LOAD + CLEAN ----------------
df = pd.read_csv(dataset_path, encoding="utf-8")
df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
df["year"] = df["release_date"].dt.year
if "duration_min" not in df.columns and "duration_ms" in df.columns:
    df["duration_min"] = df["duration_ms"] / 60000
for c in ["track_name", "artist"]:
    df[c] = df[c].astype(str).str.strip()
df = df.dropna(subset=["year", "duration_min", "popularity"]).copy()
df["year"] = df["year"].astype(int)
df = df.drop_duplicates(subset=["track_name", "artist"], keep="first")
print("Rows:", len(df), "| color_bar:", color_bar, "| color_line:", color_line)

# %% ---------------- EXERCISE 1: IDENTIFY LONGEST TRACKS ----------------
top10 = (df.sort_values("duration_min", ascending=False)
           .head(10)[["track_name", "artist", "duration_min"]]
           .reset_index(drop=True))
top10.index += 1
top10["duration_min"] = top10["duration_min"].round(2)
print(f"\n{tag}\nTop 10 Longest Tracks")
print(top10.to_string())                          # <- the required table

plt.figure(figsize=(10, 6))
plt.barh(top10["track_name"], top10["duration_min"], color=color_bar)
plt.gca().invert_yaxis()                          # longest on top
plt.xlabel("Duration (min)")
plt.ylabel("Track name")
plt.title(f"{tag}\nTop 10 Longest Songs")
plt.grid(True, axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "E1_longest_tracks.png"), dpi=150)
plt.show()

# %% ---------------- EXERCISE 2: SONG RELEASE TREND ----------------
yearly = df.groupby("year").size().rename("count").to_frame()
yearly["cumulative"] = yearly["count"].cumsum()

fig, ax1 = plt.subplots(figsize=(12, 6))
ax1.bar(yearly.index, yearly["count"], color=color_bar, alpha=0.8, label="Songs per year")
ax1.set_xlabel("Year")
ax1.set_ylabel("Songs released (per year)", color=color_bar)

ax2 = ax1.twinx()                                 # second y-axis for the cumulative line
ax2.plot(yearly.index, yearly["cumulative"], color=color_line, linewidth=2.5,
         marker="o", markersize=3, label="Cumulative total")
ax2.set_ylabel("Cumulative songs", color=color_line)

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper left")
ax1.grid(True, linestyle="--", alpha=0.4)
plt.title(f"{tag}\nSong Release Trend: Yearly Count and Cumulative Growth")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "E2_release_trend.png"), dpi=150)
plt.show()

# %% ---------------- EXERCISE 3: ANIMATED HEXBIN DENSITY MAP ----------------
years = sorted(df["year"].unique())
xlim = (df["duration_min"].min(), df["duration_min"].max())
ylim = (df["popularity"].min(), df["popularity"].max())
GRID = 20

# Find the largest bin count of the full data so the color scale stays fixed in every frame
tmp_fig, tmp_ax = plt.subplots()
hb_full = tmp_ax.hexbin(df["duration_min"], df["popularity"], gridsize=GRID,
                        extent=(*xlim, *ylim), mincnt=1)
vmax = hb_full.get_array().max()
plt.close(tmp_fig)

fig, ax = plt.subplots(figsize=(9, 6))


def update(frame):
    ax.clear()
    y = years[frame]
    sub = df[df["year"] <= y]                     # songs released up to this year
    ax.hexbin(sub["duration_min"], sub["popularity"], gridsize=GRID,
              extent=(*xlim, *ylim), cmap=cmap_color, mincnt=1, vmin=1, vmax=vmax)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("Duration (min)")
    ax.set_ylabel("Popularity")
    ax.set_title(f"{tag}\nDuration vs Popularity Density (up to {y}) - {len(sub)} songs")


ani = FuncAnimation(fig, update, frames=len(years), interval=300, repeat=False)
gif_path = os.path.abspath(os.path.join(OUT_DIR, "E3_hexbin_animation.gif"))
ani.save(gif_path, writer=PillowWriter(fps=4))
plt.close(fig)
print("GIF saved at:", gif_path)

# %% ---------------- OPTIONAL: SAVE TABLE FOR YOUR REPORT ----------------
top10.to_csv(os.path.join(OUT_DIR, "E1_top10_table.csv"))
