

# %% ---------------- CONFIG: EDIT THESE ----------------
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FuncAnimation, PillowWriter

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Put the CSV in the same folder as this script, or paste the full path here.
dataset_path = r"spotify_top_1000_tracks.csv"

student_name = "Luke Daniel P Perilla"
student_id = "TUPM-26-1152"       # last 3 characters ("152") drive your colors

OUT_DIR = "lab8_outputs"          # screenshots of every plot get saved here
os.makedirs(OUT_DIR, exist_ok=True)


def show(name):
    """Save the current figure (for your report) and display it."""
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=150, bbox_inches="tight")
    plt.show()


# %% ---------------- STEP 2: LOAD + PREPROCESS ----------------
df = pd.read_csv(dataset_path, encoding="utf-8")
print("Columns:", list(df.columns))      # check names here if you get a KeyError

df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
df["year"] = df["release_date"].dt.year

# Some versions of the CSV only have duration in ms
if "duration_min" not in df.columns and "duration_ms" in df.columns:
    df["duration_min"] = df["duration_ms"] / 60000

print("Dataset loaded and basic preprocessing complete!")
print(df.head(3))

# %% ---------------- STEP 3: CLEAN + FEATURE ENGINEERING ----------------
for c in ["track_name", "artist", "album"]:
    df[c] = df[c].astype(str).str.strip()

# Drop rows with no valid date (the manual's fillna(0) creates a fake year 0)
df = df.dropna(subset=["year"]).copy()
df["year"] = df["year"].astype(int)


cols_to_drop = ["spotify_url", "id", "time_signature", "key", "mode"]
df = df.drop(columns=cols_to_drop, errors="ignore")

if "tempo" in df.columns:
    df["tempo_category"] = pd.cut(df["tempo"], bins=[0, 100, 140, np.inf],
                                  labels=["Slow", "Medium", "Fast"], right=False)
    print("Feature 'tempo_category' created.")
else:
    print("Warning: 'tempo' column not found; skipping 'tempo_category'.")

df = df.drop_duplicates(subset=["track_name", "artist"], keep="first")

# Columns used later by the Observation table
df["release_year"] = df["release_date"].dt.year
df["decade"] = (df["release_year"] // 10 * 10).astype(int)

print("Data cleaning and feature engineering complete.")
print(f"Final Row Count after deduplication: {len(df)}")

# %% ---------------- PROCEDURE 1: HISTOGRAM ----------------
plt.figure(figsize=(10, 6))
plt.hist(df["popularity"], bins=40, color="indianred", edgecolor="darkred")
plt.title("Distribution of Song Popularity", fontsize=14)
plt.xlabel("Popularity Score (0-100)")
plt.ylabel("Frequency")
plt.grid(True, linestyle="--", alpha=0.7)
show("proc1_histogram")
# Try It: change bins to 20, 50, 80; swap 'popularity' for 'duration_min'

# %% ---------------- PROCEDURE 2: BOXPLOT ----------------
plt.figure(figsize=(12, 6))
sns.boxplot(x="year", y="popularity", data=df, palette="viridis")
plt.title("Popularity Distribution by Release Year", fontsize=14)
plt.xlabel("Release Year")
plt.ylabel("Popularity Score")
plt.xticks(rotation=45)
plt.grid(True, linestyle="--", alpha=0.7)
show("proc2_boxplot")
# Try It: palette='plasma' or 'magma'

# %% ---------------- PROCEDURE 3: SCATTER ----------------
plt.figure(figsize=(10, 6))
sns.scatterplot(x="duration_min", y="popularity", data=df, alpha=0.6, color="darkorange")
plt.title("Song Duration vs. Popularity", fontsize=14)
plt.xlabel("Duration (minutes)")
plt.ylabel("Popularity Score (0-100)")
plt.grid(True, linestyle="--", alpha=0.7)
# Try It (regression line): uncomment
# sns.regplot(x="duration_min", y="popularity", data=df, scatter=False, color="grey")
show("proc3_scatter")

# %% ---------------- PROCEDURE 4: PAIR PLOT ----------------
sns.pairplot(df[["duration_min", "popularity"]], diag_kind="kde", corner=True,
             plot_kws={"alpha": 0.6, "color": "#990000"})
plt.suptitle("Pair Plot of Duration and Popularity", y=1.02, fontsize=16)
show("proc4_pairplot")
# Try It: diag_kind='hist'

# %% ---------------- PROCEDURE 5: JOINT PLOT ----------------
# (jointplot makes its own figure, so no plt.figure() needed)
sns.jointplot(x="duration_min", y="popularity", data=df, kind="scatter", height=8,
              marginal_kws={"bins": 30, "color": "gray", "edgecolor": "black"},
              joint_kws={"alpha": 0.6, "color": "darkred"})
plt.suptitle("Joint Distribution of Duration and Popularity", y=1.02, fontsize=14)
show("proc5_jointplot")
# Try It: kind='kde' or 'reg' (remove marginal_kws 'edgecolor' if it errors for kde)

# %% ---------------- PROCEDURE 6: ANIMATED LINE CHART ----------------
yearly_popularity = (df.groupby("year")["popularity"].mean()
                       .reset_index().sort_values("year").reset_index(drop=True))

fig, ax = plt.subplots(figsize=(10, 6))
ax.set_xlim(yearly_popularity["year"].min(), yearly_popularity["year"].max())
ax.set_ylim(0, yearly_popularity["popularity"].max() * 1.1)
line, = ax.plot([], [], color="royalblue", linewidth=2.5, label="Average Popularity")
ax.set_title("Evolution of Track Popularity Over Time", fontsize=14, color="navy")
ax.set_xlabel("Year of Release", fontsize=12)
ax.set_ylabel("Average Popularity", fontsize=12)
ax.legend(loc="upper left")
plt.tight_layout()


def animate(i):
    line.set_data(yearly_popularity["year"][:i + 1], yearly_popularity["popularity"][:i + 1])
    return (line,)


ani = FuncAnimation(fig, animate, frames=len(yearly_popularity), interval=100, repeat=False)
gif_path = os.path.abspath(os.path.join(OUT_DIR, "yearly_popularity_trend.gif"))
ani.save(gif_path, writer=PillowWriter(fps=10))
print(f"GIF saved successfully at: {gif_path}")
plt.close(fig)
# Try It: interval=60 for faster animation

# %% ---------------- SECTION IV: OBSERVATION TABLE ----------------
# Item 0 - personalization
id_num = int(student_id[-3:])
color1 = f"#{(id_num * 7) % 256:02x}{(id_num * 3) % 256:02x}{(id_num * 5) % 256:02x}"
color2 = f"#{(id_num * 2) % 256:02x}{(id_num * 9) % 256:02x}{(id_num * 4) % 256:02x}"
tag = f"{student_name} ({student_id})"
print("color1:", color1, "| color2:", color2)

# %% Item 1 - Histogram of duration
plt.figure(figsize=(8, 5))
df["duration_min"].plot(kind="hist", bins=30, color=color1, alpha=0.7)
plt.title(f"{tag}\nHistogram of Song Duration")
plt.xlabel("Duration (min)")
plt.ylabel("Frequency")
show("obs01_hist_duration")

# %% Item 2 - Boxplot by decade
plt.figure(figsize=(8, 5))
sns.boxplot(x="decade", y="popularity", data=df, palette="coolwarm")
plt.title(f"{tag}\nBoxplot of Popularity by Decade")
show("obs02_box_decade")

# %% Item 3 - Top 10 artists by song count
plt.figure(figsize=(8, 5))
sns.countplot(y="artist", data=df, order=df["artist"].value_counts().head(10).index,
              palette="viridis")
plt.title(f"{tag}\nTop 10 Artists by Song Count")
show("obs03_top10_artists")

# %% Item 4 - Violin ("ridge style") by decade
plt.figure(figsize=(8, 5))
order = sorted(df["decade"].unique())
try:
    sns.violinplot(data=df, x="duration_min", y="decade", orient="h", order=order,
                   palette="coolwarm", density_norm="width")
except TypeError:  # older seaborn
    sns.violinplot(data=df, x="duration_min", y="decade", orient="h", order=order,
                   palette="coolwarm", scale="width")
plt.title(f"{tag}\nRidge Style Plot by Decade")
show("obs04_violin_decade")

# %% Item 5 - Average popularity per decade
plt.figure(figsize=(8, 5))
avg_pop = df.groupby("decade")["popularity"].mean()
avg_pop.plot(kind="line", color=color1, marker="o")
plt.title(f"{tag}\nAverage Popularity per Decade")
plt.xlabel("Decade")
plt.ylabel("Average Popularity")
plt.grid(True)
show("obs05_avgpop_decade")

# %% Item 6 - Number of songs over time (area)
plt.figure(figsize=(8, 5))
count_by_year = df["release_year"].value_counts().sort_index()
count_by_year.plot(kind="area", color=color2, alpha=0.7)
plt.title(f"{tag}\nNumber of Songs Over Time")
plt.xlabel("Year")
plt.ylabel("Count")
show("obs06_area_songs")

# %% Item 7 - FacetGrid by decade
g = sns.FacetGrid(df, col="decade", col_wrap=4, height=3)
g.map_dataframe(sns.scatterplot, x="duration_min", y="popularity", color=color1)
g.figure.suptitle(f"{tag}\nPopularity vs Duration per Decade", y=1.02)
show("obs07_facetgrid")

# %% Item 8 - Top 10 longest songs (lollipop)
# plt.stem() fails with text on the x-axis in many versions, so we draw the lollipop manually.
longest = df.nlargest(10, "duration_min")
plt.figure(figsize=(9, 6))
x = np.arange(len(longest))
plt.vlines(x, 0, longest["duration_min"], color="#888888")
plt.plot(x, longest["duration_min"], "o", color=color1)
plt.xticks(x, longest["track_name"], rotation=90)
plt.title(f"{tag}\nTop 10 Longest Songs")
plt.ylabel("Duration (min)")
show("obs08_lollipop")

# %% Item 9 - Average duration, top 5 artists (dot chart)
plt.figure(figsize=(8, 5))
avg_duration = df.groupby("artist")["duration_min"].mean().nlargest(5)
plt.plot(avg_duration.values, avg_duration.index, "o", color=color2)
plt.title(f"{tag}\nAverage Duration: Top 5 Artists")
plt.xlabel("Duration (min)")
plt.grid(True)
show("obs09_dotchart")

# %% Item 10 - Top 3 artists by decade (stacked bar)
crosstab = pd.crosstab(df["decade"], df["artist"])
top3 = df["artist"].value_counts().head(3).index
crosstab[top3].plot(kind="bar", stacked=True, colormap="coolwarm", figsize=(8, 5))
plt.title(f"{tag}\nTop 3 Artists by Decade")
plt.ylabel("Number of Songs")
show("obs10_stacked_bar")

# %% Item 11 - Top 10 tracks by popularity
top_tracks = df.nlargest(10, "popularity")
plt.figure(figsize=(9, 5))
plt.barh(top_tracks["track_name"], top_tracks["popularity"], color=color1)
plt.xlabel("Popularity")
plt.title(f"{tag}\nTop 10 Tracks by Popularity")
plt.gca().invert_yaxis()
show("obs11_top10_tracks")

# %% Item 12 - Strip plot, top artists
top_artists = df["artist"].value_counts().head(3).index
plt.figure(figsize=(8, 5))
sns.stripplot(data=df[df["artist"].isin(top_artists)], x="artist", y="duration_min",
              palette=["#8C1515", "#888888", color1])   # 3 artists -> 3 colors
plt.title(f"{tag}\nDuration of Top Artists")
show("obs12_stripplot")

# %% Item 13 - Pie of top 5 albums
top_albums = df["album"].value_counts().head(5)
colors = ["#8C1515", color1, "#888888", color2, "#666666"]
plt.figure(figsize=(7, 7))
plt.pie(top_albums, labels=top_albums.index, autopct="%1.1f%%", colors=colors)
plt.title(f"{tag}\nTop 5 Albums Distribution")
show("obs13_pie_albums")

# %% Item 14 - Clustermap
numerical_cols = ["popularity", "duration_min"]
df_numeric = df[numerical_cols].dropna()
cg = sns.clustermap(df_numeric.corr(), annot=True, cmap="viridis", linewidths=.75,
                    figsize=(6, 6))
cg.figure.suptitle(f"{tag}\nHierarchical Clustering of Features")
show("obs14_clustermap")

# %% Item 15 - Pair plot of key attributes
sns.pairplot(df[["duration_min", "popularity", "release_year"]], diag_kind="kde")
plt.suptitle(f"{tag}\nPair Plot of Key Attributes", y=1.02)
show("obs15_pairplot")

# %% Item 16 - Songs released per year (bar)
plt.figure(figsize=(12, 5))
df["release_year"].value_counts().sort_index().plot(kind="bar", color=color2)
plt.title(f"{tag}\nSongs Released per Year")
plt.ylabel("Count")
show("obs16_bar_year")

# %% Item 17 - Swarm plot (first 50 rows)
plt.figure(figsize=(12, 6))
sns.swarmplot(data=df.head(50), x="artist", y="popularity", palette="coolwarm")
plt.title(f"{tag}\nSwarm Plot of Artist Popularity (Sample 50)")
plt.xticks(rotation=45, ha="right")
show("obs17_swarm")

# %% Item 18 - Hexbin
plt.figure(figsize=(8, 6))
plt.hexbin(df["duration_min"], df["popularity"], gridsize=20, cmap="coolwarm", alpha=0.7)
plt.colorbar(label="Count")
plt.xlabel("Duration (min)")
plt.ylabel("Popularity")
plt.title(f"{tag}\nHexbin Plot of Duration vs Popularity")
show("obs18_hexbin")

# %% Item 19 - ECDF
plt.figure(figsize=(8, 5))
sns.ecdfplot(data=df, x="duration_min", color=color1)
plt.title(f"{tag}\nECDF of Song Duration")
plt.xlabel("Duration (min)")
plt.ylabel("Cumulative Probability")
show("obs19_ecdf")

# %% Item 20 - Grouped bar, avg popularity by decade & top artists
avg_artist_decade = (df.groupby(["decade", "artist"])["popularity"].mean()
                       .unstack().fillna(0))
avg_artist_decade[top3].plot(kind="bar", figsize=(8, 4))
plt.title(f"{tag}\nAverage Popularity by Decade and Top Artists")
plt.ylabel("Average Popularity")
show("obs20_grouped_bar")

print(f"\nDone! All images are in the '{OUT_DIR}' folder.")
