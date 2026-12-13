import matplotlib; matplotlib.use('Agg')

import matplotlib.pyplot as plt; plt.show = lambda *a, **k: plt.close('all')

def display(x, *a, **k): print(x)

print('\n##### CELL 2 #####')
# Install CatBoost if needed

# Data handling and visualization
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import itertools
import warnings

# Machine learning and evaluation

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.metrics import accuracy_score
from sklearn.base import clone
from scipy import stats

# Display settings
pd.set_option("display.max_columns", None)
pd.set_option("display.precision", 4)
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# Reproducibility and warnings
RANDOM_SEED = 474
np.random.seed(RANDOM_SEED)
warnings.filterwarnings("ignore")

print("✓ Setup complete!")

print('\n##### CELL 5 #####')
# Change this list only if your available season files differ.
seasons = [
    "07-08","08-09","09-10","10-11","11-12",
    "12-13","13-14","14-15","15-16","16-17",
    "17-18","18-19","19-20","20-21","21-22",
    "22-23","23-24","24-25","25-26","26-27"
]

frames = []

for season in seasons:
    temp = pd.read_csv(f"{season}.csv")
    temp["Season"] = season
    frames.append(temp)

df = pd.concat(frames, ignore_index=True)

# Remove rows that are not actual matches.
df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTR"]).copy()

# Convert dates.
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")

# Sort chronologically.
df = df.sort_values(["Date", "HomeTeam", "AwayTeam"]).reset_index(drop=True)

print("Dataset shape:", df.shape)
print("Date range:", df["Date"].min(), "to", df["Date"].max())
print("Number of seasons:", df["Season"].nunique())
print("Number of clubs:", pd.unique(pd.concat([df["HomeTeam"], df["AwayTeam"]])).size)

df.head()


print('\n##### CELL 8 #####')
# ============================================================
# Load Additional Historical Data
# ============================================================

# 20 Championship seasons: 2006-07 through 2025-26
championship_seasons = [
    "06-07", "07-08", "08-09", "09-10", "10-11",
    "11-12", "12-13", "13-14", "14-15", "15-16",
    "16-17", "17-18", "18-19", "19-20", "20-21",
    "21-22", "22-23", "23-24", "24-25", "25-26"
]

championship_frames = []

for season in championship_seasons:
    temp = pd.read_csv(f"{season}_championship.csv")
    temp["Season"] = season
    temp["League"] = "Championship"
    championship_frames.append(temp)

championship_df = pd.concat(
    championship_frames, ignore_index=True
)

# EPL 2006-07: historical reference season
epl_0607 = pd.read_csv("06-07.csv")
epl_0607["Season"] = "06-07"
epl_0607["League"] = "Premier League"

# Historical EPL data includes 2006-07 plus the
# existing main EPL dataset
epl_history = pd.concat(
    [epl_0607, df.assign(League="Premier League")],
    ignore_index=True
)

# Combine historical sources
historical_df = pd.concat(
    [epl_history, championship_df],
    ignore_index=True
)

historical_df = historical_df.dropna(
    subset=["HomeTeam", "AwayTeam", "FTR"]
).copy()

historical_df["Date"] = pd.to_datetime(
    historical_df["Date"],
    dayfirst=True,
    errors="coerce"
)

historical_df = historical_df.sort_values(
    ["Date", "League", "HomeTeam", "AwayTeam"]
).reset_index(drop=True)

print("Main EPL matches:", len(df))
print("Championship historical matches:", len(championship_df))
print("Total historical matches:", len(historical_df))
print("Historical seasons:", historical_df["Season"].nunique())
print("Historical leagues:", historical_df["League"].unique())


print('\n##### CELL 11 #####')
# Check missing values in historical match statistics
required_cols = [
    "Date", "HomeTeam", "AwayTeam",
    "FTR", "FTHG", "FTAG",
    "HS", "AS", "HST", "AST"
]

display(
    historical_df[required_cols]
    .isna()
    .sum()
    .to_frame("Missing Values")
)

print('\n##### CELL 13 #####')
missing_matches = historical_df[
    historical_df[["HS", "AS", "HST", "AST"]].isna().any(axis=1)
]

display(missing_matches[
    ["Date", "Season", "League", "HomeTeam", "AwayTeam",
     "FTR", "FTHG", "FTAG", "HS", "AS", "HST", "AST"]
])

print('\n##### CELL 15 #####')
# Remove the cancelled Bolton vs Brentford match (April 27, 2019)
historical_df = historical_df[
    ~(
        (historical_df["Date"] == "2019-04-27") &
        (historical_df["HomeTeam"] == "Bolton") &
        (historical_df["AwayTeam"] == "Brentford") &
        (historical_df["League"] == "Championship")
    )
].reset_index(drop=True)

# Verify the updated dataset
print("Remaining historical matches:", len(historical_df))

print("\nMissing values after removal:")
display(historical_df[required_cols].isna().sum().to_frame("Missing Values"))

print("✓ No missing values confirmation!")

print('\n##### CELL 18 #####')
feature_summary = pd.DataFrame({
    "Feature": df.columns,
    "Data Type": [
        "Numeric" if pd.api.types.is_numeric_dtype(df[c])
        else "Date" if pd.api.types.is_datetime64_any_dtype(df[c])
        else "Categorical"
        for c in df.columns
    ],
    "Range / Values": [
        f"{df[c].min():.2f} to {df[c].max():.2f}"
        if pd.api.types.is_numeric_dtype(df[c])
        else f"{df[c].min().date()} to {df[c].max().date()}"
        if pd.api.types.is_datetime64_any_dtype(df[c])
        and df[c].notna().any()
        else ", ".join(map(str, df[c].dropna().unique()[:5]))
        for c in df.columns
    ]
})

feature_summary

print('\n##### CELL 20 #####')
# Key variables for initial dataset exploration
key_features = [
    "Date", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "FTR",
    "HTHG", "HTAG", "HTR",
    "HS", "AS", "HST", "AST"
]

# Summarize data types and ranges
feature_summary = pd.DataFrame({
    "Feature": key_features,
    "Data Type": [
        "Numeric" if pd.api.types.is_numeric_dtype(df[c])
        else "Date" if pd.api.types.is_datetime64_any_dtype(df[c])
        else "Categorical"
        for c in key_features
    ],
    "Range / Values": [
        f"{df[c].min():.0f} to {df[c].max():.0f}"
        if pd.api.types.is_numeric_dtype(df[c])
        else f"{df[c].min().date()} to {df[c].max().date()}"
        if pd.api.types.is_datetime64_any_dtype(df[c])
        else ", ".join(map(str, df[c].dropna().unique()[:5]))
        for c in key_features
    ]
})

display(feature_summary)


print('\n##### CELL 24 #####')
# Target distribution
outcome_counts = df["FTR"].value_counts().reindex(["H", "D", "A"])
outcome_pct = (outcome_counts / outcome_counts.sum() * 100).round(2)

eda_target = pd.DataFrame({
    "Matches": outcome_counts,
    "Percent": outcome_pct
})

eda_target


print('\n##### CELL 27 #####')
# Visualization 1: Outcome percentages by season
season_outcomes = (
    pd.crosstab(df["Season"], df["FTR"], normalize="index")
    .reindex(columns=["H", "D", "A"])
    * 100
)

fig, ax = plt.subplots(figsize=(11, 5))

for result in ["H", "D", "A"]:
    ax.plot(season_outcomes.index, season_outcomes[result], marker="o", label=result)

ax.set_title("Match Outcome Percentages by Season")
ax.set_xlabel("Season")
ax.set_ylabel("Percent of Matches")
ax.tick_params(axis="x", rotation=60)
ax.legend(title="Result")
plt.tight_layout()
plt.show()

season_outcomes.tail()


print('\n##### CELL 30 #####')
# Visualization 2: Distribution of Home and Away Goals
fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(df["FTHG"].dropna(), bins=np.arange(-0.5, 8.5, 1), alpha=0.6, label="Home Goals")
ax.hist(df["FTAG"].dropna(), bins=np.arange(-0.5, 8.5, 1), alpha=0.6, label="Away Goals")

ax.set_title("Distribution of Home and Away Goals")
ax.set_xlabel("Goals")
ax.set_ylabel("Number of Matches")
ax.legend()
plt.tight_layout()
plt.show()


print('\n##### CELL 34 #####')
# Visualization 2: Bar chart showing top 15 teams with the most wins

# Count home and away wins separately
home_wins = df.loc[df["FTR"] == "H", "HomeTeam"].value_counts()
away_wins = df.loc[df["FTR"] == "A", "AwayTeam"].value_counts()

# Combine wins and select the top 15 teams
total_wins = home_wins.add(away_wins, fill_value=0).astype(int)
top_15 = total_wins.nlargest(15).sort_values()

# Create horizontal bar chart
fig, ax = plt.subplots(figsize=(11, 7))

bars = ax.barh(top_15.index, top_15.values, color="steelblue")

# Add win counts to each bar
for bar in bars:
    ax.text(
        bar.get_width() + 3,
        bar.get_y() + bar.get_height() / 2,
        f"{int(bar.get_width())}",
        va="center",
        fontsize=10
    )

ax.set_title("Top 15 Premier League Teams by Total Wins (2007–2026)", fontsize=15)
ax.set_xlabel("Total Wins")
ax.set_ylabel("Team")
ax.set_xlim(0, top_15.max() * 1.12)

plt.tight_layout()
plt.show()

print('\n##### CELL 39 #####')
# ============================================================
# 4a. Recent Form: Previous Five Matches
#     Using EPL + Championship Historical Data
# ============================================================

import numpy as np
import pandas as pd

# ============================================================
# 1. Prepare Historical Match Data
# ============================================================

# Use both Premier League and Championship matches.
# The 2006-07 EPL season provides additional history for
# teams appearing in the 2007-08 prediction dataset.
#
# Championship matches provide historical information for
# teams promoted to the Premier League.
#
# The main EPL dataset (df) remains our prediction target.

history = historical_df.copy()

history["Date"] = pd.to_datetime(
    history["Date"], errors="coerce"
)

df["Date"] = pd.to_datetime(
    df["Date"], errors="coerce"
)

# Convert match results into league points
history["HomePoints"] = history["FTR"].map({
    "H": 3, "D": 1, "A": 0
})

history["AwayPoints"] = history["FTR"].map({
    "H": 0, "D": 1, "A": 3
})

# Create a unique historical match identifier
history = history.sort_values(
    ["Date", "League", "HomeTeam", "AwayTeam"],
    kind="stable"
).reset_index(drop=True)

history["HistoryMatchID"] = history.index

# ============================================================
# 2. Construct Home and Away Team Histories
# ============================================================

home_hist = pd.DataFrame({
    "HistoryMatchID": history["HistoryMatchID"],
    "Date": history["Date"],
    "Team": history["HomeTeam"],
    "Points": history["HomePoints"],
    "GoalsScored": history["FTHG"],
    "GoalsConceded": history["FTAG"],
    "Shots": history["HS"],
    "ShotsAllowed": history["AS"],
    "ShotsOnTarget": history["HST"],
    "ShotsOnTargetAllowed": history["AST"]
})

away_hist = pd.DataFrame({
    "HistoryMatchID": history["HistoryMatchID"],
    "Date": history["Date"],
    "Team": history["AwayTeam"],
    "Points": history["AwayPoints"],
    "GoalsScored": history["FTAG"],
    "GoalsConceded": history["FTHG"],
    "Shots": history["AS"],
    "ShotsAllowed": history["HS"],
    "ShotsOnTarget": history["AST"],
    "ShotsOnTargetAllowed": history["HST"]
})

team_history = pd.concat(
    [home_hist, away_hist],
    ignore_index=True
)

# Sort each team's matches chronologically.
# Do NOT group by season: form should carry across seasons.

team_history = team_history.sort_values(
    ["Team", "Date", "HistoryMatchID"],
    kind="stable"
).reset_index(drop=True)

# ============================================================
# 3. Calculate Previous-Five-Match Statistics
# ============================================================

roll_cols = [
    "Points",
    "GoalsScored",
    "GoalsConceded",
    "Shots",
    "ShotsAllowed",
    "ShotsOnTarget",
    "ShotsOnTargetAllowed"
]

# Calculate rolling averages separately for each team.
#
# shift(1) excludes the current match.
# rolling(5) uses the previous five matches.
# min_periods=5 requires five prior observations.
#
# Grouping by Team rather than Team + Season allows
# historical form to carry across season boundaries.

for col in roll_cols:
    team_history[f"Last5_{col}"] = (
        team_history.groupby("Team")[col]
        .transform(
            lambda x: x.shift(1)
                       .rolling(5, min_periods=5)
                       .mean()
        )
    )

team_history = team_history.rename(
    columns={"Last5_Points": "Last5_PPG"}
)

hist_features = [
    "Last5_PPG",
    "Last5_GoalsScored",
    "Last5_GoalsConceded",
    "Last5_Shots",
    "Last5_ShotsAllowed",
    "Last5_ShotsOnTarget",
    "Last5_ShotsOnTargetAllowed"
]

# ============================================================
# 4. Match Historical Features to EPL Observations
# ============================================================

# Use an as-of merge to find the most recent historical
# record strictly BEFORE each EPL match date.
#
# This avoids including the match's own statistics.
# It also works when a team's recent matches were played
# in the Championship or in a previous season.

df = df.reset_index(drop=True).copy()
df["MatchID"] = np.arange(len(df))

# The current match is excluded using allow_exact_matches=False.
# Therefore, only matches from earlier dates are eligible.

home_lookup = (
    df[["MatchID", "Date", "HomeTeam"]]
    .rename(columns={"HomeTeam": "Team"})
    .sort_values("Date")
)

away_lookup = (
    df[["MatchID", "Date", "AwayTeam"]]
    .rename(columns={"AwayTeam": "Team"})
    .sort_values("Date")
)

history_lookup = (
    team_history[
        ["Date", "Team"] + hist_features
    ]
    .sort_values("Date")
)

# IMPORTANT:
# The rolling features on a historical match describe
# the five matches BEFORE that historical match.
#
# To predict an upcoming match, we need the last five
# completed matches as of that prediction date.
#
# Therefore, use a separate rolling calculation that
# includes the latest completed historical match.

for col in roll_cols:
    team_history[f"Available5_{col}"] = (
        team_history.groupby("Team")[col]
        .transform(
            lambda x: x.rolling(
                5, min_periods=5
            ).mean()
        )
    )

team_history = team_history.rename(
    columns={"Available5_Points": "Available5_PPG"}
)

available_features = [
    f"Available5_{col}"
    for col in [
        "PPG",
        "GoalsScored",
        "GoalsConceded",
        "Shots",
        "ShotsAllowed",
        "ShotsOnTarget",
        "ShotsOnTargetAllowed"
    ]
]

history_lookup = (
    team_history[
        ["Date", "Team"] + available_features
    ]
    .sort_values("Date")
)

# Home team: most recent available five-match averages
home_f = pd.merge_asof(
    home_lookup,
    history_lookup,
    on="Date",
    by="Team",
    direction="backward",
    allow_exact_matches=False
)

# Away team: most recent available five-match averages
away_f = pd.merge_asof(
    away_lookup,
    history_lookup,
    on="Date",
    by="Team",
    direction="backward",
    allow_exact_matches=False
)

# Rename historical features
home_f = home_f.rename(columns={
    f"Available5_{c.replace('Last5_', '')}":
    f"Home_{c}"
    for c in hist_features
})

away_f = away_f.rename(columns={
    f"Available5_{c.replace('Last5_', '')}":
    f"Away_{c}"
    for c in hist_features
})

home_f = home_f[
    ["MatchID"] + [f"Home_{c}" for c in hist_features]
]

away_f = away_f[
    ["MatchID"] + [f"Away_{c}" for c in hist_features]
]

# ============================================================
# 5. Merge Recent-Form Features into Main EPL Dataset
# ============================================================

cols_to_drop = (
    [f"Home_{c}" for c in hist_features]
    + [f"Away_{c}" for c in hist_features]
    + ["Form_Difference"]
)

df = df.drop(
    columns=[c for c in cols_to_drop if c in df.columns]
)

df = df.merge(
    home_f,
    on="MatchID",
    how="left",
    validate="one_to_one"
)

df = df.merge(
    away_f,
    on="MatchID",
    how="left",
    validate="one_to_one"
)

df = df.drop(columns=["MatchID"])

# ============================================================
# 6. Create Recent-Form Difference
# ============================================================

df["Form_Difference"] = (
    df["Home_Last5_PPG"] -
    df["Away_Last5_PPG"]
)

# ============================================================
# 7. Define Final Base Features
# ============================================================

base_features = [
    "HomeTeam",
    "AwayTeam",
    "Home_Last5_PPG",
    "Away_Last5_PPG",
    "Form_Difference",
    "Home_Last5_GoalsScored",
    "Away_Last5_GoalsScored",
    "Home_Last5_GoalsConceded",
    "Away_Last5_GoalsConceded",
    "Home_Last5_ShotsOnTarget",
    "Away_Last5_ShotsOnTarget",
    "Home_Last5_ShotsOnTargetAllowed",
    "Away_Last5_ShotsOnTargetAllowed",
    "Home_Last5_Shots",
    "Away_Last5_Shots",
    "Home_Last5_ShotsAllowed",
    "Away_Last5_ShotsAllowed"
]

target = "FTR"

# ============================================================
# 8. Verify Feature Engineering
# ============================================================

print("Total base features:", len(base_features))
print("EPL observations preserved:", len(df))

print("\nMissing values in recent-form features:")

display(
    df[base_features]
    .isna()
    .sum()
    .sort_values(ascending=False)
    .to_frame("Missing Values")
)

print('\n##### CELL 42 #####')
# ============================================================
# 4b. Previous-Season Strength (EPL + Championship)
# ============================================================

import numpy as np
import pandas as pd

# ============================================================
# 1. Prepare Historical Data
# ============================================================

history = historical_df.copy()

# Convert full-time results into league points
history["HomePoints"] = history["FTR"].map({
    "H": 3, "D": 1, "A": 0
})

history["AwayPoints"] = history["FTR"].map({
    "H": 0, "D": 1, "A": 3
})

# ============================================================
# 2. Calculate Team-Season Totals
# ============================================================

home_season = (
    history.groupby(["Season", "League", "HomeTeam"])
    .agg(
        Games=("FTR", "size"),
        Points=("HomePoints", "sum"),
        GF=("FTHG", "sum"),
        GA=("FTAG", "sum")
    )
    .reset_index()
    .rename(columns={"HomeTeam": "Team"})
)

away_season = (
    history.groupby(["Season", "League", "AwayTeam"])
    .agg(
        Games=("FTR", "size"),
        Points=("AwayPoints", "sum"),
        GF=("FTAG", "sum"),
        GA=("FTHG", "sum")
    )
    .reset_index()
    .rename(columns={"AwayTeam": "Team"})
)

# Combine home and away performance
season_stats = (
    pd.concat([home_season, away_season], ignore_index=True)
    .groupby(["Season", "League", "Team"], as_index=False)
    [["Games", "Points", "GF", "GA"]]
    .sum()
)

# ============================================================
# 3. Calculate Per-Game Performance
# ============================================================

season_stats["PPG"] = (
    season_stats["Points"] / season_stats["Games"]
)

season_stats["GF_per_game"] = (
    season_stats["GF"] / season_stats["Games"]
)

season_stats["GA_per_game"] = (
    season_stats["GA"] / season_stats["Games"]
)

# Identify previous-season league
season_stats["PrevSeason_Championship"] = (
    season_stats["League"] == "Championship"
).astype(int)

# ============================================================
# 4. Shift Statistics Forward One Season
# ============================================================

# Include the 2006-07 reference season
seasons = sorted(historical_df["Season"].unique())

# Also include the current EPL season as a destination
all_seasons = sorted(
    set(seasons).union(set(df["Season"].unique()))
)

season_map = {
    all_seasons[i]: all_seasons[i + 1]
    for i in range(len(all_seasons) - 1)
}

season_stats["Season"] = (
    season_stats["Season"].map(season_map)
)

season_stats = season_stats.dropna(subset=["Season"])

# Keep only required columns
season_stats = season_stats[
    [
        "Season",
        "Team",
        "PPG",
        "GF_per_game",
        "GA_per_game",
        "PrevSeason_Championship"
    ]
]

# ============================================================
# 5. Prepare Home and Away Features
# ============================================================

home_prev = season_stats.rename(columns={
    "Team": "HomeTeam",
    "PPG": "Home_PrevSeason_PPG",
    "GF_per_game": "Home_PrevSeason_GF",
    "GA_per_game": "Home_PrevSeason_GA",
    "PrevSeason_Championship": "Home_PrevSeason_Championship"
})

away_prev = season_stats.rename(columns={
    "Team": "AwayTeam",
    "PPG": "Away_PrevSeason_PPG",
    "GF_per_game": "Away_PrevSeason_GF",
    "GA_per_game": "Away_PrevSeason_GA",
    "PrevSeason_Championship": "Away_PrevSeason_Championship"
})

# ============================================================
# 6. Remove Previously Generated Features
# ============================================================

# Prevent duplicate columns if this cell is rerun
old_prev_cols = [
    col for col in df.columns
    if "PrevSeason" in col
]

df = df.drop(columns=old_prev_cols)

# ============================================================
# 7. Merge Previous-Season Statistics into EPL Matches
# ============================================================

original_matches = len(df)

df = df.merge(
    home_prev,
    on=["Season", "HomeTeam"],
    how="left",
    validate="many_to_one"
)

df = df.merge(
    away_prev,
    on=["Season", "AwayTeam"],
    how="left",
    validate="many_to_one"
)

assert len(df) == original_matches, (
    "Merge changed the number of EPL matches."
)

# ============================================================
# 8. Calculate Relative Strength Differences
# ============================================================

df["PrevSeason_PPG_Diff"] = (
    df["Home_PrevSeason_PPG"] -
    df["Away_PrevSeason_PPG"]
)

df["PrevSeason_GF_Diff"] = (
    df["Home_PrevSeason_GF"] -
    df["Away_PrevSeason_GF"]
)

df["PrevSeason_GA_Diff"] = (
    df["Home_PrevSeason_GA"] -
    df["Away_PrevSeason_GA"]
)

# ============================================================
# 9. Define Previous-Season Predictors
# ============================================================

prev_features = [
    "Home_PrevSeason_PPG",
    "Away_PrevSeason_PPG",
    "Home_PrevSeason_GF",
    "Away_PrevSeason_GF",
    "Home_PrevSeason_GA",
    "Away_PrevSeason_GA",
    "PrevSeason_PPG_Diff",
    "PrevSeason_GF_Diff",
    "PrevSeason_GA_Diff",
    "Home_PrevSeason_Championship",
    "Away_PrevSeason_Championship"
]

# ============================================================
# 10. Verify Feature Engineering
# ============================================================

print("Previous-season features created:", len(prev_features))
print("EPL matches preserved:", len(df))

print("\nMissing values in previous-season features:")

display(
    df[prev_features]
    .isna()
    .sum()
    .sort_values(ascending=False)
    .to_frame("Missing Values")
)

print(
    "\nComplete previous-season observations:",
    df.dropna(subset=prev_features).shape[0]
)

print('\n##### CELL 45 #####')
# ============================================================
# 4c. Pre-Match Elo Ratings (EPL + Championship History)
# ============================================================

import numpy as np
import pandas as pd

# ============================================================
# 1. Prepare Historical Match Data
# ============================================================

history = historical_df.copy()

history["Date"] = pd.to_datetime(
    history["Date"], errors="coerce"
)

history = history.sort_values(
    ["Date", "League", "HomeTeam", "AwayTeam"],
    kind="stable"
).reset_index(drop=True)

# ============================================================
# 2. Initialize Elo Parameters
# ============================================================

K = 20
HOME_ADVANTAGE = 100

# Illustrative initial ratings by league.
# These are modeling assumptions, not estimated values.
INITIAL_EPL = 1500.0
INITIAL_CHAMPIONSHIP = 1350.0

ratings = {}

# Store pre-match ratings for each historical match
home_elos = []
away_elos = []

# ============================================================
# 3. Update Elo Ratings Chronologically
# ============================================================

for _, row in history.iterrows():

    home = row["HomeTeam"]
    away = row["AwayTeam"]
    league = row["League"]

    initial_rating = (
        INITIAL_EPL
        if league == "Premier League"
        else INITIAL_CHAMPIONSHIP
    )

    # Existing teams retain their previous ratings.
    # New teams receive a league-specific initial rating.
    rh = ratings.get(home, initial_rating)
    ra = ratings.get(away, initial_rating)

    # Record ratings BEFORE the current match
    home_elos.append(rh)
    away_elos.append(ra)

    # Expected home result
    expected_home = (
        1 / (
            1 + 10 ** (
                (ra - (rh + HOME_ADVANTAGE)) / 400
            )
        )
    )

    # Actual match result
    actual_home = {
        "H": 1.0,
        "D": 0.5,
        "A": 0.0
    }[row["FTR"]]

    # Update ratings AFTER the match
    change = K * (actual_home - expected_home)

    ratings[home] = rh + change
    ratings[away] = ra - change

# ============================================================
# 4. Attach Pre-Match Elo Ratings to Historical Data
# ============================================================

history["Home_Elo"] = home_elos
history["Away_Elo"] = away_elos

history["Elo_Difference"] = (
    history["Home_Elo"] - history["Away_Elo"]
)

# ============================================================
# 5. Merge Elo Ratings into EPL Prediction Dataset
# ============================================================

# Remove old Elo features if the cell is rerun
elo_features = [
    "Home_Elo",
    "Away_Elo",
    "Elo_Difference"
]

df = df.drop(
    columns=elo_features,
    errors="ignore"
)

original_matches = len(df)

# Match historical EPL records to original EPL observations
elo_lookup = history[
    history["League"] == "Premier League"
][
    [
        "Season",
        "Date",
        "HomeTeam",
        "AwayTeam"
    ] + elo_features
].copy()

# Validate unique match keys before merging
assert not elo_lookup.duplicated(
    ["Season", "Date", "HomeTeam", "AwayTeam"]
).any(), "Duplicate historical EPL match keys detected."

df = df.merge(
    elo_lookup,
    on=["Season", "Date", "HomeTeam", "AwayTeam"],
    how="left",
    validate="many_to_one"
)

assert len(df) == original_matches, (
    "Elo merge changed the number of EPL observations."
)

# ============================================================
# 6. Verify Elo Features
# ============================================================

print("Elo features created:", len(elo_features))
print("EPL matches preserved:", len(df))

print("\nMissing Elo values:")

display(
    df[elo_features]
    .isna()
    .sum()
    .to_frame("Missing Values")
)

print("\nSample pre-match Elo ratings:")

display(
    df[
        [
            "Season",
            "HomeTeam",
            "AwayTeam"
        ] + elo_features
    ].head(10)
)

print('\n##### CELL 48 #####')
display(df[base_features + prev_features + elo_features + [target]].head(10))

print('\n##### CELL 55 #####')

# ============================================================
# 0. PREPARE ALL ENGINEERED FEATURES
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    GridSearchCV, TimeSeriesSplit, cross_val_score
)

# Include all feature groups without duplicates
all_features = list(dict.fromkeys(
    base_features + prev_features + elo_features
))

print("Total original predictors:", len(all_features))

# Preserve chronological order
df_model = df.sort_values("Date", kind="stable").copy()

# Complete-case analysis: remove missing predictor values
df_model = df_model.dropna(
    subset=all_features + ["FTR"]
).reset_index(drop=True)

print("Matches remaining:", len(df_model))

# Reserve the most recent 20% for final testing
split = 5816  # FROZEN: the 5,816 development matches (before 2022-10-29). New matches never change the trained model.

X_train = df_model.iloc[:split][all_features].copy()
y_train = df_model.iloc[:split]["FTR"].copy()

X_test = df_model.iloc[split:][all_features].copy()
y_test = df_model.iloc[split:]["FTR"].copy()

print("Training matches:", len(X_train))
print("Reserved test matches:", len(X_test))

# Verify three outcome classes
print("Outcome classes:", sorted(y_train.unique()))
print("Number of classes:", y_train.nunique())

# ============================================================
# 1. BUILD MULTINOMIAL LOGISTIC REGRESSION PIPELINE
# ============================================================

categorical_cols = ["HomeTeam", "AwayTeam"]

numerical_cols = [
    col for col in all_features
    if col not in categorical_cols
]

preprocessor = ColumnTransformer([
    (
        "categorical",
        OneHotEncoder(handle_unknown="ignore"),
        categorical_cols
    ),
    (
        "numerical",
        StandardScaler(),
        numerical_cols
    )
])

# Multinomial Logistic Regression for H, D, A
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("selection", SelectKBest(score_func=f_classif)),
    ("classifier", LogisticRegression(
        solver="lbfgs",
        max_iter=2000,
        random_state=474
    ))
])

# ============================================================
# 2. FIVE-FOLD CHRONOLOGICAL CROSS-VALIDATION
# ============================================================

cv_clf = TimeSeriesSplit(n_splits=5)

n_folds = cv_clf.get_n_splits()
t_crit = stats.t.ppf(0.975, df=n_folds - 1)

# ============================================================
# 3. GRID SEARCH: NUMBER OF SELECTED FEATURES
# ============================================================

# k refers to encoded features after preprocessing.
# "all" retains every encoded feature.
k_candidates = [5, 10, 15, 20, 25, "all"]

grid_search = GridSearchCV(
    estimator=clone(pipeline),
    param_grid={"selection__k": k_candidates},
    cv=cv_clf,
    scoring="accuracy",
    refit=True,
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\nBest parameters:", grid_search.best_params_)
print(f"Best 5-fold CV Accuracy: {grid_search.best_score_:.4f}")
print(f"Best 5-fold CV Error: {1 - grid_search.best_score_:.4f}")

# ============================================================
# 4. DEFAULT MODEL: ALL ENCODED FEATURES
# ============================================================

default_model = clone(pipeline).set_params(
    selection__k="all"
)

default_scores = cross_val_score(
    default_model,
    X_train,
    y_train,
    cv=cv_clf,
    scoring="accuracy",
    n_jobs=-1
)

print(f"\nDefault CV Accuracy: {default_scores.mean():.4f}")
print("Default fold scores:", np.round(default_scores, 4))

# ============================================================
# 5. SUMMARIZE GRID SEARCH RESULTS
# ============================================================

cvr = pd.DataFrame(grid_search.cv_results_)

fold_cols = [
    f"split{i}_test_score"
    for i in range(n_folds)
]

cvr["mean"] = cvr[fold_cols].mean(axis=1)
cvr["sd"] = cvr[fold_cols].std(axis=1, ddof=1)

cvr["half_w"] = (
    t_crit * cvr["sd"] / np.sqrt(n_folds)
)

cvr["ci_low"] = cvr["mean"] - cvr["half_w"]
cvr["ci_high"] = cvr["mean"] + cvr["half_w"]

grid_rows = cvr[
    [
        "param_selection__k",
        "mean",
        "sd",
        "half_w",
        "ci_low",
        "ci_high"
    ]
].copy()

grid_rows["candidate"] = (
    grid_rows["param_selection__k"]
    .apply(lambda k: f"Multinomial LogReg k={k}")
)

# ============================================================
# 6. DEFAULT MODEL SUMMARY
# ============================================================

default_mean = default_scores.mean()
default_sd = default_scores.std(ddof=1)

default_half_w = (
    t_crit * default_sd / np.sqrt(n_folds)
)

default_row = pd.DataFrame([{
    "candidate": "Multinomial LogReg All (default)",
    "mean": default_mean,
    "sd": default_sd,
    "half_w": default_half_w,
    "ci_low": default_mean - default_half_w,
    "ci_high": default_mean + default_half_w
}])

# ============================================================
# 7. COMPARE AND RANK CANDIDATE MODELS
# ============================================================

combined = pd.concat([
    grid_rows[
        grid_rows["candidate"] != "Multinomial LogReg k=all"
    ],
    default_row
], ignore_index=True)

combined = combined.sort_values(
    "mean", ascending=False
).reset_index(drop=True)

print("\nCandidates ranked by CV Accuracy:")

display(
    combined[
        ["candidate", "mean", "sd", "ci_low", "ci_high"]
    ].round(4)
)

# ============================================================
# 8. VISUALIZE MODEL PERFORMANCE
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5))

colors = [
    "#F28C28"
    if c == "Multinomial LogReg All (default)"
    else "#3679B5"
    for c in combined["candidate"]
]

ax.bar(
    combined["candidate"],
    combined["mean"],
    yerr=combined["half_w"],
    color=colors,
    capsize=6,
    edgecolor="black"
)

for i, row in combined.iterrows():
    ax.text(
        i,
        row["mean"] + row["half_w"] + 0.008,
        f'{row["mean"]:.2%}',
        ha="center"
    )

ax.set_title(
    "Multinomial Logistic Regression Feature Selection - 5-Fold CV"
)
ax.set_ylabel("Mean CV Accuracy")
ax.set_xlabel("Feature Selection Configuration")
ax.set_ylim(0, 0.75)
ax.tick_params(axis="x", rotation=30)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

plt.tight_layout()
plt.show()

# ============================================================
# 9. PAIRED COMPARISON: BEST SELECTED VS DEFAULT
# ============================================================

best_k = grid_search.best_params_["selection__k"]

best_folds = cvr.loc[
    grid_search.best_index_,
    fold_cols
].to_numpy(dtype=float)

differences = best_folds - default_scores

difference_mean = differences.mean()

difference_half_w = (
    t_crit
    * differences.std(ddof=1)
    / np.sqrt(n_folds)
)

# Every fold must favor the selected model
all_folds_improve = bool(np.all(differences > 0))

MARGIN_ACC = 0.01

print(f"\nBest k: {best_k}")
print("Paired fold differences:", np.round(differences, 4))

print(
    f"Mean paired difference: "
    f"{difference_mean:+.4f} ± {difference_half_w:.4f}"
)

print("All folds favor selected model?", all_folds_improve)

# ============================================================
# 10. SELECT AND TRAIN PREFERRED MODEL
# ============================================================

if best_k == "all":
    champion = clone(default_model)
    print("Champion: Multinomial Logistic Regression with all features.")

elif all_folds_improve and difference_mean > MARGIN_ACC:
    champion = clone(pipeline).set_params(
        selection__k=best_k
    )
    print(f"Champion: Multinomial Logistic Regression with k={best_k}.")

else:
    champion = clone(default_model)
    print("Champion: Multinomial Logistic Regression with all features.")
    print(
        "Selected features did not demonstrate "
        "a consistent practical improvement."
    )

# Fit on the complete 80% development partition.
# The reserved 20% test set remains untouched.
champion.fit(X_train, y_train)

print("\nConfirmed: Champion Model successfully trained!")
print("Model classes:", champion.classes_)
print("Number of classes:", len(champion.classes_))
print("Reserved 20% test set remains untouched.")

