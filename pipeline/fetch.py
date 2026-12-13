"""Download the current Premier League season from Football-Data.co.uk.

Run from the repo root:  python pipeline/fetch.py
Replaces data/26-27.csv only if the new file is valid and has at least as many
completed matches as the old one. Prints CHANGED or UNCHANGED.
"""
import io, os, sys, urllib.request
import pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEASON_CODE="2627"                     # Football-Data folder for 2026-27
LOCAL=os.path.join(ROOT,"data","26-27.csv")
URL=os.environ.get("FETCH_URL") or f"https://www.football-data.co.uk/mmz4281/{SEASON_CODE}/E0.csv"
NEED=["Date","HomeTeam","AwayTeam","FTHG","FTAG","FTR","HS","AS","HST","AST"]

req=urllib.request.Request(URL,headers={"User-Agent":"Mozilla/5.0 (match-predictor updater)"})
try:
    raw=urllib.request.urlopen(req,timeout=60).read()
except Exception as e:
    print(f"WARNING: could not download {URL} ({e}); keeping the old data"); sys.exit(0)
new=pd.read_csv(io.BytesIO(raw),encoding="utf-8-sig")
new=new.dropna(how="all")
missing=[c for c in NEED if c not in new.columns]
if missing: print(f"WARNING: downloaded file is missing columns {missing}; keeping the old data"); sys.exit(0)
new=new.dropna(subset=NEED)            # completed matches with full stats only
new=new[new["FTR"].isin(["H","D","A"])]
old=pd.read_csv(LOCAL,encoding="utf-8-sig")
if len(new)<len(old):
    print(f"WARNING: downloaded file has fewer matches ({len(new)}) than the saved one ({len(old)}); keeping the old data"); sys.exit(0)
if len(new)==len(old) and new[NEED].astype(str).equals(old[NEED].astype(str)):
    print("UNCHANGED", len(new)); sys.exit(0)
new.to_csv(LOCAL,index=False)
print("CHANGED", len(old), "->", len(new))
