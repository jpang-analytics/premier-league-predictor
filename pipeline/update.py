"""Rebuild every 2026-27 matchup from the latest data and render the site.

Run from the repo root:  python pipeline/update.py
Reads data/*.csv, trains the frozen champion model (same 5,816 development
matches every time), recomputes Elo / last-5 form / previous-season stats as of
the latest match, and writes _site/index.html from the index.html template.
"""
import os, sys, io, json, contextlib, datetime as dt
import numpy as np, pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.join(ROOT,"data"))
_buf=io.StringIO()
with contextlib.redirect_stdout(_buf):
    exec(open(os.path.join(ROOT,"pipeline","nb_pipeline.py"),encoding="utf-8").read())
assert len(X_train)==5816, f"training set changed: {len(X_train)}"

H = historical_df.copy()
H["Date"] = pd.to_datetime(H["Date"], errors="coerce")
H = H.sort_values(["Date","League","HomeTeam","AwayTeam"], kind="stable").reset_index(drop=True)
H["HomePoints"]=H["FTR"].map({"H":3,"D":1,"A":0}); H["AwayPoints"]=H["FTR"].map({"H":0,"D":1,"A":3})

def elo_state(cutoff):
    r={}
    for _,row in H[H["Date"]<cutoff].iterrows():
        init=1500.0 if row["League"]=="Premier League" else 1350.0
        rh=r.get(row["HomeTeam"],init); ra=r.get(row["AwayTeam"],init)
        e=1/(1+10**((ra-(rh+100))/400)); s={"H":1.0,"D":0.5,"A":0.0}[row["FTR"]]
        ch=20*(s-e); r[row["HomeTeam"]]=rh+ch; r[row["AwayTeam"]]=ra-ch
    return r

hh=pd.DataFrame({"Date":H["Date"],"ID":H.index,"Team":H["HomeTeam"],"Points":H["HomePoints"],"GoalsScored":H["FTHG"],"GoalsConceded":H["FTAG"],"Shots":H["HS"],"ShotsAllowed":H["AS"],"ShotsOnTarget":H["HST"],"ShotsOnTargetAllowed":H["AST"]})
aa=pd.DataFrame({"Date":H["Date"],"ID":H.index,"Team":H["AwayTeam"],"Points":H["AwayPoints"],"GoalsScored":H["FTAG"],"GoalsConceded":H["FTHG"],"Shots":H["AS"],"ShotsAllowed":H["HS"],"ShotsOnTarget":H["AST"],"ShotsOnTargetAllowed":H["HST"]})
TH=pd.concat([hh,aa],ignore_index=True).sort_values(["Team","Date","ID"],kind="stable")
cols=["Points","GoalsScored","GoalsConceded","Shots","ShotsAllowed","ShotsOnTarget","ShotsOnTargetAllowed"]
names={"Points":"Last5_PPG"}; 
def form_state(cutoff, team):
    t=TH[(TH["Team"]==team)&(TH["Date"]<cutoff)].tail(5)
    if len(t)<5: return None
    return {names.get(c,"Last5_"+c): t[c].mean() for c in cols}

# previous-season stats (same as cell 42), keyed by destination season
hs=H.groupby(["Season","League","HomeTeam"]).agg(Games=("FTR","size"),Points=("HomePoints","sum"),GF=("FTHG","sum"),GA=("FTAG","sum")).reset_index().rename(columns={"HomeTeam":"Team"})
as_=H.groupby(["Season","League","AwayTeam"]).agg(Games=("FTR","size"),Points=("AwayPoints","sum"),GF=("FTAG","sum"),GA=("FTHG","sum")).reset_index().rename(columns={"AwayTeam":"Team"})
ss=pd.concat([hs,as_]).groupby(["Season","League","Team"],as_index=False)[["Games","Points","GF","GA"]].sum()
ss["PPG"]=ss.Points/ss.Games; ss["GF_pg"]=ss.GF/ss.Games; ss["GA_pg"]=ss.GA/ss.Games; ss["Champ"]=(ss.League=="Championship").astype(int)
allS=sorted(set(H["Season"].unique())|set(df["Season"].unique())); smap={allS[i]:allS[i+1] for i in range(len(allS)-1)}
ss["Dest"]=ss["Season"].map(smap); ss=ss.dropna(subset=["Dest"])
def prev_state(dest, team):
    t=ss[(ss.Dest==dest)&(ss.Team==team)]
    if len(t)!=1: return None
    t=t.iloc[0]; return {"PPG":t.PPG,"GF":t.GF_pg,"GA":t.GA_pg,"Champ":int(t.Champ)}

def build_row(home, away, season, cutoff, elo):
    fh, fa = form_state(cutoff, home), form_state(cutoff, away)
    ph, pa = prev_state(season, home), prev_state(season, away)
    if None in (fh,fa,ph,pa): return None
    row={"HomeTeam":home,"AwayTeam":away}
    for k,v in fh.items(): row["Home_"+k]=v
    for k,v in fa.items(): row["Away_"+k]=v
    row["Form_Difference"]=row["Home_Last5_PPG"]-row["Away_Last5_PPG"]
    for side,p in (("Home",ph),("Away",pa)):
        row[f"{side}_PrevSeason_PPG"]=p["PPG"]; row[f"{side}_PrevSeason_GF"]=p["GF"]; row[f"{side}_PrevSeason_GA"]=p["GA"]; row[f"{side}_PrevSeason_Championship"]=p["Champ"]
    row["PrevSeason_PPG_Diff"]=row["Home_PrevSeason_PPG"]-row["Away_PrevSeason_PPG"]
    row["PrevSeason_GF_Diff"]=row["Home_PrevSeason_GF"]-row["Away_PrevSeason_GF"]
    row["PrevSeason_GA_Diff"]=row["Home_PrevSeason_GA"]-row["Away_PrevSeason_GA"]
    i1=1500.0; row["Home_Elo"]=elo.get(home,1350.0); row["Away_Elo"]=elo.get(away,1350.0); row["Elo_Difference"]=row["Home_Elo"]-row["Away_Elo"]
    return row

# ---- VALIDATION: rebuild features for real matches on three dates and compare with the notebook ----
D=df.copy(); D["Date"]=pd.to_datetime(D["Date"])
maxdiff=0; nchk=0; probdiff=0
for dstr in sorted({"2015-12-26","2022-10-23",str(D["Date"].max().date())}):
    d=pd.Timestamp(dstr); elo=elo_state(d)
    for _,m in D[D["Date"]==d].iterrows():
        r=build_row(m.HomeTeam,m.AwayTeam,m.Season,d,elo)
        for f in all_features:
            if f in ("HomeTeam","AwayTeam"): continue
            maxdiff=max(maxdiff,abs(float(r[f])-float(m[f])))
        p1=champion.predict_proba(pd.DataFrame([r])[all_features])[0]; p2=champion.predict_proba(pd.DataFrame([m])[all_features])[0]
        probdiff=max(probdiff,np.abs(p1-p2).max()); nchk+=1
print(f"VALIDATION: {nchk} real matches rebuilt; max feature difference {maxdiff:.2e}; max probability difference {probdiff:.2e}")
assert maxdiff<1e-9 and probdiff<1e-9, "feature rebuild does not match the notebook"

# ---- PREDICTIONS for every 2026-27 matchup, as of the day after the latest match ----
last=D["Date"].max(); cutoff=last+pd.Timedelta(days=1)
cur=D[D["Season"]=="26-27"]; teams=sorted(set(cur.HomeTeam)|set(cur.AwayTeam))
print("latest match:",last.date(),"| clubs:",len(teams),teams)
elo=elo_state(cutoff)
rows=[]; meta=[]
for h in teams:
    for a in teams:
        if h==a: continue
        r=build_row(h,a,"26-27",cutoff,elo); assert r is not None,(h,a); rows.append(r)
X=pd.DataFrame(rows)[all_features]
P=champion.predict_proba(X); cls=list(champion.classes_)
out={"asOf":str(last.date()),"teams":teams,"classes":cls,"matchups":[]}
for r,p in zip(rows,P):
    pd_={c:round(float(v),6) for c,v in zip(cls,p)}
    out["matchups"].append({"h":r["HomeTeam"],"a":r["AwayTeam"],"pH":pd_["H"],"pD":pd_["D"],"pA":pd_["A"],
      "eloH":round(r["Home_Elo"],3),"eloA":round(r["Away_Elo"],3),"eloGap":round(r["Elo_Difference"],3),
      "f5H":round(r["Home_Last5_PPG"],4),"f5A":round(r["Away_Last5_PPG"],4),
      "ppgH":round(r["Home_PrevSeason_PPG"],4),"ppgA":round(r["Away_PrevSeason_PPG"],4),
      "gfH":round(r["Home_PrevSeason_GF"],4),"gfA":round(r["Away_PrevSeason_GF"],4),
      "gaH":round(r["Home_PrevSeason_GA"],4),"gaA":round(r["Away_PrevSeason_GA"],4),
      "chH":r["Home_PrevSeason_Championship"],"chA":r["Away_PrevSeason_Championship"]})

picks=pd.Series([cls[i] for i in P.argmax(1)]).value_counts().to_dict()
print("matchups:",len(out["matchups"]),"picks:",picks,"prob sums ok:",np.allclose(P.sum(1),1))
print("model:",champion)

# ---- model fingerprint: the trained model must never change ----
fp_path=os.path.join(ROOT,"pipeline","model_fingerprint.json")
ref=df_model.iloc[:200][all_features]
fp=[round(float(v),8) for v in champion.predict_proba(ref).ravel()[:60]]
if os.path.exists(fp_path):
    old=json.load(open(fp_path))
    assert np.allclose(old,fp,atol=1e-7), "Model changed! Refusing to publish."
else:
    json.dump(fp,open(fp_path,"w"))
assert picks.get("D",0)>=0 and len(out["matchups"])==len(teams)*(len(teams)-1)

# ---- update stamps ----
stamp_path=os.path.join(ROOT,"data","last_update.json")
now=dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
stamp=json.load(open(stamp_path)) if os.path.exists(stamp_path) else {}
if stamp.get("latestMatch")!=out["asOf"]:
    stamp={"latestMatch":out["asOf"],"dataUpdatedAt":now.isoformat()}
    json.dump(stamp,open(stamp_path,"w"),indent=1)
out["dataUpdatedAt"]=stamp["dataUpdatedAt"]
out["checkedAt"]=now.isoformat()
out["matchesInSeason"]=int((D["Season"]=="26-27").sum())
# ---- SEASON FORECAST: simulate the rest of 2026-27 many times ----
# Played matches come from the season file; every ordered pair not yet played is a remaining
# fixture (each club hosts each other club once). Each remaining match is drawn from the model's
# current Home/Draw/Away probabilities. Ties on points are broken by current goal difference,
# then at random.
N_SIMS=20000
played=cur[["HomeTeam","AwayTeam","FTHG","FTAG","FTR"]].copy()
tab={t:{"P":0,"W":0,"D":0,"L":0,"GF":0,"GA":0,"Pts":0} for t in teams}
for _,g in played.iterrows():
    h,a=g.HomeTeam,g.AwayTeam; hg,ag=int(g.FTHG),int(g.FTAG)
    for t,f,ag_ in ((h,hg,ag),(a,ag,hg)):
        tab[t]["P"]+=1; tab[t]["GF"]+=f; tab[t]["GA"]+=ag_
    if g.FTR=="H": tab[h]["W"]+=1; tab[a]["L"]+=1; tab[h]["Pts"]+=3
    elif g.FTR=="A": tab[a]["W"]+=1; tab[h]["L"]+=1; tab[a]["Pts"]+=3
    else: tab[h]["D"]+=1; tab[a]["D"]+=1; tab[h]["Pts"]+=1; tab[a]["Pts"]+=1
done=set(zip(played.HomeTeam,played.AwayTeam))
prob={(m["h"],m["a"]):(m["pH"],m["pD"],m["pA"]) for m in out["matchups"]}
rem=[(h,a) for h in teams for a in teams if h!=a and (h,a) not in done]
ti={t:i for i,t in enumerate(teams)}; T=len(teams)
seed=int(last.strftime("%Y%m%d"))+len(played)          # same data -> same forecast
rng=np.random.default_rng(seed)
pts=np.tile(np.array([tab[t]["Pts"] for t in teams],float),(N_SIMS,1))
if rem:
    P_=np.array([prob[f] for f in rem]); cum=P_.cumsum(1)
    u=rng.random((N_SIMS,len(rem)))
    res=(u[:,:,None]>cum[None,:,:2]).sum(2)              # 0=H,1=D,2=A
    hi=np.array([ti[h] for h,a in rem]); ai=np.array([ti[a] for h,a in rem])
    hp=np.choose(res,[3,1,0]).astype(float); ap=np.choose(res,[0,1,3]).astype(float)
    for k in range(len(rem)):
        pts[:,hi[k]]+=hp[:,k]; pts[:,ai[k]]+=ap[:,k]
gd=np.array([tab[t]["GF"]-tab[t]["GA"] for t in teams],float)
key=pts*1e6+gd[None,:]*1e2+rng.random((N_SIMS,T))     # points, then goal difference, then random
order=np.argsort(-key,axis=1); pos=np.empty_like(order); rows_=np.arange(N_SIMS)[:,None]
pos[rows_,order]=np.arange(T)[None,:]+1
fc=[]
for t in teams:
    i=ti[t]; p=pos[:,i]
    fc.append({"team":t,"P":tab[t]["P"],"W":tab[t]["W"],"D":tab[t]["D"],"L":tab[t]["L"],
      "GD":int(gd[i]),"Pts":tab[t]["Pts"],"xPts":round(float(pts[:,i].mean()),1),
      "title":round(float((p==1).mean())*100,1),"top4":round(float((p<=4).mean())*100,1),
      "releg":round(float((p>=T-2).mean())*100,1),"avgPos":round(float(p.mean()),2)})
fc.sort(key=lambda r:(-r["xPts"],r["avgPos"]))
out["forecast"]={"sims":N_SIMS,"played":len(played),"remaining":len(rem),"table":fc}
print("FORECAST:",len(played),"played,",len(rem),"remaining | top:",[(r["team"],r["xPts"],r["title"]) for r in fc[:3]])
assert abs(sum(r["title"] for r in fc)-100)<0.5

# ---- RESULTS CHECK: what the model said before each 2026-27 match vs what happened ----
# Every feature is built from matches before kickoff, and the model was trained only on matches
# before 29 Oct 2022, so these are genuine out-of-sample predictions.
R=cur.dropna(subset=all_features).sort_values(["Date","HomeTeam"]).copy()
PR=champion.predict_proba(R[all_features]); cls=list(champion.classes_)
odds=None
try:
    raw_=pd.read_csv("26-27.csv",encoding="utf-8-sig"); raw_["Date"]=pd.to_datetime(raw_["Date"],dayfirst=True)
    odds=raw_.set_index(["Date","HomeTeam","AwayTeam"])[["B365H","B365D","B365A"]]
except Exception as e:
    print("no odds for results check:",e)
res=[]; nb=0; nbc=0
for (_,g),p in zip(R.iterrows(),PR):
    pr={c:float(p[cls.index(c)]) for c in ("H","D","A")}
    pick=max(pr,key=pr.get)
    row={"d":g.Date.strftime("%Y-%m-%d"),"h":g.HomeTeam,"a":g.AwayTeam,"hg":int(g.FTHG),"ag":int(g.FTAG),"r":g.FTR,
         "pH":round(pr["H"],3),"pD":round(pr["D"],3),"pA":round(pr["A"],3),"pick":pick,"ok":int(pick==g.FTR)}
    if odds is not None:
        try:
            o=odds.loc[(g.Date,g.HomeTeam,g.AwayTeam)]
            if hasattr(o,"iloc") and getattr(o,"ndim",1)>1: o=o.iloc[0]
            if not o.isna().any():
                fav="HDA"[int(np.argmin([o.B365H,o.B365D,o.B365A]))]; row["bk"]=fav; nb+=1; nbc+=int(fav==g.FTR)
        except KeyError: pass
    res.append(row)
n=len(res); ok=sum(r["ok"] for r in res); home=sum(r["r"]=="H" for r in res)
out["results"]={"n":n,"correct":ok,"homeWins":home,"bkN":nb,"bkCorrect":nbc,"matches":res[::-1]}
print(f"RESULTS: {ok}/{n} correct ({ok/max(n,1)*100:.1f}%), always-home {home/max(n,1)*100:.1f}%, Bet365 fav {nbc}/{nb}")


# ---- render ----
tpl=open(os.path.join(ROOT,"index.html"),encoding="utf-8").read()
assert tpl.count("/*__DATA__*/null")==1, "index.html is missing the data placeholder"
html=tpl.replace("/*__DATA__*/null",json.dumps(out,separators=(",",":")))
os.makedirs(os.path.join(ROOT,"_site"),exist_ok=True)
open(os.path.join(ROOT,"_site","index.html"),"w",encoding="utf-8").write(html)
open(os.path.join(ROOT,"_site",".nojekyll"),"w").close()
print("wrote _site/index.html | latest match",out["asOf"],"| data updated",out["dataUpdatedAt"],"| checked",out["checkedAt"])
