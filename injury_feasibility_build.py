import io,urllib.request,json,os
import pandas as pd, numpy as np, pyreadr
BASE="https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
CACHE="/tmp/injfeas/cache"; os.makedirs(CACHE,exist_ok=True)
def fetch_rds(path):
    f=os.path.join(CACHE,path.replace("/","_"))
    if not os.path.exists(f):
        open(f,"wb").write(urllib.request.urlopen(BASE+path).read())
    return list(pyreadr.read_r(f).values())[0]
def travel(start):
    f=f"{CACHE}/travel{start}.json"
    if not os.path.exists(f):
        urllib.request.urlretrieve(f"https://airball-api.onrender.com/nba_travel?start_season={start}&end_season={start}",f)
    return pd.DataFrame(json.load(open(f)))

frames=[]; inj_frames=[]
for end in range(2019,2027):
    start=end-1
    box=fetch_rds(f"nba_stats_player_boxscores/player_boxscores_{end}.rds")
    box=box[box.season_type_id.astype(str).isin(["2","4"])].copy()  # RS + playoffs if coded
    box["mins"]=box["minutes"].astype(str).str.split(":").apply(lambda p:int(p[0])+int(p[1])/60 if len(p)==2 and p[0].isdigit() else 0)
    # team score + opponent per game
    ts=box.groupby(["game_id","team_tricode"])["points"].sum().rename("score_for").reset_index()
    opp=ts.rename(columns={"team_tricode":"opp","score_for":"score_against"})
    ts=ts.merge(opp,on="game_id"); ts=ts[ts.team_tricode!=ts.opp]
    tr=travel(start)
    tr=tr[["Date","team_tricode","opponent_tricode","score_for","score_against","Rest","Distance_km","Shift (hrs)","venue_elevation_m","is_back_to_back","cumulative_travel_km_7d","cumulative_travel_km_14d","games_in_prev_7d_incl","games_in_prev_14d_incl"]]
    m=ts.merge(tr,left_on=["team_tricode","opp","score_for","score_against"],right_on=["team_tricode","opponent_tricode","score_for","score_against"],how="left")
    # keep unique game-team matches only
    dup=m.duplicated(["game_id","team_tricode"],keep=False)
    print(end,"box games",box.game_id.nunique(),"matched",m.Date.notna().mean(),"dup",dup.mean())
    m=m[~dup & m.Date.notna()]
    pg=box.merge(m[["game_id","team_tricode","Date","Rest","Distance_km","Shift (hrs)","venue_elevation_m","is_back_to_back","cumulative_travel_km_7d","cumulative_travel_km_14d","games_in_prev_7d_incl","games_in_prev_14d_incl"]],on=["game_id","team_tricode"],how="inner")
    pg["season_start"]=start
    frames.append(pg[["person_id","team_tricode","Date","mins","season_start","Rest","Distance_km","Shift (hrs)","venue_elevation_m","is_back_to_back","cumulative_travel_km_7d","cumulative_travel_km_14d","games_in_prev_7d_incl","games_in_prev_14d_incl"]])
    rep=fetch_rds(f"nba_stats_injury_report/injury_report_{end}.rds")
    rep=rep[(rep["category"]=="Injury/Illness")|rep["reason"].astype(str).str.startswith("Injury/Illness")].copy()
    rep["game_date"]=pd.to_datetime(rep["game_date"]).dt.date
    rep["report_datetime"]=pd.to_datetime(rep["report_datetime"])
    rep=rep.sort_values("report_datetime").drop_duplicates(["game_date","team","person_id"],keep="last")
    inj_frames.append(rep[["game_date","person_id","current_status","reason"]])
pg=pd.concat(frames); pg["Date"]=pd.to_datetime(pg["Date"]); pg["person_id"]=pg.person_id.astype(str)
pg=pg[pg.mins>0].sort_values(["person_id","Date"])
inj=pd.concat(inj_frames); inj["person_id"]=inj.person_id.astype(str); inj["game_date"]=pd.to_datetime(inj["game_date"])
pg.to_pickle("/tmp/injfeas/pg.pkl"); inj.to_pickle("/tmp/injfeas/inj.pkl")
print(pg.shape,pg.Date.min(),pg.Date.max(),inj.shape,inj.current_status.value_counts().to_dict())
