"""Rebuild League One tables game by game and attach official final outcomes.

Outputs (data/processed/):
  matches.csv      one row per match (all seasons, incl. the current one)
  team_games.csv   one row per team per match, with the team's game number and running totals
  snapshots.csv    one row per team-season at N = 5, 10, 15, 20 games: early metrics + final outcome
  final_tables.csv reconstructed final tables vs official (Wikipedia) tables, incl. deductions
"""
import pathlib, re
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
CHECKPOINTS = [5, 10, 15, 20]
CURRENT = "2627"
CURTAILED = "1920"  # 2019-20 stopped in March 2020; the EFL decided the table on points per game


def season_label(code):
    return f"20{code[:2]}-{code[2:]}"


def load_matches():
    frames = []
    for f in sorted(RAW.glob("E2_*.csv")):
        code = f.stem.split("_")[1]
        d = pd.read_csv(f, encoding="latin-1", on_bad_lines="skip").dropna(subset=["HomeTeam", "FTHG"])
        d["Date"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed")
        keep = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HS", "AS", "HST", "AST"]
        d = d[keep].copy()
        d.insert(0, "season", season_label(code))
        d.insert(1, "code", code)
        frames.append(d)
    m = pd.concat(frames, ignore_index=True)
    for c in ["FTHG", "FTAG", "HS", "AS", "HST", "AST"]:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    return m.sort_values(["code", "Date"]).reset_index(drop=True)


def team_games(m):
    home = pd.DataFrame({"season": m.season, "code": m.code, "date": m.Date, "team": m.HomeTeam, "opp": m.AwayTeam,
                         "venue": "H", "gf": m.FTHG, "ga": m.FTAG, "sf": m.HS, "sa": m.AS, "stf": m.HST, "sta": m.AST})
    away = pd.DataFrame({"season": m.season, "code": m.code, "date": m.Date, "team": m.AwayTeam, "opp": m.HomeTeam,
                         "venue": "A", "gf": m.FTAG, "ga": m.FTHG, "sf": m.AS, "sa": m.HS, "stf": m.AST, "sta": m.HST})
    tg = pd.concat([home, away]).sort_values(["code", "team", "date"], kind="stable").reset_index(drop=True)
    tg["pts"] = np.select([tg.gf > tg.ga, tg.gf == tg.ga], [3, 1], 0)
    tg["game"] = tg.groupby(["code", "team"]).cumcount() + 1
    for c in ["pts", "gf", "ga", "sf", "sa", "stf", "sta"]:
        tg["cum_" + c] = tg.groupby(["code", "team"])[c].cumsum()
    return tg


def rank_table(df, pts="pts", gd="gd", gf="gf"):
    """League position: points, then goal difference, then goals scored (EFL tie-breakers)."""
    order = df.sort_values([pts, gd, gf], ascending=False)
    return pd.Series(np.arange(1, len(df) + 1), index=order.index)


def clean_name(s):
    s = re.sub(r"\[.*?\]", "", str(s))
    flags = re.findall(r"\(([A-Z, ]+)\)", s)
    flags = set("".join(flags).replace(" ", "").split(",")) if flags else set()
    return re.sub(r"\(.*?\)", "", s).strip(), flags


def to_num(x):
    return float(str(x).replace("\u2212", "-").split("[")[0])


def official_tables(recon):
    """Match each reconstructed final row to its official Wikipedia row.

    The Wikipedia page can hold several tables, so the one sharing the most exact (W, D, L, GF, GA) rows with
    the reconstructed table is used. Rows are matched exactly where possible, then the rest by the smallest
    total difference in W/D/L/GF/GA (this catches the odd single-score discrepancy between sources).
    """
    key = ["W", "D", "L", "GF", "GA"]
    rows = []
    for code, grp in recon.groupby("code"):
        f = RAW / f"wiki_final_{code}.csv"
        if not f.exists():
            continue
        allw = pd.read_csv(f)
        allw = allw[pd.to_numeric(allw["Pld"], errors="coerce") > 0].copy()
        for c in ["Pos", "Pld"] + key:
            allw[c] = allw[c].map(to_num).astype(int)
        g = grp.rename(columns={"won": "W", "drawn": "D", "lost": "L", "gf": "GF", "ga": "GA"}).reset_index(drop=True)
        best = max(allw.table_id.unique(),
                   key=lambda t: len(g.merge(allw[allw.table_id == t][key], on=key)))
        w = allw[allw.table_id == best].reset_index(drop=True)
        w["off_pts"] = w["Pts"].map(to_num)
        w[["wiki_team", "flags"]] = w["Team"].apply(lambda s: pd.Series(clean_name(s)))
        if len(w) != len(g):
            raise ValueError(f"Official table for {code} has {len(w)} teams, reconstructed has {len(g)}")
        dist = np.abs(g[key].to_numpy()[:, None, :] - w[key].to_numpy()[None, :, :]).sum(axis=2)
        match, used = {}, set()
        for i, j in sorted(np.ndindex(dist.shape), key=lambda ij: dist[ij]):  # greedy closest pairs
            if i not in match and j not in used:
                match[i] = j
                used.add(j)
        g["match_dist"] = [dist[i, match[i]] for i in range(len(g))]
        if g.match_dist.max() > 3:
            raise ValueError(f"Poor match between reconstructed and official table for {code}")
        wm = w.loc[[match[i] for i in range(len(g))], ["Pos", "off_pts", "wiki_team", "flags"]].reset_index(drop=True)
        rows.append(pd.concat([g, wm], axis=1))
    out = pd.concat(rows, ignore_index=True)
    out["deduction"] = out["pts"] - out["off_pts"]
    out["promoted"] = out["flags"].apply(lambda f: int("P" in f))
    out["relegated"] = out["flags"].apply(lambda f: int("R" in f))
    out["champions"] = out["flags"].apply(lambda f: int("C" in f))
    out["playoff_winner"] = out["flags"].apply(lambda f: int("O" in f))
    return out.rename(columns={"W": "won", "D": "drawn", "L": "lost", "GF": "gf", "GA": "ga", "Pos": "official_pos"})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = load_matches()
    m.to_csv(OUT / "matches.csv", index=False)
    tg = team_games(m)
    tg.to_csv(OUT / "team_games.csv", index=False)

    # reconstructed final tables (completed seasons)
    fin = tg[tg.code != CURRENT].groupby(["season", "code", "team"]).agg(
        played=("game", "max"), won=("pts", lambda p: (p == 3).sum()), drawn=("pts", lambda p: (p == 1).sum()),
        lost=("pts", lambda p: (p == 0).sum()), gf=("gf", "sum"), ga=("ga", "sum"), pts=("pts", "sum")).reset_index()
    fin["gd"] = fin.gf - fin.ga
    fin["ppg"] = fin.pts / fin.played
    fin["recon_pos"] = 0
    for code, idx in fin.groupby("code").groups.items():
        g = fin.loc[idx]
        fin.loc[idx, "recon_pos"] = rank_table(g, pts="ppg" if code == CURTAILED else "pts")
    fin = official_tables(fin)
    fin.to_csv(OUT / "final_tables.csv", index=False)

    # snapshots after N games
    snaps = []
    for n in CHECKPOINTS:
        s = tg[tg.game == n][["season", "code", "team", "cum_pts", "cum_gf", "cum_ga", "cum_sf", "cum_sa",
                              "cum_stf", "cum_sta"]].copy()
        s.columns = ["season", "code", "team", "pts", "gf", "ga", "sf", "sa", "stf", "sta"]
        s["gd"] = s.gf - s.ga
        s["pos"] = 0
        for code, idx in s.groupby("code").groups.items():
            s.loc[idx, "pos"] = rank_table(s.loc[idx])
        s["n"] = n
        s["ppg"] = s.pts / n
        s["gdpg"] = s.gd / n
        s["shot_share"] = s.sf / (s.sf + s.sa)
        s["sot_share"] = s.stf / (s.stf + s.sta)
        s["teams"] = s.groupby("code").team.transform("count")
        snaps.append(s)
    snaps = pd.concat(snaps, ignore_index=True)
    # complete cohorts only: every team in the division must have reached N games
    full = snaps.groupby(["code", "n"]).team.transform("count") == snaps.groupby("code").teams.transform("max")
    snaps = snaps[full | (snaps.code != CURRENT)]
    snaps = snaps.merge(fin[["code", "team", "played", "pts", "gd", "ppg", "official_pos", "recon_pos", "deduction",
                             "promoted", "relegated", "champions", "playoff_winner"]]
                        .rename(columns={"pts": "final_pts", "gd": "final_gd", "ppg": "final_ppg"}),
                        on=["code", "team"], how="left")
    snaps["rest_games"] = snaps.played - snaps.n
    snaps["rest_ppg"] = (snaps.final_pts - snaps.pts) / snaps.rest_games  # on-pitch points only
    snaps["top6"] = (snaps.official_pos <= 6).astype("Int64").where(snaps.official_pos.notna())
    snaps["bottom4"] = snaps.relegated.astype("Int64")
    snaps.to_csv(OUT / "snapshots.csv", index=False)

    hist = snaps[snaps.code != CURRENT]
    print("Matches:", len(m), "| completed seasons:", hist.code.nunique(), "| team-seasons:", len(fin))
    print("Reconstructed vs official position mismatches:", int((fin.recon_pos != fin.official_pos).sum()))
    print("Rows matched with a small data discrepancy:")
    print(fin[fin.match_dist > 0][["season", "team", "wiki_team", "match_dist"]].to_string(index=False))
    print("Points deductions found:")
    print(fin[fin.deduction != 0][["season", "team", "pts", "off_pts", "deduction", "recon_pos", "official_pos"]]
          .to_string(index=False))
    print("Current season snapshots available at N =", sorted(snaps[snaps.code == CURRENT].n.unique()))


if __name__ == "__main__":
    main()
