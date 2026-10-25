"""How much does the League One table after N games tell you?

Reads data/processed/ (built by clean.py) and writes charts/*.png and data/processed/results/*.
All numbers quoted in the README come from data/processed/results/summary.json.
"""
import json, pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC, CHARTS = ROOT / "data" / "processed", ROOT / "charts"
RES = PROC / "results"
CURRENT = 2627
ORIENT = "Leyton Orient"
SEASON_GAMES = 46
PREDICTORS = {"pos": "League position", "ppg": "Points per game", "gdpg": "Goal difference per game",
              "shot_share": "Shot share", "sot_share": "Shots-on-target share"}
COMBO = ["ppg", "gdpg", "sot_share"]
ORANGE, GREY, RED = "#d62828", "#8d99ae", "#c1121f"
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def ols_fit(X, y):
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return beta


def ols_pred(beta, X):
    return np.column_stack([np.ones(len(X)), X]) @ beta


def loso_linear(df, cols, target="rest_ppg"):
    """Leave-one-season-out predictions: fit on every other season, predict the held-out one."""
    pred = pd.Series(index=df.index, dtype=float)
    for code in df.code.unique():
        tr, te = df[df.code != code], df[df.code == code]
        pred[te.index] = ols_pred(ols_fit(tr[cols].to_numpy(), tr[target].to_numpy()), te[cols].to_numpy())
    return pred


def loso_logit(df, cols, target):
    pred = pd.Series(index=df.index, dtype=float)
    for code in df.code.unique():
        tr, te = df[df.code != code], df[df.code == code]
        m = LogisticRegression(C=1e6, max_iter=2000).fit(tr[cols], tr[target])
        pred[te.index] = m.predict_proba(te[cols])[:, 1]
    return pred


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    CHARTS.mkdir(exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    snaps = pd.read_csv(PROC / "snapshots.csv")
    tg = pd.read_csv(PROC / "team_games.csv", parse_dates=["date"])
    fin = pd.read_csv(PROC / "final_tables.csv")
    hist = snaps[snaps.code != CURRENT].copy()
    S = {"seasons": int(hist.code.nunique()), "team_seasons": int(fin.shape[0]),
         "matches": int(pd.read_csv(PROC / "matches.csv").query("code != @CURRENT").shape[0]),
         "deductions": int((fin.deduction != 0).sum())}

    # 1. position after N vs official final position --------------------------------------------
    rows = []
    for n, g in hist.groupby("n"):
        err = (g.pos - g.official_pos).abs()
        rows.append({"n": n, "spearman_pos": spearmanr(g.pos, g.official_pos)[0], "mae_places": err.mean(),
                     "within_3_places": (err <= 3).mean(), "moved_10_plus": (err >= 10).mean()})
    pos_tbl = pd.DataFrame(rows)
    pos_tbl.to_csv(RES / "position_accuracy.csv", index=False)
    S["position_accuracy"] = pos_tbl.round(3).to_dict("records")

    fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (n, g) in zip(axes, hist.groupby("n")):
        ax.scatter(g.pos + rng.uniform(-.3, .3, len(g)), g.official_pos + rng.uniform(-.3, .3, len(g)),
                   s=8, alpha=.35, color=GREY)
        mean = g.groupby("pos").official_pos.mean()
        ax.plot(mean.index, mean.values, color=ORANGE, lw=2, label="average final position")
        ax.plot([1, 24], [1, 24], ls="--", color="black", lw=.8, label="no change")
        r = pos_tbl.set_index("n").loc[n]
        ax.set_title(f"After {n} games\nSpearman {r.spearman_pos:.2f}, avg move {r.mae_places:.1f} places", fontsize=9)
        ax.set_xlabel(f"Position after {n} games")
        ax.invert_yaxis()
    axes[0].set_ylabel("Official final position")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"League One {hist.season.min()} to {hist.season.max()}: early position vs final position "
                 f"({S['team_seasons']} team-seasons)", y=1.03)
    fig.savefig(CHARTS / "01_position_after_n_vs_final.png", bbox_inches="tight")
    plt.close(fig)

    # 2. which early metric best predicts the REST of the season? (out of sample) --------------
    rows, preds = [], {}
    for n, g in hist.groupby("n"):
        for key, cols in list({k: [k] for k in PREDICTORS}.items()) + [("combined", COMBO)]:
            p = loso_linear(g, cols)
            preds[(n, key)] = p
            # projected final points = on-pitch points so far + predicted rest PPG x games left
            proj = g.pts + p * g.rest_games
            rank = proj.groupby(g.code).rank(ascending=False)
            rows.append({"n": n, "predictor": key, "r2_rest_ppg": r2(g.rest_ppg, p),
                         "mae_rest_ppg": (g.rest_ppg - p).abs().mean(),
                         "spearman_final_pos": spearmanr(rank, g.official_pos)[0],
                         "mae_final_pos": (rank - g.official_pos).abs().mean()})
    pred_tbl = pd.DataFrame(rows)
    pred_tbl.to_csv(RES / "predictor_comparison.csv", index=False)
    S["predictor_comparison"] = pred_tbl.round(3).to_dict("records")

    # is goal difference really better than points? season-level bootstrap of the MSE difference
    boot_rows = []
    for n, g in hist.groupby("n"):
        se = {k: (g.rest_ppg - preds[(n, k)]) ** 2 for k in ["ppg", "gdpg", "sot_share", "combined"]}
        by = pd.DataFrame({k: v.groupby(g.code).sum() for k, v in se.items()})
        codes = by.index.to_numpy()
        for a, b in [("gdpg", "ppg"), ("sot_share", "ppg"), ("combined", "ppg")]:
            diffs = []
            for _ in range(2000):
                c = rng.choice(codes, len(codes))
                diffs.append((by.loc[c, b].sum() - by.loc[c, a].sum()) / by.loc[c, b].sum())
            seasons_better = float((by[a] < by[b]).mean())
            boot_rows.append({"n": n, "better": a, "than": b, "mse_reduction_pct": 100 * (by[b].sum() - by[a].sum()) / by[b].sum(),
                              "ci_low": 100 * np.percentile(diffs, 2.5), "ci_high": 100 * np.percentile(diffs, 97.5),
                              "share_of_seasons_better": seasons_better})
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(RES / "predictor_bootstrap.csv", index=False)
    S["bootstrap"] = boot.round(3).to_dict("records")
    # sensitivity: drop the curtailed 2019-20 season
    sens = []
    for n, g in hist[hist.code != 1920].groupby("n"):
        for k in ["ppg", "gdpg", "combined"]:
            sens.append({"n": n, "predictor": k, "r2_rest_ppg": r2(g.rest_ppg, loso_linear(g, COMBO if k == "combined" else [k]))})
    S["sensitivity_ex_1920"] = pd.DataFrame(sens).round(3).to_dict("records")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    keys = list(PREDICTORS) + ["combined"]
    labels = list(PREDICTORS.values()) + ["Combined (PPG + GD + SoT share)"]
    w = .8 / len(keys)
    colors = ["#adb5bd", "#457b9d", ORANGE, "#a8dadc", "#2a9d8f", "#1d3557"]
    for i, (k, lab) in enumerate(zip(keys, labels)):
        v = pred_tbl[pred_tbl.predictor == k].set_index("n").r2_rest_ppg
        ax.bar(np.arange(4) + i * w, v.values, w, label=lab, color=colors[i])
    ax.set_xticks(np.arange(4) + w * (len(keys) - 1) / 2, [f"After {n} games" for n in [5, 10, 15, 20]])
    ax.set_ylabel("Out-of-sample R² for\nrest-of-season points per game")
    ax.set_title("Which early metric predicts the rest of the season best? (leave-one-season-out)")
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(CHARTS / "02_predictor_r2.png", bbox_inches="tight")
    plt.close(fig)

    # 3. regression to the mean --------------------------------------------------------------
    rows = []
    for n, g in hist.groupby("n"):
        b = ols_fit(g[["ppg"]].to_numpy(), g.rest_ppg.to_numpy())
        bg = ols_fit(g[["gdpg"]].to_numpy(), g.rest_ppg.to_numpy())
        top = g[g.pos <= 2]
        bot = g[g.pos >= g.teams - 3]
        rows.append({"n": n, "slope_ppg": b[1], "regression_to_mean_pct": (1 - b[1]) * 100,
                     "slope_gdpg": bg[1], "top2_early_ppg": top.ppg.mean(), "top2_rest_ppg": top.rest_ppg.mean(),
                     "bottom4_early_ppg": bot.ppg.mean(), "bottom4_rest_ppg": bot.rest_ppg.mean(),
                     "league_mean_ppg": g.rest_ppg.mean()})
    rtm = pd.DataFrame(rows)
    rtm.to_csv(RES / "regression_to_mean.csv", index=False)
    S["regression_to_mean"] = rtm.round(3).to_dict("records")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axes[0]
    for n, c in zip([5, 10, 15, 20], ["#a8dadc", "#457b9d", "#1d3557", ORANGE]):
        g = hist[hist.n == n]
        bins = pd.cut(g.ppg, np.arange(0, 3.01, .25))
        m = g.groupby(bins, observed=True).agg(x=("ppg", "mean"), y=("rest_ppg", "mean"), k=("ppg", "size"))
        m = m[m.k >= 10]
        ax.plot(m.x, m.y, marker="o", color=c, label=f"After {n} games (slope {rtm.set_index('n').slope_ppg[n]:.2f})")
    ax.plot([0, 3], [0, 3], ls="--", color="black", lw=.8, label="form continues exactly")
    ax.axhline(hist.rest_ppg.mean(), color=GREY, lw=.8, ls=":")
    ax.set_xlabel("Points per game so far")
    ax.set_ylabel("Points per game in the rest of the season")
    ax.set_title("Early points per game regress towards the mean")
    ax.legend(fontsize=8)
    ax = axes[1]
    x = np.arange(4)
    ax.bar(x - .2, rtm.top2_early_ppg, .4, color="#457b9d", label="Top 2 after N: PPG so far")
    ax.bar(x + .2, rtm.top2_rest_ppg, .4, color="#a8dadc", label="Top 2 after N: PPG afterwards")
    ax.bar(x - .2, -rtm.bottom4_early_ppg, .4, color=RED, label="Bottom 4 after N: PPG so far (shown below 0)")
    ax.bar(x + .2, -rtm.bottom4_rest_ppg, .4, color="#f4a261", label="Bottom 4 after N: PPG afterwards")
    ax.axhline(0, color="black", lw=.6)
    ax.set_xticks(x, [f"N = {n}" for n in [5, 10, 15, 20]])
    ax.set_ylabel("Points per game (bottom 4 drawn as negative)")
    ax.set_title("Leaders slow down, strugglers pick up")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.savefig(CHARTS / "03_regression_to_mean.png", bbox_inches="tight")
    plt.close(fig)

    # 4. promotion / relegation rates by position after N ---------------------------------------
    bands = [(1, 2, "1st-2nd"), (3, 6, "3rd-6th"), (7, 12, "7th-12th"), (13, 18, "13th-18th"),
             (19, 20, "19th-20th"), (21, 24, "21st-24th")]
    rows = []
    for n, g in hist.groupby("n"):
        for lo, hi, lab in bands:
            b = g[(g.pos >= lo) & (g.pos <= hi)]
            rows.append({"n": n, "band": lab, "teams": len(b), "promoted": b.promoted.mean(), "top6": b.top6.mean(),
                         "relegated": b.relegated.mean()})
    band_tbl = pd.DataFrame(rows)
    band_tbl.to_csv(RES / "outcomes_by_position_band.csv", index=False)
    S["outcomes_by_band"] = band_tbl.round(3).to_dict("records")
    exact = hist.groupby(["n", "pos"]).agg(promoted=("promoted", "mean"), relegated=("relegated", "mean"),
                                           top6=("top6", "mean"), teams=("team", "size")).reset_index()
    exact.to_csv(RES / "outcomes_by_exact_position.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    for ax, col, title, cmap in [(axes[0], "promoted", "Promoted (automatic or play-offs)", "Blues"),
                                 (axes[1], "relegated", "Relegated", "Reds")]:
        piv = exact[exact.pos <= 24].pivot(index="n", columns="pos", values=col)
        im = ax.imshow(piv.values * 100, cmap=cmap, aspect="auto", vmin=0, vmax=100)
        ax.set_xticks(range(piv.shape[1]), piv.columns.astype(int), fontsize=8)
        ax.set_yticks(range(4), [f"After {n}" for n in piv.index])
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j] * 100
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 55 else "black")
        ax.set_xlabel("League position after N games")
        ax.set_title(f"% of teams eventually {title.lower()}")
    fig.suptitle(f"League One {hist.season.min()} to {hist.season.max()}: what happened next, by early position", y=1.02)
    fig.savefig(CHARTS / "04_outcome_by_position.png", bbox_inches="tight")
    plt.close(fig)

    # 5. promotion and relegation classifiers per predictor ------------------------------------
    rows = []
    for n, g in hist.groupby("n"):
        for key, cols in list({k: [k] for k in PREDICTORS}.items()) + [("combined", COMBO)]:
            for target in ["promoted", "relegated"]:
                p = loso_logit(g, cols, target)
                rows.append({"n": n, "predictor": key, "target": target, "auc": roc_auc_score(g[target], p),
                             "brier": brier_score_loss(g[target], p)})
    auc_tbl = pd.DataFrame(rows)
    auc_tbl.to_csv(RES / "promotion_relegation_models.csv", index=False)
    S["classifiers"] = auc_tbl.round(4).to_dict("records")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for ax, target in zip(axes, ["promoted", "relegated"]):
        for k, lab, c in zip(keys, labels, colors):
            v = auc_tbl[(auc_tbl.predictor == k) & (auc_tbl.target == target)].set_index("n").auc
            ax.plot(v.index, v.values, marker="o", label=lab, color=c, lw=2.5 if k == "combined" else 1.5)
        ax.set_xticks([5, 10, 15, 20])
        ax.set_xlabel("Games played")
        ax.set_title(f"Predicting who gets {target} (out-of-sample ROC AUC)")
    axes[0].set_ylabel("ROC AUC (1 = perfect, 0.5 = coin flip)")
    axes[1].legend(fontsize=8)
    fig.savefig(CHARTS / "05_promotion_relegation_auc.png", bbox_inches="tight")
    plt.close(fig)

    # 6. Leyton Orient: every League One season in the data -------------------------------------
    # game-by-game table position (each team's table after its own k-th game)
    rng = np.random.default_rng(1)
    tg = tg.sort_values(["code", "team", "game"])
    tg["cum_gd"] = tg.cum_gf - tg.cum_ga
    tg["pos_k"] = (tg.sort_values(["cum_pts", "cum_gd", "cum_gf"], ascending=False)
                   .groupby(["code", "game"]).cumcount() + 1)
    orient = tg[tg.team == ORIENT]
    o_codes = sorted(orient.code.unique())
    combo_models = {n: ols_fit(g[COMBO].to_numpy(), g.rest_ppg.to_numpy()) for n, g in hist.groupby("n")}
    o_rows = []
    for code in o_codes:
        if code == CURRENT:
            continue
        f = fin[(fin.code == code) & (fin.team == ORIENT)].iloc[0]
        row = {"season": f.season, "final_pos": int(f.official_pos), "final_pts": f.off_pts}
        for n in [5, 10, 15, 20]:
            s = hist[(hist.code == code) & (hist.team == ORIENT) & (hist.n == n)].iloc[0]
            g = hist[(hist.n == n) & (hist.code != code)]  # model fitted without this season
            p = ols_pred(ols_fit(g[COMBO].to_numpy(), g.rest_ppg.to_numpy()), s[COMBO].to_numpy()[None, :].astype(float))[0]
            row[f"pos_{n}"] = int(s.pos)
            row[f"proj_pts_{n}"] = round(s.pts + p * s.rest_games, 1)
        o_rows.append(row)
    o_tbl = pd.DataFrame(o_rows)
    o_tbl.to_csv(RES / "orient_seasons.csv", index=False)
    S["orient_seasons"] = o_tbl.to_dict("records")
    S["orient_mean_abs_move_after_10"] = float((o_tbl.pos_10 - o_tbl.final_pos).abs().mean())
    S["orient_mae_proj_pts_10"] = float((o_tbl.proj_pts_10 - o_tbl.final_pts).abs().mean())

    fig, ax = plt.subplots(figsize=(11, 5))
    hist_codes = [c for c in o_codes if c != CURRENT]
    cmap = plt.get_cmap("viridis", len(hist_codes))
    for i, code in enumerate(hist_codes):
        d = orient[orient.code == code]
        lab = f"{d.season.iloc[0]} (finished {int(fin[(fin.code == code) & (fin.team == ORIENT)].official_pos.iloc[0])})"
        ax.plot(d.game, d.pos_k, color=cmap(i), lw=1.2, alpha=.85, label=lab)
    cur = orient[orient.code == CURRENT].copy()
    if len(cur):
        # the current table is uneven (games in hand), so use the real table on each Orient match date
        c_all = tg[tg.code == CURRENT]
        def pos_on(d):
            t = c_all[c_all.date <= d].groupby("team").agg(p=("pts", "sum"), gf=("gf", "sum"), ga=("ga", "sum"))
            t["gd"] = t.gf - t.ga
            return int(t.sort_values(["p", "gd", "gf"], ascending=False).index.get_loc(ORIENT)) + 1
        cur["pos_k"] = cur.date.map(pos_on)
        ax.plot(cur.game, cur.pos_k, color=ORANGE, lw=3, label=f"{cur.season.iloc[0]} (in progress)")
    for n in [5, 10, 15, 20]:
        ax.axvline(n, color=GREY, lw=.6, ls=":")
    ax.axhspan(0.5, 6.5, color="#a8dadc", alpha=.2)
    ax.axhspan(20.5, 24.5, color="#f4a261", alpha=.2)
    ax.invert_yaxis()
    ax.set_xlabel("Games played")
    ax.set_ylabel("League position")
    ax.set_title("Leyton Orient in League One: table position game by game (shaded: top 6 and bottom 4)")
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    fig.savefig(CHARTS / "06_orient_league_one_seasons.png", bbox_inches="tight")
    plt.close(fig)

    # 7. current season projection (table-based, not a match model) ------------------------------
    cur_all = tg[tg.code == CURRENT]
    if len(cur_all):
        last = cur_all.sort_values("game").groupby("team").tail(1).copy()
        last["played"] = last.game
        last["ppg"] = last.cum_pts / last.played
        last["gdpg"] = last.cum_gd / last.played
        last["sot_share"] = last.cum_stf / (last.cum_stf + last.cum_sta)
        last["rest_games"] = SEASON_GAMES - last.played
        # use the checkpoint model closest to the typical number of games played
        n_use = min([5, 10, 15, 20], key=lambda n: abs(n - last.played.median()))
        beta = combo_models[n_use]
        g = hist[hist.n == n_use]
        resid_sd = float((g.rest_ppg - ols_pred(beta, g[COMBO].to_numpy())).std())
        last["pred_rest_ppg"] = ols_pred(beta, last[COMBO].to_numpy())
        last["proj_pts"] = last.cum_pts + last.pred_rest_ppg * last.rest_games
        last["proj_sd"] = resid_sd * last.rest_games
        sims = rng.normal(last.proj_pts.to_numpy()[:, None], last.proj_sd.to_numpy()[:, None], (len(last), 20000))
        ranks = (-sims).argsort(axis=0).argsort(axis=0) + 1
        last["p_top2"] = (ranks <= 2).mean(axis=1)
        last["p_top6"] = (ranks <= 6).mean(axis=1)
        last["p_bottom4"] = (ranks >= len(last) - 3).mean(axis=1)
        last["median_pos"] = np.median(ranks, axis=1)
        last["pos_now"] = last[["cum_pts", "cum_gd", "cum_gf"]].apply(tuple, axis=1).rank(method="first",
                                                                                         ascending=False).astype(int)
        cur_tbl = last[["team", "played", "cum_pts", "cum_gd", "sot_share", "pos_now", "pred_rest_ppg", "proj_pts",
                        "proj_sd", "median_pos", "p_top2", "p_top6", "p_bottom4"]].sort_values("proj_pts", ascending=False)
        cur_tbl = cur_tbl.rename(columns={"cum_pts": "pts", "cum_gd": "gd"})
        cur_tbl.to_csv(RES / "current_season_projection.csv", index=False)
        o = cur_tbl[cur_tbl.team == ORIENT].iloc[0]
        S["current"] = {"season": cur_all.season.iloc[0], "data_to": str(cur_all.date.max().date()), "model_n": n_use,
                        "resid_sd_ppg": resid_sd, "orient": {k: (v.item() if hasattr(v, "item") else v)
                                                             for k, v in o.to_dict().items()}}
        fig, ax = plt.subplots(figsize=(10, 7))
        t = cur_tbl.iloc[::-1]
        y = np.arange(len(t))
        cols = [ORANGE if tm == ORIENT else "#457b9d" for tm in t.team]
        ax.errorbar(t.proj_pts, y, xerr=1.28 * t.proj_sd, fmt="none", ecolor="#ced4da", lw=4)
        ax.scatter(t.proj_pts, y, color=cols, zorder=3)
        ax.scatter(t.pts, y, color="black", marker="|", s=80, zorder=3, label="points now")
        ax.set_yticks(y, [f"{tm} ({int(p)} pts, {int(pl)} pl)" for tm, p, pl in zip(t.team, t.pts, t.played)], fontsize=8)
        ax.set_xlabel("Projected final points (dot) with 80% range (bar)")
        ax.set_title(f"League One {S['current']['season']}: projection from the table alone "
                     f"(results to {S['current']['data_to']}, model trained at N = {n_use})")
        ax.legend(loc="lower right")
        fig.savefig(CHARTS / "07_current_season_projection.png", bbox_inches="tight")
        plt.close(fig)

    with open(RES / "summary.json", "w") as f:
        json.dump(S, f, indent=2, default=float)

    # console summary
    print(pos_tbl.round(3).to_string(index=False))
    print(pred_tbl.round(3).to_string(index=False))
    print(boot.round(3).to_string(index=False))
    print(pd.DataFrame(S["sensitivity_ex_1920"]).to_string(index=False))
    print(rtm.round(3).to_string(index=False))
    print(band_tbl[band_tbl.n == 10].round(3).to_string(index=False))
    print(auc_tbl.round(3).pivot_table(index=["target", "predictor"], columns="n", values="auc").to_string())
    print(o_tbl.to_string(index=False))
    if "current" in S:
        print(S["current"])
        print(cur_tbl.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
