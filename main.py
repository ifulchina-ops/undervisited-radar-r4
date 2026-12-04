"""Undervisited Radar forecaster.

Reads one snapshot JSON from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out: the eligible games (visits < 25000) likeliest to reach
100,000 total visits within 30 days, likeliest first, at most 10.

Method: two ridge regressions on log(visits gained in 30 days), fitted on the
12 public practice snapshots, are ensembled into one score per game. A
probit calibration (with a platform-drift term estimated from established
games) turns scores into breakout probabilities. A seeded Monte Carlo then
chooses the list length that maximises expected pass points under the
0.2/0.4/0.6 bars, including the empty-list outcome for quiet weeks.
Only the Python standard library is used, and all randomness is seeded, so
repeated runs write identical bytes.
"""

import json
import math
import os
import random
import statistics
import sys

# ---- fitted constants (ridge weights on standardised features) ----
FEATS1 = ['argmax_age', 'drift', 'drift_ratio', 'drift_x_proj', 'drift_x_slope7', 'fav', 'fav_sess', 'fav_x_slope7', 'level_ratio', 'log_age', 'log_last', 'log_level', 'log_m3', 'log_need', 'log_sess', 'log_sum', 'log_visits', 'lom', 'm3_over_max', 'max_share', 'nz', 'proj100', 'proj85', 'proj92', 'proj96', 'proj_slope_all', 'ratio7', 'ratio_recent', 'sess_x_slope7', 'slope', 'slope3', 'slope7', 'slope7_sq', 'spike', 'vol', 'young14', 'young7']
W1 = [-0.0333, 0.1812, -0.0220, 0.0536, 0.0452, 0.0801, -0.0393, 0.0212, -0.3561, -0.0304, 0.8862, -0.0278, 0.5648, 0.0118, 0.0875, 0.2392, -0.0416, -0.0589, 0.3668, 0.4656, 0.0591, 0.4099, 0.0237, -0.1476, -0.3154, 0.4602, -0.1427, 0.2259, 0.2002, 0.3337, -0.2422, -0.6645, -0.1473, -0.3378, -0.3121, -0.0723, 0.2464]
MEAN1 = [0.4202, -0.0225, -0.0032, 0.1122, 0.0101, 0.5247, 1.4270, 0.0100, -2.7293, 3.6517, 4.7275, 4.5615, 4.7122, 11.4470, 2.5105, 7.0530, 8.0603, 0.6626, 0.6262, 0.2054, 0.8523, -2.1452, -2.5891, -2.4711, -2.3301, -2.5371, 1.0811, 0.6166, 0.0426, 0.0160, 0.1977, 0.0153, 0.0230, 1.9635, 0.3157, 0.2563, 0.1574]
SD1 = [0.3625, 0.3702, 0.1320, 1.0605, 0.0562, 0.2985, 1.0033, 0.0903, 0.9184, 1.4809, 1.5710, 1.5563, 1.5461, 0.0715, 0.5864, 1.4715, 1.3150, 0.2656, 0.2126, 0.1826, 0.2877, 2.1001, 1.2302, 1.5149, 1.8188, 1.2271, 1.9313, 1.7238, 0.3976, 0.1002, 0.6145, 0.1510, 0.0577, 1.9081, 0.2117, 0.4366, 0.3642]
YM1 = 8.0095
SIGMA1 = 0.6047

FEATS2 = ['accel', 'argmax_age', 'drift', 'drift_hinge_neg', 'drift_hinge_pos', 'drift_ratio', 'drift_x_proj', 'drift_x_slope7', 'fav', 'fav_sess', 'fav_x_slope7', 'level_ratio', 'log_age', 'log_first', 'log_last', 'log_level', 'log_levelnz', 'log_m3', 'log_m3nz', 'log_sess', 'log_sum', 'log_visits', 'lom', 'm3_over_max', 'max_share', 'nz', 'pct_fav', 'pct_level', 'pct_slope7', 'pos_frac', 'proj100', 'proj85', 'proj92', 'proj96', 'proj_slope3', 'proj_slope_all', 'proj_stay', 'r2_7', 'ratio7', 'ratio_recent', 'sess_x_slope7', 'slope', 'slope3', 'slope7', 'spike', 'stay', 'stay_x_slope7', 'vol', 'young14', 'young3', 'young3_x_drift', 'young3_x_fav', 'young3_x_level', 'young3_x_sess', 'young3_x_stay', 'young7']
W2 = [-0.2447, -0.0105, 0.1173, 0.0299, -0.0055, 0.0513, 0.0761, 0.0259, -0.0064, -0.0034, -0.1313, -0.1783, -0.0613, -0.0172, 0.3994, 0.1056, 0.4425, 0.2170, 0.3304, 0.0449, 0.1012, -0.0219, 0.1047, 0.1082, 0.2616, 0.0524, 0.0535, 0.1503, 0.0690, 0.0683, 0.2517, -0.1027, -0.1912, -0.1483, -0.0038, 0.2160, 0.0269, -0.0372, -0.1148, 0.2322, -0.0110, 0.3558, -0.1342, -0.0695, -0.2990, 0.0086, 0.1041, -0.3085, -0.0530, -0.0190, 0.0187, -0.0387, -0.0125, -0.0202, 0.1058, 0.1495]
MEAN2 = [0.0095, 0.4202, -0.0225, -0.1047, 0.2135, -0.0032, 0.1123, 0.0101, 0.5247, 1.4270, 0.0100, -2.6486, 3.6517, 4.5497, 4.7275, 4.5615, 4.7118, 4.7122, 4.7502, 2.5105, 7.0530, 8.0603, 0.6626, 0.6262, 0.2054, 0.8523, 0.5000, 0.5000, 0.5000, 0.4589, -2.0638, -2.5083, -2.3902, -2.2490, -2.4134, -2.4562, -2.3866, 0.3599, 0.7491, 0.2778, 0.0426, 0.0160, 0.0058, 0.0154, 1.9635, -0.0000, 0.0076, 0.3157, 0.2563, 0.0955, -0.0046, 0.0508, 0.5510, 0.2374, -0.0013, 0.1574]
SD2 = [0.1583, 0.3625, 0.3702, 0.1800, 0.3624, 0.1320, 1.0426, 0.0562, 0.2985, 1.0033, 0.0903, 0.9259, 1.4809, 1.5545, 1.5710, 1.5563, 1.5312, 1.5461, 1.5602, 0.5864, 1.4715, 1.3150, 0.2656, 0.2126, 0.1826, 0.2877, 0.2902, 0.2902, 0.2902, 0.2138, 2.1351, 1.2493, 1.5408, 1.8493, 1.5630, 1.2632, 1.5591, 0.3172, 1.2078, 0.8214, 0.3976, 0.1000, 0.1917, 0.1506, 1.9081, 0.9027, 0.1309, 0.2117, 0.4366, 0.2939, 0.1080, 0.1862, 1.7266, 0.7550, 0.2965, 0.3642]
YM2 = 8.0095
SIGMA2 = 0.5943

# probit calibration: p = Phi(PA * z + PB + PC * drift20)
PA, PB, PC = 0.5313, -0.35, 1.0313
WZ = 0.5            # ensemble weight on model 1
TAU_Z = 0.4         # week-level latent shift sd in the Monte Carlo
SIMS = 1600
SEED = 20261204

DISCOUNT = [1.0 / math.log2(i + 1) for i in range(1, 12)]
DISCOUNT_SUM = [sum(DISCOUNT[:k]) for k in range(11)]


def clip(x, a, b):
    return a if x < a else (b if x > b else x)


def slope_log(d):
    pts = [(i, math.log(v + 1)) for i, v in enumerate(d) if v > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if not den:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def r2_log(d):
    pts = [(i, math.log(v + 1)) for i, v in enumerate(d) if v > 0]
    if len(pts) < 3:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if not den:
        return 0.0
    sl = sum((p[0] - mx) * (p[1] - my) for p in pts) / den
    ss_tot = sum((p[1] - my) ** 2 for p in pts)
    if not ss_tot:
        return 0.0
    ss_res = sum((p[1] - (my + sl * (p[0] - mx))) ** 2 for p in pts)
    return 1.0 - ss_res / ss_tot


def proj30(level, slope, rho):
    """Visits over the next 30 days if daily growth decays by rho each day."""
    s = clip(slope, -0.35, 0.45)
    tot = 0.0
    cum = 0.0
    r = 1.0
    for _ in range(30):
        cum += s * r
        r *= rho
        tot += level * math.exp(min(cum, 6.0))
    return tot


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def game_features(g, drift_slope, drift_ratio):
    d = [int(v) for v in g.get("daily_visits", [])] or [0]
    n = len(d)
    visits = int(g.get("visits", 0))
    need = max(100000 - visits, 1)
    nz_vals = [v for v in d if v > 0]
    m3 = sum(d[-3:]) / 3
    m3nz = sum(nz_vals[-3:]) / max(len(nz_vals[-3:]), 1)
    m_r7 = sum(d[-7:]) / min(7, n)
    m_e7 = sum(d[:7]) / min(7, n)
    m_prev4 = sum(d[-7:-3]) / 4 if n >= 7 else m_e7
    med = statistics.median(d)
    mx = max(d)
    argmax = max(range(n), key=lambda i: d[i])
    sl = slope_log(d)
    sl7 = slope_log(d[-7:])
    sl_e = slope_log(d[:7])
    sl3_raw = (math.log(d[-1] + 1) - math.log(d[-4] + 1)) / 3 if n >= 4 else sl7
    sl3 = clip(sl3_raw, -0.6, 0.6) if (n >= 4 and d[-4] > 0) else clip(sl7, -0.6, 0.6)
    level = math.exp(sum(math.log(v + 1) for v in d[-3:]) / 3) - 1
    if nz_vals:
        levelnz = math.exp(sum(math.log(v + 1) for v in nz_vals[-3:]) / len(nz_vals[-3:])) - 1
    else:
        levelnz = 0.0
    fav = float(g.get("favorites", 0)) / max(visits, 1)
    sess = float(g.get("avg_session_min", 0.0))
    age = int(g.get("days_since_release", 1))
    diffs = [math.log(d[i] + 1) - math.log(d[i - 1] + 1)
             for i in range(1, n) if d[i] > 0 and d[i - 1] > 0]
    vol = statistics.pstdev(diffs) if len(diffs) >= 3 else 0.3
    pos_frac = (sum(1 for x in diffs[-6:] if x > 0) / len(diffs[-6:])) if diffs else 0.5
    drift20 = drift_slope * 20

    f1 = {}
    f1["log_m3"] = math.log(m3 + 1)
    f1["log_last"] = math.log(d[-1] + 1)
    f1["log_level"] = math.log(level + 1)
    f1["log_sum"] = math.log(sum(d) + 1)
    f1["log_visits"] = math.log(visits + 1)
    f1["log_need"] = math.log(need)
    f1["level_ratio"] = math.log(level / (need / 30) + 0.02)
    f1["slope"] = sl
    f1["slope7"] = sl7
    f1["slope3"] = sl3_raw
    f1["slope7_sq"] = sl7 * sl7
    f1["ratio7"] = math.log((m_r7 + 1) / (m_e7 + 1))
    f1["ratio_recent"] = math.log((m3 + 1) / (m_prev4 + 1))
    f1["lom"] = d[-1] / (mx + 1)
    f1["m3_over_max"] = m3 / (mx + 1)
    f1["spike"] = math.log(mx / (med + 1) + 1)
    f1["max_share"] = mx / (sum(d) + 1)
    f1["argmax_age"] = (n - 1 - argmax) / 13
    f1["fav"] = fav * 10
    f1["log_sess"] = math.log(sess + 0.5)
    f1["fav_sess"] = fav * 10 * math.log(sess + 0.5)
    f1["log_age"] = math.log(age + 1)
    f1["young7"] = 1.0 if age < 7 else 0.0
    f1["young14"] = 1.0 if age < 14 else 0.0
    f1["nz"] = len(nz_vals) / 14
    f1["vol"] = vol
    for rho in (1.0, 0.96, 0.92, 0.85):
        f1["proj%d" % int(rho * 100)] = math.log(proj30(level + 1, sl7, rho) / need + 0.02)
    f1["proj_slope_all"] = math.log(proj30(level + 1, sl, 0.92) / need + 0.02)
    f1["drift"] = drift20
    f1["drift_ratio"] = math.log(drift_ratio)
    f1["drift_x_slope7"] = drift20 * sl7
    f1["drift_x_proj"] = drift20 * f1["proj92"]
    f1["fav_x_slope7"] = fav * 10 * sl7
    f1["sess_x_slope7"] = math.log(sess + 0.5) * sl7

    f2 = {}
    f2["log_m3"] = math.log(m3 + 1)
    f2["log_m3nz"] = math.log(m3nz + 1)
    f2["log_last"] = math.log(d[-1] + 1)
    f2["log_level"] = math.log(level + 1)
    f2["log_levelnz"] = math.log(levelnz + 1)
    f2["log_first"] = math.log(nz_vals[0] + 1) if nz_vals else 0.0
    f2["log_sum"] = math.log(sum(d) + 1)
    f2["log_visits"] = math.log(visits + 1)
    f2["level_ratio"] = math.log(levelnz / (need / 30) + 0.02)
    f2["slope"] = clip(sl, -0.6, 0.8)
    f2["slope7"] = clip(sl7, -0.6, 0.8)
    f2["slope3"] = sl3
    f2["accel"] = clip(sl7 - sl_e, -0.8, 0.8)
    f2["r2_7"] = r2_log(d[-7:])
    f2["pos_frac"] = pos_frac
    f2["ratio7"] = clip(math.log((m_r7 + 1) / (m_e7 + 1)), -2, 3)
    f2["ratio_recent"] = clip(math.log((m3 + 1) / (m_prev4 + 1)), -2, 2)
    f2["lom"] = d[-1] / (mx + 1)
    f2["m3_over_max"] = m3 / (mx + 1)
    f2["spike"] = math.log(mx / (med + 1) + 1)
    f2["max_share"] = mx / (sum(d) + 1)
    f2["argmax_age"] = (n - 1 - argmax) / 13
    f2["fav"] = fav * 10
    f2["log_sess"] = math.log(sess + 0.5)
    f2["fav_sess"] = fav * 10 * math.log(sess + 0.5)
    f2["log_age"] = math.log(age + 1)
    f2["young3"] = 1.0 if age <= 3 else 0.0
    f2["young7"] = 1.0 if age < 7 else 0.0
    f2["young14"] = 1.0 if age < 14 else 0.0
    f2["nz"] = len(nz_vals) / 14
    f2["vol"] = vol
    for rho in (1.0, 0.96, 0.92, 0.85):
        f2["proj%d" % int(rho * 100)] = math.log(proj30(levelnz + 1, sl7, rho) / need + 0.02)
    f2["proj_slope_all"] = math.log(proj30(levelnz + 1, sl, 0.92) / need + 0.02)
    f2["proj_slope3"] = math.log(proj30(levelnz + 1, sl3, 0.92) / need + 0.02)
    f2["drift"] = drift20
    f2["drift_ratio"] = math.log(drift_ratio)
    f2["drift_hinge_pos"] = max(0.0, drift_slope - 0.01) * 50
    f2["drift_hinge_neg"] = min(0.0, drift_slope + 0.015) * 50
    f2["drift_x_slope7"] = drift20 * sl7
    f2["drift_x_proj"] = drift20 * f2["proj92"]
    f2["fav_x_slope7"] = fav * 10 * sl7
    f2["sess_x_slope7"] = math.log(sess + 0.5) * sl7
    f2["young3_x_level"] = f2["young3"] * f2["log_levelnz"]
    f2["young3_x_fav"] = f2["young3"] * fav * 10
    f2["young3_x_sess"] = f2["young3"] * math.log(sess + 0.5)
    f2["young3_x_drift"] = f2["young3"] * drift20
    return f1, f2, need


def add_snapshot_features(rows):
    """Within-snapshot staying-power z-scores, percentiles, stay projection."""
    def zscores(key):
        vals = [r[1][key] for r in rows]
        m = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) or 1.0
        return [(v - m) / sd for v in vals]

    def pcts(key):
        order = sorted(range(len(rows)), key=lambda i: rows[i][1][key])
        p = [0.0] * len(rows)
        for rank, i in enumerate(order):
            p[i] = rank / max(len(rows) - 1, 1)
        return p

    zf = zscores("fav")
    zs = zscores("log_sess")
    p_sl = pcts("slope7")
    p_lv = pcts("log_levelnz")
    p_fv = pcts("fav")
    for i, r in enumerate(rows):
        f2 = r[1]
        stay = (zf[i] + zs[i]) / 2
        f2["stay"] = stay
        f2["pct_slope7"] = p_sl[i]
        f2["pct_level"] = p_lv[i]
        f2["pct_fav"] = p_fv[i]
        rho = 0.90 + 0.06 * clip(stay, -1.5, 1.5)
        levelnz = math.exp(f2["log_levelnz"]) - 1
        f2["proj_stay"] = math.log(proj30(levelnz + 1, f2["slope7"], rho) / r[2] + 0.02)
        f2["stay_x_slope7"] = stay * f2["slope7"]
        f2["young3_x_stay"] = f2["young3"] * stay


def ridge_predict(feats, names, weights, means, sds, ym):
    total = ym
    for j, name in enumerate(names):
        total += weights[j] * (feats[name] - means[j]) / sds[j]
    return total


def choose_list(ids, zs, drift20):
    """Pick the list length maximising expected pass points by Monte Carlo."""
    order = sorted(range(len(ids)), key=lambda i: -zs[i])
    top = order[:10]
    max_k = len(top)
    base = [PA * z + PB + PC * drift20 for z in zs]
    rng = random.Random(SEED)
    rand = rng.random
    gauss = rng.gauss
    erf = math.erf
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    expected = [0.0] * (max_k + 1)
    for _ in range(SIMS):
        shift = PA * gauss(0.0, TAU_Z)
        flags = [0] * len(ids)
        t_total = 0
        for i in range(len(ids)):
            if rand() < 0.5 * (1.0 + erf((base[i] + shift) * inv_sqrt2)):
                flags[i] = 1
                t_total += 1
        t = min(t_total, 10)
        gained = 0.0
        for k in range(max_k + 1):
            if k == 0:
                value = 5.0 if t_total == 0 else 0.0
            else:
                if flags[top[k - 1]]:
                    gained += DISCOUNT[k - 1]
                if t_total == 0:
                    value = 0.0
                else:
                    score = gained / DISCOUNT_SUM[max(k, t)]
                    value = 2.0 * ((score >= 0.2) + (score >= 0.4) + (score >= 0.6))
            expected[k] += value
    best_k = max(range(max_k + 1), key=lambda k: expected[k])
    return [ids[top[i]] for i in range(best_k)]


def solve(snapshot):
    games = snapshot.get("games", [])
    established = [g for g in games if int(g.get("visits", 0)) >= 25000]
    if established:
        drift_slope = statistics.median(
            [slope_log([int(v) for v in g.get("daily_visits", [])]) for g in established])

        def ratio7(g):
            d = [int(v) for v in g.get("daily_visits", [])] or [0]
            return (sum(d[-7:]) / min(7, len(d)) + 1) / (sum(d[:7]) / min(7, len(d)) + 1)

        drift_ratio = statistics.median([ratio7(g) for g in established])
    else:
        drift_slope = 0.0
        drift_ratio = 1.0
    rows = []
    ids = []
    for g in games:
        if int(g.get("visits", 0)) >= 25000:
            continue
        f1, f2, need = game_features(g, drift_slope, drift_ratio)
        rows.append((f1, f2, need))
        ids.append(str(g.get("id")))
    if not rows:
        return []
    add_snapshot_features(rows)
    zs = []
    for f1, f2, need in rows:
        mu1 = ridge_predict(f1, FEATS1, W1, MEAN1, SD1, YM1)
        mu2 = ridge_predict(f2, FEATS2, W2, MEAN2, SD2, YM2)
        z = WZ * (mu1 - math.log(need)) / SIGMA1 + (1 - WZ) * (mu2 - math.log(need)) / SIGMA2
        zs.append(z)
    return choose_list(ids, zs, drift_slope * 20)


def main(argv):
    if len(argv) >= 3:
        jobs = [(argv[1], argv[2])]
    else:
        in_dir = "/input"
        out_dir = "/output"
        names = sorted(os.listdir(in_dir)) if os.path.isdir(in_dir) else []
        jobs = [(os.path.join(in_dir, nm), os.path.join(out_dir, nm[:-3] + ".out"))
                for nm in names if nm.endswith(".in")]
    for in_path, out_path in jobs:
        with open(in_path, "r", encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        ranked = solve(snapshot)
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
