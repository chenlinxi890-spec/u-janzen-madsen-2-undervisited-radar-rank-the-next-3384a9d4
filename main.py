#!/usr/bin/env python3
"""Undervisited Radar forecaster.

Reads each snapshot in /input/<id>.in and writes /output/<id>.out with a
ranked list of at most 10 eligible game ids (visits < 25,000) predicted to
pass 100,000 visits within 30 days.

Model: an ensemble fitted on the 12 public practice snapshots.
  * a logistic regression on breakout / no-breakout, and
  * a ridge regression on log(final visits / 100,000),
blended 0.3 / 0.7 in log-probability space.  Features capture the recent
daily-visit level, robust log-linear growth over 14 and 7 days, growth
projections over the next 30 days under three decay assumptions, the
favorites share and session length (staying power), age, spike indicators,
and the platform drift estimated from established games (>= 25,000 visits),
which separates quiet / normal / viral weeks from weeks with no breakout.
A very negative drift means a no-breakout week, answered with an empty
list.  Otherwise the list length maximises the expected discounted score
under the predicted probabilities.
"""
import json
import math
import os
import statistics
import sys

# Fitted weights (intercept first), feature means and scales.
LOGIT_W = [-7.121366, 0.698866, 0.192988, -0.550586, -0.02093, -0.273272,
           0.052813, 0.614815, 0.36886, 0.505454, -0.063484, 0.450219,
           0.487867, -1.346954, 0.423527, 0.037719, 0.0962, 0.605655,
           0.47168, 0.879491, 1.293355, -1.321438, 0.967069, -0.162476,
           -0.158084, -0.722104, -0.349246, 0.012575, -0.615266, -0.796112,
           0.259789]
REG_W = [-2.163659, -0.180291, 0.04829, -0.101875, -0.087898, -0.048978,
         0.011615, 0.047316, 0.015289, 0.029574, -0.054164, 0.255251,
         0.066685, -0.008777, 0.062643, -0.020548, 0.36921, 0.559311,
         0.228804, 0.136058, 0.154065, -0.134023, 0.093744, -0.133986,
         0.019401, -0.020886, -0.094841, 0.028547, -0.158467, -0.078285,
         -0.084297]
MU = [4.595588, 4.681772, 0.101492, 0.171095, 0.050886, -0.050606,
      0.524672, 1.389871, 0.01411, 3.651685, 0.056344, 0.143656,
      0.373333, 0.405161, 0.852258, 8.059432, -3.050731, -2.91194,
      -2.726052, 0.151329, 0.667311, -0.177565, 0.193942, 0.455682,
      0.026237, 4.593294, 0.012929, 1.403686, 0.086782, 0.237874]
SD = [1.532164, 1.589163, 0.821329, 0.435082, 1.418951, 1.220377,
      0.29847, 0.774814, 0.604565, 1.480906, 0.230585, 0.35074,
      0.48369, 0.490923, 0.287697, 1.316321, 1.429981, 1.67971,
      2.022532, 0.65435, 0.801776, 1.875565, 0.102736, 0.193915,
      0.159838, 1.546228, 0.480324, 2.597647, 0.08429, 1.723762]


def fitline(daily, start_x=0):
    """Robust log-linear fit; returns (slope, fitted log level at day 13,
    residual RMS).  Days are indexed so the last day is 13."""
    offset = 14 - len(daily)
    pts = [(i + offset, math.log(max(1.0, v)))
           for i, v in enumerate(daily) if v > 0 and i + offset >= start_x]
    if len(pts) < 3:
        return 0.0, (pts[-1][1] if pts else 0.0), 0.5
    slope = level = 0.0
    for _ in range(3):
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        den = sum((p[0] - mx) ** 2 for p in pts)
        if den == 0:
            return 0.0, my, 0.5
        slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den
        intercept = my - slope * mx
        kept = [p for p in pts if abs(p[1] - (intercept + slope * p[0])) < 0.9]
        if 3 <= len(kept) < len(pts):
            pts = kept
        else:
            break
    level = intercept + slope * 13
    resid = math.sqrt(sum((p[1] - (intercept + slope * p[0])) ** 2
                          for p in pts) / len(pts))
    return slope, level, resid


def features(g, drift):
    d = g["daily_visits"]
    nz = [v for v in d if v > 0]
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    s14, lvl_log, resid = fitline(d)
    s7 = fitline(d, 7)[0]
    med = statistics.median(nz) if nz else 0
    need = 100000 - g["visits"]
    fav = g["favorites"] / max(1, g["visits"])
    sess = g["avg_session_min"]
    quality = (fav - 0.05) * 8 + (sess - 14) / 18.0
    lvl = max(1.0, math.exp(min(9.0, lvl_log))) if len(nz) >= 3 else max(1.0, last3)
    projs = []
    for shrink, horizon in [(0.7, 10), (0.85, 18), (1.0, 30)]:
        growth = max(-0.06, min(0.28, s14 * shrink + 0.02 * quality))
        total = lvl * sum(math.exp(growth * min(t, horizon)
                                   + growth * 0.3 * max(0, t - horizon))
                          for t in range(1, 31))
        projs.append(math.log(max(0.01, total / need)))
    age = g["days_since_release"]
    denom = max(1, sum(1 for i in range(1, len(d)) if d[i - 1] > 0))
    up = sum(1 for i in range(1, len(d)) if d[i] > d[i - 1] and d[i - 1] > 0) / denom
    return [
        math.log(lvl), math.log(max(1.0, last3)), s14 * 10,
        max(0.0, s14 - 0.05) * 10, s7 * 10, (s7 - s14) * 10,
        fav * 10, sess / 10.0, quality, math.log1p(age),
        1.0 if age <= 2 else 0.0, 1.0 if age <= 5 else 0.0,
        1.0 if age > 60 else 0.0, 1.0 if age > 45 else 0.0,
        len(nz) / 14.0, math.log(max(1, g["visits"])),
        projs[0], projs[1], projs[2],
        math.log(max(0.1, (d[-1] + 1) / (med + 1))),
        math.log(max(0.1, (max(d) + 1) / (med + 1))),
        drift * 100, resid, up, 1.0 if last3 > 1500 else 0.0,
        math.log(max(1.0, last7)), s14 * 10 * quality,
        math.log(max(1, sum(d[-7:])) / max(1, sum(d[:7]))),
        fav * sess / 10.0, (age / 30.0) * s14 * 10,
    ]


def predict(feat):
    def raw(weights):
        return weights[0] + sum(w * (x - mu) / sd
                                for w, x, mu, sd in zip(weights[1:], feat, MU, SD))
    p_logit = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, raw(LOGIT_W)))))
    p_reg = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, 2.0 * raw(REG_W)))))
    return math.exp(0.3 * math.log(max(1e-9, p_logit))
                    + 0.7 * math.log(max(1e-9, p_reg)))


def rank_snapshot(games):
    big = [g for g in games if g["visits"] >= 25000]
    drift = (statistics.median([fitline(g["daily_visits"])[0] for g in big])
             if big else 0.0)
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    scored = sorted(((predict(features(g, drift)), g["id"]) for g in eligible),
                    key=lambda t: (-t[0], t[1]))
    # A strongly negative platform drift marks a week with no breakout,
    # where only an empty list scores.
    if drift < -0.018 and len(games) >= 20:
        return []
    probs = [p for p, _ in scored]
    disc = [1.0 / math.log2(i + 2) for i in range(10)]
    expected_breakouts = min(10, max(1, round(sum(probs))))
    best_k, best_value = 0, -1.0
    for k in range(0, min(10, len(scored)) + 1):
        if k == 0:
            value = 0.0
        else:
            value = (sum(probs[i] * disc[i] for i in range(k))
                     / sum(disc[:max(k, expected_breakouts)]))
        if value > best_value:
            best_value, best_k = value, k
    if len(games) >= 20:
        best_k = max(best_k, min(2, len(scored)))
    else:
        best_k = max(best_k, 1)
    return [gid for _, gid in scored[:best_k]]


def main():
    os.umask(0o022)
    in_dir = "/input"
    out_dir = "/output"
    if len(sys.argv) >= 3:  # local testing: main.py <input_dir> <output_dir>
        in_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot["games"])
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
        os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
