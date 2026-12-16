"""Online calibration features: how wrong the network has been so far for this user.

For review ``t`` every feature is a running statistic of ``y - p`` over *earlier*
reviews of the same user (overall, per deck, per preset, and per bucket of interval,
repetition count, lapse count and predicted probability).  A small second model
trained on held-out users turns them into a correction of the network's logit.
"""

import numpy as np
from numba import njit

from .data import KIND_LONG, KIND_SHORT
from .features import NUM_NAMES, compute_features

HL = (8.0, 32.0, 128.0, 512.0, 2048.0)
N_GROUP = 3 * (2 * len(HL) + 4)
TABLES = ("ed", "nlong", "lapse", "joint", "p", "deck_ed", "state")
N_CAL = N_GROUP + 3 * len(TABLES) + 4
I_NLONG, I_LAPSE = NUM_NAMES.index("c_nlong"), NUM_NAMES.index("c_lapse")


@njit(cache=True, nogil=True)
def _resid(deck, preset, kind, y, logit, ed, nlong, lapse, state, n_out):
    n = len(deck)
    nd = deck.max() + 1 if n else 0
    npre = preset.max() + 1 if n else 0
    G = 1 + nd + npre
    NH = len(HL)
    dec = np.empty(NH)
    for i in range(NH):
        dec[i] = 0.5 ** (1.0 / HL[i])
    g_r = np.zeros((G, NH))  # sum of residuals (long-term reviews)
    g_i = np.zeros((G, NH))  # sum of p(1-p)
    g_sr = np.zeros((G, 2))  # same for same-day reviews, two half-lives
    g_si = np.zeros((G, 2))
    NED, NNL, NLP, NP_, NST = 24, 10, 8, 12, 5
    NJ = 8 * 12 * 8
    sizes = np.array([NED, NNL, NLP, NJ, NP_, nd * 8, NST])
    offs = np.zeros(len(sizes) + 1, np.int64)
    for i in range(len(sizes)):
        offs[i + 1] = offs[i] + sizes[i]
    t_r = np.zeros(offs[-1])
    t_i = np.zeros(offs[-1])
    t_n = np.zeros(offs[-1])
    d_tab = 0.5 ** (1.0 / 1024.0)
    F = np.zeros((n, n_out), np.float32)
    gid = np.zeros(3, np.int64)
    keys = np.zeros(len(sizes), np.int64)
    ds0, ds1 = 0.5 ** (1.0 / 16.0), 0.5 ** (1.0 / 256.0)
    for t in range(n):
        gid[0] = 0
        gid[1] = 1 + deck[t]
        gid[2] = 1 + nd + preset[t]
        e = max(ed[t], 1.0)
        b_ed = min(int(2.0 * np.log2(e)), NED - 1)
        b_nl = min(int(2.0 * np.log2(1.0 + nlong[t])), NNL - 1)
        b_lp = min(int(2.0 * np.log2(1.0 + lapse[t])), NLP - 1)
        j_dt = min(int(np.log(e) / np.log(3.62)), 7)
        j_i = min(int(np.log(nlong[t] + 2.0) / np.log(1.89)), 11)
        j_lp = 0 if lapse[t] < 1 else min(1 + int(np.log(lapse[t]) / np.log(1.73)), 7)
        lg = logit[t]
        b_p = min(max(int((lg + 1.0) * 2.0), 0), NP_ - 1)
        keys[0] = offs[0] + b_ed
        keys[1] = offs[1] + b_nl
        keys[2] = offs[2] + b_lp
        keys[3] = offs[3] + (j_dt * 12 + j_i) * 8 + j_lp
        keys[4] = offs[4] + b_p
        keys[5] = offs[5] + deck[t] * 8 + j_dt
        keys[6] = offs[6] + min(max(state[t], 0), NST - 1)
        j = 0
        for gi in range(3):
            g = gid[gi]
            for i in range(NH):
                F[t, j] = g_r[g, i] / (g_i[g, i] + 1.0); j += 1
            for i in range(NH):
                F[t, j] = np.log1p(g_i[g, i]); j += 1
            for i in range(2):
                F[t, j] = g_sr[g, i] / (g_si[g, i] + 1.0); j += 1
                F[t, j] = np.log1p(g_si[g, i]); j += 1
        for q in range(len(sizes)):
            k = keys[q]
            F[t, j] = t_r[k] / (t_i[k] + 1.0); j += 1
            F[t, j] = t_r[k] / (t_i[k] + 8.0); j += 1
            F[t, j] = np.log1p(t_n[k]); j += 1
        F[t, j] = lg; j += 1
        F[t, j] = np.log1p(e); j += 1
        F[t, j] = np.log1p(nlong[t]); j += 1
        F[t, j] = np.log1p(lapse[t]); j += 1
        # ---- update with the answer of review t
        k_ = kind[t]
        if k_ == KIND_LONG or k_ == KIND_SHORT:
            p = 1.0 / (1.0 + np.exp(-lg))
            r = y[t] - p
            v = p * (1.0 - p)
            for gi in range(3):
                g = gid[gi]
                if k_ == KIND_LONG:
                    for i in range(NH):
                        g_r[g, i] = g_r[g, i] * dec[i] + r
                        g_i[g, i] = g_i[g, i] * dec[i] + v
                else:
                    g_sr[g, 0] = g_sr[g, 0] * ds0 + r
                    g_si[g, 0] = g_si[g, 0] * ds0 + v
                    g_sr[g, 1] = g_sr[g, 1] * ds1 + r
                    g_si[g, 1] = g_si[g, 1] * ds1 + v
            if k_ == KIND_LONG:
                for q in range(len(sizes)):
                    k = keys[q]
                    t_r[k] = t_r[k] * d_tab + r
                    t_i[k] = t_i[k] * d_tab + v
                    t_n[k] += 1.0
    return F


def calib_features(raw, logit, kind, X=None):
    """[N, N_CAL] float32 causal residual statistics for one user."""
    if X is None:
        X, _ = compute_features(raw)
    y = (raw["rating"] > 1).astype(np.float64)
    return _resid(
        raw["deck"].astype(np.int64), raw["preset"].astype(np.int64), kind.astype(np.int64), y,
        logit.astype(np.float64), raw["ed"].astype(np.float64), np.expm1(X[:, I_NLONG].astype(np.float64)),
        np.expm1(X[:, I_LAPSE].astype(np.float64)), raw["state"].astype(np.int64), N_CAL,
    )  # fmt: skip
