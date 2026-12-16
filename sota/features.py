"""Causal per-review features computed in one pass over a user's review log.

Every feature of review ``t`` depends only on reviews ``< t`` plus what is known
before the answer of review ``t`` itself (which card, its scheduling state, and
how long ago it was last seen).  The rating and the answer time of review ``t``
never enter its own features; ``tests`` in ``sota/check_causal.py`` verify this.

Outputs per user:
  num  float32 [N, F_NUM]   numeric features
  cat  uint8   [N, F_CAT]   categorical features (small integer codes)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

K_HIST = 6  # previous reviews of the same card that are passed through verbatim
HALF_LIVES = (2.0, 8.0, 32.0, 128.0, 512.0, 2048.0)
I128, I512 = 3, 4
N_HL = len(HALF_LIVES)
N_ED_BUCKETS = 24
PRIOR = 0.85
BLOCKS = (4, 16, 64, 256, 1024)  # neighbourhood sizes in card-id / note-id / introduction order

# FSRS-6 default parameters (used only as a fixed, untrained memory-state feature)
FSRS6_W = np.array(
    [
        0.212, 1.2931, 2.3065, 8.2956, 6.4133, 0.8334, 3.0194, 0.001, 1.8722,
        0.1666, 0.796, 1.4835, 0.0614, 0.2629, 1.6483, 0.6014, 1.8729, 0.5425,
        0.0912, 0.0658, 0.1542,
    ],
    dtype=np.float64,
)  # fmt: skip


def _names():
    num, cat = [], []
    num += ["is_new", "log_ed", "log_es", "tod_sin", "tod_cos", "log_day", "log_t"]
    num += [
        "c_n", "c_nlong", "c_lapse", "c_r1", "c_r2", "c_r3", "c_r4", "c_streak_s",
        "c_streak_f", "c_age", "c_today_n", "c_lastday_n", "c_max_succ", "c_ratio_prev",
        "c_ratio_max", "c_ema_y", "c_mean_logdur", "c_gap_events", "c_gap_long",
        "c_gap_new", "c_cum_days",
    ]  # fmt: skip
    num += ["f_logS", "f_D", "f_R", "f_logitR", "f_Rsec", "f_logitRsec", "f_log_ed_over_S"]
    for k in range(K_HIST):
        num += [f"h{k}_log_ed", f"h{k}_log_es", f"h{k}_log_dur"]
    num += [
        "n_cards", "n_nlong", "n_mean_y", "n_gap_events", "n_gap_days", "n_today_n",
        "n_has_sib",
    ]  # fmt: skip
    for g in ("u", "d", "p"):
        num += [f"{g}_n_all", f"{g}_n_long", f"{g}_cum_y"]
        num += [f"{g}_ema_y{i}" for i in range(N_HL)]
        num += [f"{g}_ema_res{i}" for i in range(N_HL)]
        num += [f"{g}_ema_short0", f"{g}_ema_short1", f"{g}_ema_dur0", f"{g}_ema_dur1"]
        num += [
            f"{g}_td_n_all", f"{g}_td_n_long", f"{g}_td_acc", f"{g}_td_new",
            f"{g}_td_dur", f"{g}_td_acc_short", f"{g}_gap_days", f"{g}_yd_acc",
            f"{g}_yd_n", f"{g}_n_days", f"{g}_gap_events",
        ]  # fmt: skip
    for c in ("ed", "nlong", "state", "lapse", "lastr", "fsrs"):
        num += [f"cond_{c}_y", f"cond_{c}_n"]
    num += ["u_n_cards", "u_new_frac", "d_n_cards", "d_rank"]
    for o in ("cid", "nid", "intro"):
        for b in BLOCKS:
            num += [f"blk_{o}{b}_res", f"blk_{o}{b}_n"]
    cat += ["state", "first_rating", "lastday_first_rating", "sib_last_rating"]
    for k in range(K_HIST):
        cat += [f"h{k}_rating", f"h{k}_state"]
    cat += ["dow"]
    return num, cat


NUM_NAMES, CAT_NAMES = _names()
F_NUM, F_CAT = len(NUM_NAMES), len(CAT_NAMES)
# cardinality of each categorical feature (codes are 0..card-1, 0 = "none")
CAT_CARD = [6, 5, 5, 5] + [5, 6] * K_HIST + [8]


def load_user(data_dir, uid):
    """Read one user's tables and return dense integer arrays in review order."""
    data_dir = Path(data_dir)
    r = pd.read_parquet(data_dir / "revlogs" / f"user_id={uid}")
    n = len(r)
    card = r["card_id"].to_numpy().astype(np.int64)
    cpath = data_dir / "cards" / f"user_id={uid}"
    dpath = data_dir / "decks" / f"user_id={uid}"
    note = np.full(n, -1, np.int64)
    deck = np.full(n, -1, np.int64)
    preset = np.full(n, -1, np.int64)
    if cpath.exists():
        c = pd.read_parquet(cpath, columns=["card_id", "note_id", "deck_id"])
        c = c.drop_duplicates("card_id").set_index("card_id")
        m = c.reindex(card)
        note = m["note_id"].fillna(-1).to_numpy().astype(np.int64)
        deck = m["deck_id"].fillna(-1).to_numpy().astype(np.int64)
        if dpath.exists():
            d = pd.read_parquet(dpath, columns=["deck_id", "preset_id"])
            d = d.drop_duplicates("deck_id").set_index("deck_id")["preset_id"]
            preset = d.reindex(deck).fillna(-1).to_numpy().astype(np.int64)

    def dense(a, solo_missing=False):
        a = a.copy()
        if solo_missing:  # a card without a note is its own note
            miss = a < 0
            a[miss] = a.max() + 1 + card[miss] if n else a[miss]
        _, inv = np.unique(a, return_inverse=True)
        return inv.astype(np.int32)

    return {
        "card": dense(card),
        "note": dense(note, True),
        "deck": dense(deck),
        "preset": dense(preset),
        "day": r["day_offset"].to_numpy().astype(np.int32),
        "rating": r["rating"].to_numpy().astype(np.int8),
        "state": r["state"].to_numpy().astype(np.int8),
        "dur": r["duration"].to_numpy().astype(np.int32),
        "ed": r["elapsed_days"].to_numpy().astype(np.int32),
        "es": r["elapsed_seconds"].to_numpy().astype(np.float64),
    }


@njit(cache=True, nogil=True)
def _fsrs_r(t, s, w):
    decay = -w[20]
    factor = np.exp(np.log(0.9) / decay) - 1.0
    return (1.0 + factor * t / s) ** decay


@njit(cache=True, nogil=True)
def _compute(card, note, deck, preset, day, rating, state, dur, ed, es, w, F_NUM, F_CAT, s0, e0):
    """One causal pass over reviews [0, e0); features are written for reviews [s0, e0) only."""
    n = card.shape[0]
    X = np.zeros((e0 - s0, F_NUM), np.float32)
    C = np.zeros((e0 - s0, F_CAT), np.uint8)
    nc = card.max() + 1 if n else 0
    nn_ = note.max() + 1 if n else 0
    nd = deck.max() + 1 if n else 0
    npre = preset.max() + 1 if n else 0
    K = K_HIST
    NH = N_HL
    decays = np.empty(NH)
    for i in range(NH):
        decays[i] = 0.5 ** (1.0 / HALF_LIVES[i])
    d_s0, d_s1 = 0.5 ** (1.0 / 16.0), 0.5 ** (1.0 / 256.0)

    # ---- card state
    c_n = np.zeros(nc, np.int32)
    c_nlong = np.zeros(nc, np.int32)
    c_lapse = np.zeros(nc, np.int32)
    c_r = np.zeros((nc, 4), np.int32)
    c_streak_s = np.zeros(nc, np.int32)
    c_streak_f = np.zeros(nc, np.int32)
    c_first_day = np.zeros(nc, np.int32)
    c_last_day = np.full(nc, -1, np.int32)
    c_lastday_n = np.zeros(nc, np.int32)
    c_lastday_first = np.zeros(nc, np.int8)
    c_first_rating = np.zeros(nc, np.int8)
    c_max_succ = np.zeros(nc, np.float32)
    c_prev_ed = np.zeros(nc, np.float32)
    c_ema_y = np.full(nc, PRIOR, np.float32)
    c_sum_logdur = np.zeros(nc, np.float32)
    c_last_t = np.zeros(nc, np.int32)
    c_last_ulong = np.zeros(nc, np.int32)
    c_last_unew = np.zeros(nc, np.int32)
    c_cum_days = np.zeros(nc, np.float32)
    c_S = np.zeros(nc, np.float64)
    c_D = np.zeros(nc, np.float64)
    c_h_num = np.zeros((nc, K, 3), np.float32)
    c_h_cat = np.zeros((nc, K, 2), np.uint8)
    c_last_long_r = np.zeros(nc, np.int8)
    c_res = np.zeros(nc, np.float64)  # sum of (y - FSRS R) over the card's own long-term reviews
    c_intro = np.zeros(nc, np.int64)  # the card was the c_intro-th card the user started
    n_res = np.zeros(nn_, np.float64)
    NBS = len(BLOCKS)
    b_res = np.zeros((3, NBS, max(nc, nn_) // BLOCKS[0] + 2), np.float64)
    b_cnt = np.zeros((3, NBS, max(nc, nn_) // BLOCKS[0] + 2), np.float64)
    # ---- note state
    n_cards = np.zeros(nn_, np.int32)
    n_nlong = np.zeros(nn_, np.int32)
    n_sum_y = np.zeros(nn_, np.float32)
    n_last_t = np.full(nn_, -1, np.int32)
    n_last_card = np.full(nn_, -1, np.int32)
    n_prev_t = np.full(nn_, -1, np.int32)  # last review by a card other than n_last_card
    n_prev_day = np.zeros(nn_, np.int32)
    n_prev_r = np.zeros(nn_, np.int8)
    n_last_day = np.zeros(nn_, np.int32)
    n_last_r = np.zeros(nn_, np.int8)
    n_today = np.zeros(nn_, np.int32)
    n_today_day = np.full(nn_, -1, np.int32)
    # ---- group state: index 0 = user, 1..nd = decks, then presets
    G = 1 + nd + npre
    g_n_all = np.zeros(G, np.int32)
    g_n_long = np.zeros(G, np.int32)
    g_sum_y = np.zeros(G, np.float64)
    g_num = np.zeros((G, NH), np.float64)
    g_den = np.zeros((G, NH), np.float64)
    g_res = np.zeros((G, NH), np.float64)
    g_sh_num = np.zeros((G, 2), np.float64)
    g_sh_den = np.zeros((G, 2), np.float64)
    g_du_num = np.zeros((G, 2), np.float64)
    g_du_den = np.zeros((G, 2), np.float64)
    g_day = np.full(G, -1, np.int32)
    g_td = np.zeros((G, 7), np.float64)  # n_all n_long sum_y new dur n_short sum_y_short
    g_yd_acc = np.full(G, -1.0, np.float64)
    g_yd_n = np.zeros(G, np.float64)
    g_prev_day = np.full(G, -1, np.int32)
    g_n_days = np.zeros(G, np.int32)
    g_n_cards = np.zeros(G, np.int32)
    g_last_t = np.zeros(G, np.int32)
    # ---- user-level conditional tables (non-same-day reviews only)
    sizes = np.array([N_ED_BUCKETS, 8, 5, 5, 5, 10])
    offs = np.zeros(7, np.int64)
    for i in range(6):
        offs[i + 1] = offs[i] + sizes[i]
    t_num = np.zeros(offs[6], np.float64)
    t_den = np.zeros(offs[6], np.float64)
    t_cnt = np.zeros(offs[6], np.float64)
    d_cond = 0.5 ** (1.0 / 256.0)
    u_long = 0
    u_new = 0
    gids = np.zeros(3, np.int64)
    keys = np.zeros(6, np.int64)

    for t in range(e0):
        c = card[t]
        nt = note[t]
        gids[0] = 0
        gids[1] = 1 + deck[t]
        gids[2] = 1 + nd + preset[t]
        dy = day[t]
        new = c_n[c] == 0
        e_d = float(max(ed[t], 0))
        e_s = max(es[t], 0.0)
        if new:
            e_d = 0.0
            e_s = 0.0
        long_ = (not new) and ed[t] > 0
        # quantities that the state update needs whether or not features are written
        R = 1.0
        if not new:
            R = _fsrs_r(e_d, c_S[c], w)
            b = int(2.0 * np.log2(max(e_d, 1.0)))
            keys[0] = offs[0] + min(max(b, 0), N_ED_BUCKETS - 1)
            keys[1] = offs[1] + min(int(1.6 * np.log2(1.0 + c_nlong[c])), 7)
            keys[2] = offs[2] + min(max(int(state[t]), 0), 4)
            keys[3] = offs[3] + min(int(np.log2(1.0 + c_lapse[c]) * 1.5), 4)
            keys[4] = offs[4] + c_last_long_r[c]
            keys[5] = offs[5] + min(int(R * 10.0), 9)
        if t >= s0:
            x = X[t - s0]
            j = 0
            # ---------------- pre-answer basics
            x[j] = 1.0 if new else 0.0; j += 1
            x[j] = np.log1p(e_d); j += 1
            x[j] = np.log1p(e_s); j += 1
            ph = 2.0 * np.pi * ((e_s % 86400.0) / 86400.0)
            x[j] = np.sin(ph); j += 1
            x[j] = np.cos(ph); j += 1
            x[j] = np.log1p(float(dy)); j += 1
            x[j] = np.log1p(float(t)); j += 1
            # ---------------- card
            x[j] = np.log1p(float(c_n[c])); j += 1
            x[j] = np.log1p(float(c_nlong[c])); j += 1
            x[j] = np.log1p(float(c_lapse[c])); j += 1
            for q in range(4):
                x[j] = np.log1p(float(c_r[c, q])); j += 1
            x[j] = np.log1p(float(c_streak_s[c])); j += 1
            x[j] = np.log1p(float(c_streak_f[c])); j += 1
            x[j] = 0.0 if new else np.log1p(float(dy - c_first_day[c])); j += 1
            same_day = (not new) and c_last_day[c] == dy
            x[j] = np.log1p(float(c_lastday_n[c])) if same_day else 0.0; j += 1
            x[j] = np.log1p(float(c_lastday_n[c])); j += 1
            x[j] = np.log1p(c_max_succ[c]); j += 1
            x[j] = np.log((e_d + 0.5) / (c_prev_ed[c] + 0.5)) if not new else 0.0; j += 1
            x[j] = np.log((e_d + 0.5) / (c_max_succ[c] + 0.5)) if not new else 0.0; j += 1
            x[j] = c_ema_y[c]; j += 1
            x[j] = c_sum_logdur[c] / c_n[c] if not new else 0.0; j += 1
            x[j] = np.log1p(float(t - c_last_t[c])) if not new else 0.0; j += 1
            x[j] = np.log1p(float(u_long - c_last_ulong[c])) if not new else 0.0; j += 1
            x[j] = np.log1p(float(u_new - c_last_unew[c])) if not new else 0.0; j += 1
            x[j] = np.log1p(c_cum_days[c]); j += 1
            # ---------------- FSRS-6 (default parameters)
            if not new:
                S = c_S[c]
                Rs = _fsrs_r(e_s / 86400.0, S, w)
                Rc = min(max(R, 1e-4), 1 - 1e-4)
                Rsc = min(max(Rs, 1e-4), 1 - 1e-4)
                x[j] = np.log(S); j += 1
                x[j] = c_D[c]; j += 1
                x[j] = R; j += 1
                x[j] = np.log(Rc / (1 - Rc)); j += 1
                x[j] = Rs; j += 1
                x[j] = np.log(Rsc / (1 - Rsc)); j += 1
                x[j] = np.log((e_d + 0.1) / S); j += 1
            else:
                j += 7
            # ---------------- last K reviews of this card
            for k in range(K):
                x[j] = c_h_num[c, k, 0]; j += 1
                x[j] = c_h_num[c, k, 1]; j += 1
                x[j] = c_h_num[c, k, 2]; j += 1
            # ---------------- note (sibling cards)
            x[j] = np.log1p(float(n_cards[nt])); j += 1
            x[j] = np.log1p(float(n_nlong[nt])); j += 1
            um = (g_num[0, I512] + PRIOR) / (g_den[0, I512] + 1.0)
            x[j] = (n_sum_y[nt] + um * 3.0) / (n_nlong[nt] + 3.0); j += 1
            # most recent review of a *different* card of the same note
            if n_last_card[nt] >= 0 and n_last_card[nt] != c:
                sib_t, sib_day, sib_r = n_last_t[nt], n_last_day[nt], n_last_r[nt]
            else:
                sib_t, sib_day, sib_r = n_prev_t[nt], n_prev_day[nt], n_prev_r[nt]
            if sib_t >= 0:
                x[j] = np.log1p(float(t - sib_t)); j += 1
                x[j] = np.log1p(float(dy - sib_day)); j += 1
            else:
                j += 2
            x[j] = np.log1p(float(n_today[nt])) if n_today_day[nt] == dy else 0.0; j += 1
            x[j] = 1.0 if sib_t >= 0 else 0.0; j += 1
            # ---------------- user / deck / preset running statistics
            for gi in range(3):
                g = gids[gi]
                x[j] = np.log1p(float(g_n_all[g])); j += 1
                x[j] = np.log1p(float(g_n_long[g])); j += 1
                x[j] = (g_sum_y[g] + PRIOR * 5.0) / (g_n_long[g] + 5.0); j += 1
                for i in range(NH):
                    x[j] = (g_num[g, i] + PRIOR) / (g_den[g, i] + 1.0); j += 1
                for i in range(NH):
                    x[j] = g_res[g, i] / (g_den[g, i] + 1.0); j += 1
                for i in range(2):
                    x[j] = (g_sh_num[g, i] + PRIOR) / (g_sh_den[g, i] + 1.0); j += 1
                for i in range(2):
                    x[j] = (g_du_num[g, i] + 9.0) / (g_du_den[g, i] + 1.0); j += 1
                base = (g_num[g, I128] + PRIOR) / (g_den[g, I128] + 1.0)
                if g_day[g] == dy:
                    x[j] = np.log1p(g_td[g, 0]); j += 1
                    x[j] = np.log1p(g_td[g, 1]); j += 1
                    x[j] = (g_td[g, 2] + base * 4.0) / (g_td[g, 1] + 4.0); j += 1
                    x[j] = np.log1p(g_td[g, 3]); j += 1
                    x[j] = np.log1p(g_td[g, 4] / 1000.0); j += 1
                    x[j] = (g_td[g, 6] + PRIOR * 4.0) / (g_td[g, 5] + 4.0); j += 1
                    x[j] = np.log1p(float(dy - g_prev_day[g])) if g_prev_day[g] >= 0 else 0.0; j += 1
                    x[j] = g_yd_acc[g] if g_yd_acc[g] >= 0 else base; j += 1
                    x[j] = np.log1p(g_yd_n[g]); j += 1
                else:
                    # first review of the day in this group: "today" is empty and the
                    # stored day is the previous active day
                    x[j + 2] = base
                    x[j + 5] = PRIOR
                    x[j + 6] = np.log1p(float(dy - g_day[g])) if g_day[g] >= 0 else 0.0
                    if g_td[g, 1] > 0:
                        x[j + 7] = (g_td[g, 2] + base * 4.0) / (g_td[g, 1] + 4.0)
                    else:
                        x[j + 7] = base
                    x[j + 8] = np.log1p(g_td[g, 1])
                    j += 9
                x[j] = np.log1p(float(g_n_days[g])); j += 1
                x[j] = np.log1p(float(t - g_last_t[g])) if g_n_all[g] > 0 else 0.0; j += 1
            # ---------------- conditional running retention (user level)
            if not new:
                for q in range(6):
                    kk = keys[q]
                    x[j] = (t_num[kk] + um * 5.0) / (t_den[kk] + 5.0); j += 1
                    x[j] = np.log1p(t_cnt[kk]); j += 1
            else:
                j += 12
            x[j] = np.log1p(float(g_n_cards[0])); j += 1
            x[j] = g_n_cards[0] / (t + 1.0); j += 1
            x[j] = np.log1p(float(g_n_cards[gids[1]])); j += 1
            x[j] = np.log1p(float(deck[t])); j += 1
            # ---------------- neighbourhood: *other* cards with close ids (cards created
            # together) or introduced around the same time -- how are they doing vs FSRS?
            io = u_new if new else c_intro[c]
            for o in range(3):
                idv = c if o == 0 else (nt if o == 1 else io)
                own_r = n_res[nt] if o == 1 else c_res[c]
                own_n = float(n_nlong[nt]) if o == 1 else float(c_nlong[c])
                for q in range(NBS):
                    bi = idv // BLOCKS[q]
                    bn = b_cnt[o, q, bi] - own_n
                    x[j] = (b_res[o, q, bi] - own_r) / (bn + 2.0); j += 1
                    x[j] = np.log1p(max(bn, 0.0)); j += 1
            # ---------------- categorical
            cc = C[t - s0]
            cc[0] = min(max(int(state[t]), 0), 4) + 1
            cc[1] = c_first_rating[c]
            cc[2] = c_lastday_first[c]
            cc[3] = sib_r if sib_t >= 0 else 0
            for k in range(K):
                cc[4 + 2 * k] = c_h_cat[c, k, 0]
                cc[5 + 2 * k] = c_h_cat[c, k, 1]
            cc[4 + 2 * K] = dy % 7 + 1

        # =========================================================== update
        r = int(rating[t])
        if r < 1 or r > 4:
            continue  # not a real answer (manual reschedule etc.): no state change
        y = 1.0 if r > 1 else 0.0
        ldur = np.log(10.0 + float(dur[t]))
        # FSRS state
        if new:
            c_S[c] = w[r - 1]
            c_D[c] = min(max(w[4] - np.exp(w[5] * (r - 1)) + 1.0, 1.0), 10.0)
        else:
            S = c_S[c]
            D = c_D[c]
            if ed[t] < 1:
                sinc = np.exp(w[17] * (r - 3 + w[18])) * S ** (-w[19])
                if r >= 2:
                    sinc = max(sinc, 1.0)
                newS = S * sinc
            elif r > 1:
                hp = w[15] if r == 2 else 1.0
                eb = w[16] if r == 4 else 1.0
                newS = S * (
                    1.0
                    + np.exp(w[8]) * (11.0 - D) * S ** (-w[9])
                    * (np.exp((1.0 - R) * w[10]) - 1.0) * hp * eb
                )
            else:
                newS = w[11] * D ** (-w[12]) * ((S + 1.0) ** w[13] - 1.0) * np.exp((1.0 - R) * w[14])
                newS = min(newS, S / np.exp(w[17] * w[18]))
            dd = -w[6] * (r - 3)
            newD = D + dd * (10.0 - D) / 9.0
            d4 = w[4] - np.exp(w[5] * 3.0) + 1.0
            newD = w[7] * d4 + (1.0 - w[7]) * newD
            c_S[c] = min(max(newS, 0.001), 36500.0)
            c_D[c] = min(max(newD, 1.0), 10.0)
        # card
        if new:
            c_first_day[c] = dy
            c_first_rating[c] = r
            g_n_cards[0] += 1
            g_n_cards[gids[1]] += 1
            g_n_cards[gids[2]] += 1
            n_cards[nt] += 1
            c_intro[c] = u_new
            u_new += 1
        if c_last_day[c] != dy:
            c_last_day[c] = dy
            c_lastday_n[c] = 0
            c_lastday_first[c] = r
        c_lastday_n[c] += 1
        c_n[c] += 1
        c_r[c, r - 1] += 1
        if y > 0:
            c_streak_s[c] += 1
            c_streak_f[c] = 0
            if long_ and e_d > c_max_succ[c]:
                c_max_succ[c] = e_d
        else:
            c_streak_f[c] += 1
            c_streak_s[c] = 0
        if long_:
            res = y - R
            for o in range(3):
                idv = c if o == 0 else (nt if o == 1 else c_intro[c])
                for q in range(NBS):
                    b_res[o, q, idv // BLOCKS[q]] += res
                    b_cnt[o, q, idv // BLOCKS[q]] += 1.0
            c_res[c] += res
            n_res[nt] += res
            c_nlong[c] += 1
            c_last_long_r[c] = r
            if r == 1:
                c_lapse[c] += 1
            c_prev_ed[c] = e_d
            c_cum_days[c] += e_d
        if not new:
            c_ema_y[c] = 0.7 * c_ema_y[c] + 0.3 * y
        c_sum_logdur[c] += ldur
        c_last_t[c] = t
        for k in range(K - 1, 0, -1):
            for q in range(3):
                c_h_num[c, k, q] = c_h_num[c, k - 1, q]
            c_h_cat[c, k, 0] = c_h_cat[c, k - 1, 0]
            c_h_cat[c, k, 1] = c_h_cat[c, k - 1, 1]
        c_h_num[c, 0, 0] = np.log1p(e_d)
        c_h_num[c, 0, 1] = np.log1p(e_s)
        c_h_num[c, 0, 2] = ldur
        c_h_cat[c, 0, 0] = r
        c_h_cat[c, 0, 1] = min(max(int(state[t]), 0), 4) + 1
        # note
        if n_last_card[nt] != c:
            n_prev_t[nt] = n_last_t[nt]
            n_prev_day[nt] = n_last_day[nt]
            n_prev_r[nt] = n_last_r[nt]
        n_last_card[nt] = c
        n_last_t[nt] = t
        n_last_day[nt] = dy
        n_last_r[nt] = r
        if n_today_day[nt] != dy:
            n_today_day[nt] = dy
            n_today[nt] = 0
        n_today[nt] += 1
        if long_:
            n_nlong[nt] += 1
            n_sum_y[nt] += y
        # groups
        for gi in range(3):
            g = gids[gi]
            if g_day[g] != dy:
                if g_day[g] >= 0:
                    g_prev_day[g] = g_day[g]
                    if g_td[g, 1] > 0:
                        bb = (g_num[g, I128] + PRIOR) / (g_den[g, I128] + 1.0)
                        g_yd_acc[g] = (g_td[g, 2] + bb * 4.0) / (g_td[g, 1] + 4.0)
                    else:
                        g_yd_acc[g] = -1.0
                    g_yd_n[g] = g_td[g, 1]
                g_day[g] = dy
                for q in range(7):
                    g_td[g, q] = 0.0
                g_n_days[g] += 1
            g_n_all[g] += 1
            g_last_t[g] = t
            g_td[g, 0] += 1.0
            g_td[g, 4] += float(dur[t])
            for i in range(2):
                dd_ = d_s0 if i == 0 else d_s1
                g_du_num[g, i] = g_du_num[g, i] * dd_ + ldur
                g_du_den[g, i] = g_du_den[g, i] * dd_ + 1.0
            if new:
                g_td[g, 3] += 1.0
            elif long_:
                g_n_long[g] += 1
                g_sum_y[g] += y
                g_td[g, 1] += 1.0
                g_td[g, 2] += y
                for i in range(NH):
                    g_num[g, i] = g_num[g, i] * decays[i] + y
                    g_res[g, i] = g_res[g, i] * decays[i] + (y - R)
                    g_den[g, i] = g_den[g, i] * decays[i] + 1.0
            else:
                g_td[g, 5] += 1.0
                g_td[g, 6] += y
                for i in range(2):
                    dd_ = d_s0 if i == 0 else d_s1
                    g_sh_num[g, i] = g_sh_num[g, i] * dd_ + y
                    g_sh_den[g, i] = g_sh_den[g, i] * dd_ + 1.0
        if long_:
            u_long += 1
            for q in range(6):
                kk = keys[q]
                t_num[kk] = t_num[kk] * d_cond + y
                t_den[kk] = t_den[kk] * d_cond + 1.0
                t_cnt[kk] += 1.0
        c_last_ulong[c] = u_long
        c_last_unew[c] = u_new
    return X, C


def compute_features(raw, start=0, end=None):
    """Features of reviews [start, end) (default: all); the pass always begins at review 0."""
    n = len(raw["card"])
    return _compute(
        raw["card"], raw["note"], raw["deck"], raw["preset"], raw["day"],
        raw["rating"], raw["state"], raw["dur"], raw["ed"], raw["es"],
        FSRS6_W, F_NUM, F_CAT, start, n if end is None else end,
    )  # fmt: skip
