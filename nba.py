"""NBA-Set-Optimierer: Modell, Optimierer mit Sterne-Grenze, Lauf je Manager und Backtest.

Gleiche Idee wie beim Fußball (live.py), angepasst an die NBA-Regeln (API, 30.11.2026):
- 5 Spieler, Position egal, kein Kapitän, Summe der Sterne höchstens 16 (alle 6 Stufen; 17 nur im Event bis 04.12.),
  Ziele 150/180/210/240/270/290, Editionsbonus wie Fußball.
- Spieltage = NBA-Nächte nach US-Ostküsten-Datum (Spiele meist 01:00–04:30 deutscher Zeit).
- Modell (aus den gespielten Spielen des Sets gemessen):
  spielt er? = Anteil gespielter Spiele je (gespielt in den letzten 5, Höhe der Sorare-Prognose), Verletzung;
  Punkte = Sorare-Prognose × Faktor aus der Verteilung echter/prognostizierter Punkte ähnlicher Prognosen;
  Back-to-back (2. Spiel in zwei Nächten) senkt die Punkte um den gemessenen Faktor.
  Mitspieler sind praktisch unabhängig (gemessene Korrelation ≈ 0) – anders als beim Fußball.
- Sorare hat für NBA keine Wettquoten -> Top-Matchups aus eigenen Daten (zugelassene Fantasy-Punkte, Tempo, Form).
Ergebnis im gleichen Format wie beim Fußball: data/users/<slug>/nba/output/result.json.
"""
import datetime as dt
import functools
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import norm

import cards_cache as CC
import consistency as CONS
import nba_data as ND
import perfect_run
import predlog
import running as RUN
import sorare
import users as U

ET = ZoneInfo("America/New_York")
BASE = os.path.dirname(os.path.abspath(__file__))
STAR_CAP = 16  # nur Ersatz: das Limit kommt bei jedem Lauf aus dem Board (So5AverageScoresRule STARS; im Event bis 04.12. 17)
MAX_LINEUPS = 4
NEXT_STEP_GAP = dt.timedelta(hours=3)   # laut Fynn (30.11.): 3 h nach dem letzten Tip-off bis zur nächsten Stufe
WINDOW_DAYS = 6
MAX_SCORE = 200.0
SLOT = "PL"
POS = {"basketball_guard": "G", "basketball_forward": "F", "basketball_center": "C"}
OUT_STATUS = {"OUT", "OFS"}                         # OFS = für die Saison raus
INJ_FACTOR = {"DOUBTFUL": 0.25, "QUESTIONABLE": 0.55, "GTD": 0.6, "GAME_TIME_DECISION": 0.6, "DAY_TO_DAY": 0.7,
              "PROBABLE": 0.9}                      # GTD = Entscheidung kurz vor dem Spiel
RETURN_FACTOR = 0.75                                # „raus“, aber Rückkehr vor diesem Spiel erwartet
TARGETS = [150, 180, 210, 240, 270, 290]

Q_BOARD = '''query($u:String!){ user(slug:$u){ nickname setBoard(mode: CAREER, sport: NBA) { ... on CareerBoard {
  steps { level target state ... on CareerStep { id maxLineupsCount lockedLineupsCount pendingLineupsCount remainingLineupsCount
  displayedTypedRules { key ... on So5AverageScoresRule { averageType max } } } } } } } }'''
Q_LINEUPS = '''query($u:String!,$id:String!){ user(slug:$u){ step(id:$id){ ... on CareerStep { myTask {
  ... on ThresholdPickerTask { taskLineups { id aasmState score updatable taskAppearances { index captain bonus
  score(withBonus: true) scoreStatus lockedAt anyCard { slug } anyPlayer { slug displayName } game { id date } } } } } } } } }'''


def pbin(proj):
    return 0 if proj <= 0 else 1 if proj < 10 else 2 if proj < 20 else 3 if proj < 30 else 4


def group(k5, n5):
    return "neu" if n5 < 3 else str(k5)


def form(h):
    """Teilnahme und Punkteschnitt in den letzten 5 Spielen sowie Saisonschnitt der gespielten Spiele
    (aus der Liste früherer Zeilen eines Spielers)."""
    last = h[-5:]
    played = [x["score"] for x in last if x["played"]]
    allp = [x["score"] for x in h if x["played"]]
    return {"k5": sum(x["played"] for x in last), "n5": len(last), "avg5": float(np.mean(played)) if played else None,
            "avgS": float(np.mean(allp)) if allp else None, "nS": len(allp)}


def qsorted(a, u):
    """Quantile u (0..1) einer schon sortierten Stichprobe a, linear interpoliert (schneller als np.quantile)."""
    x = u * (len(a) - 1)
    lo = x.astype(np.int64)
    hi = np.minimum(lo + 1, len(a) - 1)
    return a[lo] + (x - lo) * (a[hi] - a[lo])


# ---------------------------------------------------------------- Modell
class NBAModel:
    def fit(self, games):
        self.team_days = defaultdict(set)
        rows = []
        for g in games:
            d = ND.parse(g["date"])
            for t in (g["homeTeam"]["slug"], g["awayTeam"]["slug"]):
                self.team_days[t].add(d.astimezone(ET).date())
            for p in g["playerGameScores"]:
                st = p.get("basketballPlayerGameStats") or {}
                rows.append({"player": p["anyPlayer"]["slug"], "date": d, "game": g["id"],
                             "team": (st.get("anyTeam") or {}).get("slug"), "proj": float(p.get("projectedScore") or 0),
                             "score": float(p.get("score") or 0),
                             "played": bool(st.get("playedInGame")) or (st.get("minsPlayed") or 0) > 0})
        self.hist = defaultdict(list)
        for r in sorted(rows, key=lambda r: r["date"]):
            h = self.hist[r["player"]]
            r.update(form(h))
            r["b2b"] = self.is_b2b(r["team"], r["date"])
            h.append(r)
        # 1) Spielt er? je (gespielt in den letzten 5, Prognose-Bereich), geglättet
        cnt, cntb = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
        for r in rows:
            k = (group(r["k5"], r["n5"]), pbin(r["proj"]))
            cnt[k][0] += r["played"]
            cnt[k][1] += 1
            cntb[k[1]][0] += r["played"]
            cntb[k[1]][1] += 1
        self.p_play = {k: (a + 1) / (n + 2) for k, (a, n) in cnt.items() if n >= 15}
        self.p_bin = {k: (a + 1) / (n + 2) for k, (a, n) in cntb.items()}
        pr = [r for r in rows if r["played"] and r["proj"] >= 5]
        # 2) Back-to-back: echte/prognostizierte Punkte im 2. Spiel in zwei Nächten gegen sonst,
        #    zur 1 hin geschrumpft (bei wenigen Fällen kaum Wirkung)
        sel = [r for r in pr if r["n5"] >= 3 and r["proj"] >= 10]
        yb = [r["score"] / r["proj"] for r in sel if r["b2b"]]
        nb = [r["score"] / r["proj"] for r in sel if not r["b2b"]]
        self.b2b_n = len(yb)
        self.b2b_raw = float(np.mean(yb) / np.mean(nb)) if len(yb) >= 30 and nb else 1.0
        self.b2b = float(np.clip(1 + (self.b2b_raw - 1) * len(yb) / (len(yb) + 100), 0.85, 1.05))
        # 3) Mischprognose: Sorare-Prognose und Saisonschnitt zusammen (Regression auf gespielten Spielen, jeweils nur
        #    mit Daten vor dem Spiel). Grund: Der Optimierer wählt wegen der Sterne-Grenze gern Spieler, deren Prognose
        #    weit über ihrem Niveau liegt – genau dort liegt die reine Prognose im Backtest zu hoch.
        reg = [r for r in pr if r["nS"] >= 5]
        if len(reg) >= 200:
            X = np.column_stack([[r["proj"] for r in reg], [r["avgS"] for r in reg], np.ones(len(reg))])
            self.blend_coef = [float(c) for c in np.linalg.lstsq(X, np.array([r["score"] for r in reg]), rcond=None)[0]]
        else:
            self.blend_coef = [1.0, 0.0, 0.0]
        for r in rows:
            r["pm"] = self.blend(r["proj"], r["avgS"], r["nS"])
        # 4) Punkte / Mischprognose je Bereich (8 gleich große Gruppen); Back-to-back-Spiele herausgerechnet
        projs = np.array([r["pm"] for r in pr])
        self.edges = np.quantile(projs, np.linspace(0, 1, 9)[1:-1])
        b = np.searchsorted(self.edges, projs)
        rat = np.array([r["score"] / r["pm"] / (self.b2b if r["b2b"] else 1.0) for r in pr])
        self.ratios = [np.sort(rat[b == k]) for k in range(len(self.edges) + 1)]
        self.low = np.sort(np.array([r["score"] for r in rows if r["played"] and r["proj"] < 5] or [0.0]))
        # 5) Teamfaktor: Korrelation der Normal-Ränge unter Mitspielern (gemessen ≈ 0 -> unabhängig)
        z = np.zeros(len(pr))
        for k in range(len(self.ratios)):
            idx = np.where(b == k)[0]
            if len(idx) >= 20:
                ranks = np.argsort(np.argsort(rat[idx]))
                z[idx] = norm.ppf((ranks + 0.5) / len(idx))
        by_team = defaultdict(list)
        for i, r in enumerate(pr):
            by_team[(r["game"], r["team"])].append(z[i])
        num = den = 0.0
        for v in by_team.values():
            if len(v) >= 3:
                s = sum(v)
                num += s * s - sum(x * x for x in v)
                den += len(v) * (len(v) - 1)
        self.rho_raw = num / den if den else 0.0
        self.rho = float(np.clip(self.rho_raw, 0.0, 0.5))
        self.rows = rows
        self.n_games = len(games)
        return self

    def is_b2b(self, team, date):
        return team is not None and (date.astimezone(ET).date() - dt.timedelta(days=1)) in self.team_days.get(team, ())

    def blend(self, proj, avgS, nS):
        """Erwartungs-Basis aus Sorare-Prognose und Saisonschnitt (ab 5 gespielten Spielen), sonst die Prognose."""
        if proj < 5 or avgS is None or nS < 5:
            return proj
        a, b, c = self.blend_coef
        return max(1.0, a * proj + b * avgS + c)

    def pp(self, k5, n5, proj):
        return float(self.p_play.get((group(k5, n5), pbin(proj)), self.p_bin.get(pbin(proj), 0.5)))

    def ratio_dist(self, proj):
        return self.ratios[int(np.searchsorted(self.edges, proj))]


def simulate(model, items, n, seed, doubtful_fit=False, base=None):
    """Szenarien (n × Spieler-Spiele) mit Rohpunkten. Jede Spalte hat einen eigenen Zufallsstrom, daher kann die
    Variante „fragliche als fit“ (doubtful_fit) auf base aufsetzen und nur die fraglichen Spalten neu ziehen."""
    keys = sorted({(it["game"], it["team"] or "") for it in items})
    kidx = {k: i for i, k in enumerate(keys)}
    z = np.random.default_rng([seed, 0]).standard_normal((n, len(keys))) if model.rho > 0 else None
    raw = np.zeros((n, len(items)), dtype=np.float32) if base is None else base.copy()
    for j, it in enumerate(items):
        fit = doubtful_fit and it.get("doubtful")
        if base is not None and not fit:
            continue
        rng = np.random.default_rng([seed, 1, j])
        e = rng.standard_normal(n)
        if z is not None:
            e = model.rho * z[:, kidx[(it["game"], it["team"] or "")]] + np.sqrt(1 - model.rho ** 2) * e
        u = norm.cdf(e)
        pp = it["pp_fit"] if fit else it["pp"]
        proj = it["proj_fit"] if fit else it["proj"]
        pm = it["pm_fit"] if fit else it["pm"]
        plays = rng.random(n) < pp
        vals = pm * qsorted(model.ratio_dist(pm), u) if proj >= 5 else qsorted(model.low, u)
        if it.get("b2b"):
            vals = vals * model.b2b
        raw[:, j] = np.where(plays, np.clip(vals, 0, MAX_SCORE), 0.0)
    return raw


def col_stats(raw):
    return raw.mean(0), np.quantile(raw, 0.85, axis=0)


# ---------------------------------------------------------------- Optimierer mit Sterne-Grenze
def optimize(raw, bonus, items, target, card_free, stats, cap=STAR_CAP, pool_size=40, rounds=6, prev_any=None, pair_k=12,
             extra=None):
    """Lokale Suche: 5 Plätze ohne Positionen, jeder Spieler höchstens einmal, nur Spieler-Spiele mit freier
    Karte, Summe der Sterne <= cap. Wegen der Grenze auch Doppeltausch (z. B. einen teuren Star rein und einen
    billigen Spieler dazu). Doppeltausche werden erst grob (Punkteschnitt, gute Tage) vorsortiert, dann genau
    gerechnet. Ziel: Chance, dass diese Aufstellung (oder eine frühere, prev_any) das Ziel schafft.
    extra: weitere Startlösungen (Listen mit 5 Spieler-Spiel-Nummern), z. B. die gesetzten, noch änderbaren
    Aufstellungen – das Ergebnis ist dann mindestens so gut wie jede davon (sofern im Fenster erlaubt)."""
    mean_c = stats[0] * (1 + bonus)
    q85 = stats[1] * (1 + bonus)
    stars = np.array([it["stars"] for it in items], dtype=float)
    avail = [i for i in range(len(items)) if card_free.get((items[i]["player"], items[i]["game"]), 0) > 0 and mean_c[i] > 0.5]
    if len(avail) < 5:
        return None
    value = mean_c / np.maximum(stars, 1.0)
    pool = sorted(avail, key=lambda i: -mean_c[i])[:pool_size]
    for metric in (q85, value):
        pool += [i for i in sorted(avail, key=lambda i: -metric[i])[:pool_size // 2] if i not in pool]
    avail_set = set(avail)
    extra = [list(e) for e in (extra or []) if len(e) == 5 and set(e) <= avail_set
             and len({items[i]["player"] for i in e}) == 5 and sum(stars[i] for i in e) <= cap + 1e-9]
    for e in extra:
        pool += [i for i in e if i not in pool]
    pos = {i: k for k, i in enumerate(pool)}
    C = raw[:, pool] * (1 + bonus[pool])[None, :]
    n = raw.shape[0]
    pa = (np.zeros(n, dtype=bool) if prev_any is None else prev_any)[:, None]
    min_star = min(stars[i] for i in pool)
    top = []
    for metric, k in ((mean_c, 16), (value, 10), (q85, 8)):
        top += [i for i in sorted(pool, key=lambda i: -metric[i])[:k] if i not in top]

    def greedy(metric):
        lu = []
        for k in range(5):
            taken = {items[i]["player"] for i in lu}
            room = cap - sum(stars[i] for i in lu) - (4 - k) * min_star
            c = [i for i in sorted(pool, key=lambda i: -metric[i]) if items[i]["player"] not in taken and stars[i] <= room + 1e-9]
            if not c:
                return None
            lu.append(c[0])
        return lu

    def chance(lu):
        return float(np.mean(pa[:, 0] | (C[:, [pos[i] for i in lu]].sum(1) >= target)))

    best = (None, -1.0)
    starts = [s for s in (greedy(mean_c), greedy(q85), greedy(value)) if s] + extra
    for lu in [s for k, s in enumerate(starts) if s not in starts[:k]]:
        p = chance(lu)
        for _ in range(rounds):
            improved = False
            for s in range(5):  # Einzeltausch
                others = lu[:s] + lu[s + 1:]
                taken = {items[i]["player"] for i in others}
                room = cap - sum(stars[i] for i in others)
                cands = [i for i in pool if i != lu[s] and items[i]["player"] not in taken and stars[i] <= room + 1e-9]
                if not cands:
                    continue
                base = C[:, [pos[i] for i in others]].sum(1)[:, None]
                ps = np.mean(pa | (base + C[:, [pos[i] for i in cands]] >= target), axis=0)
                k = int(np.argmax(ps))
                if ps[k] > p + 1e-9:
                    lu[s], p, improved = cands[k], float(ps[k]), True
            if improved:
                continue
            for a in range(5):  # Doppeltausch
                for b in range(a + 1, 5):
                    others = [lu[k] for k in range(5) if k not in (a, b)]
                    taken = {items[i]["player"] for i in others}
                    room = cap - sum(stars[i] for i in others)
                    pairs = [(x, y) for xi, x in enumerate(top) for y in top[xi + 1:]
                             if items[x]["player"] != items[y]["player"] and items[x]["player"] not in taken
                             and items[y]["player"] not in taken and stars[x] + stars[y] <= room + 1e-9
                             and {x, y} != {lu[a], lu[b]}]
                    if len(pairs) > 2 * pair_k:
                        ms = np.array([mean_c[x] + mean_c[y] for x, y in pairs])
                        qs = np.array([q85[x] + q85[y] for x, y in pairs])
                        keep = set(np.argsort(-ms)[:pair_k]) | set(np.argsort(-qs)[:pair_k])
                        pairs = [pairs[k] for k in sorted(keep)]
                    if not pairs:
                        continue
                    base = C[:, [pos[i] for i in others]].sum(1)[:, None]
                    X = C[:, [pos[x] for x, _ in pairs]] + C[:, [pos[y] for _, y in pairs]]
                    ps = np.mean(pa | (base + X >= target), axis=0)
                    k = int(np.argmax(ps))
                    if ps[k] > p + 1e-9:
                        lu[a], lu[b] = pairs[k]
                        p, improved = float(ps[k]), True
            if not improved:
                break
        if p > best[1]:
            best = (list(lu), p)
    return {"idx": best[0], "captain": None} if best[0] else None


def star_cap_from_board(steps):
    """Sterne-Limit aus den Regeln der Stufen (So5AverageScoresRule, averageType STARS). Haben Stufen verschiedene
    Limits, gilt das kleinste – dann ist jede Aufstellung auf jeder Stufe gültig. Ohne Regel: STAR_CAP."""
    caps = {r["max"] for s in steps for r in (s.get("displayedTypedRules") or [])
            if r.get("averageType") == "STARS" and isinstance(r.get("max"), (int, float))}
    return (min(caps), "api", sorted(caps)) if caps else (STAR_CAP, "ersatz", [])


def alternatives(raw_eval, bonus, items, idx, target, card_free, stats, k=2, cap=STAR_CAP):
    """Je Platz die k besten Ersatzspieler (Sterne-Grenze beachtet) und wie sich die Chance ändert."""
    stars = np.array([it["stars"] for it in items], dtype=float)
    mean_c = stats[0] * (1 + bonus)
    p0 = float(np.mean((raw_eval[:, idx] * (1 + bonus[idx])).sum(1) >= target))
    res = []
    for s in range(5):
        others = idx[:s] + idx[s + 1:]
        taken = {items[i]["player"] for i in others}
        room = cap - stars[others].sum()
        cands = [i for i in range(len(items)) if i != idx[s] and items[i]["player"] not in taken and stars[i] <= room + 1e-9
                 and card_free.get((items[i]["player"], items[i]["game"]), 0) > 0]
        cands = sorted(cands, key=lambda i: -mean_c[i])[:40]
        opts = []
        if cands:
            rest = (raw_eval[:, others] * (1 + bonus[others])[None, :]).sum(1)
            ps = np.mean(rest[:, None] + raw_eval[:, cands] * (1 + bonus[cands])[None, :] >= target, axis=0)
            opts = [{"item": int(cands[j]), "p": round(float(ps[j]), 4), "delta": round(float(ps[j]) - p0, 4)}
                    for j in np.argsort(-ps, kind="stable")[:k]]
        res.append({"slot": SLOT, "current": items[idx[s]]["player"], "options": opts})
    return res


def suggest(raw_opt, raw_eval, st_opt, st_eval, bonus, items, T, sugg_free, n_opt, n_eval, with_alts=True, extra=None,
            cap=STAR_CAP):
    """Bis zu 4 Aufstellungen für Ziel T (2.–4. maximieren „mindestens eine schafft es“) – Format wie live.suggest.
    Mehrere Karten desselben Spielers: jede Aufstellung bekommt eine eigene Kopie (beste Edition zuerst)."""
    free = dict(sugg_free)
    used = defaultdict(int)
    lus = []
    any_ok, any_opt = np.zeros(n_eval, dtype=bool), np.zeros(n_opt, dtype=bool)
    for _ in range(MAX_LINEUPS):
        b_eff = np.array([it["free_cards"][min(used[(it["player"], it["game"])], len(it["free_cards"]) - 1)]["b"]
                          for it in items], dtype=np.float32)
        lu = optimize(raw_opt, b_eff, items, T, free, st_opt, cap=cap, prev_any=any_opt, extra=extra)
        if lu is None:
            break
        idx = lu["idx"]
        any_opt |= (raw_opt[:, idx] * (1 + b_eff[idx])).sum(1) >= T
        tot = (raw_eval[:, idx] * (1 + b_eff[idx])).sum(1)
        any_ok |= tot >= T
        players = []
        for i in idx:
            key = (items[i]["player"], items[i]["game"])
            players.append({"item": i, "slot": SLOT, "captain": False,
                            "card": items[i]["free_cards"][min(used[key], len(items[i]["free_cards"]) - 1)]})
            used[key] += 1
            free[key] -= 1
        lus.append({"players": players, "p": round(float(np.mean(tot >= T)), 4), "p_any_so_far": round(float(any_ok.mean()), 4),
                    "mean": round(float(tot.mean()), 1), "p10": round(float(np.quantile(tot, 0.1)), 1),
                    "p90": round(float(np.quantile(tot, 0.9)), 1), "stars": round(float(sum(items[i]["stars"] for i in idx)), 1),
                    "lock": min(items[i]["date"] for i in idx), "last": max(items[i]["date"] for i in idx), "_idx": idx})
    alts = alternatives(raw_eval, bonus, items, lus[0]["_idx"], T, sugg_free, st_eval, cap=cap) if (lus and with_alts) else []
    for l in lus:
        l.pop("_idx")
    return {"lineups": lus, "p_any": round(float(any_ok.mean()), 4), "alternatives": alts}


# Vorschläge für alle Zeitfenster × Ziele parallel (Fork: die großen Tabellen werden nicht kopiert)
_SJ = None


def _sugg_job(job):
    T, var, fi = job
    c = _SJ
    usable = c["sets"][fi]
    free = {k: (v if k in usable else 0) for k, v in c["card_free"].items()}
    a = c["d"] if var == "d" else c["n"]
    return job, suggest(a[0], a[1], a[2], a[3], c["bonus"], c["items"], T, free, c["n_opt"], c["n_eval"],
                        extra=c.get("extra"), cap=c.get("cap", STAR_CAP))


def all_suggestions(ctx, jobs):
    global _SJ
    _SJ = ctx
    workers = min(os.cpu_count() or 1, 8)
    try:
        if workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
                return dict(ex.map(_sugg_job, jobs, chunksize=2))
        return dict(map(_sugg_job, jobs))
    finally:
        _SJ = None


# ---------------------------------------------------------------- Abruf
def fetch_cards(set_slug, udir, user, max_age_h=24):
    """NBA-Karten des Managers (mit Sternen): voller Abruf täglich bzw. bei neuem Set, dazwischen bei jedem Lauf
    nur die neu dazugekommenen (cards_cache)."""
    cards = CC.load(os.path.join(udir, "cards_all.json"), set_slug, user, ND.Q_CARDS,
                    lambda q, v: ND.q(q, v)["user"]["cards"], max_age_h, label=f"NBA {user}")
    by_player = defaultdict(list)
    for c in cards:
        if (c.get("cardSet") or {}).get("slug") != set_slug:
            continue
        se = c.get("skinEdition") or {}
        by_player[c["anyPlayer"]["slug"]].append({
            "card": c["slug"], "name": c["anyPlayer"]["displayName"],
            "pos": POS.get((c.get("anyPositions") or ["basketball_forward"])[0], "F"),
            "stars": float(c["anyPlayer"].get("gameplayTierStars") or 0),
            "bonus": round((se.get("bonus") or 1.0) - 1.0, 4),
            "edition": se.get("variantName") or se.get("skinName") or "Standard"})
    for p in by_player:
        by_player[p].sort(key=lambda c: -c["bonus"])
    return by_player


def fetch_upcoming(days=WINDOW_DAYS):
    t0 = ND.now_utc()
    ids = [gid for gid, d in ND.list_games(t0.date(), (t0 + dt.timedelta(days=days)).date())]
    with ThreadPoolExecutor(6 if sorare.APIKEY else 3) as ex:
        games = list(ex.map(lambda gid: ND.q(ND.Q_GAME, {"id": gid})["anyGame"], ids))
    return [g for g in games if g and g["statusTyped"] in ("scheduled", "playing", "played")
            and ND.parse(g["date"]) > t0 - dt.timedelta(hours=3)]


def fetch_injuries(slugs):
    out, slugs = {}, sorted(slugs)
    batch = 100 if sorare.APIKEY else 40  # API: höchstens 100 Slugs; ohne Key Komplexität höchstens 500 (50 Spieler = 501)
    for k in range(0, len(slugs), batch):
        for p in ND.q(ND.Q_INJ, {"s": slugs[k:k + batch]})["players"]:
            if p and p.get("slug"):
                # Sperren (seit 02.12.) als eigener Eintrag vorn: Status SUSPENDED, Ende = voraussichtliches Ende
                sus = [{"status": "SUSPENDED", "kind": x.get("reason") or "Suspension", "expectedEndDate": x.get("endDate"),
                        "matches": x.get("matches")} for x in (p.get("activeSuspensions") or [])]
                out[p["slug"]] = sus + (p.get("activeInjuries") or [])
    return out


# ---------------------------------------------------------------- Spieler-Spiele, Mannschaften, Erklärungen
def build_items(model, games, cards, injuries, scheduled_only=True):
    """Kandidaten: je (Spieler, Spiel) aus den Karten des Managers, mit Spielchance, Back-to-back, Verletzung."""
    items = []
    for g in games:
        if scheduled_only and g["statusTyped"] != "scheduled":
            continue
        gd = ND.parse(g["date"])
        for p in g["playerGameScores"]:
            slug = p["anyPlayer"]["slug"]
            if slug not in cards:
                continue
            st = p.get("basketballPlayerGameStats") or {}
            team = (st.get("anyTeam") or {}).get("slug")
            home = team == g["homeTeam"]["slug"]
            f5 = form(model.hist.get(slug, []))
            proj = float(p.get("projectedScore") or 0)
            c0 = cards[slug][0]
            it = {"player": slug, "name": c0["name"], "pos": c0["pos"], "stars": c0["stars"], "game": g["id"], "date": g["date"],
                  "team": team, "home": home, "opponent": g["awayTeam"]["slug"] if home else g["homeTeam"]["slug"],
                  "match": f'{g["awayTeam"]["name"]} @ {g["homeTeam"]["name"]}', "competition": "nba", "proj": proj,
                  "avail": "nba", "b2b": model.is_b2b(team, gd), **f5,
                  "bonus": c0["bonus"], "edition": c0["edition"], "n_cards": len(cards[slug]),
                  "cards": [{"slug": c["card"], "ed": c["edition"], "b": c["bonus"]} for c in cards[slug]]}
            # Annahme (Fynn, 01.12.): Wer zuletzt regelmäßig gespielt hat (3 der letzten 5) und eine Sorare-Prognose hat,
            # spielt – Ausfälle prüft man vor der Sperre. Prognose 0 heißt bei Sorare meist „spielt nicht“, und wer
            # zuletzt kaum gespielt hat, behält die gemessene Einsatzchance. Verletzungen unten.
            regular = it["n5"] < 3 or it["k5"] >= 3
            it["pp"] = 1.0 if proj > 0 and regular else model.pp(it["k5"], it["n5"], proj)
            inj = injuries.get(slug) or []
            sus = [x for x in inj if x.get("status") == "SUSPENDED" and
                   (not x.get("expectedEndDate") or gd < ND.parse(x["expectedEndDate"]) + dt.timedelta(days=1))]
            inj = [x for x in inj if x.get("status") != "SUSPENDED"]
            if sus:  # gesperrt -> nie vorschlagen (Ende-Tag sicherheitshalber mitgezählt)
                it["suspension"] = {"comp": "NBA", "until": sus[0].get("expectedEndDate"), "matches": sus[0].get("matches")}
                it["out"], it["pp"] = True, 0.0
            elif inj:
                # expectedEndDate = Ende des US-Tages, bis zu dem er fehlt. Spiele danach: Rückkehr erwartet, aber
                # nicht sicher -> fraglich (Standard: nicht eingeplant). Saison-Aus (OFS) gilt immer.
                i0 = inj[0]
                st_, until = i0.get("status"), i0.get("expectedEndDate")
                applies = until is None or ND.parse(until) >= gd
                info = {"kind": i0.get("kind") or st_, "until": until, "status": st_}
                if st_ == "OFS" or (st_ in OUT_STATUS and applies):
                    it["injury"], it["out"], it["pp"] = info, True, 0.0
                elif st_ in OUT_STATUS:
                    it["injury"], it["doubtful"] = dict(info, back=True), True
                    it["pp"] *= RETURN_FACTOR
                elif applies:
                    it["injury"], it["doubtful"] = info, True
                    it["pp"] *= INJ_FACTOR.get(st_, 0.6)
            # Schalter „fragliche als fit“: wie ein Stammspieler mit normaler Prognose (Verletzung drückt die Prognose)
            it["proj_fit"] = max(proj, it["avg5"] or 0.0)
            it["pp_fit"] = 1.0 if it["proj_fit"] > 0 else model.pp(5, 5, it["proj_fit"])
            it["pm"] = model.blend(proj, it["avgS"], it["nS"])
            it["pm_fit"] = model.blend(it["proj_fit"], it["avgS"], it["nS"])
            items.append(it)
    return items


def team_stats(games):
    """Je Team aus gespielten Spielen (letzte 10): zugelassene Sorare-Punkte der Gegner relativ zum Liga-Schnitt
    (fpa, +0,08 = Gegner holen 8 % mehr), Tempo (Punkte beider Teams), Ergebnisse der letzten 5, Punkte/Gegenpunkte."""
    allowed, total, res, pts = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for g in sorted(games, key=lambda g: g["date"]):
        if g.get("homeScore") is None:
            continue
        h, a = g["homeTeam"]["slug"], g["awayTeam"]["slug"]
        sums = defaultdict(float)
        for p in g["playerGameScores"]:
            t = ((p.get("basketballPlayerGameStats") or {}).get("anyTeam") or {}).get("slug")
            sums[t] += float(p.get("score") or 0)
        allowed[h].append(sums[a])
        allowed[a].append(sums[h])
        for t, f, ag in ((h, g["homeScore"], g["awayScore"]), (a, g["awayScore"], g["homeScore"])):
            total[t].append(f + ag)
            res[t].append("W" if f > ag else "L")
            pts[t].append((f, ag))
    lg = np.mean([x for v in allowed.values() for x in v[-10:]]) if allowed else 1.0
    out = {}
    for t in allowed:
        last = pts[t][-10:]
        out[t] = {"fpa": round(float(np.mean(allowed[t][-10:]) / lg - 1), 3), "pace": round(float(np.mean(total[t][-10:])), 1),
                  "res": "".join(res[t][-5:]), "gf": round(float(np.mean([x for x, _ in last])), 1),
                  "ga": round(float(np.mean([y for _, y in last])), 1)}
    return out


def explain(it, ts, model):
    if it.get("suspension"):
        sp = it["suspension"]
        return [{"key": "suspended" if sp.get("until") else "suspended_open", "comp": sp["comp"], "until": sp.get("until"),
                 "matches": sp.get("matches")}]
    if it.get("injury"):
        inj = it["injury"]
        key = "nba_back" if inj.get("back") else "doubtful" if it.get("doubtful") else "injured"
        return [{"key": key if inj["until"] else key + "_open", "kind": inj["kind"], "until": inj["until"]}]
    r = []
    if it["n5"] >= 3:
        r.append({"key": "nba_played", "n": it["k5"], "m": it["n5"]})
    if it.get("b2b"):
        pct = round((1 - model.b2b) * 100)
        r.append({"key": "b2b", "pct": pct} if pct >= 3 else {"key": "b2b_small"})
    opp = (ts.get(it.get("opponent")) or {}).get("fpa")
    if opp is not None and opp >= 0.04:
        r.append({"key": "nba_opp_soft", "pct": round(opp * 100)})
    elif opp is not None and opp <= -0.04:
        r.append({"key": "nba_opp_tough", "pct": round(-opp * 100)})
    if it.get("avg5") is not None and it["proj"] > 0:
        if it["proj"] >= it["avg5"] * 1.15:
            r.append({"key": "nba_proj_up", "proj": round(it["proj"], 1), "avg": round(it["avg5"], 1)})
        elif it["avg5"] >= it["proj"] * 1.15:
            r.append({"key": "good_form", "avg": round(it["avg5"], 1)})
        elif it["avg5"] <= it["proj"] * 0.8:
            r.append({"key": "weak_form", "avg": round(it["avg5"], 1)})
    r.append({"key": "home" if it.get("home") else "away"})
    return r[:3]


# ---------------------------------------------------------------- Lauf je Manager
def write_result(out_dir, result):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f)
    return result


def run(user=U.DEFAULT, shared=None, offline=False, n_opt=12000, n_eval=24000):
    t_run = time.time()
    shared = {} if shared is None else shared
    udir = os.path.join(U.user_dir(user), "nba")
    os.makedirs(udir, exist_ok=True)
    out_dir = os.path.join(udir, "output")
    inputs_path = os.path.join(udir, "live_inputs.json")
    if offline:
        with open(inputs_path) as f:
            inp = json.load(f)
        ts = dt.datetime.fromisoformat(inp["time"])
        set_info, board, lineups, games, injuries = inp["set"], inp["board"], inp["lineups"], inp["games"], inp["injuries"]
        nickname = inp.get("nickname") or user
        cards = fetch_cards(set_info["slug"], udir, user, max_age_h=10 ** 6)
    else:
        if "injuries" not in shared:  # einmal je Lauf für alle Manager; erst nach vollständigem Abruf eintragen
            ts0, set0, games0 = ND.now_utc(), ND.q(ND.Q_SET)["cardSet"]["currentSet"], fetch_upcoming()
            inj0 = fetch_injuries({p["anyPlayer"]["slug"] for g in games0 for p in g["playerGameScores"]})
            shared.update({"ts": ts0, "set": set0, "games": games0, "injuries": inj0})
        ts, set_info, games, injuries = shared["ts"], shared["set"], shared["games"], shared["injuries"]
        try:
            ud = ND.q(Q_BOARD, {"u": user})["user"]
        except sorare.SorareError:
            ud = None
        if not ud or not ud.get("setBoard"):
            return write_result(out_dir, {"time": ts.isoformat(), "note": "unknown_user", "sport": "nba",
                                          "user": {"slug": user, "nickname": user}})
        nickname = ud.get("nickname") or user
        board = ud["setBoard"]
        cards = fetch_cards(set_info["slug"], udir, user)
        cur0 = next((s for s in sorted(board["steps"], key=lambda s: s["level"]) if s["state"] != "CLAIMED"), None)
        lineups = []
        if cur0:
            lineups = ND.q(Q_LINEUPS, {"u": user, "id": cur0["id"]})["user"]["step"]["myTask"]["taskLineups"]
        with open(inputs_path, "w") as f:
            json.dump({"time": ts.isoformat(), "set": set_info, "board": board, "lineups": lineups, "games": games,
                       "injuries": injuries, "nickname": nickname}, f)
    user_info = {"slug": user, "nickname": nickname}
    steps = sorted(board["steps"], key=lambda s: s["level"])
    cur = next((s for s in steps if s["state"] != "CLAIMED"), None)
    star_cap, cap_src, cap_all = star_cap_from_board(steps)
    print(f"NBA {user}: Sterne-Limit {star_cap} ({cap_src}{', Stufen ' + str(cap_all) if len(cap_all) > 1 else ''})", flush=True)

    if "model" not in shared:
        played = ND.load_played()
        shared["model"] = NBAModel().fit(played)
        shared["tstats"] = team_stats(played)
        m = shared["model"]
        print(f"NBA-Modell: {m.n_games} Spiele, rho {m.rho_raw:.3f}, Back-to-back {m.b2b:.3f} "
              f"(roh {m.b2b_raw:.3f}, n {m.b2b_n})", flush=True)
    model, tstats = shared["model"], shared["tstats"]
    for g in games:  # kommende Spiele zählen für Back-to-back mit
        for t in (g["homeTeam"]["slug"], g["awayTeam"]["slug"]):
            model.team_days[t].add(ND.parse(g["date"]).astimezone(ET).date())

    items = build_items(model, games, cards, injuries)
    if not items:
        return write_result(out_dir, {"time": ts.isoformat(), "note": "no_items", "sport": "nba", "user": user_info})

    bonus = np.array([it["bonus"] for it in items], dtype=np.float32)
    raw_opt, raw_eval = simulate(model, items, n_opt, 21), simulate(model, items, n_eval, 22)
    raw_opt_d = simulate(model, items, n_opt, 21, True, base=raw_opt)
    raw_eval_d = simulate(model, items, n_eval, 22, True, base=raw_eval)
    if os.environ.get("SETOPT_EVAL_DUMP"):  # nur zum Prüfen (check): Bewertungs-Szenarien speichern, Rechnung läuft weiter
        import pickle
        with open(os.environ["SETOPT_EVAL_DUMP"], "wb") as f:
            pickle.dump({"items": items, "raw_eval": raw_eval, "raw_eval_d": raw_eval_d}, f)
    for j, it in enumerate(items):
        col = raw_eval[:, j] * (1 + bonus[j])
        it.update({"mean": round(float(col.mean()), 1), "p10": round(float(np.quantile(col, 0.1)), 1),
                   "p90": round(float(np.quantile(col, 0.9)), 1), "p_play": round(it["pp"], 3),
                   "p100": round(float(np.mean(raw_eval[:, j] >= 50)), 4)})  # NBA: Chance auf 50+ Rohpunkte
        if it.get("doubtful"):
            cd = raw_eval_d[:, j] * (1 + bonus[j])
            it.update({"mean_fit": round(float(cd.mean()), 1), "p_play_fit": round(it["pp_fit"], 3),
                       "p100_fit": round(float(np.mean(raw_eval_d[:, j] >= 50)), 4)})
        it["why"] = explain(it, tstats, model)

    # Karten in laufenden Aufstellungen (erstes Spiel begonnen) sind für dasselbe Spiel belegt. Gesetzte, aber noch
    # nicht gestartete Aufstellungen kann man ändern – sie blockieren keine Karten (Fynn, 30.11.).
    used_cards = defaultdict(set)
    for lu in lineups:
        if lu["aasmState"] in RUN.DONE_STATES or not RUN.lineup_started(lu, ts):
            continue
        for a in lu["taskAppearances"]:
            if a.get("game"):
                used_cards[(a["anyPlayer"]["slug"], a["game"]["id"])].add((a.get("anyCard") or {}).get("slug"))
    card_free = {}
    for it in items:
        key = (it["player"], it["game"])
        it["free_cards"] = [c for c in it["cards"] if c["slug"] not in used_cards[key]] or it["cards"]
        card_free[key] = 0 if it.get("out") else len(it["cards"]) - len(used_cards[key] & {c["slug"] for c in it["cards"]})
    doubtful_keys = {(it["player"], it["game"]) for it in items if it.get("doubtful")}

    # Fokus: aktuelle Stufe, solange man dort noch etwas stellen oder ändern kann – freie Leben plus gesetzte,
    # noch nicht gestartete Aufstellungen (die lassen sich bis zum ersten Spiel ändern; Fynn 01.12.: „gesetzte
    # Aufstellung 23 %, bestes Team 13 %“ – vorher galten die Vorschläge dann schon dem Neustart).
    # Sonst Neustart nach dem letzten Spiel der laufenden Aufstellungen.
    targets = [s["target"] for s in steps] or TARGETS
    remaining = cur["remainingLineupsCount"] if cur else 0
    idx_of = {(it["player"], it["game"]): j for j, it in enumerate(items)}
    editable = [lu for lu in lineups if lu["aasmState"] not in RUN.DONE_STATES and not RUN.lineup_started(lu, ts)]
    edit_starts = []
    for lu in editable:  # als Startlösungen für die Suche -> Vorschlag nie schlechter als eine gesetzte Aufstellung
        js = [idx_of.get((a["anyPlayer"]["slug"], (a.get("game") or {}).get("id"))) for a in lu["taskAppearances"]]
        if len(js) == 5 and None not in js:
            edit_starts.append(js)
    open_lives = remaining + len(editable) if cur else 0
    if cur and open_lives > 0:
        focus_target, focus = cur["target"], {"key": "focus_current", "level": cur["level"] + 1, "lives": open_lives,
                                              "free": remaining, "edit": len(editable)}
    else:
        focus_target, focus = steps[0]["target"], {"key": "focus_after_reset", "level": 1}
    earliest = ts
    if cur and open_lives == 0:
        last = [ND.parse(a["game"]["date"]) for lu in lineups if lu["aasmState"] not in ("FAILED", "CANCELLED")
                for a in lu["taskAppearances"] if a.get("game")]
        if last:
            earliest = max(earliest, max(last) + NEXT_STEP_GAP)
    focus["from"] = earliest.isoformat()

    # Nacht-Fenster von–bis (US-Datum); gleiche Spielmengen werden nur einmal gerechnet
    it_dt = [ND.parse(it["date"]) for it in items]
    days = sorted({d.astimezone(ET).date() for d in it_dt if d >= earliest})
    windows = [(f"{a}_{b}", max(earliest, dt.datetime(a.year, a.month, a.day, tzinfo=ET)),
                dt.datetime(b.year, b.month, b.day, 23, 59, 59, tzinfo=ET)) for i, a in enumerate(days) for b in days[i:]]
    st_opt, st_eval, st_opt_d, st_eval_d = col_stats(raw_opt), col_stats(raw_eval), col_stats(raw_opt_d), col_stats(raw_eval_d)
    sets, set_idx, plan_w, jobs = [], {}, {}, []

    def sid(fs):
        if fs not in set_idx:
            set_idx[fs] = len(sets)
            sets.append(fs)
        return set_idx[fs]
    for key, w0, w1 in windows:
        usable = frozenset((it["player"], it["game"]) for it, d in zip(items, it_dt) if w0 <= d <= w1)
        plan_w[key] = (sid(usable - doubtful_keys), sid(usable) if usable & doubtful_keys else None)
    for T in targets:
        for i0, i1 in plan_w.values():
            jobs.append((T, "n", i0))
            if i1 is not None:
                jobs.append((T, "d", i1))
    jobs = list(dict.fromkeys(jobs))
    t_s = time.time()
    res = all_suggestions({"sets": sets, "card_free": card_free, "items": items, "bonus": bonus, "n_opt": n_opt,
                           "n_eval": n_eval, "n": (raw_opt, raw_eval, st_opt, st_eval),
                           "d": (raw_opt_d, raw_eval_d, st_opt_d, st_eval_d), "extra": edit_starts,
                           "cap": star_cap}, jobs)
    print(f"NBA {user}: {len(items)} Spieler-Spiele, {len(windows)} Fenster, {len(jobs)} Vorschlags-Rechnungen "
          f"in {time.time() - t_s:.0f} s", flush=True)
    suggestions = {str(T): {k: res[(T, "n", i0)] for k, (i0, _) in plan_w.items()} for T in targets}
    variants = {str(T): {k: (res[(T, "d", i1)] if i1 is not None else res[(T, "n", i0)]) for k, (i0, i1) in plan_w.items()}
                for T in targets}
    # nie schlechter als erlaubte Lösungen aus kleineren Fenstern bzw. ohne fragliche (Suche ist eine Heuristik)
    suggestions, variants, n_fix = CONS.consistent(suggestions, variants)
    print(f"NBA {user}: {n_fix} Vorschläge durch bessere erlaubte Lösungen ersetzt", flush=True)

    # Perfect Run (gleicher Planer wie Fußball, NBA-Abstand und Nächte nach US-Datum)
    start_stage, start_lives = (cur["level"] + 1, open_lives) if (cur and open_lives > 0) else (1, MAX_LINEUPS)
    try:
        perfect = perfect_run.plan({"items": items, "it_dt": it_dt, "card_free": card_free, "raw_opt": raw_opt,
                                    "raw_eval": raw_eval, "st_opt": st_opt, "st_eval": st_eval, "bonus": bonus,
                                    "n_opt": n_opt, "n_eval": n_eval, "suggest": functools.partial(suggest, cap=star_cap),
                                    "gap": NEXT_STEP_GAP,
                                    "berlin": ET, "targets": targets, "start_time": earliest, "start_stage": start_stage,
                                    "start_lives": start_lives, "days": days})
        print("NBA Perfect Run:", perfect and perfect["stats"], flush=True)
    except Exception as e:
        print("NBA Perfect Run Fehler:", repr(e)[:300], flush=True)
        perfect = None

    # Laufende Aufstellungen: Live-Chance
    item_index = {(it["player"], it["game"]): j for j, it in enumerate(items)}
    live_proj = RUN.projections(games)  # für Spieler in Spielen, die schon laufen
    card_lookup = {c["card"]: c for lst in cards.values() for c in lst}
    rng_live = np.random.default_rng(7)
    my_lineups, oks, oks_d = [], [], []
    for lu in lineups:
        if lu["aasmState"] in ("FAILED", "CANCELLED") or not cur:
            continue
        T = cur["target"]
        fixed, open_idx, open_mult, cards_l, live = 0.0, [], [], [], []
        for a in sorted(lu["taskAppearances"], key=lambda a: a["index"]):
            key = (a["anyPlayer"]["slug"], (a.get("game") or {}).get("id"))
            entry = {"slot": SLOT, "player": a["anyPlayer"]["slug"], "name": a["anyPlayer"]["displayName"], "captain": False,
                     "mult": a["bonus"], "status": a["scoreStatus"], "score": a["score"], "date": (a.get("game") or {}).get("date"),
                     "card": (a.get("anyCard") or {}).get("slug"),
                     "edition": card_lookup.get((a.get("anyCard") or {}).get("slug"), {}).get("edition")}
            if a["scoreStatus"] in ("FINAL", "REVIEWING", "DID_NOT_PLAY"):
                fixed += a["score"] or 0.0
            elif key in item_index:
                open_idx.append(item_index[key])
                open_mult.append(a["bonus"])
                entry["item"] = item_index[key]
            else:  # Spiel läuft schon: Zwischenstand + Restpunkte bis zur Schlusssirene
                fixed += a["score"] or 0.0
                pj, kick = live_proj.get(key, (0.0, entry["date"]))
                rf = RUN.remaining_frac(kick, ts, RUN.NBA_MIN) if kick else 0.0
                if rf > 0:
                    live.append((pj, rf, a["bonus"]))
                    entry["live"] = round(1 - rf, 2)
            cards_l.append(entry)
        need = T - fixed
        # zweite Rechnung „fragliche als fit“ (gleiche Szenarien, nur fragliche Spieler mit vollen Werten) für den Regler
        n_ev = raw_eval.shape[0]
        live_tot = np.zeros(n_ev)
        for pj, rf, m in live:
            live_tot += RUN.remaining_samples(pj, rf, n_ev, rng_live, RUN.NBA_CV) * m
        if open_idx or live:
            tot, tot_d = live_tot.copy(), live_tot.copy()
            for j, m in zip(open_idx, open_mult):
                tot += raw_eval[:, j] * m
                tot_d += raw_eval_d[:, j] * m
            ok, ok_d = tot >= need, tot_d >= need
        else:
            ok = ok_d = np.full(n_ev, fixed >= T)
        p, p_fit = float(np.mean(ok)), float(np.mean(ok_d))
        oks.append(ok)
        oks_d.append(ok_d)
        max_possible = fixed + sum(MAX_SCORE * m for m in open_mult) + sum(MAX_SCORE * m for _, _, m in live)
        # „updatable“ der API gilt für den (anonymen) Abrufer -> selbst bestimmen: änderbar bis zum ersten Spiel
        dates = [ND.parse(c["date"]) for c in cards_l if c["date"]]
        first = min(dates) if dates else None
        # Sterne der Aufstellung (Karte bzw. Spieler); über dem Limit (z. B. noch im Event mit 17 gestellt) -> Warnung
        st_l = [card_lookup.get(c["card"], {}).get("stars", items[c["item"]]["stars"] if "item" in c else None)
                for c in cards_l]
        stars_sum = round(float(sum(st_l)), 1) if st_l and None not in st_l else None
        editable = bool(first and first > ts)
        my_lineups.append({"id": lu["id"], "state": lu["aasmState"], "updatable": editable, "target": T,
                           "first": first.isoformat() if first else None, "stars": stars_sum,
                           "over_cap": bool(editable and stars_sum is not None and stars_sum > star_cap + 1e-9),
                           "points": round(fixed, 2), "need": round(max(need, 0), 2), "p": round(p, 4), "p_fit": round(p_fit, 4),
                           "impossible": max_possible < T, "players": cards_l, "swaps": []})

    # Meldungen: Verletzungen bei beobachteten Spieler-Spielen (eigene änderbare Aufstellungen, Vorschläge fürs Fokus-Ziel)
    watch = set()
    for l in my_lineups:
        if l["updatable"]:
            watch |= {(items[c["item"]]["player"], items[c["item"]]["game"]) for c in l["players"] if "item" in c}
    for sg in suggestions.get(str(focus_target), {}).values():
        for l in sg["lineups"]:
            watch |= {(items[pl["item"]]["player"], items[pl["item"]]["game"]) for pl in l["players"]}
    notes_path = os.path.join(udir, "notifications.json")
    old_notes = json.load(open(notes_path)) if os.path.exists(notes_path) else []
    seen = {(n["key"], n["player"], n.get("date")) for n in old_notes}
    for it in items:
        if (it["player"], it["game"]) in watch and it.get("suspension"):
            sp = it["suspension"]
            n = {"key": "note_suspended" if sp.get("until") else "note_suspended_open", "player": it["name"],
                 "match": it["match"], "date": it["date"], "comp": sp["comp"], "until": sp.get("until"), "time": ts.isoformat()}
            if (n["key"], n["player"], n["date"]) not in seen:
                old_notes.append(n)
            continue
        if (it["player"], it["game"]) in watch and it.get("injury"):
            key = "note_back" if it["injury"].get("back") else "note_doubtful" if it.get("doubtful") else "note_injured"
            n = {"key": key if it["injury"]["until"] else key + "_open", "player": it["name"], "match": it["match"],
                 "date": it["date"], "kind": it["injury"]["kind"], "until": it["injury"]["until"], "time": ts.isoformat()}
            if (n["key"], n["player"], n["date"]) not in seen:
                old_notes.append(n)
    for k, l in enumerate(my_lineups):  # gesetzte, änderbare Aufstellung über dem Sterne-Limit
        if l.get("over_cap"):
            n = {"key": "note_over_cap", "player": l["id"], "lineup": k + 1, "stars": l["stars"], "cap": star_cap,
                 "date": l["first"], "time": ts.isoformat()}
            if (n["key"], n["player"], n["date"]) not in seen:
                old_notes.append(n)
    with open(notes_path, "w") as f:
        json.dump(old_notes[-100:], f)

    # Top-Matchups (eigene Daten) und Verletzungsradar
    by_team_game = defaultdict(list)
    for j, it in enumerate(items):
        if not it.get("out"):
            by_team_game[(it["game"], it["team"])].append(j)
    names = {p["anyPlayer"]["slug"]: p["anyPlayer"]["displayName"] for g in games for p in g["playerGameScores"]}
    matchups, radar = [], []
    for g in games:
        if g["statusTyped"] != "scheduled":
            continue
        gd = ND.parse(g["date"])
        sides = {}
        for side, other in (("home", "away"), ("away", "home")):
            t, o = g[f"{side}Team"], g[f"{other}Team"]
            s_t, s_o = tstats.get(t["slug"], {}), tstats.get(o["slug"], {})
            mine = sorted(by_team_game.get((g["id"], t["slug"]), []), key=lambda j: -items[j]["mean"])[:3]
            sides[side] = {"slug": t["slug"], "name": t["name"], "soft": s_o.get("fpa"),
                           "pace": round((s_t["pace"] + s_o["pace"]) / 2, 1) if s_t and s_o else None,
                           "form": {"res": s_t["res"], "gf": s_t["gf"], "ga": s_t["ga"]} if s_t else None,
                           "b2b": model.is_b2b(t["slug"], gd), "cards": mine,
                           "mine": round(sum(items[j]["mean"] for j in mine), 1)}
            # Radar: Spieler des Teams, die zuletzt gespielt haben (Ø >= 15) und jetzt verletzt/fraglich sind,
            # und welche deiner Spieler laut Sorare-Prognose davon profitieren (Prognose >= 15 % über ihrem Schnitt)
            outs = []
            for p in g["playerGameScores"]:
                s = p["anyPlayer"]["slug"]
                if ((p.get("basketballPlayerGameStats") or {}).get("anyTeam") or {}).get("slug") != t["slug"]:
                    continue
                inj = injuries.get(s) or []
                if not inj or inj[0].get("status") == "OFS":  # Saison-Aus ist in den Prognosen längst eingepreist
                    continue
                until = inj[0].get("expectedEndDate")
                if until and ND.parse(until) < gd:  # zu diesem Spiel zurück erwartet
                    continue
                avg = form(model.hist.get(s, []))["avg5"]
                if avg and avg >= 15:
                    outs.append({"name": names.get(s, s), "status": inj[0].get("status"), "avg": round(avg, 1)})
            if outs:
                ups = sorted([j for j in by_team_game.get((g["id"], t["slug"]), [])  # nur spürbare Sprünge
                              if items[j].get("avg5") and items[j]["proj"] >= 12 and items[j]["proj"] >= 1.15 * items[j]["avg5"]
                              and items[j]["proj"] - items[j]["avg5"] >= 4],
                             key=lambda j: -(items[j]["proj"] / items[j]["avg5"]))[:3]
                radar.append({"game": g["id"], "date": g["date"], "team": t["name"], "opp": o["name"],
                              "out": sorted(outs, key=lambda x: -x["avg"])[:4],
                              "up": [{"item": j, "pct": round((items[j]["proj"] / items[j]["avg5"] - 1) * 100)} for j in ups]})
        matchups.append({"game": g["id"], "date": g["date"], "comp": "NBA", "home": sides["home"], "away": sides["away"]})
    radar.sort(key=lambda r: (r["date"], -len(r["up"]), -sum(x["avg"] for x in r["out"])))

    # Nacht-Planer: je US-Spieltag Spiele, erstes/letztes Tip-off, Teams im Back-to-back, eigene Spieler
    nights = {}
    for g in games:
        if g["statusTyped"] != "scheduled":
            continue
        gd = ND.parse(g["date"])
        n = nights.setdefault(str(gd.astimezone(ET).date()), {"games": 0, "first": g["date"], "last": g["date"], "b2b": [], "mine": set()})
        n["games"] += 1
        n["first"], n["last"] = min(n["first"], g["date"]), max(n["last"], g["date"])
        n["b2b"] += [g[s]["name"] for s in ("homeTeam", "awayTeam") if model.is_b2b(g[s]["slug"], gd)]
    for it, d in zip(items, it_dt):
        if not it.get("out") and str(d.astimezone(ET).date()) in nights:
            nights[str(d.astimezone(ET).date())]["mine"].add(it["player"])
    for n in nights.values():
        n["mine"] = len(n["mine"])

    result = {"time": ts.isoformat(), "sport": "nba", "set": set_info, "user": user_info, "star_cap": star_cap,
              "gap_min": int(NEXT_STEP_GAP.total_seconds() // 60),
              "board": {"steps": [{"level": s["level"] + 1, "target": s["target"], "state": s["state"]} for s in steps],
                        "current": ({"level": cur["level"] + 1, "target": cur["target"], "remaining": remaining,
                                     "pending": cur["pendingLineupsCount"], "locked": cur["lockedLineupsCount"],
                               "max": cur.get("maxLineupsCount") or 4} if cur else None)},
              "focus": {"target": focus_target, **focus},
              "items": [{k: v for k, v in it.items() if k not in ("team", "opponent", "cards", "free_cards")} for it in items],
              "suggestions": suggestions, "suggestions_with_doubtful": variants, "my_lineups": my_lineups,
              "my_any": round(float(np.mean(np.any(oks, axis=0))), 4) if oks else None,
              "my_any_fit": round(float(np.mean(np.any(oks_d, axis=0))), 4) if oks_d else None,
              "notifications": old_notes[-50:], "days": [str(d) for d in days], "matchups": matchups, "radar": radar,
              "nights": nights,
              "perfect": perfect, "model": {"games": model.n_games, "rho": round(model.rho_raw, 3), "b2b": round(model.b2b, 3),
                                            "b2b_raw": round(model.b2b_raw, 3), "b2b_n": model.b2b_n}}
    write_result(out_dir, result)
    if not offline and days:  # nur geänderte Vorhersagen anhängen (predlog)
        full = f"{days[0]}_{days[-1]}"
        entries = [{"time": ts.isoformat(), "target": int(T), "window": full, "rank": k + 1, "p": l["p"],
                    "players": [{"player": items[p["item"]]["player"], "game": items[p["item"]]["game"],
                                 "mult": round(1 + p["card"]["b"], 3)} for p in l["players"]]}
                   for T, by_win in suggestions.items() for k, l in enumerate(by_win.get(full, {}).get("lineups", []))]
        predlog.append(os.path.join(udir, "predictions_log.jsonl"), entries)
    print(f"NBA {user}: fertig in {time.time() - t_run:.0f} s", flush=True)
    return result


# ---------------------------------------------------------------- Backtest
def backtest(user=U.DEFAULT, min_nights=7, n_opt=6000, n_eval=12000):
    """Für jede vergangene Nacht (ab der 8.): Modell nur mit früheren Spielen, beste Aufstellungen aus den Karten des
    Managers für jedes Ziel; vorhergesagte Chance gegen echtes Ergebnis. Ergebnis: data/nba/backtest.json.
    Ohne Verletzungsdaten von damals (Ausfälle zählen voll gegen das Modell) und mit geschätzten damaligen Sternen."""
    games = ND.load_played()
    nights = defaultdict(list)
    for g in games:
        nights[ND.parse(g["date"]).astimezone(ET).date()].append(g)
    days = sorted(nights)
    set_info = ND.q(ND.Q_SET)["cardSet"]["currentSet"]
    udir = os.path.join(U.user_dir(user), "nba")
    os.makedirs(udir, exist_ok=True)
    cards = fetch_cards(set_info["slug"], udir, user)
    log = []
    for d in days[min_nights:]:
        t_first = min(ND.parse(g["date"]) for g in nights[d])
        model = NBAModel().fit([g for g in games if ND.parse(g["date"]) < t_first])
        for g in nights[d]:
            for t in (g["homeTeam"]["slug"], g["awayTeam"]["slug"]):
                model.team_days[t].add(d)
        items = build_items(model, nights[d], cards, {}, scheduled_only=False)
        if len(items) < 5:
            continue
        # Sterne von damals schätzen: Die heutigen Sterne folgen dem Saisonschnitt (Stufe ≈ (Schnitt − 1,5) / 10,
        # 78 % Treffer) und enthielten sonst schon das Ergebnis dieser Nacht.
        for it in items:
            if it["nS"] >= 5 and it["avgS"] is not None:
                it["stars"] = float(np.clip(np.round(2 * (it["avgS"] - 1.5) / 10) / 2, 1, 5))
        actual = {(p["anyPlayer"]["slug"], g["id"]): float(p.get("score") or 0) for g in nights[d] for p in g["playerGameScores"]}
        for it in items:
            it["free_cards"] = it["cards"]
        free = {(it["player"], it["game"]): len(it["cards"]) for it in items}
        bonus = np.array([it["bonus"] for it in items], dtype=np.float32)
        ro, re_ = simulate(model, items, n_opt, 31), simulate(model, items, n_eval, 32)
        so, se = col_stats(ro), col_stats(re_)
        for T in TARGETS:
            sg = suggest(ro, re_, so, se, bonus, items, T, free, n_opt, n_eval, with_alts=False)
            hit_any = False
            for k, l in enumerate(sg["lineups"]):
                tot = sum(actual.get((items[p["item"]]["player"], items[p["item"]]["game"]), 0.0) * (1 + p["card"]["b"])
                          for p in l["players"])
                hit_any |= tot >= T
                log.append({"night": str(d), "target": T, "rank": k + 1, "p": l["p"], "pa": l["p_any_so_far"],
                            "mean": l["mean"], "actual": round(tot, 1), "hit": tot >= T, "hit_any": hit_any})
        print("Backtest", d, len(items), "Spieler-Spiele", flush=True)

    def summary(sel, pkey, hkey):
        if not sel:
            return {"n": 0}
        pr_, hi = np.array([x[pkey] for x in sel]), np.array([x[hkey] for x in sel], dtype=float)
        by_t = {str(T): {"n": int(sum(1 for x in sel if x["target"] == T)),
                         "vorhergesagt": round(float(np.mean([x[pkey] for x in sel if x["target"] == T])), 3),
                         "geschafft": round(float(np.mean([x[hkey] for x in sel if x["target"] == T])), 3)}
                for T in TARGETS if any(x["target"] == T for x in sel)}
        cal = []
        for lo, hi_ in ((0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)):
            m = (pr_ >= lo) & (pr_ < hi_)
            if m.any():
                cal.append({"von": lo, "bis": min(hi_, 1), "n": int(m.sum()), "vorhergesagt": round(float(pr_[m].mean()), 3),
                            "eingetreten": round(float(hi[m].mean()), 3)})
        return {"n": len(sel), "mittl_vorhergesagt": round(float(pr_.mean()), 3), "geschafft_anteil": round(float(hi.mean()), 3),
                "brier": round(float(np.mean((pr_ - hi) ** 2)), 4), "kalibrierung": cal, "je_ziel": by_t}
    last_rank = {}
    for x in log:
        last_rank[(x["night"], x["target"])] = x
    res = {"manager": user, "zeitraum": [str(days[min_nights]), str(days[-1])] if len(days) > min_nights else None,
           "aufstellungen": {"1": summary([x for x in log if x["rank"] == 1], "p", "hit"),
                             "mind. eine von 4": summary(list(last_rank.values()), "pa", "hit_any")},
           "log": log}
    os.makedirs(os.path.join(BASE, "data", "nba"), exist_ok=True)
    with open(os.path.join(BASE, "data", "nba", "backtest.json"), "w") as f:
        json.dump(res, f)
    print(json.dumps(res["aufstellungen"], indent=1)[:3000])
    return res


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--backtest" in sys.argv:
        backtest(*(args[:1] or [U.DEFAULT]))
        sys.exit(0)
    names = args or U.load_users()
    shared, ok = {}, 0
    for name in names:
        try:
            r = run(name, shared, offline="--offline" in sys.argv)
            ok += 1
            print("NBA", name, json.dumps({k: r.get(k) for k in ("time", "note", "focus")}, default=str)[:300], flush=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("NBA Fehler bei", name, repr(e)[:500], flush=True)
    sys.exit(0 if ok else 1)
