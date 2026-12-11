"""Zusammenhang der Punkte im selben Fußballspiel messen (Grundlage für model.GAME_CORR).

Für alle gespeicherten Spiele (data/games) und Spieler ab MIN_MINS Minuten: Rangkorrelation (Spearman) der
Abweichung von der Prognose (Punkte / Prognose) je Positionspaar, getrennt nach Mitspielern („M“) und Gegnern („G“).
Umgerechnet auf die Gauß-Copula der Simulation: ρ = 2·sin(π·ρs/6). Aufruf: python3 measure_corr.py [MIN_MINS]
Ausgabe: Tabelle zum Vergleich und die Zeilen für GAME_CORR (zum Übernehmen in model.py).
Erste Messung 11.12.2026: 710 Spiele, ab 60 Minuten (Fynn: „Cásseres und Tengstedt in Kombi besser als Valera
gegen Salas“).
"""
import glob
import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

BASE = os.path.dirname(os.path.abspath(__file__))
POS = ["Goalkeeper", "Defender", "Midfielder", "Forward"]
SH = {"Goalkeeper": "TW", "Defender": "ABW", "Midfielder": "MIT", "Forward": "STU"}


def main(min_mins=60):
    pairs, n_games = {}, 0
    for f in glob.glob(os.path.join(BASE, "data", "games", "*.json")):
        with open(f) as fh:
            g = json.load(fh)
        ps = []
        for p in g.get("playerGameScores") or []:
            st = p.get("anyPlayerGameStats") or {}
            proj = p.get("projectedScore") or (p.get("projection") or {}).get("score")
            if p.get("scoreStatus") != "FINAL" or (st.get("minsPlayed") or 0) < min_mins or not proj or proj <= 0:
                continue
            if p.get("positionTyped") not in POS or not (st.get("anyTeam") or {}).get("slug"):
                continue
            ps.append((p["positionTyped"], st["anyTeam"]["slug"], p["score"] / proj))
        if len(ps) < 4:
            continue
        n_games += 1
        for a, b in itertools.combinations(ps, 2):
            x, y = (a, b) if POS.index(a[0]) <= POS.index(b[0]) else (b, a)
            key = ("M" if a[1] == b[1] else "G", x[0], y[0])
            pairs.setdefault(key, []).append((x[2], y[2]))
    print(f"{n_games} Spiele, Spieler ab {min_mins} Min.")
    lines = []
    for key in sorted(pairs):
        v = np.array(pairs[key])
        rs = spearmanr(v[:, 0], v[:, 1]).statistic
        lat = 2 * np.sin(np.pi * rs / 6)
        who = "Mitspieler" if key[0] == "M" else "Gegner    "
        print(f"{who} {SH[key[1]]:>3}×{SH[key[2]]:<3}  Spearman {rs:+.3f}  -> Copula {lat:+.3f}  (n={len(v)})")
        lines.append(f'    ("{key[0]}", "{key[1]}", "{key[2]}"): {lat:+.2f},')
    print("\nGAME_CORR = {\n" + "\n".join(lines) + "\n}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
