"""Laufende Aufstellungen, deren Spiele schon begonnen haben (Fußball und NBA).

Problem vorher: Ein Spieler in einem laufenden Spiel zählte mit seinem Zwischenstand, als wäre das Spiel vorbei.
Die Live-Chance war dann zu niedrig, und „nicht mehr erreichbar“ konnte mitten im Spiel fälschlich erscheinen.
Jetzt: Zwischenstand + Restpunkte. Restpunkte = Prognose × restlicher Anteil der Spielzeit (nach der Uhr),
mit Streuung (Gamma-Verteilung, Variationskoeffizient aus den Daten grob: Fußball 0,7, NBA 0,45).
"""
import datetime as dt

import numpy as np

FOOTBALL_MIN, FOOTBALL_CV = 115, 0.7   # Anpfiff bis Abpfiff inkl. Pause und Nachspielzeit
NBA_MIN, NBA_CV = 150, 0.45             # Tip-off bis Schlusssirene inkl. Pausen


def _parse(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


DONE_STATES = ("FAILED", "SUCCEEDED", "CANCELLED", "COMPLETED")


def lineup_started(lu, now):
    """Hat das erste Spiel einer gesetzten Aufstellung schon begonnen? Erst dann ist sie gesperrt und ihre Karten
    sind für ihre Spiele belegt. Vorher kann man sie noch ändern – dann blockiert sie keine Karten (Wunsch Fynn, 30.11.)."""
    dates = [_parse(a["game"]["date"]) for a in lu["taskAppearances"] if a.get("game") and a["game"].get("date")]
    return bool(dates) and min(dates) <= now


def projections(games):
    """(Spieler, Spiel) -> (Sorare-Prognose, Anstoß) für alle abgerufenen Spiele."""
    out = {}
    for g in games:
        for p in g.get("playerGameScores") or []:
            out[(p["anyPlayer"]["slug"], g["id"])] = (float(p.get("projectedScore") or 0), g["date"])
    return out


def remaining_frac(kickoff_iso, now, total_min):
    """Anteil der Spielzeit, der noch aussteht (1 = noch nicht begonnen, 0 = vorbei)."""
    elapsed = (now - _parse(kickoff_iso)).total_seconds() / 60
    return float(np.clip(1 - elapsed / total_min, 0.0, 1.0))


def remaining_samples(proj, rf, n, rng, cv):
    """Restpunkte (ohne Bonus) als Stichprobe der Größe n."""
    m = max(proj, 0.0) * rf
    if m <= 0.05:
        return np.zeros(n)
    k = 1.0 / cv ** 2
    return rng.gamma(k, m / k, n)
