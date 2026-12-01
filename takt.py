"""Takt der Läufe (Fynn, 01.12.: „Abstand zwischen den Läufen kleiner“).

GitHub startet geplante Läufe unzuverlässig (am 01.12. nur etwa alle 1–2,5 Stunden statt alle 30 Minuten).
Deshalb stößt jeder Lauf am Ende selbst den nächsten an (Job „weiter“ in .github/workflows/update.yml).
Dieses Skript bestimmt, wann der nächste Lauf starten soll (gerechnet ab dem Start dieses Laufs):
- Rund um Spiele (2 Stunden vor Anstoß bis 2,5 Stunden danach): alle 20 Minuten – dann kommen Startelf,
  Ausfälle und Sperren, und die Glocke soll rechtzeitig melden, wer auf der Bank sitzt.
- Sonst stündlich, aber spätestens 2 Stunden vor dem nächsten Anstoß wieder im 20-Minuten-Takt.
Gibt „wait=<Sekunden>“ für $GITHUB_OUTPUT aus; Umgebungsvariable T0 = Startzeit des Laufs (Unix-Sekunden)."""
import datetime as dt
import glob
import json
import os
import sys

BUSY = dt.timedelta(minutes=20)
QUIET = dt.timedelta(minutes=60)
BEFORE = dt.timedelta(hours=2)
AFTER = dt.timedelta(hours=2, minutes=30)


def kickoffs():
    """Anstoßzeiten aller Spieler-Spiele aller Manager (Fußball und NBA) aus den Ergebnissen dieses Laufs."""
    out = set()
    for f in glob.glob("data/users/*/output/result.json") + glob.glob("data/users/*/nba/output/result.json"):
        try:
            r = json.load(open(f))
            # kommende Spiele (items) und Spiele der gesetzten/laufenden Aufstellungen (auch schon begonnene)
            dates = [it.get("date") for it in r.get("items", [])]
            dates += [pl.get("date") for lu in r.get("my_lineups", []) for pl in lu.get("players", [])]
            for d in dates:
                if d:
                    out.add(dt.datetime.fromisoformat(d.replace("Z", "+00:00")))
        except Exception as e:  # ein kaputtes Ergebnis darf den Takt nie verhindern
            print(f"Takt: {f} nicht lesbar ({e!r})", file=sys.stderr)
    return sorted(out)


def plan(now, t0, kicks):
    """Startzeit des nächsten Laufs und Grund."""
    if any(k - BEFORE <= now <= k + AFTER for k in kicks):
        return t0 + BUSY, "Spiele in der Nähe"
    nxt = t0 + QUIET
    soon = [k - BEFORE for k in kicks if k - BEFORE > now]
    if soon and soon[0] < nxt:
        return soon[0], "nächstes Spiel naht"
    return nxt, "ruhig"


def main():
    now = dt.datetime.now(dt.timezone.utc)
    t0 = dt.datetime.fromtimestamp(int(os.environ.get("T0") or now.timestamp()), dt.timezone.utc)
    nxt, why = plan(now, t0, kickoffs())
    wait = max(0, int((nxt - now).total_seconds()))
    print(f"Takt: {why} – nächster Lauf ab {nxt:%Y-%m-%d %H:%M} UTC (warten {wait // 60} Min.)", file=sys.stderr)
    print(f"wait={wait}")


if __name__ == "__main__":
    main()
