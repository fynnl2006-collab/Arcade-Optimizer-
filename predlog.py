"""Vorhersage-Protokoll (Grundlage der echten Trefferquote), nur bei Änderungen.

Seit 30.11. läuft der Workflow alle 30 Minuten; jede Zeile bei jedem Lauf ließe das Repo schnell wachsen
(ca. 1,5 MB pro Manager und Tag). Deshalb wird eine Aufstellung (Ziel, Fenster, Rang) nur neu geschrieben,
wenn sich die Spieler geändert haben oder die Chance um mindestens 2 Prozentpunkte. Die jeweils letzte Zeile
vor der Sperre bleibt damit die gültige Vorhersage."""
import json
import os

P_TOL = 0.02


def _key(e):
    return e["target"], e["window"], e["rank"]


def append(path, entries):
    last = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    e = json.loads(line)
                    if "window" in e:
                        last[_key(e)] = e
    new = []
    for e in entries:
        o = last.get(_key(e))
        same = (o is not None and abs(o["p"] - e["p"]) < P_TOL
                and [(x["player"], x["game"]) for x in o["players"]] == [(x["player"], x["game"]) for x in e["players"]])
        if not same:
            new.append(e)
    if new:
        with open(path, "a") as f:
            for e in new:
                f.write(json.dumps(e) + "\n")
    return len(new)
