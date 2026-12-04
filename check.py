"""Selbstprüfung der gerechneten Ergebnisse (Fynn, 01.12.: „kompletter finaler Check, dass alle Rechnungen passen“).

Prüft für jeden freigeschalteten Manager und beide Sportarten die Ergebnisse (result.json) auf Widersprüche und
Regelverstöße. Läuft in jedem Lauf (Workflow-Schritt „Selbstprüfung“, Ausgabe im Protokoll) und lokal:
    python3 check.py            # alle Manager aus users.txt
    python3 check.py schattus   # nur diese
Logik, die immer gelten muss (sonst ist irgendwo ein Rechen- oder Suchfehler):
- Mit „fragliche als fit“ nie schlechter als ohne; größeres Zeitfenster nie schlechter als ein Teil davon;
  höheres Ziel nie höhere Chance als ein niedrigeres (dieselbe Aufstellung schafft das niedrigere Ziel öfter).
- Der beste Vorschlag ist nicht schlechter als eine gesetzte, noch änderbare Aufstellung (die ist ja erlaubt).
- Aufstellungen halten die Regeln ein: 5 verschiedene Spieler, Positionen (Fußball), genau ein Kapitän (Fußball),
  Sterne ≤ Limit (NBA), Karten nur so oft wie vorhanden, keine verletzten, ohne Regler keine fraglichen Spieler,
  nur Spiele im Zeitfenster und nach dem frühesten Startzeitpunkt.
- Chancen zwischen 0 und 1, „mindestens eine“ wächst mit jeder weiteren Aufstellung, Fokus passt zu den Leben."""
import datetime as dt
import json
import os
import sys
from collections import Counter, defaultdict
from zoneinfo import ZoneInfo

import users as U

TOL = 1e-9          # gleiche Szenarien -> exakt vergleichbar
TOL_SET = 0.002     # gesetzte Aufstellung vs. Vorschlag: andere Karten-Reihenfolge, Rundung auf 4 Stellen
SLOTS = {"GK": {"Goalkeeper"}, "DEF": {"Defender"}, "MID": {"Midfielder"}, "FWD": {"Forward"},
         "EXTRA": {"Defender", "Midfielder", "Forward"}}
TZ = {"football": ZoneInfo("Europe/Berlin"), "nba": ZoneInfo("America/New_York")}
STAR_CAP = 16  # nur Ersatz: geprüft wird gegen das Limit, mit dem nba.py gerechnet hat (star_cap)


def parse(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def p1(res):
    return res["lineups"][0]["p"] if res and res.get("lineups") else None


class Report:
    def __init__(self, label):
        self.label, self.errors, self.notes, self.checked = label, [], [], Counter()

    def err(self, msg):
        self.errors.append(msg)

    def note(self, msg):
        self.notes.append(msg)


def check_lineup_set(rep, sport, r, res, T, key, variant):
    """Regeln für einen Vorschlag (bis zu 4 Aufstellungen) eines Ziels und Zeitfensters."""
    items, focus = r["items"], r["focus"]
    if not res or not res.get("lineups"):
        return
    a, b = key.split("_")
    tz = TZ[sport]
    day0 = dt.datetime.combine(dt.date.fromisoformat(a), dt.time(0, 0), tz)
    day1 = dt.datetime.combine(dt.date.fromisoformat(b), dt.time(23, 59, 59), tz)
    earliest = parse(focus["from"]) if focus.get("from") else parse(r["time"])
    used = Counter()          # (Spieler, Spiel) -> wie oft in diesem Vorschlag
    cards_in_game = defaultdict(list)
    last_any = 0.0
    where = f"Ziel {T}, Fenster {key}, {variant}"
    for k, lu in enumerate(res["lineups"]):
        rep.checked["Aufstellungen"] += 1
        pl = lu["players"]
        idx = [p["item"] for p in pl]
        its = [items[i] for i in idx]
        tag = f"{where}, Aufstellung {k + 1}"
        if len(pl) != 5:
            rep.err(f"{tag}: {len(pl)} statt 5 Spieler")
        if len({it["player"] for it in its}) != len(its):
            rep.err(f"{tag}: Spieler doppelt")
        if not 0 <= lu["p"] <= 1 or not 0 <= lu["p_any_so_far"] <= 1:
            rep.err(f"{tag}: Chance außerhalb 0–1")
        if lu["p_any_so_far"] + TOL < last_any or lu["p_any_so_far"] + TOL < lu["p"]:
            rep.err(f"{tag}: „mindestens eine“ {lu['p_any_so_far']} kleiner als vorher/als die Aufstellung selbst")
        last_any = lu["p_any_so_far"]
        if not lu["p10"] <= lu["mean"] + 0.05 <= lu["p90"] + 0.1:
            rep.err(f"{tag}: Punkte-Spanne unlogisch ({lu['p10']} / {lu['mean']} / {lu['p90']})")
        dates = [parse(it["date"]) for it in its]
        if lu["lock"] != min(it["date"] for it in its) or lu["last"] != max(it["date"] for it in its):
            rep.err(f"{tag}: Sperre/letztes Spiel passen nicht zu den Spielen")
        for it, d in zip(its, dates):
            if not (max(day0, earliest) - dt.timedelta(seconds=1) <= d <= day1):
                rep.err(f"{tag}: {it['name']} ({it['date']}) liegt nicht im Fenster ab {earliest:%d.%m. %H:%M}")
            if it.get("out"):
                rep.err(f"{tag}: {it['name']} ist verletzt/raus")
            if variant == "ohne fragliche" and it.get("doubtful"):
                rep.err(f"{tag}: fraglicher Spieler {it['name']} ohne Regler vorgeschlagen")
        for p, it in zip(pl, its):
            c = p.get("card") or {}
            slugs = {cc.get("slug"): cc for cc in (it.get("cards") or []) if isinstance(cc, dict)}
            if slugs and c.get("slug") not in slugs:
                rep.err(f"{tag}: Karte {c.get('slug')} gehört nicht zu {it['name']}")
            elif slugs and abs(float(slugs[c["slug"]].get("b", c.get("b", 0))) - float(c.get("b", 0))) > 1e-6:
                rep.err(f"{tag}: Kartenbonus von {it['name']} falsch")
            key2 = (it["player"], it["game"])
            used[key2] += 1
            cards_in_game[key2].append(c.get("slug"))
        if sport == "football":
            capt = [p for p in pl if p.get("captain")]
            if len(capt) != 1:
                rep.err(f"{tag}: {len(capt)} Kapitäne")
            slots = [p["slot"] for p in pl]
            if sorted(slots) != sorted(SLOTS):
                rep.err(f"{tag}: Positionen {slots}")
            for p, it in zip(pl, its):
                if it["pos"] not in SLOTS.get(p["slot"], set()):
                    rep.err(f"{tag}: {it['name']} ({it['pos']}) auf Platz {p['slot']}")
        else:
            if any(p.get("captain") for p in pl):
                rep.err(f"{tag}: Kapitän bei NBA")
            stars = sum(it["stars"] for it in its)
            cap = r.get("star_cap") or STAR_CAP
            if stars > cap + 1e-9:
                rep.err(f"{tag}: {stars} Sterne > {cap}")
            if abs(stars - lu.get("stars", stars)) > 0.051:
                rep.err(f"{tag}: Sterne-Summe {lu.get('stars')} statt {stars}")
    for key2, n in used.items():
        it = next(it for it in items if (it["player"], it["game"]) == key2)
        avail = len(it.get("free_cards") or it.get("cards") or []) if sport == "football" else it.get("n_cards", 1)
        if n > max(avail, 1):
            rep.err(f"{where}: {it['name']} {n}-mal im selben Spiel, aber nur {avail} Karte(n)")
        if len(set(cards_in_game[key2])) < len(cards_in_game[key2]):
            rep.err(f"{where}: dieselbe Karte von {it['name']} zweimal im selben Spiel")
    if abs(res.get("p_any", last_any) - last_any) > TOL:
        rep.err(f"{where}: p_any {res.get('p_any')} ≠ letzte „mindestens eine“ {last_any}")


def check_result(sport, slug, r):
    rep = Report(f"{'NBA' if sport == 'nba' else 'Fußball'} {slug}")
    if r.get("note"):
        rep.note(f"keine Rechnung: {r['note']}")
        return rep
    items, focus = r["items"], r["focus"]
    my = r.get("my_lineups") or []
    cur = (r.get("board") or {}).get("current")

    # Fokus und Leben
    if cur:
        editable = [l for l in my if l.get("updatable")]
        open_lives = cur["remaining"] + len(editable)
        if open_lives > 0 and (focus.get("key") != "focus_current" or focus.get("lives") != open_lives):
            rep.err(f"Fokus {focus.get('key')}/{focus.get('lives')} passt nicht zu {cur['remaining']} freien + "
                     f"{len(editable)} änderbaren Leben")
        if open_lives == 0 and focus.get("key") != "focus_after_reset":
            rep.err("keine offenen Leben, aber kein Neustart-Fokus")

    # Einsatzchancen (Start-Annahme)
    for it in items:
        rep.checked["Spieler-Spiele"] += 1
        pp = it.get("p_play", 0)
        if not 0 <= pp <= 1:
            rep.err(f"{it['name']}: Einsatzchance {pp}")
        if it.get("out") and pp > 0:
            rep.err(f"{it['name']}: verletzt, aber Einsatzchance {pp}")
        if sport == "football" and it.get("avail") == "form" and not it.get("doubtful") and not it.get("out"):
            n5, k5, st5 = it.get("n5", 0), it.get("k5", 0), it.get("st5", 0)
            regular = n5 < 3 or k5 >= 3
            if regular and it.get("status") != "NOT_PLAYING" and abs(pp - 1.0) > 1e-6:
                rep.err(f"{it['name']}: Stamm/Rotation vor der Startelf, aber Einsatzchance {pp} statt 1")

    # Vorschläge: Regeln je Aufstellung
    var_names = {"suggestions": "ohne fragliche", "suggestions_with_doubtful": "mit fraglichen"}
    for vk, vname in var_names.items():
        for T, wins in r[vk].items():
            for key, res in wins.items():
                check_lineup_set(rep, sport, r, res, T, key, vname)

    # Widersprüche zwischen Ergebnissen
    targets = sorted(r["suggestions"], key=int)
    for T in targets:
        s, v = r["suggestions"][T], r["suggestions_with_doubtful"][T]
        span = {k: tuple(k.split("_")) for k in s}
        for k in s:
            a, b = p1(s[k]), p1(v[k])
            if a is not None and b is not None and b + TOL < a:
                rep.err(f"Ziel {T}, {k}: mit fraglichen {b} < ohne {a}")
            for k2 in s:
                if k2 != k and span[k][0] <= span[k2][0] and span[k2][1] <= span[k][1]:
                    for name, X in (("ohne", s), ("mit", v)):
                        if p1(X[k2]) is not None and (p1(X[k]) or 0) + TOL < p1(X[k2]):
                            rep.err(f"Ziel {T} ({name} fragliche): Fenster {k} {p1(X[k])} < Teilfenster {k2} {p1(X[k2])}")
    for lo, hi in zip(targets, targets[1:]):
        for vk, vname in var_names.items():
            for k in r[vk][lo]:
                a, b = p1(r[vk][lo][k]), p1(r[vk][hi].get(k))
                if a is not None and b is not None and a + TOL < b:
                    rep.err(f"{vname}, {k}: Ziel {lo} {a} < höheres Ziel {hi} {b}")

    # Perfect Run: Chancen 0–1, mehr Zeit nie schlechter, höhere Ziel-Stufe nie besser, mehr Aufstellungen nie schlechter
    pr = r.get("perfect") or {}
    plans = pr.get("plans") or {}
    by_stage = defaultdict(dict)
    for key, pl in plans.items():
        rep.checked["Perfect-Run-Pläne"] += 1
        stage, day = key.split("_", 1)
        if not 0 <= pl.get("p", 0) <= 1:
            rep.err(f"Perfect Run {key}: Chance {pl.get('p')}")
        by_stage[int(stage)][day] = pl.get("p", 0)
    for stage, ps in by_stage.items():
        days = sorted(ps)
        for d0, d1 in zip(days, days[1:]):
            if ps[d1] + TOL_SET < ps[d0]:
                rep.err(f"Perfect Run Stufe {stage}: bis {d1} {ps[d1]} < bis {d0} {ps[d0]}")
    stages = sorted(by_stage)
    for s0, s1 in zip(stages, stages[1:]):
        for d in by_stage[s0]:
            if d in by_stage[s1] and by_stage[s1][d] > by_stage[s0][d] + TOL_SET:
                rep.err(f"Perfect Run bis {d}: Stufe {s1} {by_stage[s1][d]} > Stufe {s0} {by_stage[s0][d]}")
    for key, x in (pr.get("lu") or {}).items():
        pa = x.get("pa") or []
        if any(b + TOL < a for a, b in zip(pa, pa[1:])):
            rep.err(f"Perfect Run Abschnitt {key}: „mindestens eine“ sinkt mit mehr Aufstellungen {pa}")

    # Gesetzte Aufstellungen
    if my:
        ps = [l["p"] for l in my]
        pfs = [l.get("p_fit", l["p"]) for l in my]
        for l in my:
            rep.checked["gesetzte Aufstellungen"] += 1
            if l.get("p_fit") is not None and l["p_fit"] + TOL < l["p"]:
                rep.err(f"gesetzte Aufstellung {l.get('id')}: mit fraglichen {l['p_fit']} < ohne {l['p']}")
            if sport == "nba" and l.get("updatable") and l.get("stars") is not None and r.get("star_cap") \
                    and l["stars"] > r["star_cap"] + 1e-9 and not l.get("over_cap"):
                rep.err(f"gesetzte Aufstellung {l.get('id')}: {l['stars']} Sterne über dem Limit, aber ohne Warnung")
            if l.get("impossible") and l["p"] > 0:
                rep.err(f"gesetzte Aufstellung {l.get('id')}: „nicht mehr erreichbar“, aber Chance {l['p']}")
            if l.get("points") is not None and l.get("need") is not None and abs(l["target"] - l["points"] - l["need"]) > 0.6 \
                    and l["need"] > 0:
                rep.err(f"gesetzte Aufstellung {l.get('id')}: noch nötig {l['need']} ≠ {l['target']} − {l['points']}")
        if r.get("my_any") is not None and r["my_any"] + TOL < max(ps):
            rep.err(f"„mindestens eine“ {r['my_any']} < beste gesetzte {max(ps)}")
        if r.get("my_any_fit") is not None and r["my_any_fit"] + TOL < max(pfs):
            rep.err(f"„mindestens eine“ mit fraglichen {r['my_any_fit']} < beste gesetzte {max(pfs)}")
        # bester Vorschlag vs. gesetzte, noch änderbare Aufstellung (gleiches Ziel, Fenster enthält ihre Spiele)
        if focus.get("key") == "focus_current":
            T = str(focus["target"])
            tz = TZ[sport]
            for l in my:
                if not l.get("updatable") or str(l.get("target")) != T:
                    continue
                if l.get("over_cap"):  # über dem Sterne-Limit: kein erlaubter Vergleich – Seite und Glocke warnen
                    rep.note(f"gesetzte Aufstellung {l.get('id')}: {l.get('stars')} Sterne > Limit {r.get('star_cap')}")
                    continue
                its = [items[p["item"]] for p in l["players"] if p.get("item") is not None]
                if len(its) != 5:
                    continue
                days = sorted(parse(it["date"]).astimezone(tz).date().isoformat() for it in its)
                has_doubt = any(it.get("doubtful") for it in its)
                for k in r["suggestions"][T]:
                    a, b = k.split("_")
                    if not (a <= days[0] and days[-1] <= b):
                        continue
                    best_v = p1(r["suggestions_with_doubtful"][T][k])
                    if best_v is not None and best_v + TOL_SET < l.get("p_fit", l["p"]):
                        rep.err(f"Ziel {T}, {k}: bester Vorschlag mit fraglichen {best_v} < gesetzte Aufstellung "
                                 f"{l.get('p_fit')}")
                    best_s = p1(r["suggestions"][T][k])
                    if not has_doubt and best_s is not None and best_s + TOL_SET < l["p"]:
                        rep.err(f"Ziel {T}, {k}: bester Vorschlag {best_s} < gesetzte Aufstellung {l['p']}")
    return rep


def main(slugs=None):
    slugs = slugs or U.load_users()
    total_err = 0
    for slug in slugs:
        for sport, sub in (("football", ""), ("nba", "nba")):
            path = os.path.join("data", "users", slug, sub, "output", "result.json")
            if not os.path.exists(path):
                print(f"Prüfung {'NBA' if sport == 'nba' else 'Fußball'} {slug}: kein Ergebnis")
                continue
            with open(path) as f:
                rep = check_result(sport, slug, json.load(f))
            seen = ", ".join(f"{n} {k}" for k, n in rep.checked.items())
            if rep.errors:
                total_err += len(rep.errors)
                print(f"Prüfung {rep.label}: {len(rep.errors)} FEHLER ({seen})")
                for e in rep.errors[:15]:
                    print("   -", e)
                if len(rep.errors) > 15:
                    print(f"   … und {len(rep.errors) - 15} weitere")
            else:
                print(f"Prüfung {rep.label}: alles ok ({seen})")
            for n in rep.notes:
                print("   Hinweis:", n)
    print(f"Prüfung gesamt: {total_err} Fehler")
    return total_err


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:]) else 0)  # Fehler -> Schritt rot markiert (Lauf läuft weiter)
