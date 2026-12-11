"""Erzeugt je Manager und Sportart aus result.json die kompakten Daten für die Seite und die Liste der Manager
(data/output/users.json, mit den Sportarten, für die es Daten gibt).
Fußball: data/users/<slug>/output/, NBA: data/users/<slug>/nba/output/ (jeweils result.json -> page_data.json).
Nur Spieler, die in Vorschlägen, Alternativen, eigenen Aufstellungen, Radar oder der Spielerliste vorkommen."""
import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))
POS = {"Goalkeeper": "G", "Defender": "D", "Midfielder": "M", "Forward": "F"}
SPORTS = ("football", "nba")
GAP_MIN = {"football": 125, "nba": 180}  # nächste Stufe frühestens so viele Minuten nach dem letzten Anstoß


def out_dir_for(user, sport):
    base = os.path.join(BASE, "data", "users", user)
    return os.path.join(base, "output") if sport == "football" else os.path.join(base, sport, "output")


def main(user, sport="football"):
    out_dir = out_dir_for(user, sport)
    nba = sport == "nba"
    rp = os.path.join(out_dir, "result.json")
    if not os.path.exists(rp):
        return None
    with open(rp) as f:
        r = json.load(f)
    uinfo = r.get("user") or {"slug": user, "nickname": user}
    if "suggestions" not in r:  # Manager unbekannt oder keine Karten/Spiele -> nur ein Hinweis für die Seite
        with open(os.path.join(BASE, "i18n.json")) as f:
            i18n = json.load(f)
        page = {"time": r["time"], "empty": True, "sport": sport, "note": r.get("note"), "user": uinfo, "i18n": i18n}
        with open(os.path.join(out_dir, "page_data.json"), "w") as f:
            json.dump(page, f, ensure_ascii=False, separators=(",", ":"))
        print(user, sport, "ohne Vorschläge:", r.get("note"))
        return {"slug": user, "name": uinfo.get("nickname") or user, "empty": True}
    with open(os.path.join(BASE, "i18n.json")) as f:
        i18n = json.load(f)
    items = r["items"]
    used = set()

    # Karten-Tabelle: jede Karte (Slug, Edition, Bonus) nur einmal, Vorschläge verweisen per Nummer darauf
    card_tab, card_ids = [], {}

    def cid(c):
        if c["slug"] not in card_ids:
            card_ids[c["slug"]] = len(card_tab)
            card_tab.append([c["slug"], c["ed"], c["b"]])
        return card_ids[c["slug"]]

    def pack_sugg(by_target):
        out = {}
        for T, by_day in by_target.items():
            out[T] = {}
            for d, sg in by_day.items():
                lus = []
                for l in sg["lineups"]:
                    for p in l["players"]:
                        used.add(p["item"])
                    lus.append({"pl": [[p["item"], p["slot"], 1 if p["captain"] else 0, cid(p["card"])]
                                       for p in l["players"]],
                                "p": l["p"], "pa": l["p_any_so_far"], "mean": l["mean"],
                                "p10": l["p10"], "p90": l["p90"], "lock": l["lock"], "last": l["last"]})
                alts = []
                for a in sg["alternatives"]:
                    for o in a["options"]:
                        used.add(o["item"])
                    alts.append({"slot": a["slot"], "opts": [[o["item"], o["p"], o["delta"]] for o in a["options"]]})
                out[T][d] = {"l": lus, "any": sg["p_any"], "alts": alts}
        return out

    sugg = {"0": pack_sugg(r["suggestions"]), "1": pack_sugg(r["suggestions_with_doubtful"])}
    # Variante "fragliche einplanen" = null, wenn sie gleich der Standardvariante ist (kein fraglicher Spieler im Fenster)
    for T, by_win in sugg["1"].items():
        for w, v in by_win.items():
            if v == sugg["0"].get(T, {}).get(w):
                by_win[w] = None

    my = []
    for l in r["my_lineups"]:
        pl = []
        for c in l["players"]:
            if "item" in c:
                used.add(c["item"])
            pl.append({"slot": c["slot"], "name": c["name"], "cap": c["captain"], "mult": c["mult"], "card": c.get("card"), "ed": c.get("edition"),
                       "status": c["status"], "score": c["score"], "date": c["date"], "item": c.get("item"),
                       "live": c.get("live")})
        swaps = []
        for s in l["swaps"]:
            used.add(s["item"])
            swaps.append({"slot": s["slot"], "item": s["item"], "p": s["p"], "delta": s["delta"],
                          "out": next((c["name"] for c in l["players"] if c["player"] == s["out"]), s["out"]),
                          "ed": s.get("ed"), "card": s.get("card")})
        my.append({"id": l["id"], "updatable": l["updatable"], "first": l.get("first"), "target": l["target"], "points": l["points"],
                   "need": l["need"], "p": l["p"], "pf": l.get("p_fit"), "impossible": l["impossible"], "pl": pl, "swaps": swaps,
                   "stars": l.get("stars"), "over_cap": l.get("over_cap")})

    # Spielerliste: je Position die besten (nach erwarteten Punkten) ab dem frühesten möglichen Start;
    # NBA zusätzlich "V" = Sterne-Schnäppchen (erwartete Punkte je Stern)
    start = r["focus"].get("from", r["time"])
    top = {}
    later = [j for j, it in enumerate(items) if not it.get("out") and it["date"] >= start.replace("+00:00", "Z")[:19]]
    for pos, short in (({"G": "G", "F": "F", "C": "C"} if nba else POS).items()):
        cand = sorted([j for j in later if items[j]["pos"] == pos], key=lambda j: -items[j]["mean"])
        top[short] = cand[:40 if nba else 25]
        used.update(top[short])
    if nba:
        top["V"] = sorted(later, key=lambda j: -items[j]["mean"] / max(items[j]["stars"], 1.0))[:40]
        used.update(top["V"])

    radar = r.get("radar") or []
    for x in radar:
        used.update(u["item"] for u in x["up"])

    # Perfect Run: Aufstellungen kompakt (Karten-Nummern statt Karten-Daten), benutzte Spieler merken
    perfect = r.get("perfect")
    if perfect:
        lu = {}
        for key, v in perfect["lu"].items():
            ls = []
            for l in v["l"]:
                used.update(pl["item"] for pl in l["players"])
                ls.append({"p": l["p"], "pl": [[pl["item"], pl["slot"], 1 if pl["captain"] else 0, cid(pl["card"])]
                                               for pl in l["players"]]})
            lu[key] = {"pa": v["pa"], "l": ls}
        perfect = dict(perfect, lu=lu)

    # Top-Matchups: kommen schon kompakt aus live.py; nur die Karten je Team für die Seite mitnehmen
    matchups = r.get("matchups", [])
    for m in matchups:
        for side in ("home", "away"):
            used.update(m[side].get("cards") or [])

    packed = {}
    for j in sorted(used):
        it = items[j]
        packed[j] = {"n": it["name"], "pos": POS.get(it["pos"], it["pos"]), "ed": it["edition"], "b": it["bonus"],
                     "d": it["date"], "m": it["match"], "c": it["competition"], "mean": it["mean"],
                     "p10": it["p10"], "p90": it["p90"], "pp": it.get("p_play"), "p100": it["p100"],
                     "proj": it["proj"], "av": it["avail"], "why": it["why"], "nc": it["n_cards"],
                     "dbt": 1 if it.get("doubtful") else 0, "inj": it.get("injury")}
        if nba:
            packed[j].update({"st": it["stars"], "b2b": 1 if it.get("b2b") else 0, "a5": it.get("avg5"),
                              "k5": it.get("k5"), "n5": it.get("n5"), "out": 1 if it.get("out") else 0})
        if it.get("doubtful"):  # Werte für den Schalter "fragliche Spieler als fit einplanen"
            packed[j].update({"mf": it.get("mean_fit"), "ppf": it.get("p_play_fit"), "cf": it.get("p100_fit")})

    # Backtest-Kennzahlen (Modus "spät" und "früh") als Vertrauensanker, bis echte Trefferquote vorliegt
    bt = {}
    for mode in (() if nba else ("grade", "form")):
        fp = os.path.join(BASE, "data", f"backtest_result_{mode}.json")
        if os.path.exists(fp):
            with open(fp) as f:
                b = json.load(f)["aufstellungen"]
            bt[mode] = {"best": [b["1"]["mittl_vorhergesagt"], b["1"]["geschafft_anteil"]],
                        "any": [b["mind. eine von 3"]["mittl_vorhergesagt"], b["mind. eine von 3"]["geschafft_anteil"]],
                        "n": b["1"]["n"],
                        "by": {t: [v["vorhergesagt"], v["geschafft"]] for t, v in b["1"]["je_ziel"].items()}}
    bp = os.path.join(BASE, "data", "nba", "backtest.json")
    if nba and os.path.exists(bp):
        with open(bp) as f:
            b = json.load(f)
        a1, a4 = b["aufstellungen"]["1"], b["aufstellungen"]["mind. eine von 4"]
        if a1.get("n"):
            bt["nba"] = {"best": [a1["mittl_vorhergesagt"], a1["geschafft_anteil"]],
                         "any": [a4["mittl_vorhergesagt"], a4["geschafft_anteil"]], "n": a1["n"],
                         "from": b["zeitraum"][0], "to": b["zeitraum"][1], "m": b.get("manager"), "by": {t: [v["vorhergesagt"], v["geschafft"]]
                                                                                  for t, v in a1["je_ziel"].items()}}
    page = {"time": r["time"], "sport": sport, "gap": r.get("gap_min", GAP_MIN[sport]), "star_cap": r.get("star_cap"),
            "radar": radar, "nights": r.get("nights"), "user": uinfo, "backtest": bt, "set": r["set"], "board": r["board"], "focus": r["focus"],
            "targets": sorted(int(t) for t in r["suggestions"]), "days": r.get("days") or sorted(next(iter(r["suggestions"].values())).keys()),
            "matchups": matchups,
            "items": packed, "sugg": sugg, "cards": card_tab, "perfect": perfect, "my": my, "my_any": r.get("my_any"), "my_any_fit": r.get("my_any_fit"), "notes": r["notifications"], "top": top, "i18n": i18n}
    path = os.path.join(out_dir, "page_data.json")
    with open(path, "w") as f:
        json.dump(page, f, ensure_ascii=False, separators=(",", ":"))
    print(user, sport, path, os.path.getsize(path), "Bytes,", len(packed), "Spieler-Spiele")
    return {"slug": user, "name": uinfo.get("nickname") or user}


if __name__ == "__main__":
    import users as U
    done = []
    for name in U.load_users():
        entry = {"slug": name, "name": name, "sports": {}}
        for sport in SPORTS:
            try:
                x = main(name, sport)
            except Exception as e:  # ein kaputter Manager oder Sport soll die übrigen Seiten nicht verhindern
                print("Fehler bei", name, sport, repr(e)[:300])
                continue
            if x:
                if x.get("name") and (entry["name"] == name or sport == "football"):
                    entry["name"] = x["name"]
                entry["sports"][sport] = "empty" if x.get("empty") else "ok"
        # Alle freigeschalteten Manager stehen in der Liste (die Seite prüft je Sportart, ob es Daten gibt;
        # fehlt eine Rechnung, übernimmt der Workflow die zuletzt veröffentlichte Datei)
        done.append(entry)
    os.makedirs(os.path.join(BASE, "data", "output"), exist_ok=True)
    with open(os.path.join(BASE, "data", "output", "users.json"), "w") as f:
        json.dump(done, f, ensure_ascii=False)
    print("Manager mit Daten:", [(d["slug"], d["sports"]) for d in done])
