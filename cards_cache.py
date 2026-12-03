"""Karten eines Managers zwischenspeichern (Fußball und NBA).

Voller Abruf alle 24 Stunden – dann verschwinden auch Karten, die der Manager nicht mehr hat. Dazwischen holt jeder
Lauf nur die Karten, die seit dem letzten Fund dazugekommen sind (Sorare: ownedSinceAfter). So werden Karten aus
frisch geöffneten Packs gleich vorgeschlagen. Anlass (Fynn, 03.12.): schattus hatte eine neue Buzelis-Karte mit
+10 % gesetzt, die Seite kannte sie noch nicht und zeigte den „besten Vorschlag“ schlechter als seine Aufstellung.
"""
import datetime as dt
import json
import os

OVERLAP = dt.timedelta(minutes=15)  # Überlappung: zwischen zwei Abrufen geht keine Karte verloren
OFFLINE_AGE = 10 ** 6               # max_age_h ab diesem Wert: offline, nur die gespeicherte Liste


def _now():
    return dt.datetime.now(dt.timezone.utc)


def with_since(query):
    """Dieselbe Karten-Abfrage, aber nur Karten, die der Manager seit $since besitzt."""
    q = query.replace("$after:String)", "$after:String,$since:ISO8601DateTime!)", 1)
    q = q.replace("rarities:[common])", "rarities:[common], ownedSinceAfter:$since)", 1)
    if q.count("$since") != 2:
        raise ValueError("Karten-Abfrage hat nicht die erwartete Form")
    return q


def _all_pages(fetch, variables):
    out, after = [], None
    while True:
        c = fetch(dict(variables, after=after))
        out += c["nodes"]
        if not c["pageInfo"]["hasNextPage"]:
            return out
        after = c["pageInfo"]["endCursor"]


def _write(path, data):
    with open(path, "w") as f:
        json.dump(data, f)


def load(path, set_slug, user, query, fetch, max_age_h=24, label=""):
    """Rohe Karten-Knoten der API. fetch(query, variables) liefert die cards-Verbindung {nodes, pageInfo}."""
    saved = None
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        if not isinstance(saved, dict):  # altes Format: nur Liste, Abrufzeit = Dateizeit
            saved = {"cards": saved,
                     "fetched": dt.datetime.fromtimestamp(os.path.getmtime(path), dt.timezone.utc).isoformat()}
    if saved is not None and max_age_h >= OFFLINE_AGE:  # offline nie neu laden
        return saved["cards"]
    now = _now()
    fresh = (saved is not None
             and now - dt.datetime.fromisoformat(saved["fetched"]) < dt.timedelta(hours=max_age_h)
             # neues Set gestartet, aber noch keine Karte davon gespeichert -> sofort neu laden
             and any((c.get("cardSet") or {}).get("slug") == set_slug for c in saved["cards"]))
    if not fresh:
        cards = _all_pages(lambda v: fetch(query, v), {"u": user})
        _write(path, {"fetched": now.isoformat(), "new_checked": now.isoformat(), "cards": cards})
        return cards
    cards = saved["cards"]
    since = dt.datetime.fromisoformat(saved.get("new_checked") or saved["fetched"]) - OVERLAP
    try:
        new = _all_pages(lambda v: fetch(with_since(query), v),
                         {"u": user, "since": since.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    except Exception as e:  # nur ein Zusatzabruf: ein Fehler hier soll die Rechnung nicht aufhalten
        print(f"{label}: neue Karten nicht abrufbar ({repr(e)[:160]}) – rechne mit der gespeicherten Liste")
        return cards
    known = {c["slug"] for c in cards}
    add = [c for c in new if c["slug"] not in known]
    if add:  # Datei nur bei neuen Karten schreiben (sonst bei jedem Lauf eine Änderung im Repo)
        cards = cards + add
        _write(path, {"fetched": saved["fetched"], "new_checked": now.isoformat(), "cards": cards})
        print(f"{label}: {len(add)} neue Karten seit dem letzten Abruf")
    return cards
