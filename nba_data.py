"""NBA-Daten aus der Sorare-API: Spielliste des aktiven Sets, Spiele mit allen Spielern, Galerie mit Sternen,
Verletzungen. Gespielte Spiele landen in data/nba/games/<id>.json (Grundlage des NBA-Modells).

Fakten (API, 30.11.2026): NBA-Set-Aufstellung = 5 Spieler, Position egal, kein Kapitän, Summe der Sterne
(gameplayTierStars, gameMode SET) höchstens 16 (17 nur im Event bis 04.12.); Ziele 150/180/210/240/270/290; Editionsbonus wie Fußball.
Sorare liefert je Spieler-Spiel eine Prognose (projectedScore), aber keine Wettquoten."""
import datetime as dt
import glob
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import sorare

BASE = os.path.dirname(os.path.abspath(__file__))
GAMES_DIR = os.path.join(BASE, "data", "nba", "games")

Q_LIST = '''query($f:ISO8601DateTime!,$t:ISO8601DateTime!){ cardSet { currentSet(sport: NBA) {
  competitionGames(fromDate:$f, toDate:$t) { games { id date } } } } }'''
Q_GAME = '''query($id:ID!){ anyGame(id:$id){ id date statusTyped homeTeam { slug name } awayTeam { slug name } homeScore awayScore
  playerGameScores { score scoreStatus projectedScore anyPlayer { slug displayName }
    ... on BasketballPlayerGameScore { basketballPlayerGameStats { minsPlayed playedInGame projectedMinsPlayed anyTeam { slug } } } } } }'''
Q_SET = '''{ cardSet { currentSet(sport: NBA) { slug name startDate endDate } } }'''
Q_CARDS = '''query($u:String!,$after:String){ user(slug:$u){ cards(first: 40, after:$after, sport: NBA, rarities:[common]) {
  nodes { slug cardSet { slug } skinEdition { bonus skinName variantName } anyPositions
          anyPlayer { slug displayName ... on NBAPlayer { gameplayTierStars(gameMode: SET) } } }
  pageInfo { hasNextPage endCursor } } } }'''
Q_INJ = '''query($s:[String!]){ players(slugs:$s){ slug ... on NBAPlayer { activeInjuries { status kind details expectedEndDate }
  activeSuspensions { endDate matches reason } } } }'''


NBA_GAP = 0.42  # NBA-Felder: höchstens 150 Abfragen/Minute, auch mit API-Key


def q(query, variables=None):
    """Sorare-Abfrage ohne Cache mit NBA-Abstand."""
    return sorare.query(query, variables, cache=False, min_interval=NBA_GAP)


def parse(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def now_utc():
    return dt.datetime.now(dt.timezone.utc)


def list_games(d0, d1):
    """(id, Datum) aller NBA-Spiele des aktiven Sets von Tag d0 bis d1 (je Abfrage höchstens 2 Tage)."""
    out, day = [], d0
    while day < d1:
        nxt = min(day + dt.timedelta(days=2), d1)
        d = q(Q_LIST, {"f": f"{day}T00:00:00Z", "t": f"{nxt}T00:00:00Z"})
        for cg in d["cardSet"]["currentSet"]["competitionGames"]:
            out += [(g["id"], g["date"]) for g in cg["games"]]
        day = nxt
    return list(dict.fromkeys(out))


def game_path(gid):
    return os.path.join(GAMES_DIR, gid.replace(":", "_") + ".json")


def done(path):
    if not os.path.exists(path):
        return False
    with open(path) as f:
        g = json.load(f)
    return g.get("statusTyped") == "played" and all(
        p.get("scoreStatus") not in ("REVIEWING", "PENDING") for p in g.get("playerGameScores", []))


def update_history(days=3, d0=None):
    """Gespielte NBA-Spiele nachladen: fehlende oder noch nicht endgültige (ab 3 h nach Tip-off)."""
    now = now_utc()
    d0 = d0 or (now - dt.timedelta(days=days)).date()
    os.makedirs(GAMES_DIR, exist_ok=True)
    games = [(gid, d) for gid, d in list_games(d0, (now + dt.timedelta(days=1)).date())
             if parse(d) < now - dt.timedelta(hours=3)]
    todo = [gid for gid, _ in games if not done(game_path(gid))]

    def fetch(gid):
        try:
            g = q(Q_GAME, {"id": gid})["anyGame"]
        except Exception as e:
            print("Fehler", gid, str(e)[:200], flush=True)
            return 0
        with open(game_path(gid), "w") as f:
            json.dump(g, f)
        return 1
    with ThreadPoolExecutor(6 if sorare.APIKEY else 3) as ex:  # Rate-Limit in sorare.py gilt für alle Threads
        new = sum(ex.map(fetch, todo))
    print(f"NBA: {len(games)} Spiele geprüft, {new} neu oder aktualisiert", flush=True)


def load_played():
    out = []
    for p in glob.glob(os.path.join(GAMES_DIR, "*.json")):
        with open(p) as f:
            g = json.load(f)
        if g and g.get("statusTyped") == "played":
            out.append(g)
    return sorted(out, key=lambda g: g["date"])


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "history":
        update_history(d0=dt.date.fromisoformat(sys.argv[2]))
    else:
        update_history()
