"""Vorschläge folgerichtig halten (Fußball und NBA).

Die Suche nach der besten Aufstellung ist eine Heuristik (Startlösungen + Tausche). In einem größeren Suchraum
kann sie deshalb in einer schlechteren Lösung landen. Fynn, 01.12.: NBA „mit fraglichen Spielern“ 8 %, ohne 13 %.

Logisch gilt aber:
- Ein größeres Zeitfenster enthält alle Spiele eines kleineren -> dessen Aufstellungen sind auch dort erlaubt.
- Mit „fragliche als fit“ bleiben alle Aufstellungen ohne fragliche Spieler erlaubt, mit denselben Szenarien
  und damit genau derselben Chance.
Deshalb wird jedes Ergebnis durch das beste dieser erlaubten Ergebnisse ersetzt, wenn das besser ist
(Maßstab: Chance der ersten Aufstellung; bei Gleichstand bleibt das eigene Ergebnis)."""


def _p1(res):
    return res["lineups"][0]["p"] if res and res.get("lineups") else -1.0


def consistent(suggestions, variants):
    """suggestions/variants: {Ziel: {"JJJJ-MM-TT_JJJJ-MM-TT": Ergebnis von suggest}}. Gibt (suggestions, variants,
    Anzahl ersetzter Ergebnisse) zurück."""
    out_s, out_v, fixed = {}, {}, 0
    for T, wins in suggestions.items():
        var = variants.get(T, {})
        span = {k: tuple(k.split("_")) for k in wins}

        def inside(k):  # eigenes Fenster zuerst, dann alle Fenster, die darin liegen
            a, b = span[k]
            return [k] + [k2 for k2 in wins if k2 != k and a <= span[k2][0] and span[k2][1] <= b]
        out_s[T] = {k: max((wins[k2] for k2 in inside(k)), key=_p1) for k in wins}
        out_v[T] = {k: max([var.get(k2) for k2 in inside(k)] + [out_s[T][k]], key=_p1) for k in wins}
        fixed += sum(out_s[T][k] is not wins[k] for k in wins) + sum(out_v[T][k] is not var.get(k) for k in wins)
    return out_s, out_v, fixed
