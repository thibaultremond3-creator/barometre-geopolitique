"""
Signal médiatique par événement : combien parle-t-on de ce sujet, par rapport à la normale ?

Deux sources, utilisées quand elles répondent :
  - GDELT (api.gdeltproject.org) : nombre d'articles de presse par jour contenant les mots-clés ;
  - Wikipédia (pages vues par jour de l'article le plus proche) : attention du public.
Pour chaque jour, on calcule un z-score : écart entre le log du volume du jour et la moyenne
des 7 jours précédents. z >= 2 = pic médiatique.

Les mots-clés sont tirés du titre de l'événement. La correspondance événement -> article
Wikipédia est mise en cache dans data/wiki_map.json (modifiable à la main si elle est mauvaise).
"""
import json
import math
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

UA = {"User-Agent": "barometre-geopolitique/1.0 (https://github.com/thibaultremond3-creator/barometre-geopolitique)"}
STOP = set("""will the a an of in on by for to as at be is are and or with from before after than that this next new out
who what how many which no not another other any all end ends ended continue continues through announce announces
announced agree agrees happen happens occur occurs result results time round different named name between over under
january february march april may june july august september october november december""".split())
ALIAS = {"us": '"United States"', "u.s.": '"United States"', "uk": '"United Kingdom"', "eu": '"European Union"',
         "nato": "NATO", "un": '"United Nations"', "pm": '"prime minister"'}
MAP_FILE = Path("data/wiki_map.json")


def keywords(title, n=4):
    """Mots-clés d'un titre d'événement : noms propres d'abord, puis mots de sens."""
    t = re.sub(r"\b(19|20)\d\d\b|\d+|\.\.\.|[?!,:;()\"]", " ", title).replace("’", "'").replace(" x ", " ")
    proper, common = [], []
    for w in t.split():
        w = w.strip("'-")
        lw = w.lower().removesuffix("'s")
        if lw in ALIAS:
            proper.append(ALIAS[lw])
        elif lw in STOP or len(lw) < 3:
            continue
        elif w[0].isupper():
            proper.append(w.removesuffix("'s"))
        else:
            common.append(lw)
    out = []
    for w in proper + common:
        if w not in out:
            out.append(w)
    return out[:n]


def _get(url, params, timeout=25):
    r = requests.get(url, params=params, headers=UA, timeout=timeout)
    if r.status_code == 429 and "wiki" in url:  # limite passagère : une seconde tentative
        time.sleep(4)
        r = requests.get(url, params=params, headers=UA, timeout=timeout)
    return r


def gdelt_counts(kw):
    """Articles par jour (YYYYMMDD -> n) sur 21 jours, ou None si GDELT ne répond pas."""
    r = _get("https://api.gdeltproject.org/api/v2/doc/doc",
             {"query": " ".join(kw[:3]), "mode": "timelinevolraw", "format": "json", "timespan": "21d"})
    if r.status_code != 200:
        return None
    try:
        data = r.json()["timeline"][0]["data"]
    except (ValueError, KeyError, IndexError):
        return None
    days = {}
    for p in data:
        days[p["date"][:8]] = days.get(p["date"][:8], 0) + int(p["value"])
    return days or None


def wiki_article(kw):
    r = _get("https://en.wikipedia.org/w/api.php",
             {"action": "query", "list": "search", "srsearch": " ".join(k.strip('"') for k in kw), "srlimit": 1, "format": "json"})
    if r.status_code != 200:
        return None
    hits = r.json().get("query", {}).get("search", [])
    return hits[0]["title"] if hits else None


def wiki_views(article, today):
    start = (today - timedelta(days=22)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")
    r = _get("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
             + requests.utils.quote(article.replace(" ", "_"), safe="") + f"/daily/{start}/{end}", None)
    if r.status_code != 200:
        return None
    return {i["timestamp"][:8]: int(i["views"]) for i in r.json().get("items", [])} or None


def day_stats(days, today):
    """Pour chaque jour complet récent : z-score et rapport à la normale des 7 jours précédents."""
    out = {}
    for back in range(1, 9):
        d = today - timedelta(days=back)
        key = d.strftime("%Y%m%d")
        if key not in days:
            continue
        base = [days.get((d - timedelta(days=k)).strftime("%Y%m%d")) for k in range(1, 8)]
        base = [b for b in base if b is not None]
        if len(base) < 4:
            continue
        lb = [math.log1p(b) for b in base]
        mean = sum(lb) / len(lb)
        sd = (sum((x - mean) ** 2 for x in lb) / (len(lb) - 1)) ** 0.5
        avg = sum(base) / len(base)
        out[key] = {"n": days[key], "z": round((math.log1p(days[key]) - mean) / (sd + 0.3), 2),
                    "ratio": round(days[key] / avg, 2) if avg > 0 else None}
    return out


def media_for_events(events, budget_s=540):
    """events : liste de (event_id, titre). Renvoie event_id -> {mots, article, presse:{jour:..}, wiki:{jour:..}}."""
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    wmap = json.loads(MAP_FILE.read_text()) if MAP_FILE.exists() else {}
    out, t0, gdelt_fail, last_gdelt = {}, time.time(), 0, 0.0
    for eid, title in events:
        if time.time() - t0 > budget_s:
            break
        kw = keywords(title)
        if not kw:
            continue
        rec = {"mots": " ".join(kw), "article": None, "presse": {}, "wiki": {}}
        try:
            if not wmap.get(eid):
                art = wiki_article(kw)
                if art:
                    wmap[eid] = art
            rec["article"] = wmap.get(eid)
            if rec["article"]:
                v = wiki_views(rec["article"], today)
                if v:
                    rec["wiki"] = day_stats(v, today)
        except (requests.RequestException, ValueError):
            pass
        if gdelt_fail < 4:  # GDELT limite à une requête toutes les 5 s ; on abandonne s'il refuse plusieurs fois
            try:
                time.sleep(max(0.0, 5.5 - (time.time() - last_gdelt)))
                g = gdelt_counts(kw)
                last_gdelt = time.time()
                if g:
                    rec["presse"] = day_stats(g, today)
                    gdelt_fail = 0
                else:
                    gdelt_fail += 1
            except requests.RequestException:
                gdelt_fail += 1
        out[eid] = rec
    MAP_FILE.parent.mkdir(parents=True, exist_ok=True)
    MAP_FILE.write_text(json.dumps(wmap, ensure_ascii=False, indent=0, sort_keys=True))
    n_p = sum(1 for r in out.values() if r["presse"])
    n_w = sum(1 for r in out.values() if r["wiki"])
    print(f"médias : {len(out)} événements, presse (GDELT) pour {n_p}, Wikipédia pour {n_w}")
    return out


if __name__ == "__main__":
    for t in ["Russia x Ukraine ceasefire agreement by...?", "Will the U.S. invade Iran before 2027?", "Netanyahu out by...?",
              "US announces end of Iranian blockade by...?", "Pete Hegseth out as Secretary of Defense by...",
              "Will China invade Taiwan by December 31, 2027?", "How many different countries will Israel strike in 2026?"]:
        print(t, "->", keywords(t))
