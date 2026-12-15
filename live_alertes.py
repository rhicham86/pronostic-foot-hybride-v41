"""Alertes de pression offensive en direct, exécutées par GitHub Actions (sans le téléphone)."""
import datetime, json, math, os, sys, unicodedata, urllib.request

API = os.environ.get("API_BASE", "https://v3.football.api-sports.io")
NTFY = os.environ.get("NTFY_URL", "https://ntfy.sh")
CLE, SUJET = os.environ.get("API_FOOTBALL_KEY", ""), os.environ.get("NTFY_TOPIC", "")
ETAT = os.environ.get("ETAT_PATH", "live_state.json")
JOURNAL = os.environ.get("LOG_PATH", "live_log.jsonl")
LIGUES = [39, 40, 41, 42, 43, 179, 180, 183, 184, 78, 79, 135, 136, 140, 141, 61, 62, 88, 144, 94, 203, 197]
PRIOR = [1.4, 1.1]   # buts attendus génériques (domicile, extérieur)

def appel(chemin):
    r = urllib.request.Request(f"{API}/{chemin}", headers={"x-apisports-key": CLE})
    d = json.load(urllib.request.urlopen(r, timeout=30))
    if d.get("errors"):
        raise RuntimeError(str(d["errors"]))
    return d["response"]

def norm(s):
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")

def journaliser(rec):
    """Ajoute une ligne au journal (statistiques et scores) servant à régler les seuils plus tard."""
    with open(JOURNAL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def tronquer_journal(max_lignes=20000):
    try:
        lignes = open(JOURNAL, encoding="utf-8").read().splitlines()
    except FileNotFoundError:
        return
    if len(lignes) > max_lignes:
        open(JOURNAL, "w", encoding="utf-8").write("\n".join(lignes[-max_lignes:]) + "\n")

def dernier_but(fid):
    try:
        evs = [e for e in appel(f"fixtures/events?fixture={fid}") if e.get("type") == "Goal" and e.get("detail") != "Missed Penalty"]
    except Exception:
        return ""
    if not evs:
        return ""
    e = evs[-1]
    nom = (e.get("player") or {}).get("name") or "buteur inconnu"
    return f" · {nom} ({e['team']['name']}), {e['time']['elapsed']}'"

def notifier(titre, message):
    corps = json.dumps({"topic": SUJET, "title": titre, "message": message, "priority": 4, "tags": ["soccer"]}).encode()
    req = urllib.request.Request(NTFY, data=corps, headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=30).read()

def stat(a, t):
    for s in a:
        if str(s["type"]).lower() == t and s["value"] is not None:
            try:
                return float(str(s["value"]).rstrip("%"))
            except ValueError:
                return None
    return None

def instantane(st):
    out = []
    for s in st:
        a = s["statistics"]
        out.append({"id": s["team"]["id"], "nom": s["team"]["name"], "sot": stat(a, "shots on goal") or 0,
                    "tot": stat(a, "total shots") or 0, "cor": stat(a, "corner kicks") or 0,
                    "xg": stat(a, "expected_goals"), "da": stat(a, "dangerous attacks")})
    return out

def exg(s):
    return s["xg"] if s["xg"] is not None else 0.30 * s["sot"] + 0.04 * max(0, s["tot"] - s["sot"]) + 0.03 * s["cor"]

def pression(histo, t, snap, seuil):
    ref = next((h for h in histo if 4 <= t - h["t"] <= 16), None)
    if not ref:
        return None
    w = t - ref["t"]
    res = []
    for i, s in enumerate(snap):
        r = next((x for x in ref["snap"] if x["id"] == s["id"]), ref["snap"][i])
        dda = min(30, s["da"] - r["da"]) if s["da"] is not None and r["da"] is not None else 0
        p = exg(s) - exg(r) + 0.01 * dda
        taux = 0.5 * p * 10 / w + 0.5 * PRIOR[i] * 10 / 93
        res.append({"nom": s["nom"], "id": s["id"], "p": p, "proba": 1 - math.exp(-taux)})
    return w, [x for i, x in enumerate(res) if x["p"] >= seuil and x["p"] >= 1.5 * res[1 - i]["p"]]

def main():
    if not CLE or not SUJET:
        sys.exit("Secrets API_FOOTBALL_KEY et NTFY_TOPIC requis.")
    conf = json.load(open("suivi.json", encoding="utf-8"))
    noms = [norm(n) for n in conf.get("equipes", [])]
    if not noms and not conf.get("tout_suivre"):
        print("Aucune équipe à suivre dans suivi.json."); return
    try:
        etat = json.load(open(ETAT, encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        etat = {}
    snaps, alertes = etat.get("snaps", {}), etat.get("alertes", {})
    scores = etat.get("scores", {})
    lives = [f for f in appel("fixtures?live=all") if f["league"]["id"] in LIGUES]
    actifs = set()
    for f in lives:
        fid, t = str(f["fixture"]["id"]), f["fixture"]["status"]["elapsed"] or 0
        h, a = f["teams"]["home"]["name"], f["teams"]["away"]["name"]
        if not (conf.get("tout_suivre") or any(n in norm(h) or n in norm(a) for n in noms)):
            continue
        gh, ga = f["goals"]["home"] or 0, f["goals"]["away"] or 0
        vu = scores.get(fid)
        if vu and gh + ga > vu[0] + vu[1]:
            notifier("⚽ But !", f"BUT ! {h} {gh}-{ga} {a} ({t}'){dernier_but(fid)}")
            print("but", h, a, gh, ga)
        elif vu and gh + ga < vu[0] + vu[1]:
            notifier("But annulé ?", f"Le score revient à {h} {gh}-{ga} {a} ({t}')")
        scores[fid] = [gh, ga]
        if t == 0 or f["fixture"]["status"]["short"] == "HT":
            continue
        actifs.add(fid)
        snap = instantane(appel(f"fixtures/statistics?fixture={fid}"))
        if len(snap) != 2:
            continue
        g0 = f["goals"]
        journaliser({"fid": int(fid), "ts": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"), "t": t,
                     "statut": f["fixture"]["status"]["short"], "h": h, "a": a,
                     "gh": g0["home"] or 0, "ga": g0["away"] or 0, "snap": snap})
        histo = snaps.get(fid, [])
        taux = [min(2.5 * PRIOR[i], max(0.4 * PRIOR[i], (30 * PRIOR[i] + t * exg(s) * 93 / max(t, 1)) / (30 + t))) * 10 / 93
                for i, s in enumerate(snap)]
        chance = 1 - math.exp(-sum(taux))
        cle_tot = f"{fid}-tot"
        if chance >= conf.get("chance", 0.35) and not (cle_tot in alertes and t - alertes[cle_tot] < 10):
            alertes[cle_tot] = t
            notifier(f"Chance de but ({t}')",
                     f"Environ {round(chance * 100)} % d'un but d'ici 10 min. {h} {g0['home'] or 0}-{g0['away'] or 0} {a} "
                     f"· tirs cadrés {int(snap[0]['sot'])}-{int(snap[1]['sot'])}")
            print("chance de but", h, a, t)
        r = pression(histo, t, snap, conf.get("seuil", 0.40))
        histo.append({"t": t, "snap": snap}); snaps[fid] = histo[-6:]
        if not r:
            continue
        w, declenche = r
        for x in declenche:
            cle = f"{fid}-{x['id']}"
            if cle in alertes and t - alertes[cle] < 10:
                continue
            alertes[cle] = t
            g = f["goals"]
            notifier(f"Pression : {x['nom']} ({t}')",
                     f"xG {x['p']:+.2f} en {w} min, environ {round(x['proba'] * 100)} % de marquer d'ici 10 min. "
                     f"{h} {g['home'] or 0}-{g['away'] or 0} {a}")
            print("alerte", x["nom"], t)
    finalises = etat.get("finalises", [])
    en_cours = {str(f["fixture"]["id"]) for f in lives}
    for fid in [k for k in snaps if k not in en_cours and int(k) not in finalises][:3]:
        try:
            r = appel(f"fixtures?id={fid}")[0]
        except Exception as e:
            print("résultat final indisponible", fid, e); continue
        if r["fixture"]["status"]["short"] in ("FT", "AET", "PEN"):
            journaliser({"final": True, "fid": int(fid), "gh": r["goals"]["home"] or 0, "ga": r["goals"]["away"] or 0,
                         "statut": r["fixture"]["status"]["short"]})
            finalises.append(int(fid))
    tronquer_journal()
    etat = {"scores": {k: v for k, v in scores.items() if k in en_cours}, "finalises": finalises[-300:], "snaps": {k: v for k, v in snaps.items() if k in actifs},
            "alertes": {k: v for k, v in alertes.items() if k.split("-")[0] in actifs}}
    json.dump(etat, open(ETAT, "w", encoding="utf-8"))
    print(len(lives), "match(s) live,", len(actifs), "suivi(s)")

if __name__ == "__main__":
    main()
