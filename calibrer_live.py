"""Réglage du mode live à partir du journal live_log.jsonl : seuil de pression et poids des xG."""
import datetime, json, math, os

JOURNAL = os.environ.get("LOG_PATH", "live_log.jsonl")
SORTIE = os.environ.get("SORTIE_PATH", "calibration_live.json")
PRIOR = [1.4, 1.1]
SEUILS = [0.2, 0.3, 0.4, 0.5, 0.6]
TAUS = [0, 10, 30, 60, 120, 10 ** 9]

def exg(s):
    return s["xg"] if s["xg"] is not None else 0.30 * s["sot"] + 0.04 * max(0, s["tot"] - s["sot"]) + 0.03 * s["cor"]

def lire():
    suivis, finals = {}, {}
    try:
        lignes = open(JOURNAL, encoding="utf-8").read().splitlines()
    except FileNotFoundError:
        return suivis, finals
    for ligne in lignes:
        try:
            r = json.loads(ligne)
        except json.JSONDecodeError:
            continue
        if r.get("final"):
            finals[r["fid"]] = (r["gh"], r["ga"])
        elif "snap" in r and len(r["snap"]) == 2:
            suivis.setdefault(r["fid"], []).append(r)
    for seq in suivis.values():
        seq.sort(key=lambda r: r["t"])
    return suivis, finals

def par_equipe(r):
    """Renvoie (snapshot domicile, snapshot extérieur) d'après les noms."""
    a, b = r["snap"]
    return (a, b) if a["nom"] == r["h"] or b["nom"] != r["h"] else (b, a)

def pression(cur, ref):
    sortie = []
    for s, r0 in zip(par_equipe(cur), par_equipe(ref)):
        dda = min(30, s["da"] - r0["da"]) if s["da"] is not None and r0["da"] is not None else 0
        sortie.append(exg(s) - exg(r0) + 0.01 * dda)
    return sortie

def melange(lam, xg, t, tau):
    obs = xg * 93 / max(t, 1)
    post = (tau * lam + t * obs) / (tau + t) if tau < 10 ** 8 else lam
    return min(2.5 * lam, max(0.4 * lam, post))

def log_poisson(k, lam):
    lam = max(lam, 1e-6)
    return k * math.log(lam) - lam - math.lgamma(k + 1)

def main():
    suivis, finals = lire()
    fen = []
    for seq in suivis.values():
        for i, cur in enumerate(seq):
            refs = [x for x in seq[:i] if 4 <= cur["t"] - x["t"] <= 16]
            nxts = [x for x in seq[i + 1:] if 5 <= x["t"] - cur["t"] <= 16]
            if refs and nxts:
                ph, pa = pression(cur, refs[0])
                fen.append((ph, pa, nxts[0]["gh"] > cur["gh"], nxts[0]["ga"] > cur["ga"]))
    base = sum(x[2] + x[3] for x in fen) / (2 * len(fen)) if fen else None
    seuils, reco = [], None
    for thr in SEUILS:
        alertes = [x[2] for x in fen if x[0] >= thr and x[0] >= 1.5 * x[1]] + [x[3] for x in fen if x[1] >= thr and x[1] >= 1.5 * x[0]]
        taux = sum(alertes) / len(alertes) if alertes else None
        seuils.append({"seuil": thr, "n": len(alertes), "taux": taux, "lift": taux / base if taux is not None and base else None})
        if reco is None and len(alertes) >= 30 and taux is not None and base and taux >= 1.3 * base and taux - base >= 0.05:
            reco = thr
    lignes = []
    for fid, seq in suivis.items():
        if fid in finals:
            for r in seq:
                if 10 <= r["t"] <= 85:
                    lignes.append((r, finals[fid]))
    taus, tau_reco = [], None
    for tau in TAUS:
        ll = 0.0
        for r, (fh, fa) in lignes:
            sh, sa = par_equipe(r)
            f = (93 - r["t"]) / 93
            ll += log_poisson(max(0, fh - r["gh"]), melange(PRIOR[0], exg(sh), r["t"], tau) * f)
            ll += log_poisson(max(0, fa - r["ga"]), melange(PRIOR[1], exg(sa), r["t"], tau) * f)
        taus.append({"tau": tau if tau < 10 ** 8 else None, "ll": ll / (2 * len(lignes)) if lignes else None})
    if len(lignes) >= 300:
        tau_reco = max(taus, key=lambda x: x["ll"])["tau"]
    manque = []
    if reco is None:
        manque.append("seuil : pas assez d'alertes (30 minimum) ou pas de gain net par rapport au hasard")
    if tau_reco is None and len(lignes) < 300:
        manque.append(f"poids des xG : {len(lignes)} instantanés avec score final, 300 nécessaires")
    sortie = {"maj": datetime.date.today().isoformat(), "n_matchs": len(suivis), "n_fenetres": len(fen), "taux_base": base,
              "seuils": seuils, "seuil_recommande": reco, "tau": taus, "n_tau": len(lignes), "tau_recommande": tau_reco,
              "message": "; ".join(manque) if manque else "Réglages recommandés calculés sur le journal."}
    json.dump(sortie, open(SORTIE, "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps(sortie, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
