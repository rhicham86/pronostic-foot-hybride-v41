"""Hybride Dixon-Coles + CatBoost + Platt : Over 2,5 et BTTS (18 variables)."""
import io, json, urllib.request
from collections import defaultdict, deque
import numpy as np, pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from catboost import CatBoostClassifier, CatBoostRegressor
from xgboost import XGBClassifier
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = "https://www.football-data.co.uk/"
LIGUES = "E0 E1 E2 E3 EC SC0 SC1 SC2 SC3 D1 D2 I1 I2 SP1 SP2 F1 F2 N1 B1 P1 T1 G1".split()
SAISONS = ["1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526", "2627"]
COLS = ["Div", "Date", "Time", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HST", "AST", "HS", "AS", "HC", "AC", "Avg>2.5", "Avg<2.5", "AvgH", "AvgD", "AvgA"]

def lire(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    brut = urllib.request.urlopen(req, timeout=60).read()
    return pd.read_csv(io.BytesIO(brut), encoding="latin-1", on_bad_lines="skip") \
             .rename(columns={"ï»¿Div": "Div", "BbAv>2.5": "Avg>2.5", "BbAv<2.5": "Avg<2.5", "BbAvH": "AvgH", "BbAvD": "AvgD", "BbAvA": "AvgA"})

def charger():
    parts = []
    for s in SAISONS:
        for l in LIGUES:
            try:
                d = lire(f"{BASE}mmz4281/{s}/{l}.csv").reindex(columns=COLS)
            except Exception as err:
                print("ignoré", s, l, err); continue
            d["saison"] = s
            parts.append(d.dropna(subset=["HomeTeam", "FTHG"]))
    futurs = lire(BASE + "fixtures.csv").reindex(columns=COLS)
    futurs = futurs[futurs.Div.isin(LIGUES)].copy()
    futurs[["FTHG", "FTAG", "HST", "AST"]] = np.nan
    futurs["saison"] = SAISONS[-1]
    df = pd.concat(parts + [futurs], ignore_index=True)
    df["Date"] = pd.to_datetime(df.Date, dayfirst=True, format="mixed")
    df = df.drop_duplicates(["Div", "Date", "HomeTeam", "AwayTeam"], keep="first")
    # nettoyage : les fichiers source contiennent parfois des valeurs impossibles
    for c in COLS[COLS.index("FTHG"):]:
        v = pd.to_numeric(df[c], errors="coerce")
        df[c] = v.where(v > 1) if c.startswith("Avg") else v.where(v >= 0)
    df = df[~(df.FTHG.notna() & df.FTAG.isna())]
    return df.sort_values("Date").reset_index(drop=True)

XI, REG = 0.0019, 1.0   # vitesse d'oubli et régularisation, réglées par regler_dc

def ajuster_dc(h, date, xi=None, reg=None):
    """Poisson pondéré dans le temps, puis correction rho de Dixon-Coles."""
    xi = XI if xi is None else xi
    reg = REG if reg is None else reg
    equipes = sorted(set(h.HomeTeam) | set(h.AwayTeam))
    ix = {e: i for i, e in enumerate(equipes)}
    n = len(equipes)
    i, j = h.HomeTeam.map(ix).values, h.AwayTeam.map(ix).values
    x, y = h.FTHG.values, h.FTAG.values
    w = np.exp(-xi * (date - h.Date).dt.days.values)
    def f(p):
        a, d, c, dom = p[:n], p[n:2*n], p[-2], p[-1]
        l = np.exp(c + dom + a[i] - d[j]); m = np.exp(c + a[j] - d[i])
        perte = np.sum(w * (l - x*np.log(l) + m - y*np.log(m))) + 0.5*reg*np.sum(p[:2*n]**2)
        gl, gm = w*(l - x), w*(m - y)
        g = np.zeros_like(p)
        g[:n] = np.bincount(i, gl, n) + np.bincount(j, gm, n)
        g[n:2*n] = -np.bincount(j, gl, n) - np.bincount(i, gm, n)
        g[:2*n] += reg * p[:2*n]
        g[-2], g[-1] = gl.sum() + gm.sum(), gl.sum()
        return perte, g
    p = minimize(f, np.zeros(2*n + 2), jac=True, method="L-BFGS-B").x
    l = np.exp(p[-2] + p[-1] + p[i] - p[n + j]); m = np.exp(p[-2] + p[j] - p[n + i])
    def nll_rho(r):
        t = np.ones_like(l)
        for masque, val in [((x == 0) & (y == 0), 1 - l*m*r), ((x == 0) & (y == 1), 1 + l*r),
                            ((x == 1) & (y == 0), 1 + m*r), ((x == 1) & (y == 1), np.full_like(l, 1 - r))]:
            t[masque] = val[masque]
        return -np.sum(w * np.log(np.clip(t, 1e-9, None)))
    rho = minimize_scalar(nll_rho, bounds=(-0.2, 0.2), method="bounded").x
    return p, ix, n, rho

def proba_dc(modele, dom, ext):
    p, ix, n, rho = modele
    a = lambda e: p[ix[e]] if e in ix else 0.0
    d = lambda e: p[n + ix[e]] if e in ix else 0.0
    l = np.exp(p[-2] + p[-1] + a(dom) - d(ext)); m = np.exp(p[-2] + a(ext) - d(dom))
    k = np.arange(11)
    fact = np.cumprod(np.r_[1, k[1:]])
    M = np.outer(np.exp(-l) * l**k / fact, np.exp(-m) * m**k / fact)
    M[0, 0] *= 1 - l*m*rho; M[0, 1] *= 1 + l*rho; M[1, 0] *= 1 + m*rho; M[1, 1] *= 1 - rho
    M /= M.sum()
    over = M[np.add.outer(k, k) > 2].sum()
    return l, m, over, M[1:, 1:].sum()

def variables(df):
    rh, ra = defaultdict(float), defaultdict(float)
    elo = defaultdict(lambda: 1500.0)
    hist = defaultdict(lambda: deque(maxlen=10))
    dernier, dc, lignes = {}, {}, {}
    ghat = lambda r: np.sign(r) * (10 ** (abs(r) / 3) - 1)
    def forme(e):
        if not hist[e]:
            return [np.nan] * 8
        v = np.array(hist[e], float)
        w = 0.85 ** np.arange(len(v) - 1, -1, -1)
        return [np.sum(w[~np.isnan(c)] * c[~np.isnan(c)]) / w[~np.isnan(c)].sum()
                if (~np.isnan(c)).any() else np.nan for c in v.T]
    def tirs(e):
        """Approximation des xG : 0,30 par tir cadré et 0,04 par autre tir (constantes fixes)."""
        v = np.array(hist[e], float)
        if len(v) == 0:
            return [np.nan] * 3
        w = 0.85 ** np.arange(len(v) - 1, -1, -1)
        xg = 0.30 * v[:, 2] + 0.04 * (v[:, 4] - v[:, 2])
        xgc = 0.30 * v[:, 3] + 0.04 * (v[:, 5] - v[:, 3])
        sortie = []
        for c in (xg, xgc, v[:, 0] - xg):
            ok = ~np.isnan(c)
            sortie.append(float(np.sum(w[ok] * c[ok]) / w[ok].sum()) if ok.any() else np.nan)
        return sortie
    def series(e):
        v = np.array(hist[e], float)
        if len(v) < 3:
            return [np.nan] * 6
        gf, ga = v[:, 0], v[:, 1]
        pts = np.where(gf > ga, 3, np.where(gf == ga, 1, 0))
        invaincu = 0
        for p in pts[::-1]:
            if p == 0:
                break
            invaincu += 1
        return [float(pts[-5:].sum()), invaincu, float((gf + ga > 2.5).mean()),
                float(((gf > 0) & (ga > 0)).mean()), float((ga == 0).mean()), float((gf == 0).mean())]
    divs = {}
    for r in df.itertuples():
        divs[(r.saison, r.HomeTeam)] = r.Div
    def chgt(e, sais, L):
        avant = divs.get((SAISONS[max(SAISONS.index(sais) - 1, 0)], e), L)
        return RANG.get(avant, 1) - RANG.get(L, 1)
    for date, jour in df.groupby("Date"):
        for idx, r in jour.iterrows():          # 1) variables AVANT le match
            L, h, a = r.Div, r.HomeTeam, r.AwayTeam
            if L not in dc or (date - dc[L][0]).days >= 30:
                passe = df[(df.Div == L) & (df.Date < date) & df.FTHG.notna()
                           & (df.Date >= date - pd.Timedelta(days=730))]
                if len(passe) >= 150:
                    dc[L] = (date, ajuster_dc(passe, date))
            if L not in dc:
                continue
            repos = [min((date - dernier[e]).days, 30) if e in dernier else np.nan for e in (h, a)]
            lignes[idx] = [*proba_dc(dc[L][1], h, a), rh[h], ra[a], *forme(h)[:4], *forme(a)[:4],
                           *repos, LIGUES.index(L), ghat(rh[h]) - ghat(ra[a]),
                           *forme(h)[4:], *forme(a)[4:], chgt(h, r.saison, L), chgt(a, r.saison, L),
                           *tirs(h), *tirs(a), *series(h), *series(a),
                           elo[h], elo[a], elo[h] - elo[a]]
        for _, r in jour.dropna(subset=["FTHG"]).iterrows():   # 2) mise à jour APRÈS
            h, a = r.HomeTeam, r.AwayTeam
            e = (r.FTHG - r.FTAG) - (ghat(rh[h]) - ghat(ra[a]))
            delta = np.sign(e) * 3 * np.log10(1 + abs(e)) * 0.035
            rh[h] += delta; ra[h] += 0.7 * delta
            ra[a] -= delta; rh[a] -= 0.7 * delta
            # Elo : avantage du terrain 60, K = 20, bonus selon l'écart de buts
            dr = elo[h] + 60 - elo[a]
            attendu = 1 / (1 + 10 ** (-dr / 400))
            reel = 1.0 if r.FTHG > r.FTAG else 0.5 if r.FTHG == r.FTAG else 0.0
            g = abs(r.FTHG - r.FTAG)
            bonus = 1.0 if g <= 1 else 1.5 if g == 2 else (11 + g) / 8
            elo[h] += 20 * bonus * (reel - attendu); elo[a] -= 20 * bonus * (reel - attendu)
            hist[h].append([r.FTHG, r.FTAG, r.HST, r.AST, r.HS, r["AS"], r.HC, r.AC])
            hist[a].append([r.FTAG, r.FTHG, r.AST, r.HST, r["AS"], r.HS, r.AC, r.HC])
            dernier[h] = dernier[a] = date
    noms = ["lambda", "mu", "p_over", "p_btts", "pi_dom", "pi_ext",
            *[f"{c}_{v}" for c in ("dom", "ext") for v in ("bp", "bc", "tc_pour", "tc_contre")],
            "repos_dom", "repos_ext", "ligue", "diff_pi",
            *[f"{c}_{v}" for c in ("dom", "ext") for v in ("tirs", "tirs_c", "corn", "corn_c")], "chgt_dom", "chgt_ext",
            *[f"{c}_{v}" for c in ("dom", "ext") for v in ("xg", "xg_c", "fin")],
            *[f"{c}_{v}" for c in ("dom", "ext") for v in ("pts5", "invaincu", "over10", "btts10", "cs10", "fts10")],
            "elo_dom", "elo_ext", "elo_diff"]
    return pd.DataFrame.from_dict(lignes, orient="index", columns=noms)

def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)

def entrainer(Xa, ya, Xc, yc, Xt):
    cb = CatBoostClassifier(iterations=400, depth=4, learning_rate=0.02, l2_leaf_reg=8,
                            loss_function="Logloss", random_seed=42, verbose=False)
    cb.fit(Xa, ya)
    platt = LogisticRegression().fit(logit(cb.predict_proba(Xc)[:, 1]), yc)
    return platt.predict_proba(logit(cb.predict_proba(Xt)[:, 1]))[:, 1]

RANG = {"E1": 2, "E2": 3, "E3": 4, "EC": 5, "SC1": 2, "SC2": 3, "SC3": 4, "D2": 2, "I2": 2, "SP2": 2, "F2": 2}
cle = lambda r: f"{r.Div}|{r.HomeTeam}|{r.AwayTeam}|{r.Date.date()}"

def heure_utc(r):
    try:   # heures de football-data : heure britannique
        return pd.Timestamp(f"{r.Date.date()} {r.Time}").tz_localize("Europe/London").tz_convert("UTC").isoformat()
    except (ValueError, TypeError):
        return None

def regler_dc(df):
    """Choisit l'oubli et la régularisation de Dixon-Coles sur les 2 dernières années, hors échantillon.
    L'avantage du terrain est déjà estimé séparément pour chaque championnat."""
    ligues = [l for l in ("E0", "D1", "I1", "SP1", "F1") if l in set(df.Div)] or sorted(set(df.Div))[:3]
    joues = df[df.FTHG.notna()]
    fin = joues.Date.max()
    grille = []
    for xi in (0.0010, 0.0019, 0.0030):
        for reg in (0.2, 1.0):
            ll, n = 0.0, 0
            for L in ligues:
                g = joues[joues.Div == L]
                for t in pd.date_range(fin - pd.Timedelta(days=730), fin, freq="30D"):
                    passe = g[(g.Date < t) & (g.Date >= t - pd.Timedelta(days=730))]
                    test = g[(g.Date >= t) & (g.Date < t + pd.Timedelta(days=30))]
                    if len(passe) < 150 or not len(test):
                        continue
                    mod = ajuster_dc(passe, t, xi, reg)
                    for r in test.itertuples():
                        l, m = proba_dc(mod, r.HomeTeam, r.AwayTeam)[:2]
                        ll += r.FTHG * np.log(l) - l + r.FTAG * np.log(m) - m
                        n += 1
            if n:
                grille.append({"xi": xi, "reg": reg, "ll": ll / n, "n": n})
    if not grille:
        return XI, REG, []
    best = max(grille, key=lambda x: x["ll"])
    return best["xi"], best["reg"], grille

def buts_poisson(d, X, cols, app, test):
    """Buts attendus (domicile, extérieur) par CatBoost à perte de Poisson."""
    lam = []
    for buts in (d.FTHG, d.FTAG):
        cb = CatBoostRegressor(iterations=500, depth=4, learning_rate=0.02, l2_leaf_reg=8,
                               loss_function="Poisson", random_seed=42, verbose=False)
        cb.fit(X.loc[app, cols], buts[app])
        lam.append(cb.predict(X.loc[test, cols], prediction_type="Exponent"))
    return lam[0], lam[1]

def tranches(conf, ok, bornes=(0.5, 0.55, 0.6, 0.65, 0.7, 1.01)):
    """Taux de réussite observé par tranche de confiance (prédictions hors échantillon)."""
    conf, ok = np.asarray(conf), np.asarray(ok, dtype=float)
    res = []
    for lo, hi in zip(bornes[:-1], bornes[1:]):
        m = (conf >= lo) & (conf < hi)
        res.append({"lo": lo, "hi": min(hi, 1.0), "n": int(m.sum()), "taux": float(ok[m].mean()) if m.any() else None})
    return res

def reseau(graine):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, early_stopping=True, validation_fraction=0.15,
                                       n_iter_no_change=8, max_iter=150, batch_size=512, random_state=graine))

def moyenne_reseaux(Xa, Ya, Xt, graines):
    """Moyenne des probabilités de plusieurs réseaux entraînés avec des graines différentes."""
    n = max(1, int(graines))
    P = sum(reseau(g).fit(Xa, Ya).predict_proba(Xt) for g in range(n))
    return P / n

def poisson3(l, m):
    k = np.arange(11)
    fact = np.cumprod(np.r_[1, k[1:]])
    pl = np.exp(-l[:, None]) * l[:, None] ** k / fact
    pm = np.exp(-m[:, None]) * m[:, None] ** k / fact
    M = pl[:, :, None] * pm[:, None, :]
    M /= M.sum((1, 2), keepdims=True)
    return np.stack([(M * (k[:, None] > k[None, :])).sum((1, 2)), (M * (k[:, None] == k[None, :])).sum((1, 2)),
                     (M * (k[:, None] < k[None, :])).sum((1, 2))], 1)

def rps(P, y):
    c = np.cumsum(P, 1)[:, :2]
    o = np.cumsum(np.eye(3)[np.asarray(y)], 1)[:, :2]
    return float(np.mean(np.sum((c - o) ** 2, 1) / 2))

def trois_issues(d, X, joue, num, futur, cols, dl=(False, 1, 'auto')):
    """1X2 : CatBoost multiclasse fusionné avec Poisson, appris sur le passé seulement."""
    X = X[cols]
    y = pd.Series(np.select([d.FTHG > d.FTAG, d.FTHG == d.FTAG], [0, 1], 2), index=d.index)
    dc = pd.DataFrame(poisson3(X["lambda"].values, X["mu"].values), index=d.index)
    cotes = d[["AvgH", "AvgD", "AvgA"]]
    inv = 1 / cotes
    marche = inv.div(inv.sum(axis=1, skipna=False), axis=0)
    def cat(app, test):
        cb = CatBoostClassifier(iterations=400, depth=4, learning_rate=0.03, l2_leaf_reg=8,
                                loss_function="MultiClass", random_seed=42, verbose=False)
        cb.fit(X.loc[app], y[app])
        return pd.DataFrame(cb.predict_proba(X.loc[test]), index=test)
    z = lambda c, idx, e=None: np.log(np.clip(np.hstack([c.loc[idx].values, dc.loc[idx].values] + ([e.loc[idx].values] if e is not None else [])), 1e-6, 1))
    def fusion(oof, app, c_test, test, e=None):
        reg = LogisticRegression(max_iter=500).fit(z(oof, app, e), y[app])
        return pd.DataFrame(reg.predict_proba(z(c_test, test, e)), index=test)
    oof = pd.concat([cat(d.index[joue & (num < k)], d.index[joue & (num == k)])
                     for k in range(2, len(SAISONS)) if (joue & (num == k)).any()])
    F = [fusion(oof, d.index[joue & (num >= 2) & (num < k)], oof, d.index[joue & (num == k)])
         for k in range(4, len(SAISONS)) if (joue & (num == k)).any()]
    oof_d3, gain3, utiliser3 = None, None, False
    if dl[0]:
        def idx_k(k, avant):
            return d.index[joue & ((num < k) if avant else (num == k))]
        oof_d3 = pd.concat([pd.DataFrame(moyenne_reseaux(X.loc[idx_k(k, True)], y[idx_k(k, True)].values, X.loc[idx_k(k, False)], dl[1]),
                                         index=idx_k(k, False))
                            for k in range(2, len(SAISONS)) if (joue & (num == k)).any()])
        Fd = [fusion(oof, d.index[joue & (num >= 2) & (num < k)], oof, d.index[joue & (num == k)], oof_d3)
              for k in range(4, len(SAISONS)) if (joue & (num == k)).any()]
        p_dl, p_base = pd.concat(Fd), pd.concat(F)
        gain3 = float(log_loss(y[p_base.index], p_base.values, labels=[0, 1, 2]) - log_loss(y[p_base.index], p_dl.loc[p_base.index].values, labels=[0, 1, 2]))
        utiliser3 = dl[2] is True or gain3 >= 0.002
        if utiliser3:
            F = [p_dl]
    p = pd.concat(F); v = y[p.index]
    b = {"logloss": log_loss(v, p.values, labels=[0, 1, 2]), "rps": rps(p.values, v),
         "logloss_dc": log_loss(v, dc.loc[p.index].values, labels=[0, 1, 2]), "rps_dc": rps(dc.loc[p.index].values, v)}
    b["fiab"] = tranches(p.values.max(1), p.values.argmax(1) == v.values, (0.33, 0.4, 0.45, 0.5, 0.55, 0.6, 1.01))
    b["modeles"] = {"Dixon-Coles": b["logloss_dc"], "CatBoost": log_loss(v, oof.loc[p.index].values, labels=[0, 1, 2]),
                    "Fusion": b["logloss"]}
    if oof_d3 is not None:
        b["modeles"]["Réseau MLP"] = log_loss(v, oof_d3.loc[p.index].values, labels=[0, 1, 2])
        b["modeles"]["Fusion sans réseau"] = log_loss(v, p_base.loc[p.index].values, labels=[0, 1, 2])
        b["deep_learning"] = {"gain_logloss": gain3, "retenu": bool(utiliser3)}
    m = marche.loc[p.index].dropna()
    if len(m):
        b["marche"] = {"n": len(m), "rps_marche": rps(m.values, y[m.index]), "rps_modele": rps(p.loc[m.index].values, y[m.index]),
                       "logloss_marche": log_loss(y[m.index], m.values, labels=[0, 1, 2]),
                       "logloss_modele": log_loss(y[m.index], p.loc[m.index].values, labels=[0, 1, 2])}
    f = d.index[futur]
    if not len(f):
        return b, *(np.empty((0, 3)) for _ in range(6))
    cf = cat(d.index[joue], f)
    fin_d3 = (pd.DataFrame(moyenne_reseaux(X.loc[d.index[joue]], y[d.index[joue]].values, X.loc[f], dl[1]), index=f)
              if oof_d3 is not None else None)
    final = fusion(oof, oof.index, cf, f, pd.concat([oof_d3, fin_d3]) if utiliser3 else None)
    dl3 = fin_d3.values if fin_d3 is not None else np.full((len(f), 3), np.nan)
    return b, final.values, marche.loc[f].values, cotes.loc[f].values, cf.values, dc.loc[f].values, dl3

def avec_marche(d, X, joue, num, futur, y, dc, marche, cols):
    """Modèle + marché : CatBoost avec les probabilités des cotes en variables, puis fusion."""
    K = dc.shape[1]
    Xm = pd.concat([X[cols], marche.add_prefix("m")], axis=1)
    avec = marche.notna().all(axis=1)
    def cat(app, test):
        cb = CatBoostClassifier(iterations=400, depth=4, learning_rate=0.03, l2_leaf_reg=8,
                                loss_function="MultiClass", random_seed=42, verbose=False)
        cb.fit(Xm.loc[app], y[app])
        return pd.DataFrame(cb.predict_proba(Xm.loc[test]), index=test)
    z = lambda c, idx: np.log(np.clip(np.hstack([c.loc[idx].values, dc.loc[idx].values, marche.loc[idx].values]), 1e-6, 1))
    def fusion(oof, app, c_test, test):
        app, test = app[avec[app].values], test[avec[test].values]
        reg = LogisticRegression(max_iter=500).fit(z(oof, app), y[app])
        return pd.DataFrame(reg.predict_proba(z(c_test, test)), index=test)
    oof = pd.concat([cat(d.index[joue & (num < k)], d.index[joue & (num == k)])
                     for k in range(2, len(SAISONS)) if (joue & (num == k)).any()])
    p = pd.concat([fusion(oof, d.index[joue & (num >= 2) & (num < k)], oof, d.index[joue & (num == k)])
                   for k in range(4, len(SAISONS)) if (joue & (num == k)).any()])
    v, labels = y[p.index], list(range(K))
    b = {"n": len(p), "logloss_mm": log_loss(v, p.values, labels=labels),
         "logloss_marche": log_loss(v, marche.loc[p.index].values, labels=labels),
         "logloss_dc": log_loss(v, dc.loc[p.index].values, labels=labels)}
    if K == 3:
        b["rps_mm"], b["rps_marche"] = rps(p.values, v), rps(marche.loc[p.index].values, v)
    f = d.index[futur]
    sortie = np.full((len(f), K), np.nan)
    if len(f):
        r = fusion(oof, oof.index, cat(d.index[joue], f), f)
        sortie[np.isin(f, r.index)] = r.reindex(f[np.isin(f, r.index)]).values
    return b, sortie

def main():
    global XI, REG
    CFG = {"xgboost": True, "poisson_buts": True, "jeux": ["base", "etendu", "etendu+elo", "tout"],
           "deep_learning": "auto", "graines": 3}
    try:
        CFG.update(json.load(open("config_modele.json", encoding="utf-8")))
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    df = charger()
    XI, REG, grille = regler_dc(df)
    print('Dixon-Coles : oubli', XI, 'régularisation', REG)
    X = variables(df)
    d = df.loc[X.index].assign(cote_o=lambda t: t["Avg>2.5"], cote_u=lambda t: t["Avg<2.5"])
    joue = d.FTHG.notna() & (d.saison != SAISONS[0])
    cibles = {"over": (d.FTHG + d.FTAG > 2.5).astype(int), "btts": ((d.FTHG > 0) & (d.FTAG > 0)).astype(int)}
    aujourd = pd.Timestamp.today().normalize()
    futur = d.FTHG.isna() & (d.Date >= aujourd)
    ou, un = 1 / d["Avg>2.5"], 1 / d["Avg<2.5"]
    marche = ou / (ou + un)
    cols = list(X.columns)
    base, etendu = cols[:18], cols[:28]
    elo_c = cols[46:49]
    jeux = {"base": base, "etendu": etendu, "etendu+elo": etendu + elo_c, "tout": cols}
    cols_xgb = jeux["etendu+elo"]
    jeux = {k: v for k, v in jeux.items() if k in CFG["jeux"] or k in ("etendu", "etendu+elo")}
    cols_x12 = etendu
    bilan, probas, faibles, brut, brut_x, brut_d = {}, {}, set(), {}, {}, {}
    num = d.saison.map(SAISONS.index)
    mix = np.full(int(futur.sum()), np.nan)
    def mlp_multi(cols, app, test):
        """Réseau multitâche : Over 2,5 et BTTS appris ensemble, moyenne de plusieurs graines."""
        P = moyenne_reseaux(X.loc[app, cols], np.column_stack([cibles["over"][app], cibles["btts"][app]]),
                            X.loc[test, cols], CFG["graines"])
        return pd.DataFrame(P, index=test, columns=["over", "btts"])
    def xgb(cols, app, y, test):
        m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                          eval_metric="logloss", random_state=42, n_jobs=2)
        m.fit(X.loc[app, cols], y[app])
        return pd.Series(m.predict_proba(X.loc[test, cols])[:, 1], index=test)
    def catboost(cols, idx_app, y, idx_test):
        cb = CatBoostClassifier(iterations=400, depth=4, learning_rate=0.02, l2_leaf_reg=8,
                                loss_function="Logloss", random_seed=42, verbose=False)
        cb.fit(X.loc[idx_app, cols], y[idx_app])
        return pd.Series(cb.predict_proba(X.loc[idx_test, cols])[:, 1], index=idx_test)
    dl_actif = CFG["deep_learning"] in (True, "auto")
    OOF_DL, FIN_DL = {}, {}
    if dl_actif:
        oofm = pd.concat([mlp_multi(cols_xgb, d.index[joue & (num < k)], d.index[joue & (num == k)])
                          for k in range(2, len(SAISONS)) if (joue & (num == k)).any()])
        OOF_DL = {n_: oofm[n_] for n_ in ("over", "btts")}
        if futur.sum():
            fm = mlp_multi(cols_xgb, d.index[joue], d.index[futur])
            FIN_DL = {n_: fm[n_] for n_ in ("over", "btts")}
    for nom, y in cibles.items():
        dc = X["p_" + nom]
        def fusion(brut, app, cat_test, idx_test, avec_cotes=False, extra=None):
            def z(c, idx):
                cols = [logit(c[idx]), logit(dc[idx])] + ([logit(marche[idx])] if avec_cotes else []) + ([logit(e[idx]) for e in (extra if isinstance(extra, list) else [extra])] if extra is not None else [])
                return np.hstack(cols)
            reg = LogisticRegression().fit(z(brut, app), y[app])
            return pd.Series(reg.predict_proba(z(cat_test, idx_test))[:, 1], index=idx_test)
        # 1) prédictions CatBoost hors échantillon, saison par saison, sur tout le passé
        oof = {}
        for jeu, cols in jeux.items():
            P = []
            for k in range(2, len(SAISONS)):
                a, t = d.index[joue & (num < k)], d.index[joue & (num == k)]
                if len(t):
                    P.append(catboost(cols, a, y, t))
            oof[jeu] = pd.concat(P)
        meilleur = lambda idx: min(oof, key=lambda j: log_loss(y[idx], oof[j][idx]))
        # 2) buts attendus : CatBoost avec perte de Poisson (λ domicile, μ extérieur)
        def poisson(idx_app, idx_test):
            lam = []
            for buts in (d.FTHG, d.FTAG):
                cb = CatBoostRegressor(iterations=500, depth=4, learning_rate=0.02, l2_leaf_reg=8,
                                       loss_function="Poisson", random_seed=42, verbose=False)
                cb.fit(X.loc[idx_app, jeux["etendu"]], buts[idx_app])
                lam.append(cb.predict(X.loc[idx_test, jeux["etendu"]], prediction_type="Exponent"))
            l, m = lam
            p = 1 - np.exp(-(l+m)) * (1 + l + m + (l+m)**2/2) if nom == "over" else (1 - np.exp(-l)) * (1 - np.exp(-m))
            return pd.Series(p, index=idx_test)
        pois = (pd.concat([poisson(d.index[joue & (num < k)], d.index[joue & (num == k)])
                           for k in range(2, len(SAISONS)) if (joue & (num == k)).any()])
                if CFG["poisson_buts"] else None)
        # 3) évaluation : fusion avec et sans Poisson, choix appris sur le passé seulement
        var = {False: {}, True: {}} if pois is not None else {False: {}}
        for k in range(3, len(SAISONS)):
            t, passe = d.index[joue & (num == k)], d.index[joue & (num >= 2) & (num < k)]
            if len(t):
                j = meilleur(passe)
                for ap in var:
                    var[ap][k] = fusion(oof[j], passe, oof[j], t, extra=pois if ap else None)
        def avec_poisson(avant):
            perte = {}
            for ap in var:
                p = pd.concat([v for k, v in var[ap].items() if k < avant])
                perte[ap] = log_loss(y[p.index], p)
            return pois is not None and perte[True] < perte[False]
        oof_d = OOF_DL.get(nom)
        F, M, Fd = [], [], []
        for k in sorted(var[False]):
            if k < 4:
                continue
            t, passe = var[False][k].index, d.index[joue & (num >= 2) & (num < k)]
            ap = avec_poisson(k)
            F.append(var[ap][k])
            if oof_d is not None:
                jd = meilleur(passe)
                Fd.append(fusion(oof[jd], passe, oof[jd], t, extra=([pois] if ap else []) + [oof_d]))
            if nom == "over":
                pm, tm = passe[marche[passe].notna()], t[marche[t].notna()]
                if len(pm) and len(tm):
                    j = meilleur(passe)
                    M.append(fusion(oof[j], pm, oof[j], tm, True, pois if ap else None))
        p = pd.concat(F); v = y[p.index]
        gain_dl, utiliser_dl, p_base = None, False, p
        if oof_d is not None:
            p_dl = pd.concat(Fd)
            gain_dl = float(log_loss(y[p.index], p) - log_loss(y[p.index], p_dl.loc[p.index]))
            utiliser_dl = CFG["deep_learning"] is True or gain_dl >= 0.002
            if utiliser_dl:
                p = p_dl.loc[p.index]
        tous = next(iter(oof.values())).index
        choix, ap = meilleur(tous), avec_poisson(len(SAISONS))
        if nom == "over":
            cols_x12 = jeux[choix]
        b = {"variables": choix, "poisson_retenu": bool(ap),
             "brier": brier_score_loss(v, p), "logloss": log_loss(v, p),
             "brier_dc": brier_score_loss(v, dc[p.index]), "logloss_dc": log_loss(v, dc[p.index])}
        idx = tous[(num[tous] >= 4).values]
        b["test_variables"] = {j: float(log_loss(y[idx], oof[j].loc[idx])) for j in oof}
        oof_x = (pd.concat([xgb(cols_xgb, d.index[joue & (num < k)], y, d.index[joue & (num == k)])
                            for k in range(2, len(SAISONS)) if (joue & (num == k)).any()])
                 if CFG["xgboost"] else None)
        c = idx.intersection(p.index)
        ll = lambda q: float(log_loss(y[c], q))
        b["modeles"] = {"Dixon-Coles": ll(dc[c]), "CatBoost": ll(oof[choix].loc[c]), "Fusion": ll(p.loc[c])}
        if pois is not None:
            b["modeles"]["CatBoost buts"] = ll(pois.loc[c])
        if oof_x is not None:
            b["modeles"]["XGBoost"] = ll(oof_x.loc[c])
        if oof_d is not None:
            b["modeles"]["Réseau MLP"] = ll(oof_d.loc[c])
            b["modeles"]["Fusion sans réseau"] = ll(p_base.loc[c])
            b["deep_learning"] = {"gain_logloss": gain_dl, "retenu": bool(utiliser_dl)}
        for cle_b, a in ((n_, a_) for n_, a_ in (("logloss_sans_poisson", False), ("logloss_avec_poisson", True)) if a_ in var):
            q = pd.concat([s for k, s in var[a].items() if k >= 4])
            b[cle_b] = log_loss(y[q.index], q)
        s = p[d.saison[p.index] == "2526"]
        b["logloss_2526"] = log_loss(y[s.index], s)
        if M:
            q = pd.concat(M); i = q.index
            b["marche"] = {"n": len(i), "brier_marche": brier_score_loss(y[i], marche[i]),
                           "brier_modele": brier_score_loss(y[i], p[i]), "brier_mix": brier_score_loss(y[i], q),
                           "logloss_marche": log_loss(y[i], marche[i]), "logloss_mix": log_loss(y[i], q)}
        for L, g in p.groupby(d.Div[p.index]):
            if brier_score_loss(y[g.index], g) >= y[g.index].mean() * (1 - y[g.index].mean()):
                faibles.add((L, nom))
        b["fiab"] = tranches(np.maximum(p.values, 1 - p.values), (p.values >= 0.5) == (v.values == 1))
        bilan[nom] = b
        # 4) modèle final : réentraîné sur tout l'historique
        if futur.sum():
            f = d.index[futur]
            cat = catboost(jeux[choix], d.index[joue], y, f)
            brut[nom] = cat.values
            if CFG["xgboost"]:
                brut_x[nom] = xgb(cols_xgb, d.index[joue], y, f).values
            extra = pd.concat([pois, poisson(d.index[joue], f)]) if ap else None
            extras = [extra] if extra is not None else []
            if oof_d is not None:
                dl_f = FIN_DL[nom]
                brut_d[nom] = dl_f.values
                if utiliser_dl:
                    extras.append(pd.concat([oof_d, dl_f]))
            probas[nom] = fusion(oof[choix], tous, cat, f, extra=extras or None).values
            if nom == "over":
                avec = marche[f].notna().values
                pm = tous[marche[tous].notna()]
                if avec.any() and len(pm):
                    mix[avec] = fusion(oof[choix], pm, cat, f[avec], True, extra).values

    b3, p3, m3, c3, cat3, dc3, dl3 = trois_issues(d, X, joue, num, futur, cols_x12, (dl_actif, CFG["graines"], CFG["deep_learning"]))
    bilan["x12"] = b3
    bilan["dc"] = {"xi": XI, "reg": REG, "grille": grille}
    yo = pd.Series((d.FTHG + d.FTAG > 2.5).astype(int), index=d.index)
    bilan["over"]["avec_marche"], po = avec_marche(d, X, joue, num, futur, yo,
        pd.DataFrame({0: 1 - X.p_over, 1: X.p_over}), pd.DataFrame({0: 1 - marche, 1: marche}), cols_x12)
    y3 = pd.Series(np.select([d.FTHG > d.FTAG, d.FTHG == d.FTAG], [0, 1], 2), index=d.index)
    inv = 1 / d[["AvgH", "AvgD", "AvgA"]]
    mk3 = inv.div(inv.sum(axis=1, skipna=False), axis=0); mk3.columns = [0, 1, 2]
    bilan["x12"]["avec_marche"], p3m = avec_marche(d, X, joue, num, futur, y3,
        pd.DataFrame(poisson3(X["lambda"].values, X["mu"].values), index=d.index), mk3, cols_x12)
    saison = df[df.FTHG.notna() & (df.saison == SAISONS[-1])]
    nb = pd.concat([saison.HomeTeam, saison.AwayTeam]).value_counts()
    try:
        hist = json.load(open("history.json", encoding="utf-8"))
    except FileNotFoundError:
        hist = {}
    f = d.index[futur]
    nn = lambda v: None if v is None or np.isnan(v) else float(v)
    n3 = lambda a: None if a is None or np.isnan(a).any() else [float(v) for v in a]
    if len(f) and CFG["poisson_buts"]:
        lp, mp = buts_poisson(d, X, jeux["etendu"], d.index[joue], f)
        tot = lp + mp
        pb_over = 1 - np.exp(-tot) * (1 + tot + tot ** 2 / 2)
        pb_btts = (1 - np.exp(-lp)) * (1 - np.exp(-mp))
        pb_3 = poisson3(lp, mp)
    matchs = []
    for n, r in enumerate(d[futur].itertuples()):
        i, x = r.Index, X.loc[r.Index]
        m = {"ligue": r.Div, "date": str(r.Date.date()), "heure": heure_utc(r), "dom": r.HomeTeam, "ext": r.AwayTeam,
             "over": float(probas["over"][n]), "btts": float(probas["btts"][n]),
             "marche": None if np.isnan(marche[i]) else float(marche[i]),
             "cote_o": None if pd.isna(r._asdict().get("cote_o", np.nan)) else float(r.cote_o),
             "cote_u": None if pd.isna(r._asdict().get("cote_u", np.nan)) else float(r.cote_u),
             "mix": None if np.isnan(mix[n]) else float(mix[n]),
             "mm_over": None if np.isnan(po[n, 1]) else float(po[n, 1]),
             "mm12": None if np.isnan(p3m[n]).any() else [float(v) for v in p3m[n]],
             "x12": [float(v) for v in p3[n]], "m12": None if np.isnan(m3[n]).any() else [float(v) for v in m3[n]],
             "c12": None if np.isnan(c3[n]).any() else [float(v) for v in c3[n]],
             "lh": round(float(x["lambda"]), 2), "la": round(float(x["mu"]), 2),
             "peu": bool(min(nb.get(r.HomeTeam, 0), nb.get(r.AwayTeam, 0)) < 8),
             "faible": [k for k in cibles if (r.Div, k) in faibles]}
        m["mod"] = {
            "Dixon-Coles": {"over": nn(x["p_over"]), "btts": nn(x["p_btts"]), "x12": n3(dc3[n])},
            "CatBoost": {"over": nn(brut["over"][n]), "btts": nn(brut["btts"][n]), "x12": n3(cat3[n])},
            "Fusion": {"over": nn(probas["over"][n]), "btts": nn(probas["btts"][n]), "x12": n3(p3[n])},
            "Modèle + marché": {"over": nn(po[n, 1]), "btts": None, "x12": n3(p3m[n])},
            "Marché": {"over": nn(marche[i]), "btts": None, "x12": n3(m3[n])}}
        if CFG["xgboost"]:
            m["mod"]["XGBoost"] = {"over": nn(brut_x["over"][n]), "btts": nn(brut_x["btts"][n]), "x12": None}
        if CFG["poisson_buts"]:
            m["mod"]["CatBoost buts"] = {"over": nn(pb_over[n]), "btts": nn(pb_btts[n]), "x12": n3(pb_3[n])}
        if brut_d:
            m["mod"]["Réseau MLP"] = {"over": nn(brut_d["over"][n]), "btts": nn(brut_d["btts"][n]), "x12": n3(dl3[n])}
        ordre = ["Dixon-Coles", "CatBoost", "XGBoost", "Réseau MLP", "CatBoost buts", "Fusion", "Modèle + marché", "Marché"]
        m["mod"] = {k: m["mod"][k] for k in ordre if k in m["mod"]}
        matchs.append(m)
        if r.Date > aujourd or cle(r) not in hist:
            hist[cle(r)] = {k: m[k] for k in ("ligue", "date", "dom", "ext", "over", "btts", "x12")}
    joues = {}
    for r in saison.itertuples():
        joues[(r.Div, r.HomeTeam, r.AwayTeam)] = r
    suivi = {}
    for h in hist.values():
        r = joues.get((h["ligue"], h["dom"], h["ext"]))
        if r is None or abs((r.Date - pd.Timestamp(h["date"])).days) > 3:
            continue
        for k, vrai in (("over", r.FTHG + r.FTAG > 2.5), ("btts", r.FTHG > 0 and r.FTAG > 0)):
            s = suivi.setdefault(f"{h['ligue']}|{k}", [0, 0])
            s[0] += 1; s[1] += int((h[k] >= 0.5) == vrai)
        if h.get("x12"):
            issue = 0 if r.FTHG > r.FTAG else 1 if r.FTHG == r.FTAG else 2
            s = suivi.setdefault(f"{h['ligue']}|x12", [0, 0])
            s[0] += 1; s[1] += int(int(np.argmax(h["x12"])) == issue)

    resultats = []
    for r in saison[saison.Date >= aujourd - pd.Timedelta(days=14)].itertuples():
        prevu = next((h for h in hist.values() if (h["ligue"], h["dom"], h["ext"]) == (r.Div, r.HomeTeam, r.AwayTeam)
                      and abs((r.Date - pd.Timestamp(h["date"])).days) <= 3), None)
        resultats.append({"ligue": r.Div, "date": str(r.Date.date()), "dom": r.HomeTeam, "ext": r.AwayTeam,
                          "bd": int(r.FTHG), "be": int(r.FTAG),
                          "over": prevu and prevu["over"], "btts": prevu and prevu["btts"],
                          "x12": prevu and prevu.get("x12")})

    equipes = []
    pi = dict(zip(d.HomeTeam, X.pi_dom))
    for L, g in saison.groupby("Div"):
        for e in sorted(set(g.HomeTeam) | set(g.AwayTeam)):
            t = g[(g.HomeTeam == e) | (g.AwayTeam == e)]
            equipes.append({"ligue": L, "nom": e, "joues": len(t), "force": round(float(pi.get(e, 0)), 2),
                            "over": float((t.FTHG + t.FTAG > 2.5).mean()),
                            "btts": float(((t.FTHG > 0) & (t.FTAG > 0)).mean())})
    recos = []
    mo = {k: bilan[k]["modeles"] for k in ("over", "btts")}
    if CFG["xgboost"] and all(v["XGBoost"] > v["CatBoost"] - 0.0005 for v in mo.values()):
        recos.append("XGBoost n'améliore pas CatBoost de façon nette : mettre \"xgboost\": false dans config_modele.json.")
    if CFG["poisson_buts"] and all(bilan[k].get("logloss_avec_poisson", 9) > bilan[k].get("logloss_sans_poisson", 0) - 0.0003
                                   for k in ("over", "btts")):
        recos.append("Les buts attendus (Poisson) n'apportent rien à la fusion : mettre \"poisson_buts\": false.")
    tv = [bilan[k]["test_variables"] for k in ("over", "btts")]
    if set(CFG["jeux"]) - {"etendu", "etendu+elo"} and all(max(t.values()) - min(t.values()) < 0.001 for t in tv):
        recos.append("Les jeux de variables donnent presque le même score : garder \"jeux\": [\"etendu\", \"etendu+elo\"].")
    dl = [bilan[k].get("deep_learning") for k in ("over", "btts", "x12")]
    if all(dl):
        if CFG["deep_learning"] is True and any(x["gain_logloss"] < 0.002 for x in dl):
            recos.append("Le réseau de neurones est forcé (\"deep_learning\": true) alors qu'il n'améliore pas la fusion de 0,002 : repasser à \"auto\".")
        elif any(x["retenu"] for x in dl):
            recos.append("Le réseau de neurones (deep learning) est utilisé dans la fusion : il l'améliore d'au moins 0,002 de log loss.")
        elif CFG["deep_learning"] == "auto":
            recos.append("Le réseau de neurones n'améliore pas la fusion de 0,002 : il n'est pas utilisé. Mettre \"deep_learning\": false pour gagner du temps d'entraînement.")
    if not recos:
        recos.append("Aucune simplification n'est justifiée par les mesures actuelles.")
    bilan["recommandations"] = recos
    print("Recommandations :", recos)
    sortie = {"maj": str(aujourd.date()), "bilan": bilan, "matchs": matchs, "equipes": equipes, "suivi": suivi, "resultats": resultats}
    json.dump(sortie, open("www/predictions.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(hist, open("history.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps(bilan, indent=2), len(matchs), "matchs")

if __name__ == "__main__":
    main()
