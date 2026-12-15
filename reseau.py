"""Labo : réseau de neurones (MLP) avec et sans cotes en variables, comparé au marché (Over 2,5)."""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import model

def reseau():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, early_stopping=True,
                                       validation_fraction=0.15, n_iter_no_change=15, max_iter=300, random_state=0))

def main():
    df = model.charger()
    X = model.variables(df)
    d = df.loc[X.index]
    mk = (1 / d["Avg>2.5"]) / (1 / d["Avg>2.5"] + 1 / d["Avg<2.5"])
    inv = 1 / d[["AvgH", "AvgD", "AvgA"]]
    m3 = inv.div(inv.sum(axis=1, skipna=False), axis=0)
    cotes = pd.DataFrame({"m_over": mk, "m_1": m3["AvgH"], "m_x": m3["AvgD"], "m_2": m3["AvgA"]})
    y = (d.FTHG + d.FTAG > 2.5).astype(int)
    joue = d.FTHG.notna() & d.FTAG.notna()
    for test in ("2425", "2526"):
        app = joue & (d.saison < test) & (d.saison != model.SAISONS[0])
        t = joue & (d.saison == test) & mk.notna()
        if not t.any() or not app.any():
            continue
        res = {"marché seul": log_loss(y[t], mk[t])}
        for nom, F in (("MLP sans cotes", X), ("MLP avec cotes", pd.concat([X, cotes], axis=1))):
            m = reseau().fit(F[app], y[app])
            res[nom] = log_loss(y[t], m.predict_proba(F[t])[:, 1])
        print(test, "Over 2,5, log loss (plus bas = meilleur) :", {k: round(v, 4) for k, v in res.items()})

if __name__ == "__main__":
    main()
