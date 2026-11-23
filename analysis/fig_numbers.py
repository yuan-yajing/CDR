"""从 out/wu/fig_results.npz 取方案图注与正文要用的数字（试点危险率改为 Cox + LANDFIRE 下限后）。"""
import numpy as np
from scipy.stats import spearmanr

Z = np.load("out/wu/fig_results.npz")
st, M = Z["state"], len(Z["lat"])
acr = Z["acr_lo"]
for u in ("k", "c"):
    mb, mu = Z[f"mb_phi09s_{u}"] * 100, Z[f"mu_phi09s_{u}"] * 100
    mi, mui = Z[f"mb_ind_{u}"] * 100, Z[f"mu_ind_{u}"] * 100
    print(u, "mean mb %.1f mu %.1f cov %.1f (ind %.2f) | median mb %.1f mu %.1f | corr(acr,mb) %.2f share mb>acr %.2f share cov<0 %.2f corr(mb,eul) %.3f"
          % (mb.mean(), mu.mean(), (mb - mu).mean(), (mi - mui).mean(), np.median(mb), np.median(mu), np.corrcoef(acr, mb)[0, 1],
             np.mean(mb > acr), np.mean(mb < mu), np.corrcoef(mb, Z[f"eul_phi09s_{u}"] * 100)[0, 1]))
    if u == "k":
        print("   by state mean mu", [round(float(mu[st == k].mean()), 1) for k in range(3)], "acr", [round(float(acr[st == k].mean()), 1) for k in range(3)],
              "share mu<acr OR/WA", [round(float(np.mean(mu[st == k] < acr[st == k])), 2) for k in (1, 2)], "acr median %.1f" % np.median(acr))
b = Z["betas"]
k = lambda x: int(np.argmin(np.abs(b - x)))
for s in ("ind", "phi1", "phi0s", "phi09s", "phi1s"):
    r = Z[f"ratio100_{s}"]
    print(s, "r.95 %.3f r.99 %.3f" % (r[k(0.95)], r[k(0.99)]))
for t in Z["T_list"]:
    print("T", t, "p %.3f r95 %.3f r99 %.3f ind95 %.3f ind99 %.3f" % (Z[f"pT{t}"], Z[f"ratioT{t}_phi09s"][k(0.95)], Z[f"ratioT{t}_phi09s"][k(0.99)],
                                                                    Z[f"ratioT{t}_ind"][k(0.95)], Z[f"ratioT{t}_ind"][k(0.99)]))
uf, us, ua, p = Z["uf_both"], Z["us_both"], Z["uf_aff"], Z["p"]
for nm, u in (("uf", uf), ("us", us), ("ua", ua)):
    print(nm, "CA/OR/WA", [round(float(u[st == j].sum() / u.sum()), 3) for j in range(3)], "spearman(u,p) %.2f" % spearmanr(u, p)[0],
          "range 5-95 %s" % np.percentile(u, [5, 95]).round(2))
print("p median %.2f CA %.2f OR %.2f WA %.2f" % (np.median(p), np.median(p[st == 0]), np.median(p[st == 1]), np.median(p[st == 2])))
L = Z["Lk_phi09s"] / (M * float(Z["Afull"])) * 100
Li = Z["Lk_ind"] / (M * float(Z["Afull"])) * 100
Lc = Z["Lc_phi09s"].astype(float); Lci = Z["Lc_ind"].astype(float)
print("carbon loss mean %.1f sd %.2f; ind sd %.2f; cooling sd ratio %.1f" % (L.mean(), L.std(), Li.std(), Lc.std() / Lci.std()))
print("H3 cells: perm median %.2f aff median %.2f" % (np.median(Z["h3_perm"]), np.median(Z["h3_aff"])))
