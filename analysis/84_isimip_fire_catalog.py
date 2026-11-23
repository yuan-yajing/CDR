"""84 — ISIMIP3b 火灾部门（FireMIP 模型，CMIP6 驱动）的数据目录：模型 × 气候模式 × 情景 × 变量，及文件大小。

用 data.isimip.org 的公开 API（直连可用）。只列出，不下载。
输出：out/wu/isimip3b_fire_catalog.csv、out/summary_84.txt
"""
import time
import requests
import pandas as pd

API = "https://data.isimip.org/api/v1/datasets/"
OUT = "out/wu/isimip3b_fire_catalog.csv"
SUMMARY = "out/summary_84.txt"


def fetch():
    s = requests.Session()
    s.trust_env = False
    url, params, rows = API, dict(tree="ISIMIP3b/OutputData/fire", page_size=500), []
    while url:
        for k in range(5):
            try:
                r = s.get(url, params=params, timeout=120)
                r.raise_for_status()
                d = r.json()
                break
            except Exception:
                if k == 4:
                    raise
                time.sleep(10 * (k + 1))
        for x in d["results"]:
            sp = x.get("specifiers", {})
            rows.append(dict(name=x["name"], model=sp.get("model"), climate=sp.get("climate_forcing"),
                             scenario=sp.get("climate_scenario"), soc=sp.get("soc_scenario"),
                             sens=sp.get("sens_scenario"), variable=sp.get("variable"), pft=sp.get("pft"),
                             freq=sp.get("time_step"), region=sp.get("region"), size=x.get("size", 0),
                             nfiles=len(x.get("files", []))))
        url, params = d.get("next"), None
        print(f"  已读 {len(rows)} / {d['count']}", flush=True)
    return pd.DataFrame(rows)


def main():
    df = fetch()
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    L = ["=" * 78, "84 — ISIMIP3b 火灾部门数据目录（data.isimip.org）", "=" * 78,
         f"数据集 {len(df)} 个，合计 {df['size'].sum() / 1e9:.1f} GB", "",
         "模型 × 气候模式 × 情景（数据集数）："]
    piv = df.pivot_table(index=["model", "climate"], columns="scenario", values="name", aggfunc="count", fill_value=0)
    L += ["  " + x for x in piv.to_string().split("\n")]
    L += ["", "变量（不含 pft 细分）：" + "，".join(sorted(df.variable.dropna().unique())),
          "社会经济情景：" + "，".join(sorted(df.soc.dropna().unique())),
          "敏感性情景：" + "，".join(sorted(df.sens.dropna().unique())),
          "时间步长：" + "，".join(sorted(df.freq.dropna().unique())), ""]
    tot = df[df.variable.str.startswith("burntarea", na=False) & df.pft.isna()]
    tot = tot if len(tot) else df[df.variable == "burntarea"]
    L += ["总过火面积（burntarea，不分 pft）数据集："]
    for (m, c, sc), g in df[df.variable == "burntarea"].groupby(["model", "climate", "scenario"]):
        L.append(f"  {m:14s} {c:14s} {sc:10s} {', '.join(sorted(g.soc.dropna().unique())):24s} {g['size'].sum() / 1e6:8.0f} MB")
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
