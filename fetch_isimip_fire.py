"""下载 ISIMIP3b 的总过火面积（burntarea-total，逐月），供森林火灾危险率的气候响应与 σ 估计用。

来源：data.isimip.org API，ISIMIP3b/OutputData/biomes 与 fire 两个子树里的 burntarea、pft = total
选择：时间步长 monthly；sens = default（CO₂ 随情景）；soc 优先 2015soc（未来）与 histsoc（历史），没有时取该模型唯一的一种
     情景 historical、ssp126、ssp370、ssp585（不下 picontrol）
输出：raw/ISIMIP3b_fire/<模型>/<文件名>.nc；先写 .part，大小与 API 一致后改名；已有的跳过
用法：python fetch_isimip_fire.py list   只列出要下的文件与总量
      python fetch_isimip_fire.py        下载
"""
import os
import sys
import time
import requests

API = "https://data.isimip.org/api/v1/datasets/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw", "ISIMIP3b_fire")
LOG = f"{OUT}/fetch.log"
SCEN = ("historical", "ssp126", "ssp370", "ssp585")
SOC_PREF = ("2015soc", "histsoc")
WORKERS = 4


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def catalog(s):
    rows = []
    for tree in ("ISIMIP3b/OutputData/biomes", "ISIMIP3b/OutputData/fire"):
        url, p = API, dict(tree=tree, variable="burntarea", page_size=500)
        while url:
            d = s.get(url, params=p, timeout=120).json()
            url, p = d.get("next"), None
            for x in d["results"]:
                sp = x["specifiers"]
                if sp.get("pft") not in (None, "total") or sp.get("time_step") != "monthly":
                    continue
                if sp.get("climate_scenario") not in SCEN or sp.get("sens_scenario", "default") != "default":
                    continue
                for f in x["files"]:
                    rows.append(dict(model=sp.get("model"), gcm=sp.get("climate_forcing"), scen=sp.get("climate_scenario"),
                                     soc=sp.get("soc_scenario"), name=f["name"], size=f["size"], url=f["file_url"]))
    keep = {}
    for r in rows:                                       # 每个（模型、气候模式、情景、文件时段）只留一种 soc
        k = (r["model"], r["gcm"], r["scen"], r["name"].split("_")[-2:][0] if r["name"].count("_") > 3 else r["name"])
        old = keep.get(k)
        rank = lambda q: SOC_PREF.index(q["soc"]) if q["soc"] in SOC_PREF else 9
        if old is None or rank(r) < rank(old):
            keep[k] = r
    return sorted(keep.values(), key=lambda r: (r["model"], r["gcm"], r["scen"], r["name"]))


def main():
    os.makedirs(OUT, exist_ok=True)
    s = requests.Session()
    s.trust_env = False
    files = catalog(s)
    tot = sum(f["size"] for f in files)
    if sys.argv[1:2] == ["list"]:
        for f in files:
            print(f"{f['model']:18s} {f['gcm']:14s} {f['scen']:10s} {f['soc']:10s} {f['size'] / 1e6:7.0f} MB  {f['name']}")
        print(f"共 {len(files)} 个文件，{tot / 1e9:.1f} GB")
        return
    log(f"开始：{len(files)} 个文件，{tot / 1e9:.1f} GB（{WORKERS} 路并行）")
    from concurrent.futures import ThreadPoolExecutor

    def one(args):
        k, f = args
        d = f"{OUT}/{f['model']}"
        os.makedirs(d, exist_ok=True)
        target = f"{d}/{f['name']}"
        if os.path.exists(target) and os.path.getsize(target) == f["size"]:
            return
        ss = requests.Session()
        ss.trust_env = False
        for attempt in range(1, 6):
            try:
                t0 = time.time()
                with ss.get(f["url"], stream=True, timeout=300) as r:
                    r.raise_for_status()
                    with open(target + ".part", "wb") as w:
                        for chunk in r.iter_content(1 << 20):
                            w.write(chunk)
                if os.path.getsize(target + ".part") != f["size"]:
                    raise RuntimeError(f"大小 {os.path.getsize(target + '.part')} ≠ {f['size']}")
                os.replace(target + ".part", target)
                log(f"{k:3d}/{len(files)} {f['name']} {f['size'] / 1e6:.0f} MB {(time.time() - t0) / 60:.1f} 分钟")
                return
            except Exception as e:
                log(f"{k:3d}/{len(files)} {f['name']} 第 {attempt} 次失败：{str(e)[:150]}")
                time.sleep(30 * attempt)

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, enumerate(files, 1)))
    log("DONE")


if __name__ == "__main__":
    main()
