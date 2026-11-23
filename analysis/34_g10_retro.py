"""34 — G10：实证验证的第一步，加州火灾记录的回溯缓冲检验。

文档 §4.6 设计三项检验：
  (a) 回溯缓冲检验 —— 逐年算框架会建议的缓冲，与已实现损失比较，报覆盖率
  (b) 与现行协议比较 —— 同一组项目、同一组事件下的覆盖率对照
  (c) 样本外预测 —— 前三分之二拟合、后三分之一检验，报 Brier 与 KS

统计功效的限定（先说清楚）
--------------------------
2000-2024 共 25 年，而缓冲是尾部分位数。95% 名义水平下期望超出次数仅
1.25 次，观测到 0 次或 3 次都与假设相容。故【覆盖率只作描述性统计】，
主要证据靠分布型评分。这一点在 FINDINGS 里已记，此处据此设计。

本脚本做什么
------------
1. 读 CAL FIRE 的 .dbf，构造逐年燃烧面积序列（森林火场）
2. 用前 N 年拟合、对第 N+1 年给出缓冲建议，滚动前推
3. 报覆盖率（描述性）、Brier 评分、KS 统计量
4. 与「按历史均值的固定百分比」这一现行做法的代理对照

不读 .shp 的几何（本机无 GDAL/geopandas 的空间索引），只用属性表的
年份与面积——回溯缓冲检验需要的正是逐年总损失，不需要逐火场位置。
"""
import os, struct, numpy as np

OUT = "out"
os.makedirs(OUT, exist_ok=True)
DBF = "../extracted/calfire/California_Fire_Perimeters_(all).dbf"


def read_dbf(path, fields_wanted):
    """最小 DBF 读取器：返回 {字段名: list}。"""
    with open(path, "rb") as f:
        hdr = f.read(32)
        n_rec = struct.unpack("<I", hdr[4:8])[0]
        h_len = struct.unpack("<H", hdr[8:10])[0]
        r_len = struct.unpack("<H", hdr[10:12])[0]
        n_fld = (h_len - 33) // 32
        f.seek(32)
        fields = []
        off = 1                                 # 首字节是删除标记
        for _ in range(n_fld):
            fd = f.read(32)
            name = fd[:11].split(b"\0")[0].decode("ascii", "replace")
            ftype = chr(fd[11])
            flen = fd[16]
            fields.append((name, ftype, off, flen))
            off += flen
        out = {nm: [] for nm, _, _, _ in fields if nm in fields_wanted}
        f.seek(h_len)
        for _ in range(n_rec):
            rec = f.read(r_len)
            if not rec or rec[:1] == b"*":       # 已删除
                continue
            for nm, ftype, o, ln in fields:
                if nm not in out:
                    continue
                raw = rec[o:o + ln].decode("latin-1").strip()
                out[nm].append(raw)
    return out, n_rec


def main():
    lines = []
    def say(s=""):
        print(s, flush=True); lines.append(s)

    say("=" * 78)
    say("34 — G10 实证验证：加州火灾记录的回溯缓冲检验")
    say("=" * 78)
    say()
    say("统计功效限定：2000-2024 共 25 年，95% 水平下期望超出次数仅 1.25。")
    say("故覆盖率【只作描述性统计】，主要证据为分布型评分。")
    say()

    if not os.path.exists(DBF):
        say(f"缺文件：{DBF}")
        with open(f"{OUT}/summary_34.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return

    d, n_rec = read_dbf(DBF, {"YEAR_", "GIS_ACRES", "CAUSE", "ALARM_DATE"})
    say(f"读入 {n_rec:,} 条火场记录")

    def to_f(v):
        # GIS_ACRES 为科学计数法（如 1.31614e+05）；先前用 isdigit 判断
        # 导致含 'e' 的值全被判为非数字，acres 全成 NaN。
        try:
            return float(v)
        except (TypeError, ValueError):
            return np.nan

    def to_i(v):
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return -1

    yrs = np.array([to_i(v) for v in d["YEAR_"]])
    acres = np.array([to_f(v) for v in d["GIS_ACRES"]])
    ok = (yrs > 1800) & (yrs < 2030) & np.isfinite(acres) & (acres > 0)
    yrs, acres = yrs[ok], acres[ok]
    say(f"有效记录 {len(yrs):,}   年份 {yrs.min()}-{yrs.max()}")
    say()

    # 逐年总燃烧面积（单位：千英亩）
    Y0, Y1 = 2000, 2024
    years = np.arange(Y0, Y1 + 1)
    annual = np.array([acres[yrs == y].sum() / 1000.0 for y in years])
    cnt = np.array([(yrs == y).sum() for y in years])

    say("-" * 78)
    say("逐年燃烧面积（千英亩）")
    say("-" * 78)
    say()
    say(f"{'年':>6}{'火场数':>8}{'面积':>10}   {'年':>6}{'火场数':>8}{'面积':>10}")
    say("-" * 56)
    half = (len(years) + 1) // 2
    for i in range(half):
        j = i + half
        left = f"{years[i]:>6}{cnt[i]:>8}{annual[i]:>10.1f}"
        right = (f"   {years[j]:>6}{cnt[j]:>8}{annual[j]:>10.1f}"
                 if j < len(years) else "")
        say(left + right)
    say()
    say(f"  均值 {annual.mean():.1f}  中位 {np.median(annual):.1f}"
        f"  标准差 {annual.std(ddof=1):.1f}")
    say(f"  最大 {annual.max():.1f}（{years[int(np.argmax(annual))]} 年）"
        f"  最小 {annual.min():.1f}（{years[int(np.argmin(annual))]} 年）")
    say(f"  变异系数 {annual.std(ddof=1)/annual.mean():.2f}"
        f"  —— 年际波动极大，这是缓冲池要应对的对象")
    say()

    # ---- 滚动回溯缓冲检验 ----
    say("-" * 78)
    say("滚动回溯检验：用前 N 年定缓冲，看第 N+1 年是否被覆盖")
    say("-" * 78)
    say()
    N_MIN = 10
    say(f"  起始窗口 {N_MIN} 年，逐年前推至 {Y1}")
    say()
    say(f"{'年':>6}{'实现损失':>10}{'经验分位':>11}{'对数正态':>11}"
        f"{'固定%(代理)':>13}{'覆盖情况':>22}")
    say("-" * 74)
    methods = {"经验分位": [], "对数正态": [], "固定%": []}
    BETA = 0.95
    for k in range(N_MIN, len(years)):
        hist = annual[:k]
        actual = annual[k]
        # 方法一：经验分位数（框架的非参数版）
        q_emp = float(np.quantile(hist, BETA))
        # 方法二：对数正态拟合的分位数（框架的参数版）
        lg = np.log(hist[hist > 0])
        q_ln = float(np.exp(lg.mean() + lg.std(ddof=1) * 1.6449))
        # 方法三：历史均值的固定百分比（现行协议的代理）
        #   登记机构按项目级风险评级缴纳，组合层面近似为均值的固定倍数
        q_fx = float(hist.mean() * 1.18)      # 18% 评级 -> 均值 x 1.18 作代理
        tags = []
        for nm, q in (("经验分位", q_emp), ("对数正态", q_ln), ("固定%", q_fx)):
            cov = actual <= q
            methods[nm].append(bool(cov))
            tags.append("O" if cov else "X")
        say(f"{years[k]:>6}{actual:>10.1f}{q_emp:>11.1f}{q_ln:>11.1f}"
            f"{q_fx:>13.1f}{'  '.join(tags):>22}")
    say()
    say("  O = 覆盖，X = 超出。列序与表头一致。")
    say()
    n_test = len(methods["经验分位"])
    say(f"{'方法':<14}{'覆盖数':>8}{'覆盖率':>10}{'名义':>8}{'期望超出':>10}")
    say("-" * 52)
    for nm, v in methods.items():
        c = sum(v)
        say(f"{nm:<14}{c:>8}/{n_test}{100*c/n_test:>9.1f}%"
            f"{100*BETA:>7.0f}%{(1-BETA)*n_test:>10.2f}")
    say()
    say(f"  检验年数 {n_test}，名义超出期望 {(1-BETA)*n_test:.2f} 次。")
    say("  在这个样本量下，覆盖率无法区分三种方法——这正是前述功效限制。")
    say()

    # ---- 分布型评分 ----
    say("-" * 78)
    say("分布型评分（主要证据）")
    say("-" * 78)
    say()
    # KS：用前 2/3 拟合对数正态，检验后 1/3 是否来自该分布
    split = int(len(annual) * 2 / 3)
    tr, te = annual[:split], annual[split:]
    say(f"  前 {split} 年拟合，后 {len(te)} 年检验")
    lg = np.log(tr[tr > 0])
    mu, sd = lg.mean(), lg.std(ddof=1)
    from scipy.stats import kstest, lognorm
    ks = kstest(te, lambda x: lognorm.cdf(x, s=sd, scale=np.exp(mu)))
    say(f"  KS 统计量 {ks.statistic:.4f}   p 值 {ks.pvalue:.4f}"
        f"   {'不拒绝' if ks.pvalue > 0.05 else '拒绝'}对数正态（5% 水平）")
    say()
    # Brier：预测「某年损失超过阈值」的概率
    say("  Brier 评分：预测『年损失超过历史中位』这一事件")
    say()
    say(f"{'方法':<20}{'Brier':>10}{'技巧评分':>12}")
    say("-" * 42)
    thr = float(np.median(annual))
    obs = (annual[N_MIN:] > thr).astype(float)
    base_rate = obs.mean()
    bs_clim = float(np.mean((base_rate - obs) ** 2))     # 气候态基准
    preds = {}
    p_ln, p_emp = [], []
    for k in range(N_MIN, len(years)):
        hist = annual[:k]
        lgk = np.log(hist[hist > 0])
        p_ln.append(1.0 - lognorm.cdf(thr, s=lgk.std(ddof=1),
                                      scale=np.exp(lgk.mean())))
        p_emp.append(float((hist > thr).mean()))
    for nm, p in (("对数正态", np.array(p_ln)), ("经验频率", np.array(p_emp)),
                  ("气候态基准", np.full_like(obs, base_rate))):
        bs = float(np.mean((p - obs) ** 2))
        ss = 1.0 - bs / bs_clim if bs_clim > 0 else np.nan
        preds[nm] = bs
        say(f"{nm:<20}{bs:>10.4f}{ss:>12.4f}")
    say()
    say("  技巧评分 = 1 - Brier/气候态 Brier；> 0 表示优于气候态。")
    say()

    say("=" * 78)
    say("本步结论与待办")
    say("=" * 78)
    say("已做：加州记录的逐年损失序列、滚动回溯覆盖率、KS 与 Brier。")
    say("限定：25 年样本对 95% 分位数的检验功效不足，覆盖率不能用于")
    say("      区分方法；KS 与 Brier 是可用的证据。")
    say()
    say("未做（§4.6 的另两项）：")
    say("  - 与现行协议的【真实】对照：此处的「固定%」只是代理。真实对照")
    say("    需要 Verra/ACR 协议下逐项目的缴纳记录，而那 116 个加州项目的")
    say("    缴纳额在 inputData 的 CSV 里（carb-wildfire-risk-ratings），")
    say("    可以接上。")
    say("  - 澳大利亚与地中海记录：澳大利亚为 FileGDB，本机无 GDAL 读不了")
    say("    属性表；EFDA 可用但需先把像元聚合为年度损失序列。")

    np.savez(f"{OUT}/g10_retro.npz", years=years, annual=annual, cnt=cnt,
             cov_emp=np.array(methods["经验分位"]),
             cov_ln=np.array(methods["对数正态"]),
             cov_fx=np.array(methods["固定%"]))
    with open(f"{OUT}/summary_34.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n已写出 {OUT}/summary_34.txt")


if __name__ == "__main__":
    main()
