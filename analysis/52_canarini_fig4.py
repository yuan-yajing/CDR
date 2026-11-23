"""52 — Canarini et al. 2017 Fig. 4 回归线数字化。

来源：Canarini, Kiær & Dijkstra (2017) Soil Biol. Biochem. 112, 90–99,
Fig. 4（PDF 第 6 页位图，xref 93，1541×765）。正文只给 R² = 0.7，
未给回归系数，故从图上读。

图中三条线
----------
  A　高强度段（≥75%），高 SOC（≥2%），实线，P < 0.001
  B　高强度段（≥75%），低 SOC（<2%），虚线，P < 0.01
  C　低强度段（<75%），虚线，近水平，未标 P

做法
----
1. 用坐标轴刻度线定像素→数据的线性映射（x 五个刻度，y 四个刻度）
2. 沿每条线的初值逐列找暗像素，跳过散点圆圈造成的多段/过粗列
3. 像素空间最小二乘拟合直线，2 px 残差迭代剔除
4. 换回数据坐标；叠加红线回原图供目视核对

注意：这是加权随机效应 meta 回归的画线结果，数字化只复原画出的线，
不能复原系数的置信区间。
"""
import os
import numpy as np
from PIL import Image, ImageDraw

SRC = "out/canarini/p6_img93.jpeg"
OUT = "out/canarini"
SUMMARY = "out/summary_52.txt"

# 刻度线像素位置（逐行/逐列扫描得到，见 summary）
XT = np.array([0, 25, 50, 75, 100.0]), np.array([158.0, 423.5, 690.0, 956.0, 1222.0])
YT = np.array([2, 1, 0, -1.0]), np.array([171.0, 327.0, 482.0, 638.0])

# 初值：目视读的两端点（像素）
LINES = {
    "A_high_SOC_ge75": dict(p0=(1042, 550), p1=(1274, 186), style="实线"),
    "B_low_SOC_ge75":  dict(p0=(930, 437),  p1=(1274, 571), style="虚线"),
    "C_lt75":          dict(p0=(175, 531),  p1=(862, 531),  style="虚线"),
}


def calib(t, px):
    a, b = np.polyfit(t, px, 1)
    res = px - (a * t + b)
    return a, b, np.abs(res).max()


def trace(dark, p0, p1, half=10, maxrun=7):
    (x0, y0), (x1, y1) = p0, p1
    xs, ys = [], []
    for x in range(int(x0) + 1, int(x1)):
        yg = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        lo = int(round(yg - half))
        rr = np.where(dark[lo:lo + 2 * half + 1, x])[0] + lo
        if len(rr) == 0:
            continue
        # 只要单段且不过粗的列（圆圈会给出两段或长段）
        if (np.diff(rr) > 1).any() or len(rr) > maxrun:
            continue
        xs.append(x)
        ys.append(rr.mean())
    return np.array(xs, float), np.array(ys, float)


def robust_fit(x, y, tol=2.0, it=10):
    keep = np.ones_like(x, bool)
    for _ in range(it):
        m, c = np.polyfit(x[keep], y[keep], 1)
        new = np.abs(y - (m * x + c)) < tol
        if (new == keep).all():
            break
        keep = new
    r = y[keep] - (m * x[keep] + c)
    return m, c, keep, r.std()


def main():
    os.makedirs(OUT, exist_ok=True)
    g = np.asarray(Image.open(SRC).convert("L")).astype(int)
    dark = g < 110                      # 灰色零线（约 150）不计入
    ax, bx, ex = calib(*XT)
    ay, by, ey = calib(*YT)
    L = []
    L.append("=" * 76)
    L.append("52 — Canarini et al. 2017 Fig. 4 回归线数字化")
    L.append("=" * 76)
    L.append(f"源图 {SRC}  {g.shape[1]}×{g.shape[0]}")
    L.append(f"x 标定：px = {ax:.4f}·X + {bx:.2f}   刻度最大残差 {ex:.2f} px"
             f"（1 px = {1/ax:.3f} 个百分点）")
    L.append(f"y 标定：px = {ay:.4f}·Y + {by:.2f}   刻度最大残差 {ey:.2f} px"
             f"（1 px = {1/abs(ay):.4f} lnRR）")
    L.append("")

    rgb = Image.open(SRC).convert("RGB")
    dr = ImageDraw.Draw(rgb)
    fits = {}
    for name, d in LINES.items():
        xs, ys = trace(dark, d["p0"], d["p1"])
        m, c, keep, sd = robust_fit(xs, ys)
        slope = m * ax / ay
        icpt = (m * bx + c - by) / ay
        X0, X1 = (xs[keep].min() - bx) / ax, (xs[keep].max() - bx) / ax
        fits[name] = (slope, icpt, X0, X1)
        L.append(f"[{name}]（{d['style']}）")
        L.append(f"  lnRR = {slope:+.5f}·DI {icpt:+.4f}      DI 为干旱强度（%）")
        L.append(f"  画线范围 DI {X0:.1f} – {X1:.1f}%   采样列 {keep.sum()}/{len(xs)}"
                 f"   像素残差 sd {sd:.2f} px")
        if abs(slope) > 1e-4:
            L.append(f"  lnRR = 0 处 DI = {-icpt/slope:.1f}%")
        for di in (85, 90, 95, 100) if X0 > 70 else (10, 40, 65):
            v = slope * di + icpt
            flag = "" if X0 <= di <= X1 else "（超出画线范围）"
            L.append(f"    DI={di:>3}%  lnRR {v:+.3f}  累积呼吸相对对照 {np.expm1(v)*100:+.0f}%{flag}")
        L.append("")
        px0, px1 = xs[keep].min(), xs[keep].max()
        dr.line([(px0, m * px0 + c), (px1, m * px1 + c)], fill=(255, 0, 0), width=2)

    sA, iA, _, _ = fits["A_high_SOC_ge75"]
    sB, iB, _, _ = fits["B_low_SOC_ge75"]
    L.append(f"A、B 交点 DI = {(iB - iA) / (sA - sB):.1f}%，"
             f"lnRR = {sA * (iB - iA) / (sA - sB) + iA:+.3f}")
    L.append("")
    L.append("用法提醒")
    L.append("  · DI 定义：处理与对照土壤含水量最大差值占对照的百分比，不是 SPEI")
    L.append("  · lnRR 是一整个干旱–复湿周期的累积呼吸比（实验室，过筛土，无植物），")
    L.append("    不是碳库损失比例；换算碳库须乘基线异养呼吸与事件频次")
    L.append("  · 三条线是分段拟合，在 75% 处不连续")
    L.append("  · B 线在 DI < 83% 段为正，但该段两个低 SOC 点（DI 72.8%、80.1%；")
    L.append("    lnRR −0.54、−0.27，圆圈检测）都为负；B 线正值部分无数据支撑")
    L.append("  · A 线从 DI≈83% 起画；DI 79.7%、84.4% 的两个高 SOC 点（+0.28、+0.20）")
    L.append("    远在 A 线之上，A 线不可向 87% 以下外推")

    rgb.save(os.path.join(OUT, "fig4_overlay.png"))
    L.append(f"\n叠加核对图：{OUT}/fig4_overlay.png")
    text = "\n".join(L)
    print(text)
    with open(SUMMARY, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
