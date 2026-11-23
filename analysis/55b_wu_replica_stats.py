"""Wu 方法复刻（脚本 55，WU_DOMAIN=global、GFW 版）的全球 P100 扰动概率：各大区林地格点的中位数与 2090s/2010s 比值。"""
import importlib.util as ilu
import sys
import numpy as np
import xarray as xr

sys.stdout.reconfigure(encoding="utf-8")
s = ilu.spec_from_file_location("m59", "59_global_correlation.py")
m59 = ilu.module_from_spec(s)
s.loader.exec_module(m59)
d = xr.open_dataset("out/wu/wu_hazard_global_gfw.nc")
print(d.attrs.get("note", ""))
la2, lo2 = np.meshgrid(d.lat.values, d.lon.values, indexing="ij")
P = d.P100_disturbance.values
pa = d.p_annual
r = (pa.sel(decade=2090) / pa.sel(decade=2010)).values
print(f"{'大区':8s} {'格点':>7s} │ {'P100 中位 SSP2-4.5':>16s} {'SSP5-8.5':>9s} │ {'2090s/2010s 中位 SSP2-4.5':>22s} {'SSP5-8.5':>9s} {'下降格点比例(585)':>14s}")
for cn, f in [("全球", lambda lo, la: np.ones_like(lo, bool))] + list(m59.CONTINENTS.items()):
    mk = f(lo2, la2) & np.isfinite(P[0])
    if mk.sum() < 100:
        continue
    print(f"{cn:8s} {int(mk.sum()):7d} │ {np.nanmedian(P[0][mk]) * 100:15.1f}% {np.nanmedian(P[1][mk]) * 100:8.1f}% │ "
          f"{np.nanmedian(r[0][mk]):22.2f} {np.nanmedian(r[1][mk]):9.2f} {np.nanmean(r[1][mk] < 1):13.0%}")
