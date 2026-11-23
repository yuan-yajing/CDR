"""2026-11-16：试点危险率改为「Cox + LANDFIRE 历史林分替代火下限」（火）；其他扰动仍为 Cox。
写入 out/wu/cox_hazard.npz 的新键：Cox_floor_fire（下限 = LF）、Cox_halffloor_fire（下限 = 0.5 LF）、LF_fire；
90 的 cells_split 按 PILOT_HAZARD（cox_floor 默认 / cox_halffloor / cox / shrunk）读取这些键；
102 的事前危险率与 104 的 bootstrap 危险率直接用 out/wu/landfire_hazard.npy 取同一下限。"""
import numpy as np

z = dict(np.load("out/wu/cox_hazard.npz"))
lf = np.load("out/wu/landfire_hazard.npy")
lf = np.where(np.isfinite(lf), lf, np.nanmedian(lf))
z["LF_fire"] = lf
z["Cox_floor_fire"] = np.maximum(z["Cox_clim_fire"], lf)
z["Cox_halffloor_fire"] = np.maximum(z["Cox_clim_fire"], 0.5 * lf)
np.savez("out/wu/cox_hazard.npz", **z)
print("ok", float(np.median(z["Cox_floor_fire"])))
