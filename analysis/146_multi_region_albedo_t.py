"""146 - Albedo and carbon density in the multi-region portfolio (script 119) on the scenarios of the main
dependence configuration of script 145 (t copula year by year for natural disturbance, Gaussian year by year for
land-use conversion) instead of the single-draw scenarios of script 117.
Outputs: out/summary_146.txt (format of summary_119), out/wu/multi_region_albedo_t.npz
"""
import importlib.util as ilu


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m145 = _load("m145", "145_multi_region_landuse_t.py")
m119 = _load("m119", "119_multi_region_albedo.py")
m119.m117.losses3 = lambda md, phi, tables, **kw: m145.losses3_t(md)
m119.m116.uniform = m145.m144.uniform_loss_scale
m119.m88.transfer_table = lambda phi: None             # the tables of the single-draw construction are not used
m119.SUMMARY, m119.OUT = "out/summary_146.txt", "out/wu/multi_region_albedo_t.npz"


if __name__ == "__main__":
    m119.main()
    s = open(m119.SUMMARY, encoding="utf-8").read()
    s = s.replace("119 — 多区域组合", "146 — 多区域组合（t copula 逐年，脚本 145 的情景）", 1).replace("117 主口径", "145 主口径")
    open(m119.SUMMARY, "w", encoding="utf-8").write(s)
