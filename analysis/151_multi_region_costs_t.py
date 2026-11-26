"""151 - Regional afforestation costs in the multi-region portfolio (script 120) on the scenarios of the main
dependence configuration of script 145 instead of the single-draw scenarios of script 117.
Output: out/summary_151.txt (format of summary_120)
"""
import importlib.util as ilu


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m145 = _load("m145", "145_multi_region_landuse_t.py")
m120 = _load("m120", "120_multi_region_costs.py")
m120.m117.losses3 = lambda md, phi, tables, **kw: m145.losses3_t(md)
m120.m116.uniform = m145.m144.uniform_loss_scale
m120.m88.transfer_table = lambda phi: None             # the tables of the single-draw construction are not used
m120.SUMMARY = "out/summary_151.txt"


if __name__ == "__main__":
    m120.main()
    s = open(m120.SUMMARY, encoding="utf-8").read()
    s = s.replace("120 — 多区域组合", "151 — 多区域组合（t copula 逐年，脚本 145 的情景）", 1)
    open(m120.SUMMARY, "w", encoding="utf-8").write(s)
