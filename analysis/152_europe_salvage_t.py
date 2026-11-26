"""152 - Salvage logging in Europe (script 118) on the scenarios of the main dependence configuration of script 145
(t copula year by year for natural disturbance, Gaussian year by year for land-use conversion) instead of the
single-draw scenarios of script 117.
Output: out/summary_152.txt (format of summary_118)
"""
import importlib.util as ilu


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m145 = _load("m145", "145_multi_region_landuse_t.py")
m118 = _load("m118", "118_europe_salvage.py")
m118.m117.losses3 = lambda md, phi, tables, **kw: m145.losses3_t(md)
m118.m116.uniform = m145.m144.uniform_loss_scale
m118.m88.transfer_table = lambda phi: None             # the tables of the single-draw construction are not used
m118.SUMMARY = "out/summary_152.txt"


if __name__ == "__main__":
    m118.main()
    s = open(m118.SUMMARY, encoding="utf-8").read()
    s = s.replace("118 — 欧洲清理采伐的敏感性", "152 — 欧洲清理采伐的敏感性（t copula 逐年，脚本 145 的情景）", 1).replace("117 主口径", "145 主口径")
    open(m118.SUMMARY, "w", encoding="utf-8").write(s)
