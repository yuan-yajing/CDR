"""脚本 113 的多进程工作模块（Windows spawn 需要可按模块名导入的函数）：火 / 其他自然扰动分组的瓦片聚合。"""
import importlib.util as ilu

_s = ilu.spec_from_file_location("m62", "62_gfc_by_driver.py")
m62 = ilu.module_from_spec(_s)
_s.loader.exec_module(m62)
m62.GROUPS = {"fire": (5,), "other": (7,)}
m62.AGG_DIR = "../raw/GFC_v110/agg_1_12_fire_other"
m62.OUT = "out/wu/gfc_fire_other_global.nc"


def run(path):
    return m62.agg_tile(path)
