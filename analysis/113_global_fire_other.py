"""113 — 全球 GFC 林地损失按驱动拆成「野火」（Sims 类 5）与「其他自然扰动」（类 7），逐年，1/12°（多区域组合 B 的输入）。
复用脚本 62 的瓦片聚合（脚本 89 只算了太平洋四个瓦片）；缓存目录同 89，可续跑；多进程函数放在 gfc_fire_other_worker.py。
输出：out/wu/gfc_fire_other_global.nc（loss_fire、loss_other，占格点面积比例，与 gee_global_8km.nc 同网格）
"""
import glob
import os
import time
import numpy as np
import gfc_fire_other_worker as W


def aggregate():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    m58 = W.m62.m58
    m58.drivers()
    files = sorted(glob.glob(os.path.join(m58.GFC_DIR, "*.tif")))
    t = time.time()
    with ProcessPoolExecutor(m58.WORKERS) as ex:
        futs = [ex.submit(W.run, f) for f in files]
        for k, fu in enumerate(as_completed(futs), 1):
            name, st = fu.result()
            if k % 20 == 0 or k == len(files):
                print(f"  {k}/{len(files)}  {time.time() - t:.0f} s  {name} {st}", flush=True)


def merge_check():
    import xarray as xr
    try:
        W.m62.merge()
    except AttributeError:
        pass                                     # 62.merge 的检查行引用 loss_natural，这里没有该组
    d = xr.open_dataset(W.m62.OUT)
    g = xr.open_dataset(W.m62.m58.m54.OUT)
    tot = d.loss_fire.values + d.loss_other.values
    print("火 + 其他 与 loss_nat_gfw 的最大差", float(np.nanmax(np.abs(tot - g.loss_nat_gfw.values))), flush=True)


if __name__ == "__main__":
    aggregate()
    merge_check()
