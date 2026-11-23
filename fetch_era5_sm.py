"""ERA5 月均土壤体积含水量（0–7、7–28、28–100 cm 三层），0.25°，全球，1981–2022。

用途    方案 §4.1 干旱：Canarini 2017 的干旱强度是土壤含水量相对对照的减少，
        SPEI 要先换算成土壤水分亏缺（或直接用土壤含水量）
数据集  reanalysis-era5-single-levels-monthly-means（CDS），key 读 ~/.cdsapirc
输出    raw/ERA5_SM/swvl_<起年>_<止年>.grib，每段 7 年；先写 .part，核对消息数后改名，已完成的段跳过
用法    python fetch_era5_sm.py
"""
import os
import time
import cdsapi
import eccodes

DATASET = "reanalysis-era5-single-levels-monthly-means"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw", "ERA5_SM")
LOG = f"{OUT}/fetch_era5_sm.log"
VARS = ["volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2", "volumetric_soil_water_layer_3"]
Y0, Y1, CHUNK = 1981, 2022, 7


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def n_messages(path):
    n = 0
    with open(path, "rb") as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None:
                return n
            eccodes.codes_release(h)
            n += 1


def main():
    os.makedirs(OUT, exist_ok=True)
    client = cdsapi.Client(quiet=True, progress=False)
    for a in range(Y0, Y1 + 1, CHUNK):
        b = min(a + CHUNK - 1, Y1)
        target = f"{OUT}/swvl_{a}_{b}.grib"
        if os.path.exists(target):
            log(f"{a}–{b} 已存在，跳过")
            continue
        expect = (b - a + 1) * 12 * len(VARS)
        req = dict(product_type=["monthly_averaged_reanalysis"], variable=VARS,
                   year=[str(y) for y in range(a, b + 1)], month=[f"{m:02d}" for m in range(1, 13)],
                   time=["00:00"], data_format="grib", download_format="unarchived")
        for attempt in range(1, 4):
            try:
                t = time.time()
                part = target + ".part"
                if os.path.exists(part):
                    os.remove(part)
                client.retrieve(DATASET, req, part)
                n = n_messages(part)
                if n != expect:
                    raise RuntimeError(f"消息数 {n}，应为 {expect}")
                os.replace(part, target)
                log(f"{a}–{b} 完成，{os.path.getsize(target) / 1e6:.0f} MB，{(time.time() - t) / 60:.1f} 分钟")
                break
            except Exception as e:
                log(f"{a}–{b} 第 {attempt} 次失败：{str(e)[:300]}")
                if attempt < 3:
                    time.sleep(120)
    log("DONE")


if __name__ == "__main__":
    main()
