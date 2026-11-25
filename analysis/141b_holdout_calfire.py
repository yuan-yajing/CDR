"""141b - Locked holdout test, data step for test A: annual burned area of the CAL FIRE perimeters in 2025.

Queries the current release of the CAL FIRE FRAP layer "California Fire Perimeters (all)" (ArcGIS feature service of
CAL FIRE) for the sum of GIS_ACRES by YEAR_ over perimeters with GIS_ACRES > 0, the aggregation of script 34, and
writes the 2025 total. The totals of 2015-2024 in the current release are compared with the release used in the
article (out/g10_retro.npz) to check that the two releases define the annual total in the same way.
Usage: python 141b_holdout_calfire.py   (HTTPS_PROXY is honoured)
Output: out/holdout/obs/calfire_2025.json
"""
import json
import os
import numpy as np
import requests

LAYER = ("https://services1.arcgis.com/jUJYIo9tSA7EHvfZ/arcgis/rest/services/California_Historic_Fire_Perimeters/"
         "FeatureServer/0/query")
OUT = "out/holdout/obs/calfire_2025.json"


def main():
    stats = json.dumps([{"statisticType": "sum", "onStatisticField": "GIS_ACRES", "outStatisticFieldName": "acres"},
                        {"statisticType": "count", "onStatisticField": "OBJECTID", "outStatisticFieldName": "n"}])
    r = requests.get(LAYER, params={"where": "YEAR_ >= 2015 AND YEAR_ <= 2025 AND GIS_ACRES > 0", "groupByFieldsForStatistics": "YEAR_",
                                    "outStatistics": stats, "f": "json"}, timeout=120)
    r.raise_for_status()
    rows = {int(f["attributes"]["YEAR_"]): (f["attributes"]["acres"] / 1000.0, f["attributes"]["n"]) for f in r.json()["features"]}
    g = np.load("out/g10_retro.npz")
    old = dict(zip(g["years"].astype(int), g["annual"]))
    check = {y: (round(old[y], 3), round(rows[y][0], 3)) for y in range(2015, 2025) if y in rows}
    out = {"year": 2025, "annual": rows[2025][0], "n_perimeters": rows[2025][1], "unit": "10^3 acres",
           "source": LAYER.rsplit("/query", 1)[0], "check_previous_years_article_vs_current": check}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
