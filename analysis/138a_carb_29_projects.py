"""Per-project CARB issuance / buffer / reversal summary for the 29 Pacific-state (CA/OR/WA) projects.

The 29 projects are the CA/OR/WA projects with ARBOC issuance in the Badgley et al. forest-offsets
database (the set used by analysis/102_registry_pool_retro.py). Figures come from CARB's ARB Offset
Credit Issuance Table (xlsx as downloaded).

Usage: python 138a_carb_29_projects.py <arboc_issuance.xlsx> ../protocols/inputs/badgley_db/forest-offsets-database-v1.0.csv
       out/wu/carb_projects_116.csv out/wu/carb_29_projects_issuance.csv
The output csv is read by 138_registry_rule_sim.py.
"""
import io
import sys

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


def main(xlsx, dbcsv, carbcsv, out):
    db = pd.read_csv(dbcsv)
    carb = pd.read_csv(carbcsv).set_index("opr_id")
    db["state"] = [carb.loc[p, "State.x"] if p in carb.index else "?" for p in db.opr_id]
    ids = db[db.state.isin(["CA", "OR", "WA"]) & (db.arbocs_issuance > 0)].opr_id.tolist()
    df = pd.read_excel(xlsx, sheet_name="ARB Offset Credit Issuance")
    df.columns = [str(c).strip() for c in df.columns]
    num = ["ARB Offset Credits Issued", "Forest Buffer Account Contribution", "Unintentional Reversal",
           "Intentional Reversal", "Buffer Pool Retired"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    rows = []
    for pid in ids:
        s = df[df["OPR Project ID"].astype(str).str.strip() == pid]
        if s.empty:
            rows.append(dict(opr_id=pid, in_table=False))
            continue
        iss = s["ARB Offset Credits Issued"].fillna(0)
        buf = s["Forest Buffer Account Contribution"].fillna(0)
        pos = (iss > 0) & (buf > 0)
        ratio = (buf[pos] / iss[pos]) if pos.any() else pd.Series(dtype=float)
        term = s["Reporting Period"].astype(str).str.contains("terminat", case=False).any() or \
            s["Comment"].astype(str).str.contains("resulted in project termination|has terminated", case=False).any()
        rows.append(dict(
            opr_id=pid, carb_id=s["CARB Project ID"].iloc[0], name=s["Offset Project Name"].iloc[0],
            state=s["State"].iloc[0], early_action=(~s["Early Action/ Compliance"].astype(str).str.strip().eq("COP")).any(),
            n_rp=int(s["Reporting Period"].astype(str).str.fullmatch(r"\d+").sum()),
            first_rp_end=pd.to_datetime(s["Reporting Period End Date"]).min(),
            last_rp_end=pd.to_datetime(s["Reporting Period End Date"]).max(),
            issued_incl_buffer=int(iss.sum()), buffer_contrib=int(buf.sum()),
            buffer_share=float(buf.sum() / iss.sum()) if iss.sum() > 0 else np.nan,
            ratio_min=float(ratio.min()) if len(ratio) else np.nan,
            ratio_max=float(ratio.max()) if len(ratio) else np.nan,
            unintentional_reversal=int(-s["Unintentional Reversal"].fillna(0).sum()),
            intentional_reversal=int(-s["Intentional Reversal"].fillna(0).sum()),
            own_buffer_retired_for_any_reversal=int(s["Buffer Pool Retired"].fillna(0).sum()),
            terminated=bool(term), in_table=True))
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(r.drop(columns=["name"]).to_string(index=False))
    t = r[r.in_table]
    print("\nTOTAL issued", t.issued_incl_buffer.sum(), "buffer", t.buffer_contrib.sum(),
          "share", t.buffer_contrib.sum() / t.issued_incl_buffer.sum(),
          "unintentional reversals", t.unintentional_reversal.sum(),
          "intentional", t.intentional_reversal.sum())
    print("unintentional / own buffer:", t.unintentional_reversal.sum() / t.buffer_contrib.sum())


if __name__ == "__main__":
    main(*sys.argv[1:5])
