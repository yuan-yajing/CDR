"""64 — 注册机构缓冲池规则的程序实现：ACR Risk Tool v2.0 与 Verra AFOLU NPR Tool v5.0。

方案 §4.4「与现行协议对比」要求对同一组项目算出现行协议规定的缓冲池比例。
这里把两份协议文件逐条写成函数，输入是协议要求的各项评估结果，输出缓冲池比例。

文件（../protocols/）
--------------------------
  ACR-Risk-Tool-v2.0-2024-11-19.pdf
      Tool for Reversal Risk Analysis and Buffer Pool Contribution Determination v2.0，2024-11
      （2024-11-19 起的报告期必须使用）
  Verra_Procedure_AFOLU_NPR_Tool_v5.0.pdf
      Procedure for Applying the AFOLU Non-Permanence Risk Tool v5.0，2025-12-16
  Verra_AFOLU_NPR_Calculation_Tool_v4.2.xlsx
      上一版的 Excel 计算工具。v5.0 的「未来气候影响放大系数」只说「由数字工具计算」，
      没有给公式；这里沿用 v4.2 表 3.1 的算法，见 verra_climate_factor 的说明

两套规则的结构差别（对方案有意义的部分）
----------------------------------------
  ACR    缓冲比例 = 1 − Π(1 − r_k)，r_k 为各风险百分比（乘法合成）
  Verra  缓冲比例 = 内部 + 外部 + 自然 三类评分直接相加，下限 12，上限 60（超过即不合格）
  两者都按单个项目评估；ACR 只有「多样化调整」一项与项目间分散有关，且只看生态区个数、
  面积和地块数，与灾害的空间相关无关；Verra 没有任何组合层面的项。
"""
import math

PCT = 0.01


# ============================================================================
# ACR Risk Tool v2.0（2024-11）
# ============================================================================
# 表 4：按信用评级的财务风险（%）
ACR_CREDIT_RATING = {
    "Aaa": 3.000, "AAA": 3.000, "Aa1": 3.275, "AA+": 3.275, "Aa2": 3.550, "AA": 3.550,
    "Aa3": 3.825, "AA-": 3.825, "A1": 4.100, "A+": 4.100, "A2": 4.375, "A": 4.375,
    "A3": 4.650, "A-": 4.650, "Baa1": 4.925, "BBB+": 4.925, "Baa2": 5.200, "BBB": 5.200,
    "Baa3": 5.475, "BBB-": 5.475,
}
ACR_FIN_DEFAULT = 5.75          # §3.1 保守默认值
ACR_FIN_LAND_TRUST = 3.5        # §3.1 经认证的土地信托
ACR_ILAT = {"US": 5.53, "CA": 3.39}   # 脚注 10：ILAT 风险分（2021-08 版）
# 表 5 / 表 7：WHP 分级 → 野火风险（%）
ACR_WHP_FOREST = {"very_low": 4, "low": 6, "moderate": 8, "high": 10, "very_high": 12,
                  "non_burnable": 0, "water": 0}
ACR_WHP_NONFOREST = {"very_low": 2, "low": 3, "moderate": 4, "high": 5, "very_high": 6,
                     "non_burnable": 0, "water": 0}
ACR_REGIONAL_FIRE = {"low": 5, "moderate": 7, "high": 11}        # 表 6（美国以外林业）
# 表 8：NFHL 洪水区 → 水文风险（%）
ACR_NFHL = {"A_or_V": 5, "B_or_X_shaded": 1, "C_or_X_unshaded": 0}
ACR_FLOOD_TOLERANCE = {"OBL": 1.00, "FACW": 0.75, "FAC": 0.50, "FACU": 0.25, None: 0.0}


def acr_financial(option="default", credit_rating=None, business_score=None):
    """§3.1。option ∈ default | rating | score | land_trust。返回 %。"""
    if option == "default":
        return ACR_FIN_DEFAULT
    if option == "land_trust":
        return ACR_FIN_LAND_TRUST
    if option == "rating":
        return ACR_CREDIT_RATING[credit_rating]
    if option == "score":                        # 式 1：(1 − score/100)·5.5% + 3%
        s = min(max(business_score, 0), 100)
        return (1 - s / 100) * 5.5 + 3.0
    raise ValueError(option)


def acr_social_political(avg_wgi):
    """§3.2 式 2：(1 − (WGI + 2.5)/5)·8%，WGI 为六项指标近五年平均，−2.5 到 +2.5。"""
    w = min(max(avg_wgi, -2.5), 2.5)
    return (1 - (w + 2.5) / 5) * 8.0


def acr_illegal_logging(ilat_score, financial_pct):
    """§3.3 式 3：ILAT/100 × 财务风险 × 0.5（只对林业项目）。"""
    return ilat_score / 100 * financial_pct * 0.5


def acr_wildfire(project_type="forest", in_us=True, whp_fractions=None, regional=None,
                 mitigation=False):
    """§3.4。whp_fractions：{WHP 分级: 面积占比}，在项目多边形内按面积加权（式 4）。

    林业：基础风险下限 4%，有近期减灾处理可减 25%（式 4、式 5）。
    湿地：无下限；农地、草地、灌丛：下限 2%；这三类不能用减灾调整。
    美国以外：林业按表 6 的区域分级；湿地默认 2%，其他非林业默认 3%。
    """
    forest = project_type == "forest"
    if not in_us:
        if forest:
            base = ACR_REGIONAL_FIRE[regional]
        else:
            return 2.0 if project_type == "wetland" else 3.0
    else:
        table = ACR_WHP_FOREST if forest else ACR_WHP_NONFOREST
        tot = sum(whp_fractions.values())
        base = sum(table[k] * v for k, v in whp_fractions.items()) / tot
        if forest:
            base = max(base, 4.0)
        elif project_type != "wetland":
            base = max(base, 2.0)
        else:
            return base
    if not forest:
        return base
    return base * (1 - (0.25 if mitigation else 0.0))


def acr_biotic(in_us=True, nidrm_mean_pct=None, dead_wood_included=False, mitigation_adj=0.0):
    """§3.5 式 6、式 7（只对林业项目）。

    美国：NIDRM 「pct_tbaloss」（未来 15 年活立木断面积损失百分比）在项目内按面积加权的均值；
          含枯立木碳库时减半；减半后的值下限 4%；再乘 (1 − 减灾与近期死亡调整)，调整上限 25%。
    美国以外：默认 8%，含枯立木碳库时减半。
    """
    dw = 0.5 if dead_wood_included else 0.0
    if not in_us:
        return 8.0 * (1 - dw)
    base = max(nidrm_mean_pct * (1 - dw), 4.0)
    return base * (1 - min(mitigation_adj, 0.25))


def acr_hydrologic(project_type="forest", in_us=True, nfhl_fractions=None,
                   flood_tolerance=None, wetland_share=0.0):
    """§3.6。美国：NFHL 洪水区面积加权（表 8），再按耐涝树种在碳储量中的占比折减；
    无 NFHL 数据的面积按 5% 计（林业也可自证更低，这里取保守值）。
    美国以外：表 9；有耐涝树种可减半。flood_tolerance：{指标等级: 碳储量占比}。"""
    if project_type not in ("forest", "wetland", "grassland"):
        return 0.0
    red = sum(ACR_FLOOD_TOLERANCE[k] * v for k, v in (flood_tolerance or {}).items())
    if not in_us:
        base = 5.0 if (project_type == "wetland" or wetland_share >= 0.60) else 0.0
        return base * (0.5 if red > 0 else 1.0)
    tot = sum(nfhl_fractions.values())
    base = sum(ACR_NFHL.get(k, 5) * v for k, v in nfhl_fractions.items()) / tot
    return base * (1 - red)


ACR_OTHER_NATURAL = 2.0                          # §3.7 默认值


def acr_conservation(commitment=None, area_share=1.0):
    """§3.8：有法律约束的保护承诺 −2%，且有第三方年度监测 −3%；按覆盖面积比例折算。"""
    adj = {None: 0.0, "legal": -2.0, "legal_monitored": -3.0}[commitment]
    return adj * area_share


def acr_diversified(aggregated, acres, parcels, eco_regions):
    """§3.9 式 8：只对聚合 / PDA 项目，且面积 > 10 000 英亩、非相邻地块 > 5 才适用。
    表 10：生态区 1/2/3 → −1/−2/−3%（每个生态区须含 ≥ 10% 碳储量）；
    表 11：面积 1–2 万 / 2–5 万 / ≥ 5 万英亩 → −0.5/−1.0/−1.5%；
    表 12：地块 5–14 / 15–29 / ≥ 30 → −0.5/−1.0/−1.5%。"""
    if not (aggregated and acres > 10_000 and parcels > 5):
        return 0.0
    eco = -min(max(eco_regions, 1), 3) * 1.0
    area = -0.5 if acres < 20_000 else (-1.0 if acres < 50_000 else -1.5)
    par = -0.5 if parcels <= 14 else (-1.0 if parcels <= 29 else -1.5)
    return eco + area + par


def acr_buffer(p):
    """§4.1 式 9：缓冲比例 = 100% − Π(100% − r_k)。

    p 为字典，键见下；缺省按协议的默认值或「不适用」。返回 (缓冲比例 %, 各项明细)。
    所有项目：financial, social_political, wildfire, other_natural, conservation, diversified
    林业另加：illegal_logging, biotic, hydrologic；湿地、草地另加 hydrologic。
    """
    ptype = p.get("project_type", "forest")
    in_us = p.get("in_us", True)
    r = {}
    r["financial"] = acr_financial(**p.get("financial", {}))
    r["social_political"] = acr_social_political(p["avg_wgi"])
    if ptype == "forest":
        r["illegal_logging"] = acr_illegal_logging(p.get("ilat", ACR_ILAT["US"]), r["financial"])
    r["wildfire"] = acr_wildfire(ptype, in_us, **p.get("wildfire", {}))
    if ptype == "forest":
        r["biotic"] = acr_biotic(in_us, **p.get("biotic", {}))
    if ptype in ("forest", "wetland", "grassland"):
        r["hydrologic"] = acr_hydrologic(ptype, in_us, **p.get("hydrologic", {}))
    r["other_natural"] = ACR_OTHER_NATURAL
    r["conservation"] = acr_conservation(**p.get("conservation", {}))
    r["diversified"] = acr_diversified(**p.get("diversified", dict(aggregated=False, acres=0,
                                                                  parcels=0, eco_regions=1)))
    prod = math.prod(1 - v * PCT for v in r.values())
    return (1 - prod) * 100, r


# ============================================================================
# Verra AFOLU Non-Permanence Risk Tool v5.0（2025-12-16）
# ============================================================================
FAIL = "Risk Failed"
# 表 10：历史自然风险评分。行：显著性（单次事件损失碳储量比例），列：历史发生频率
VERRA_SIGNIFICANCE = ["catastrophic", "devastating", "major", "minor", "insignificant"]
VERRA_LIKELIHOOD = ["lt10", "10to25", "25to50", "50to100", "ge100"]   # 平均重现期（年）
VERRA_T10 = {
    "catastrophic": [FAIL, 30, 20, 5, 4],
    "devastating": [30, 20, 5, 4, 3],
    "major": [20, 5, 4, 3, 2],
    "minor": [5, 4, 3, 2, 1],
    "insignificant": [4, 3, 2, 1, 1],
}
VERRA_MITIGATION = {None: 1.0, "prevention": 0.5, "history": 0.5, "both": 0.25}
# 表 13 的 SLR 评分矩阵与表 10 数值相同，列为 SLR 影响等级 5（高）… 1（不显著）
VERRA_SLR_ADAPT = {None: 1.0, "eba": 0.5, "planning": 0.5, "barriers": 0.6, "two_or_more": 0.25}


def verra_significance(loss_fraction, transient=False):
    """单次事件损失碳储量比例 → 显著性等级（表 10 行）；10 年内完全恢复视为 insignificant。"""
    if transient or loss_fraction < 0.05:
        return "insignificant"
    if loss_fraction < 0.25:
        return "minor"
    if loss_fraction < 0.50:
        return "major"
    if loss_fraction < 0.70:
        return "devastating"
    return "catastrophic"


def verra_likelihood(return_period_years):
    """平均重现期 → 频率等级（表 10 列）。§2.4.2：按过去 100 年的平均发生次数。"""
    t = return_period_years
    if t < 10:
        return "lt10"
    if t < 25:
        return "10to25"
    if t < 50:
        return "25to50"
    if t < 100:
        return "50to100"
    return "ge100"


def verra_natural_score(significance, likelihood, mitigation=None):
    """表 10 × 缓解系数（§2.4.3）。'catastrophic' 且十年以内一次 → 不合格。"""
    if significance is None:
        return 0.0
    s = VERRA_T10[significance][VERRA_LIKELIHOOD.index(likelihood)]
    return FAIL if s == FAIL else s * VERRA_MITIGATION[mitigation]


VERRA_CID_CONFIDENCE = {"high_increase": 1.0, "medium_increase": 0.75, "low": 0.5,
                        "medium_decrease": 0.75, "high_decrease": 1.0}


def verra_climate_factor(cid_regions, adaptive_criteria=0):
    """未来气候影响放大系数（§2.4.4，表 11 的 1–1.4）。

    v5.0 只写「由数字工具计算」；这里照 v4.2 Excel「3.1 Future Climate Impact」的公式：
      1 每个 IPCC 参考区内，对每个 CID 取影响等级 × 方向置信度权重（高 1、中 0.75、低 0.5）
      2 只取「对项目为负面」且加权分 ≥ 2 的 CID 求平均（AVERAGEIFS(…, ">=2", "Negative")）
      3 按项目面积在各参考区的占比加权求和，得综合 CID 分
      4 综合分 ≥ 4 → 1.4，≥ 3 → 1.3，≥ 2 → 1.2，≥ 1 → 1.1，否则 1.0
      5 满足至少 5 项适应能力标准时，放大部分减 40%：1 + 0.6 × (系数 − 1)
    cid_regions：[(面积占比, [(影响等级, 置信度键, 是否负面), ...]), ...]
    """
    total = 0.0
    for share, cids in cid_regions:
        w = [lvl * VERRA_CID_CONFIDENCE[conf] for lvl, conf, neg in cids if neg]
        w = [x for x in w if x >= 2]
        total += share * (sum(w) / len(w) if w else 0.0)
    f = 1.4 if total >= 4 else 1.3 if total >= 3 else 1.2 if total >= 2 else 1.1 if total >= 1 else 1.0
    if adaptive_criteria >= 5 and f > 1:
        f = 1 + 0.6 * (f - 1)
    return f


def verra_natural(hazards, climate_factor=1.0, slr=None):
    """§2.4、表 11。hazards：[{name, significance, likelihood, mitigation, climate}]。
    返回 (自然风险总分或 FAIL, 明细)。总分 > 35 不合格。"""
    nr_c = nr_nc = 0.0
    det = {}
    for h in hazards:
        s = verra_natural_score(h["significance"], h["likelihood"], h.get("mitigation"))
        det[h["name"]] = s
        if s == FAIL:
            return FAIL, det
        if h.get("climate", h["name"] in ("fire", "pest", "weather")):
            nr_c += s
        else:
            nr_nc += s
    slr_score = 0.0
    if slr:
        lvl = {5: 0, 4: 1, 3: 2, 2: 3, 1: 4}[slr["impact_level"]]
        s = VERRA_T10[slr["significance"]][lvl]
        if s == FAIL:
            return FAIL, det
        slr_score = s * VERRA_SLR_ADAPT[slr.get("adaptation")]
    total = nr_c * climate_factor + nr_nc + slr_score
    det.update(NR_c=nr_c * climate_factor, NR_nc=nr_nc, SLR=slr_score)
    return (FAIL if total > 35 else max(total, 0.0)), det


def verra_internal(pm, fv, oc, pl):
    """§2.2、表 5：内部风险 = PM + FV + OC + PL，各项先截到 ≥ 0；> 35 不合格。
    各项由表 1–4 的问答得出，这里接收已算好的子项分（FAIL 直接传入 FAIL）。
    表 4 项目寿命：无法律约束 25 − 寿命/5；有法律约束 25 − 寿命/4；≥ 100 年法律约束为 0。"""
    parts = [pm, fv, oc, pl]
    if FAIL in parts:
        return FAIL
    t = sum(max(x, 0) for x in parts)
    return FAIL if t > 35 else t


def verra_project_longevity(years, legal=False, legal_100yr=False, registered_2024_on=True):
    if legal_100yr:
        return 0.0
    if years < (40 if registered_2024_on else 30):
        return FAIL
    return max(25 - years / (4 if legal else 5), 0.0)


def verra_external(lt, se, pc):
    """§2.3、表 9：外部风险 = LT + SE + PC；> 20 不合格。"""
    parts = [lt, se, pc]
    if FAIL in parts:
        return FAIL
    t = sum(max(x, 0) for x in parts)
    return FAIL if t > 20 else t


def verra_political(avg_wgi, ndc_mitigation=False):
    """表 8：WGI < −0.79 → 6，< −0.32 → 4，< 0.19 → 2，< 0.82 → 1，否则 0；NDC 缓解 −2，下限 0。"""
    s = 6 if avg_wgi < -0.79 else 4 if avg_wgi < -0.32 else 2 if avg_wgi < 0.19 else 1 if avg_wgi < 0.82 else 0
    return max(s - (2 if ndc_mitigation else 0), 0)


def verra_buffer(internal, external, natural):
    """§2.5、表 15：总分 = 内部 + 外部 + 自然，向上取整，下限 12，> 60 不合格；百分比即缓冲比例。"""
    if FAIL in (internal, external, natural):
        return FAIL
    t = math.ceil(round(internal + external + natural, 9))
    if t > 60:
        return FAIL
    return max(t, 12)
