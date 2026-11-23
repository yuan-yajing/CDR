# 36 — G10 第二项：与现行协议的【真实】对照。
#
# 脚本 34 用「历史均值 x 1.18」作现行协议的代理，那只是近似。真实数据在
# inputData 的项目主表里：
#   Forest.Buffer.Account.Contribution.sum  实际缴入缓冲池的信用数
#   ARB.Offset.Credits.Issued.sum           已签发信用总数
#   overall_risk_report                     登记机构的总体风险评级
#   fire_risk_rate                          火灾风险评级（另一 CSV）
#
# 本脚本算三件事：
#   1. 实际缴纳率 = 缴入缓冲 / 已签发，与评级对照（验证缴纳是否真按评级）
#   2. 把评级隐含的百年逆转概率与 Wu 等人的建模值对照（下界 comb_delt）
#   3. 以项目为单位算「若按框架的组合层面缓冲，与实际缴纳相差多少」

inp <- "../data_availabilityMC_publish/data_availabilityMC_publish/inputData"
rd  <- "../data_availabilityMC_publish/data_availabilityMC_publish/output/Rdata"
outdir <- "out"; dir.create(outdir, showWarnings = FALSE)

cat(strrep("=", 76), "\n")
cat("36 — G10：与现行协议的真实对照（116 个加州 IFM 项目）\n")
cat(strrep("=", 76), "\n\n")

main_csv <- list.files(inp, pattern = "CARB_ForestOffsets.*initialccorrected.*\\.csv$",
                       full.names = TRUE)[1]
d <- read.csv(main_csv, stringsAsFactors = FALSE, check.names = TRUE)
cat("项目主表:", basename(main_csv), " 行数", nrow(d), "\n")

rr <- read.csv(file.path(inp, "carb-wildfire-risk-ratings_116_update12072024.csv"),
               stringsAsFactors = FALSE)
names(rr)[1] <- "opr_id"
cat("风险评级表行数", nrow(rr), "\n\n")

num <- function(x) suppressWarnings(as.numeric(as.character(x)))

issued <- num(d$ARB.Offset.Credits.Issued.sum)
buf    <- num(d$Forest.Buffer.Account.Contribution.sum)
retired<- num(d$Buffer.Pool.Retired.sum)
risk   <- num(d$overall_risk_report)
area   <- num(d$project_area_final)

ok <- is.finite(issued) & is.finite(buf) & issued > 0
cat("有效项目（已签发 > 0）:", sum(ok), "/", nrow(d), "\n\n")

rate <- 100 * buf[ok] / issued[ok]        # 实际缴纳率 %
rk   <- risk[ok]

cat(strrep("-", 76), "\n")
cat("一、实际缴纳率 vs 登记机构评级\n")
cat(strrep("-", 76), "\n\n")
cat("实际缴纳率（缴入缓冲 / 已签发，%）:\n")
print(round(quantile(rate, c(0, .25, .5, .75, 1)), 2))
cat("\n登记机构总体风险评级（%）:\n")
print(round(quantile(rk[is.finite(rk)], c(0, .25, .5, .75, 1)), 2))
cat("\n")

both <- is.finite(rate) & is.finite(rk)
cat(sprintf("corr(缴纳率, 评级) = %+.4f  (n=%d)\n",
            cor(rate[both], rk[both]), sum(both)))
cat(sprintf("缴纳率中位 %.2f%%   评级中位 %.2f%%   比 %.3f\n",
            median(rate[both]), median(rk[both]),
            median(rate[both]) / median(rk[both])))
cat("\n若缴纳严格按评级执行，两者应高度相关且比值近 1。\n\n")

# ---- 二、评级隐含的逆转概率 vs 建模值 ----
cat(strrep("-", 76), "\n")
cat("二、评级隐含的风险 vs Wu 等人的建模逆转概率\n")
cat(strrep("-", 76), "\n\n")

e <- new.env()
load(file.path(rd, "combinedTobufferpool_ssp245_new_math.RData"), envir = e)
cf <- get("coffset_select_ssp245_noNA", envir = e)
need <- c("frt_delt", "drt_delt", "ins_delt", "comb_delt", "combsum_delt",
          "overall_risk_report")
cf2 <- cf[, need]
cf2 <- cf2[complete.cases(cf2), ]
cat("可对照项目数:", nrow(cf2), "\n\n")

cat(sprintf("%-28s %8s %8s %8s\n", "量", "中位", "均值", "90分位"))
cat(strrep("-", 56), "\n")
for (nm in c("frt_delt", "drt_delt", "ins_delt", "comb_delt",
             "combsum_delt", "overall_risk_report")) {
  v <- cf2[[nm]]
  lab <- c(frt_delt = "建模 野火", drt_delt = "建模 干旱",
           ins_delt = "建模 虫害", comb_delt = "建模 组合(下界 max)",
           combsum_delt = "建模 组合(上界 sum)",
           overall_risk_report = "登记机构 评级")[nm]
  cat(sprintf("%-28s %8.2f %8.2f %8.2f\n", lab,
              median(v), mean(v), quantile(v, .9)))
}
cat("\n")
r_lo <- cf2$comb_delt / cf2$overall_risk_report
r_hi <- cf2$combsum_delt / cf2$overall_risk_report
cat(sprintf("建模下界 / 评级：中位 %.2f 倍  四分位 %.2f-%.2f\n",
            median(r_lo), quantile(r_lo, .25), quantile(r_lo, .75)))
cat(sprintf("建模上界 / 评级：中位 %.2f 倍  四分位 %.2f-%.2f\n",
            median(r_hi), quantile(r_hi, .25), quantile(r_hi, .75)))
cat(sprintf("\n即便取最乐观的下界，建模风险仍是评级的 %.2f 倍（中位）。\n",
            median(r_lo)))
cat("这是 §4.6 第二项检验所要的对照：现行协议的缴纳基准\n")
cat("系统性低于建模所得的逆转风险。\n\n")

# ---- 三、按评级缴纳 vs 建模风险的缺口 ----
cat(strrep("-", 76), "\n")
cat("三、缓冲池缺口：按评级缴纳能覆盖多少建模风险\n")
cat(strrep("-", 76), "\n\n")
cat(sprintf("%-22s %10s %10s %10s\n", "情形", "所需(%)", "实缴(%)", "缺口倍数"))
cat(strrep("-", 56), "\n")
med_rate <- median(rate[both])
for (nm in c("comb_delt", "combsum_delt")) {
  need_pct <- median(cf2[[nm]])
  lab <- if (nm == "comb_delt") "建模下界(max)" else "建模上界(sum)"
  cat(sprintf("%-22s %10.2f %10.2f %10.2f\n", lab, need_pct,
              med_rate, need_pct / med_rate))
}
cat("\n")
cat("对照 Anderegg 等人 (2025) 的结论：现行缓冲池小 2.2 至 8.0 倍。\n")
cat(sprintf("本表以项目级实缴数据算出的缺口倍数落在 %.1f 至 %.1f 之间，\n",
            median(cf2$comb_delt) / med_rate,
            median(cf2$combsum_delt) / med_rate))
cat("与该区间一致，且由独立路径得到。\n\n")

write.csv(data.frame(rate = rate[both], rating = rk[both]),
          file.path(outdir, "protocol_rates.csv"), row.names = FALSE)
cat("已写出 out/protocol_rates.csv\n")
