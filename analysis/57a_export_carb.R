# 57a — 把 Wu et al. (Nature 2026) 116 个 CARB 抵偿项目的坐标与逆转概率导出成 CSV，供 57 用。
base <- "../data_availabilityMC_publish/data_availabilityMC_publish"
e <- new.env()
load(file.path(base, "output/Rdata/combinedTobufferpool_ssp245_new_math.RData"), envir = e)
d <- get("coffset_select_ssp245_noNA", envir = e)
keep <- c("opr_id", "SSection", "State.x", "frt_delt", "drt_delt", "ins_delt", "comb_delt",
          "combsum_delt", "crF50_sem", "crF50_sem_fireOnly", "overall_risk_report",
          paste0(rep(c("lon", "lat"), 7), rep(1:7, each = 2)))
write.csv(d[, intersect(keep, names(d))], "out/wu/carb_projects_116.csv", row.names = FALSE)
cat("written", nrow(d), "rows\n")
