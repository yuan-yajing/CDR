# 19 — 那 116 个加州抵偿项目的实际面积分布。
#
# 动机：rho_c 强烈依赖聚合尺度（脚本 17/18），而估计尺度必须等于项目尺度。
# 此前用 990 m 块是错的——远小于单个项目，把项目内部变异也当成可分散部分。
# 本脚本读出项目面积，据此确定该用哪个聚合尺度。

base <- "../data_availabilityMC_publish/data_availabilityMC_publish"
outdir <- "out"; dir.create(outdir, showWarnings = FALSE)

e <- new.env()
load(file.path(base, "output/Rdata/combinedTobufferpool_ssp245_new_math.RData"), envir = e)
d <- get("coffset_select_ssp245_noNA", envir = e)

cat(strrep("=", 74), "\n")
cat("19 — 加州抵偿项目的面积分布（n =", nrow(d), "）\n")
cat(strrep("=", 74), "\n\n")

acol <- grep("project_area|area_final", names(d), value = TRUE)
cat("面积相关字段:", paste(acol, collapse = ", "), "\n\n")

a <- suppressWarnings(as.numeric(d[[acol[1]]]))
a <- a[is.finite(a) & a > 0]
cat("有效记录:", length(a), "\n\n")

# 单位判断：加州 IFM 项目典型规模数千至数万英亩
cat("原始值分位数:\n")
print(round(quantile(a, c(0, .1, .25, .5, .75, .9, 1)), 1))
cat("\n均值", round(mean(a), 1), " 中位", round(median(a), 1), "\n\n")

# 若单位为公顷
cat(strrep("-", 74), "\n")
cat("按公顷解读（若字段单位为 ha）\n")
cat(strrep("-", 74), "\n")
q <- quantile(a, c(.1, .25, .5, .75, .9))
for (i in seq_along(q)) {
  ha <- q[i]
  km2 <- ha / 100
  side <- sqrt(km2)
  cat(sprintf("  %4s%%  %10.0f ha = %8.1f km^2  等效边长 %6.1f km\n",
              names(q)[i], ha, km2, side))
}
cat("\n")
cat(sprintf("  中位项目等效边长 %.1f km\n", sqrt(median(a) / 100)))
cat(sprintf("  均值项目等效边长 %.1f km\n", sqrt(mean(a) / 100)))
cat("\n")

cat(strrep("-", 74), "\n")
cat("对聚合尺度的含义\n")
cat(strrep("-", 74), "\n")
side_med <- sqrt(median(a) / 100)
cands <- c(1.0, 3.3, 9.9, 16.5)
best <- cands[which.min(abs(cands - side_med))]
cat(sprintf("中位项目等效边长 %.1f km，故 17/18 中最接近的聚合尺度是 %.1f km。\n",
            side_med, best))
cat("rho_c 应在该尺度上估计并引用。\n\n")

write.csv(data.frame(area = a), file.path(outdir, "project_areas.csv"),
          row.names = FALSE)
cat("已写出 out/project_areas.csv\n")
