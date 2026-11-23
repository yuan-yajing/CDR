# 105 — 离散时间 Cox 模型（频率）与 gamma 严重度模型，INLA + SPDE（方案 §4.2 第一阶段）
# 用法：Rscript 105_cox_fit.R <response> <last_train_year> <max_edge_km> <covs>
#   response：ev_fire / ev_other / ev_any1（频率，cloglog）或 sev_fire / sev_other（严重度，gamma，对数链接）
#   covs：none（只有距平）/ clim（加 FWI、土壤水的空间气候态）/ climwhp（再加 WHP 2023）
# 频率：y ~ b0 + [fwic + smc (+ whp)] + fwi + sm + f(year, iid) + f(u, SPDE)；严重度：sev ~ b0 + [静态协变量] + f(u, SPDE)
# 输出：out/wu/cox_<response>_<last>_<edge>_<covs>_fixed.csv、_u.csv、_year.csv
lib <- Sys.getenv("R_LIBS_USER"); .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({library(INLA); library(fmesher)})
args <- commandArgs(trailingOnly = TRUE)
resp <- args[1]
last <- as.numeric(args[2])
max_edge <- as.numeric(args[3])
covs <- if (length(args) >= 4) args[4] else "none"
rep_v <- length(args) >= 5 && args[5] == "rep"          # 加每年独立重复的 SPDE 年度场 v_it（同年内的空间相关）
tag <- paste0("out/wu/cox_", resp, "_", last, "_", max_edge, "_", covs, if (rep_v) "_rep" else "")
d <- read.csv("out/wu/cox_pacific.csv")
cl <- read.csv("out/wu/inla_pacific_cells.csv")
d <- d[d$year <= last, ]
sev <- grepl("^sev_", resp)
if (sev) d <- d[is.finite(d[[resp]]), ]
loc <- as.matrix(cl[, c("x_km", "y_km")])
mesh <- fmesher::fm_mesh_2d_inla(loc = loc, max.edge = c(max_edge, 3 * max_edge), cutoff = max_edge / 4, offset = c(50, 300))
spde <- inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(50, 0.5), prior.sigma = c(1, 0.5))
yr <- d$year - 2000
idx_u <- inla.spde.make.index("u", n.spde = spde$n.spde)
A_u <- inla.spde.make.A(mesh, loc = loc[d$cell, ])
y <- d[[resp]]
st <- switch(covs, none = character(0), clim = c("fwic", "smc"), climwhp = c("fwic", "smc", "whp"), climlf = c("fwic", "smc", "lf"))
eff <- data.frame(b0 = rep(1, nrow(d)))
for (v in st) eff[[v]] <- d[[v]]
if (!sev) { eff$fwi <- d$fwi; eff$sm <- d$sm; eff$year <- yr }
if (rep_v && !sev) {
  nyr <- max(yr)
  idx_v <- inla.spde.make.index("v", n.spde = spde$n.spde, n.repl = nyr)
  A_v <- inla.spde.make.A(mesh, loc = loc[d$cell, ], repl = yr, n.repl = nyr)
  stk <- inla.stack(data = list(y = y), A = list(A_u, A_v, 1), effects = list(idx_u, idx_v, eff), tag = "est")
} else stk <- inla.stack(data = list(y = y), A = list(A_u, 1), effects = list(idx_u, eff), tag = "est")
rhs <- paste(c("-1", "b0", st), collapse = " + ")
if (sev) {
  f <- as.formula(paste("y ~", rhs, "+ f(u, model = spde)"))
  fam <- "gamma"; cf <- list()
} else {
  f <- as.formula(paste("y ~", rhs, "+ fwi + sm + f(year, model = 'iid', hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)))) + f(u, model = spde)", if (rep_v) " + f(v, model = spde, replicate = v.repl)" else ""))
  fam <- "binomial"; cf <- list(link = "cloglog")
}
t0 <- Sys.time()
fit <- inla(f, family = fam, control.family = cf, data = inla.stack.data(stk), control.predictor = list(A = inla.stack.A(stk)),
            control.inla = list(int.strategy = "eb"), control.compute = list(config = FALSE, mlik = TRUE),
            num.threads = "8:1", verbose = FALSE)
cat(resp, last, max_edge, covs, "fit time (min):", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 2), " mesh:", mesh$n, "\n")
hp <- fit$summary.hyperpar
out <- data.frame(name = c(rownames(fit$summary.fixed), rownames(hp), "mlik", "n"),
                  mean = c(fit$summary.fixed$mean, hp$mean, fit$mlik[1, 1], nrow(d)),
                  q025 = c(fit$summary.fixed$`0.025quant`, hp$`0.025quant`, NA, NA),
                  q975 = c(fit$summary.fixed$`0.975quant`, hp$`0.975quant`, NA, NA))
write.csv(out, paste0(tag, "_fixed.csv"), row.names = FALSE)
proj <- inla.spde.make.A(mesh, loc = loc)
write.csv(data.frame(cell = cl$cell, u = as.vector(proj %*% fit$summary.random$u$mean)), paste0(tag, "_u.csv"), row.names = FALSE)
if (!sev) write.csv(data.frame(year = fit$summary.random$year$ID + 2000, y = fit$summary.random$year$mean), paste0(tag, "_year.csv"), row.names = FALSE)
cat("DONE\n")
