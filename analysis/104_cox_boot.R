# 104 — bootstrap 中每次重复的 Cox 危险率（与 105_cox_fit.R 同一模型，协变量 clim，网格 60 km）
# 输入 out/wu/boot_years.csv（列 b, pos, year：第 b 次重复抽到的第 pos 个年份）
# 输出 out/wu/boot_cox_hazard.csv（列 b, cell, r_fire, r_other），可续跑
lib <- Sys.getenv("R_LIBS_USER"); .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({library(INLA); library(fmesher)})
d0 <- read.csv("out/wu/cox_pacific.csv")
cl <- read.csv("out/wu/inla_pacific_cells.csv")
by <- read.csv("out/wu/boot_years.csv")
out_f <- "out/wu/boot_cox_hazard.csv"
done <- if (file.exists(out_f)) unique(read.csv(out_f)$b) else integer(0)
loc <- as.matrix(cl[, c("x_km", "y_km")])
mesh <- fmesher::fm_mesh_2d_inla(loc = loc, max.edge = c(60, 180), cutoff = 15, offset = c(50, 300))
spde <- inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(50, 0.5), prior.sigma = c(1, 0.5))
proj <- inla.spde.make.A(mesh, loc = loc)
X <- d0[!duplicated(d0$cell), c("cell", "fwic", "smc")]
X <- X[order(X$cell), ]
cll <- function(x) 1 - exp(-exp(x))
fit1 <- function(d, resp) {
  sev <- grepl("^sev_", resp)
  if (sev) d <- d[is.finite(d[[resp]]), ]
  A_u <- inla.spde.make.A(mesh, loc = loc[d$cell, ])
  idx_u <- inla.spde.make.index("u", n.spde = spde$n.spde)
  eff <- data.frame(b0 = rep(1, nrow(d)), fwic = d$fwic, smc = d$smc)
  if (!sev) { eff$fwi <- d$fwi; eff$sm <- d$sm; eff$year <- d$pos }
  stk <- inla.stack(data = list(y = d[[resp]]), A = list(A_u, 1), effects = list(idx_u, eff))
  if (sev) {
    f <- y ~ -1 + b0 + fwic + smc + f(u, model = spde); fam <- "gamma"; cf <- list()
  } else {
    f <- y ~ -1 + b0 + fwic + smc + fwi + sm + f(year, model = "iid", hyper = list(prec = list(prior = "pc.prec", param = c(1, 0.01)))) + f(u, model = spde)
    fam <- "binomial"; cf <- list(link = "cloglog")
  }
  fit <- inla(f, family = fam, control.family = cf, data = inla.stack.data(stk), control.predictor = list(A = inla.stack.A(stk)),
              control.inla = list(int.strategy = "eb"), num.threads = "8:1", verbose = FALSE)
  fx <- fit$summary.fixed$mean; names(fx) <- rownames(fit$summary.fixed)
  lin <- fx["b0"] + fx["fwic"] * X$fwic + fx["smc"] * X$smc + as.vector(proj %*% fit$summary.random$u$mean)
  if (sev) return(exp(lin))
  ys <- fit$summary.random$year$mean
  rowMeans(sapply(ys, function(y) cll(lin + y)))
}
for (b in sort(unique(by$b))) {
  if (b %in% done) next
  t0 <- Sys.time()
  yy <- by[by$b == b, ]
  d <- do.call(rbind, lapply(seq_len(nrow(yy)), function(k) { x <- d0[d0$year == yy$year[k], ]; x$pos <- yy$pos[k]; x }))
  rf <- fit1(d, "ev_fire") * fit1(d, "sev_fire")
  ro <- fit1(d, "ev_other") * fit1(d, "sev_other")
  write.table(data.frame(b = b, cell = X$cell, r_fire = rf, r_other = ro), out_f, sep = ",", row.names = FALSE,
              col.names = !file.exists(out_f), append = file.exists(out_f))
  cat("b =", b, round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 1), "s\n")
}
cat("DONE\n")
