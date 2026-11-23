# 91 — INLA 联合估计（方案 §4.2）：probit(P(E_it)) = β0 + β1 FWI + β2 SM + y_t + u_i + v_it
#   u_i  SPDE Matérn（ν = 1，α = 2），持续的空间危险率差异
#   v_it SPDE Matérn，每年独立重复（replicate = year），年度潜在场
#   y_t  年份 iid
# 输入 out/wu/inla_pacific.csv、out/wu/inla_pacific_cells.csv；输出 out/wu/inla_pacific_fit.csv、log
lib <- Sys.getenv("R_LIBS_USER"); .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({library(INLA); library(fmesher)})
args <- commandArgs(trailingOnly = TRUE)
max_edge <- if (length(args) >= 1) as.numeric(args[1]) else 60     # km，网格内部边长
link <- if (length(args) >= 2) args[2] else "probit"                 # probit（与 copula 比较）或 cloglog（分组时间的 Cox 模型）
sfx <- if (link == "probit") "" else paste0("_", link)
d <- read.csv("out/wu/inla_pacific.csv")
cl <- read.csv("out/wu/inla_pacific_cells.csv")
loc <- as.matrix(cl[, c("x_km", "y_km")])
mesh <- fmesher::fm_mesh_2d_inla(loc = loc, max.edge = c(max_edge, 3 * max_edge), cutoff = max_edge / 4, offset = c(50, 300))
cat("mesh nodes:", mesh$n, "\n")
spde <- inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(50, 0.5), prior.sigma = c(1, 0.5))
yr <- d$year - min(d$year) + 1
nyr <- max(yr)
idx_u <- inla.spde.make.index("u", n.spde = spde$n.spde)
idx_v <- inla.spde.make.index("v", n.spde = spde$n.spde, n.repl = nyr)
A_u <- inla.spde.make.A(mesh, loc = loc[d$cell, ])
A_v <- inla.spde.make.A(mesh, loc = loc[d$cell, ], repl = yr, n.repl = nyr)
stk <- inla.stack(data = list(event = d$event),
                  A = list(A_u, A_v, 1),
                  effects = list(idx_u, idx_v, data.frame(b0 = 1, fwi = d$fwi, sm = d$sm, year = yr)),
                  tag = "est")
f <- event ~ -1 + b0 + fwi + sm + f(year, model = "iid", hyper = list(prec = list(prior = "pc.prec", param = c(1, 0.01)))) +
  f(u, model = spde) + f(v, model = spde, replicate = v.repl)
t0 <- Sys.time()
fit <- inla(f, family = "binomial", control.family = list(link = link),
            data = inla.stack.data(stk), control.predictor = list(A = inla.stack.A(stk)),
            control.inla = list(int.strategy = "eb"), control.compute = list(config = FALSE),
            num.threads = "8:1", verbose = FALSE)
cat("fit time (min):", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n")
print(summary(fit)$fixed)
hp <- fit$summary.hyperpar
print(hp)
out <- data.frame(name = c(rownames(fit$summary.fixed), rownames(hp)),
                  mean = c(fit$summary.fixed$mean, hp$mean),
                  q025 = c(fit$summary.fixed$`0.025quant`, hp$`0.025quant`),
                  q975 = c(fit$summary.fixed$`0.975quant`, hp$`0.975quant`))
out <- rbind(out, data.frame(name = "mesh_nodes", mean = mesh$n, q025 = NA, q975 = NA))
write.csv(out, paste0("out/wu/inla_pacific_fit", sfx, ".csv"), row.names = FALSE)
u_mean <- fit$summary.random$u$mean
proj <- inla.spde.make.A(mesh, loc = loc)
write.csv(data.frame(cell = cl$cell, u = as.vector(proj %*% u_mean)), paste0("out/wu/inla_pacific_u", sfx, ".csv"), row.names = FALSE)
cat("DONE\n")
