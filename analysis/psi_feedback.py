"""Ψ(T) 与 Δ(t, T) 的碳—气候反馈版本，与基础论文默认气候模型（cipo AR6(feedback=True)）同口径。

脚本 28 的 Ψ 等于 cipo AR6(feedback=False)（脚本 98 第三级检验：差 < 5e-6）。这里保留脚本 28 的单位（RE = 1），
乘以 cipo 给出的反馈修正因子 Ψ_fb(T)/Ψ_nofb(T)（闭式，按 0.05 年网格插值）：
    Ψ*(T) = Ψ_28(T) · [Ψ_cipo,fb(T) / Ψ_cipo,nofb(T)]
用法：import psi_feedback; psi_feedback.patch(m66) —— 替换模块里的 Psi 与 delta_cool（Δ = Ψ((T_H − t)₊)）
"""
import sys
import numpy as np

sys.path.insert(0, "../base_repo")
_GRID = np.arange(0.0, 400.0 + 1e-9, 0.05)
_RATIO = None


_CACHE = "out/wu/psi_feedback_ratio.npy"


def _ratio():
    global _RATIO
    if _RATIO is None:
        import os
        if os.path.exists(_CACHE):
            _RATIO = np.load(_CACHE)
        else:
            from cipo_min.climate import AR6
            from cipo_min.profiles import PermanentRemoval
            pr = PermanentRemoval()
            a = np.array([float(pr.cooling(AR6(feedback=True), float(t))) for t in _GRID[1:]])
            b = np.array([float(pr.cooling(AR6(feedback=False), float(t))) for t in _GRID[1:]])
            _RATIO = np.r_[a[0] / b[0], a / b]
            np.save(_CACHE, _RATIO)
    return _RATIO


def patch(mod):
    base = mod.Psi
    r = _ratio()

    def Psi(T):
        T = np.asarray(T, float)
        return base(T) * np.interp(T, _GRID, r)

    def delta_cool(t, T_H):
        return Psi(np.maximum(np.asarray(T_H, float) - np.asarray(t, float), 0.0))

    mod.Psi, mod.delta_cool = Psi, delta_cool
    mod.PSI_FEEDBACK = True
    return mod
