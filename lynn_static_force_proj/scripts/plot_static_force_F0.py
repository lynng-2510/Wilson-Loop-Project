#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
df = pd.read_csv(RESULTS / "F0_vs_FE_compare_RT_R2-4_T1-7_n1-100.csv")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
colors = {2: "#1f77b4", 3: "#ff7f0e", 4: "#2ca02c"}
markers = {2: "o", 3: "s", 4: "^"}

# Left panel: F0(R, T) vs T across all T = 1..7
ax0 = axes[0]
for r in [2, 3, 4]:
    g = df[df["R"] == r]
    ax0.errorbar(
        g["T"], g["F0_diff"], yerr=g["err_F0_jackknife"],
        fmt=markers[r] + "-", color=colors[r], capsize=3, label=f"$R = {r}$"
    )
ax0.axvspan(1.8, 4.2, color="gray", alpha=0.12, label="Plateau window")
ax0.set_title(r"Finite-Difference Force $F_0(R, T)$")
ax0.set_xlabel(r"$T / a$")
ax0.set_ylabel(r"$a^2 F_0(R, T)$")
ax0.grid(True, alpha=0.3)
ax0.legend()

# Right panel: FE(R, T) vs T across all T = 1..7
ax1 = axes[1]
for r in [2, 3, 4]:
    g = df[df["R"] == r]
    ax1.errorbar(
        g["T"], g["FE_Re_ratio"], yerr=g["err_FE_jackknife"],
        fmt=markers[r] + "-", color=colors[r], capsize=3, label=f"$R = {r}$"
    )
ax1.axvspan(1.8, 4.2, color="gray", alpha=0.12, label="Plateau window")
ax1.set_title(r"Unrenormalised Chromoelectric Force $F_E(R, T)$")
ax1.set_xlabel(r"$T / a$")
ax1.set_ylabel(r"$a^2 F_E(R, T)$")
ax1.grid(True, alpha=0.3)
ax1.legend()

plt.tight_layout()
plt.savefig(RESULTS / "F0_vs_FE_plateaus.pdf")