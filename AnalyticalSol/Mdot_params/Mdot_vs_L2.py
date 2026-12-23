import numpy as np
import os
import math
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.interpolate import interp1d
from scipy.integrate import cumulative_trapezoid

script_dir = os.path.dirname(os.path.abspath(__file__))

# ── Global style ─────────────────────────────────────────────────────────────
font_size   = 18          # axis labels
tick_size   = 16          # tick labels
title_size  = font_size + 6
suptitle_size = font_size + 10

mpl.rcParams.update({
    "font.family":        "sans-serif",
    "axes.titlesize":     title_size,
    "axes.titleweight":   "bold",
    "axes.labelsize":     font_size,
    "axes.labelweight":   "bold",
    "xtick.labelsize":    tick_size,
    "ytick.labelsize":    tick_size,
    "xtick.major.width":  1.5,
    "ytick.major.width":  1.5,
    "xtick.minor.width":  1.0,
    "ytick.minor.width":  1.0,
    "xtick.major.size":   6,
    "ytick.major.size":   6,
    "xtick.minor.size":   3,
    "ytick.minor.size":   3,
    "xtick.direction":    "in",
    "ytick.direction":    "in",
    "axes.linewidth":     1.5,
    "lines.linewidth":    2.5,
    "grid.alpha":         0.25,
    "grid.linewidth":     0.8,
    "legend.fontsize":    tick_size - 2,
})

def bold_ticks(ax):
    """Make all tick labels bold."""
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")

# ── Physics / model functions ────────────────────────────────────────────────
# Disk + hydrostatic-halo design (constraints):
#   1. R0 = R0_kpc at all L         -> Mdot derived from R0 (Mdot ∝ n / v_w)
#   2. M_tot(60) < 1e7 Msun          -> M_tot ≈ 4π μ m_p R0² v_bh ∫ n/v_w dL
#   3. t_cool(shocked CGM)  < 1 Myr for L < L_tr  -> dense disk, n_disk ≳ 0.85 cm^-3 (strong shock)
#   4. t_cool(shocked wind) < 1 Myr for L > L_tr  -> slow wind in the halo
# L < L_tr : BH moves through the warm disk midplane (n_disk, v_hi)
# L > L_tr : hot hydrostatic halo, beta-model
#            n_halo(L) = n_h0 [1 + (L/r_c)^2]^(-3 beta/2)
#            v_w(L)    = v_lo [n_halo(L)/n_halo(L_tr)]^a_vw
#            (a_vw = 1/4 keeps t_cool,sw ∝ v_w^4/n roughly constant)
# The two regions are joined by a tanh step of width dL at L_tr.
# Each model is a dict of parameters; the functions take (L, model).

MODELS = {
    "Disk+halo": dict(n_disk=10.0, v_hi=5000.0,
                      n_h0=3e-2, r_c=3.0, beta=0.5,
                      v_lo=250.0, a_vw=0.25,
                      L_tr=10.0, dL=0.3, R0_kpc=0.1, ls="-",
                      label=r"Disk + $\beta$-halo ($R_0$=0.1 kpc)"),
}

def _step(L, m):
    """0 before L_tr, 1 after (tanh of width dL)."""
    return 0.5 * (1.0 + np.tanh((L - m["L_tr"]) / m["dL"]))

def n_halo(L, m):
    """Hydrostatic beta-model halo density [cm^-3]."""
    return m["n_h0"] * (1.0 + (L / m["r_c"])**2)**(-1.5 * m["beta"])

def n_cgm(L, m):
    w = _step(L, m)
    return (1 - w) * m["n_disk"] + w * n_halo(L, m)

def v_bh(L, m=None):
    return vbh * np.ones_like(L)

def v_w(L, m):
    w = _step(L, m)
    v_halo = m["v_lo"] * (n_halo(L, m) / n_halo(m["L_tr"], m))**m["a_vw"]
    return ((1 - w) * m["v_hi"] + w * v_halo) * kms

def M_dot(L, m):
    """Mdot [Msun/yr] that keeps R0(L) = R0_kpc."""
    R0 = m["R0_kpc"] * kpc
    Mdot_cgs = (4 * np.pi * n_cgm(L, m) * mu * mp * v_bh(L)**2 * R0**2
                / v_w(L, m))
    return Mdot_cgs * s_yr / Msun

def R_0(L, m):
    Mdot_cgs = M_dot(L, m) * Msun / s_yr
    return np.sqrt(Mdot_cgs * v_w(L, m)
                   / (4 * np.pi * n_cgm(L, m) * mu * mp * v_bh(L)**2))

def wake_width(L, m):
    """Full wake width at 90 deg: 2*sqrt(3)*R0 (Wilkin 1996)."""
    return 2 * np.sqrt(3) * R_0(L, m)

def M_total(L, m):
    # L [kpc] = t [Myr] for v_bh = 1000 km/s (1 code time = 0.978 Myr)
    return cumulative_trapezoid(M_dot(L, m), L * 1e6, initial=0.0)

def tcool_scgm(L, m):
    T_scgm = (3 * mu * mp * v_bh(L)**2) / (16 * kB)
    return (9 * mu * mp * v_bh(L)**2) / (128 * n_cgm(L, m) * cool_lambda(T_scgm))

def tcool_sw(L, m):
    vw = v_w(L, m)
    T_sw = (3 * mu * mp * vw**2) / (16 * kB)
    return (9 * mu * mp * vw**4) / (128 * n_cgm(L, m) * v_bh(L)**2 * cool_lambda(T_sw))

# ── Cooling table ─────────────────────────────────────────────────────────────
cool_dir = os.path.join(script_dir, "cooltable.dat")
data = np.loadtxt(cool_dir)
T_tab, Lambda_tab = data[:, 0], data[:, 1]
Lambda_interp = interp1d(T_tab, Lambda_tab, kind='linear',
                         bounds_error=False, fill_value='extrapolate')

def cool_lambda(T):
    return Lambda_interp(np.clip(T, T_tab.min() * 0.95, T_tab.max() * 1.05))

# ── Constants ─────────────────────────────────────────────────────────────────
G, kB, mp   = 6.67e-8, 1.38e-16, 1.67e-24
kpc, pc     = 3.086e21, 3.086e18
Msun        = 1.989e33
s_yr, s_Myr = 3.154e7, 3.154e13
gamma, gm1  = 5.0 / 3.0, 2.0 / 3.0
kms         = 1e5

# ── Parameters ────────────────────────────────────────────────────────────────
mu  = 0.6               # match the simulation (design doc §5)
vbh = 1000 * kms

t = L_kpc = np.linspace(0, 60, 1000)

# ── Panel definitions ─────────────────────────────────────────────────────────
panels = {
    "ncgm":      {"yfunc": lambda L, m: n_cgm(L, m),               "ylabel": r"$n_{\rm cgm}\ [\mathrm{cm^{-3}}]$",                "title": "CGM Density",               "color": "mediumpurple"},
    "vw":        {"yfunc": lambda L, m: v_w(L, m) / kms,           "ylabel": r"$v_{\rm w}\ [\mathrm{km\ s^{-1}}]$",               "title": "Wind Velocity",             "color": "seagreen"},
    "R0":        {"yfunc": lambda L, m: R_0(L, m) / kpc,           "ylabel": r"$R_0\ [\mathrm{kpc}]$",                            "title": "Standoff Radius",           "color": "saddlebrown"},
    "width":     {"yfunc": lambda L, m: wake_width(L, m) / kpc,    "ylabel": r"$2\sqrt{3}\,R_0\ [\mathrm{kpc}]$",                 "title": "Wake Width",                "color": "darkorange"},
    "Mdot":      {"yfunc": lambda L, m: M_dot(L, m),               "ylabel": r"$\dot{M}_{\rm w}\ [\mathrm{M_\odot\ yr^{-1}}]$",    "title": "Mass Outflow Rate",         "color": "crimson"},
    "Mtotal":    {"yfunc": lambda L, m: M_total(L, m),             "ylabel": r"$M_{\rm out}\ [\mathrm{M_\odot}]$",                "title": "Total Outflow Mass",        "color": "steelblue"},
    "tcool_scgm":{"yfunc": lambda L, m: tcool_scgm(L, m) / s_Myr,  "ylabel": r"$t_{\rm cool}\ [\mathrm{Myr}]$",                   "title": "Shocked CGM Cooling Time",  "color": "deeppink"},
    "tcool_sw":  {"yfunc": lambda L, m: tcool_sw(L, m) / s_Myr,    "ylabel": r"$t_{\rm cool}\ [\mathrm{Myr}]$",                   "title": "Shocked Wind Cooling Time", "color": "dodgerblue"},
}

# ── Reference curves: identical to OG_panels in Mdot_vs_L.py ─────────────────
# (uses mu = 1, vw = 100 km/s, n = 10 e^{-L/10} for the cooling times, as there)
def _tcool_scgm_ref(L):
    mu_r, n_r = 1.0, 10.0 * np.exp(-L / 10)
    T = (3 * mu_r * mp * v_bh(L)**2) / (16 * kB)
    return (9 * mu_r * mp * v_bh(L)**2) / (128 * n_r * cool_lambda(T))

def _tcool_sw_ref(L):
    mu_r, n_r = 1.0, 10.0 * np.exp(-L / 10)
    vw_r = 100 * kms * np.ones_like(L)
    T = (3 * mu_r * mp * vw_r**2) / (16 * kB)
    return (9 * mu_r * mp * vw_r**4) / (128 * n_r * v_bh(L)**2 * cool_lambda(T))

REF_panels = {
    "ncgm":       lambda L: 1 * np.exp(-L / 10),
    "vw":         lambda L: 100 * np.ones_like(L),
    "R0":         lambda L: 1 * np.ones_like(L),
    "width":      lambda L: 2 * np.sqrt(3) * np.ones_like(L),
    "Mdot":       lambda L: 1 * np.ones_like(L),
    "Mtotal":     lambda L: 1e6 * L,
    "tcool_scgm": lambda L: _tcool_scgm_ref(L) / s_Myr,
    "tcool_sw":   lambda L: _tcool_sw_ref(L) / s_Myr,
}

plot_order = ["ncgm", "Mdot", "vw", "width", "R0", "Mtotal", "tcool_scgm", "tcool_sw"]
n_panels   = len(plot_order)
n_rows, n_cols = 2, math.ceil(n_panels / 2)

fig, ax = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 6 * n_rows),
                       constrained_layout=True)
ax = np.atleast_2d(ax)

for idx, key in enumerate(plot_order):
    row, col = divmod(idx, n_cols)
    panel    = panels[key]
    ax_rc    = ax[row, col]

    for name, m in MODELS.items():
        ax_rc.plot(t, panel["yfunc"](t, m), color=panel["color"],
                   lw=2.5, ls=m["ls"], label=m["label"])
    ax_rc.plot(t, REF_panels[key](t), color=panel["color"],
               lw=2.5, ls="--", label="Reference")

    if key == "width":
        ax_rc.axhline(1.0, color="k", lw=1.2, ls="-.", label="1 kpc target")
        ax_rc.legend(framealpha=0.85)
    if key in ("tcool_scgm", "tcool_sw"):
        ax_rc.axhline(1.0, color="k", lw=1.2, ls="-.", label="1 Myr")
        ax_rc.axvline(MODELS["Disk+halo"]["L_tr"], color="gray", lw=1.0, ls=":")
        ax_rc.legend(framealpha=0.85)
    if key == "Mtotal":
        ax_rc.axhline(1e7, color="k", lw=1.2, ls="-.", label=r"$10^7\,M_\odot$ limit")
        ax_rc.legend(framealpha=0.85)

    ax_rc.set_yscale("log")
    ax_rc.set_xlabel("Length (kpc)")
    ax_rc.set_ylabel(panel["ylabel"])
    ax_rc.set_title(panel["title"])
    ax_rc.grid(True, which="both")
    ax_rc.xaxis.set_minor_locator(mpl.ticker.AutoMinorLocator())
    bold_ticks(ax_rc)

    if idx == 0:
        ax_rc.legend(framealpha=0.85)

for idx in range(n_panels, n_rows * n_cols):
    ax[divmod(idx, n_cols)].axis("off")

fig.suptitle("Mass Injection vs Length", fontsize=suptitle_size, fontweight="bold", y=1.05)

out_path = os.path.join(script_dir, "Mass_inj_vs_length2.png")
fig.savefig(out_path, dpi=200, bbox_inches="tight")
print(f"Figure saved to {out_path}")

# ── Summary table (cf. design doc §5) ─────────────────────────────────────────
L_tab = np.array([0, 5, 9, 11, 20, 30, 40, 50, 60], dtype=float)
for name, m in MODELS.items():
    print(f"\n{name}:  M_tot(60) = {M_total(L_kpc, m)[-1]:.2e} Msun")
    print(f"{'L':>4} {'n_cgm':>9} {'v_w':>7} {'Mdot':>9} {'R0[pc]':>8} {'tc_scgm[Myr]':>13} {'tc_sw[Myr]':>11}")
    for L in L_tab:
        Lv = np.array([L])
        print(f"{L:4.0f} {n_cgm(Lv, m)[0]:9.2e} {v_w(Lv, m)[0]/kms:7.0f} "
              f"{M_dot(Lv, m)[0]:9.3f} {R_0(Lv, m)[0]/pc:8.1f} "
              f"{tcool_scgm(Lv, m)[0]/s_Myr:13.3f} {tcool_sw(Lv, m)[0]/s_Myr:11.3g}")
