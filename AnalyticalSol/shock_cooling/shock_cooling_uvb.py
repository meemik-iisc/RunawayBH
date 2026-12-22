import numpy as np
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import os

output_dir = (
    os.path.dirname(os.path.abspath(__file__))
    if "__file__" in globals()
    else os.getcwd()
)

# Constants
kB = 1.38e-16      # erg/K
mp = 1.67e-24      # g
kpc = 3.086e21     # cm
Msun = 1.989e33    # g
mu = 0.6           # mean molecular weight (match the simulations)
s_yr = 3.154e7     # s
kms = 1e5

# Flags
fill_regions = True

# Parameters
v_bh = 1000 * 1e5                  # cm/s
R0 = 1 * kpc                       # cm, target head size
Mdot_max = 0.03 * Msun / s_yr      # g/s, disk budget: 2e6 Msun over 60 Myr
n_cgm = 1                          # cm^-3
rho_cgm = n_cgm * mp * mu
T_cgm = 1e6                        # K

# Outflow Parameters
v_wind = 1e2 * kms                 # cm/s

# Code Units
v_code = 1e3 * kms                 # cm/s
rho_code = 1.0 * mp                # g/cm^3
T_code = (mu * mp / kB) * (v_code ** 2)

# tCGM runs: n_CGM(t) = n0 exp(-t / t_d)
n0_tcgm = 1.0                      # cm^-3
t_d_tcgm = 10.0                    # Myr
t_end = 60.0                       # Myr
n_end = n0_tcgm * np.exp(-t_end / t_d_tcgm)   # n_CGM at t = 60 Myr (~2.5e-3)

# ============================================================================
# COOLING TABLE: Grackle HM2012 UVB at z = 0.96 (AthenaK cool_model = uvb_table)
# net rate (Lambda - Gamma)/n_H^2 as a function of (n_H, T/mu, Z)
# ============================================================================
from scipy.interpolate import RegularGridInterpolator

cool_file = os.path.expanduser(
    "~/Meemik/athenak_MR/cooling_tables/grackle_HM2012_z0.96.tab"
)
with open(cool_file) as f:
    hdr = [l for l in f if not l.startswith("#")][0].split()
nx, ny = int(hdr[0]), int(hdr[1])
x0, dx, y0, dy, X_H = map(float, hdr[2:7])
tab = np.loadtxt(cool_file, comments="#", skiprows=7).reshape(nx, ny, 6)
x_tab = x0 + dx * np.arange(nx)        # log10 n_H
y_tab = y0 + dy * np.arange(ny)        # log10 (T/mu)
_interp = [
    RegularGridInterpolator((x_tab, y_tab), tab[:, :, k]) for k in range(4)
]  # logL_prim, logG_prim, logL_metal, logG_metal

Z_cgm = 0.2    # Z/Zsun of the shocked CGM
Z_wind = 1.0   # Z/Zsun of the shocked wind


def lambda_net(n_H, T_mu, Z):
    """Net cooling rate (Lambda - Gamma)/n_H^2 [erg cm^3 s^-1]; inputs clamped to the table"""
    x = np.clip(np.log10(n_H), x_tab[0], x_tab[-1])
    y = np.clip(np.log10(T_mu), y_tab[0], y_tab[-1])
    pts = np.stack(np.broadcast_arrays(x, y), axis=-1)
    Lp, Gp, Lm, Gm = (10 ** f(pts) for f in _interp)
    return (Lp - Gp) + Z * (Lm - Gm)


def t_cool_post_shock(rho_ps, v_sh, Z):
    """t_cool = (3/2) n k T / (n_H^2 Lambda_net) behind a strong shock of speed v_sh.
    T/mu = 3 m_p v_sh^2 / (16 k), so (3/2) n k T = 9/32 rho_ps v_sh^2 (no mu needed).
    Returns inf where photoheating wins (net rate <= 0)."""
    n_H = X_H * rho_ps / mp
    T_mu = 3 * mp * v_sh ** 2 / (16 * kB)
    L = lambda_net(n_H, T_mu, Z)
    e_th = 9.0 / 32.0 * rho_ps * v_sh ** 2
    return np.where(L > 0, e_th / (n_H ** 2 * np.where(L > 0, L, 1.0)), np.inf)


# ============================================================================
# COOLING TIME CALCULATIONS
# ============================================================================


def t_cool_scgm(ncgm):
    rho_ps = 4 * mu * mp * ncgm                       # shocked CGM
    return t_cool_post_shock(rho_ps, v_bh, Z_cgm)


def t_cool_sw(ncgm, vw):
    rho_ps = 4 * mu * mp * ncgm * (v_bh / vw) ** 2    # shocked wind (ram balance)
    return t_cool_post_shock(rho_ps, vw, Z_wind)


def v_w_R0(ncgm, R0=R0, Mdot=Mdot_max):
    """Wind speed (cm/s) at which the standoff radius equals R0 for mass-loss rate Mdot"""
    return 4 * np.pi * mu * mp * ncgm * (v_bh ** 2) * (R0 ** 2) / Mdot


print("=" * 30, "Parameters", "=" * 40)
print(
    f"CGM Density             = {rho_cgm/mp:.2e} mp/cm^3 \t\t = {rho_cgm/rho_code:.2e} rho_code"
)
print(
    f"CGM Temp                = {T_cgm:.2e} K \t\t = {T_cgm/T_code:.2e} T_code"
)
print(
    f"Outflow Velocity        = {v_wind:.2e} cm/s \t\t = {v_wind/v_code:.2e} v_code"
)
print(f"n_CGM at t = {t_end:.0f} Myr (tCGM) = {n_end:.2e} cm^-3")

n_cgm = np.logspace(-4, 3, 100)
vw = np.array([1e2, 1e3, 1e4])      # km/s
vw_cgs = vw * kms

# ============================================================================
# PLOT 1
# ============================================================================

fig1, ax1 = plt.subplots(figsize=(8, 6))
ax1.plot(
    np.log10(n_cgm),
    np.log10(t_cool_scgm(n_cgm) / s_yr),
    linewidth=2,
    markersize=2,
    color="red",
    label="Shocked CGM",
)
ax1.plot(
    np.log10(n_cgm),
    np.log10(t_cool_sw(n_cgm, vw_cgs[0]) / s_yr),
    linewidth=2,
    linestyle="solid",
    markersize=2,
    color="blue",
    label="Shocked Wind (1e2 km/s)",
)
ax1.plot(
    np.log10(n_cgm),
    np.log10(t_cool_sw(n_cgm, vw_cgs[1]) / s_yr),
    linewidth=2,
    linestyle="dashed",
    markersize=2,
    color="blue",
    label="Shocked Wind (1e3 km/s)",
)
ax1.plot(
    np.log10(n_cgm),
    np.log10(t_cool_sw(n_cgm, vw_cgs[2]) / s_yr),
    linewidth=2,
    linestyle="dotted",
    markersize=2,
    color="blue",
    label="Shocked Wind (1e4 km/s)",
)
ax1.set_xlabel(r"$n_{CGM}$ ($\mathrm{cm^{-3}}$) [log]", fontsize=14)
ax1.set_ylabel(r"$t_{cool}$ (yr) [log]", fontsize=14)
ax1.tick_params(axis="both", which="major", labelsize=14)
ax1.minorticks_on()
ax1.grid(True, which="both", ls="-", alpha=0.3)
ax1.grid(which="major", alpha=0.7, linewidth=1.2)
ax1.grid(which="minor", alpha=0.5, linewidth=1.0)
ax1.legend(loc="upper right", fontsize=12)
save_filename1 = os.path.join(output_dir, "t_cool_vs_ncgm_uvb.png")
plt.savefig(save_filename1)
plt.close(fig1)

v_w = np.logspace(1, 4, 100)
v_w_cgs = v_w * kms
ncgm = [1e-3, 1, 1e3]

# ============================================================================
# PLOT 2
# ============================================================================
fig2, ax2 = plt.subplots(figsize=(8, 6))
ax2.plot(
    np.log10(v_w),
    np.log10(np.ones(len(v_w_cgs)) * t_cool_scgm(ncgm[0]) / s_yr),
    linewidth=2,
    linestyle="solid",
    markersize=2,
    color="red",
)
ax2.plot(
    np.log10(v_w),
    np.log10(t_cool_sw(ncgm[0], v_w_cgs) / s_yr),
    linewidth=2,
    linestyle="dashed",
    markersize=2,
    color="red",
)
ax2.plot(
    np.log10(v_w),
    np.log10(np.ones(len(v_w_cgs)) * t_cool_scgm(ncgm[1]) / s_yr),
    linewidth=2,
    linestyle="solid",
    markersize=2,
    color="blue",
)
ax2.plot(
    np.log10(v_w),
    np.log10(t_cool_sw(ncgm[1], v_w_cgs) / s_yr),
    linewidth=2,
    linestyle="dashed",
    markersize=2,
    color="blue",
)
ax2.plot(
    np.log10(v_w),
    np.log10(np.ones(len(v_w_cgs)) * t_cool_scgm(ncgm[2]) / s_yr),
    linewidth=2,
    linestyle="solid",
    markersize=2,
    color="green",
)
ax2.plot(
    np.log10(v_w),
    np.log10(t_cool_sw(ncgm[2], v_w_cgs) / s_yr),
    linewidth=2,
    linestyle="dashed",
    markersize=2,
    color="green",
)
ax2.set_xlabel(r"$v_{wind}$ (km/s) [log]", fontsize=14)
ax2.set_ylabel(r"$t_{cool}$ (yr) [log]", fontsize=14)
ax2.tick_params(axis="both", which="major", labelsize=14)
legend1 = ax2.legend(
    handles=[
        Line2D([0], [0], color="red", lw=2, label=r"$n_{CGM} = 10^{-3} cm^{-3}$"),
        Line2D([0], [0], color="blue", lw=2, label=r"$n_{CGM} = 1 cm^{-3}$"),
        Line2D([0], [0], color="green", lw=2, label=r"$n_{CGM} = 10^3 cm^{-3}$"),
    ],
    loc="upper left",
    fontsize=12,
    frameon=True,
    fancybox=True,
    shadow=True,
)

# Legend 2: Linestyles (Cases) - upper-right
legend2 = ax2.legend(
    handles=[
        Line2D([0], [0], color="k", lw=2, linestyle="solid", label="Shocked CGM"),
        Line2D([0], [0], color="k", lw=2, linestyle="dashed", label="Shocked Wind"),
    ],
    loc="upper right",
    fontsize=12,
    frameon=True,
    fancybox=True,
    shadow=True,
)
ax2.add_artist(legend1)
ax2.minorticks_on()
ax2.grid(True, which="both", ls="-", alpha=0.3)
ax2.grid(which="major", alpha=0.7, linewidth=1.2)
ax2.grid(which="minor", alpha=0.5, linewidth=1.0)
save_filename2 = os.path.join(output_dir, "t_cool_vs_vw_uvb.png")
plt.savefig(save_filename2)
plt.close(fig2)

# ============================================================
# Plot 3: cooling-time contours in (n_cgm, v_w) plane + runs
# ============================================================
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
        "xtick.minor.size": 3,
        "ytick.minor.size": 3,
        "axes.linewidth": 1.0,
    }
)

v_w_kms_2d = np.logspace(1, 4, 400)
n_cgm_2d = np.logspace(-4, 2, 400)
NCGM, VW = np.meshgrid(n_cgm_2d, v_w_kms_2d * kms)

TCOOL_SCGM = t_cool_scgm(NCGM) / s_yr
TCOOL_SW = t_cool_sw(NCGM, VW) / s_yr

time_Myr = np.array([1, 10, 60])
levels_yr = time_Myr * 1e6
fmt_time = {t * 1e6: rf"$\mathbf{{{t}\ Myr}}$" for t in time_Myr}

# Sequential blues: shortest cooling time = darkest band
band_colors = ["#9ecae1", "#c6dbef", "#eaf3fb"]   # t<1, 1-10, 10-60 Myr
both_colors = ["#7a68b3", "#a59cd0", "#d3cfea"]   # both phases cool: t<1, 1-10, 10-60 Myr
c_sw = "#0b2e59"
c_scgm = "#6b6b6b"
c_scgm_dir = "#3a3a3a"   # darker grey for the "CGM cools" arrow/label
c_ucgm = "#e8590c"
c_tcgm = "#111111"
c_R0 = "#8b1a1a"

TCOOL_BOTH = np.maximum(TCOOL_SW, TCOOL_SCGM)

# Simulation runs: tCGM tracks drawn from n0 (t = 0) to n_end = n0 exp(-t_end/t_d) (t = 60 Myr)
tcgm_runs_all = [
    (2e2, "solid", r"$\mathtt{tCGM}$-$\mathtt{v200}$"),
    (1e3, (0, (4, 1.5)), r"$\mathtt{tCGM}$-$\mathtt{v1000}$"),
    (3e3, (0, (1, 1.2)), r"$\mathtt{tCGM}$-$\mathtt{v3000}$"),
]
tcgm_runs_main = tcgm_runs_all[:1]   # tCGM-v200 only

# Mass budget: R0 >= R0_lim above each dotted line (v_w_R0 scales as R0^2)
R0_specs = [
    # (R0 in kpc, hatch, label x-position, label offset off the line in dex of v_w)
    (1.0, "///", 3.5e-4, r"$\mathbf{1\ kpc}$", 0.0),
    (0.1, "\\\\", 7.5e-3, r"$\mathbf{0.1\ kpc}$", 0.0),
]


def plot_tcool_plane(
    fname, show_wind=True, show_cgm=True, show_R0=True, tcgm_runs=None, show_ucgm=False
):
    """(n_CGM, v_w) cooling-time plane; layers switched on progressively.

    tcgm_runs: list of (v_w, linestyle, label) tCGM tracks to draw (None = no runs).
    """
    fig3, ax3 = plt.subplots(figsize=(7.5, 5.5))
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlim(1e-4, 1e2)
    ax3.set_ylim(1e1, 1e4)

    # Region where the shocked wind cools within t (below each SW line)
    if fill_regions and show_wind:
        ax3.contourf(
            n_cgm_2d, v_w_kms_2d, TCOOL_SW,
            levels=[0, *levels_yr], colors=band_colors, zorder=0,
        )
        if show_cgm:
            # Both shocked wind and shocked CGM cool within t: t_cool,max <= t
            ax3.contourf(
                n_cgm_2d, v_w_kms_2d, TCOOL_BOTH,
                levels=[0, *levels_yr], colors=both_colors, zorder=1,
            )

    if show_wind:
        ax3.contour(
            n_cgm_2d, v_w_kms_2d, TCOOL_SW,
            levels=levels_yr, colors=c_sw, linewidths=1.6, linestyles="solid", zorder=2,
        )
    if show_cgm:
        ax3.contour(
            n_cgm_2d, v_w_kms_2d, TCOOL_SCGM,
            levels=levels_yr, colors=c_scgm, linewidths=1.4,
            linestyles=[(0, (5, 3))], zorder=2,
        )

    # Time labels placed directly on the curves (horizontal, white backing)
    lab_kw = dict(
        fontsize=15,
        ha="center",
        va="center",
        zorder=7,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.95),
    )
    n_lab_sw = 4.2e1
    for t in time_Myr if show_wind else []:
        v_line = np.interp(
            np.log10(t * 1e6),
            np.log10(t_cool_sw(n_lab_sw, v_w_kms_2d * kms) / s_yr),
            v_w_kms_2d,
        )
        ax3.text(n_lab_sw, v_line, fmt_time[t * 1e6], color=c_sw, **lab_kw)
    if show_cgm:
        for t in time_Myr:
            n_line = np.interp(
                np.log10(t * 1e6),
                np.log10(t_cool_scgm(n_cgm_2d) / s_yr)[::-1],
                n_cgm_2d[::-1],
            )
            ax3.text(n_line, 6.5e3, fmt_time[t * 1e6], color=c_scgm_dir, **lab_kw)

    if show_R0:
        for R0_kpc, hatch, n_lab, lab, dlogv in R0_specs:
            vR0 = lambda n: v_w_R0(n, R0=R0_kpc * kpc) / kms
            v_R0_kms = vR0(n_cgm_2d)
            ax3.fill_between(
                n_cgm_2d, v_R0_kms, 1e4,
                where=v_R0_kms < 1e4,
                facecolor="none", hatch=hatch, edgecolor=c_R0,
                linewidth=0, alpha=0.45, zorder=3,
            )
            ax3.plot(n_cgm_2d, v_R0_kms, color=c_R0, lw=2, ls=":", zorder=4)
            p1 = ax3.transData.transform((n_lab, vR0(n_lab)))
            p2 = ax3.transData.transform((2 * n_lab, vR0(2 * n_lab)))
            ang = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
            ax3.text(
                n_lab,
                vR0(n_lab) * 10**dlogv,
                lab,
                color=c_R0,
                fontsize=15,
                rotation=ang,
                rotation_mode="anchor",
                ha="center",
                va="center",
                zorder=8,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.95),
            )
        R0_label_ang = ang   # tilt of the R0 line labels, reused for "higher R0"

    # Direction in which each phase cools (t_cool < t)
    dir_kw = dict(fontsize=16, fontweight="bold", ha="center", va="center", zorder=7)
    arr_kw = dict(arrowstyle="-|>", lw=1.6, mutation_scale=16)
    if show_wind:
        ax3.annotate(
            "",
            xy=(3.0e-4, 4.0e1),
            xytext=(3.0e-4, 1.1e2),
            arrowprops=dict(color=c_sw, **arr_kw),
            zorder=7,
        )
        # "wind cools" sits over the three shocked-wind lines (v_w ~ 100-300 km/s)
        ax3.text(
            3.0e-4, 1.75e2, "wind\ncools", color=c_sw, linespacing=0.9,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
            **dir_kw,
        )
    if show_cgm:
        # "CGM cools" on the purple region: n_CGM ~ 0.5-10, v_w ~ 500-1000 km/s
        ax3.text(
            1.3e0, 4.5e2, "CGM cools", color=c_scgm_dir,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
            **{**dir_kw, "ha": "right"},
        )
        ax3.annotate(
            "",
            xy=(1.0e1, 4.5e2),
            xytext=(1.6e0, 4.5e2),
            arrowprops=dict(color=c_scgm_dir, **arr_kw),
            zorder=7,
        )

    for vw_run, ls_run, _ in tcgm_runs or []:
        ax3.plot(
            [n0_tcgm, n_end], [vw_run, vw_run],
            color=c_tcgm, lw=2.2, ls=ls_run, zorder=4, solid_capstyle="butt",
        )
        ax3.annotate(
            "",
            xy=(10 ** -1.75, vw_run),
            xytext=(10 ** -1.25, vw_run),
            arrowprops=dict(arrowstyle="-|>", color=c_tcgm, lw=1.6, mutation_scale=22),
            zorder=5,
        )
        ax3.plot(
            n0_tcgm, vw_run,
            marker="o", ms=7, mfc="white", mec=c_tcgm, mew=1.8, ls="None", zorder=5,
        )

    if show_ucgm:
        ax3.plot(
            1e-3, 2e2,
            marker="s", ms=9, mfc=c_ucgm, mec="white", mew=1.5, ls="None", zorder=6,
        )

    ax3.set_xlabel(r"$\mathbf{n_{CGM}\ (cm^{-3})}$", fontsize=18)
    ax3.set_ylabel(r"$\mathbf{v_w\ (km\,s^{-1})}$", fontsize=18)
    ax3.tick_params(axis="both", which="major", labelsize=15, pad=7)
    # Bold log tick labels (mathtext ignores fontweight, so use \mathbf)
    bold_log_fmt = FuncFormatter(
        lambda x, _: rf"$\mathbf{{10^{{{int(round(np.log10(x)))}}}}}$"
    )
    ax3.xaxis.set_major_formatter(bold_log_fmt)
    ax3.yaxis.set_major_formatter(bold_log_fmt)

    handles = []
    if show_wind:
        handles.append(Line2D([0], [0], color=c_sw, lw=1.6, label="Shocked wind"))
    if show_cgm:
        handles.append(
            Line2D([0], [0], color=c_scgm, lw=1.4, ls=(0, (5, 3)), label="Shocked CGM")
        )
    if show_ucgm:
        handles.append(
            Line2D(
                [0], [0], marker="s", ls="None", ms=8, mfc=c_ucgm, mec="white",
                label=r"$\mathtt{uCGM}$-$\mathtt{v200}$",
            )
        )
    handles += [
        Line2D([0], [0], color=c_tcgm, lw=2.2, ls=ls_run, label=lab)
        for _, ls_run, lab in tcgm_runs or []
    ]
    if show_cgm:
        handles.append(
            Patch(facecolor=both_colors[1], edgecolor="none", label="Wind + CGM cool")
        )
    if show_R0:
        handles.append(
            Patch(
                facecolor="white", edgecolor=c_R0, hatch="///", lw=0,
                label=r"$\mathrm{R_0 \geq}$ line value",
            )
        )
    ax3.legend(
        handles=handles,
        loc="lower right",
        fontsize=13.5,
        handlelength=2.2,
        handletextpad=0.6,
        labelspacing=0.15,
        borderpad=0.35,
        borderaxespad=0.3,
        frameon=True,
        framealpha=0.95,
        edgecolor="0.7",
        fancybox=False,
    )

    plt.tight_layout()

    if show_R0:
        # Arrow along a 45-deg hatch line through the axes' top-left corner
        # (the 10^4 tick label), computed in display space after layout
        p_corner = ax3.transAxes.transform((0.0, 1.0))
        u = np.array([-1.0, 1.0]) / np.sqrt(2.0)   # up-left, parallel to the hatches
        pt = fig3.dpi / 72.0
        inv = ax3.transData.inverted().transform

        # Where this 45-deg line crosses the R0 = 1 kpc line (distance from corner, pt)
        t_pts = np.linspace(1.0, 250.0, 2000)
        n_t, v_t = inv(p_corner[None, :] - (t_pts * pt)[:, None] * u[None, :]).T
        dlog = np.log10(v_t) - np.log10(v_w_R0(n_t, R0=1.0 * kpc) / kms)
        t_1kpc = t_pts[np.argmax(dlog < 0)]   # first point below the 1 kpc line

        # Arrow stays below the 1 kpc line (head a few points short of it)
        p_head = p_corner - (t_1kpc + 6) * pt * u
        p_mid = 0.5 * (p_head + p_corner - 146 * pt * u)   # label anchor point
        p_tail = p_corner - 124 * pt * u   # arrow starts at the label
        ax3.annotate(
            "",
            xy=inv(p_head),
            xytext=inv(p_tail),
            arrowprops=dict(arrowstyle="-|>", color=c_R0, lw=2.0, mutation_scale=20),
            zorder=8,
        )
        # "higher R0" just below the arrow, centred on its midpoint,
        # tilted like the R0 line labels
        n_perp = np.array([1.0, -1.0]) / np.sqrt(2.0)   # perpendicular, pointing down-right
        p_lab = p_mid + 16 * pt * n_perp
        ax3.text(
            *inv(p_lab), r"$\mathbf{higher\ R_0}$",
            color=c_R0, fontsize=15, rotation=R0_label_ang, rotation_mode="anchor",
            ha="center", va="center", zorder=9,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.95),
        )

    plt.savefig(
        os.path.join(output_dir, fname),
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.03,
    )
    plt.close(fig3)


# Progressive build-up (e.g. for talks)
plot_tcool_plane(
    "tcool_stage1_R0_uvb.png", show_wind=False, show_cgm=False, show_R0=True,
)
plot_tcool_plane(
    "tcool_stage2_wind_ucgm_uvb.png", show_wind=True, show_cgm=False, show_R0=True,
    show_ucgm=True,
)
plot_tcool_plane(
    "tcool_stage3_main_runs_uvb.png", tcgm_runs=tcgm_runs_main, show_ucgm=True,
)

# Full figure with all runs
plot_tcool_plane(
    "tcool_sw_scgm_runs_uvb.png",
    tcgm_runs=tcgm_runs_all, show_ucgm=True,
)
