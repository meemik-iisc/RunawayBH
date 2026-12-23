"""Grackle Cloudy HM2012 UVB cooling/heating at z = 0.96, as used by athenak_MR
(cool_model = uvb_table).

Usage (from anywhere, once this directory is on the Python path):
    from uvb_cooling import uvb_rates, cool_time_uvb
    net, lam, gam, mu = uvb_rates(nH, T, Z=0.2)    # per n_H^2 [erg cm^3/s]
    tc = cool_time_uvb(nH, T, Z=0.2)               # [s]

nH = hydrogen number density [cm^-3], T [K], Z in solar units.
Net loss rate per volume = nH**2 * net (negative below T_eq: net heating).
Inputs outside the table (log nH in [-10, 4], log T in [1.35, 9]) are clamped.

Table: uvb_cooltable.dat (columns n_H T L_prim G_prim L_metal G_metal mu), resampled from
athenak_MR feature/metallicity:cooling_tables/grackle_HM2012_z0.96.tab. Set the
UVB_COOLTABLE environment variable to use a table elsewhere.
"""
import os

import numpy as np
from scipy.interpolate import RegularGridInterpolator

kB  = 1.380649e-16       # erg/K
amu = 1.660538921e-24    # g
mH  = 1.6735575e-24      # g
X_H = 0.76               # hydrogen mass fraction used by the table

TABLE = os.environ.get(
    "UVB_COOLTABLE", "/data/data_meemik/RunawayBH/AnalyticalSol/uvb_cooltable.dat")

_d   = np.loadtxt(TABLE)
_lnH = np.log10(np.unique(_d[:, 0]))
_lT  = np.log10(np.unique(_d[:, 1]))
_sh  = (len(_lnH), len(_lT))


def _mk(col, log=True):
    v = _d[:, col].reshape(_sh)
    if log:
        v = np.log10(np.maximum(v, 1e-300))
    return RegularGridInterpolator((_lnH, _lT), v, bounds_error=False, fill_value=None)


_Lp, _Gp, _Lm, _Gm = (_mk(k) for k in (2, 3, 4, 5))
_mu = _mk(6, log=False)


def uvb_rates(nH, T, Z=0.2):
    """Return (Lambda_net, Lambda, Gamma, mu).

    Rates are per n_H^2 [erg cm^3/s]; Lambda_net = Lambda - Gamma.
    nH, T may be scalars or broadcastable arrays.
    """
    x, y = np.broadcast_arrays(np.clip(np.log10(nH), _lnH[0], _lnH[-1]),
                               np.clip(np.log10(T), _lT[0], _lT[-1]))
    shape = x.shape
    p = np.stack([x.ravel(), y.ravel()], axis=-1)

    def ev(f):
        return f(p).reshape(shape)[()]    # [()] turns 0-d arrays into plain floats

    lam = 10**ev(_Lp) + Z*10**ev(_Lm)
    gam = 10**ev(_Gp) + Z*10**ev(_Gm)
    return lam - gam, lam, gam, ev(_mu)


def cool_time_uvb(nH, T, Z=0.2, gamma=5.0/3.0):
    """t_cool = e / |n_H^2 (Lambda - Gamma)|  [s], with e = n kB T/(gamma-1),
    n = n_H mH/(X_H mu amu)."""
    net, _, _, mu = uvb_rates(nH, T, Z)
    n = nH*mH/(X_H*mu*amu)
    return n*kB*np.asarray(T)/(gamma - 1.0)/np.abs(nH**2*net)
