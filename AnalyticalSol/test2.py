import numpy as np
import os
from uvb_cooling import uvb_rates, X_H, mH, cool_time_uvb

# ---------------------------------------------------------------------------
# Constants (cgs) -- same values AthenaK uses
# ---------------------------------------------------------------------------
G       = 6.67e-8       #cm^3/g/s^2
kB      = 1.38e-16      #erg/K
mp      = 1.67e-24      #g
kpc     = 3.086e21      #cm
pc      = 3.086e18      #cm
Msun    = 1.989e33      #g
mu      = 0.6
s_yr    = 3.154e7       #s
gamma   = 5.0/3.0       #Polytropic index
gm1     = gamma-1
kms     = 1e5

script_dir = os.path.dirname(os.path.abspath(__file__))

#parameters
Mbh     = 2e7*Msun
vbh     = 1e3*kms
Z       = 1.0

r_bhl   = (2*G*Mbh)/(vbh**2)
vol_bhl = (4*np.pi*(r_bhl**3))/3
print(f"r_bhl = {r_bhl:.2e} cm = {r_bhl/pc:.2e}pc" )
rho_bhl = (2e5*Msun)/vol_bhl
n_bhl   = rho_bhl/(mu*mp)
nh_bhl  = X_H*rho_bhl/mH
T_vir   = (G*Mbh*mu*mp)/(kB*r_bhl)
net, lam, gam, mu = uvb_rates(nh_bhl, T_vir, Z)
t_cool  = cool_time_uvb(nh_bhl, T_vir, Z)
t_ff    = np.sqrt((2*(r_bhl**3))/(G*Mbh))
print(f"rho_bhl = {rho_bhl:.2e} g/cm^3 = {n_bhl:.2e} cm^-3")
print(f"T_vir = {T_vir:.2e}K")
print(f"Lambda(T) = {lam:.2e} erg cm^3/s")
print(f"tcool = {t_cool:.2e}s = {t_cool/s_yr:.2e}yr")
print(f"tff = {t_ff:.2e}s = {t_ff/s_yr:.2e}yr")

# nH, T, Z = 0.1, 1e6, 0.2
# net, lam, gam, mu = uvb_rates(nH, T, Z)
# print(f"Lambda_net = {net:.3e} erg cm^3/s, mu = {mu:.3f}")
# print(f"t_cool = {cool_time_uvb(nH, T, Z)/s_yr:.3e} yr")