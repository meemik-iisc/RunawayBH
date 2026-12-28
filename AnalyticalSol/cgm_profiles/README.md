# CGM profiles for the RBH-1 host halo

Hot-gas (CGM) profiles for a halo with **M200 = 3e11 Msun at z = 0.964**, built three ways:

1. the Sharma et al. (2012) thermal-instability model,
2. an isothermal hydrostatic halo at T = 5e5 K,
3. an isentropic hydrostatic halo with T(r200) = 5e5 K.

## Halo parameters (common to all profiles)

| Quantity | Value |
|---|---|
| M200 (relative to the critical density) | 3e11 Msun |
| Redshift | 0.964 |
| Cosmology | Om = 0.3, OL = 0.7, h = 0.7; rho_crit(z) = 9.21e-30 E(z)^2 g cm^-3 |
| c200 | 5.024 (Duffy et al. 2008) |
| r200 | 96.19 kpc |
| T200 = G M200 mu m_p / (2 r200 k) | 5.06e5 K (0.0436 keV) |
| mu, mu_e | 0.62, 1.18 |
| Potential | NFW only (no stellar or BCG component) |

## Files

| File | Contents |
|---|---|
| `sharma12_code_3e11_z0.964.dat` | Sharma+12 model. Columns: r [kpc], r/r200, n_e [cm^-3], T [K], P [erg cm^-3], K [keV cm^2], t_cool [Myr], t_ff [Myr], t_TI/t_ff |
| `hse_isothermal_3e11_z0.964.dat` | Isothermal HSE, T = 5e5 K. Columns: r [kpc], r/r200, n_e [cm^-3], T [K], P [erg cm^-3] |
| `hse_isentropic_3e11_z0.964.dat` | Isentropic HSE (gamma = 5/3), T(r200) = 5e5 K. Same columns as the isothermal file |
| `sharma12_code_3e11_z0.964.png` | Sharma+12 model: n_e, T and t_TI/t_ff (log r) |
| `sharma12_code_3e11_z0.964_linear.png` | Same plot, linear r from 0.1 to 60 kpc |
| `cgm_compare_3e11_z0.964.png` | n_e and T for all three profiles (log r) |
| `cgm_compare_3e11_z0.964_linear.png` | Same plot, linear r from 0.1 to 60 kpc |

Each `.dat` file starts with a header that lists its assumptions. All radial grids are 1000 points, log-spaced from 1e-3 to 1 r200.

## 1. Sharma et al. (2012) model

Source: Sharma, McCourt, Parrish & Quataert 2012, MNRAS 427, 1219; code at
https://bitbucket.org/prats7up/hot_halos_2012 (`pythonv_hothalos1.py`).

The paper's fiducial setup is used: entropy core, t_TI/t_ff >= 10, outer gas slope s = -2.25,
k_s = 0.32, f_b = 0.17, and the Tozzi & Norman (2001) cooling function at 0.3 Zsun (collisional equilibrium, no UV background).

How the model works:

1. Assume a generalised-NFW gas density with total gas mass f_b M200 inside r200.
2. Fix the pressure at r200: P200 = k_s <n> k T200.
3. Integrate hydrostatic equilibrium inward to get T(r) and K(r).
4. Where t_TI/t_ff < 10, replace the profile with a constant-entropy core and solve hydrostatic equilibrium again.

Changes from the public script, which only covers its 11 tabulated halos at z = 0:

- rho_crit(z) uses E(z)^2. The original uses (1+z)^3, which leaves out Lambda.
- c200 comes from Duffy et al. (2008) at z = 0.964 instead of the table.
- The gas normalisation (`abyb`) is computed from the f_b condition instead of looked up.

The modified script reproduces Table 1 of the paper (for example, 1e12 Msun at z = 0: n_e0 = 1.16e-4 cm^-3, K0 = 193 keV cm^2, T_X = 0.18 keV).

Result: t_TI/t_ff < 10 even at r200, so the core fills the whole halo.
K = 132 keV cm^2, T = 1.8-3.1e6 K, n_e = 4-9e-5 cm^-3, and f_d = 0.90 (90% of the baryons are missing from the hot phase).

**Caveat.** This mass is far below the range where the model is reliable (the paper says below about 6e12 Msun the results are extrapolations).
Because virial-temperature gas would have t_TI/t_ff ~ 0.1, the code keeps P(r200) fixed and raises T(r200)
until t_TI/t_ff = 10. The temperature of about 2e6 K (roughly 4 T200) is therefore set by this boundary choice, not by the halo's gravity.

## 2. Isothermal HSE (T = 5e5 K)

Closed form for isothermal gas in an NFW potential:

    n_e(r) = n_e,200 * exp[ beta * ( ln(1+x)/x - ln(1+c)/c ) ],   x = c r / r200
    beta   = mu m_p G M200 / (k T r_s m(c)) = (2c / m(c)) (T200 / T)
    m(c)   = ln(1+c) - c/(1+c)

| Parameter | Value |
|---|---|
| m(c) | 0.9618 |
| beta | 10.58 |
| n_e,200 | 1.53e-4 cm^-3 |
| n_e0 | 0.137 cm^-3 |

n_e,200 is set by the Sharma+12 code's P(r200) = 2.008e-14 erg cm^-3.
The tabulated file matches this formula to within 0.05%.

## 3. Isentropic HSE (T(r200) = 5e5 K)

For gamma = 5/3, (5/2) kT/(mu m_p) + Phi is constant along the profile, so:

    T(r)   = T(r200) + (2/5) (mu m_p / k) [Phi(r200) - Phi(r)]
    n(r)   = n(r200) [T(r) / T(r200)]^(3/2)
    Phi(r) = -(G M200 / m(c)) ln(1 + c r/r200) / r

This profile uses the same P(r200) as the isothermal one.

## Values at RBH-1's radius (r = 63 kpc)

| Profile | n_e [cm^-3] | T [K] |
|---|---|---|
| Sharma+12 code | 4.8e-5 | 2.0e6 |
| Isothermal HSE | 3.8e-4 | 5.0e5 |
| Isentropic HSE | 2.4e-4 | 6.8e5 |

For comparison, the RBH-1 simulations use T_CGM = 1e6 K. The uniform run (uCGM) has n_CGM = 1e-3 cm^-3, and the declining-density runs (tCGM) reach 2.5e-3 cm^-3 at 60 Myr.

## Caveats

- Neither HSE profile is thermally stable: t_TI/t_ff < 1 in the outer halo, and the isothermal core (about 0.1 cm^-3 at 5e5 K) would cool within a few Myr.
- The HSE profiles involve no cooling. Cooling enters only the Sharma+12 model and the stability estimates above; both use collisional-equilibrium cooling with no UV background, while the simulations use Grackle with the HM2012 background at 0.2 Zsun.
- M_halo is taken to be M200 relative to the critical density.
