"""
Exact solution of the linear TLM (constant leakage resistance R_L' per metre).
Classical attenuation equations (Uhlig; Morgan; Peabody; basis of ISO 15589-1 Annex E).

With dV/dx = r' I, dI/dx = -(E_ref - V)/R_L', drain current I0 at x=0, I(L)=0:

    alpha = sqrt(r'/R_L'),   Z0 = sqrt(r' R_L')   (characteristic resistance, ohm)
    dV(x) = V(x) - E_ref = -I0 Z0 cosh(alpha (L - x)) / sinh(alpha L)
    I(x)  = I0 sinh(alpha (L - x)) / sinh(alpha L)
"""
import numpy as np


def single_drain(x, L, r_axial, R_L, I0, E_ref):
    a = np.sqrt(r_axial / R_L)
    Z0 = np.sqrt(r_axial * R_L)
    dV = -I0 * Z0 * np.cosh(a * (L - x)) / np.sinh(a * L)
    I = I0 * np.sinh(a * (L - x)) / np.sinh(a * L)
    return E_ref + dV, I


def attenuation_constant(r_axial, R_L):
    return np.sqrt(r_axial / R_L)


def leakage_resistance_per_m(r_c, D):
    """Coating leakage resistance per unit length, ohm m: R_L' = r_c / (pi D)."""
    return r_c / (np.pi * D)
