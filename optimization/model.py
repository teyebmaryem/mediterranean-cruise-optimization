"""Speed-optimization LP for MSC Seaside (same model as notebook 03).

Decision variables d[l, k] = nautical miles of leg l sailed at speed SPEEDS[k].
    min   sum_l sum_k price * f(v_k) * d[l, k]
    s.t.  sum_k d[l, k]       = D[l]     (distance covered)         -> equality
          sum_k d[l, k]/v_k  <= T[l]     (arrive on schedule)       -> dual = price of time
          d >= 0, and d[l, k] = 0 if v_k exceeds the speed cap of leg l.

f(v) = tonnes of fuel per nautical mile at speed v (propulsion only), ESTIMATED with the
propeller law: power ~ v^n. The optimal speeds and the % savings do not depend on the
calibration constants (P_REF_SHARE, SFOC); only the tonnes and dollars do.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog

# ---- ship (builder data, Fincantieri) ----
V_SERVICE = 21.0                 # knots
V_MAX = 23.0                     # knots
P_PROP_INSTALLED_KW = 2 * 20000  # two 20 MW propulsion motors

# ---- estimated constants (documented assumptions) ----
P_REF_SHARE = 0.75               # propulsion power at 21 kn = 75 % of installed propulsion power
SFOC_KG_KWH = 0.195              # kg of fuel per kWh (generator + electrical chain)
CO2_T_PER_T_FUEL = 3.206         # IMO conversion factor, marine gas oil

SPEEDS = np.arange(10.0, 23.0, 1.0)   # speed levels offered to the model (knots)


def fuel_per_nm(v, n=3.0, p_share=P_REF_SHARE, sfoc=SFOC_KG_KWH):
    """Tonnes of fuel per nautical mile at speed v (propulsion only)."""
    v = np.asarray(v, dtype=float)
    power_kw = p_share * P_PROP_INSTALLED_KW * (v / V_SERVICE) ** n
    return power_kw * sfoc / 1000.0 / v


@dataclass
class Result:
    feasible: bool
    message: str = ""
    legs: pd.DataFrame = field(default_factory=pd.DataFrame)
    totals: dict = field(default_factory=dict)
    cost_usd: float = np.nan
    d: np.ndarray = None
    T: np.ndarray = None
    D: np.ndarray = None


def prepare(legs, manoeuvre_h, extra_hours=None):
    D = legs.D_nm.to_numpy(float)
    T = legs.window_h.to_numpy(float) - manoeuvre_h
    if extra_hours:
        for i, lid in enumerate(legs.leg_id):
            T[i] += float(extra_hours.get(lid, 0.0))
    return D, T


def solve(legs, manoeuvre_h=1.0, n=3.0, price=1500.0, caps=None, extra_hours=None):
    """Solve the LP. caps = {leg_id: max speed (kn)}, extra_hours = {leg_id: hours added to T}."""
    caps = caps or {}
    L, K = len(legs), len(SPEEDS)
    D, T = prepare(legs, manoeuvre_h, extra_hours)

    # feasibility pre-check: fastest allowed speed on each leg must be enough
    vmax_leg = np.array([min(caps.get(lid, SPEEDS.max()), SPEEDS.max()) for lid in legs.leg_id])
    vmax_leg = np.maximum(vmax_leg, 0.0)
    need = D / T
    bad = [(legs.leg_id.iloc[i], need[i], vmax_leg[i]) for i in range(L) if T[i] <= 0 or need[i] > vmax_leg[i] + 1e-9]
    if bad:
        txt = "; ".join(f"{b[0]}: {b[1]:.1f} kn" + (f" > {b[2]:.0f} kn" if b[2] > 0 else "") for b in bad)
        return Result(False, message=txt)

    f = fuel_per_nm(SPEEDS, n=n)
    c = np.tile(price * f, L)
    A_eq = np.zeros((L, L * K)); A_ub = np.zeros((L, L * K))
    for l in range(L):
        A_eq[l, l * K:(l + 1) * K] = 1.0
        A_ub[l, l * K:(l + 1) * K] = 1.0 / SPEEDS
    bounds = []
    for l, lid in enumerate(legs.leg_id):
        cap = caps.get(lid, SPEEDS.max())
        bounds += [(0, None) if v <= cap + 1e-9 else (0, 0) for v in SPEEDS]
    res = linprog(c, A_ub=A_ub, b_ub=T, A_eq=A_eq, b_eq=D, bounds=bounds, method="highs")
    if res.status != 0:
        return Result(False, message=res.message)

    d = res.x.reshape(L, K)
    f21 = float(fuel_per_nm(21.0, n=n))
    v_uni = float(need.max())
    f_uni = float(fuel_per_nm(v_uni, n=n))
    time_used = (d / SPEEDS).sum(axis=1)
    fuel_opt = (d * f).sum(axis=1)
    mixes = []
    for l in range(L):
        parts = [f"{x:.0f} nm @ {int(v)} kn" for v, x in zip(SPEEDS, d[l]) if x > 1e-6]
        mixes.append(" + ".join(parts))
    y_time = -res.ineqlin.marginals     # $ saved per extra hour of sea time

    out = legs.copy()
    out["T_h"] = T
    out["v_min_kn"] = need
    out["avg_speed_kn"] = D / time_used
    out["speed_mix"] = mixes
    out["fuel_opt_t"] = fuel_opt
    out["fuel_21kn_t"] = D * f21
    out["fuel_uniform_t"] = D * f_uni
    out["co2_opt_t"] = fuel_opt * CO2_T_PER_T_FUEL
    out["co2_ets_t"] = out.co2_opt_t * out.ets_share
    out["dual_usd_per_h"] = y_time

    tot = {
        "fuel_opt": out.fuel_opt_t.sum(), "fuel_21": out.fuel_21kn_t.sum(), "fuel_uni": out.fuel_uniform_t.sum(),
        "v_uni": v_uni, "co2_opt": out.co2_opt_t.sum(), "co2_ets": out.co2_ets_t.sum(),
        "co2_21": out.fuel_21kn_t.sum() * CO2_T_PER_T_FUEL, "co2_uni": out.fuel_uniform_t.sum() * CO2_T_PER_T_FUEL,
    }
    tot["saving_vs_uniform_pct"] = 100 * (tot["fuel_uni"] - tot["fuel_opt"]) / tot["fuel_uni"]
    tot["saving_vs_21_pct"] = 100 * (tot["fuel_21"] - tot["fuel_opt"]) / tot["fuel_21"]
    return Result(True, legs=out, totals=tot, cost_usd=float(res.fun), d=d, T=T, D=D)
