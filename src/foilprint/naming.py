"""Parse AirfRANS case names and turn NACA parameters into training targets.

Case names look like ``airFoil2D_SST_<U>_<AoA>_<NACA...>``:

* ``U``    inlet velocity magnitude in m/s
* ``AoA``  angle of attack in degrees
* 3 NACA fields -> 4-digit series ``(M, P, XX)``
* 4 NACA fields -> 5-digit series ``(L, P, Q, XX)``

The NACA values are continuous, not catalogue codes. FluidsBench case ids are
these same names, so the parameters are known for test airfoils too.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PREFIX = "airFoil2D_SST_"
CHORD = 1.0  # m; AirfRANS airfoils have unit chord
T_REF = 298.15  # K; airfrans.Simulation default temperature
# Same polynomial airfrans.Simulation uses for the kinematic viscosity of air.
NU = -3.400747e-6 + 3.452139e-8 * T_REF + 1.00881778e-10 * T_REF**2 - 1.363528e-14 * T_REF**3

# Fixed-length layout for the continuous NACA parameters of both series. The
# 5-digit reflex flag Q is binary, so it is a separate classification target.
NACA_SLOTS: tuple[str, ...] = ("m4", "p4", "l5", "p5", "t")
# Divisors that map each slot to roughly [0, 1] over the AirfRANS sampling ranges.
NACA_SCALE: dict[str, float] = {"m4": 7.0, "p4": 7.0, "l5": 4.0, "p5": 8.0, "t": 20.0}


@dataclass(frozen=True)
class CaseParams:
    name: str
    u_inf: float
    aoa_deg: float
    naca: tuple[float, ...]

    @property
    def series(self) -> int:
        return 4 if len(self.naca) == 3 else 5

    @property
    def aoa_rad(self) -> float:
        return math.radians(self.aoa_deg)

    @property
    def reynolds(self) -> float:
        return self.u_inf * CHORD / NU

    @property
    def thickness(self) -> float:
        """Max thickness in % of chord (last field in both series)."""
        return self.naca[-1]


def parse_case_name(name: str) -> CaseParams:
    if not name.startswith(PREFIX):
        raise ValueError(f"not an AirfRANS case name: {name!r}")
    fields = [float(f) for f in name[len(PREFIX):].split("_")]
    if len(fields) not in (5, 6):
        raise ValueError(f"expected 3 or 4 NACA fields in {name!r}, got {len(fields) - 2}")
    u_inf, aoa, *naca = fields
    if len(naca) == 4 and naca[2] not in (0.0, 1.0):
        raise ValueError(f"5-digit reflex flag must be 0 or 1 in {name!r}")
    return CaseParams(name=name, u_inf=u_inf, aoa_deg=aoa, naca=tuple(naca))


def naca_target(naca: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Return (values, mask, series_label, reflex) for the NACA heads.

    ``values``/``mask`` use the fixed ``NACA_SLOTS`` layout; ``mask`` is 0 for
    slots that do not apply, including camber position when there is no
    camber (the shape does not depend on it then). ``series_label`` is 0 for
    4-digit and 1 for 5-digit. ``reflex`` is the 5-digit Q flag (0 for
    4-digit airfoils, where it is meaningless; ``series_label`` masks it).
    """
    raw = dict.fromkeys(NACA_SLOTS, 0.0)
    mask = dict.fromkeys(NACA_SLOTS, 0.0)
    reflex = 0
    if len(naca) == 3:
        m, p, t = naca
        raw.update(m4=m, p4=p, t=t)
        mask.update(m4=1.0, t=1.0, p4=float(m > 0 and p > 0))
        label = 0
    elif len(naca) == 4:
        l, p, q, t = naca
        raw.update(l5=l, p5=p, t=t)
        mask.update(l5=1.0, t=1.0, p5=float(l > 0))
        label, reflex = 1, int(q)
    else:
        raise ValueError(f"NACA parameters must have 3 or 4 values, got {len(naca)}")
    values = np.array([raw[k] / NACA_SCALE[k] for k in NACA_SLOTS], dtype=np.float32)
    return values, np.array([mask[k] for k in NACA_SLOTS], dtype=np.float32), label, reflex
