"""The public sigmoid polynomial for poly mode (sigmoid computed at the scorer).

p(z) = 0.5 + a1 z + a3 z^3 + a5 z^5, the least-squares odd fit to the sigmoid
over [-R, R] with R = 5 (notebooks/sigmoid_poly_spike.py). The coefficients
live in common/sigmoid_poly.json; `python -m common.sigmoid_poly` rewrites it
from fit_odd(DEGREE, R).

Both parties read this file. That is fine: the polynomial is a generic
approximation of the standard sigmoid, fitted to the sigmoid function alone,
not to any data, and it says nothing about the model's weights or bias. The
bank needs it to map its decision thresholds through p; the scorer needs it to
evaluate p. The bank still never reads training/artifacts/model.json.

Why degree 5 on [-5, 5]: p'(z) = a1 + 3 a3 z^2 + 5 a5 z^4 is a quadratic in
z^2 with a negative discriminant (9 a3^2 < 20 a1 a5) and a1 > 0, so p is
strictly increasing on the whole real line. Then thresholding p at p(logit(t))
gives exactly the decisions of thresholding sigmoid(z) at t, for every z, and
clamping p to [0, 1] does not change them. Degrees 3 and 7 turn back outside
[-R, R] and flip decisions there.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PATH = Path(__file__).resolve().parent / "sigmoid_poly.json"
DEGREE = 5
R = 5.0
GRID = 20001


def fit_odd(degree: int, half_width: float) -> list[float]:
    """Least squares over a dense grid on [-R, R]; coefficients in z, lowest first."""
    grid = np.linspace(-half_width, half_width, GRID)
    powers = list(range(1, degree + 1, 2))
    basis = np.stack([grid**k for k in powers], axis=1)
    sol, *_ = np.linalg.lstsq(basis, 1.0 / (1.0 + np.exp(-grid)) - 0.5, rcond=None)
    coeffs = np.zeros(degree + 1)
    coeffs[0] = 0.5
    coeffs[powers] = sol
    return coeffs.tolist()


@dataclass(frozen=True)
class SigmoidPoly:
    R: float
    coefficients: tuple[float, ...]   # in z, lowest power first
    max_abs_scaled_feature: float     # supported input domain, see the JSON's domain_note
    max_abs_logit: float

    @classmethod
    def load(cls, path: Path | str = PATH) -> SigmoidPoly:
        data = json.loads(Path(path).read_text())
        coeffs = tuple(float(c) for c in data["coefficients_z"])
        if len(coeffs) - 1 != int(data["degree"]):
            raise ValueError(f"{path}: degree does not match the coefficients")
        return cls(
            R=float(data["R"]),
            coefficients=coeffs,
            max_abs_scaled_feature=float(data["max_abs_scaled_feature"]),
            max_abs_logit=float(data["max_abs_logit"]),
        )

    @property
    def degree(self) -> int:
        return len(self.coefficients) - 1

    def __call__(self, z: float) -> float:
        return float(np.polynomial.polynomial.polyval(z, self.coefficients))

    def y_coefficients(self) -> list[float]:
        """Coefficients in y = z / R: b_k = a_k R^k, all O(1).

        The scorer evaluates in y, which keeps every intermediate small; see
        notebooks/sigmoid_poly_spike.py, y_coeffs.
        """
        return [a * self.R**k for k, a in enumerate(self.coefficients)]

    def threshold(self, t: float) -> float:
        """p(logit(t)): where to threshold p to get sigmoid's decision at t."""
        if not 0.0 < t < 1.0:
            raise ValueError("threshold must be strictly between 0 and 1 in poly mode")
        return self(math.log(t / (1.0 - t)))


def main() -> None:
    coeffs = fit_odd(DEGREE, R)
    old = json.loads(PATH.read_text()) if PATH.exists() else {}
    PATH.write_text(json.dumps({
        "note": (
            "Public. Least-squares odd fit to the standard sigmoid on [-R, R] "
            "(common/sigmoid_poly.py, fit_odd). Fitted to the sigmoid alone, "
            "not to data; holds nothing about the model. The bank reads it to "
            "map its thresholds, the scorer to evaluate p."
        ),
        "degree": DEGREE,
        "R": R,
        "coefficients_z": coeffs,
        # The domain is chosen by hand (measurements in docs/report_notes.md), not fitted.
        **{k: old[k] for k in ("max_abs_scaled_feature", "max_abs_logit", "domain_note") if k in old},
    }, indent=2) + "\n")
    print(f"wrote {PATH}")


if __name__ == "__main__":
    main()
