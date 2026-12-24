"""Construct three 3200-sample input disturbances from the simulation definitions."""
import numpy as np


def disturbances():
    """Use the original phase grid and zero-based event positions."""
    phase = 4 * np.pi * np.linspace(0, 1, 3200) + np.deg2rad(65)
    square = np.where(phase % (2 * np.pi) < np.pi, 200., -200.)

    # Analytic impulse response of 10000 / (10 s^2 + 50 s + 1).
    # The simulation grid spans seven slow time constants, as in scipy.signal.impulse.
    fast, slow = np.sort(np.roots([10., 50., 1.]))
    t = np.linspace(0., -7. / slow, 1600)
    response = 1000. * (np.exp(slow * t) - np.exp(fast * t)) / (slow - fast)
    triangular = np.zeros(3200)
    triangular[100:1700] += response
    triangular[1500:3100] -= response

    impulse = np.zeros(3200)
    impulse[[175, 1575, 2775]] = 200.0
    impulse[[425, 1825, 3025]] = -200.0
    return {"square": square, "triangular": triangular, "impulse": impulse}


def examples(background):
    """Add each disturbance to the same field background without rescaling."""
    background = np.asarray(background, dtype=np.float64)
    if background.shape != (3200,) or not np.isfinite(background).all():
        raise ValueError("Expected a finite 3200-sample reference trace.")
    for name, noise in disturbances().items():
        yield name, dict(background=background, interference=noise, observation=background + noise)
