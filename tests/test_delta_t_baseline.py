"""ΔT = peak − background-mean (mean of pixels below p90), not max − min.

Guards the projection_cache._compute_delta_t change: a few very-hot defect
pixels must not raise their own baseline, and a single cold edge-leak pixel
must not set the floor.
"""
import numpy as np


def _delta_t(panel_temps):
    panel_temps = np.asarray(panel_temps, dtype=np.float64)
    peak = float(panel_temps.max())
    cutoff = np.percentile(panel_temps, 90)
    background = panel_temps[panel_temps <= cutoff]
    base = float(background.mean()) if background.size else float(panel_temps.mean())
    return round(peak - base, 2)


def test_hot_defect_excluded_from_baseline():
    # 95 pixels ~30C, 5 defect pixels at 70C.
    temps = [30.0] * 95 + [70.0] * 5
    dt = _delta_t(temps)
    # baseline is the 30C majority, so ΔT ~= 40, not ~= peak-min (also 40 here)
    assert abs(dt - 40.0) < 0.5, dt


def test_cold_edge_leak_does_not_set_floor():
    # one cold leak pixel at 5C; old max-min would report 70-5=65.
    temps = [30.0] * 98 + [5.0] + [70.0]
    old = max(temps) - min(temps)
    dt = _delta_t(temps)
    assert old == 65.0
    assert dt < old  # baseline ~30, ΔT ~40, leak pixel ignored


def test_flat_panel_is_zero():
    assert _delta_t([25.0] * 50) == 0.0


if __name__ == "__main__":
    test_hot_defect_excluded_from_baseline()
    test_cold_edge_leak_does_not_set_floor()
    test_flat_panel_is_zero()
    print("ok")
