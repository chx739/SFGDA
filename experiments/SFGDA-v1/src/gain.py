"""Aggregate diagnostics shared by the source provider and released scorers."""
import numpy as np


def gain_curve(margin, delta, labels, rho_hat, rho_ce):
    initial = (margin >= 0) == labels

    def gain(r):
        correct = ((margin + r*delta) >= 0) == labels
        return float((correct.sum() - initial.sum()) / len(labels))

    grid = [i / 20 for i in range(21)]
    return dict(grid=grid, net_correction=[gain(r) for r in grid],
                rho_hat=rho_hat, rho_ce=rho_ce,
                gain_at_rho_hat=gain(rho_hat), gain_at_rho_ce=gain(rho_ce))
