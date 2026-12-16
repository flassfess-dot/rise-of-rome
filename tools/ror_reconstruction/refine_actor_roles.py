"""Stable scene roles shared by the exporter, the evaluator and embedded Blender Python."""
import numpy as np


def actors(unit):
    if unit=="chariot_archer":return ("horse","chariot","archer")
    if unit in ("chariot","scythed_chariot"):return ("horse","chariot","driver")
    raise ValueError(f"Unknown chariot {unit}")


def ownership(roles,unit):
    horse=np.isin(roles,("Horse","Horse.L","Horse.R","Harness"))
    return np.where(roles=="Driver",actors(unit)[2],np.where(horse,"horse","chariot"))