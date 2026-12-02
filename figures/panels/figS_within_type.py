"""Supplementary figure S_within_type: SpliceVI's within-type prediction against predictions from expression alone.
Drawn by the Figure 2 code (figures/panels/fig2.py) from inputs.fig2. Panel functions draw only; make_figures.py saves
the panels and their source data (SOURCE_DATA)."""
from figures.panels.fig2 import _within_type_source, panel_within_type

PANELS = {"S_within_type_a": panel_within_type}
SOURCE_DATA = {"S_within_type_a": _within_type_source}
