"""Thresholds of the structural-error flags (see docs/2026-10-15-seg-analysis-design.md, section 4)."""
EXTRA_COMPONENT_FRAC = 0.02     # a 3D component counts as "extra" if larger than this fraction of the largest one
LV_OPEN_FRAC = 0.10             # share of the LV rim not covered by Myo that makes a mid slice "not enclosed"
RV_FAR_MM = 60.0                # RV centroid distance GT <-> prediction
LOW_DICE = 0.80                 # case mean Dice below this is flagged
SLICE_EXTENT_TOL = 1            # |#pred LV+Myo slices - #GT LV+Myo slices| >= this is flagged
