"""Device constants used to size the default lookup table.

These are the values stored with the project. This module does not measure
a device and does not run a SPICE model.
"""

RON = 10000
ROFF = 2000000
RMAX = ROFF * 0.1
LEVEL = 2  # VTEAM MODEL
THRESHOLD_VOLTAGE = 3
G_STEPS = 256
V_STEPS = 1000
