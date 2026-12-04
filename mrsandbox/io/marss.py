####################################################################################################
#                                             marss.py                                             #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 04/12/26                                                                                #
#                                                                                                  #
# Purpose: MARSS input files, the .mat descriptions Landheer's simulator plays (its vendor         #
#          templates of PRESS and STEAM among them), read into the event primitives through        #
#          the FSL-MRS description each maps onto.                                                 #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import math
import pathlib

import numpy as np

from mrsandbox.database.nuclei import GAMMA_MHZ_PER_T
from mrsandbox.io.fsl import read_fsl_sequence


#*************#
#   reading   #
#*************#
def read_marss(path):
    """Read a MARSS input file (MARSSinput.mat, or one of the vendor templates beside the
    simulator) as MARSS plays it: per pulse the RF waveform under its constant slice gradient,
    the rephase area over the dead time that follows, the coherence order kept; the positions,
    the readout and the receiver's phase carried along. The file is the FSL-MRS description
    with other names and units, so it is read through `read_fsl_sequence`: the waveforms in Hz,
    in gauss or in radians a second (amplitudeUnit), a second column their phase in radians; the
    gradients in mT/m and the rephase areas in mT s/m, one row per pulse over x, y and z; the
    delays from a pulse's end to the next one's start; the carriers (rfOffsets) in Hz from 0 ppm;
    the receiver's centre at referencePeak, 4.65 ppm where the file names none.

    Refused: a phase cycle of several steps (phaseShifts with more than one row) and a gradient
    waveform under a pulse (G as a cell). The spin tables and relaxation times of the file are
    not read, the package plays its own.

    Args:
        path: The .mat file.

    Returns:
        An FslSequence, named after the file.
    """
    import scipy.io

    d = scipy.io.loadmat(path, squeeze_me=True)
    b0_t = float(d["B0"])
    f0_mhz = GAMMA_MHZ_PER_T["1H"] * b0_t
    center_ppm = float(d.get("referencePeak", 4.65))
    pulses = list(d["rfPulses"]) if d["rfPulses"].dtype == object else [d["rfPulses"]]
    if np.asarray(d["G"]).dtype == object:
        raise ValueError("a gradient waveform under a pulse (G as a cell) is not read")
    phases = np.atleast_2d(d.get("phaseShifts", np.zeros(len(pulses) + 1)))
    if len(phases) > 1:
        raise ValueError(f"a phase cycle of {len(phases)} steps is not read: play the pathway "
                         "by coherencePathway")
    to_hz = {"hz": 1.0, "rad": 0.5 / math.pi,
             "gauss": 100.0 * GAMMA_MHZ_PER_T["1H"]}[str(d["amplitudeUnit"]).lower()]
    gradients = np.atleast_2d(d["G"])
    offsets = np.broadcast_to(d.get("rfOffsets", 0.0), len(pulses))
    blocks = []
    for k, pulse in enumerate(pulses):
        columns = np.asarray(pulse).ndim == 2
        blocks.append({"amp": to_hz * np.real(pulse[:, 0] if columns else pulse),
                       "phase": pulse[:, 1] if columns else 0.0, "phaseOffset": phases[0, k],
                       "time": np.atleast_1d(d["durations"])[k], "grad": gradients[k],
                       "frequencyOffset": offsets[k] - center_ppm * f0_mhz})
    return read_fsl_sequence({
        "sequenceName": pathlib.Path(path).stem, "B0": b0_t, "centralShift": center_ppm,
        "RFUnits": "Hz", "GradUnits": "mT", "spaceUnits": "mm", "RF": blocks,
        "delays": np.atleast_1d(d["delays"]), "rephaseAreas": np.atleast_2d(d["rephaseAreas"]),
        "CoherenceFilter": (np.atleast_1d(d["coherencePathway"]) if "coherencePathway" in d
                            else [None] * len(pulses)),
        **{axis: [np.min(d[axis]), np.max(d[axis])] for axis in "xyz"},
        "resolution": [np.size(d[axis]) for axis in "xyz"],
        "Rx_Points": d["Npoints"], "Rx_SW": d["bandwidth"], "Rx_Phase": phases[0, -1]})
