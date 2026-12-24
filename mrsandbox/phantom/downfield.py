####################################################################################################
#                                           downfield.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 09/09/26                                                                                #
#                                                                                                  #
# Purpose: Downfield sources: the 6.83 to 8.49 ppm resonances (amides, the NAA amide, ATP,         #
#          homocarnosine) as a swappable source like water and macromolecules. These protons       #
#          exchange with water, so water presaturation transfers saturation onto them: each peak   #
#          then retains R1 / (R1 + kex), the two-site steady state at saturated water, with the    #
#          measured 3 T relaxation and exchange rates.                                             #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import abc

import numpy as np

from mrsandbox.database import downfield, relaxation


#**************************************************************************************************#
#                                       Class DownfieldSource                                      #
#**************************************************************************************************#
#                                                                                                  #
# How the downfield resonances enter the acquisition.                                              #
#                                                                                                  #
#**************************************************************************************************#
class DownfieldSource(abc.ABC):
    """How the downfield resonances enter the acquisition.

    A source contributes parameterized lines; the default is silence. A source that
    models the downfield empirically declares `replaces_above_ppm`, and the scan then
    drops the spin systems' own lines above that position from the render: those are
    exchangeable NH protons whose exchange broadening and saturation the density
    matrix does not carry, so rendering them at full narrow amplitude would both be
    unphysical and double count the parameterization.
    """

    replaces_above_ppm = None

    #***********#
    #   lines   #
    #***********#
    def lines(self, engine, sequence, voxel, truth, f0_mhz):
        """Return (freqs_hz, amps, gauss_hz), or None when silent. The shared source
        signature: the placed scan.Voxel, the realized truth, and the spectrometer
        frequency in MHz."""
        return None


#**************************************************************************************************#
#                                         Class NoDownfield                                        #
#**************************************************************************************************#
#                                                                                                  #
# Silence: no downfield signal at all (the conventional 0 to 4.2 ppm world).                       #
#                                                                                                  #
#**************************************************************************************************#
class NoDownfield(DownfieldSource):
    """Silence: no downfield signal at all (the conventional 0 to 4.2 ppm world)."""


#**************************************************************************************************#
#                                   Class ParameterizedDownfield                                   #
#**************************************************************************************************#
#                                                                                                  #
# The nine downfield Gaussians, vanishing physically under water presaturation.                    #
#                                                                                                  #
#**************************************************************************************************#
class ParameterizedDownfield(DownfieldSource):
    """The nine downfield Gaussians of the Johns Hopkins parameterization (Ozdemir
    2023, Povazan 2022), vanishing physically under water presaturation.

    Each peak is a Gaussian at its published position, with its digitized 3 T basis
    width (database.downfield POVAZAN_WIDTHS) times the drawn width scale, and the
    drawn level (institutional units treated as concentration equivalent mM, stated)
    times the tissue presence of the voxel. With truth.downfield.presaturated the exchangeable
    protons are partially saturated through their exchange with the saturated water:
    each peak retains R1 / (R1 + kex), the two-site Bloch-McConnell steady state at
    full water saturation, with the MacMillan 2011 median 3 T values mapped by peak
    position and assignment (EXCHANGE below; the 8.37 amide follows the 8.24 amide
    pool, the 7.48 peak its nearest measured neighbour at 7.32).

    The parameterization is empirical: it describes the whole observed downfield,
    metabolite NH protons included, so the spin systems' own lines above
    `replaces_above_ppm` (6.5, stated: below the 6.83 ppm first peak and above the
    upfield spectrum) are dropped from the render in its favour.

    The published levels are what a spin echo at 22 ms leaves (Ozdemir 2023, no T2
    correction), so every peak scales by exp(-(TE - 22 ms) / T2) with its apparent T2,
    exchange included (`T2_MS`). No apparent T2 of these peaks is measured at 3 T: the
    7 T value serves where 7 T resolves the peak (Fichtner 2017), the 9.4 T value for
    the rest (Borbath 2021), at every field. The apparent T2 shortens with the field,
    so at 3 T the loss with the echo time is an upper bound (stated).

    The published levels are also what that scan's repetition leaves, over a water
    reference of its own (Ozdemir 2023: TR 287 ms and 78 degrees against a pulse-acquire
    reference at TR 264 ms and 30 degrees, no correction for relaxation). A peak recovers
    at R1 + kex beside unsaturated water (the paper's apparent T1: 87 ms for the 8.24 ppm
    amide, 415 ms for the NAA amide), so it was nearly relaxed where the water reference
    was not: `relaxed` takes each level to the fully relaxed one against fully relaxed
    water, and with a TR the scan's own saturation comes back as a recovery at the same
    rate from the echo to the next excitation (an excitation that leaves no longitudinal
    magnetization, stated).

    Stated limits: the peaks render as static Gaussians, the retention assumes
    complete water saturation, the exchange lineshape is not modelled, and the 1331
    excitation's profile over the peaks is not taken out of the levels.
    """

    replaces_above_ppm = 6.5

    # measured MacMillan peak carrying each parameterized peak's T1 and kex
    EXCHANGE = {"df683": 6.84, "df709": 7.09, "df730": 7.32, "df748": 7.32,
                "df790": 7.86, "df818": 8.24, "df824": 8.24, "df837": 8.24,
                "df849": 8.50}

    # the scan the published levels belong to: its echo and repetition times and flip angle,
    # its water reference's, and each peak's apparent T2
    LEVEL_TE_S, LEVEL_TR_S, LEVEL_FLIP_DEG = 0.022, 0.287, 78.0
    REFERENCE_TR_S, REFERENCE_FLIP_DEG = 0.264, 30.0
    T2_MS = {"df683": downfield.FICHTNER_2017["t2_ms"][6.81][0],
             "df709": downfield.FICHTNER_2017["t2_ms"][7.06][0],
             "df730": downfield.FICHTNER_2017["t2_ms"][7.29][0],
             "df748": downfield.BORBATH_2021["t2_ms"][7.48][0],
             "df790": downfield.FICHTNER_2017["t2_ms"][7.82][0],
             "df818": downfield.BORBATH_2021["t2_ms"][8.18][0],
             "df824": downfield.BORBATH_2021["t2_ms"][8.24][0],
             "df837": downfield.BORBATH_2021["t2_ms"][8.37][0],
             "df849": downfield.BORBATH_2021["t2_ms"][8.49][0]}

    #***********#
    #   lines   #
    #***********#
    def lines(self, engine, sequence, voxel, truth, f0_mhz):
        from mrsandbox.phantom.macromolecules import _echo_time_s

        tissue = voxel.fractions.gm + voxel.fractions.wm
        if tissue <= 0.0:
            return None
        later_s = _echo_time_s(sequence) - self.LEVEL_TE_S
        # the recovery since the echo of the repetition before, the prior's where there is one
        before = sequence if sequence.prior is None else sequence.prior
        freqs, amps, gauss = [], [], []
        for name, peak in downfield.OZDEMIR.items():
            level = truth.downfield.level[name] * self.relaxed(name) * tissue
            level *= np.exp(-later_s * 1000.0 / self.T2_MS[name])
            if before.tr_s is not None:
                waited_s = max(float(before.tr_s) - _echo_time_s(before), 0.0)
                level *= 1.0 - np.exp(-self.rate(name) * waited_s)
            if truth.downfield.presaturated:
                level *= self.retention(name)
            freqs.append(peak["ppm"] * f0_mhz)
            amps.append(level)
            gauss.append(downfield.POVAZAN_WIDTHS[name]["fwhm_hz"] * truth.downfield.width_scale)
        return (np.asarray(freqs, dtype=np.float32),
                np.asarray(amps, dtype=np.complex64),
                np.asarray(gauss, dtype=np.float32))

    #***************#
    #   retention   #
    #***************#
    @classmethod
    def retention(cls, name):
        """The fraction a peak keeps under water presaturation: R1 / (R1 + kex) with
        the MacMillan 2011 median T1 and exchange rate of its measured pool."""
        measured = cls.EXCHANGE[name]
        r1 = 1000.0 / downfield.MACMILLAN["t1_ms"][measured]
        return r1 / (r1 + downfield.MACMILLAN["kex_hz"][measured])

    #****************#
    #   repetition   #
    #****************#
    @classmethod
    def rate(cls, name):
        """A peak's apparent longitudinal rate beside unsaturated water, per second:
        R1 + kex of its measured pool."""
        measured = cls.EXCHANGE[name]
        return (1000.0 / downfield.MACMILLAN["t1_ms"][measured]
                + downfield.MACMILLAN["kex_hz"][measured])

    @classmethod
    def relaxed(cls, name):
        """The factor from a peak's published level to its fully relaxed one against fully
        relaxed water: the water reference's share of its full signal over the peak's. The
        peak's is the steady state of the published spin echo (the flip, the selective
        refocusing pulse inverting what the flip leaves at TE / 2, the recovery to the next
        excitation) at the peak's rate; the reference's that of a spoiled pulse-acquire at
        the mean of the database's grey and white matter water T1."""
        flip, rate = np.radians(cls.LEVEL_FLIP_DEG), cls.rate(name)
        before = np.exp(-rate * cls.LEVEL_TE_S / 2.0)
        after = np.exp(-rate * (cls.LEVEL_TR_S - cls.LEVEL_TE_S / 2.0))
        peak = (np.sin(flip) * (1.0 - 2.0 * after + before * after)
                / (1.0 + np.cos(flip) * before * after))
        flip = np.radians(cls.REFERENCE_FLIP_DEG)
        water_t1_s = 0.5 * (relaxation.WATER["t1_s"]["gm"] + relaxation.WATER["t1_s"]["wm"])
        left = np.exp(-cls.REFERENCE_TR_S / water_t1_s)
        return float(np.sin(flip) * (1.0 - left) / (1.0 - np.cos(flip) * left) / peak)
