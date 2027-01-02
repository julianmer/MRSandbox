####################################################################################################
#                                            receiver.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 18/09/26                                                                                #
#                                                                                                  #
# Purpose: The digital receiver: the signal is sampled faster than the spectral dwell, low-pass    #
#          filtered by a linear-phase FIR, corrected for the filter's group delay, and decimated.  #
#          The filter meets the abrupt start of the acquisition, which is what corrupts the first  #
#          points of a real FID. A receiver with no filter of its own keeps the middle of the      #
#          oversampled record's spectrum.                                                          #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import dataclasses

import numpy as np
from scipy import signal

from mrsandbox.hardware.scanners import PRESETS


#**************************************************************************************************#
#                                          Class Receiver                                          #
#**************************************************************************************************#
#                                                                                                  #
# A digital receiver: oversampled acquisition, a linear-phase FIR low-pass, and decimation.        #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass(frozen=True)
class Receiver:
    """A digital receiver: oversampled acquisition, a linear-phase FIR low-pass, and
    decimation.

    The scan renders the FID on the receiver's own grid, `oversampling` samples per
    spectral dwell, with nothing before the acquisition's start. The windowed-sinc
    low-pass (Hamming, unit gain at DC, cut at the output Nyquist frequency) spans
    `span_dwells` output dwells on each side of its centre; its group delay is removed
    exactly (the centre tap is aligned with every output sample) and every
    `oversampling`-th sample is kept. Away from the start the output is the ideal FID
    band-limited to the spectral width; at the start the filter straddles the onset,
    so the first point loses about half its amplitude and the next ones ring, within
    about `span_dwells` points. Both numbers are stated assumptions: vendors do not
    publish their filters, and their group delays run from a few to some seventy
    points. The receiver's noise passes the same filter with no onset (it was there
    before the acquisition), so it rolls off toward the edges of the spectrum.

    With `span_dwells` None the receiver has no filter on its grid: the oversampled record
    is cropped to the band's middle in its spectrum (`crop`), the way a Siemens file's
    twofold oversampling is taken off when it is read. That is the ideal low-pass, periodic
    over the record: the first point holds about three quarters of its amplitude, the next
    ones ring by a few percent, falling off as one over their number, the record's last
    points ring the same way ahead of the wrap, and noise stays white.

    Args:
        oversampling: Receiver samples per spectral dwell.
        span_dwells: Half length of the filter in spectral dwells, None for the crop.
    """

    oversampling: int = 8
    span_dwells: int = 8

    #**********#
    #   grid   #
    #**********#
    def grid(self, npoints, dwell_s):
        """The (npoints, dwell_s) of the receiver's own grid behind an output grid: the
        output's span plus the filter's half length, at the oversampled rate; the whole
        oversampled record for the crop."""
        if self.span_dwells is None:
            return npoints * self.oversampling, dwell_s / self.oversampling
        half = self.oversampling * self.span_dwells
        return (npoints - 1) * self.oversampling + half + 1, dwell_s / self.oversampling

    #**********#
    #   taps   #
    #**********#
    @property
    def taps(self):
        """The filter on the receiver's grid: a Hamming windowed sinc cut at the output
        Nyquist frequency, unit gain at DC."""
        return signal.firwin(2 * self.oversampling * self.span_dwells + 1, 1.0 / self.oversampling,
                             window="hamming")

    #***********#
    #   noise   #
    #***********#
    def noise_points(self, npoints):
        """The white samples on the receiver's grid behind `npoints` of filtered noise:
        the filter's full length around every output point."""
        if self.span_dwells is None:
            return npoints * self.oversampling
        return (npoints - 1) * self.oversampling + 2 * self.oversampling * self.span_dwells + 1

    def colour(self, white):
        """White noise on the receiver's grid (time last, `noise_points` long), filtered
        and decimated."""
        if self.span_dwells is None:
            return self.crop(white)
        taps = self.taps.reshape((1,) * (white.ndim - 1) + (-1,))
        filtered = signal.fftconvolve(white, taps, mode="valid", axes=-1)
        return filtered[..., ::self.oversampling].astype(np.complex64)

    def power(self, fractions):
        """The power white noise keeps after the filter and the decimation at `fractions` of
        the output band from its centre: the filter's power response summed over the
        oversampled band's aliases that fold onto each output frequency."""
        fractions = np.asarray(fractions, dtype=np.float64)
        if self.span_dwells is None:
            return np.ones_like(fractions)
        count = 1 << 14
        response = np.fft.fftshift(np.abs(np.fft.fft(self.taps, count)) ** 2)
        grid = np.fft.fftshift(np.fft.fftfreq(count))
        return sum(np.interp(np.mod((fractions + k) / self.oversampling + 0.5, 1.0) - 0.5, grid,
                             response) for k in range(self.oversampling))

    #**************#
    #   decimate   #
    #**************#
    def decimate(self, fid, npoints):
        """Filter a FID on the receiver's grid and keep the `npoints` output samples,
        the group delay removed."""
        if self.span_dwells is None:
            return self.crop(fid)
        half = self.oversampling * self.span_dwells
        filtered = np.convolve(fid, self.taps)[half::self.oversampling][:npoints]
        return filtered.astype(np.complex64)

    #**********#
    #   crop   #
    #**********#
    def crop(self, samples):
        """Samples on the receiver's grid (time last) with the middle of their spectrum kept,
        one sample in `oversampling` left, unit gain in the band."""
        n = samples.shape[-1] // self.oversampling
        low = samples.shape[-1] // 2 - n // 2
        spectrum = np.fft.fftshift(np.fft.fft(samples, axis=-1), axes=-1)[..., low:low + n]
        return (np.fft.ifft(np.fft.ifftshift(spectrum, axes=-1), axis=-1)
                / self.oversampling).astype(np.complex64)


#****************************#
#   the vendors' receivers   #
#****************************#
# The receiver filters raw data show (scan.calibrate ReceiverReading, the transients' tails): GE's
# MR750 decimates through a Hamming-windowed sinc of four output dwells a side (Big GABA's GE
# files). A Siemens file holds twice the band, and reading it keeps the spectrum's middle
# (io.siemens read_twix): every Siemens preset plays that crop. A scanner not listed plays no
# filter (stated).
RECEIVERS = {"ge_mr750_3t": Receiver(oversampling=8, span_dwells=4),
             **{name: Receiver(oversampling=2, span_dwells=None)
                for name in PRESETS if name.startswith("siemens_")}}

