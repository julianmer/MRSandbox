####################################################################################################
#                                           calibrate.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 19/09/26                                                                                #
#                                                                                                  #
# Purpose: A scanner's own data in, a calibration record out (scan.calibrations): the              #
#          single-transient signal to noise ratio and the noise level that reproduces it, the      #
#          averaged spectrum's NAA width and creatine, the residual water, the receiver delay,     #
#          the leaked water and the eddy transient, the receiver's filter, the channels' noise     #
#          covariance, the macromolecules' level off the 0.9 ppm peak, a phantom's T2, the tissue  #
#          water's and a metabolite's T2 off echo time series, a metabolite's diffusivity off a    #
#          b-value series, a task's effects over a functional run, and a gradient's response.      #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import dataclasses
import datetime
import functools

import numpy as np
import scipy.optimize
from keras import ops

from mrsandbox.database.nuclei import GAMMA_MHZ_PER_T
from mrsandbox.hardware.receiver import Receiver
from mrsandbox.params.values import Tissues
from mrsandbox.phantom.macromolecules import _echo_time_s
from mrsandbox.phantom.solution import Phantom
from mrsandbox.scan.calibrations import TWIN_VERSION, Calibration
from mrsandbox.scan.multiplex import run_tracks
from mrsandbox.scan.voxel import noise_scale

# what a NIfTI-MRS header says of the scanner, coil, and sequence
HEADER = ("Manufacturer", "ManufacturersModelName", "SoftwareVersions", "ReceiveCoilName",
          "SequenceName", "ProtocolName", "EchoTime", "RepetitionTime")

# the apodization of the record's reading (scan.calibrations, the measure) and the NAA singlet
APODIZATION_HZ, NAA_PPM, WATER_PPM = 10.0, 2.008, 4.65
# the lines a noise reading is taken on: where the line lies with the carrier on water, and how far
# from there it is looked for (a phantom's water moves with its temperature)
LINES = {"NAA": (NAA_PPM, 0.05), "water": (WATER_PPM, 0.4)}
# the second reading of the noise: the plain single-transient NAA SNR follows the in vivo line,
# the apodized one the broad signal under the singlet; they err in opposite directions and each
# gives a sigma
APODIZED = ("the same single-transient NAA SNR after a 10 Hz exponential apodization of data and "
            "simulation alike")


#**********#
#   hold   #
#**********#
def _hold(truth, held):
    """A realized truth with the leaves of `held` {path: value} set to those values, as
    drawn: a twin at the acquisition's own readings."""
    for leaf, value in (held or {}).items():
        branch, _, key = leaf.rpartition(".")
        dict.__setitem__(functools.reduce(lambda node, part: node[part], branch.split("."),
                                          truth), key, float(value))
    return truth


# the twin the readers invert through stands at one stated profile: the leaves the readers read
# off data are held here and a leaf drawn from the pooled rows draws its literature where it has
# one, so a reading depends on the physics and the data alone, never on the pooled readings
# before it; the run's leaves, read straight off the transients' tracks and never through the
# twin, it plays as the scan does, so the run the readings take off is the run the scan adds
STATED = {"noise.sigma": 0.0, "acquisition.delay_s": 0.0, "acquisition.eddy_transient_rad": 0.0,
          "oov.fraction": 0.0, "water.adjusted_residual": 0.0}


def _stated(voxel, seed, held=None):
    """One drawn subject of `voxel` at the stated profile (STATED, the pooled rows given way to
    the literature but the run's, the operator's own values kept), `held` {path: value} the
    acquisition's own readings on top of it."""
    params = voxel.scan.params
    literature = {path: "literature" for path, leaf in params.sources().items()
                  if not path.startswith("run.") and leaf.chosen in ("pooled", "mixed")
                  and leaf.literature is not None}
    return _hold(params.select(**literature).sample(seed), {**STATED, **(held or {})})


#*********#
#   run   #
#*********#
def _run(voxel, truth, seed, frames, excitations, npoints, dwell_s, tr_s):
    """The blur the run lays on the twin's clean FID, (npoints,) complex, for data of `frames`
    stored transients each summing `excitations`: every excitation's tracks (run_tracks, the
    truth's run leaves at `seed`, every `tr_s`) a factor on the FID, each stored transient's mean
    frequency and phase taken out as the readers register them (a stored transient's own
    excitations stay unregistered, as the scanner summed them), the run's mean factor; a run with
    no TR stated, in the file or the twin's sequence, has no clock: none is played (1)."""
    if tr_s is None:
        return 1.0
    total = frames * excitations
    (freq_hz, phase_rad, amplitude, broaden_hz), *_ = run_tracks(
        truth, total, tr_s, total, seed, lambda: voxel.fractions.csf)
    t = np.arange(npoints) * dwell_s
    factors = (amplitude[:, None] * np.exp(-np.pi * broaden_hz[:, None] * t)
               * np.exp(1j * (2.0 * np.pi * freq_hz[:, None] * t + phase_rad[:, None])))
    shift = freq_hz.reshape(frames, excitations).mean(axis=1)
    turn = np.angle(np.exp(1j * phase_rad).reshape(frames, excitations).mean(axis=1))
    registered = np.exp(-1j * (2.0 * np.pi * shift[:, None] * t + turn[:, None]))
    return (factors.reshape(frames, excitations, npoints) * registered[:, None]).mean(axis=(0, 1))


#*************#
#   combine   #
#*************#
def _combined(data, noise=None, like=None, dwell_s=None, f0_mhz=None):
    """(npoints, coils, transients) raw FIDs to (npoints, transients): the channels
    whitened by the noise of the FIDs' last eighth, or of `noise`, (samples, coils)
    measured with the RF off, where the FIDs still ring at their end (a phantom's
    unsuppressed water), and combined with the first singular vector of the mean transient,
    the transients turned onto one another for that estimate. The combined noise has unit
    variance per complex point. A phase cycle left in the stored transients (GE P-files
    alternate by a half turn, a cycled sequence steps by quarter turns) is undone, in
    quarter turns; phase jitter stays as it is. Each transient's phase is read against the
    sum of those before it, then twice against the sum of all the others, on the
    metabolites, 1.8 to 4.2 ppm of the first 200 ms (the carrier on water, either way
    round; a residual water sits at a phase of its own in every transient, and against the
    first transient alone a weak line misleads), where `dwell_s` and `f0_mhz` are given,
    else on the start as a whole. `like`, another file of the same voxel and coils, lends
    its whitening and weights: a water reference of a few transients cannot carry its
    own."""
    x = np.asarray(data)
    n, coils, _ = x.shape
    source = x if like is None else np.asarray(like)
    quiet = (np.moveaxis(source[-n // 8:], 1, -1).reshape(-1, coils) if noise is None
             else np.asarray(noise))
    covariance = np.atleast_2d(np.cov(quiet.T))
    whitening = np.linalg.inv(np.linalg.cholesky(covariance))

    def turned(w):
        """(the phase of each transient, the mean of the transients' starts so turned)."""
        if dwell_s is None or f0_mhz is None:
            s = w[:64]
        else:
            m = min(n, int(round(0.2 / dwell_s)))
            ppm = np.fft.fftshift(np.fft.fftfreq(m, dwell_s)) / f0_mhz
            band = ((np.abs(ppm - (3.0 - WATER_PPM)) < 1.2)
                    | (np.abs(ppm + (3.0 - WATER_PPM)) < 1.2))
            s = np.fft.fftshift(np.fft.fft(w[:m], axis=0), axes=0)[band]
        phases, total = np.zeros(s.shape[2]), s[:, :, 0].copy()
        for k in range(1, s.shape[2]):
            phases[k] = np.angle(np.einsum("nc,nc", np.conj(total), s[:, :, k]))
            total = total + s[:, :, k] * np.exp(-1j * phases[k])
        for _ in range(2):
            a = s * np.exp(-1j * phases)
            phases = phases + np.angle(np.einsum("ncs,ncs->s",
                                                 np.conj(a.sum(axis=2)[:, :, None] - a), a))
        return phases, (s * np.exp(-1j * phases)).mean(axis=2)

    white = np.einsum("ck,nks->ncs", whitening, x)
    phases, aligned = turned(white)
    if like is not None:
        _, aligned = turned(np.einsum("ck,nks->ncs", whitening, source))
    weights = np.conj(np.linalg.svd(aligned, full_matrices=False)[2][0])
    turns = np.round(phases / (np.pi / 2))
    return np.einsum("c,ncs->ns", weights, white * np.exp(-0.5j * np.pi * turns))


def _axis(fid, dwell_s, f0_mhz, carrier_ppm):
    """(sign, spectrum, hertz) of a FID whose carrier sits at `carrier_ppm`: the spectrum
    sixteenfold zero filled, and the sign +1 where it holds NAA the engine's way round
    (ppm = carrier + hertz / f0), -1 where the axis runs the other way (a file stored as
    the conjugate of the engine's convention)."""
    n = fid.shape[0]
    spectrum = np.fft.fftshift(np.fft.fft(np.asarray(fid), 16 * n))
    hz = np.fft.fftshift(np.fft.fftfreq(16 * n, dwell_s))
    sign = max((1.0, -1.0), key=lambda s: np.abs(
        spectrum[np.abs(carrier_ppm + s * hz / f0_mhz - NAA_PPM) < 0.15]).max())
    return sign, spectrum, hz


#****************#
#   registered   #
#****************#
def _registered(fids, dwell_s, f0_mhz, span_s=0.2):
    """(npoints, transients) FIDs, the carrier on water, turned onto their mean: each
    transient's frequency and phase fitted on the metabolites, 1.8 to 4.2 ppm of the FIDs'
    first `span_s` (the rest is mostly noise, which a trial frequency twists), by least
    squares (spectral registration, Near et al. 2015, Magn Reson Med 73:44). The readings of
    the line and the noise then hold the scanner's own, and the run's drift and jitter are
    left to the run's settings, which play them."""
    n = min(fids.shape[0], int(round(span_s / dwell_s)))
    t = np.arange(fids.shape[0]) * dwell_s
    sign, _, _ = _axis(fids.mean(axis=1), dwell_s, f0_mhz, WATER_PPM)
    hz = np.fft.fftshift(np.fft.fftfreq(n, dwell_s))
    band = np.abs(WATER_PPM + sign * hz / f0_mhz - 3.0) < 1.2
    mean = np.fft.fftshift(np.fft.fft(fids[:n].mean(axis=1)))[band]
    turned = []
    for fid in fids.T:
        def rest(p, fid=fid):
            d = np.fft.fft(fid[:n] * np.exp(-2j * np.pi * p[0] * t[:n] - 1j * p[1]))
            d = np.fft.fftshift(d)[band] - mean
            return np.concatenate([d.real, d.imag])

        shift, phase = scipy.optimize.least_squares(rest, [0.0, 0.0], x_scale="jac").x
        turned.append(fid * np.exp(-2j * np.pi * shift * t - 1j * phase))
    return np.stack(turned, axis=1)


def _lines(fid, dwell_s, f0_mhz, carrier_ppm):
    """The complex values of the NAA, creatine and water peaks of a FID whose carrier sits
    at `carrier_ppm`, each the mean over the bins within 1.5 Hz of its maximum on a
    sixteenfold zero-filled spectrum (one bin's value swings by degrees with where the
    bins fall on the line, which is a hundred microseconds of delay), and their
    places in hertz the ppm way round: {name: (value, hertz)}. The axis is the one of
    the two that holds NAA (`_axis`); a FID whose axis runs the other way has its values
    conjugated, so every phase reads in the engine's convention, a twin's included."""
    sign, spectrum, hz = _axis(fid, dwell_s, f0_mhz, carrier_ppm)
    ppm = carrier_ppm + sign * hz / f0_mhz
    found = {}
    for name, at in (("NAA", NAA_PPM), ("Cr", 3.03), ("water", WATER_PPM)):
        inside = np.flatnonzero(np.abs(ppm - at) < 0.08)
        k = inside[np.abs(spectrum[inside]).argmax()]
        near = np.abs(ppm - ppm[k]) * f0_mhz < 1.5
        value = complex(spectrum[near].mean())
        found[name] = (value if sign > 0 else np.conj(value), float(ppm[k] * f0_mhz))
    return found


def _exponentials(fid, dwell_s, order=20):
    """The complex exponentials in a FID's start, the state space way of HLSVD (Kung's
    Hankel SVD): (frequencies in Hz, dampings in 1/s, complex amplitudes at t = 0) of
    `order` components fitted to the whole of `fid` in a Hankel matrix of half its length's
    rows; the residual water records are read with it."""
    x = np.asarray(fid, dtype=np.complex128)
    n = x.size
    m = n // 2
    hankel = np.lib.stride_tricks.sliding_window_view(x, n - m + 1)[:m]
    u = np.linalg.svd(hankel, full_matrices=False)[0][:, :order]
    poles = np.linalg.eigvals(np.linalg.pinv(u[:-1]) @ u[1:])
    poles = poles[np.abs(poles) > 0.0]
    # a growing pole's column is held at its end, where it is largest: taken from t = 0 it
    # spans more decades than the least squares carry
    grown = np.outer(np.arange(n), np.log(poles))
    top = grown.real.max(axis=0)
    amplitudes = np.linalg.lstsq(np.exp(grown - top), x, rcond=None)[0] * np.exp(-top)
    return (np.angle(poles) / (2.0 * np.pi * dwell_s), np.log(np.abs(poles)) / dwell_s, amplitudes)


# the eddy transient's measure: the phase this long after the first sample, beyond the straight
# line through the phase over this window, where a transient has died and the water's own
# phase runs straight
EDDY_AT_S, EDDY_LINE_S = 0.005, (0.02, 0.06)


def _eddy_transient(phase, dwell_s):
    """The eddy phase transient at the start of an unwrapped phase in radians: its value
    EDDY_AT_S after the first sample beyond the line fitted through it over EDDY_LINE_S.
    The engine plays its transient scaled so that this measure of it is the leaf, whatever
    the transient's time constant, so a twin reads what its record read."""
    t = np.arange(phase.size) * dwell_s
    a, b = (int(round(s / dwell_s)) for s in EDDY_LINE_S)
    slope, intercept = np.polyfit(t[a:b], phase[a:b], 1)
    return float(phase[int(round(EDDY_AT_S / dwell_s))] - (slope * EDDY_AT_S + intercept))


def _raw(source, water=False, numbered=False):
    """A NIfTI-MRS file (a path or a loaded image) as ((npoints, coils, transients),
    dwell_s, f0_mhz, header); the transients are needed apart. A run that interleaves
    unsuppressed water transients with its own (ds005917 stores one every 16th), found as
    the transients whose start stands far above the median, gives its suppressed
    transients, or with `water` the interleaved water, the run's own reference (none: no
    transient). With `numbered`, the transients' places in the run come fifth."""
    import json

    import nibabel as nib

    image = (nib.load(str(source))
             if isinstance(source, (str, bytes)) or hasattr(source, "__fspath__") else source)
    extension = json.loads(image.header.extensions[0].get_content())
    tags = [extension.get(f"dim_{k}") for k in (5, 6, 7)]
    data = np.asarray(image.dataobj)
    if data.shape[:3] != (1, 1, 1):
        raise ValueError("a single voxel is needed, not a lattice")
    data = data[0, 0, 0].reshape(data.shape[3:] + (1,) * (4 - (data.ndim - 3)))
    if "DIM_DYN" not in tags:
        raise ValueError("the transients are needed apart (DIM_DYN); averaged data do not serve")
    order = [0] + [1 + tags.index(tag) if tag in tags else None for tag in ("DIM_COIL", "DIM_DYN")]
    if order[1] is None:
        data, order[1] = data[..., None], data.ndim
    rest = [axis for axis in range(1, data.ndim) if axis not in order[1:]]
    if any(data.shape[axis] > 1 for axis in rest):
        raise ValueError("only coils and transients are read; select the other dimension first")
    x = np.transpose(data, order + rest).reshape(data.shape[0], data.shape[order[1]],
                                                 data.shape[order[2]])
    start = np.abs(x[:8]).mean(axis=(0, 1))
    loud = start > 20.0 * np.median(start)
    kept = loud if water else ~loud
    header = {key: extension[key] for key in HEADER if extension.get(key) not in (None, "")}
    read = (x[:, :, kept], float(image.header["pixdim"][4]),
            float(extension["SpectrometerFrequency"][0]), header)
    return read + (np.flatnonzero(kept),) if numbered else read


#*************#
#   scanner   #
#*************#
def _scanner(header, f0_mhz):
    """The scanner a reading's record names: what the file's header says, the field its
    frequency gives."""
    return {"vendor": str(header.get("Manufacturer", "")).lower() or None,
            "model": header.get("ManufacturersModelName"),
            "software": header.get("SoftwareVersions"),
            "field_t": round(f0_mhz / GAMMA_MHZ_PER_T["1H"], 2)}


#**********#
#   read   #
#**********#
def _spectrum(fid, dwell_s, ppm_of, fill=4, apodization_hz=2.0):
    """The real spectrum of a FID phased on the NAA singlet and referenced to it, as
    (ppm ascending, real): zero filled `fill` times, lightly apodized; `ppm_of` maps
    hertz to ppm and the sign of the frequency axis is the one that holds NAA."""
    n = fid.shape[0]
    padded = np.concatenate([np.asarray(fid)
                             * np.exp(-np.pi * apodization_hz * np.arange(n) * dwell_s),
                             np.zeros((fill - 1) * n, dtype=np.complex128)])
    spectrum = np.fft.fftshift(np.fft.fft(padded))
    hz = np.fft.fftshift(np.fft.fftfreq(fill * n, dwell_s))
    ppm = max((ppm_of(sign * hz) for sign in (1.0, -1.0)),
              key=lambda axis: np.abs(spectrum[np.abs(axis - NAA_PPM) < 0.15]).max())
    peak = np.argmax(np.abs(spectrum) * (np.abs(ppm - NAA_PPM) < 0.15))
    real = (spectrum * np.exp(-1j * np.angle(spectrum[peak]))).real
    order = np.argsort(ppm - (ppm[peak] - NAA_PPM))
    return (ppm - (ppm[peak] - NAA_PPM))[order], real[order]


def _echo_top(parts, dwell_s):
    """The echo top of water line parts [((freqs, amps, lw_hz, gauss_hz), tissue)] as the
    twin's FID would show it over points 2 to 8, where each part has decayed at its own
    width (the lineshape the parts share cancels in a series' ratios)."""
    t = np.arange(2, 8) * dwell_s
    return abs(sum(complex(np.sum(np.asarray(ops.convert_to_numpy(amps))))
                   * float(np.mean(np.exp(-np.pi * lw * t))) for (_, amps, lw, _), _ in parts))


def _shape(ppm, real, f0_mhz):
    """What a spectrum says without a fit: the NAA singlet's full width at half maximum
    over the level at 1.6 ppm (hertz), not a number where the line does not fall to half
    its height on both sides within 0.12 ppm (broader than that, or lost in noise), and the
    height of the 3.03 ppm creatine singlet over NAA's."""
    near = np.abs(ppm - NAA_PPM) < 0.12
    x, y = ppm[near], real[near]
    top = int(np.argmax(y))
    half = (np.median(real[np.abs(ppm - 1.6) < 0.1])
            + 0.5 * (y[top] - np.median(real[np.abs(ppm - 1.6) < 0.1])))
    creatine = real[np.abs(ppm - 3.03) < 0.04].max() / real[np.abs(ppm - NAA_PPM) < 0.04].max()
    if not ((y[:top] < half).any() and (y[top + 1:] < half).any()):
        return float("nan"), float(creatine)
    left = top - int(np.argmax(y[top::-1] < half))
    right = top + int(np.argmax(y[top:] < half))
    low = np.interp(half, [y[left], y[left + 1]], [x[left], x[left + 1]])
    high = np.interp(half, [y[right], y[right - 1]], [x[right], x[right - 1]])
    return float((high - low) * f0_mhz), float(creatine)


#**************************************************************************************************#
#                                        Class NoiseReading                                        #
#**************************************************************************************************#
#                                                                                                  #
# The single-transient NAA signal to noise ratio of one raw acquisition, and what it was read off. #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass(frozen=True)
class NoiseReading:
    """The single-transient signal to noise ratio of one raw acquisition, on the NAA
    singlet in vivo or on the water line of a phantom, and what it was read off.

    The data are NIfTI-MRS with the coils and the transients apart (spec2nii writes it
    from TWIX, P-files, and data/list alike: `spec2nii twix -e image`, `spec2nii ge`,
    `spec2nii philips_dl`). The channels are whitened by the noise of the FIDs' last
    eighth and combined with the first singular vector of the mean transient's start, and
    in vivo the transients are registered on the metabolites (`_registered`); nothing else
    is done to the data, no fit of a model enters (scan.calibrations, the measure).
    Averaged or combined data do not serve: a stored sum of excitations is not their
    ideal sum, so `excitations` is for a sequence whose unit is more than one shot
    (SPECIAL's pair) and for nothing else.

    A phantom has no NAA to speak of in one transient but all the water one could want:
    `line="water"` reads the unsuppressed water line, against a twin that is a
    phantom.Phantom with phantom.Unsuppressed water. Its FIDs ring to their end, so
    the noise comes from `noise`, the scanner's own noise samples (the NOI vectors of a
    data/list export, the noise label of lab/raw: io.philips), taken with the same
    receiver settings: whitened by them the floor is known and not measured. The
    record names the load; it is the receive chain's number with a phantom in the coil,
    a lower bound for a head (a phantom loads the coil less).

    Args:
        snr, snr_apodized: The plain reading and the one under the 10 Hz apodization.
        naa_ppm: Where the line was found, against water at 4.65 ppm on resonance.
        transients, coils, npoints, bandwidth_hz, f0_mhz: What the data held.
        excitations: Excitations behind one stored transient.
        header: What the file says of the scanner, coil, and sequence.
        line: The line the reading was taken on, "NAA" or "water".
    """

    snr: float
    snr_apodized: float
    naa_ppm: float
    transients: int
    coils: int
    npoints: int
    bandwidth_hz: float
    f0_mhz: float
    excitations: int
    header: dict
    line: str = "NAA"

    #*****************#
    #   from arrays   #
    #*****************#
    @classmethod
    def from_arrays(cls, data, dwell_s, f0_mhz, header=None, excitations=1, line="NAA", noise=None):
        """Read raw FIDs, (npoints, coils, transients) complex, as they were stored (an
        oversampled receiver band is left as it is); `noise` is (samples, coils) of the
        receiver with the RF off, sampled and scaled as the FIDs are."""
        x = np.asarray(data)
        n, coils, transients = x.shape
        # the consensus SNR: the real peak height over the standard deviation of a signal-free
        # stretch after a linear detrend (Near et al. 2021), phased on the transients' mean, the
        # median over transients. The floor is measured once, plain, where it is flat; under
        # the apodization it is that floor times the root of the window's mean square, as for
        # white noise and as the simulation has it: measured there, the broadened lines' feet
        # and the edge of a cropped band would count as noise.
        fids = _combined(x, noise, dwell_s=dwell_s, f0_mhz=f0_mhz)
        # registered on the metabolites in vivo; a phantom's water line has none to register on
        fids = _registered(fids, dwell_s, f0_mhz) if line == "NAA" else fids
        center = LINES[line][0]
        window = np.exp(-np.pi * APODIZATION_HZ * np.arange(n) * dwell_s)
        hz = np.fft.fftshift(np.fft.fftfreq(n, dwell_s))
        # a phantom's water line is as narrow as the grid and has no sure phase at its top: it is
        # found and phased under the apodization, here and on the twin
        mean = np.fft.fftshift(np.fft.fft(fids.mean(axis=1) * (window if line == "water" else 1.0)))
        # the sign of the frequency axis differs between conventions: the side with the line
        # wins, as for `_axis` (a line's prominence over its surroundings misleads where a
        # water foot or a weak line sits under it); a phantom's water line sits on either
        ppm = max((WATER_PPM + sign * hz / f0_mhz for sign in (1.0, -1.0)),
                  key=lambda axis: np.abs(mean[np.abs(axis - center) < 0.15]).max())
        peak = np.argmax(np.abs(mean) * (np.abs(ppm - center) < 0.15))
        phase = np.exp(-1j * np.angle(mean[peak]))
        quiet, near = (ppm > -4.0) & (ppm < -1.0), np.abs(ppm - ppm[peak]) < 0.05
        # the floor is read on the signal-free stretch upfield, which a narrow band does not reach
        if noise is None and quiet.sum() < 16:
            raise ValueError(f"a band of {1.0 / dwell_s:.0f} Hz at {f0_mhz:.1f} MHz reaches "
                             f"{ppm.min():.2f} ppm upfield, short of the -4 to -1 ppm the noise "
                             "floor is read on: give the receiver's own noise samples (`noise`)")
        spectra = (np.fft.fftshift(np.fft.fft(fids, axis=0), axes=0) * phase).real
        broad = (np.fft.fftshift(np.fft.fft(fids * window[:, None], axis=0), axes=0) * phase).real
        # whitened by the scanner's own noise the floor is known: unit variance per complex FID
        # point, half of it in the real part
        floors = np.full(transients, np.sqrt(n / 2.0)) if noise is not None else np.array(
            [(real[quiet] - np.polyval(np.polyfit(ppm[quiet], real[quiet], 1), ppm[quiet])).std()
             for real in spectra.T])
        # a transient's own highest point near the line reads high where the noise is near the
        # line's height: registered transients are read where their mean has its top (a
        # phantom's water line, not registered, towers over its noise)
        top = np.flatnonzero(near)[np.argmax(spectra[near].mean(axis=1))]
        plain = float(np.median((spectra[near].max(axis=0) if line == "water" else spectra[top])
                                / floors))
        apodized = float(np.median(broad[near].max(axis=0)
                                   / (floors * np.sqrt((window ** 2).mean()))))
        return cls(snr=plain, snr_apodized=apodized, naa_ppm=float(ppm[peak]),
                   transients=transients, coils=coils, npoints=n, bandwidth_hz=1.0 / dwell_s,
                   f0_mhz=float(f0_mhz), excitations=int(excitations), header=dict(header or {}),
                   line=line)

    #****************#
    #   from nifti   #
    #****************#
    @classmethod
    def from_nifti(cls, source, excitations=1):
        """Read a NIfTI-MRS file (a path, or a loaded image) with DIM_COIL and DIM_DYN."""
        x, dwell_s, f0_mhz, header = _raw(source)
        return cls.from_arrays(x, dwell_s, f0_mhz, header=header, excitations=excitations)

    #***********#
    #   sigma   #
    #***********#
    def sigma(self, voxel, seeds=12, held=None):
        """The reference noise level (the noise.sigma leaf) at which `voxel`, a Voxel of a
        scan set up as the acquisition was (field, sequence, timings, place, size),
        reproduces the reading: (plain, apodized), each the median over `seeds` drawn
        subjects. Nothing is drawn for the noise: white noise of sigma per real FID point
        leaves sigma times the root of the summed squared window in the real spectrum.
        `held` {leaf: value} holds the twin's leaves at the values read off the same data
        (the width, SpectrumReading; the residual water, delay and eddy transient,
        WaterReading): a line's height goes with its width and with the residual's wing
        under it, so a twin at the acquisition's own readings reads its noise, where one
        drawn from the population's ranges reads it only as well as this run is typical."""
        dwell_s = 1.0 / self.bandwidth_hz
        window = np.exp(-np.pi * APODIZATION_HZ * np.arange(self.npoints) * dwell_s)
        ppm = np.fft.fftshift(np.fft.fftfreq(self.npoints, dwell_s)) / voxel._f0_mhz()
        scale = voxel.noise_place() * noise_scale(voxel.volume_ml, voxel.scan.engine.b0_t, dwell_s,
                                                  self.excitations)
        tr_s = self.header.get("RepetitionTime") or voxel.scan.sequence.tr_s
        found = []
        for seed in range(seeds):
            truth = _stated(voxel, seed, held)
            _, fid = voxel._clean_fid(truth, self.npoints, dwell_s)
            fid = np.asarray(fid) * _run(voxel, truth, seed, self.transients, self.excitations,
                                         self.npoints, dwell_s, tr_s)
            row = []
            near = np.abs(ppm - LINES[self.line][0]) < LINES[self.line][1]
            # phased at the line's top as the data are, a phantom's water line under the apodization
            top = np.fft.fftshift(np.fft.fft(np.asarray(fid)
                                             * (window if self.line == "water" else 1.0)))
            phase = np.exp(-1j * np.angle(top[near][np.argmax(np.abs(top[near]))]))
            for apodization, measured in ((np.ones(self.npoints), self.snr),
                                          (window, self.snr_apodized)):
                height = (np.fft.fftshift(np.fft.fft(np.asarray(fid) * apodization))
                          * phase).real[near].max()
                row.append(height / (measured * np.sqrt((apodization ** 2).sum()) * scale))
            found.append(row)
        plain, apodized = np.median(np.array(found), axis=0)
        return float(plain), float(apodized)

    #************#
    #   record   #
    #************#
    def record(self, voxel, dataset, presets=(), citation=None, url=None, seeds=12, held=None):
        """The Calibration of noise.sigma this reading makes with `voxel` as its virtual
        twin: the value is the apodized reading's, the prior a quarter either side of it
        (one acquisition has no spread of its own; stated), the conditions the file's and
        the twin's; `held` as for `sigma`, kept with the reading."""
        plain, apodized = self.sigma(voxel, seeds, held)
        sequence = voxel.scan.sequence
        return Calibration(
            leaf="noise.sigma", value=round(apodized, 2),
            prior=(round(0.75 * apodized, 2), round(1.25 * apodized, 2)),
            measured={"statistic": f"single-transient {self.line} SNR "
                                   "(scan.calibrate.NoiseReading)",
                      "median": round(self.snr, 1), "implied_value": round(plain, 2),
                      "naa_found_at_ppm": round(self.naa_ppm, 3),
                      "apodized": {"statistic": APODIZED, "median": round(self.snr_apodized, 1),
                                   "implied_value": round(apodized, 2)},
                      "twin_held_at": dict(held or {}), "twin": TWIN_VERSION},
            source={"dataset": dataset, "citation": citation, "url": url},
            scanner=_scanner(self.header, self.f0_mhz),
            coil={"channels": (self.coils,), "name": self.header.get("ReceiveCoilName")},
            sequence={"name": self.header.get("SequenceName") or type(sequence).__name__,
                      "family": type(sequence).__name__, "te_s": self.header.get("EchoTime"),
                      "tr_s": self.header.get("RepetitionTime"),
                      "simulated_as": type(sequence).__name__},
            acquisition={"npoints": self.npoints, "bandwidth_hz": self.bandwidth_hz,
                         "transients": self.transients, "measured_on": self.excitations},
            voxel={**({"load": voxel.scan.brain.name}
                      if isinstance(voxel.scan.brain, Phantom) else {}),
                   "size_mm": voxel.size_mm, "simulated_brain": voxel.scan.brain.name,
                   "simulated_position_mm": tuple(voxel.position_mm)},
            processing="NIfTI-MRS, noise-whitened SVD coil combination, SNR per transient, median",
            date=datetime.date.today().strftime("%d/%m/%y"), presets=tuple(presets),
            note="one acquisition; made by scan.calibrate",
        )


#**************************************************************************************************#
#                                       Class SpectrumReading                                      #
#**************************************************************************************************#
#                                                                                                  #
# What the averaged spectrum of one raw acquisition says without a fit: linewidth and creatine.    #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass(frozen=True)
class SpectrumReading:
    """What the averaged spectrum of one raw acquisition says without a fit: the NAA
    singlet's width, and the 3.03 ppm creatine singlet's height against NAA's.

    The coils are combined and the transients registered as for the noise reading, then
    averaged: a drifting run does not widen the line, its drift is the run's own. The
    twin's spectrum is read the same way, noise off, its run played as the data hold it (the
    registered transients keep their excitations' jitter in amplitude and width, the scanner's
    own average also their drift and phase), so the two compare like for like:
    the width checks the lineshape prior (lineshape.gauss_hz), the ratio the creatine
    range (scan.calibrations CREATINE_THREE_DATASETS_3T).

    Args:
        naa_fwhm_hz: Full width at half maximum of the NAA singlet, under 2 Hz apodization.
        creatine_over_naa: Height of the 3.03 ppm singlet over the NAA singlet's.
        transients, coils, npoints, bandwidth_hz, f0_mhz: What the data held.
        header: What the file says of the scanner, coil, and sequence.
        excitations: How many excitations one stored transient sums (the scanner's own average
            sums them all): the twin plays the run's blur as the data hold it.
    """

    naa_fwhm_hz: float
    creatine_over_naa: float
    transients: int
    coils: int
    npoints: int
    bandwidth_hz: float
    f0_mhz: float
    header: dict
    excitations: int = 1

    #*****************#
    #   from arrays   #
    #*****************#
    @classmethod
    def from_arrays(cls, data, dwell_s, f0_mhz, header=None, excitations=1):
        """Read raw FIDs, (npoints, coils, transients) complex, the carrier on water."""
        x = np.asarray(data)
        ppm, real = _spectrum(_registered(_combined(x, dwell_s=dwell_s, f0_mhz=f0_mhz), dwell_s,
                                          f0_mhz).mean(axis=1), dwell_s,
                              lambda hz: WATER_PPM + hz / f0_mhz)
        width, creatine = _shape(ppm, real, f0_mhz)
        return cls(naa_fwhm_hz=width, creatine_over_naa=creatine, transients=x.shape[2],
                   coils=x.shape[1], npoints=x.shape[0], bandwidth_hz=1.0 / dwell_s,
                   f0_mhz=float(f0_mhz), header=dict(header or {}), excitations=int(excitations))

    @classmethod
    def from_nifti(cls, source, excitations=1):
        """Read a NIfTI-MRS file (a path, or a loaded image) with DIM_COIL and DIM_DYN."""
        x, dwell_s, f0_mhz, header = _raw(source)
        return cls.from_arrays(x, dwell_s, f0_mhz, header=header, excitations=excitations)

    #**********#
    #   twin   #
    #**********#
    def twin(self, voxel, seeds=12, gauss_hz=None):
        """The same two readings of `voxel`, the acquisition's virtual twin, noise off:
        {"naa_fwhm_hz": ..., "creatine_over_naa": ...}, each the median over `seeds`
        drawn subjects; `gauss_hz` holds the twin's Gaussian broadening at a value."""
        dwell_s, f0_mhz = 1.0 / self.bandwidth_hz, voxel._f0_mhz()
        tr_s = self.header.get("RepetitionTime") or voxel.scan.sequence.tr_s
        rows = []
        for seed in range(seeds):
            truth = _stated(voxel, seed)
            if gauss_hz is not None:
                # a realized leaf, as drawn
                dict.__setitem__(truth["lineshape"], "gauss_hz", float(gauss_hz))
            _, fid = voxel._clean_fid(truth, self.npoints, dwell_s)
            fid = np.asarray(fid) * _run(voxel, truth, seed, self.transients, self.excitations,
                                         self.npoints, dwell_s, tr_s)
            rows.append(_shape(*_spectrum(fid, dwell_s, lambda hz: hz / f0_mhz), f0_mhz))
        width, creatine = np.nanmedian(np.array(rows), axis=0)
        return {"naa_fwhm_hz": float(width), "creatine_over_naa": float(creatine)}

    #**************#
    #   creatine   #
    #**************#
    def total_creatine_mm(self, voxel, seeds=12):
        """The total creatine (mM) at which the twin would show the measured ratio: the
        twin's drawn median scaled by measured over simulated (the singlet's height is
        linear in it, NAA held)."""
        drawn = np.median([float(voxel.resolve(truth.conc.Cr))
                           + float(voxel.resolve(truth.conc.PCr))
                           for truth in (_stated(voxel, seed) for seed in range(seeds))])
        return float(drawn * self.creatine_over_naa / self.twin(voxel, seeds)["creatine_over_naa"])

    #************#
    #   record   #
    #************#
    def record(self, voxel, dataset, presets=(), citation=None, url=None, seeds=6):
        """The Calibration of lineshape.gauss_hz this reading makes with `voxel` as its
        virtual twin: the Gaussian broadening at which the twin's NAA singlet is as wide
        as the measured one, found by bisection (the twin's relaxation and sequence give
        the rest of the width), the prior a quarter either side (one acquisition has no
        spread of its own; stated). The shim of this scanner in this region of this
        subject: a number of the field, carried with its voxel's place. A line whose width
        could not be read gives a failed record."""
        unread = not np.isfinite(self.naa_fwhm_hz)
        low, high = 0.0, 0.0 if unread else 4.0 * self.naa_fwhm_hz
        for _ in range(10):
            middle = 0.5 * (low + high)
            low, high = ((middle, high)
                         if self.twin(voxel, seeds, middle)["naa_fwhm_hz"] < self.naa_fwhm_hz
                         else (low, middle))
        value = round(0.5 * (low + high), 2)
        bare = self.twin(voxel, seeds, 0.0)["naa_fwhm_hz"]
        sequence = voxel.scan.sequence
        return Calibration(
            leaf="lineshape.gauss_hz", value=value,
            prior=(round(0.75 * value, 2), round(1.25 * value, 2)),
            measured={"statistic": "full width at half maximum of the NAA singlet in the "
                                   "averaged, coil-combined spectrum under 2 Hz apodization, in "
                                   "Hz (scan.calibrate.SpectrumReading)",
                      "naa_fwhm_hz": None if unread else round(self.naa_fwhm_hz, 2),
                      "twin_without_broadening_hz": round(bare, 2), "twin": TWIN_VERSION},
            # the rule: a twin already as wide as the line without any broadening leaves the
            # bisection at its floor, and the line's width was not read
            failed=("the NAA line does not fall to half its height within 0.12 ppm on both "
                    "sides: its width was not read" if unread else
                    "" if bare < self.naa_fwhm_hz else
                    f"the twin without broadening ({bare:.1f} Hz) is already as wide as the "
                    f"measured line ({self.naa_fwhm_hz:.1f} Hz)"),
            source={"dataset": dataset, "citation": citation, "url": url},
            scanner=_scanner(self.header, self.f0_mhz),
            coil={"channels": (self.coils,), "name": self.header.get("ReceiveCoilName")},
            sequence={"name": self.header.get("SequenceName") or type(sequence).__name__,
                      "family": type(sequence).__name__, "te_s": self.header.get("EchoTime")},
            acquisition={"npoints": self.npoints, "bandwidth_hz": self.bandwidth_hz,
                         "transients": self.transients, "excitations": self.excitations,
                         "measured_on": "the average"},
            voxel={"size_mm": voxel.size_mm, "simulated_brain": voxel.scan.brain.name,
                   "simulated_position_mm": tuple(voxel.position_mm)},
            processing="NIfTI-MRS, noise-whitened SVD coil combination, the transients "
                       "registered to their mean and averaged (a drifting scanner does not "
                       "widen the line)",
            date=datetime.date.today().strftime("%d/%m/%y"), presets=tuple(presets),
            note="one acquisition; made by scan.calibrate",
        )


#**************************************************************************************************#
#                                      Class RelaxationReading                                     #
#**************************************************************************************************#
#                                                                                                  #
# The T2 of a phantom's singlets, read off their heights over a series of echo times.              #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass(frozen=True)
class RelaxationReading:
    """The T2 of a phantom's singlets, read off their heights over a series of echo times.

    A phantom's relaxation times are in no table (phantom.Phantom); its own scans give
    them. Each FID of the series, coils combined and transients averaged, is read as the
    other readings read a spectrum (phased on the NAA singlet and referenced to it, 2 Hz
    apodization), the height of every singlet taken at its place, and the T2 is the slope
    of the heights' logarithm against the echo time: two numbers per line from as many
    heights as there are echoes, no model of the spectrum. Singlets only: a coupled
    line's height swings with the echo time, and so does what lies under a singlet
    (glutamate under NAA, myo-inositol under choline), so choline's T2 is a bound and the
    other two are numbers. The T2 is the sequence's (a PRESS series carries its pulses'
    imperfections), as every published one is. In vitro: it sets a Phantom's t2_s, never
    a tissue leaf.

    Args:
        te_s: The echo times.
        heights: {line: heights over the echo times}, NAA's at the first echo being one.
        t2_s: {line: T2 in seconds}.
    """

    LINES = {"NAA": 2.008, "Cr": 3.03, "Cho": 3.19}

    te_s: tuple
    heights: dict
    t2_s: dict

    #*******************#
    #   from a series   #
    #*******************#
    @classmethod
    def from_series(cls, fids, dwell_s, f0_mhz, lines=None, water_ppm=WATER_PPM):
        """Read {echo time in seconds: FID (npoints,) complex}; `lines` is {name: ppm} of
        the singlets, `water_ppm` where the carrier sits (a cold phantom's water lies
        above 4.65 ppm)."""
        lines = dict(lines or cls.LINES)
        te_s = tuple(sorted(fids))
        heights = {name: [] for name in lines}
        for te in te_s:
            ppm, real = _spectrum(np.asarray(fids[te]), dwell_s, lambda hz: water_ppm + hz / f0_mhz)
            for name, at in lines.items():
                heights[name].append(real[np.abs(ppm - at) < 0.04].max())
        first = heights["NAA"][0] if "NAA" in heights else 1.0
        heights = {name: tuple(float(h / first) for h in values)
                   for name, values in heights.items()}
        t2_s = {name: float(-1.0 / np.polyfit(te_s, np.log(values), 1)[0])
                for name, values in heights.items()}
        return cls(te_s=te_s, heights=heights, t2_s=t2_s)


#**************************************************************************************************#
#                                     Class WaterSeriesReading                                     #
#**************************************************************************************************#
#                                                                                                  #
# The tissue water's T2 read off water references over the echo time, through the twin.            #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass(frozen=True)
class WaterSeriesReading:
    """The tissue water's T2 read off a series of water references over the echo time,
    through the twin.

    Each reference's echo top (the mean magnitude of the combined mean FID's points 2
    to 8) falls with the echo time. The series is one scale when the tops fall as one
    exponential (`misfit`) at a brain water's rate (`apparent_t2_s` inside PLAUSIBLE_S);
    otherwise the series carries a scale between its scans (a reconstruction, a transmit
    setting) and the reading refuses (`failed`). The water's decay is not the tissue's
    T2 alone: the CSF's share, its own T2 and its diffusion through the crushers, the
    tissue water's diffusion, the T1 over the repetition and the pulses' relaxation all
    lie in it, and all of them in the twin. So the tissue's T2 is the value at which the
    twin's water, played through the same designs at the data's voxel (its own tissue
    fractions), falls as the data's (`tissue_t2_s`): the drawn grey and white T2s scaled
    together (the data cannot part them; the table's ratio stays), the CSF's as drawn.

    Args:
        te_s: The echo times in seconds, ascending.
        tops: The echo tops over the first.
        apparent_t2_s: One exponential through the tops.
        misfit: The rms of the tops' logarithms about that exponential.
    """

    # a brain water's T2 at any field lies inside; a series decaying faster or slower
    # carries a scale between its scans
    PLAUSIBLE_S = (0.04, 0.2)
    MISFIT = 0.05
    # the factors on the drawn T2 the twin is searched over
    BOUNDS = (0.3, 3.0)

    te_s: tuple
    tops: tuple
    apparent_t2_s: float
    misfit: float
    transients: tuple
    npoints: int
    coils: int
    dwell_s: float
    f0_mhz: float
    header: dict

    #*******************#
    #   from a series   #
    #*******************#
    @classmethod
    def from_arrays(cls, series, dwell_s, f0_mhz, header=None):
        """Read {echo time in seconds: (npoints, coils, transients)} water references of
        one voxel."""
        te_s = tuple(sorted(series))
        first = np.asarray(series[te_s[0]])
        # one whitening and one set of weights for the series, the first reference's: each
        # reference's own tail would put a few percent of its own on its top
        tops = np.array([float(np.abs(_combined(series[te], like=first, dwell_s=dwell_s,
                                                f0_mhz=f0_mhz).mean(axis=1)[2:8]).mean())
                         for te in te_s])
        slope, offset = np.polyfit(te_s, np.log(tops), 1)
        line = np.polyval((slope, offset), te_s)
        return cls(te_s=te_s, tops=tuple(float(top / tops[0]) for top in tops),
                   apparent_t2_s=float(-1.0 / slope),
                   misfit=float(np.sqrt(np.mean((np.log(tops) - line) ** 2))),
                   transients=tuple(int(np.asarray(series[te]).shape[2]) for te in te_s),
                   npoints=int(first.shape[0]), coils=int(first.shape[1]),
                   dwell_s=float(dwell_s), f0_mhz=float(f0_mhz), header=dict(header or {}))

    @classmethod
    def from_nifti(cls, sources):
        """From {echo time in seconds: a NIfTI-MRS water reference}, the transients apart."""
        series, dwells, f0s, headers = {}, set(), set(), {}
        for te, source in sources.items():
            series[te], dwell_s, f0_mhz, header = _raw(source)
            dwells.add(round(dwell_s, 12))
            f0s.add(round(f0_mhz, 6))
            headers = headers or header
        if len(dwells) > 1 or len(f0s) > 1:
            raise ValueError("the references are sampled at different dwells or frequencies")
        return cls.from_arrays(series, dwells.pop(), f0s.pop(), headers)

    #**************#
    #   the rule   #
    #**************#
    @property
    def failed(self):
        """Why the series is not one scale, by the stated rule; empty when it is."""
        low, high = self.PLAUSIBLE_S
        if not low <= self.apparent_t2_s <= high:
            return (f"the water falls as T2 {1e3 * self.apparent_t2_s:.0f} ms, outside a brain "
                    f"water's {1e3 * low:.0f} to {1e3 * high:.0f} ms: a scale between the scans, "
                    "not relaxation")
        if self.misfit > self.MISFIT:
            return (f"the echo tops do not fall as one exponential (rms misfit {self.misfit:.3f} "
                    f"of their logarithms, past {self.MISFIT}): a scale between the scans")
        return ""

    #**************#
    #   the twin   #
    #**************#
    def tissue_t2_s(self, voxels, seeds=3):
        """The tissue water's T2 as a Tissues record: {echo time: scan.Voxel} of the twin
        at the data's voxel with the water unsuppressed, one design per echo time; per
        draw, the factor on the drawn grey and white T2 at which the twin's echo tops
        fall as the data's (least squares of the logarithms), the median over `seeds`; NaN
        where that factor sits at a bound of BOUNDS (no T2 there makes the twin fall so)."""
        if tuple(sorted(voxels)) != self.te_s:
            raise ValueError(f"the twin's echo times {sorted(voxels)} are not the series' "
                             f"{self.te_s}")
        data = np.log(self.tops)
        found = []
        for seed in range(seeds):
            truth = _stated(voxels[self.te_s[0]], seed)
            drawn = truth.water.t2_s
            if not isinstance(drawn, Tissues):
                raise ValueError("the twin's water T2 is not per tissue")

            def tops(factor):
                dict.__setitem__(truth.water, "t2_s", Tissues(gm=factor * drawn.gm,
                                                              wm=factor * drawn.wm, csf=drawn.csf))
                return np.array([_echo_top(voxel._water_parts(
                    truth, voxel.scan.engine, voxel.design(truth), voxel._f0_mhz(),
                    voxel._diffusion_factor(truth)), self.dwell_s)
                    for te, voxel in sorted(voxels.items())])

            def misfit(factor):
                twin = np.log(tops(factor))
                return float(np.sum((twin[1:] - twin[0] - data[1:] + data[0]) ** 2))

            factor = scipy.optimize.minimize_scalar(misfit, bounds=self.BOUNDS,
                                                    method="bounded").x
            found.append((factor, factor * drawn.gm, factor * drawn.wm, drawn.csf))
        factor, *t2 = np.median(found, axis=0)
        low, high = self.BOUNDS
        if not low * 1.01 < factor < high / 1.01:
            t2[:2] = np.nan, np.nan
        return Tissues(*(float(v) for v in t2))

    #*************#
    #   records   #
    #*************#
    def records(self, voxels, dataset, presets=(), citation=None, url=None, seeds=3):
        """The Calibrations of water.t2_s.gm and water.t2_s.wm, the twin's reading of this
        series, the prior a quarter either side; carried by the subject; failed by the
        series' own rule."""
        t2 = self.tissue_t2_s(voxels, seeds)
        voxel = voxels[self.te_s[0]]
        designs = [type(v.scan.sequence).__name__ for _, v in sorted(voxels.items())]
        return tuple(Calibration(
            leaf=f"water.t2_s.{tissue}", value=float(round(value, 4)),
            prior=(round(0.75 * value, 4), round(1.25 * value, 4)),
            measured={"statistic": "the tissue water's T2 at which the twin's water references "
                                   "fall over the echo time as the data's, the drawn grey and "
                                   "white T2 scaled together (scan.calibrate.WaterSeriesReading)",
                      "tops": tuple(round(top, 4) for top in self.tops),
                      "apparent_t2_ms": round(1e3 * self.apparent_t2_s, 1),
                      "misfit": round(self.misfit, 4),
                      "tissue_t2_ms": {"gm": round(1e3 * t2.gm, 1), "wm": round(1e3 * t2.wm, 1)},
                      "twin": TWIN_VERSION},
            source={"dataset": dataset, "citation": citation, "url": url},
            scanner=_scanner(self.header, self.f0_mhz),
            coil={"channels": (self.coils,), "name": self.header.get("ReceiveCoilName")},
            sequence={"name": self.header.get("SequenceName") or "/".join(designs),
                      "family": "/".join(designs), "te_s": self.te_s,
                      "tr_s": self.header.get("RepetitionTime"), "simulated_as": "/".join(designs)},
            acquisition={"npoints": self.npoints, "bandwidth_hz": 1.0 / self.dwell_s,
                         "transients": self.transients, "water_suppressed": False},
            voxel={"size_mm": voxel.size_mm, "simulated_brain": voxel.scan.brain.name,
                   "simulated_position_mm": tuple(voxel.position_mm),
                   "fractions": tuple(round(float(f), 3) for f in voxel.fractions)},
            processing="the water references' echo tops (the mean magnitude of the combined mean "
                       "FID's points 2 to 8) over the first, the twin's water played through the "
                       "same designs at the voxel's own tissue fractions",
            date=datetime.date.today().strftime("%d/%m/%y"), carried_by="subject",
            presets=tuple(presets), failed=self.failed or (
                "" if np.isfinite(value) else
                f"no T2 between {self.BOUNDS[0]} and {self.BOUNDS[1]} of the drawn makes the "
                "twin's water fall as the data's: not relaxation"),
            note="one subject's series; made by scan.calibrate")
            for tissue, value in (("gm", t2.gm), ("wm", t2.wm)))


#**************************************************************************************************#
#                                   Class MetaboliteSeriesReading                                  #
#**************************************************************************************************#
#                                                                                                  #
# A metabolite's T2 read off its area over a series of echo times, through the twin.               #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass(frozen=True)
class MetaboliteSeriesReading:
    """A metabolite's T2 read off its area in water-suppressed runs over the echo time,
    beside their water references, through the twin.

    Each echo's suppressed run gives the line's area (the NAA-phased real spectrum over
    the 0.3 to 0.5 ppm level, within the line's band) over its water reference's echo top
    (WaterSeriesReading's statistic, so each echo stands at its own export's scale), and
    the ratios fall over the echo time. What they fall with is not the T2 alone: what lies
    under the line and goes at its own rate (the macromolecules at a short echo, the
    coupled neighbours), the pulses' relaxation and the water's own decay all lie in them,
    and all of them in the twin. So the T2 is the value at which the twin's ratios, the
    same statistic at the data's voxel through the same designs, fall as the data's
    (`t2_s`): the metabolite's own lines swapped at the trial T2 (its systems alone
    replayed through each design, the rest of the twin's spectrum held), the factor on the
    drawn T2 fitted on the logarithms, the median over draws. Two lines: NAA's methyl, and
    creatine's at 3.03 ppm, which is creatine's and phosphocreatine's (the two scaled
    together). The reading refuses where the references are not one scale (the water
    series' own rule) or no T2 within BOUNDS of the drawn makes the twin fall as the data.

    Args:
        te_s: The echo times in seconds, ascending.
        ratios: {line: the area over the water top at each echo, over the first}.
        water: The references' WaterSeriesReading.
    """

    LINES = {"NAA": (("NAA",), (1.93, 2.09)), "Cr": (("Cr", "PCr"), (2.96, 3.10))}
    BOUNDS = (0.3, 3.0)

    te_s: tuple
    ratios: dict
    water: WaterSeriesReading
    transients: tuple
    npoints: int
    coils: int
    dwell_s: float
    f0_mhz: float
    header: dict

    #*******************#
    #   from a series   #
    #*******************#
    @classmethod
    def from_arrays(cls, series, references, dwell_s, f0_mhz, header=None):
        """Read {echo time in seconds: (npoints, coils, transients)} suppressed runs of one
        voxel beside their water references, {echo time: (npoints, coils, transients)}."""
        water = WaterSeriesReading.from_arrays(references, dwell_s, f0_mhz, header)
        if tuple(sorted(series)) != water.te_s:
            raise ValueError("the runs and the references are not at the same echo times")
        # one whitening and one set of weights for the runs, the first run's, as the references
        first = np.asarray(series[water.te_s[0]])
        areas = {te: cls._areas(_registered(_combined(series[te], like=first, dwell_s=dwell_s,
                                                      f0_mhz=f0_mhz), dwell_s,
                                            f0_mhz).mean(axis=1), dwell_s, f0_mhz)
                 for te in water.te_s}
        ratios = {}
        for name in cls.LINES:
            over = np.array([areas[te][name] for te in water.te_s]) / np.array(water.tops)
            ratios[name] = tuple(float(r) for r in over / over[0])
        return cls(te_s=water.te_s, ratios=ratios, water=water,
                   transients=tuple(int(np.asarray(series[te]).shape[2]) for te in water.te_s),
                   npoints=int(first.shape[0]), coils=int(first.shape[1]), dwell_s=float(dwell_s),
                   f0_mhz=float(f0_mhz), header=dict(header or {}))

    @classmethod
    def from_nifti(cls, sources, references):
        """From {echo time in seconds: a NIfTI-MRS suppressed run} and {echo time: its water
        reference}, the transients apart."""
        series, water, dwells, f0s, header = {}, {}, set(), set(), {}
        for te in sources:
            series[te], dwell_s, f0_mhz, header = _raw(sources[te])
            water[te], _, _, _ = _raw(references[te])
            dwells.add(round(dwell_s, 12))
            f0s.add(round(f0_mhz, 6))
        if len(dwells) > 1 or len(f0s) > 1:
            raise ValueError("the runs are sampled at different dwells or frequencies")
        return cls.from_arrays(series, water, dwells.pop(), f0s.pop(), header)

    @classmethod
    def _areas(cls, fid, dwell_s, f0_mhz):
        """{line: its band's area over the 0.3 to 0.5 ppm level} of one FID whose carrier
        sits on the water."""
        ppm, real = _spectrum(fid, dwell_s, lambda hz: WATER_PPM + hz / f0_mhz)
        level = np.median(real[(ppm > 0.3) & (ppm < 0.5)])
        step = ppm[1] - ppm[0]
        return {name: float((real[(ppm > low) & (ppm < high)] - level).sum() * step)
                for name, (_, (low, high)) in cls.LINES.items()}

    #**************#
    #   the twin   #
    #**************#
    def factors(self, voxels, seeds=3):
        """Per draw the factor on each line's drawn T2 at which the twin's ratios fall as
        the data's (on the grey and the white T2 together where they are drawn per tissue, as
        the water's reader does): {echo time: scan.Voxel} of the suppressed twin at the data's
        voxel, one design per echo time; returns ({line: [factor per seed]}, {leaf: [drawn
        T2 per seed]})."""
        if tuple(sorted(voxels)) != self.te_s:
            raise ValueError(f"the twin's echo times {sorted(voxels)} are not the series' "
                             f"{self.te_s}")
        from mrsandbox.phantom.water import Unsuppressed

        ordered = [voxels[te] for te in self.te_s]
        n, dwell_s = self.npoints, self.dwell_s
        turn = np.exp(-2j * np.pi * WATER_PPM * ordered[0]._f0_mhz() * np.arange(n) * dwell_s)
        found = {name: [] for name in self.LINES}
        drawn = {leaf: [] for leaves, _ in self.LINES.values() for leaf in leaves}
        for seed in range(seeds):
            truth = _stated(ordered[0], seed)
            # the twin's full water through each design, as a reference would show it
            tops = np.array([_echo_top(voxel._water_parts(
                truth, voxel.scan.engine, voxel.design(truth), voxel._f0_mhz(),
                voxel._diffusion_factor(truth), source=Unsuppressed()), dwell_s)
                for voxel in ordered])
            for name, (leaves, _) in self.LINES.items():
                own = {leaf: truth.t2[leaf] for leaf in leaves}

                def misfit(factor):
                    areas = [self._areas(self._swapped(voxel, truth, own, factor, n, dwell_s)
                                         * turn, dwell_s, voxel._f0_mhz())[name]
                             for voxel in ordered]
                    twin = np.log(np.array(areas) / tops)
                    return float(np.sum((twin[1:] - twin[0] - np.log(self.ratios[name][1:])) ** 2))

                fit = scipy.optimize.minimize_scalar(misfit, bounds=self.BOUNDS, method="bounded")
                for leaf, value in own.items():
                    dict.__setitem__(truth.t2, leaf, value)
                # a series no factor fits (a ratio under zero, its line lost) reads as none
                found[name].append(float(fit.x) if np.isfinite(fit.fun) else float("nan"))
                for leaf, value in own.items():
                    drawn[leaf].append(value)
        return found, drawn

    @staticmethod
    def _swapped(voxel, truth, own, factor, npoints, dwell_s):
        """The twin's clean FID on the grid with the lines of the metabolites in `own`
        ({leaf: drawn T2, a Tissues where drawn per tissue}) swapped at `factor` times their
        drawn T2: their systems alone replayed through the design at the T2 the voxel replays
        (Voxel.t2), the other metabolites' lines as the twin holds them (left in the voxel's
        lines cache under the trial frame)."""
        # the twin's lines at the drawn frame (held), then the trial on the truth
        for leaf, value in own.items():
            dict.__setitem__(truth.t2, leaf, value)
        lines = dict(voxel._metabolite_lines(truth))
        for leaf, value in own.items():
            dict.__setitem__(truth.t2, leaf, Tissues(*np.multiply(factor, value))
                             if isinstance(value, Tissues) else factor * value)
        engine, design = voxel.scan.engine, voxel.design(truth)
        temperature_c = float(voxel.resolve(truth.water.temperature_c))
        for leaf, value in own.items():
            group = voxel.scan.systems(leaf, temperature_c)
            freqs, amps = engine.lines(
                design, *(s.with_relaxation(t1_s=voxel.t1(truth, leaf),
                                            t2_s=voxel.t2(truth, leaf)) for s in group),
                b1_scale=voxel.b1_input(truth), offset_hz=voxel.offset_hz(truth),
                shift_mm=voxel.shift_mm)
            lines[leaf] = (np.asarray(ops.convert_to_numpy(freqs)),
                           np.asarray(ops.convert_to_numpy(amps)))
        key = (voxel.compiled, temperature_c) + voxel.frame(truth) + voxel._design_key(truth)
        voxel._share(key, lines)
        _, fid = voxel._clean_fid(truth, npoints, dwell_s)
        return np.asarray(fid)

    def t2_s(self, voxels, seeds=3):
        """{leaf: T2 in seconds} of t2.NAA, t2.Cr and t2.PCr: per draw the drawn T2 times
        the fitted factor, the median over `seeds`; a Tissues where the twin draws them per
        tissue."""
        return self._medians(*self.factors(voxels, seeds))

    def _medians(self, factors, drawn):
        """`t2_s` of the fitted factors and the drawn T2s `factors` gives."""
        found = {}
        for name, (leaves, _) in self.LINES.items():
            for leaf in leaves:
                value = np.median([np.multiply(f, d) for f, d in zip(factors[name], drawn[leaf])],
                                  axis=0)
                found[leaf] = (Tissues(*(float(v) for v in value))
                               if isinstance(drawn[leaf][0], Tissues) else float(value))
        return found

    #*************#
    #   records   #
    #*************#
    def records(self, voxels, dataset, presets=(), citation=None, url=None, seeds=3):
        """The Calibrations of t2.NAA, t2.Cr and t2.PCr (of their .gm and .wm where the twin
        draws them per tissue), the twin's reading of this series, the prior a quarter either
        side; carried by the subject; failed by the stated rules."""
        factors, drawn = self.factors(voxels, seeds)
        voxel = voxels[self.te_s[0]]
        designs = [type(v.scan.sequence).__name__ for _, v in sorted(voxels.items())]
        low, high = self.BOUNDS
        # each line refused on its own bound, the water's rule on every line
        failed = {name: self.water.failed or (
            "" if low * 1.01 < float(np.median(values)) < high / 1.01 else
            f"no T2 between {low} and {high} of the drawn makes the twin's {name} fall as "
            "the data's: not relaxation") for name, values in factors.items()}
        found, read = [], self._medians(factors, drawn)
        # a T2 drawn per tissue reads per tissue, as the water's
        parts = {leaf: ({f".{tissue}": getattr(value, tissue) for tissue in ("gm", "wm")}
                        if isinstance(value, Tissues) else {"": value})
                 for leaf, value in read.items()}
        rows = [(name, leaf, suffix, value) for name, (leaves, _) in self.LINES.items()
                for leaf in leaves for suffix, value in parts[leaf].items()]
        for name, leaf, suffix, value in rows:
            found.append(Calibration(
                leaf=f"t2.{leaf}{suffix}", value=float(round(value, 4)),
                prior=(round(0.75 * value, 4), round(1.25 * value, 4)),
                measured={"statistic": f"the {name} area over the water reference's echo "
                                       "top at each echo, over the first; the T2 at which "
                                       "the twin's ratios fall as the data's, its own lines "
                                       "swapped (scan.calibrate.MetaboliteSeriesReading)",
                          "ratios": tuple(round(r, 4) for r in self.ratios[name]),
                          "factor": round(float(np.median(factors[name])), 3),
                          "t2_ms": round(1e3 * value, 1),
                          "water_apparent_t2_ms": round(1e3 * self.water.apparent_t2_s, 1),
                          "twin": TWIN_VERSION},
                source={"dataset": dataset, "citation": citation, "url": url},
                scanner=_scanner(self.header, self.f0_mhz),
                coil={"channels": (self.coils,), "name": self.header.get("ReceiveCoilName")},
                sequence={"name": self.header.get("SequenceName") or "/".join(designs),
                          "family": "/".join(designs), "te_s": self.te_s,
                          "tr_s": self.header.get("RepetitionTime"),
                          "simulated_as": "/".join(designs)},
                acquisition={"npoints": self.npoints, "bandwidth_hz": 1.0 / self.dwell_s,
                             "transients": self.transients, "water_suppressed": True},
                voxel={"size_mm": voxel.size_mm, "simulated_brain": voxel.scan.brain.name,
                       "simulated_position_mm": tuple(voxel.position_mm),
                       "fractions": tuple(round(float(f), 3) for f in voxel.fractions)},
                processing="the combined mean FID's spectrum phased on NAA, 2 Hz apodization, "
                           "fourfold zero filled, the band's area over the 0.3 to 0.5 ppm "
                           "level, over the reference's echo top; the twin's clean spectrum "
                           "read the same way through the same designs at the voxel's own "
                           "tissue fractions",
                date=datetime.date.today().strftime("%d/%m/%y"), carried_by="subject",
                presets=tuple(presets), failed=failed[name],
                note="one subject's series; made by scan.calibrate"))
        return tuple(found)


#**************************************************************************************************#
#                                   Class DiffusionSeriesReading                                   #
#**************************************************************************************************#
#                                                                                                  #
# A metabolite's diffusivity read off its area over a series of b-values, through the twin.        #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass(frozen=True)
class DiffusionSeriesReading:
    """A metabolite's diffusivity read off its area in water-suppressed runs over the
    b-value, through the twin.

    Each run's transients are registered and averaged, and the line's area
    (MetaboliteSeriesReading's lines: NAA's methyl, and creatine's at 3.03 ppm,
    creatine's and phosphocreatine's together) is taken over that of the run at the
    lowest b; the runs are one acquisition, so one scale. The area is the band's over
    the straight line through its two ends: the residual water fades ten times faster
    than a metabolite, and its tail under a level taken elsewhere would fall with it.
    The ratios still fall with more than the line's own diffusion: the macromolecules
    under it fade at their own rate, and the decay law is the twin's drawn model under
    the designs' own gradients. A diffusion pair leaves eddy currents that phase the
    readout and thin a band's area; a water reference per run, played with the same
    gradients, takes them off the data. So the ADC is
    the value at which the twin's ratios, the same statistic through the same designs,
    fall as the data's (`adc_um2_ms`): the factor on the drawn ADC of every tissue
    fitted on the logarithms, the median over draws. Directions are runs of their own:
    the twin's fibres are a uniform powder, so the fit takes their mean. The twin's
    gradient response is to be held still (the gradients leaves at zero): the eddy
    currents of a diffusion pair phase and dephase the lines too, and are the run's own,
    not the ADC's. The reading refuses where no ADC within BOUNDS of the drawn makes the
    twin fall as the data.

    Args:
        b_ms_um2: The b-values in ms per um^2, ascending.
        ratios: {line: the area at each b over that at the first}.
    """

    LINES = MetaboliteSeriesReading.LINES
    BOUNDS = (0.3, 3.0)

    b_ms_um2: tuple
    ratios: dict
    transients: tuple
    npoints: int
    coils: int
    dwell_s: float
    f0_mhz: float
    header: dict

    #*******************#
    #   from a series   #
    #*******************#
    @classmethod
    def from_arrays(cls, series, dwell_s, f0_mhz, header=None, references=None):
        """Read {b in ms per um^2: (npoints, coils, transients)} suppressed runs of one
        voxel, with `references` each run turned by its own water reference's phase
        course, {b: (npoints, coils, transients)} played with the same gradients."""
        b = tuple(sorted(series))
        first = np.asarray(series[b[0]])
        areas = []
        for at in b:
            run = _combined(series[at], like=first, dwell_s=dwell_s, f0_mhz=f0_mhz)
            if references is not None:
                # the water's phase over the readout is the field the gradients left (Klose
                # 1990, Magn Reson Med 14:26): the transients summed from their own starts, the
                # phase held where the water has fallen under a twentieth of its top
                water = _combined(references[at], dwell_s=dwell_s, f0_mhz=f0_mhz)
                water = (water * np.exp(-1j * np.angle(water[0]))).sum(axis=1)
                phase = np.unwrap(np.angle(water))
                last = np.flatnonzero(np.abs(water) > 0.05 * np.abs(water).max())[-1]
                phase[last:] = phase[last]
                run = run * np.exp(-1j * phase)[:, None]
            areas.append(cls._areas(_registered(run, dwell_s, f0_mhz).mean(axis=1), dwell_s,
                                    f0_mhz))
        return cls(b_ms_um2=b,
                   ratios={name: tuple(float(found[name] / areas[0][name]) for found in areas)
                           for name in cls.LINES},
                   transients=tuple(int(np.asarray(series[at]).shape[2]) for at in b),
                   npoints=int(first.shape[0]), coils=int(first.shape[1]), dwell_s=float(dwell_s),
                   f0_mhz=float(f0_mhz), header=dict(header or {}))

    @classmethod
    def _areas(cls, fid, dwell_s, f0_mhz):
        """{line: its band's area over the straight line through the band's ends (the
        mean of three points at each)} of one FID whose carrier sits on the water."""
        ppm, real = _spectrum(fid, dwell_s, lambda hz: WATER_PPM + hz / f0_mhz)
        found = {}
        for name, (_, (low, high)) in cls.LINES.items():
            band = real[(ppm > low) & (ppm < high)]
            line = np.linspace(band[:3].mean(), band[-3:].mean(), band.size)
            found[name] = float((band - line).sum() * (ppm[1] - ppm[0]))
        return found

    #**************#
    #   the twin   #
    #**************#
    def factors(self, voxels, seeds=3):
        """Per draw the factor on each line's drawn ADC at which the twin's ratios fall as
        the data's: {b: scan.Voxel} of the suppressed twin at the data's voxel, one design
        per b-value; returns ({line: [factor per seed]}, {leaf: [drawn ADC per seed, a
        Tissues]})."""
        if tuple(sorted(voxels)) != self.b_ms_um2:
            raise ValueError(f"the twin's b-values {sorted(voxels)} are not the series' "
                             f"{self.b_ms_um2}")
        ordered = [voxels[b] for b in self.b_ms_um2]
        n, dwell_s = self.npoints, self.dwell_s
        turn = np.exp(-2j * np.pi * WATER_PPM * ordered[0]._f0_mhz() * np.arange(n) * dwell_s)
        found = {name: [] for name in self.LINES}
        drawn = {leaf: [] for leaves, _ in self.LINES.values() for leaf in leaves}
        for seed in range(seeds):
            truth = _stated(ordered[0], seed)
            for name, (leaves, _) in self.LINES.items():
                own = {leaf: truth.diffusion.adc[leaf] for leaf in leaves}

                def misfit(factor):
                    for leaf, adc in own.items():
                        dict.__setitem__(truth.diffusion.adc, leaf,
                                         Tissues(*(factor * value for value in adc)))
                    areas = [self._areas(
                        np.asarray(voxel._clean_fid(truth, n, dwell_s)[1]) * turn, dwell_s,
                        voxel._f0_mhz())[name] for voxel in ordered]
                    twin = np.log(np.array(areas))
                    return float(np.sum((twin[1:] - twin[0] - np.log(self.ratios[name][1:])) ** 2))

                fit = scipy.optimize.minimize_scalar(misfit, bounds=self.BOUNDS, method="bounded")
                for leaf, adc in own.items():
                    dict.__setitem__(truth.diffusion.adc, leaf, adc)
                    drawn[leaf].append(adc)
                # a series no factor fits (a ratio under zero, its line lost) reads as none
                found[name].append(float(fit.x) if np.isfinite(fit.fun) else float("nan"))
        return found, drawn

    def adc_um2_ms(self, voxels, seeds=3):
        """{leaf: the ADC as a Tissues record, um^2 per ms} of diffusion.adc.NAA, .Cr and
        .PCr: per draw the drawn ADC times the fitted factor, the median over `seeds`."""
        factors, drawn = self.factors(voxels, seeds)
        return {leaf: Tissues(*(float(v) for v in np.median(
                    [[f * value for value in adc] for f, adc in zip(factors[name], drawn[leaf])],
                    axis=0)))
                for name, (leaves, _) in self.LINES.items() for leaf in leaves}

    #*************#
    #   records   #
    #*************#
    def records(self, voxels, dataset, presets=(), citation=None, url=None, seeds=3):
        """The Calibrations of diffusion.adc.NAA, .Cr and .PCr in grey and white matter, the
        twin's reading of this series, the prior a quarter either side; carried by the
        subject; failed by the stated rule."""
        factors, drawn = self.factors(voxels, seeds)
        voxel = voxels[self.b_ms_um2[0]]
        designs = sorted({type(v.scan.sequence).__name__ for v in voxels.values()})
        low, high = self.BOUNDS
        # each line refused on its own bound
        failed = {name: "" if low * 1.01 < float(np.median(values)) < high / 1.01 else
                  f"no ADC between {low} and {high} of the drawn makes the twin's {name} fall "
                  "as the data's: not diffusion" for name, values in factors.items()}
        found = []
        for name, (leaves, _) in self.LINES.items():
            for leaf in leaves:
                adc = np.median([[f * value for value in tissues]
                                 for f, tissues in zip(factors[name], drawn[leaf])], axis=0)
                for tissue, value in (("gm", float(adc[0])), ("wm", float(adc[1]))):
                    found.append(Calibration(
                        leaf=f"diffusion.adc.{leaf}.{tissue}", value=float(round(value, 4)),
                        prior=(round(0.75 * value, 4), round(1.25 * value, 4)),
                        measured={"statistic": f"the {name} area at each b over that at the "
                                               "lowest; the ADC at which the twin's ratios fall "
                                               "as the data's, the drawn tissues scaled together "
                                               "(scan.calibrate.DiffusionSeriesReading)",
                                  "b_ms_um2": tuple(round(b, 4) for b in self.b_ms_um2),
                                  "ratios": tuple(round(r, 4) for r in self.ratios[name]),
                                  "factor": round(float(np.median(factors[name])), 3),
                                  "model": str(voxel.scan.params.diffusion.model),
                                  "twin": TWIN_VERSION},
                        source={"dataset": dataset, "citation": citation, "url": url},
                        scanner=_scanner(self.header, self.f0_mhz),
                        coil={"channels": (self.coils,),
                              "name": self.header.get("ReceiveCoilName")},
                        sequence={"name": self.header.get("SequenceName") or "/".join(designs),
                                  "family": "/".join(designs),
                                  "te_s": self.header.get("EchoTime"),
                                  "tr_s": self.header.get("RepetitionTime"),
                                  "simulated_as": "/".join(designs)},
                        acquisition={"npoints": self.npoints, "bandwidth_hz": 1.0 / self.dwell_s,
                                     "transients": self.transients, "water_suppressed": True},
                        voxel={"size_mm": voxel.size_mm, "simulated_brain": voxel.scan.brain.name,
                               "simulated_position_mm": tuple(voxel.position_mm),
                               "fractions": tuple(round(float(f), 3) for f in voxel.fractions)},
                        processing="each run's transients registered and averaged, the spectrum "
                                   "phased on NAA, 2 Hz apodization, fourfold zero filled, the "
                                   "band's area over the line through its ends, over the lowest "
                                   "b's; the twin's clean spectrum read the same way through the "
                                   "same designs at the voxel's own tissue fractions",
                        date=datetime.date.today().strftime("%d/%m/%y"), carried_by="subject",
                        presets=tuple(presets), failed=failed[name],
                        note="one subject's series; made by scan.calibrate"))
        return tuple(found)


#**************************************************************************************************#
#                                    Class MacromoleculeReading                                    #
#**************************************************************************************************#
#                                                                                                  #
# The macromolecules' level read off the 0.9 ppm peak of a short-echo run, through the twin.       #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass(frozen=True)
class MacromoleculeReading:
    """The macromolecules' level read off the 0.9 ppm peak of a short-echo run, through
    the twin.

    The 0.9 ppm peak of a water-suppressed short-echo spectrum is the macromolecules'
    methyls (and the lipids' where the voxel reaches fat). Its height over the level at
    0.3 to 0.5 ppm, over NAA's over the same level, is the statistic: no fit, no model
    of what lies beneath. The twin's own reading of its clean spectrum at the same
    voxel through the same design carries everything else the peak holds (the sequence's
    echo decay at the macromolecules' T2s, the neighbours, the baseline), so the level
    is the scan's macromolecule leaf scaled by the data's reading over the twin's
    (`record`), the leaf being the one the scan's source scales with (MeasuredMM's
    level_mm, CoupledMM's kappa). The reading refuses where the twin's lipids make more
    than LIPID_SHARE of its peak (the voxel's edge in fat) or the echo time has taken the
    peak down (past LATEST_TE_S).

    Args:
        peak_over_naa: The 0.9 ppm peak's height over NAA's, both over the 0.3 to 0.5 ppm
            level.
        excitations: How many excitations one stored transient sums.
    """

    LIPID_SHARE = 0.2
    LATEST_TE_S = 0.05

    peak_over_naa: float
    transients: int
    npoints: int
    coils: int
    dwell_s: float
    f0_mhz: float
    header: dict
    excitations: int = 1

    #*****************#
    #   from arrays   #
    #*****************#
    @classmethod
    def from_arrays(cls, data, dwell_s, f0_mhz, header=None, excitations=1):
        """`data` (npoints, coils, transients) of the suppressed run, in the standard's
        frame (the carrier at 4.65 ppm)."""
        fid = _combined(data, dwell_s=dwell_s, f0_mhz=f0_mhz).mean(axis=1)
        return cls(peak_over_naa=cls._peak_over_naa(fid, dwell_s, f0_mhz),
                   transients=int(np.asarray(data).shape[2]), npoints=int(fid.size),
                   coils=int(np.asarray(data).shape[1]), dwell_s=float(dwell_s),
                   f0_mhz=float(f0_mhz), header=dict(header or {}), excitations=int(excitations))

    @classmethod
    def from_nifti(cls, source, excitations=1):
        return cls.from_arrays(*_raw(source), excitations=excitations)

    @staticmethod
    def _peak_over_naa(fid, dwell_s, f0_mhz):
        ppm, real = _spectrum(fid, dwell_s, lambda hz: WATER_PPM + hz / f0_mhz)
        level = np.median(real[(ppm > 0.3) & (ppm < 0.5)])
        return float((real[(ppm > 0.85) & (ppm < 0.97)].max() - level)
                     / (real[np.abs(ppm - NAA_PPM) < 0.04].max() - level))

    #**************#
    #   the twin   #
    #**************#
    def twin(self, voxel, seeds=3, held=None):
        """The twin's own reading at `voxel`: per draw the clean spectrum's peak over NAA
        and the lipids' share of the peak (what the peak loses without them), as
        {"peak_over_naa": [per seed], "lipid_share": [per seed]}; `held` {leaf: value} holds
        the twin's leaves at the values read off the same data (NoiseReading.sigma: the
        peak's height over NAA's goes with the width)."""
        t = np.arange(self.npoints) * self.dwell_s
        turn = np.exp(-2j * np.pi * WATER_PPM * voxel._f0_mhz() * t)
        found = {"peak_over_naa": [], "lipid_share": []}
        tr_s = self.header.get("RepetitionTime") or voxel.scan.sequence.tr_s
        for seed in range(seeds):
            truth = _stated(voxel, seed, held)
            parts = voxel._component_fids(truth, self.npoints, self.dwell_s)
            # the stored transients are averaged as they are, none registered
            blur = turn * _run(voxel, truth, seed, 1, self.transients * self.excitations,
                               self.npoints, self.dwell_s, tr_s)
            total = sum(np.asarray(fid) for fid in parts.values()) * blur
            peak = self._peak_over_naa(total, self.dwell_s, voxel._f0_mhz())
            lean = total - np.asarray(parts.get("lipids", 0.0)) * blur
            found["peak_over_naa"].append(peak)
            found["lipid_share"].append(
                1.0 - self._peak_over_naa(lean, self.dwell_s, voxel._f0_mhz()) / peak)
        return found

    #************#
    #   record   #
    #************#
    def record(self, voxel, dataset, presets=(), citation=None, url=None, seeds=3, held=None):
        """The Calibration of the scan's macromolecule level leaf (mm.level_mm or mm.kappa):
        per draw the drawn leaf times the data's reading over the twin's, the median; the
        prior a quarter either side; carried by the subject; failed by the stated rules;
        `held` as for `twin`, kept with the reading."""
        leaf = voxel.scan.mm.LEVEL_LEAF
        if leaf is None:
            raise ValueError(f"{type(voxel.scan.mm).__name__} scales with no mm leaf: "
                             "nothing to record")
        twin = self.twin(voxel, seeds, held)
        drawn = [float(_stated(voxel, seed).mm[leaf]) for seed in range(seeds)]
        values = [d * self.peak_over_naa / peak for d, peak in zip(drawn, twin["peak_over_naa"])]
        value = float(np.median(values))
        lipid, played = float(np.median(twin["lipid_share"])), _echo_time_s(voxel.scan.sequence)
        # the echo time the file states rules; a twin played at another reads another scan
        te_s = float(self.header.get("EchoTime") or played)
        sequence = voxel.scan.sequence
        return Calibration(
            leaf=f"mm.{leaf}", value=float(round(value, 4)),
            prior=(round(0.75 * value, 4), round(1.25 * value, 4)),
            measured={"statistic": "the 0.9 ppm peak over NAA, both over the 0.3 to 0.5 ppm level, "
                                   "the data's over the twin's "
                                   "(scan.calibrate.MacromoleculeReading)",
                      "peak_over_naa": round(self.peak_over_naa, 4),
                      "twin_peak_over_naa": round(float(np.median(twin["peak_over_naa"])), 4),
                      "factor": round(self.peak_over_naa
                                      / float(np.median(twin["peak_over_naa"])), 3),
                      "twin_lipid_share": round(lipid, 3), "twin_held_at": dict(held or {}),
                      "twin": TWIN_VERSION},
            source={"dataset": dataset, "citation": citation, "url": url},
            scanner=_scanner(self.header, self.f0_mhz),
            coil={"channels": (self.coils,), "name": self.header.get("ReceiveCoilName")},
            sequence={"name": self.header.get("SequenceName") or type(sequence).__name__,
                      "family": type(sequence).__name__, "te_s": te_s,
                      "tr_s": self.header.get("RepetitionTime"),
                      "simulated_as": type(sequence).__name__},
            acquisition={"npoints": self.npoints, "bandwidth_hz": 1.0 / self.dwell_s,
                         "transients": self.transients, "excitations": self.excitations,
                         "water_suppressed": True},
            voxel={"size_mm": voxel.size_mm, "simulated_brain": voxel.scan.brain.name,
                   "simulated_position_mm": tuple(voxel.position_mm),
                   "fractions": tuple(round(float(f), 3) for f in voxel.fractions)},
            processing="the combined mean FID's spectrum phased on NAA, 2 Hz apodization, fourfold "
                       "zero filled; the twin's clean spectrum read the same way",
            date=datetime.date.today().strftime("%d/%m/%y"), carried_by="subject",
            presets=tuple(presets),
            failed=(f"the twin's lipids make {lipid:.2f} of the 0.9 ppm peak at this placement, "
                    f"past {self.LIPID_SHARE}: the voxel's edge in fat" if lipid > self.LIPID_SHARE
                    else f"the twin plays an echo time of {1e3 * played:.0f} ms, the file states "
                         f"{1e3 * te_s:.0f} ms: the twin is not this scan"
                    if abs(te_s - played) > 0.002
                    else f"the echo time {1e3 * te_s:.0f} ms has taken the peak down: read a short "
                         f"echo, up to {1e3 * self.LATEST_TE_S:.0f} ms" if te_s > self.LATEST_TE_S
                    else ""),
            note="one acquisition; made by scan.calibrate")


#**************************************************************************************************#
#                                      Class CovarianceReading                                     #
#**************************************************************************************************#
#                                                                                                  #
# The noise covariance of a receive array's channels, read off samples that hold no signal.        #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass(frozen=True)
class CovarianceReading:
    """The noise covariance of a receive array's channels, read off samples that hold no
    signal: a noise-only scan, the noise adjustment a raw file carries, or the tail of
    long FIDs.

    What it says depends on the load: a head shares more noise between channels than a
    small phantom (scan.calibrations, the array noise correlation records), so a reading
    for in vivo use wants a head in the coil.

    Args:
        covariance: (coils, coils) complex, Hermitian.
        samples: Complex samples per channel behind it.
        header: What the file says of the scanner and coil.
    """

    covariance: np.ndarray
    samples: int
    header: dict

    #*****************#
    #   from arrays   #
    #*****************#
    @classmethod
    def from_arrays(cls, noise, header=None):
        """Read noise samples, (..., coils) complex: everything before the last axis is
        pooled."""
        x = np.asarray(noise).reshape(-1, np.shape(noise)[-1])
        x = x - x.mean(axis=0)
        return cls(covariance=(x.T @ x.conj()) / (x.shape[0] - 1), samples=x.shape[0],
                   header=dict(header or {}))

    #****************#
    #   from nifti   #
    #****************#
    @classmethod
    def from_nifti(cls, source, tail=0.125):
        """Read the last `tail` of the FIDs of a NIfTI-MRS file with a DIM_COIL (long
        acquisitions have decayed there; a residual signal would show as one strongly
        correlated mode)."""
        import json

        import nibabel as nib

        image = (nib.load(str(source))
                 if isinstance(source, (str, bytes)) or hasattr(source, "__fspath__") else source)
        extension = json.loads(image.header.extensions[0].get_content())
        tags = [extension.get(f"dim_{k}") for k in (5, 6, 7)]
        shape = image.shape + (1,) * 3
        if "DIM_COIL" not in tags or shape[4 + tags.index("DIM_COIL")] < 2:
            raise ValueError("the channels are needed apart (DIM_COIL), more than one")
        data = np.moveaxis(np.asarray(image.dataobj)[0, 0, 0], 1 + tags.index("DIM_COIL"), -1)
        start = int(round(data.shape[0] * (1.0 - tail)))
        header = {key: extension[key] for key in HEADER if extension.get(key) not in (None, "")}
        # the field the scanner's frequency gives, under the ISMRMRD header's name
        header["systemFieldStrength_T"] = round(extension["SpectrometerFrequency"][0]
                                                / GAMMA_MHZ_PER_T["1H"], 2)
        reading = cls.from_arrays(data[start:], header=header)
        # a signal that still rings there is one mode shared by every channel (an unsuppressed
        # phantom's water), far above what a loaded array's noise shares
        if reading.coils > 2 and reading.statistics()["median_pair"] > 0.8:
            raise ValueError("the FIDs still ring at their end (the channels correlate as one): "
                             "give the scanner's own noise samples to from_arrays")
        return reading

    #******************#
    #   from ismrmrd   #
    #******************#
    @classmethod
    def from_ismrmrd(cls, path, lines=None):
        """Read the noise of an ISMRMRD (.mrd, .h5) file: the acquisitions `lines` indexes,
        else those flagged as a noise measurement (the pre-scan a scanner's converter keeps
        in the file), else all of them, for a file that holds noise only. Needs h5py."""
        import re

        import h5py

        with h5py.File(str(path), "r") as file:
            table = file["dataset/data"]
            if lines is None:
                # ACQ_IS_NOISE_MEASUREMENT
                flagged = np.flatnonzero(table["head"]["flags"] & np.uint64(1 << 18))
                lines = flagged if flagged.size else range(len(table))
            total, count, coils = None, 0, None
            for index in lines:
                row = table[index]
                coils = int(row["head"]["active_channels"])
                raw = row["data"].view(np.float32)
                x = (raw[0::2] + 1j * raw[1::2]).reshape(coils, -1)
                total = (x @ x.conj().T) if total is None else total + x @ x.conj().T
                count += x.shape[1]
            xml = file["dataset/xml"][0]
        xml = xml.decode() if isinstance(xml, bytes) else xml
        found = {tag: re.search(rf"<{tag}>(.*?)</{tag}>", xml)
                 for tag in ("systemVendor", "systemModel", "systemFieldStrength_T")}
        header = {tag: match.group(1) for tag, match in found.items() if match}
        return cls(covariance=total / count, samples=count, header=header)

    #*****************#
    #   from kspace   #
    #*****************#
    @classmethod
    def from_kspace(cls, path, edge=0.125):
        """Read the noise of a multi-coil k-space as fastMRI stores it (an h5 file: kspace as
        slices, coils, readout, phase encodes, the readout oversampled twofold; the sampled
        phase encodes in `mask`; the ISMRMRD header): each sampled line brought to image
        space along the readout alone, whose outer `edge` on either side lies beyond the head
        (twice the prescribed field of view): noise, rolled off by the receiver's filter
        alike in every channel, whatever the undersampling. Needs h5py."""
        import re

        import h5py

        with h5py.File(str(path), "r") as file:
            kspace = file["kspace"]
            mask = (file["mask"][()].astype(bool) if "mask" in file
                    else np.ones(kspace.shape[-1], dtype=bool))
            n = kspace.shape[2]
            cut = int(round(edge * n))
            samples = []
            for index in range(kspace.shape[0]):     # a slice at a time: a volume holds a gigabyte
                lines = np.fft.fftshift(
                    np.fft.ifft(np.fft.ifftshift(kspace[index][..., mask], axes=1), axis=1), axes=1)
                samples.append(np.moveaxis(np.concatenate([lines[:, :cut], lines[:, n - cut:]],
                                                          axis=1), 0, -1))
            xml = file["ismrmrd_header"][()]
        xml = xml.decode() if isinstance(xml, bytes) else str(xml)
        found = {tag: re.search(rf"<{tag}>(.*?)</{tag}>", xml)
                 for tag in ("systemVendor", "systemModel", "systemFieldStrength_T")}
        header = {tag: match.group(1).strip() for tag, match in found.items() if match}
        if "systemFieldStrength_T" in header:
            header["systemFieldStrength_T"] = float(header["systemFieldStrength_T"])
        names = [name.split(":")[0] for name in re.findall(r"<coilName>(.*?)</coilName>", xml)]
        if names:
            header["ReceiveCoilName"] = max(set(names), key=names.count)
        return cls.from_arrays(np.stack(samples), header)

    #*****************#
    #   correlation   #
    #*****************#
    @property
    def coils(self):
        return self.covariance.shape[0]

    @property
    def correlation(self):
        """The magnitude of the channels' noise correlation, zero on the diagonal."""
        level = np.sqrt(np.real(np.diag(self.covariance)))
        return np.abs(self.covariance / np.outer(level, level)) - np.eye(self.coils)

    def statistics(self):
        """What the array noise records hold: the mean over channels of the strongest
        partner, the strongest pair, the median pair, and the spread of the channels'
        noise levels (largest over smallest standard deviation)."""
        c, level = self.correlation, np.sqrt(np.real(np.diag(self.covariance)))
        return {"strongest_partner_mean": float(c.max(axis=1).mean()),
                "strongest_pair": float(c.max()),
                "median_pair": float(np.median(c[np.triu_indices(self.coils, 1)])),
                "level_spread": float(level.max() / level.min())}

    #****************#
    #   resistance   #
    #****************#
    def resistance(self):
        """The covariance scaled to a mean diagonal of one: the `noise_resistance` of a
        hardware.CoilArray with as many channels, in the file's channel order (which a
        geometric array does not share; a mapped array of the same coil does)."""
        return self.covariance / np.real(np.diag(self.covariance)).mean()

    #***************#
    #   own noise   #
    #***************#
    def own_noise(self, array):
        """The share of a channel's noise that is its own at which `array` has this
        reading's mean strongest partner (`share`)."""
        return self.share(array, self.statistics()["strongest_partner_mean"])

    @staticmethod
    def share(array, target):
        """The share of a channel's noise that is its own at which the geometric `array` (a
        hardware.CoilArray of loops) has `target` as its channels' mean strongest partner:
        the sample's share of the resistance comes from the geometry (`CoilArray.loaded`),
        the rest is the identity. The share is the geometry's as much as the data's (another
        stand-in geometry reads it otherwise), so it is taken against the array that plays
        it. NaN where no share between 0 and 0.999 gives `target` (the data correlate more
        than the geometry alone, or less than it ever does)."""
        sample = array.loaded(own_noise=0.0).noise_resistance

        def strongest(share):
            r = (1.0 - share) * sample + share * np.eye(len(array))
            level = np.sqrt(np.diag(r))
            return float((np.abs(r / np.outer(level, level))
                          - np.eye(len(array))).max(axis=1).mean())

        low, high = 0.0, 0.999
        if not strongest(high) <= target <= strongest(low):
            return float("nan")
        for _ in range(40):
            middle = 0.5 * (low + high)
            low, high = (middle, high) if strongest(middle) > target else (low, middle)
        return float(0.5 * (low + high))

    #************#
    #   record   #
    #************#
    def record(self, array, dataset, load, citation=None, url=None):
        """The Calibration of coils.loaded.own_noise this reading makes with `array`;
        `load` says what was in the coil."""
        share = round(self.own_noise(array), 2)
        made = self._calibration("coils.loaded.own_noise", share, dataset, load, citation, url)
        return made if np.isfinite(share) else dataclasses.replace(
            made, failed="the channels correlate as no share of this array's geometry makes "
                         "them: another stand-in geometry reads them")

    def record_correlation(self, dataset, load, citation=None, url=None):
        """The Calibration of coils.partner_correlation: the channels' mean strongest partner,
        the data's own number whatever the coil's geometry, which the console turns into
        the own share against the array on the floor (`share`)."""
        return self._calibration("coils.partner_correlation",
                                 round(self.statistics()["strongest_partner_mean"], 3), dataset,
                                 load, citation, url)

    def _calibration(self, leaf, number, dataset, load, citation, url):
        return Calibration(
            leaf=leaf, value=number, prior=(number, number),
            measured={"statistic": "magnitude of the noise correlation between channels "
                                   "(scan.calibrate.CovarianceReading.statistics)",
                      **{key: round(value, 3) for key, value in self.statistics().items()},
                      "samples": self.samples},
            source={"dataset": dataset, "citation": citation, "url": url},
            scanner={"vendor": str(self.header.get(
                         "Manufacturer", self.header.get("systemVendor", ""))).lower() or None,
                     "model": self.header.get("ManufacturersModelName",
                                              self.header.get("systemModel")),
                     "software": self.header.get("SoftwareVersions"),
                     "field_t": (None if self.header.get("systemFieldStrength_T") is None
                                 else float(self.header["systemFieldStrength_T"]))},
            coil={"channels": (self.coils,), "name": self.header.get("ReceiveCoilName")},
            sequence={"name": "noise", "family": ""},
            acquisition={"channels": self.coils, "rf": "no signal"},
            voxel={"load": load}, processing="sample covariance of the channels over all samples",
            date=datetime.date.today().strftime("%d/%m/%y"),
            note="the modelled array stands in for the coil's unpublished geometry; made by "
                 "scan.calibrate",
        )


#**************************************************************************************************#
#                                       Class ReceiverReading                                      #
#**************************************************************************************************#
#                                                                                                  #
# The receiver's colour: the noise power across the band, and the filter that leaves it.           #
#                                                                                                  #
#**************************************************************************************************#
class ReceiverReading:
    """The receiver's colour: the noise power across the spectral band, read off samples that
    hold noise only, every channel and transient apart (the last quarter of every transient,
    or a noise-only scan's vectors at the spectral band), on FRACTIONS of the band from its
    centre over its median; and the hardware.Receiver whose filter and decimation leave the
    nearest colour. The central fifth of the band is left out of the comparison: there a
    noise-only vector keeps its slow drift and a transient's tail the signal still in it.

    Attributes:
        power: The measured power on FRACTIONS, over its median.
        vectors: How many noise vectors it averages.
    """

    FRACTIONS = np.linspace(-0.5, 0.5, 512, endpoint=False)
    SPANS = range(2, 65)

    #**********#
    #   init   #
    #**********#
    def __init__(self, power, vectors):
        self.power = np.asarray(power, dtype=np.float64)
        self.vectors = int(vectors)

    #*****************#
    #   from arrays   #
    #*****************#
    @classmethod
    def from_arrays(cls, noise):
        """Read (points, ...) of noise, every column a vector of its own."""
        x = np.asarray(noise).reshape(np.shape(noise)[0], -1)
        x = x - x.mean(axis=0, keepdims=True)
        spectra = np.abs(np.fft.fftshift(np.fft.fft(x * np.hanning(x.shape[0])[:, None], axis=0),
                                         axes=0)) ** 2
        power = np.interp(cls.FRACTIONS, np.linspace(-0.5, 0.5, x.shape[0], endpoint=False),
                          spectra.mean(axis=1))
        return cls(power / np.median(power), x.shape[1])

    @classmethod
    def from_nifti(cls, source):
        """Read the last quarter of every transient of a NIfTI-MRS file with DIM_DYN (a path, or
        a loaded image), every channel apart."""
        x = _raw(source)[0]
        return cls.from_arrays(x[-x.shape[0] // 4:])

    #**************#
    #   receiver   #
    #**************#
    def miss(self, power):
        """The mean absolute log ratio of the measured colour to `power` over the band's
        outer four fifths, each over its median there."""
        kept = np.abs(self.FRACTIONS) >= 0.1
        measured, model = self.power[kept], np.asarray(power, dtype=np.float64)[kept]
        return float(np.mean(np.abs(np.log((measured / np.median(measured))
                                           / (model / np.median(model))))))

    def receiver(self, oversampling=8):
        """The hardware.Receiver of the span that leaves the nearest colour, or None where no
        filter does better than a flat band (a vendor whose files keep the band's middle, or
        whose roll-off the windowed sinc's family does not hold: compare `miss`)."""
        nearest = min(self.SPANS, key=lambda span: self.miss(
            Receiver(oversampling, span).power(self.FRACTIONS)))
        found = Receiver(oversampling, nearest)
        flat = self.miss(np.ones_like(self.FRACTIONS))
        return found if self.miss(found.power(self.FRACTIONS)) < flat else None


#**************************************************************************************************#
#                                         Class GIRFReading                                        #
#**************************************************************************************************#
#                                                                                                  #
# One axis's gradient impulse response, read off a phantom's phase under test gradients.           #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass(frozen=True)
class GIRFReading:
    """One axis's gradient impulse response, read off a phantom's phase under test
    gradients.

    The thin-slice, phase-encoded measurement (Vannesjo et al. 2013, MRM 69:583, in the
    form of Bacon's GIRF_PE_Python, which the package's Prisma response came from): a
    water phantom's signal at known positions (thin slices offset along the axis, phase
    encoded in plane) over a long readout while a test gradient plays on the axis
    (triangles of many amplitudes, both polarities, one run each), and the same
    positions' signal with no gradient, the reference. Per run and position the phase
    over the reference, unwrapped, has as its derivative the frequency the field at
    that place makes, over gammabar a field in millitesla; per time point the solid
    harmonics to first order are fitted over the positions ([1, x, y, z]: the B0 term
    in mT, the three gradient terms in mT/m, each per mT/m of input; a term the positions
    do not resolve, slices along one axis alone, comes out zero); per term the response
    is the runs' spectra against the inputs' by least squares over the runs, sum of
    O conj(I) over the sum of |I|^2 plus `regularizer` of the peak input power (the
    deposit's regularized division: where the inputs carry no power the response is
    nothing, not noise; the self term is fitted as its deviation from the nominal
    waveform and stored as the full response, one plus it, as resources.GIRF takes it).
    Three axes' readings make the scanner's response (`girf`).

    Args:
        axis: The input axis, "x", "y" or "z".
        freq_hz: The frequency grid, ascending, both signs.
        terms: {"b0", "x", "y", "z": the complex response on the grid}.
    """

    TERMS = ("b0", "x", "y", "z")

    axis: str
    freq_hz: np.ndarray
    terms: dict
    runs: int
    positions: int
    dwell_s: float

    #*****************#
    #   from arrays   #
    #*****************#
    @classmethod
    def from_arrays(cls, axis, inputs_mt_m, signals, references, positions_mm, dwell_s,
                    gammabar_hz_per_mt=42576.0, regularizer=1e-3):
        """`inputs_mt_m` (runs, points): each run's test waveform on the readout's grid,
        signed; `signals` (runs, positions, points) complex, the positions' signal under
        each run; `references` (positions, points), or (repeats, positions, points) to
        average, with no gradient; `positions_mm` (positions, 3)."""
        inputs = np.asarray(inputs_mt_m, dtype=np.float64)
        signals = np.asarray(signals)
        references = np.asarray(references)
        if references.ndim == 3:
            references = references.mean(axis=0)
        if inputs.shape != (signals.shape[0], signals.shape[2]):
            raise ValueError("the inputs are not one waveform per run on the signals' grid")
        # the phase each position gains over the reference, sample to sample: the field
        # there, averaged over the dwell (undone below as the dwell's sinc and half-sample
        # delay on the spectra, exact for the average)
        phase = np.unwrap(np.angle(signals * np.conj(references)[None]), axis=-1)
        field = np.diff(phase, axis=-1, prepend=phase[..., :1]) / (2.0 * np.pi * gammabar_hz_per_mt
                                                                   * dwell_s)
        basis = np.column_stack([np.ones(signals.shape[1]),
                                 np.asarray(positions_mm, dtype=np.float64) / 1e3])
        coefficients = np.einsum("mp,kpt->kmt", np.linalg.pinv(basis), field)
        f = np.fft.fftfreq(inputs.shape[1], dwell_s)
        spectra_in = np.fft.fft(inputs, axis=-1)
        spectra_out = np.fft.fft(coefficients, axis=-1) / (np.sinc(f * dwell_s)
                                                            * np.exp(-1j * np.pi * f * dwell_s))
        # the self term as its deviation from the nominal waveform (the regularizer then
        # weighs on the deviation, not on the one it rides on), the one put back after
        spectra_out[:, 1 + "xyz".index(axis)] -= spectra_in
        power = np.abs(spectra_in) ** 2
        denominator = power.sum(axis=0) + regularizer * power.max()
        order = np.fft.fftshift(np.arange(inputs.shape[1]))
        terms = {term: ((spectra_out[:, m] * np.conj(spectra_in)).sum(axis=0) / denominator)[order]
                 for m, term in enumerate(cls.TERMS)}
        terms[axis] = terms[axis] + 1.0
        return cls(axis=str(axis),
                   freq_hz=np.fft.fftshift(np.fft.fftfreq(inputs.shape[1], dwell_s)),
                   terms=terms, runs=int(inputs.shape[0]), positions=int(signals.shape[1]),
                   dwell_s=float(dwell_s))

    #**************#
    #   the girf   #
    #**************#
    @staticmethod
    def girf(readings, name):
        """The scanner's response (resources.GIRF) from the three axes' readings, {axis:
        GIRFReading}, named `name`; GIRF.save keeps it for a profile."""
        from mrsandbox.resources.girf import GIRF

        if set(readings) != set("xyz"):
            raise ValueError(f"the three axes are needed, {sorted(readings)} given")
        return GIRF({axis: {term: (reading.freq_hz, response)
                            for term, response in reading.terms.items()}
                     for axis, reading in readings.items()}, name=name)


#**************************************************************************************************#
#                                         Class TaskReading                                        #
#**************************************************************************************************#
#                                                                                                  #
# What a functional run's transients say of the levels' change with the task: band areas at task  #
# over rest.                                                                                       #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass(frozen=True)
class TaskReading:
    """What a functional run's transients say of the levels' change with the task: the
    transients combined and registered (`_registered`), the mean spectrum of the transients
    at rest (before the task's response has begun) and at task (the response past a half),
    each phased on NAA, and each band's real area above the line through its flanks (the
    neighbours' tails) at task over rest less one, raw (`effects`) and over the creatine
    band's (`over_tcr`, the amplitude's wander taken out); model free, so a band holds what
    lies in it (glutamate's its glutamine).

    Attributes:
        effects, over_tcr: {band: fraction} as above.
        transients, task_transients, rest_transients: How many the run holds and the blocks took.
        tr_s: The time between transients.
        header: What the file says of the scanner and the sequence.
    """

    effects: dict
    over_tcr: dict
    transients: int
    task_transients: int
    rest_transients: int
    coils: int
    tr_s: float
    f0_mhz: float
    header: dict

    # the bands, ppm, and the metabolite each stands for; a flank this wide either side carries
    # the line the area is read above
    BANDS = {"Glu": (2.25, 2.45), "NAA": (1.95, 2.08), "Lac": (1.22, 1.42), "Ins": (3.48, 3.60),
             "GABA": (1.85, 1.95), "tCr": (2.95, 3.10)}
    FLANK_PPM = 0.08

    #*****************#
    #   from arrays   #
    #*****************#
    @classmethod
    def from_arrays(cls, data, dwell_s, f0_mhz, tr_s, paradigm, header=None, rise_s=60.0,
                    apodization_hz=3.0):
        """`data` (npoints, coils, transients) raw FIDs of a functional run, `paradigm` the
        scan.paradigm.Paradigm it was played to; the response the blocks are cut by rises
        and decays with `rise_s`."""
        x = np.asarray(data)
        fids = _registered(_combined(x, dwell_s=dwell_s, f0_mhz=f0_mhz), dwell_s, f0_mhz)
        n = fids.shape[0]
        response = paradigm.response(np.arange(fids.shape[1]) * tr_s, rise_s, rise_s)
        blocks = {"rest": response < 0.05, "task": response > 0.5}
        sign, _, hz = _axis(fids.mean(axis=1), dwell_s, f0_mhz, WATER_PPM)
        window = np.exp(-np.pi * apodization_hz * np.arange(n) * dwell_s)
        ppm = WATER_PPM + sign * hz / f0_mhz
        areas = {}
        for block, inside in blocks.items():
            spectrum = np.fft.fftshift(np.fft.fft(fids[:, inside].mean(axis=1) * window, 16 * n))
            naa = (ppm > cls.BANDS["NAA"][0]) & (ppm < cls.BANDS["NAA"][1])
            real = (spectrum * np.exp(-1j * np.angle(spectrum[naa].sum()))).real
            areas[block] = {}
            for name, (lo, hi) in cls.BANDS.items():
                inside = (ppm > lo) & (ppm < hi)
                flanks = (((ppm > lo - cls.FLANK_PPM) & (ppm <= lo))
                          | ((ppm >= hi) & (ppm < hi + cls.FLANK_PPM)))
                line = np.polyval(np.polyfit(ppm[flanks], real[flanks], 1), ppm[inside])
                areas[block][name] = float((real[inside] - line).sum())
        effects = {name: areas["task"][name] / areas["rest"][name] - 1.0 for name in cls.BANDS}
        return cls(effects=effects,
                   over_tcr={name: (1.0 + effects[name]) / (1.0 + effects["tCr"]) - 1.0
                             for name in cls.BANDS},
                   transients=int(fids.shape[1]), task_transients=int(blocks["task"].sum()),
                   rest_transients=int(blocks["rest"].sum()), coils=int(x.shape[1]),
                   tr_s=float(tr_s), f0_mhz=float(f0_mhz), header=dict(header or {}))

    #*************#
    #   records   #
    #*************#
    def record_effect(self, name, voxel, dataset, presets=(), citation=None, url=None,
                      stimulus=None, spread=0.03):
        """The Calibration of fmrs.effect.<name>: the band's change over the creatine band's,
        the prior `spread` either side (the band reading's own precision, stated); no
        fallback, this stimulus's (`stimulus` says which)."""
        value = self.over_tcr[name]
        sequence = voxel.scan.sequence
        return Calibration(
            leaf=f"fmrs.effect.{name}", value=float(round(value, 4)),
            prior=(round(value - spread, 4), round(value + spread, 4)),
            measured={"statistic": f"the {name} band's real area at task over rest less one, "
                                   "over the creatine band's (scan.calibrate.TaskReading)",
                      "band_ppm": list(self.BANDS[name]), "raw": round(self.effects[name], 4),
                      "over_tcr": round(value, 4), "stimulus": stimulus,
                      "task_transients": self.task_transients,
                      "rest_transients": self.rest_transients},
            source={"dataset": dataset, "citation": citation, "url": url},
            scanner=_scanner(self.header, self.f0_mhz),
            coil={"channels": (self.coils,), "name": self.header.get("ReceiveCoilName")},
            sequence={"name": self.header.get("SequenceName") or type(sequence).__name__,
                      "family": type(sequence).__name__, "te_s": self.header.get("EchoTime"),
                      "tr_s": self.tr_s, "simulated_as": type(sequence).__name__},
            acquisition={"transients": self.transients, "tr_s": self.tr_s},
            voxel={"size_mm": voxel.size_mm, "simulated_brain": voxel.scan.brain.name,
                   "simulated_position_mm": tuple(voxel.position_mm)},
            processing="the transients combined and registered, the rest and task blocks' mean "
                       "spectra phased on NAA, the bands' real areas",
            date=datetime.date.today().strftime("%d/%m/%y"), presets=tuple(presets),
            fallback=False, note="one run; made by scan.calibrate")


#**************************************************************************************************#
#                                        Class WaterReading                                        #
#**************************************************************************************************#
#                                                                                                  #
# The residual water and the receiver delay of one suppressed acquisition against its reference.   #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass(frozen=True)
class WaterReading:
    """What one suppressed acquisition and its water reference say of the scanner's
    water suppression and receiver: the residual water as the exponentials of the mean
    suppressed FID at t = 0 (`_exponentials`) that are water (broad ones within 0.4 ppm of
    the carrier, the leak wherever the field puts it, and narrow ones within NARROW_PPM, the
    voxel's own; a narrow line farther off is a metabolite's) over the reference's mean FID
    at t = 0, both combined with the suppressed file's own weights;
    the receiver delay as the phase of NAA against the reference's water over their
    distance, a first-order phase (NAA's peak in the suppressed FID with the reference's
    phase taken out of it sample for sample, Klose 1990, Magn Reson Med 14:26, which takes
    the eddy currents' phase with it and leaves a delay's), BEYOND the phase NAA's peak
    carries with no delay (its coupled neighbours, the macromolecules and the residual's
    wing lie under 2.01 ppm; the twin says how much, `intrinsic_phase_deg`); and the
    residual's phase beyond the line through NAA and creatine, whose side (past a quarter
    turn: inverted) signs it.

    Attributes:
        residual_over_full: The residual water at t = 0 over the reference's, positive.
        residual_over_dry_max: The same over the maximum of the FID without its water.
        water_phase_deg: The residual's phase against the metabolites, the line taken out.
        naa_phase_deg: NAA's phase against the reference's water as measured.
        naa_offset_hz: NAA's distance from the reference's water, the ppm way round, in hertz
            (negative).
        common_phase: Whether the scan and its reference hold one phase, which the delay is
            read against: not where each starts at a zero phase (a scanner's combined export
            phases every file on its own first sample), nor where the caller says so.
        dry_amplitude: The FID without its water at t = 0, in the data's units, the twin's
            scale.
        residual_fid: The residual water as the data show it, its fitted components narrow and
            broad, turned so its line has `water_phase_deg` against the metabolites' frame.
        water_t2star_s: The voxel's own water's decay: the reference's parts fitted the same
            way, their amplitude-weighted T2*.
        leak_over_full: The residual's broad part (decaying faster than LEAK_BELOW of the
            voxel's own water, the water outside the voxel the localization leaks) at t = 0
            over the reference's; inside `residual_over_full`, which is the total.
        leak_t2star_s, leak_offset_hz: The heaviest broad part's decay and its frequency
            from the carrier.
        leak_phase_deg: The broad parts' phase against the narrow ones'.
        eddy_transient_rad: The reference's phase 5 ms after its first sample beyond the
            line through its phase over 20 to 60 ms, in the engine's convention (the file's
            axis sign undone).
    """

    residual_over_full: float
    residual_over_dry_max: float
    water_phase_deg: float
    naa_phase_deg: float
    naa_offset_hz: float
    common_phase: bool
    dry_amplitude: float
    residual_fid: np.ndarray
    water_t2star_s: float
    leak_over_full: float
    leak_t2star_s: float
    leak_offset_hz: float
    leak_phase_deg: float
    eddy_transient_rad: float
    transients: int
    reference_transients: int
    npoints: int
    coils: int
    dwell_s: float
    f0_mhz: float
    header: dict

    # the water the localization leaks decays faster than the voxel's own: a part of the
    # residual below this share of the reference's T2* is leak (the voxel's own water spreads
    # to about there across the voxel's shim)
    LEAK_BELOW = 0.7
    # a narrow part farther from the carrier than this is a metabolite's line, not water
    NARROW_PPM = 0.15

    #*****************#
    #   from arrays   #
    #*****************#
    @classmethod
    def from_arrays(cls, data, reference, dwell_s, f0_mhz, header=None, common_phase=True):
        """`data` and `reference` (npoints, coils, transients) of the same voxel, the
        suppressed run and its unsuppressed reference, in the standard's frame (the
        carrier at 4.65 ppm); `common_phase` False for a reference acquired or exported
        apart from its run, whose phase is not the run's: no delay is read against it."""
        suppressed = _combined(data, dwell_s=dwell_s, f0_mhz=f0_mhz).mean(axis=1)
        reference_fid = _combined(reference, like=data, dwell_s=dwell_s,
                                  f0_mhz=f0_mhz).mean(axis=1)
        m = min(1024, suppressed.size)
        # the voxel's own water: the reference's decaying exponentials within 0.4 ppm of the
        # carrier, their weighted T2*, and the full water at t = 0 as their sum (a receiver's
        # filter dips the first sample)
        own_freqs, own_damping, own_amplitudes = _exponentials(reference_fid[:m], dwell_s)
        own = (np.abs(own_freqs) < 0.4 * f0_mhz) & (own_damping < 0.0)
        weights = np.abs(own_amplitudes[own])
        own_t2star = float((weights / -own_damping[own]).sum() / weights.sum())
        full = float(abs(own_amplitudes[own].sum()))
        # the residual water at t = 0: the suppressed FID's decaying exponentials that are broad
        # (the water the localization leaks, wherever the field puts it within 0.4 ppm) or
        # within NARROW_PPM of the carrier (the voxel's own residual)
        freqs, damping, amplitudes = _exponentials(suppressed[:m], dwell_s)
        broad = damping < -1.0 / (cls.LEAK_BELOW * own_t2star)
        water = ((np.abs(freqs) < 0.4 * f0_mhz) & (damping < 0.0)
                 & (broad | (np.abs(freqs) < cls.NARROW_PPM * f0_mhz)))
        residual = complex(amplitudes[water].sum())
        t2star, broad = -1.0 / damping[water], broad[water]
        leak, narrow = (complex(amplitudes[water][broad].sum()),
                        complex(amplitudes[water][~broad].sum()))
        heaviest = int(np.argmax(np.abs(amplitudes[water][broad]))) if broad.any() else None
        t = np.arange(suppressed.size) * dwell_s
        fitted = sum(a * np.exp((1j * 2.0 * np.pi * f + d) * t)
                     for f, d, a in zip(freqs[water], damping[water], amplitudes[water]))
        dry = suppressed - fitted
        # the first-order phase: the complex peaks of the mean spectrum, NAA phased to zero
        lines = _lines(suppressed, dwell_s, f0_mhz, WATER_PPM)
        (naa, f_naa), (creatine, f_cr), (residual_line, f_water) = (lines["NAA"], lines["Cr"],
                                                                    lines["water"])
        slope = float(np.angle(creatine / naa)) / (f_cr - f_naa)    # radians per hertz
        beyond = float(np.degrees(np.angle(np.exp(
            1j * (np.angle(residual_line / naa) - slope * (f_water - f_naa))))))
        sign = _axis(suppressed, dwell_s, f0_mhz, WATER_PPM)[0]
        # NAA against the unsuppressed water: its peak with the reference's phase taken out,
        # which puts the water on the carrier
        against, f_against = _lines(suppressed * np.exp(-1j * np.angle(reference_fid)), dwell_s,
                                    f0_mhz, WATER_PPM)["NAA"]
        return cls(residual_over_full=abs(residual) / full,
                   residual_over_dry_max=abs(residual) / float(np.abs(dry).max()),
                   water_phase_deg=beyond,
                   naa_phase_deg=float(np.degrees(np.angle(against))),
                   naa_offset_hz=float(f_against - WATER_PPM * f0_mhz),
                   common_phase=common_phase and not all(
                       abs(np.angle(np.asarray(file)[0].sum())) < 1e-6
                       for file in (data, reference)),
                   dry_amplitude=float(np.abs(dry[0])),
                   # in the engine's convention, as `_lines` reads the phases (a file stored as
                   # the conjugate: the FID conjugated), turned so its line has `beyond` against
                   # the metabolites' frame
                   residual_fid=(fitted if sign > 0 else np.conj(fitted))
                   * np.exp(1j * (np.radians(beyond) - np.angle(residual_line))),
                   water_t2star_s=own_t2star,
                   leak_over_full=abs(leak) / full,
                   leak_t2star_s=float(t2star[broad][heaviest]) if heaviest is not None else 0.0,
                   leak_offset_hz=(float(freqs[water][broad][heaviest]) if heaviest is not None
                                   else 0.0),
                   leak_phase_deg=(float(np.degrees(np.angle(leak / narrow)))
                                   if heaviest is not None and narrow != 0.0 else 0.0),
                   eddy_transient_rad=sign * _eddy_transient(np.unwrap(np.angle(reference_fid)),
                                                             dwell_s),
                   transients=int(np.asarray(data).shape[2]),
                   reference_transients=int(np.asarray(reference).shape[2]),
                   npoints=int(suppressed.size), coils=int(np.asarray(data).shape[1]),
                   dwell_s=float(dwell_s), f0_mhz=float(f0_mhz),
                   header=dict(header or {}))

    @classmethod
    def from_nifti(cls, source, reference=None):
        """From two NIfTI-MRS files with the transients apart: the suppressed run and its
        reference, or with no reference the water transients the run interleaves with its
        own (`_raw`)."""
        data, dwell_s, f0_mhz, header = _raw(source)
        water, dwell_ref, _, _ = _raw(source, water=True) if reference is None else _raw(reference)
        if water.shape[2] == 0:
            raise ValueError("the run interleaves no water transients; give its water reference")
        if abs(dwell_ref - dwell_s) > 1e-9:
            raise ValueError("the reference is sampled at another dwell than the scan")
        return cls.from_arrays(data, water, dwell_s, f0_mhz, header)

    #****************#
    #   conditions   #
    #****************#
    def _conditions(self, voxel, dataset, citation, url):
        sequence = voxel.scan.sequence
        return dict(
            source={"dataset": dataset, "citation": citation, "url": url},
            scanner=_scanner(self.header, self.f0_mhz),
            coil={"channels": (self.coils,), "name": self.header.get("ReceiveCoilName")},
            sequence={"name": self.header.get("SequenceName") or type(sequence).__name__,
                      "family": type(sequence).__name__,
                      "te_s": self.header.get("EchoTime"),
                      "tr_s": self.header.get("RepetitionTime"),
                      "simulated_as": type(sequence).__name__},
            acquisition={"npoints": self.npoints, "bandwidth_hz": 1.0 / self.dwell_s,
                         "transients": self.transients,
                         "reference_transients": self.reference_transients,
                         "water_suppressed": True},
            voxel={**({"load": voxel.scan.brain.name}
                      if isinstance(voxel.scan.brain, Phantom) else {}),
                   "size_mm": voxel.size_mm, "simulated_brain": voxel.scan.brain.name,
                   "simulated_position_mm": tuple(voxel.position_mm)},
            date=datetime.date.today().strftime("%d/%m/%y"),
            note="one acquisition; made by scan.calibrate")

    #***************#
    #   the delay   #
    #***************#
    def intrinsic_phase_deg(self, voxel, gauss_hz=None, seeds=3):
        """The phase NAA's peak carries against the unsuppressed water's with no delay: the
        twin's sources but its water, rendered at a zero delay and a zero phase (as broad
        as `gauss_hz` says, the acquisition's own width), plus the residual water as the
        data show it (its fitted components, the broad ones the localization leaks among
        them, at their phase against the metabolites, scaled by the FIDs without their
        water at t = 0), the median over `seeds` draws. What the sequence's own evolution,
        the macromolecules and the residual's wing put under 2.01 ppm, which a delay
        reading must take out."""
        t = np.arange(self.npoints) * self.dwell_s
        # the twin into the standard's frame
        turn = np.exp(-2j * np.pi * WATER_PPM * voxel._f0_mhz() * t)
        phases = []
        for seed in range(seeds):
            truth = _stated(voxel, seed, {"acquisition.phase_deg": 0.0,
                                          "acquisition.eddy_std_rad": 0.0})
            if gauss_hz is not None:
                dict.__setitem__(truth.lineshape, "gauss_hz", float(gauss_hz))
            parts = voxel._component_fids(truth, self.npoints, self.dwell_s)
            dry = sum(np.asarray(fid) for name, fid in parts.items()
                      if name not in ("water", "oov")) * turn
            lines = _lines(dry + (abs(dry[0]) / self.dry_amplitude) * self.residual_fid,
                           self.dwell_s, voxel._f0_mhz(), WATER_PPM)
            phases.append(np.degrees(np.angle(lines["NAA"][0])))
        return float(np.median(phases))

    def delay_s(self, voxel, gauss_hz=None):
        """The receiver delay: NAA's measured phase against the reference's water beyond
        the twin's intrinsic one, over NAA's distance from the water; negative when the
        first sample sits before the echo top."""
        return float(np.radians(self.naa_phase_deg - self.intrinsic_phase_deg(voxel, gauss_hz))
                     / (2.0 * np.pi * self.naa_offset_hz))

    #*************#
    #   records   #
    #*************#
    def record_residual(self, voxel, dataset, presets=(), citation=None, url=None):
        """The Calibration of water.adjusted_residual: the residual over the full water,
        signed by its side (inverted past a quarter turn), the prior a quarter either side."""
        value = self.residual_over_full * (-1.0 if abs(self.water_phase_deg) > 90.0 else 1.0)
        return Calibration(
            leaf="water.adjusted_residual", value=float(round(value, 6)),
            prior=tuple(sorted((round(0.75 * value, 6), round(1.25 * value, 6)))),
            measured={"statistic": "residual water at t = 0 (the suppressed FID's broad "
                                   "exponentials within 0.4 ppm of the carrier and its narrow "
                                   "ones within 0.15 ppm) over the water reference's, signed by "
                                   "its phase against the metabolites "
                                   "(scan.calibrate.WaterReading)",
                      "residual_over_full": round(self.residual_over_full, 6),
                      "over_dry_maximum": round(self.residual_over_dry_max, 3),
                      "phase_deg": round(self.water_phase_deg, 1),
                      "inverted": abs(self.water_phase_deg) > 90.0},
            processing="NIfTI-MRS, the suppressed file's noise-whitened SVD coil combination on "
                       "both files, the water exponentials (broad within 0.4 ppm of the carrier, "
                       "narrow within 0.15 ppm) at t = 0 over the reference FID at t = 0",
            presets=tuple(presets), **self._conditions(voxel, dataset, citation, url))

    def record_leak(self, voxel, dataset, presets=(), citation=None, url=None):
        """The Calibration of oov.fraction: the residual's broad part over the full water, the
        prior a quarter either side."""
        value = self.leak_over_full
        return Calibration(
            leaf="oov.fraction", value=float(round(value, 6)),
            prior=(round(0.75 * value, 6), round(1.25 * value, 6)),
            measured={"statistic": "the broad exponentials of the suppressed mean FID within "
                                   "0.4 ppm of the carrier (decaying faster than 0.7 of the "
                                   "reference's own T2*) at t = 0 over the reference's full "
                                   "water (scan.calibrate.WaterReading)",
                      "over_full": round(value, 6),
                      "water_t2star_ms": round(1000.0 * self.water_t2star_s, 1),
                      "t2star_ms": round(1000.0 * self.leak_t2star_s, 1),
                      "offset_hz": round(self.leak_offset_hz, 2),
                      "phase_vs_residual_deg": round(self.leak_phase_deg, 1)},
            processing="NIfTI-MRS, the suppressed file's noise-whitened SVD coil combination on "
                       "both files, the exponentials within 0.4 ppm of the carrier split at 0.7 "
                       "of the reference's amplitude-weighted T2*",
            presets=tuple(presets), **self._conditions(voxel, dataset, citation, url))

    def record_eddy(self, voxel, dataset, presets=(), citation=None, url=None):
        """The Calibration of acquisition.eddy_transient_rad: the reference's phase 5 ms after
        its first sample beyond the line through its phase over 20 to 60 ms, in the engine's
        convention, the prior a quarter either side of it (one subject's own; a population's
        record is a spread about zero); no fallback, this scanner's."""
        value = self.eddy_transient_rad
        return Calibration(
            leaf="acquisition.eddy_transient_rad", value=float(round(value, 4)),
            prior=tuple(sorted((round(0.75 * value, 4), round(1.25 * value, 4)))),
            measured={"statistic": "the water reference's phase 5 ms after its first sample "
                                   "beyond the line through its unwrapped phase over 20 to "
                                   "60 ms, in the engine's convention "
                                   "(scan.calibrate.WaterReading)",
                      "at_5ms_rad": round(value, 4)},
            processing="NIfTI-MRS, noise-whitened SVD coil combination, the reference's mean "
                       "FID; its unwrapped phase against the line through 20 to 60 ms, the "
                       "file's axis sign undone",
            # the rule: a phase past a quarter turn 5 ms in is no scanner's transient
            failed=("" if abs(value) <= 0.5 * np.pi
                    else f"the phase 5 ms in ({value:.2f} rad) is past a quarter turn"),
            presets=tuple(presets), fallback=False,
            **self._conditions(voxel, dataset, citation, url))

    def record_delay(self, voxel, dataset, presets=(), citation=None, url=None, gauss_hz=None,
                     seeds=3):
        """The Calibration of acquisition.delay_s: NAA's phase against the reference's water
        beyond the twin's intrinsic one (the twin as broad as `gauss_hz`, drawn `seeds`
        times), over their distance, a delay of the samples against the echo top; no
        fallback, this scanner's."""
        intrinsic = self.intrinsic_phase_deg(voxel, gauss_hz, seeds)
        beyond = float(np.angle(np.exp(1j * np.radians(self.naa_phase_deg - intrinsic))))
        delay = beyond / (2.0 * np.pi * self.naa_offset_hz)
        return Calibration(
            leaf="acquisition.delay_s", value=float(round(delay, 7)),
            prior=tuple(sorted((round(0.75 * delay, 7), round(1.25 * delay, 7)))),
            measured={"statistic": "phase of NAA against the water reference's water beyond the "
                                   "twin's intrinsic phase, over their frequency difference, as "
                                   "seconds (scan.calibrate.WaterReading)",
                      "delay_us": round(1e6 * delay, 1),
                      "naa_phase_deg": round(self.naa_phase_deg, 1),
                      "intrinsic_phase_deg": round(intrinsic, 1), "twin": TWIN_VERSION,
                      "naa_offset_hz": round(self.naa_offset_hz, 1)},
            processing="NIfTI-MRS, the suppressed file's noise-whitened SVD coil combination on "
                       "both files, the reference's phase taken out of the suppressed mean FID "
                       "sample for sample, its spectrum sixteenfold zero filled, the peak's "
                       "value the mean within 1.5 Hz of its maximum",
            # the rules: a scan and a reference that hold no common phase (each phased on its
            # own first sample, or acquired apart) give no delay; past a quarter turn from the
            # twin's, NAA's phase cannot tell a delay from an inverted or misplaced line (at 3 T
            # under 1 ms, half way to the phase's wrap)
            failed=("the scan and its reference hold no common phase (each phased on its own "
                    "first sample, or acquired apart): no delay is read against it"
                    if not self.common_phase else "" if abs(beyond) <= 0.5 * np.pi else
                    "NAA's phase lies past a quarter turn from the twin's: an inverted or "
                    "misplaced line, not a delay"),
            presets=tuple(presets), fallback=False,
            **self._conditions(voxel, dataset, citation, url))

