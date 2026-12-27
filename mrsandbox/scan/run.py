####################################################################################################
#                                              run.py                                              #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 27/09/26                                                                                #
#                                                                                                  #
# Purpose: What a run's recordings say of the scanner and the subject over the transients, read    #
#          off any scan that has them: the drift, wander, jitters, breathing and motion events     #
#          from the transients' own tracks, the breathing and the heart from a physiological       #
#          trace (a belt and a pulse oximeter, as BIDS ships them), the head's motion from a 4D    #
#          image series registered volume by volume (the same subject under an image and a         #
#          spectrum).                                                                              #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import dataclasses
import datetime
import gzip
import json
import pathlib
import subprocess
import tempfile

import numpy as np

from mrsandbox.database.nuclei import GAMMA_MHZ_PER_T
from mrsandbox.scan.calibrations import Calibration

#***************#
#   constants   #
#***************#
# the bands the rates are looked for in, in hertz: breathing 6 to 36 a minute, the heart 36 to 150
BANDS = {"respiratory": (0.1, 0.6), "cardiac": (0.6, 2.5)}
# a framewise displacement past which a volume is a motion event (Power et al. 2012's threshold),
# and the head's radius that turns a rotation into millimetres at the cortex
EVENT_MM, HEAD_MM = 0.5, 50.0
# why a series without a motion event gives no event size
NO_EVENT = "the series holds no motion event: no event's size to read"


def _conditions(header, dataset, citation, url, what):
    field = header.get("MagneticFieldStrength")
    if field is None and header.get("SpectrometerFrequency"):
        field = round(float(header["SpectrometerFrequency"]) / GAMMA_MHZ_PER_T["1H"], 2)
    return dict(source={"dataset": dataset, "citation": citation, "url": url},
                scanner={"vendor": str(header.get("Manufacturer", "")).lower() or None,
                         "model": header.get("ManufacturersModelName"),
                         "software": header.get("SoftwareVersions"),
                         "field_t": None if field is None else float(field)},
                coil={"channels": (), "name": header.get("ReceiveCoilName")},
                sequence={"name": header.get("SequenceName") or what, "family": "",
                          "te_s": header.get("EchoTime"), "tr_s": header.get("RepetitionTime")},
                date=datetime.date.today().strftime("%d/%m/%y"), carried_by="subject",
                note=f"one {what}; made by scan.run")


#**************************************************************************************************#
#                                        Class PhysioReading                                       #
#**************************************************************************************************#
#                                                                                                  #
# The breathing and the heart of a subject off a physiological recording made during a scan.       #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass(frozen=True)
class PhysioReading:
    """The breathing and the heart of a subject off a physiological recording made during a
    scan (a respiratory belt, a pulse oximeter): each rate the dominant frequency of its
    trace in its band. Any scanner's, any scan's: the subject breathes the same under an
    image and a spectrum.

    Attributes:
        resp_hz: The breathing rate in hertz (None without a respiratory trace).
        cardiac_hz: The heart rate in hertz (None without a cardiac trace).
        duration_s: How long the recording is.
        header: What the scan's sidecar says of the scanner and the sequence.
    """

    resp_hz: float
    cardiac_hz: float
    duration_s: float
    header: dict

    #*****************#
    #   from arrays   #
    #*****************#
    @classmethod
    def from_arrays(cls, traces, sampling_hz, header=None):
        """`traces` {"respiratory": ..., "cardiac": ...} (either may be missing) sampled at
        `sampling_hz`. A rate is the trace's dominant frequency inside its band, the trace
        detrended by a cubic."""
        rates = {}
        for name, (low, high) in BANDS.items():
            if name not in traces:
                continue
            x = np.asarray(traces[name], dtype=float)
            x = x - np.polyval(np.polyfit(np.arange(x.size), x, 3), np.arange(x.size))
            frequencies = np.fft.rfftfreq(x.size, 1.0 / sampling_hz)
            power = np.abs(np.fft.rfft(x)) ** 2
            inside = (frequencies > low) & (frequencies < high)
            if not inside.any():
                raise ValueError(f"the trace is too short for a rate between {low} and {high} Hz")
            rates[name] = float(frequencies[inside][power[inside].argmax()])
        length = max(len(trace) for trace in traces.values())
        return cls(resp_hz=rates.get("respiratory"), cardiac_hz=rates.get("cardiac"),
                   duration_s=length / float(sampling_hz), header=dict(header or {}))

    @classmethod
    def from_bids(cls, path, sidecar=None, scan_sidecar=None):
        """A BIDS physio file (*_physio.tsv.gz) with its JSON (`sidecar`, else the file's own or
        the dataset's by inheritance) naming the columns and the sampling frequency;
        `scan_sidecar` the scan's JSON for the scanner."""
        path = pathlib.Path(path)
        if sidecar is None:
            sidecar = _sidecar(path, "_physio.json")
        meta = json.loads(pathlib.Path(sidecar).read_text())
        with gzip.open(path, "rt") if path.suffix == ".gz" else open(path) as file:
            data = np.loadtxt(file)
        columns = {name.lower(): data[:, k] for k, name in enumerate(meta["Columns"])
                   if k < data.shape[1]}
        traces = {name: columns[key] for name in BANDS for key in columns
                  if key.startswith(name[:4])}
        header = json.loads(pathlib.Path(scan_sidecar).read_text()) if scan_sidecar else (
            json.loads(_sidecar(path, "_bold.json").read_text())
            if _sidecar(path, "_bold.json") else {})
        return cls.from_arrays(traces, float(meta["SamplingFrequency"]), header)

    #*************#
    #   records   #
    #*************#
    def record_breathing(self, dataset, citation=None, url=None):
        """The Calibration of run.resp_freq_hz: the breathing rate, the prior a quarter either
        side."""
        value = float(round(self.resp_hz, 4))
        return Calibration(leaf="run.resp_freq_hz", value=value,
                           prior=(round(0.75 * value, 4), round(1.25 * value, 4)),
                           measured={"statistic": "the dominant frequency of the respiratory "
                                                  "trace between 0.1 and 0.6 Hz "
                                                  "(scan.run.PhysioReading)",
                                     "per_minute": round(60.0 * value, 1),
                                     "duration_s": round(self.duration_s, 1)},
                           acquisition={"sampling": "a respiratory belt during the scan"}, voxel={},
                           processing="the trace detrended by a cubic, its power spectrum's peak "
                                      "in the band",
                           **_conditions(self.header, dataset, citation, url,
                                         "physiological recording"))

    def record_heart(self, dataset, citation=None, url=None):
        """The Calibration of run.cardiac_hz: the heart rate, the prior a quarter either
        side."""
        value = float(round(self.cardiac_hz, 4))
        return Calibration(leaf="run.cardiac_hz", value=value,
                           prior=(round(0.75 * value, 4), round(1.25 * value, 4)),
                           measured={"statistic": "the dominant frequency of the cardiac trace "
                                                  "between 0.6 and 2.5 Hz "
                                                  "(scan.run.PhysioReading)",
                                     "per_minute": round(60.0 * value, 1),
                                     "duration_s": round(self.duration_s, 1)},
                           acquisition={"sampling": "a pulse oximeter during the scan"}, voxel={},
                           processing="the trace detrended by a cubic, its power spectrum's peak "
                                      "in the band",
                           **_conditions(self.header, dataset, citation, url,
                                         "physiological recording"))


#**************************************************************************************************#
#                                        Class MotionReading                                       #
#**************************************************************************************************#
#                                                                                                  #
# The head's motion over a scan off a 4D image series registered volume by volume.                 #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass(frozen=True)
class MotionReading:
    """The head's motion over a scan off a 4D image series registered volume by volume (FSL
    mcflirt): the six rigid parameters per volume become a framewise displacement (Power et
    al. 2012: the translations' steps plus the rotations' steps at the cortex, 50 mm), a
    volume past half a millimetre is a motion event, and the events' sizes are how far the
    head moved.

    Attributes:
        displacement_mm: The framewise displacement per volume step.
        tr_s: The series' repetition time.
        header: What the series' sidecar says of the scanner and the sequence.
    """

    displacement_mm: np.ndarray
    tr_s: float
    header: dict

    #*********************#
    #   from parameters   #
    #*********************#
    @classmethod
    def from_parameters(cls, rotations_rad, translations_mm, tr_s, header=None):
        """The six rigid parameters per volume, (volumes, 3) each, as mcflirt's .par gives
        them."""
        rotations, translations = (np.asarray(rotations_rad, dtype=float),
                                   np.asarray(translations_mm, dtype=float))
        displacement = (np.abs(np.diff(translations, axis=0)).sum(axis=1)
                        + HEAD_MM * np.abs(np.diff(rotations, axis=0)).sum(axis=1))
        return cls(displacement_mm=displacement, tr_s=float(tr_s), header=dict(header or {}))

    @classmethod
    def from_series(cls, path, tr_s=None, header=None):
        """A 4D NIfTI series registered to its first volume with mcflirt; `tr_s` from the
        header's RepetitionTime (the sidecar beside the file, or `header`) where not given."""
        path = pathlib.Path(path)
        header = dict(header or {})
        if not header and _sidecar(path, "_bold.json"):
            header = json.loads(_sidecar(path, "_bold.json").read_text())
        if tr_s is None:
            tr_s = float(header.get("RepetitionTime") or 0.0) or None
        if tr_s is None:
            import nibabel as nib

            tr_s = float(nib.load(str(path)).header.get_zooms()[3])
        from mrsandbox.scan.maps import _fsl

        tools, environment = _fsl("mcflirt")
        with tempfile.TemporaryDirectory() as work:
            done = subprocess.run(
                [tools["mcflirt"], "-in", str(path), "-out", f"{work}/mc", "-plots",
                 "-refvol", "0"],
                capture_output=True, text=True, env=environment)
            if done.returncode != 0:
                raise RuntimeError(f"mcflirt failed: {(done.stderr or done.stdout).strip()[-200:]}")
            parameters = np.loadtxt(f"{work}/mc.par")
        return cls.from_parameters(parameters[:, :3], parameters[:, 3:], tr_s, header)

    #*************#
    #   records   #
    #*************#
    @property
    def events(self):
        """The displacements of the volumes that are motion events."""
        return self.displacement_mm[self.displacement_mm > EVENT_MM]

    @property
    def minutes(self):
        return (self.displacement_mm.size + 1) * self.tr_s / 60.0

    def record_events(self, dataset, citation=None, url=None):
        """The Calibration of run.events_per_min: the motion events a minute, the prior a
        quarter either side."""
        value = float(round(self.events.size / self.minutes, 4))
        return Calibration(leaf="run.events_per_min", value=value,
                           prior=(round(0.75 * value, 4), round(1.25 * value, 4)),
                           measured={"statistic": "volumes whose framewise displacement passes "
                                                  "0.5 mm, a minute (scan.run.MotionReading)",
                                     "events": int(self.events.size),
                                     "volumes": int(self.displacement_mm.size + 1),
                                     "minutes": round(self.minutes, 2),
                                     "median_displacement_mm":
                                         round(float(np.median(self.displacement_mm)), 4)},
                           acquisition={"registration": "FSL mcflirt to the first volume",
                                        "tr_s": self.tr_s}, voxel={},
                           processing="framewise displacement (Power et al. 2012) from the six "
                                      "rigid parameters per volume",
                           **_conditions(self.header, dataset, citation, url, "image series"))

    def record_size(self, dataset, citation=None, url=None):
        """The Calibration of run.motion_mm: how far the head moves in an event, the median
        over the events with the prior their range; a series with no event has no size to
        read and is refused."""
        events = self.events
        value = float(round(np.median(events), 4)) if events.size else 0.0
        prior = ((float(round(events.min(), 4)), float(round(events.max(), 4))) if events.size
                 else (0.0, 0.0))
        return Calibration(leaf="run.motion_mm", value=value, prior=prior,
                           measured={"statistic": "the framewise displacement of the motion "
                                                  "events, median and range "
                                                  "(scan.run.MotionReading)",
                                     "events": int(events.size),
                                     "largest_mm": round(float(self.displacement_mm.max()), 4)},
                           acquisition={"registration": "FSL mcflirt to the first volume",
                                        "tr_s": self.tr_s}, voxel={},
                           processing="framewise displacement (Power et al. 2012) from the six "
                                      "rigid parameters per volume",
                           failed="" if events.size else NO_EVENT,
                           **_conditions(self.header, dataset, citation, url, "image series"))


#**************************************************************************************************#
#                                         Class RunReading                                         #
#**************************************************************************************************#
#                                                                                                  #
# What a run's transients say of the scanner and the subject over it: drift, wander, breathing,    #
# jitter, events.                                                                                  #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass(frozen=True)
class RunReading:
    """What a run's transients, kept apart, say of the scanner and the subject over it. Every
    transient is registered to the mean one on the first 100 ms of the FID (Near et al.
    2015's spectral registration, here the peak of the cross spectrum of transient and mean,
    its least-squares frequency): a frequency, a phase and an amplitude per transient. Off
    those tracks: the drift is the frequency's slope in time; the breathing the frequency's
    amplitude in the 0.15 to 0.5 Hz band (a sine's amplitude, root two times the band's
    rms); the wander what is left of the frequency after the line and the band; the phase
    jitter the phase's spread about its own trend; the amplitude jitter the amplitude's
    spread over its mean; an event a step of the frequency or the phase past six times its
    median step; the broadening the rise of NAA's width from the run's first quarter to its
    last, the transients registered as the readings register them (where the header gives the
    field to find NAA by). The tracks run the engine's way round, a rising frequency a line moving up
    in ppm: a file stored as the mirror image (NAA on the other side of the carrier) is
    conjugated first, where the header gives the field to find NAA by.

    The registration reads noisy transients, so every track carries the registration's own
    error beside the scanner's wander and jitter. It is read off the data: the combined noise
    has unit variance, and fresh noise of a quarter of that power moves every track by half
    its own error (a registration in its linear range; one that failed stays failed). The
    wander, the breathing's amplitude and the jitters are the tracks' spreads with the same
    spreads of that error taken off in quadrature. Where the FIDs still ring in their last
    eighth the noise is read too high there, and so is the error.

    Attributes:
        frequency_hz, phase_deg, amplitude: The tracks, one value per transient.
        error: The registration's own error on the three tracks, (replicas, transients)
            each, or None for tracks taken as they are.
        tr_s: The time between transients.
        header: What the file says of the scanner and the sequence.
        places: Each transient's place in the run, where the run holds others it does not
            read (an interleaved water reference's); None for one after the other.
        widths_hz: NAA's width (calibrate SpectrumReading's) in the run's first and last
            quarter, or None where the header gives no field.
    """

    frequency_hz: np.ndarray
    phase_deg: np.ndarray
    amplitude: np.ndarray
    tr_s: float
    header: dict
    places: np.ndarray = None
    error: tuple = None
    widths_hz: tuple = None

    # the breathing's band, hertz
    BREATHING_HZ = (0.15, 0.5)
    # the draws of fresh noise the registration's own error is read off
    REPLICAS = 8

    #*****************#
    #   from arrays   #
    #*****************#
    @classmethod
    def from_arrays(cls, data, dwell_s, tr_s, header=None, window_s=0.1, places=None):
        """`data` (npoints, coils, transients) raw FIDs, the coils combined as the readings
        are; `places` the transients' places in the run where it holds others."""
        from mrsandbox.scan.calibrate import WATER_PPM, _axis, _combined, _registered, _shape, _spectrum

        field_t = dict(header or {}).get("MagneticFieldStrength")
        f0_mhz = None if field_t is None else GAMMA_MHZ_PER_T["1H"] * float(field_t)
        x = _combined(np.asarray(data), dwell_s=dwell_s, f0_mhz=f0_mhz)   # (npoints, transients)
        if x.shape[1] < 8:
            raise ValueError("a run reading needs at least eight transients apart")
        if f0_mhz is not None and _axis(x.mean(axis=1), dwell_s, f0_mhz, WATER_PPM)[0] < 0:
            x = np.conj(x)
        # NAA's width in the run's first and last quarter, the transients registered as the
        # readings register them: how the line broadens over the run
        widths = None
        if f0_mhz is not None:
            fids, quarter = _registered(x, dwell_s, f0_mhz), x.shape[1] // 4
            widths = tuple(_shape(*_spectrum(fids[:, part].mean(axis=1), dwell_s,
                                             lambda hz: WATER_PPM + hz / f0_mhz), f0_mhz)[0]
                           for part in (slice(0, quarter), slice(-quarter, None)))
        n = min(x.shape[0], int(round(window_s / dwell_s)))
        x = x[:n]

        def registered(x):
            """(the frequency, the cross spectrum's peak) of every transient against the mean."""
            mean = x.mean(axis=1)
            cross = x * np.conj(mean)[:, None]
            # the least-squares frequency of a transient against the mean is the peak of their
            # cross spectrum, with no phase to unwrap (an unwrapped phase line wraps with the
            # noise where the signal has decayed), found on a sixteenfold grid and refined by a
            # parabola through the top; the phase and the amplitude are the peak's
            grid = 16 * n
            spectrum = np.abs(np.fft.fft(cross, grid, axis=0))
            top = np.argmax(spectrum, axis=0)
            below, at, above = (spectrum[(top + step) % grid, np.arange(x.shape[1])]
                                for step in (-1, 0, 1))
            frequency = (np.fft.fftfreq(grid, dwell_s)[top]
                         + 0.5 * (below - above) / (below - 2.0 * at + above) / (grid * dwell_s))
            peak = (cross * np.exp(-2j * np.pi * np.outer(np.arange(n) * dwell_s,
                                                          frequency))).sum(axis=0)
            return frequency, peak / (np.abs(mean) ** 2).sum()

        frequency, peak = registered(x)
        # fresh noise of a quarter of the combined noise's power (unit variance a complex point)
        # moves every track by half the registration's own error
        rng = np.random.default_rng(0)
        moved = [registered(x + np.sqrt(0.125) * (rng.standard_normal(x.shape)
                                                  + 1j * rng.standard_normal(x.shape)))
                 for _ in range(cls.REPLICAS)]
        error = (2.0 * np.array([f - frequency for f, _ in moved]),
                 2.0 * np.degrees(np.angle(np.array([p for _, p in moved]) * np.conj(peak))),
                 2.0 * (np.abs(np.array([p for _, p in moved])) - np.abs(peak)))
        return cls(frequency_hz=frequency, phase_deg=np.degrees(np.angle(peak)),
                   amplitude=np.abs(peak), tr_s=float(tr_s), header=dict(header or {}),
                   places=None if places is None else np.asarray(places), error=error,
                   widths_hz=widths)

    @classmethod
    def from_nifti(cls, source, tr_s=None):
        """A NIfTI-MRS file with the coils and transients apart; `tr_s` from its header where
        not given, and a file that states none is refused (the tracks' clock is its TR). The
        water transients a run interleaves are left out and keep their places in its clock."""
        from mrsandbox.scan.calibrate import _raw

        x, dwell_s, f0_mhz, header, places = _raw(source, numbered=True)
        tr_s = tr_s if tr_s is not None else header.get("RepetitionTime")
        if not tr_s:
            raise ValueError("the file states no RepetitionTime: pass tr_s")
        field_t = round(f0_mhz / GAMMA_MHZ_PER_T["1H"], 2)
        return cls.from_arrays(x, dwell_s, float(tr_s),
                               {**header, "MagneticFieldStrength": field_t}, places=places)

    #****************#
    #   the tracks   #
    #****************#
    @property
    def minutes(self):
        return (self.times_s[-1] + self.tr_s) / 60.0

    @property
    def times_s(self):
        places = np.arange(self.frequency_hz.size) if self.places is None else self.places
        return places * self.tr_s

    def _uniform(self, track):
        """The track on every TR of the run, the transients it does not read filled in
        linearly, and where its own sit on it."""
        places = np.round(self.times_s / self.tr_s).astype(int)
        return np.interp(np.arange(places[-1] + 1), places, track), places

    def _line(self, track):
        return np.polyfit(self.times_s, track, 1)

    def _steady(self, track):
        """The track with the events' steps taken out (each step subtracted from what follows
        it), so the drift and the wander are the scanner's own and not the head's."""
        steady = np.array(track, dtype=float)
        for event in self.events:
            steady[event:] -= steady[event] - steady[event - 1]
        return steady

    @property
    def drift_hz_per_min(self):
        return float(60.0 * self._line(self._steady(self.frequency_hz))[0])

    @property
    def broaden_hz(self):
        """Where the line's broadening ramps to by the run's end (the synthesizer's broaden_hz,
        a Lorentzian width growing linearly over the run): NAA's width in the last quarter less
        the first, over the three quarters of the ramp the quarters' middles lie apart and the
        0.5346 of a small Lorentzian width a Gaussian line's width takes on (Olivero and
        Longbothum 1977's Voigt width); a line no broader at the end reads none."""
        first, last = self.widths_hz
        return max(0.0, float(last - first) / (0.75 * 0.5346))

    def _band(self, track):
        """A frequency track's part in the breathing band, and the rest without the line and
        the events."""
        steady = self._steady(track)
        residual = steady - np.polyval(self._line(steady), self.times_s)
        uniform, places = self._uniform(residual)
        f = np.fft.rfftfreq(uniform.size, self.tr_s)
        low, high = self.BREATHING_HZ
        inside = (f >= low) & (f <= high)
        breathing = np.fft.irfft(np.where(inside, np.fft.rfft(uniform), 0.0), uniform.size)
        return breathing[places], residual - breathing[places]

    def _cleared(self, spread, track):
        """The spread of a track (0 the frequency, 1 the phase, 2 the amplitude; `spread` reads
        it off a track) with the same spread of the registration's own error taken off in
        quadrature."""
        read = spread((self.frequency_hz, self.phase_deg, self.amplitude)[track])
        own = (0.0 if self.error is None
               else np.mean([spread(replica) ** 2 for replica in self.error[track]]))
        return float(np.sqrt(max(read ** 2 - own, 0.0)))

    @property
    def resp_amp_hz(self):
        return self._cleared(lambda track: np.sqrt(2.0) * self._band(track)[0].std(), 0)

    @property
    def ar_sigma_hz(self):
        return self._cleared(lambda track: self._band(track)[1].std(), 0)

    @property
    def phase_jitter_deg(self):
        def spread(track):
            steady = self._steady(track)
            return (steady - np.polyval(self._line(steady), self.times_s)).std()
        return self._cleared(spread, 1)

    @property
    def amp_jitter_frac(self):
        return self._cleared(lambda track: track.std() / self.amplitude.mean(), 2)

    def cardiac_amp_hz(self, rate_hz, width_hz=0.02):
        """The frequency track's amplitude at the heart's rate: sampled every TR the rate
        aliases to its distance from the nearest multiple of 1 / TR, and a sine's amplitude
        there is root two times the rms of the track's part within `width_hz` of it, the line
        and the events taken out (an alias inside the breathing band carries the breathing
        too, stated)."""
        alias = abs(rate_hz - round(rate_hz * self.tr_s) / self.tr_s)
        steady = self._steady(self.frequency_hz)
        residual = steady - np.polyval(self._line(steady), self.times_s)
        uniform, places = self._uniform(residual)
        f = np.fft.rfftfreq(uniform.size, self.tr_s)
        pulse = np.fft.irfft(np.where(np.abs(f - alias) <= width_hz, np.fft.rfft(uniform), 0.0),
                             uniform.size)
        return float(np.sqrt(2.0) * pulse[places].std())

    @property
    def events(self):
        """The transients where the frequency or the phase steps past six times its median
        step: four standard deviations of a white track's steps, which noise alone passes
        about once in a hundred runs of 128 transients."""
        steps_f, steps_p = np.abs(np.diff(self.frequency_hz)), np.abs(np.diff(self.phase_deg))
        return np.flatnonzero((steps_f > 6.0 * np.median(steps_f) + 1e-9)
                              | (steps_p > 6.0 * np.median(steps_p) + 1e-9)) + 1

    #*************#
    #   records   #
    #*************#
    def record_cardiac(self, rate_hz, dataset, citation=None, url=None):
        """The Calibration of run.cardiac_amp_hz at a heart rate read beside the run (a pulse
        oximeter's, scan.run PhysioReading): the frequency track's amplitude at the rate's
        alias, the prior a quarter either side."""
        value = float(round(self.cardiac_amp_hz(rate_hz), 4))
        return Calibration(leaf="run.cardiac_amp_hz", value=value,
                           prior=(round(0.75 * value, 4), round(1.25 * value, 4)),
                           measured={"statistic": "the frequency track's amplitude at the heart "
                                                  "rate's alias (scan.run.RunReading)",
                                     "rate_hz": round(float(rate_hz), 4),
                                     "alias_hz": round(abs(rate_hz - round(rate_hz * self.tr_s)
                                                           / self.tr_s), 4),
                                     "tr_s": self.tr_s, "transients": int(self.frequency_hz.size)},
                           acquisition={"transients": int(self.frequency_hz.size),
                                        "tr_s": self.tr_s}, voxel={},
                           processing="the transients registered to their mean, the frequency "
                                      "track's line and events taken out, its part within "
                                      "0.02 Hz of the alias",
                           **_conditions(self.header, dataset, citation, url, "a run"))

    def records(self, dataset, citation=None, url=None):
        """The Calibrations of the run's leaves this reading makes: drift, wander, breathing's
        amplitude, the phase and amplitude jitter, the events a minute; each the reading's
        value with a quarter either side."""
        cleared = "the registration's own error taken off"
        values = {"run.drift_hz_per_min": (self.drift_hz_per_min,
                                           "the frequency track's slope, hertz a minute, "
                                           + ("rising where the lines move up in ppm"
                                              if "MagneticFieldStrength" in self.header
                                              else "the file's way round")),
                  "run.ar_sigma_hz": (self.ar_sigma_hz, "the frequency track's spread without "
                                                        "its line and its breathing band, "
                                                        + cleared),
                  "run.resp_amp_hz": (self.resp_amp_hz, "the frequency track's amplitude in the "
                                                        "0.15 to 0.5 Hz band, " + cleared),
                  "run.phase_jitter_deg": (self.phase_jitter_deg,
                                           "the phase track's spread about its line, " + cleared),
                  "run.amp_jitter_frac": (self.amp_jitter_frac,
                                          "the amplitude track's spread over its mean, "
                                          + cleared),
                  "run.events_per_min": (self.events.size / self.minutes,
                                         "steps of the frequency or the phase past six times "
                                         "the median step, a minute")}
        # the broadening where the header gives the field to find NAA by
        read = self.widths_hz is not None and bool(np.all(np.isfinite(self.widths_hz)))
        if self.widths_hz is not None:
            values["run.broaden_hz"] = (
                self.broaden_hz if read else 0.0,
                "the end of a linear ramp of Lorentzian width: NAA's width in the run's last "
                "quarter less its first, the transients registered, over 0.75 and 0.5346 (a "
                "small Lorentzian width's share of a Gaussian line's)")
        # the rule: a registration whose wander passes 10 Hz or whose phase jitter passes 60
        # degrees did not register the transients (the stored transients carry a receiver cycle,
        # or water the loader did not part), read on the tracks as they are: every row fails
        tracks = dataclasses.replace(self, error=None)
        failed = ("" if tracks.ar_sigma_hz <= 10.0 and tracks.phase_jitter_deg <= 60.0 else
                  f"the transients did not register: wander {tracks.ar_sigma_hz:.1f} Hz, "
                  f"phase jitter {tracks.phase_jitter_deg:.0f} degrees")
        # the rule: a TR whose Nyquist frequency lies below the breathing band samples none of
        # it; the breathing aliases into the wander, so neither is read
        nyquist, (low, high) = 0.5 / self.tr_s, self.BREATHING_HZ
        unsampled = (f"a TR of {self.tr_s:g} s samples up to {nyquist:.3g} Hz, none of the "
                     f"{low:g} to {high:g} Hz breathing band: it aliases into the wander"
                     if nyquist < low else "")
        # the rule: breathing faster than 1 / TR less the band's lower edge folds to below the
        # band, into the wander: where the band reaches past that, the wander is an upper bound
        # and the breathing a lower one
        folds = 1.0 / self.tr_s - low
        bound = ({"run.ar_sigma_hz": "into this wander: an upper bound",
                  "run.resp_amp_hz": "and is not in this amplitude: a lower bound"}
                 if low <= nyquist and folds < high else {})
        conditions = _conditions(self.header, dataset, citation, url, "run")
        made = []
        for leaf, (value, statistic) in values.items():
            value = float(round(value, 6))
            made.append(Calibration(
                leaf=leaf, value=value,
                prior=tuple(sorted((round(0.75 * value, 6), round(1.25 * value, 6)))),
                failed=failed or (unsampled if leaf in ("run.resp_amp_hz", "run.ar_sigma_hz")
                                  else "NAA's width was not read in a quarter of the run"
                                  if leaf == "run.broaden_hz" and not read else ""),
                measured={"statistic": f"{statistic} (scan.run.RunReading)",
                          "transients": int(self.frequency_hz.size),
                          "minutes": round(self.minutes, 2),
                          **({"widths_hz": [round(float(w), 3) for w in self.widths_hz]}
                             if leaf == "run.broaden_hz" else {}),
                          **({"with_registration_error":
                              round(getattr(tracks, leaf.split(".")[1]), 6)}
                             if cleared in statistic else {})},
                acquisition={"tr_s": self.tr_s,
                             "registration": "each transient to the mean on the first 100 ms"},
                voxel={},
                processing="the coils combined as the readings are; the peak of each "
                           "transient's cross spectrum with the mean",
                **{**conditions,
                   "carried_by": "scanner" if leaf in (
                       "run.drift_hz_per_min", "run.ar_sigma_hz", "run.phase_jitter_deg",
                       "run.amp_jitter_frac", "run.broaden_hz") else "subject",
                   "note": conditions["note"] + (
                       f"; at a TR of {self.tr_s:g} s breathing faster than {folds:.3g} Hz "
                       f"folds below the breathing band {bound[leaf]}" if leaf in bound else "")}))
        return tuple(made)


def _sidecar(path, ending):
    """The JSON beside a BIDS file, or the dataset's by inheritance (the same name without the
    subject's part, up the folders), or None."""
    name = path.name
    for suffix in (".tsv.gz", ".tsv", ".nii.gz", ".nii"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    name = name.rsplit("_", 1)[0]
    candidates = [path.parent / f"{name}{ending}"]
    stripped = "_".join(part for part in name.split("_") if not part.startswith(("sub-", "ses-")))
    for parent in (path.parent, *path.parents[1:4]):
        candidates.append(parent / f"{stripped}{ending}")
    return next((c for c in candidates if c.exists()), None)
