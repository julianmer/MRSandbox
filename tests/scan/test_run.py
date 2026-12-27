####################################################################################################
#                                            test_run.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 27/09/26                                                                                #
#                                                                                                  #
# Purpose: The breathing, the heart and the head's motion read off a run's recordings.             #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import dataclasses
import pathlib

import numpy as np
import pytest

from mrsandbox.scan.run import MotionReading, PhysioReading, RunReading

SUBJECT = pathlib.Path("data/openneuro_ds001168/sub-01/ses-1")


#**************************************************************************************************#
#                                         Class TestPhysio                                         #
#**************************************************************************************************#
class TestPhysio:

    def test_the_rates_are_the_traces_dominant_frequencies(self):
        t = np.arange(0.0, 300.0, 0.01)
        traces = {"respiratory": np.sin(2.0 * np.pi * 0.25 * t) + 0.3 * t / 300.0,
                  "cardiac": np.sin(2.0 * np.pi * 1.1 * t) + 0.2 * np.sin(2.0 * np.pi * 0.25 * t)}
        reading = PhysioReading.from_arrays(traces, 100.0, {"Manufacturer": "Siemens",
                                                            "MagneticFieldStrength": 7})
        assert (abs(reading.resp_hz - 0.25) < 0.005 and abs(reading.cardiac_hz - 1.1) < 0.005
                and reading.duration_s == 300.0)
        breathing = reading.record_breathing("a belt")
        assert (breathing.leaf == "run.resp_freq_hz" and breathing.carried_by == "subject"
                and breathing.measured["per_minute"] == 15.0)
        assert breathing.scanner["vendor"] == "siemens" and breathing.prior == (0.1875, 0.3125)
        assert PhysioReading.from_arrays({"cardiac": traces["cardiac"]}, 100.0).resp_hz is None

    @pytest.mark.skipif(not (SUBJECT / "func").exists(),
                        reason="ds001168's subject 01 is not on this machine")
    def test_a_bids_recording_reads_as_the_subject_breathed(self):
        reading = PhysioReading.from_bids(
            SUBJECT / "func" / "sub-01_ses-1_task-rest_acq-prefrontal_physio.tsv.gz")
        assert (0.25 < reading.resp_hz < 0.4 and 0.8 < reading.cardiac_hz < 1.2
                and reading.duration_s == 600.0)
        assert reading.header.get("RepetitionTime") == 4.0  # the scan's sidecar by inheritance


#**************************************************************************************************#
#                                         Class TestMotion                                         #
#**************************************************************************************************#
class TestMotion:

    def test_events_are_the_steps_past_half_a_millimetre(self):
        translations = np.zeros((61, 3))
        translations[20:, 0] = 0.8  # one step of 0.8 mm
        rotations = np.zeros((61, 3))
        rotations[40:, 1] = 0.02    # one turn: 50 mm * 0.02 rad = 1 mm at the cortex
        reading = MotionReading.from_parameters(rotations, translations, tr_s=2.0)
        assert (reading.displacement_mm.size == 60 and reading.events.tolist() == [0.8, 1.0]
                and reading.minutes == pytest.approx(2.0333, rel=1e-3))
        events, size = reading.record_events("a series"), reading.record_size("a series")
        assert (events.leaf == "run.events_per_min"
                and events.value == pytest.approx(2.0 / reading.minutes, rel=1e-3))
        assert size.leaf == "run.motion_mm" and size.value == 0.9 and size.prior == (0.8, 1.0)
        still = MotionReading.from_parameters(np.zeros((10, 3)), np.zeros((10, 3)), 2.0)
        # a still head: no events a minute, and no event's size to read
        assert still.record_events("a series").value == 0.0
        assert "no motion event" in still.record_size("a series").failed

    @pytest.mark.slow
    @pytest.mark.skipif(not (SUBJECT / "func").exists(),
                        reason="ds001168's subject 01 is not on this machine")
    def test_a_series_registers_volume_by_volume(self):
        reading = MotionReading.from_series(
            SUBJECT / "func" / "sub-01_ses-1_task-rest_acq-prefrontal_bold.nii.gz")
        assert (reading.tr_s == 4.0 and reading.displacement_mm.size == 149
                and 0 < reading.events.size < 20)
        assert 0.05 < float(np.median(reading.displacement_mm)) < 0.5


#**************************************************************************************************#
#                                       Class TestRunReading                                       #
#**************************************************************************************************#
class TestRunReading:

    def test_the_tracks_give_back_what_was_put_on_the_transients(self):
        # one FID of two lines, 64 transients 2 s apart, with a drift of 0.6 Hz a minute,
        # breathing of 0.2 Hz amplitude at 0.3 Hz, a phase jitter of 2 degrees, an amplitude
        # jitter of 1 percent, and two motion events (a 3 Hz step)
        rng = np.random.default_rng(1)
        n, dwell, tr = 1024, 1.0 / 2000.0, 2.0
        t = np.arange(n) * dwell
        fid = (np.exp(2j * np.pi * 150.0 * t - t / 0.08)
               + 0.6 * np.exp(2j * np.pi * 280.0 * t - t / 0.06))
        times = np.arange(64) * tr
        frequency = (0.6 * times / 60.0 + 0.2 * np.sin(2.0 * np.pi * 0.3 * times)
                     + np.where(times >= 60.0, 3.0, 0.0) + np.where(times >= 100.0, -3.0, 0.0))
        phase = np.radians(2.0 * rng.standard_normal(64))
        amplitude = 1.0 + 0.01 * rng.standard_normal(64)
        data = np.stack([amplitude[k] * fid * np.exp(2j * np.pi * frequency[k] * t + 1j * phase[k])
                         for k in range(64)], axis=1)[:, None, :]
        data = data + 0.002 * (rng.standard_normal(data.shape)
                               + 1j * rng.standard_normal(data.shape))
        reading = RunReading.from_arrays(data, dwell, tr, {"Manufacturer": "Siemens"})
        assert abs(reading.drift_hz_per_min - 0.6) < 0.15 and abs(reading.resp_amp_hz - 0.2) < 0.06
        assert 1.0 < reading.phase_jitter_deg < 3.5 and 0.005 < reading.amp_jitter_frac < 0.02
        assert set(reading.events.tolist()) >= {30, 50} and reading.events.size <= 4
        records = {r.leaf: r for r in reading.records("a synthetic run")}
        assert set(records) == {"run.drift_hz_per_min", "run.ar_sigma_hz", "run.resp_amp_hz",
                                "run.phase_jitter_deg", "run.amp_jitter_frac", "run.events_per_min"}
        assert (records["run.drift_hz_per_min"].carried_by == "scanner"
                and records["run.events_per_min"].carried_by == "subject")
        assert records["run.events_per_min"].value == pytest.approx(
            reading.events.size / reading.minutes, rel=1e-4)

    def test_the_registrations_own_error_is_taken_off_the_wander_and_the_jitters(self):
        # 128 transients with a slow wander, breathing of 0.2 Hz at 0.2 Hz, a phase jitter of 3
        # degrees and an amplitude jitter of 2 percent, read without noise and, eight times
        # over, at a start five times the noise: the noisy tracks as they are read well above
        # the quiet run, and the readings come back to it
        rng = np.random.default_rng(3)
        n, dwell, tr, count = 2048, 1.0 / 4000.0, 2.0, 128
        t = np.arange(n) * dwell
        fid = (np.exp(2j * np.pi * 150.0 * t - t / 0.05)
               + 0.6 * np.exp(2j * np.pi * 400.0 * t - t / 0.05))
        wander = (np.cumsum(0.05 * rng.standard_normal(count))
                  + 0.2 * np.sin(2.0 * np.pi * 0.2 * np.arange(count) * tr))
        phase = np.radians(3.0 * rng.standard_normal(count))
        amplitude = 1.0 + 0.02 * rng.standard_normal(count)
        clean = np.stack([amplitude[k] * fid * np.exp(2j * np.pi * wander[k] * t + 1j * phase[k])
                          for k in range(count)], axis=1)[:, None, :]

        def reading(scale):
            return RunReading.from_arrays(clean + scale * (
                rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape)), dwell, tr)

        # the quiet run keeps a trace of noise for the coils' whitening to stand on
        quiet, noisy = reading(1e-4), [reading(0.32) for _ in range(8)]
        tracks = [dataclasses.replace(r, error=None) for r in noisy]
        for name in ("ar_sigma_hz", "resp_amp_hz", "phase_jitter_deg", "amp_jitter_frac"):
            read, raw = (np.sqrt(np.mean([getattr(r, name) ** 2 for r in readings]))
                         / getattr(quiet, name) for readings in (noisy, tracks))
            assert raw > 1.25 and abs(read - 1.0) < 0.12, (name, raw, read)
        record = {r.leaf: r for r in noisy[0].records("a synthetic run")}["run.phase_jitter_deg"]
        assert record.measured["with_registration_error"] == pytest.approx(
            tracks[0].phase_jitter_deg, abs=1e-5)
        assert record.value == pytest.approx(noisy[0].phase_jitter_deg, abs=1e-5)

    def test_a_run_whose_lines_are_gone_within_the_window_registers_all_the_same(self):
        # 7 T: lines 13 Hz wide, one transient's start ten times its noise, 128 transients 2.5 s
        # apart with a drift of 1 Hz a minute and breathing of 0.5 Hz at 0.25 Hz; a phase line
        # unwrapped over the 100 ms window wraps with the noise, the cross spectrum's peak does not
        rng = np.random.default_rng(1)
        n, dwell, tr = 2048, 1.0 / 4000.0, 2.5
        t = np.arange(n) * dwell
        fid = (np.exp(2j * np.pi * 150.0 * t - t / 0.025)
               + 0.6 * np.exp(2j * np.pi * 400.0 * t - t / 0.025))
        times = np.arange(128) * tr
        frequency = times / 60.0 + 0.5 * np.sin(2.0 * np.pi * 0.25 * times)
        data = np.stack([fid * np.exp(2j * np.pi * f * t) for f in frequency], axis=1)[:, None, :]
        data = data + 0.1 * (rng.standard_normal(data.shape) + 1j * rng.standard_normal(data.shape))
        reading = RunReading.from_arrays(data, dwell, tr)
        assert (abs(reading.drift_hz_per_min - 1.0) < 0.15 and abs(reading.resp_amp_hz - 0.5) < 0.1
                and reading.ar_sigma_hz < 0.3)
        assert not any(r.failed for r in reading.records("a synthetic 7 T run"))

    def test_interleaved_water_keeps_its_places_in_the_runs_clock(self):
        # 64 transients 2 s apart drifting 3 Hz a minute, every 16th a water reference the
        # reading leaves out: read at their own places the drift is the run's, where counted one
        # after the other it would read 16 / 15 too fast
        rng = np.random.default_rng(1)
        n, dwell, tr = 1024, 1.0 / 2000.0, 2.0
        t = np.arange(n) * dwell
        fid = np.exp(2j * np.pi * 150.0 * t - t / 0.08)
        places = [k for k in range(64) if k % 16 != 15]
        data = np.stack([fid * np.exp(2j * np.pi * 3.0 * k * tr / 60.0 * t) for k in places],
                        axis=1)[:, None, :]
        data = data + 0.002 * (rng.standard_normal(data.shape)
                               + 1j * rng.standard_normal(data.shape))
        reading = RunReading.from_arrays(data, dwell, tr, places=places)
        assert abs(reading.drift_hz_per_min - 3.0) < 0.05
        assert reading.minutes == pytest.approx((places[-1] + 1) * tr / 60.0)
        assert abs(RunReading.from_arrays(data, dwell, tr).drift_hz_per_min - 3.2) < 0.05

    def test_a_file_stored_as_the_mirror_image_drifts_the_same_way(self):
        # NAA and creatine below a carrier on water at 3 T, 64 transients 2 s apart drifting
        # up 0.6 Hz a minute; the same run stored conjugated reads the same drift where the
        # header gives the field, and the file's own (the other way) where it does not
        rng = np.random.default_rng(1)
        n, dwell, tr, f0 = 1024, 1.0 / 2000.0, 2.0, 42.5774785 * 3.0
        t = np.arange(n) * dwell
        fid = (np.exp(2j * np.pi * (2.008 - 4.65) * f0 * t - t / 0.08)
               + 0.6 * np.exp(2j * np.pi * (3.03 - 4.65) * f0 * t - t / 0.08))
        data = np.stack([fid * np.exp(2j * np.pi * 0.6 * k * tr / 60.0 * t) for k in range(64)],
                        axis=1)[:, None, :]
        data = data + 0.002 * (rng.standard_normal(data.shape)
                               + 1j * rng.standard_normal(data.shape))
        header = {"MagneticFieldStrength": 3.0}
        assert abs(RunReading.from_arrays(data, dwell, tr, header).drift_hz_per_min - 0.6) < 0.05
        mirrored = RunReading.from_arrays(np.conj(data), dwell, tr, header)
        assert abs(mirrored.drift_hz_per_min - 0.6) < 0.05
        assert "up in ppm" in mirrored.records("a run")[0].measured["statistic"]
        assert abs(RunReading.from_arrays(np.conj(data), dwell, tr).drift_hz_per_min + 0.6) < 0.05

    def test_the_broadening_is_the_widths_rise_over_the_run(self):
        # NAA and creatine at 3 T, a Gaussian line of 6 Hz, 128 transients 2 s apart, a
        # Lorentzian width ramping to 2 Hz by the run's end: the reading gives the ramp back
        # (a little high: the line's own Lorentzian part makes it widen more than a Gaussian
        # line would), a run without the ramp reads about none, and a header without the field
        # reads no broadening at all
        rng = np.random.default_rng(1)
        n, dwell, tr, f0 = 2048, 1.0 / 2000.0, 2.0, 42.5774785 * 3.0
        t = np.arange(n) * dwell
        fid = (np.exp(2j * np.pi * (2.008 - 4.65) * f0 * t)
               + 0.6 * np.exp(2j * np.pi * (3.03 - 4.65) * f0 * t)) * np.exp(
            -(np.pi * 6.0 * t) ** 2 / (4.0 * np.log(2.0)) - np.pi * t)

        def run(end_hz):
            data = np.stack([fid * np.exp(-np.pi * end_hz * k / 127.0 * t) for k in range(128)],
                            axis=1)[:, None, :]
            return data + 0.01 * (rng.standard_normal(data.shape)
                                  + 1j * rng.standard_normal(data.shape))

        header = {"MagneticFieldStrength": 3.0}
        ramp = RunReading.from_arrays(run(2.0), dwell, tr, header)
        assert 1.8 < ramp.broaden_hz < 2.8
        record = {r.leaf: r for r in ramp.records("a run")}["run.broaden_hz"]
        assert not record.failed and record.carried_by == "scanner"
        assert record.measured["widths_hz"][1] > record.measured["widths_hz"][0]
        assert RunReading.from_arrays(run(0.0), dwell, tr, header).broaden_hz < 0.3
        assert "run.broaden_hz" not in {r.leaf for r in RunReading.from_arrays(
            run(2.0), dwell, tr).records("a run")}

    def test_the_runs_broadening_is_its_ramp_without_the_events(self):
        # the synthesizer's motion events broaden the line for the rest of the run; the tracks
        # keep its ramp alone, as the synthesizer draws it where no event falls
        from augmentrum.augmentation import TransientSynthesizer

        from mrsandbox.scan.multiplex import run_tracks

        leaves = {"drift_hz_per_min": 0.1, "ar_sigma_hz": 0.1, "resp_freq_hz": 0.25,
                  "resp_amp_hz": 0.1, "phase_jitter_deg": 1.0, "amp_jitter_frac": 0.01,
                  "broaden_hz": 1.3, "events_per_min": 0.0}
        synth = TransientSynthesizer(n_transients=64, tr_s=2.0, seed=3, **leaves)
        still = synth.tracks(synth.rng.numpy_rng())[3]
        (_, _, _, broaden), *_ = run_tracks({"run": leaves}, 64, 2.0, 64, 3, lambda: 0.1)
        assert np.allclose(broaden, still) and broaden[-1] == pytest.approx(1.3)
        (_, _, _, moved), synth, *_ = run_tracks(
            {"run": {**leaves, "events_per_min": 3.0}}, 64, 2.0, 64, 3, lambda: 0.1)
        assert synth.last_events_ and np.allclose(moved, still)

    def test_breathing_the_tr_folds_below_its_band_bounds_the_wander(self):
        # 64 transients 2 s apart sample up to 0.25 Hz: breathing near 0.3 Hz folds to 0.2 Hz, in
        # the band, and is read; near 0.42 Hz it folds to 0.08 Hz, into the wander, and the
        # records say so (both rates whole cycles of the folded track); at a TR of 1.5 s the
        # whole band is the breathing's and nothing is noted
        rng = np.random.default_rng(1)
        n, dwell = 1024, 1.0 / 2000.0
        t = np.arange(n) * dwell
        fid = np.exp(2j * np.pi * 150.0 * t - t / 0.08)

        def reading(rate_hz, tr):
            frequency = 0.5 * np.sin(2.0 * np.pi * rate_hz * np.arange(64) * tr)
            data = np.stack([fid * np.exp(2j * np.pi * f * t) for f in frequency],
                            axis=1)[:, None, :]
            return RunReading.from_arrays(data + 0.002 * (rng.standard_normal(data.shape)
                                                          + 1j * rng.standard_normal(data.shape)),
                                          dwell, tr)

        slow, fast = reading(0.5 - 26 / 128.0, 2.0), reading(0.5 - 10 / 128.0, 2.0)
        assert abs(slow.resp_amp_hz - 0.5) < 0.05 and slow.ar_sigma_hz < 0.05
        assert fast.resp_amp_hz < 0.1 and fast.ar_sigma_hz > 0.3
        records = {r.leaf: r for r in fast.records("a run")}
        assert "0.35 Hz" in records["run.ar_sigma_hz"].note
        assert records["run.ar_sigma_hz"].note.endswith("an upper bound")
        assert records["run.resp_amp_hz"].note.endswith("a lower bound")
        assert not records["run.ar_sigma_hz"].failed
        assert "folds" not in records["run.drift_hz_per_min"].note
        assert not any("folds" in r.note for r in reading(0.3, 1.5).records("a run"))

    def test_a_tr_too_long_for_the_breathing_band_reads_neither_breathing_nor_wander(self):
        # 32 transients 4 s apart sample up to 0.125 Hz, below the 0.15 to 0.5 Hz band: breathing
        # at 0.3 Hz aliases to 0.05 Hz, into the wander, so both refuse; the rest is read
        rng = np.random.default_rng(1)
        n, dwell, tr = 1024, 1.0 / 2000.0, 4.0
        t = np.arange(n) * dwell
        fid = np.exp(2j * np.pi * 150.0 * t - t / 0.08)
        frequency = 0.5 * np.sin(2.0 * np.pi * 0.3 * np.arange(32) * tr)
        data = np.stack([fid * np.exp(2j * np.pi * f * t) for f in frequency], axis=1)[:, None, :]
        data = data + 0.002 * (rng.standard_normal(data.shape)
                               + 1j * rng.standard_normal(data.shape))
        records = {r.leaf: r for r in RunReading.from_arrays(data, dwell, tr).records("a run")}
        assert "breathing band" in records["run.resp_amp_hz"].failed
        assert "breathing band" in records["run.ar_sigma_hz"].failed
        assert not records["run.drift_hz_per_min"].failed
        assert not records["run.phase_jitter_deg"].failed

    def test_a_file_without_its_tr_is_refused(self, tmp_path):
        # the tracks' clock is the TR: a file that states none is not read at a guessed one
        from nifti_mrs.create_nmrs import gen_nifti_mrs_hdr_ext
        from nifti_mrs.hdr_ext import Hdr_Ext

        rng = np.random.default_rng(1)
        data = 1.0 + 0.01 * (rng.standard_normal((256, 1, 8))
                             + 1j * rng.standard_normal((256, 1, 8)))
        hdr = Hdr_Ext(123.2, "1H")
        hdr.set_dim_info(0, "DIM_COIL")
        hdr.set_dim_info(1, "DIM_DYN")
        path = tmp_path / "run.nii.gz"
        gen_nifti_mrs_hdr_ext(data[None, None, None], 1.0 / 2000.0, hdr).save(path)
        with pytest.raises(ValueError, match="RepetitionTime"):
            RunReading.from_nifti(path)
        assert RunReading.from_nifti(path, tr_s=2.0).tr_s == 2.0
