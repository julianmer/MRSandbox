####################################################################################################
#                                         test_calibrate.py                                        #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 19/09/26                                                                                #
#                                                                                                  #
# Purpose: A scanner's own raw data in, its noise level out: the reading recovers the noise a      #
#          virtual acquisition was made with, through coils, transients, and both readings.        #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import numpy as np
import pytest

from mrsandbox import (Brain, Params, PerTissue, Press, Scanner, Tissues, Uniform,
                       VirtualScan)
from mrsandbox.scan.calibrate import (CovarianceReading, DiffusionSeriesReading, GIRFReading,
                                      MacromoleculeReading, MetaboliteSeriesReading, NoiseReading,
                                      RelaxationReading, SpectrumReading, WaterSeriesReading,
                                      _exponentials, _stated)
from mrsandbox.scan.voxel import noise_scale

# the run's leaves at zero: data made of one clean FID in every transient hold no run for the twin
# to play
STILL = dict(drift_hz_per_min=0.0, ar_sigma_hz=0.0, resp_amp_hz=0.0, phase_jitter_deg=0.0,
             amp_jitter_frac=0.0, broaden_hz=0.0, events_per_min=0.0, cardiac_amp_hz=0.0,
             cardiac_csf_amp=0.0)


#**************************************************************************************************#
#                                      Class TestRawReadings                                       #
#**************************************************************************************************#
#                                                                                                  #
# The readers on a scan session placed by hand under data/ (private, never committed; skipped      #
# when absent).                                                                                    #
#                                                                                                  #
#**************************************************************************************************#
class TestRawReadings:

    RAW = "data/ScanSessions/Session4/20230209_MRS/listdata/raw_004.list"

    def test_the_mr7700_pair_reads_its_residual_leak_and_transient(self):
        from pathlib import Path

        from mrsandbox.io.philips import DataList
        from mrsandbox.scan.calibrate import WaterReading

        if not Path(self.RAW).exists():
            pytest.skip("the private scan session is not placed")
        scan = DataList.load(self.RAW)
        reading = WaterReading.from_arrays(scan.vectors("STD", 0), scan.vectors("STD", 1),
                                           1.0 / 2000.0, 127.7525)
        # the inverted narrow residual, the broad leak beside it, and the phase transient at the
        # start that this scanner's references show (negative, dead by 20 ms)
        assert reading.residual_over_full == pytest.approx(0.00062, rel=0.1)
        assert abs(reading.water_phase_deg) > 90.0
        assert reading.leak_over_full == pytest.approx(0.00108, rel=0.1)
        assert reading.leak_t2star_s < 0.7 * reading.water_t2star_s
        assert -0.06 < reading.eddy_transient_rad < -0.03

    PAIN = "data/fMRSinPain/SUBJECTS/RAW/GLUPI_S01/raw_006.list"

    def test_a_pain_run_reads_its_task_effects(self):
        from pathlib import Path

        from mrsandbox.io.philips import DataList
        from mrsandbox.scan.calibrate import TaskReading
        from mrsandbox.scan.paradigm import Paradigm

        if not Path(self.PAIN).exists():
            pytest.skip("the fMRS in pain runs are not placed")
        # Archibald et al.'s heat from 9 min for 4.4 min of a 22 min run at TR 4 s: a few percent
        # either way on every band, the creatine band the reference of itself
        scan = DataList.load(self.PAIN)
        reading = TaskReading.from_arrays(scan.vectors("STD", 0), 1.0 / 2000.0, 127.7, 4.0,
                                          Paradigm(onsets_s=(540.0,), durations_s=(264.0,)))
        assert reading.transients == 320 and 50 < reading.task_transients < 70
        assert reading.rest_transients > 100
        assert all(abs(reading.over_tcr[name]) < 0.25 for name in reading.BANDS)
        assert reading.over_tcr["tCr"] == 0.0


#**************************************************************************************************#
#                                      Class TestExponentials                                      #
#**************************************************************************************************#
class TestExponentials:

    def test_a_component_growing_through_a_short_fid_leaves_the_line_its_amplitude(self):
        # a water line, and at the band's edge a component that grows by seventeen decades
        t = np.arange(512) * 1e-3
        noise = np.random.default_rng(0).standard_normal((512, 2)) @ np.array([1.0, 1j])
        fid = (100.0 * np.exp((2j * np.pi * 5.0 - 30.0) * t)
               + 1e-16 * np.exp((2j * np.pi * 499.0 + 80.0) * t) + 0.01 * noise)
        freqs, damping, amplitudes = _exponentials(fid, 1e-3)
        line = (np.abs(freqs - 5.0) < 2.0) & (damping < 0.0)
        assert abs(amplitudes[line].sum()) == pytest.approx(100.0, rel=0.01)


#**************************************************************************************************#
#                                      Class TestNoiseReading                                      #
#**************************************************************************************************#
@pytest.mark.render
class TestNoiseReading:

    def test_the_plain_snr_reads_a_weak_line_as_it_reads_a_strong_one(self):
        # three lines 6 Hz wide, 128 transients at a known NAA height over the noise: the plain
        # reading is the same share of it at 5 as at 40 (each transient's own highest point
        # reads a quarter high at 5)
        n, dwell_s, f0_mhz = 2048, 1.0 / 4000.0, 123.2
        t = np.arange(n) * dwell_s
        fid = sum(height * np.exp(2j * np.pi * (ppm - 4.65) * f0_mhz * t - np.pi * 6.0 * t)
                  for height, ppm in ((1.0, 2.01), (0.6, 3.03), (0.4, 3.21)))
        top = np.fft.fft(np.exp(-np.pi * 6.0 * t)).real.max()
        rng = np.random.default_rng(0)
        shares = []
        for snr in (5.0, 40.0):
            noise = top / (snr * np.sqrt(n)) * (rng.standard_normal((n, 1, 128))
                                                + 1j * rng.standard_normal((n, 1, 128)))
            shares.append(NoiseReading.from_arrays(fid[:, None, None] + noise, dwell_s,
                                                   f0_mhz).snr / snr)
        assert abs(shares[0] - shares[1]) < 0.04 and 0.93 < shares[1] < 1.02, shares

    def test_the_reading_recovers_the_noise_the_data_were_made_with(self):
        # one subject of a virtual scan, four channels of known sensitivity, 48 transients of
        # white noise at a known reference sigma: read as raw data, the twin gives it back
        calm = Params(spurious=dict(amplitude=0.0),
                      acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                       eddy_transient_rad=0.0), oov=dict(fraction=0.0),
                      run=STILL)
        scan = VirtualScan(Brain.load("icbm152"), Scanner.preset("generic_3t"),
                           Press(te1_s=0.011, te2_s=0.024, tr_s=2.0), params=calm)
        voxel = scan.voxel(position_mm=(0.0, -45.0, 35.0), size_mm=30.0)
        n, dwell_s, sigma = 2048, 1.0 / 2000.0, 5.0
        _, fid = voxel._clean_fid(_stated(voxel, 0), n, dwell_s)
        # a scanner's carrier sits on water; the package's FIDs are referenced to 0 ppm
        fid = np.asarray(fid) * np.exp(-2j * np.pi * 4.65 * voxel._f0_mhz() * np.arange(n)
                                       * dwell_s)
        per_point = sigma * noise_scale(voxel.volume_ml, 3.0, dwell_s)
        rng = np.random.default_rng(1)
        b = np.array([0.8, 0.5, 0.3, 0.1j])
        b = b / np.linalg.norm(b)
        data = b[None, :, None] * np.asarray(fid)[:, None, None] + per_point * (
            rng.standard_normal((n, 4, 48)) + 1j * rng.standard_normal((n, 4, 48)))
        # the package's FIDs run exp(+i 2 pi f t); raw scanner data come either way round
        for stored in (data, np.conj(data)):
            reading = NoiseReading.from_arrays(stored, dwell_s, voxel._f0_mhz(),
                                               header={"Manufacturer": "virtual"})
            assert (reading.coils == 4 and reading.transients == 48
                    and abs(reading.naa_ppm - 2.008) < 0.03)
            plain, apodized = reading.sigma(voxel, seeds=1)
            assert abs(plain / sigma - 1.0) < 0.08 and abs(apodized / sigma - 1.0) < 0.08
        # a receiver phase cycle left in the stored transients changes nothing
        cycled = NoiseReading.from_arrays(data * np.exp(0.5j * np.pi * (np.arange(48) % 4)),
                                          dwell_s, voxel._f0_mhz())
        assert abs(cycled.snr / reading.snr - 1.0) < 0.02
        record = reading.record(voxel, "a virtual acquisition", presets=("generic_3t",), seeds=1)
        assert record.leaf == "noise.sigma" and abs(record.value / sigma - 1.0) < 0.08
        assert record.scanner["vendor"] == "virtual" and record.coil["channels"] == (4,)
        assert record.prior[0] < record.value < record.prior[1] and record.departures(scan) == {}

    def test_correlated_channels_read_what_one_ideal_channel_reads(self):
        # the channels of a loaded helmet share their noise: whitened on the FIDs' tails and
        # combined, 32 channels of 48 transients read the sigma they were drawn at, the array
        # calibrated so its optimum combination's noise is that sigma at the voxel
        from mrsandbox import CoilArray

        calm = Params(spurious=dict(amplitude=0.0),
                      acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                       eddy_transient_rad=0.0), oov=dict(fraction=0.0),
                      run=STILL)
        scan = VirtualScan(Brain.load("icbm152"), Scanner.preset("generic_3t"),
                           Press(te1_s=0.011, te2_s=0.024, tr_s=2.0), params=calm)
        place, size = (0.0, -45.0, 35.0), 30.0
        voxel = scan.voxel(position_mm=place, size_mm=size)
        n, dwell_s, sigma = 2048, 1.0 / 2000.0, 5.0
        _, fid = voxel._clean_fid(_stated(voxel, 0), n, dwell_s)
        fid = np.asarray(fid) * np.exp(-2j * np.pi * 4.65 * voxel._f0_mhz() * np.arange(n)
                                       * dwell_s)
        per_point = sigma * noise_scale(voxel.volume_ml, 3.0, dwell_s)
        array = CoilArray.helmet().loaded(own_noise=0.25).calibrated(place, size)
        b = array.sensitivities(place, size)
        rng = np.random.default_rng(3)
        channels = np.stack([b[:, None] * fid[None, :] + array.noise(rng, per_point, n)
                             for _ in range(48)], axis=-1)             # (coils, points, transients)
        reading = NoiseReading.from_arrays(np.moveaxis(channels, 0, 1), dwell_s, voxel._f0_mhz())
        assert reading.coils == 32 and reading.transients == 48
        plain, apodized = reading.sigma(voxel, seeds=1)
        assert abs(plain / sigma - 1.0) < 0.08 and abs(apodized / sigma - 1.0) < 0.08

    def test_a_twin_held_at_the_runs_own_readings_reads_the_run_alone(self):
        # two twins whose residual water and delay differ read one run alike once held at the
        # run's own readings, and alike when not held (the readers' stated profile)
        calm = Params(spurious=dict(amplitude=0.0),
                      acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0,
                                       eddy_transient_rad=0.0), oov=dict(fraction=0.0))
        twins = [VirtualScan(Brain.load("icbm152"), Scanner.preset("generic_3t"),
                             Press(te1_s=0.011, te2_s=0.024, tr_s=2.0),
                             params=calm | Params(water=dict(adjusted_residual=residual),
                                                  acquisition=dict(delay_s=delay))).voxel(
            position_mm=(0.0, -45.0, 35.0), size_mm=30.0)
            for residual, delay in ((0.01, -0.0002), (0.05, -0.0006))]
        n, dwell_s = 2048, 1.0 / 2000.0
        _, fid = twins[0]._clean_fid(twins[0].sample(0), n, dwell_s)
        fid = np.asarray(fid) * np.exp(-2j * np.pi * 4.65 * twins[0]._f0_mhz() * np.arange(n)
                                       * dwell_s)
        rng = np.random.default_rng(4)
        data = fid[:, None, None] + 0.05 * np.abs(fid).max() * (
            rng.standard_normal((n, 1, 16)) + 1j * rng.standard_normal((n, 1, 16)))
        reading = NoiseReading.from_arrays(data, dwell_s, twins[0]._f0_mhz())
        held = {"water.adjusted_residual": 0.01, "acquisition.delay_s": -0.0002}
        assert (reading.sigma(twins[0], seeds=1, held=held)
                == reading.sigma(twins[1], seeds=1, held=held))
        assert reading.sigma(twins[0], seeds=1) == reading.sigma(twins[1], seeds=1)
        record = reading.record(twins[1], "a run", seeds=1, held=held)
        assert record.measured["twin_held_at"] == held

    def test_a_phantoms_water_line_gives_the_noise_with_the_scanners_own_noise_samples(self):
        from mrsandbox import Phantom, Unsuppressed

        # a phantom scan of known noise: unsuppressed water rings to the end of every FID, so
        # the tails do not serve and the noise comes from samples taken with the RF off
        calm = Params(spurious=dict(amplitude=0.0),
                      acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                       eddy_transient_rad=0.0), oov=dict(fraction=0.0),
                      run=STILL)
        scan = VirtualScan(Phantom.spectre(temperature_c=21.0), Scanner.preset("generic_3t"),
                           Press(te1_s=0.011, te2_s=0.024, tr_s=5.0), params=calm,
                           water=Unsuppressed())
        voxel = scan.voxel(position_mm=(0.0, 0.0, 0.0), size_mm=20.0)
        n, dwell_s, sigma = 2048, 1.0 / 2000.0, 6.0
        _, fid = voxel._clean_fid(_stated(voxel, 0), n, dwell_s)
        # a scanner's carrier sits on the water it sees
        f0 = voxel._f0_mhz()
        fid = np.asarray(fid) * np.exp(-2j * np.pi * (4.65 + 0.0103 * 16.0) * f0 * np.arange(n)
                                       * dwell_s)
        per_point = sigma * noise_scale(voxel.volume_ml, 3.0, dwell_s)
        rng = np.random.default_rng(2)
        draw = lambda *shape: per_point * (rng.standard_normal(shape)
                                           + 1j * rng.standard_normal(shape))
        b = np.array([0.7, 0.6, 0.4j])
        b = b / np.linalg.norm(b)
        data = b[None, :, None] * fid[:, None, None] + draw(n, 3, 16)
        reading = NoiseReading.from_arrays(data, dwell_s, f0, line="water", noise=draw(4 * n, 3))
        assert reading.line == "water" and reading.snr > 1000.0
        # the record's reading is the apodized one; the plain height of a line as narrow as the
        # spectral grid hangs on where the line falls between two points
        plain, apodized = reading.sigma(voxel, seeds=1)
        assert abs(apodized / sigma - 1.0) < 0.05 and abs(plain / sigma - 1.0) < 0.4
        record = reading.record(voxel, "a virtual phantom scan", seeds=1)
        assert record.voxel["load"] == "spectre" and "water" in record.measured["statistic"]
        # without the noise samples the ringing tails pass for noise and the reading is off
        tails = NoiseReading.from_arrays(data, dwell_s, f0, line="water")
        assert tails.sigma(voxel, seeds=1)[1] > 1.5 * sigma

    def test_averaged_data_are_refused(self, tmp_path):
        data = (VirtualScan(Brain.load("icbm152"), Scanner.preset("generic_3t"),
                            Press(te1_s=0.011, te2_s=0.024))
                .voxel((0.0, -45.0, 35.0), 30.0).acquire(seed=1, npoints=256))
        path = tmp_path / "averaged.nii.gz"
        data.save(path)
        with pytest.raises(ValueError, match="transients"):
            NoiseReading.from_nifti(path)

    def test_a_band_short_of_the_upfield_floor_is_refused(self):
        # 1200 Hz at 3 T reaches about -0.05 ppm upfield: no signal-free stretch between -4 and
        # -1 ppm to read the floor on, so the reading asks for the receiver's noise samples
        rng = np.random.default_rng(1)
        f0_mhz, dwell_s, n = 127.7, 1.0 / 1200.0, 512
        t = np.arange(n) * dwell_s
        fid = np.exp(2j * np.pi * (2.008 - 4.65) * f0_mhz * t - t / 0.1)
        data = fid[:, None, None] + 0.05 * (rng.standard_normal((n, 1, 8))
                                            + 1j * rng.standard_normal((n, 1, 8)))
        with pytest.raises(ValueError, match="noise samples"):
            NoiseReading.from_arrays(data, dwell_s, f0_mhz)


#**************************************************************************************************#
#                                    Class TestCovarianceReading                                   #
#**************************************************************************************************#
class TestCovarianceReading:

    def test_the_reading_recovers_the_array_it_was_drawn_from(self):
        # channel noise of a loaded helmet whose channels keep 0.4 of their noise to themselves:
        # the covariance comes back, and with it the share
        from mrsandbox import CoilArray

        array = CoilArray.helmet().loaded(own_noise=0.4)
        noise = array.noise(np.random.default_rng(2), 3.0, 1 << 16)            # (coils, samples)
        reading = CovarianceReading.from_arrays(noise.T, header={"Manufacturer": "virtual"})
        assert reading.coils == 32 and reading.samples == 1 << 16
        r = array.noise_resistance
        np.testing.assert_allclose(np.abs(reading.resistance()), np.abs(r / np.diag(r).mean()),
                                   atol=0.03)
        assert abs(reading.own_noise(CoilArray.helmet()) - 0.4) < 0.03
        record = reading.record(CoilArray.helmet(), "a virtual noise scan",
                                load="the model's head sphere")
        assert record.leaf == "coils.loaded.own_noise" and abs(record.value - 0.4) < 0.03
        assert (record.measured["strongest_pair"] > record.measured["strongest_partner_mean"]
                > record.measured["median_pair"])
        # the correlation is the data's own number; the share is taken from it against the array
        # that plays it
        correlation = reading.record_correlation("a virtual noise scan",
                                                 load="the model's head sphere")
        assert (correlation.leaf == "coils.partner_correlation"
                and correlation.value == pytest.approx(record.measured["strongest_partner_mean"],
                                                       abs=1e-3))
        assert CovarianceReading.share(CoilArray.helmet(), correlation.value) == pytest.approx(
            reading.own_noise(CoilArray.helmet()), abs=0.01)
        # channels more correlated than the geometry alone makes them, or less than any share
        # does, give no share of this array: no reading, not the search's end
        assert np.isnan(CovarianceReading.share(CoilArray.helmet(), 0.95))
        assert np.isnan(CovarianceReading.share(CoilArray.helmet(), 0.0))

    def test_multi_coil_kspace_gives_its_noise_beyond_the_head(self, tmp_path):
        # fastMRI's layout: slices, coils, a readout oversampled twofold, phase encodes, half of
        # them sampled; an object in the readout's middle half and noise of a known covariance
        # everywhere: the outer readout reads the noise alone
        import h5py

        rng = np.random.default_rng(4)
        mixing = np.eye(4) + 0.5 * rng.standard_normal((4, 4))
        slices, coils, readout, lines = 3, 4, 128, 64
        noise = np.einsum("ij,sjrl->sirl", mixing,
                          rng.standard_normal((slices, coils, readout, lines))
                          + 1j * rng.standard_normal((slices, coils, readout, lines)))
        image = noise.copy()
        image[:, :, readout // 4: 3 * readout // 4] += 50.0 * rng.standard_normal(
            (coils, readout // 2, lines))  # the head
        kspace = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(image, axes=2), axis=2),
                                 axes=2).astype(np.complex64)
        header = ("<ismrmrdHeader><acquisitionSystemInformation>"
                  "<systemVendor>SIEMENS</systemVendor><systemModel>Skyra</systemModel>"
                  "<systemFieldStrength_T>2.8936</systemFieldStrength_T><coilLabel>"
                  "<coilNumber>1</coilNumber><coilName>HeadNeck_20:1:H11"
                  "</coilName></coilLabel></acquisitionSystemInformation></ismrmrdHeader>")
        with h5py.File(tmp_path / "scan.h5", "w") as file:
            file["kspace"] = kspace
            file["mask"] = (np.arange(lines) % 2 == 0).astype(np.float32)
            file["ismrmrd_header"] = header
        reading = CovarianceReading.from_kspace(tmp_path / "scan.h5")
        known = CovarianceReading(covariance=mixing @ mixing.conj().T, samples=0, header={})
        assert reading.coils == 4 and reading.samples == slices * (readout // 4) * (lines // 2)
        assert reading.statistics()["strongest_partner_mean"] == pytest.approx(
            known.statistics()["strongest_partner_mean"], abs=0.03)
        assert reading.header == {"systemVendor": "SIEMENS", "systemModel": "Skyra",
                                  "systemFieldStrength_T": 2.8936, "ReceiveCoilName": "HeadNeck_20"}

    def test_an_ismrmrd_file_is_read_off_its_flagged_noise_lines(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        rng = np.random.default_rng(3)
        mix = np.array([[1.0, 0.0], [0.6j, 0.8]])  # a noise correlation of 0.6, a quarter turn on
        head = np.dtype([("flags", "<u8"), ("active_channels", "<u2")])
        row = np.dtype([("head", head), ("data", h5py.vlen_dtype(np.dtype("<f4")))])
        table = np.zeros(6, dtype=row)
        for k in range(6):
            noise = k < 4
            x = mix @ (rng.standard_normal((2, 4096)) + 1j * rng.standard_normal((2, 4096)))
            x = x if noise else x + 50.0           # signal, the same in both channels
            table[k]["head"] = ((1 << 18) if noise else 0, 2)
            table[k]["data"] = np.stack([x.real, x.imag], axis=-1).astype("<f4").ravel()
        with h5py.File(tmp_path / "scan.h5", "w") as file:
            file.create_dataset("dataset/data", data=table)
            file.create_dataset("dataset/xml", data=[b"<systemVendor>virtual</systemVendor>"])
        reading = CovarianceReading.from_ismrmrd(tmp_path / "scan.h5")
        assert (reading.samples == 4 * 4096
                and abs(reading.statistics()["strongest_pair"] - 0.6) < 0.02)
        # the pair's phase the way round the samples hold it, as from_arrays reads it
        assert abs(np.degrees(np.angle(reading.covariance[1, 0])) - 90.0) < 3.0
        assert CovarianceReading.from_ismrmrd(tmp_path / "scan.h5",
                                              lines=[4, 5]).statistics()["strongest_pair"] > 0.99

    def test_the_tails_of_raw_fids_serve_and_combined_data_do_not(self, tmp_path):
        from mrsandbox import CoilArray

        scan = VirtualScan(Brain.load("icbm152"), Scanner.preset("generic_3t"),
                           Press(te1_s=0.011, te2_s=0.024),
                           coils=CoilArray.ring(8).loaded(own_noise=0.5))
        data = scan.voxel((0.0, -45.0, 35.0), 30.0).acquire(seed=1, npoints=4096)
        path = tmp_path / "channels.nii.gz"
        data.save(path)
        reading = CovarianceReading.from_nifti(path)
        assert reading.coils == 8 and reading.statistics()["strongest_pair"] < 0.9
        plain = VirtualScan(Brain.load("icbm152"), Scanner.preset("generic_3t"),
                            Press(te1_s=0.011, te2_s=0.024))
        single = tmp_path / "single.nii.gz"
        plain.voxel((0.0, -45.0, 35.0), 30.0).acquire(seed=1, npoints=256).save(single)
        with pytest.raises(ValueError, match="channels"):
            CovarianceReading.from_nifti(single)
        # a phantom's unsuppressed water rings to the end of the FID: no noise to read there
        from mrsandbox import Phantom, Unsuppressed

        ringing = VirtualScan(Phantom.spectre(), Scanner.preset("generic_3t"),
                              Press(te1_s=0.011, te2_s=0.024),
                              coils=CoilArray.ring(8).loaded(own_noise=0.5), water=Unsuppressed(),
                              params=Params(noise=dict(sigma=0.2)))
        ringing.voxel((0.0, 0.0, 0.0), 20.0).acquire(
            seed=1, npoints=1024, dwell_s=1.0 / 2000.0).save(tmp_path / "ringing.nii.gz")
        with pytest.raises(ValueError, match="still ring"):
            CovarianceReading.from_nifti(tmp_path / "ringing.nii.gz")


#**************************************************************************************************#
#                                     Class TestReceiverReading                                    #
#**************************************************************************************************#
class TestReceiverReading:

    def test_the_noise_colour_gives_back_the_filter_that_made_it(self):
        # noise through a receiver's filter and decimation reads back that filter, to a dwell (the
        # colours of neighbouring spans lie close); white noise reads none, as a flat band does (a
        # vendor's cropped files)
        from mrsandbox.hardware.receiver import Receiver
        from mrsandbox.scan.calibrate import ReceiverReading

        rng = np.random.default_rng(0)
        for span in (3, 5, 9):
            truth = Receiver(8, span)
            n = truth.noise_points(1024)
            noise = truth.colour(rng.standard_normal((64, n)) + 1j * rng.standard_normal((64, n)))
            found = ReceiverReading.from_arrays(noise.T).receiver()
            assert found.oversampling == 8 and abs(found.span_dwells - span) <= 1
        white = rng.standard_normal((1024, 64)) + 1j * rng.standard_normal((1024, 64))
        assert ReceiverReading.from_arrays(white).receiver() is None


#**************************************************************************************************#
#                                     Class TestSpectrumReading                                    #
#**************************************************************************************************#
@pytest.mark.render
class TestSpectrumReading:

    def test_linewidth_and_creatine_read_the_same_off_data_and_twin(self):
        # a virtual two-channel acquisition of one subject, the carrier on water: what the
        # reader finds in the raw data is what the twin shows for that subject, and a subject
        # with half the creatine reads half the ratio
        calm = Params(spurious=dict(amplitude=0.0),
                      acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                       eddy_transient_rad=0.0), oov=dict(fraction=0.0),
                      run=STILL)
        pieces = (Brain.load("icbm152"), Scanner.preset("generic_3t"),
                  Press(te1_s=0.011, te2_s=0.024, tr_s=2.0))
        voxel = VirtualScan(*pieces, params=calm).voxel(position_mm=(0.0, -45.0, 35.0),
                                                        size_mm=30.0)
        n, dwell_s = 2048, 1.0 / 2000.0

        def raw(subject):
            _, fid = subject._clean_fid(_stated(subject, 0), n, dwell_s)
            fid = np.asarray(fid) * np.exp(-2j * np.pi * 4.65 * subject._f0_mhz() * np.arange(n)
                                           * dwell_s)
            rng = np.random.default_rng(4)
            noise = 0.02 * np.abs(fid).max() * (rng.standard_normal((n, 2, 16))
                                                + 1j * rng.standard_normal((n, 2, 16)))
            return np.array([0.8, 0.6])[None, :, None] * fid[:, None, None] + noise

        reading = SpectrumReading.from_arrays(raw(voxel), dwell_s, voxel._f0_mhz())
        twin = reading.twin(voxel, seeds=1)
        assert reading.coils == 2 and reading.transients == 16
        assert abs(reading.naa_fwhm_hz / twin["naa_fwhm_hz"] - 1.0) < 0.05
        assert abs(reading.creatine_over_naa / twin["creatine_over_naa"] - 1.0) < 0.03
        truth = _stated(voxel, 0)
        drawn = float(voxel.resolve(truth.conc.Cr)) + float(voxel.resolve(truth.conc.PCr))
        assert abs(reading.total_creatine_mm(voxel, seeds=1) / drawn - 1.0) < 0.03
        lean = VirtualScan(*pieces, params=calm | Params(
            conc=dict(Cr=0.5 * float(truth.conc.Cr), PCr=0.5 * float(truth.conc.PCr))))
        halved = SpectrumReading.from_arrays(raw(lean.voxel(position_mm=(0.0, -45.0, 35.0),
                                                            size_mm=30.0)),
                                             dwell_s, voxel._f0_mhz())
        assert 0.45 < halved.creatine_over_naa / reading.creatine_over_naa < 0.65
        # the transients registered first: a run drifting 6 Hz with a phase jitter reads the
        # line and the noise of the still one, the run's settings playing the drift
        still = raw(voxel)
        k = np.arange(still.shape[2])
        turn = np.exp(2j * np.pi * np.outer(np.arange(n) * dwell_s, 6.0 * k / k[-1])
                      + 1j * np.radians(20.0) * np.sin(k)[None, :])
        drifting = still * turn[:, None, :]
        moved = SpectrumReading.from_arrays(drifting, dwell_s, voxel._f0_mhz())
        assert moved.naa_fwhm_hz == pytest.approx(reading.naa_fwhm_hz, abs=0.2)
        snr = [NoiseReading.from_arrays(d, dwell_s, voxel._f0_mhz()).snr for d in (still, drifting)]
        assert snr[1] == pytest.approx(snr[0], rel=0.05)


#**************************************************************************************************#
#                                    Class TestRelaxationReading                                   #
#**************************************************************************************************#
@pytest.mark.render
class TestRelaxationReading:

    def test_a_phantoms_echo_time_series_gives_back_its_t2(self):
        from mrsandbox import NoWater, Phantom

        t2 = {"NAA": 0.53, "Cr": 0.31, "Cho": 0.20}
        phantom = Phantom.braino(temperature_c=37.0, t2_s=t2)
        n, dwell_s = 4096, 1.0 / 2000.0
        # the eddy transient at the start off: it bends the lines' shapes, and this gate is the
        # T2 reader's (the transient has its own gates)
        still = Params(acquisition=dict(eddy_transient_rad=0.0))
        voxels = {te: VirtualScan(phantom, Scanner.preset("generic_3t"),
                                  Press(te1_s=0.012, te2_s=te - 0.012, tr_s=10.0),
                                  water=NoWater(), params=still).voxel((0.0, 0.0, 0.0), 20.0)
                  for te in (0.03, 0.06, 0.12, 0.2, 0.3)}
        # the line's width is drawn, and how much a neighbour overlaps a singlet with it: five
        # draws, the median of each reading
        readings = []
        for seed in range(5):
            fids = {}
            for te, voxel in voxels.items():
                _, fid = voxel._clean_fid(voxel.sample(seed), n, dwell_s)
                # a scanner's carrier sits on water; the package's FIDs are referenced to 0 ppm
                fids[te] = np.asarray(fid) * np.exp(-2j * np.pi * 4.65 * voxel._f0_mhz()
                                                    * np.arange(n) * dwell_s)
            readings.append(RelaxationReading.from_series(fids, dwell_s, voxel._f0_mhz()))
        reading = readings[0]
        assert reading.te_s == (0.03, 0.06, 0.12, 0.2, 0.3) and reading.heights["NAA"][0] == 1.0
        read = {name: float(np.median([r.t2_s[name] for r in readings])) for name in t2}
        # what lies under a singlet swings with the echo time: creatine stands clear, glutamate
        # lies under NAA, myo-inositol under choline, whose reading is a bound
        assert read["Cr"] == pytest.approx(t2["Cr"], rel=0.04)
        assert read["NAA"] == pytest.approx(t2["NAA"], rel=0.08)
        assert 0.8 * t2["Cho"] < read["Cho"] < t2["Cho"]


#**************************************************************************************************#
#                                   Class TestWaterSeriesReading                                   #
#**************************************************************************************************#
class TestWaterSeriesReading:

    def test_the_twins_own_water_series_gives_back_its_tissue_t2(self, monkeypatch):
        from mrsandbox import Multiplex, NoLipids, NoMM, Unsuppressed

        n, dwell_s = 2048, 1.0 / 2000.0
        calm = Params(noise=dict(sigma=0.0), spurious=dict(amplitude=0.0),
                      acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0),
                      conc={name: 0.0 for name in VirtualScan.default_params().conc})
        series = {te: Press(te1_s=0.011, te2_s=te - 0.011, tr_s=2.0) for te in (0.035, 0.068, 0.08)}
        twin = Multiplex(Brain.load("icbm152"), Scanner.preset("generic_3t"), series, params=calm,
                         water=Unsuppressed(), mm=NoMM(), lipids=NoLipids())
        voxels = {te: twin.scans[te].voxel((0.0, -20.0, 20.0), 20.0) for te in series}
        truth = voxels[0.035].sample(0)
        rng = np.random.default_rng(0)
        data, sigma = {}, None
        for te, voxel in voxels.items():
            fid = np.asarray(voxel._component_fids(truth, n, dwell_s)["water"])
            # a scanner's carrier sits on water; the package's FIDs are referenced to 0 ppm; the
            # references carry one noise level, as one acquisition's do
            fid = fid * np.exp(-2j * np.pi * 4.65 * voxel._f0_mhz() * np.arange(n) * dwell_s)
            sigma = 1e-3 * abs(fid[0]) if sigma is None else sigma
            noise = sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
            data[te] = (fid + noise)[:, None, None]
        reading = WaterSeriesReading.from_arrays(data, dwell_s, voxels[0.035]._f0_mhz(),
                                                 {"Manufacturer": "generic"})
        assert reading.te_s == (0.035, 0.068, 0.08) and reading.tops[0] == 1.0
        assert 0.05 < reading.apparent_t2_s < 0.15 and reading.misfit < 0.01 and not reading.failed
        # the draw the data were made with is read back, grey and white together
        t2 = reading.tissue_t2_s(voxels, seeds=1)
        assert t2.gm == pytest.approx(truth.water.t2_s.gm, rel=2e-3)
        assert t2.wm == pytest.approx(truth.water.t2_s.wm, rel=2e-3)
        records = reading.records(voxels, "the twin", seeds=1)
        assert [r.leaf for r in records] == ["water.t2_s.gm", "water.t2_s.wm"]
        assert records[0].value == pytest.approx(t2.gm, abs=1e-4)
        assert records[0].carried_by == "subject"
        assert records[0].sequence["te_s"] == (0.035, 0.068, 0.08) and not records[0].failed
        # a series no factor inside the search bounds fits is refused, not read at the bound
        monkeypatch.setattr(WaterSeriesReading, "BOUNDS", (0.3, 0.95))
        bound = reading.records(voxels, "the twin", seeds=1)
        assert all(np.isnan(r.value) and "not relaxation" in r.failed for r in bound)
        monkeypatch.undo()
        # two scans a scale apart (water 0.766 over 9.4 ms, as a session of Julian's own read):
        # not relaxation, refused
        scaled = {0.034: data[0.035], 0.0434: 0.766 * data[0.035]}
        refused = WaterSeriesReading.from_arrays(scaled, dwell_s, voxels[0.035]._f0_mhz())
        assert refused.apparent_t2_s < 0.04 and "scale" in refused.failed


#**************************************************************************************************#
#                                  Class TestMacromoleculeReading                                  #
#**************************************************************************************************#
@pytest.mark.render
class TestMacromoleculeReading:

    def test_the_twins_own_short_echo_run_gives_back_its_level(self):
        from mrsandbox import CoupledMM

        calm = Params(spurious=dict(amplitude=0.0),
                      acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                       eddy_transient_rad=0.0), oov=dict(fraction=0.0),
                      run=STILL)
        pieces = (Brain.load("icbm152"), Scanner.preset("generic_3t"),
                  Press(te1_s=0.011, te2_s=0.024, tr_s=2.0))
        n, dwell_s = 2048, 1.0 / 2000.0

        def raw(voxel):
            _, fid = voxel._clean_fid(_stated(voxel, 0), n, dwell_s)
            fid = np.asarray(fid) * np.exp(-2j * np.pi * 4.65 * voxel._f0_mhz() * np.arange(n)
                                           * dwell_s)
            rng = np.random.default_rng(4)
            noise = 0.002 * np.abs(fid).max() * (rng.standard_normal((n, 2, 16))
                                                 + 1j * rng.standard_normal((n, 2, 16)))
            return np.array([0.8, 0.6])[None, :, None] * fid[:, None, None] + noise

        kw = dict(position_mm=(0.0, -45.0, 35.0), size_mm=30.0)
        voxel = VirtualScan(*pieces, params=calm).voxel(**kw)
        reading = MacromoleculeReading.from_arrays(raw(voxel), dwell_s, voxel._f0_mhz())
        twin = reading.twin(voxel, seeds=1)
        assert abs(reading.peak_over_naa / twin["peak_over_naa"][0] - 1.0) < 0.05
        assert twin["lipid_share"][0] < 0.2
        # the measured source scales with its level, which the record reads back; a subject at
        # twice the level reads twice
        record = reading.record(voxel, "the twin", seeds=1)
        drawn = float(_stated(voxel, 0).mm.level_mm)
        assert record.leaf == "mm.level_mm" and record.carried_by == "subject" and not record.failed
        assert record.value == pytest.approx(drawn, rel=0.05)
        rich = VirtualScan(*pieces, params=calm | Params(mm=dict(level_mm=2.0 * drawn))).voxel(**kw)
        doubled = MacromoleculeReading.from_arrays(raw(rich), dwell_s, voxel._f0_mhz())
        assert 1.7 < doubled.record(voxel, "the twin", seeds=1).value / drawn < 2.3
        # the coupled source scales with kappa
        coupled = VirtualScan(*pieces, params=calm, mm=CoupledMM()).voxel(**kw)
        kappa = MacromoleculeReading.from_arrays(raw(coupled), dwell_s, voxel._f0_mhz()).record(
            coupled, "the twin", seeds=1)
        assert kappa.leaf == "mm.kappa"
        assert kappa.value == pytest.approx(float(_stated(coupled, 0).mm.kappa), rel=0.05)
        # a long echo has taken the peak down: refused
        late = VirtualScan(pieces[0], pieces[1], Press(te1_s=0.011, te2_s=0.069, tr_s=2.0),
                           params=calm).voxel(**kw)
        assert "echo" in MacromoleculeReading.from_arrays(
            raw(late), dwell_s, late._f0_mhz()).record(late, "the twin", seeds=1).failed
        # a file that states another echo time than its twin plays is read against no twin of it
        stated = MacromoleculeReading.from_arrays(raw(voxel), dwell_s, voxel._f0_mhz(),
                                                  header={"EchoTime": 0.08})
        assert "not this scan" in stated.record(voxel, "the twin", seeds=1).failed



#**************************************************************************************************#
#                                 Class TestMetaboliteSeriesReading                                #
#**************************************************************************************************#
@pytest.mark.render
class TestMetaboliteSeriesReading:

    def test_the_twins_own_series_gives_back_its_t2(self):
        from mrsandbox import Multiplex, NoLipids, NoMM, Unsuppressed

        n, dwell_s = 2048, 1.0 / 2000.0
        calm = Params(noise=dict(sigma=0.0), spurious=dict(amplitude=0.0),
                      acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                       eddy_transient_rad=0.0), oov=dict(fraction=0.0))
        series = {te: Press(te1_s=0.011, te2_s=te - 0.011, tr_s=2.0) for te in (0.035, 0.068, 0.08)}
        pieces = (Brain.load("icbm152"), Scanner.preset("generic_3t"), series)
        kw = dict(position_mm=(0.0, -20.0, 20.0), size_mm=20.0)
        twin = Multiplex(*pieces, params=calm)
        water = Multiplex(*pieces,
                          params=calm | Params(conc={name: 0.0 for name in twin.params.conc}),
                          water=Unsuppressed(), mm=NoMM(), lipids=NoLipids())
        voxels = {te: twin.scans[te].voxel(**kw) for te in series}
        truth = _stated(voxels[0.035], 0)
        rng = np.random.default_rng(0)

        def raw(fid, sigma):
            # a scanner's carrier sits on water; the package's FIDs are referenced to 0 ppm
            fid = np.asarray(fid) * np.exp(-2j * np.pi * 4.65 * voxels[0.035]._f0_mhz()
                                           * np.arange(n) * dwell_s)
            return (fid + sigma * (rng.standard_normal(n)
                                   + 1j * rng.standard_normal(n)))[:, None, None]

        def data(twin, truth):
            runs, refs = {}, {}
            for te in series:
                _, fid = twin.scans[te].voxel(**kw)._clean_fid(truth, n, dwell_s)
                runs[te] = raw(fid, 2e-4 * np.abs(fid).max())
                ref = np.asarray(water.scans[te].voxel(**kw)._component_fids(
                    _stated(water.scans[te].voxel(**kw), 0), n, dwell_s)["water"])
                refs[te] = raw(ref, 1e-3 * abs(ref[0]))
            return runs, refs

        f0_mhz, header = voxels[0.035]._f0_mhz(), {"Manufacturer": "generic"}
        runs, refs = data(twin, truth)
        reading = MetaboliteSeriesReading.from_arrays(runs, refs, dwell_s, f0_mhz, header)
        assert reading.te_s == (0.035, 0.068, 0.08) and not reading.water.failed
        assert all(reading.ratios[name][0] == 1.0 for name in ("NAA", "Cr"))
        # the draw the data were made with is read back per tissue, as the twin draws the T2s
        # (one factor on the grey and the white), creatine and phosphocreatine together
        t2 = reading.t2_s(voxels, seeds=1)
        drawn = {name: truth.t2[name] for name in ("NAA", "Cr", "PCr")}
        assert set(t2) == {"NAA", "Cr", "PCr"} and isinstance(t2["NAA"], Tissues)
        for name in ("NAA", "Cr"):
            assert t2[name][:2] == pytest.approx(drawn[name][:2], rel=0.03)
        assert t2["PCr"] / drawn["PCr"] == pytest.approx(t2["Cr"].gm / drawn["Cr"].gm, rel=1e-6)
        # a subject whose NAA relaxes at half the drawn T2s reads half, the rest of the twin held
        half = PerTissue(gm=0.5 * drawn["NAA"].gm, wm=0.5 * drawn["NAA"].wm)
        shorter = Multiplex(*pieces, params=calm | Params(t2=dict(NAA=half)))
        halved = MetaboliteSeriesReading.from_arrays(
            *data(shorter, _stated(shorter.scans[0.035].voxel(**kw), 0)), dwell_s, f0_mhz,
            header).t2_s(voxels, seeds=1)
        assert halved["NAA"][:2] == pytest.approx((half.gm.value, half.wm.value), rel=0.1)
        assert halved["Cr"][:2] == pytest.approx(drawn["Cr"][:2], rel=0.1)
        records = reading.records(voxels, "the twin", seeds=1)
        assert [r.leaf for r in records] == ["t2.NAA.gm", "t2.NAA.wm", "t2.Cr.gm", "t2.Cr.wm",
                                             "t2.PCr"]
        assert records[0].value == pytest.approx(t2["NAA"].gm, abs=1e-4)
        # a scanner's own records serve the per-tissue leaves, each tissue its own, chosen
        from mrsandbox.scan.defaults import default_params

        leaf = default_params(records=records).t2.NAA
        assert leaf.chosen == "own" and leaf.own.gm == Uniform(*records[0].prior)
        assert leaf.own.wm == Uniform(*records[1].prior)
        assert records[0].carried_by == "subject" and not records[0].failed
        assert records[0].sequence["te_s"] == (0.035, 0.068, 0.08)
        # references a scale apart fail the series by the water reader's rule
        scaled = MetaboliteSeriesReading.from_arrays(
            runs, {0.035: refs[0.035], 0.068: 0.3 * refs[0.035], 0.08: 0.1 * refs[0.035]},
            dwell_s, f0_mhz, header)
        assert "scale" in scaled.water.failed
        # a line lost in the noise (its area negative at an echo) has no T2: its records fail,
        # the other line's stand
        import dataclasses

        lost = dataclasses.replace(reading, ratios={**reading.ratios, "Cr": (1.0, -0.2, 0.1)})
        refused = {r.leaf: r.failed for r in lost.records(voxels, "the twin", seeds=1)}
        assert all("Cr" in refused[leaf] for leaf in ("t2.Cr.gm", "t2.Cr.wm", "t2.PCr"))
        assert not refused["t2.NAA.gm"] and not refused["t2.NAA.wm"]


#**************************************************************************************************#
#                                 Class TestDiffusionSeriesReading                                 #
#**************************************************************************************************#
class TestDiffusionSeriesReading:

    def test_the_twins_own_series_gives_back_its_adc(self):
        from mrsandbox import DiffusionGradient, Multiplex, Steam
        from mrsandbox.params.values import Tissues

        n, dwell_s = 1024, 1.0 / 3000.0
        # the gradient response still too: the pair's eddy currents are the run's, not the ADC's
        calm = Params(noise=dict(sigma=0.0), spurious=dict(amplitude=0.0),
                      acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                       eddy_transient_rad=0.0), oov=dict(fraction=0.0),
                      gradients=dict(b0_short_hz_per_mt_m=0.0, b0_long_hz_per_mt_m=0.0,
                                     linear_short=0.0, linear_long=0.0))
        series = {b: Steam(0.045, 0.060, tr_s=5.0, diffusion=DiffusionGradient.weighting(
            b, 0.015, 0.0825) if b else None) for b in (0.0, 1.0, 2.0, 4.0)}
        pieces = (Brain.load("icbm152"), Scanner.preset("generic_3t"), series)
        kw = dict(position_mm=(0.0, -20.0, 20.0), size_mm=20.0)
        twin = Multiplex(*pieces, params=calm)
        voxels = {b: twin.scans[b].voxel(**kw) for b in series}
        truth = _stated(voxels[0.0], 0)
        rng = np.random.default_rng(0)

        def data(truth):
            # a scanner's carrier sits on water; the package's FIDs are referenced to 0 ppm
            runs = {}
            for b, voxel in voxels.items():
                fid = np.asarray(voxel._clean_fid(truth, n, dwell_s)[1]) * np.exp(
                    -2j * np.pi * 4.65 * voxel._f0_mhz() * np.arange(n) * dwell_s)
                runs[b] = (fid + 2e-4 * np.abs(fid).max() * (
                    rng.standard_normal(n) + 1j * rng.standard_normal(n)))[:, None, None]
            return runs

        f0_mhz, header = voxels[0.0]._f0_mhz(), {"Manufacturer": "generic"}
        reading = DiffusionSeriesReading.from_arrays(data(truth), dwell_s, f0_mhz, header)
        assert reading.b_ms_um2 == (0.0, 1.0, 2.0, 4.0)
        assert all(reading.ratios[name][0] == 1.0 and reading.ratios[name][-1] < 0.8
                   for name in ("NAA", "Cr"))
        # the draw the data were made with is read back, creatine and phosphocreatine together
        adc = reading.adc_um2_ms(voxels, seeds=1)
        assert set(adc) == {"NAA", "Cr", "PCr"}
        for leaf in adc:
            assert adc[leaf].wm == pytest.approx(truth.diffusion.adc[leaf].wm, rel=0.03)
        # a subject whose NAA diffuses half again as fast reads so, the rest of the twin held
        faster = _stated(voxels[0.0], 0)
        dict.__setitem__(faster.diffusion.adc, "NAA",
                         Tissues(*(1.5 * value for value in truth.diffusion.adc["NAA"])))
        quick = DiffusionSeriesReading.from_arrays(data(faster), dwell_s, f0_mhz,
                                                   header).adc_um2_ms(voxels, seeds=1)
        assert quick["NAA"].wm == pytest.approx(1.5 * truth.diffusion.adc["NAA"].wm, rel=0.1)
        assert quick["Cr"].wm == pytest.approx(truth.diffusion.adc["Cr"].wm, rel=0.1)
        records = reading.records(voxels, "the twin", seeds=1)
        assert [r.leaf for r in records] == [
            f"diffusion.adc.{leaf}.{tissue}" for leaf in ("NAA", "Cr", "PCr")
            for tissue in ("gm", "wm")]
        assert records[1].value == pytest.approx(adc["NAA"].wm, abs=1e-4)
        assert records[0].carried_by == "subject" and not records[0].failed
        assert records[0].measured["b_ms_um2"] == (0.0, 1.0, 2.0, 4.0)
        # a line lost in the noise has no ADC: its records fail, the other line's stand
        import dataclasses

        lost = dataclasses.replace(reading, ratios={**reading.ratios, "Cr": (1.0, -0.2, 0.1, 0.1)})
        refused = {r.leaf: r.failed for r in lost.records(voxels, "the twin", seeds=1)}
        assert all("Cr" in failed for leaf, failed in refused.items() if ".NAA." not in leaf)
        assert not any(failed for leaf, failed in refused.items() if ".NAA." in leaf)


#**************************************************************************************************#
#                                       Class TestGIRFReading                                      #
#**************************************************************************************************#
class TestGIRFReading:

    def test_a_synthetic_thin_slice_measurement_gives_back_its_response(self, tmp_path):
        from mrsandbox.resources import GIRF
        from mrsandbox.resources.girf import GIRF_MEASUREMENT
        from mrsandbox.scan.profile import ScannerProfile

        # the truth: one exponential eddy term (5 ms) in the B0 and self terms, a damped
        # resonance at 1.5 kHz (100 Hz wide, causal: a Lorentzian and its mirror) in the B0
        # term, a flat cross term of 0.2 percent into y
        dt, n, gammabar = 1e-5, 5000, GIRF_MEASUREMENT["gammabar_hz_per_mt"]
        grid = np.fft.fftshift(np.fft.fftfreq(n, dt))
        w = 2.0 * np.pi * grid
        decay = 1j * w * 0.005 / (1.0 + 1j * w * 0.005)
        lorentzian = lambda f: 1.0 / (1.0 + 1j * (f - 1500.0) / 100.0)
        b0 = 0.4 / gammabar * decay + 1e-4 * (lorentzian(grid) + np.conj(lorentzian(-grid)))
        truth = GIRF({axis: {"b0": (grid, b0), axis: (grid, 1.0 - 0.01 * decay),
                             "y" if axis != "y" else "z": (grid, np.full(n, 0.002 + 0j))}
                      for axis in "xyz"}, name="truth")
        # the measurement: triangles of six amplitudes at a slew of 180 T/m/s, both
        # polarities, four thin slices along the axis (the deposit's offsets), nine in-plane
        # places each
        slew, t = 180e3, np.arange(n) * dt
        inputs = []
        for amplitude in (9.0, 15.0, 21.0, 27.0, 33.0, 39.0):
            rise = amplitude / slew
            triangle = np.interp(t, [0.002, 0.002 + rise, 0.002 + 2 * rise], [0.0, amplitude, 0.0],
                                 left=0.0, right=0.0)
            inputs.extend([triangle, -triangle])
        inputs = np.array(inputs)
        rng = np.random.default_rng(0)
        readings = {}
        for k, axis in enumerate("xyz"):
            positions = np.array([[0.0, 0.0, 0.0] for _ in range(36)])
            places = [(a, b) for a in (-20.0, 0.0, 20.0) for b in (-20.0, 0.0, 20.0)]
            for i, offset in enumerate((-16.0, -8.0, 8.0, 16.0)):
                for j, (a, b) in enumerate(places):
                    row = positions[9 * i + j]
                    row[k] = offset
                    row[(k + 1) % 3], row[(k + 2) % 3] = a, b

            def induced(waveform):
                # the truth's fields on the window's own grid, bin for bin (GIRF's own call
                # interpolates a response onto a longer buffer, which windows its tail)
                spectrum = np.fft.rfft(waveform)
                fields = {}
                for term, (_, response) in truth.terms[axis].items():
                    h = np.fft.ifftshift(response)[: n // 2 + 1] - (1.0 if term == axis else 0.0)
                    fields[term] = (np.fft.irfft(spectrum * h, n)
                                    * (gammabar if term == "b0" else 1.0))
                return fields

            signals = []
            for waveform in inputs:
                fields = induced(waveform)
                gradient = {term: np.zeros(n) for term in "xyz"}
                gradient.update({term: field for term, field in fields.items() if term != "b0"})
                gradient[axis] = gradient[axis] + waveform
                rate = fields["b0"] + gammabar * sum(
                    gradient[term][None, :] * positions[:, m, None] / 1e3
                    for m, term in enumerate("xyz"))
                # the phase at each sample: the band-limited field's exact integral, interval by
                # interval (the dwell's sinc and half-sample delay in the frequency domain)
                f = np.fft.rfftfreq(n, dt)
                steps = np.fft.irfft(np.fft.rfft(rate, axis=-1) * dt * np.sinc(f * dt)
                                     * np.exp(-1j * np.pi * f * dt), n, axis=-1)
                phase = 2.0 * np.pi * np.cumsum(steps, axis=-1)
                signals.append(np.exp(1j * phase))
            signals = np.array(signals)
            # a little noise: the reader's algebra is gated here, the measurement's SNR (the
            # deposit's 121 places and 18 amplitudes a slice) is its own
            noise = 1e-5 * (rng.standard_normal(signals.shape)
                            + 1j * rng.standard_normal(signals.shape))
            references = np.ones((36, n), dtype=complex)
            readings[axis] = GIRFReading.from_arrays(axis, inputs, signals + noise, references,
                                                     positions, dt)
        reading = readings["x"]
        assert reading.runs == 12 and reading.positions == 36
        assert set(reading.terms) == set(GIRFReading.TERMS)
        # within the triangles' band the terms come back: the self term one minus the eddy
        # term, the B0 term with its resonance, the cross term flat, the other nothing
        band = np.abs(grid) < 2000.0
        np.testing.assert_allclose(reading.terms["x"][band] - 1.0, (-0.01 * decay)[band], atol=1e-4)
        np.testing.assert_allclose(reading.terms["b0"][band], b0[band],
                                   atol=0.02 * np.abs(b0).max())
        np.testing.assert_allclose(reading.terms["y"][band], 0.002, atol=2e-4)
        np.testing.assert_allclose(reading.terms["z"][band], 0.0, atol=2e-4)
        # the three readings make the response, which predicts the truth's fields, and a
        # profile keeps it by its file
        with pytest.raises(ValueError):
            GIRFReading.girf({"x": reading}, "own")
        girf = GIRFReading.girf(readings, "own")
        waveform = np.interp(t, [0.01, 0.0102, 0.0122, 0.0124], [0.0, 30.0, 30.0, 0.0],
                             left=0.0, right=0.0)
        found, expected = (g("x", waveform, dt, bandwidth_hz=4000.0) for g in (girf, truth))
        for term in ("b0", "x", "y"):
            np.testing.assert_allclose(found[term], expected[term],
                                       atol=0.02 * np.abs(expected[term]).max())
        path = tmp_path / "own.girf.npz"
        girf.save(path)
        profile = ScannerProfile(Scanner.preset("generic_3t"), (), girf=GIRF.open(path))
        profile.save(tmp_path / "profile.json")
        loaded = ScannerProfile.load(tmp_path / "profile.json")
        assert loaded.girf.name == str(path)
        np.testing.assert_allclose(loaded.girf.terms["z"]["b0"][1], readings["z"].terms["b0"])
