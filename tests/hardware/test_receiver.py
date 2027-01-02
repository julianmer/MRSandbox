####################################################################################################
#                                         test_receiver.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 18/09/26                                                                                #
#                                                                                                  #
# Purpose: The digital receiver: the decimation filter's onset corrupts the first points of a FID  #
#          and leaves the rest of an in-band signal alone.                                         #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import numpy as np
import pytest
from scipy import signal

from mrsandbox import Brain, Params, Press, Receiver, Scanner, VirtualScan


#**************************************************************************************************#
#                                         Class TestFilter                                         #
#**************************************************************************************************#
class TestFilter:

    def test_a_step_gives_the_running_sum_of_the_taps(self):
        # a constant signal switched on at the acquisition's start: output n is the
        # part of the filter that has seen it, half at the first point
        receiver = Receiver(oversampling=4, span_dwells=6)
        fine_n, _ = receiver.grid(32, 2.5e-4)
        out = receiver.decimate(np.ones(fine_n, dtype=np.complex64), 32)
        taps = signal.firwin(2 * 24 + 1, 0.25, window="hamming")
        np.testing.assert_allclose(out.real[:7], np.cumsum(taps)[24::4], atol=1e-6)
        assert abs(out[0].real - 0.5 * (1.0 + taps[24])) < 1e-6
        np.testing.assert_allclose(out[6:], 1.0, atol=1e-6)

    def test_the_group_delay_is_removed(self):
        # an in-band line away from the onset comes out where it went in, to the
        # passband ripple of the window (a few tenths of a percent) and with no phase
        receiver = Receiver()
        fine_n, fine_dwell = receiver.grid(256, 2.5e-4)
        line = lambda n, dwell: np.exp((2j * np.pi * 300.0 - 20.0) * np.arange(n) * dwell)
        out = receiver.decimate(line(fine_n, fine_dwell), 256)
        np.testing.assert_allclose(out[16:], line(256, 2.5e-4)[16:], atol=5e-3)
        assert np.abs(np.angle(out[16:64] / line(256, 2.5e-4)[16:64])).max() < 1e-4

    def test_the_crop_keeps_the_middle_of_the_records_spectrum(self):
        # no filter on the receiver's grid: the record at twice the band, the middle half of
        # its spectrum kept, as a Siemens file is read; a decaying line comes out with its
        # first point at about three quarters, the next ones ringing about the line and
        # falling off, and the rest where they went in
        receiver = Receiver(oversampling=2, span_dwells=None)
        assert receiver.grid(1024, 2.5e-4) == (2048, 1.25e-4)
        line = lambda n, dwell: np.exp((2j * np.pi * 120.0 - 20.0) * np.arange(n) * dwell)
        fine = line(2048, 1.25e-4)
        out = receiver.decimate(fine, 1024)
        spectrum = np.fft.fftshift(np.fft.fft(fine))[512:1536]
        np.testing.assert_allclose(out, np.fft.ifft(np.fft.ifftshift(spectrum)) / 2.0, atol=1e-6)
        ratio = out / line(1024, 2.5e-4)
        assert 0.70 < ratio[0].real < 0.80 and 1.04 < ratio[1].real < 1.10
        assert 0.94 < ratio[2].real < 0.98 and 1.01 < ratio[3].real < 1.05
        np.testing.assert_allclose(np.abs(ratio[64:512]), 1.0, atol=5e-3)
        # noise stays white at its density
        rng = np.random.default_rng(0)
        white = rng.standard_normal((64, receiver.noise_points(1024))) + 1j * rng.standard_normal(
            (64, receiver.noise_points(1024)))
        power = (np.abs(np.fft.fftshift(np.fft.fft(receiver.colour(np.sqrt(2.0) * white)),
                                        axes=-1)) ** 2).mean(axis=0) / 1024
        assert abs(power.mean() / 2.0 - 1.0) < 0.05
        assert abs(power[:100].mean() / power[462:562].mean() - 1.0) < 0.1
        np.testing.assert_allclose(receiver.power(np.linspace(-0.5, 0.5, 11)), 1.0)


    def test_noise_keeps_its_density_and_rolls_off_at_the_band_edges(self):
        # white noise at the receiver's rate, filtered with no onset: the centre of
        # the spectrum keeps the density of the unfiltered draw, the very edge holds
        # half (the cut passes a quarter of the power there, and decimation folds the
        # quarter from beyond it back in)
        from mrsandbox.scan.voxel import receiver_noise

        receiver, n = Receiver(), 4096
        floors = []
        for chosen in (None, receiver):
            power = np.zeros(n)
            for seed in range(16):
                noise = receiver_noise(np.random.default_rng(seed), 2.0, n, chosen)
                assert noise.shape == (n,)
                power += np.abs(np.fft.fftshift(np.fft.fft(noise))) ** 2
            floors.append(power)
        white, coloured = floors
        centre, edge = slice(n // 2 - n // 8, n // 2 + n // 8), slice(0, n // 64)
        assert abs(coloured[centre].sum() / white[centre].sum() - 1.0) < 0.05
        assert 0.4 < coloured[edge].sum() / white[edge].sum() < 0.6
        # the array's correlated channels pass the same filter
        from mrsandbox import CoilArray

        coils = CoilArray.ring(4)
        assert receiver_noise(np.random.default_rng(0), 2.0, 64, receiver, coils).shape == (4, 64)


#**************************************************************************************************#
#                                          Class TestScan                                          #
#**************************************************************************************************#
@pytest.mark.render
class TestScan:

    def test_the_first_points_carry_the_filter_onset(self):
        brain = Brain.load("icbm152")
        pieces = (Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019))
        quiet = Params(noise=dict(sigma=0.0), spurious=dict(amplitude=0.0),
                       acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                        eddy_transient_rad=0.0), oov=dict(fraction=0.0))
        kw = dict(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)
        ideal = VirtualScan(brain, *pieces, params=quiet).voxel(**kw)
        real = VirtualScan(brain, *pieces, params=quiet, receiver=Receiver()).voxel(**kw)
        clean, filtered = ideal.fid(seed=7, npoints=512)[1], real.fid(seed=7, npoints=512)[1]
        assert 0.45 < abs(filtered[0] / clean[0]) < 0.65
        assert np.abs(filtered[1:8] - clean[1:8]).max() > 5e-3 * np.abs(clean).max()
        assert np.abs(filtered[16:] - clean[16:]).max() < 2e-3 * np.abs(clean).max()
        # the components pass the same linear filter and the header names the receiver
        whole = real.acquire(seed=7, npoints=256)
        parts = real.acquire_components(seed=7, npoints=256)
        np.testing.assert_allclose(np.asarray(parts[:]).sum(axis=-1)[..., 0], np.asarray(whole[:]),
                                   atol=1e-3 * np.abs(clean).max())
        assert whole.hdr_ext["SimulationPhantom"]["receiver"] == {"oversampling": 8,
                                                                  "span_dwells": 8}

    def test_the_receiver_stands_at_the_carrier(self):
        brain = Brain.load("icbm152")
        pieces = (Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019))
        quiet = Params(noise=dict(sigma=0.0), spurious=dict(amplitude=0.0),
                       acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                        eddy_transient_rad=0.0), oov=dict(fraction=0.0))
        kw = dict(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)

        def file(params, **scan):
            data = VirtualScan(brain, *pieces, params=params, **scan).voxel(**kw).acquire(
                seed=7, npoints=4096)
            return np.asarray(data[:])[0, 0, 0]

        # a receiver that starts one dwell late delivers the same file a sample on: the phase
        # the lines gather over the delay is counted from the file's own centre
        plain = file(quiet)
        late = file(quiet | Params(acquisition=dict(delay_s=1.0 / 4000.0)))
        np.testing.assert_allclose(late[:-1], plain[1:], atol=1e-3 * np.abs(plain).max())
        # the filter's band lies about that centre: the noise falls alike at both edges
        noise = file(Params(noise=dict(sigma=1e6)), receiver=Receiver())
        power = np.abs(np.fft.fftshift(np.fft.fft(noise))) ** 2
        assert abs(power[:256].sum() / power[-256:].sum() - 1.0) < 0.2

