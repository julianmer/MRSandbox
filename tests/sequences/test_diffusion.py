####################################################################################################
#                                         test_diffusion.py                                        #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 09/09/26                                                                                #
#                                                                                                  #
# Purpose: Diffusion gate: the b-value built from the sequence's own gradient events matches the   #
#          analytic law, stored helices keep attenuating through a mixing time, axes add           #
#          independently, the filters standing for crushers weight as the crushers would, a pair   #
#          with a duration weights and restricts as its finite pulses do, and exp(-b ADC) reaches  #
#          the rendered voxel exactly, each water part with its tissue's ADC.                      #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import math

import numpy as np
import pytest

from keras import ops

from mrsandbox import (Brain, Chess, CoherenceFilter, Delay, DiffusionGradient, Engine, Gradient,
                       LocalizedMegaPress, LocalizedSteam, NoLipids, NoMM, NoWater, Params,
                       PerTissue, Press, Pulse, Scanner, Sequence, ShapedPulse, SpinSystem, Steam,
                       Unsuppressed, VirtualScan)
from mrsandbox.sequences.diffusion import (ROOTS, attenuation, b_matrix_ms_um2, b_value_ms_um2,
                                           kicks)

K, DELTA = 40.0, 0.05  # cycles per mm, seconds
EXPECTED = (2.0 * math.pi * K * 1e3) ** 2 * DELTA * 1e-9  # the analytic kick-pair b


#**************************************************************************************************#
#                                         Class TestBValue                                         #
#**************************************************************************************************#
class TestBValue:

    #*******************#
    #   the kick pair   #
    #*******************#
    def test_kick_pair_matches_the_analytic_b(self):
        pgse = Sequence(Pulse(90.0), CoherenceFilter(-1), Gradient(K), Delay(DELTA),
                        Gradient(-K), Delay(0.005))
        assert abs(b_value_ms_um2(pgse) - EXPECTED) < 1e-9 * EXPECTED

    #***************#
    #   spin echo   #
    #***************#
    def test_same_sign_pair_around_a_refocusing_pulse_matches(self):
        echo = Sequence(Pulse(90.0), CoherenceFilter(+1), Gradient(K), Delay(DELTA / 2.0),
                        Pulse(180.0, phase_deg=90.0), CoherenceFilter(-1), Delay(DELTA / 2.0),
                        Gradient(K), Delay(0.010))
        assert abs(b_value_ms_um2(echo) - EXPECTED) < 1e-9 * EXPECTED
        assert b_value_ms_um2(Press(0.011, 0.019)) == 0.0  # filters carry no moments

    #*********************#
    #   pulses in hertz   #
    #*********************#
    def test_a_pulse_given_in_hertz_turns_the_pathway_by_what_it_does(self):
        # a file's pulses come with their amplitude in Hz and no flip, the SLR pulses with
        # both, a slab off the centre with a constant frequency track: no filter names the
        # pathway, so the excitation must raise the order and the refocusing pulse or the
        # full passage turn it over
        block, away = np.ones(16, dtype=np.float32), np.full(16, 300.0, dtype=np.float32)
        excitation = ShapedPulse(None, 0.001, block, peak_hz=250.0)
        pairs = (
            (excitation, ShapedPulse(None, 0.001, block, peak_hz=500.0, phase_deg=90.0)),
            (ShapedPulse(None, 0.001, block, peak_hz=250.0, frequency_hz=away),
             ShapedPulse(None, 0.001, block, peak_hz=500.0, frequency_hz=away)),
            (ShapedPulse.slr(90.0, 0.0026, 6.0, "excitation", steps=64),
             ShapedPulse.slr(180.0, 0.0065, 6.24, "refocusing", steps=64)),
            (excitation, ShapedPulse.goia_wurst(0.0045, 10000.0, 640.0, modulation=0.85,
                                                steps=128)))
        for first, second in pairs:
            echo = Sequence(first, Gradient(K), Delay(DELTA / 2.0), second, Delay(DELTA / 2.0),
                            Gradient(K), Delay(0.010))
            expected = EXPECTED * (DELTA + second.duration_s) / DELTA
            assert abs(b_value_ms_um2(echo) - expected) < 1e-9 * expected

    def test_a_slice_gradient_and_its_rephasing_lobe_leave_no_helix(self):
        # the half of the slice gradient after the excitation's middle is what the lobe takes
        # back; a saturation slab, its filter on order zero, leaves nothing to take back
        slab = ShapedPulse(None, 0.002, np.ones(16, dtype=np.float32), peak_hz=125.0,
                           gradient_hz_per_mm=100.0, gradient_axis="z")
        played = kicks(Sequence(slab, Gradient(-0.1, axis="z"), Delay(0.010)))[1]
        assert [kick[2] for _, kick in played] == pytest.approx([0.0, 0.1, -0.1])
        assert not np.any([kick for _, kick in kicks(Sequence(slab, CoherenceFilter(0)))[1]])

    #**********************#
    #   selective pulses   #
    #**********************#
    def test_a_pulse_whose_band_misses_the_detected_spin_leaves_its_pathway(self):
        # a suppression pulse on the water with its spoiler before a spin echo and an editing
        # pulse inside it, by their flips or in hertz, no filter anywhere: at the scan's field
        # neither turns the spin at 3 ppm, so the echo keeps its own b; at a field where the
        # suppression pulse's band reaches that spin, the pulse is its excitation
        block = np.ones(16, dtype=np.float32)
        stated = ShapedPulse.gaussian(90.0, 0.015, offset_ppm=4.65)
        hertz = ShapedPulse(None, 0.015, stated.envelope, offset_ppm=4.65,
                            peak_hz=stated.played_peak_hz)
        echo = (ShapedPulse(None, 0.001, block, peak_hz=250.0), Gradient(K), Delay(DELTA / 2.0),
                ShapedPulse.gaussian(180.0, 0.015, offset_ppm=1.9),
                ShapedPulse(None, 0.001, block, peak_hz=500.0), Delay(DELTA / 2.0), Gradient(K),
                Delay(0.010))
        expected = EXPECTED * (DELTA + 0.016) / DELTA
        for saturation in (stated, hertz):
            whole = Sequence(saturation, Gradient(10.0 * K, axis="y"), Delay(0.050), *echo)
            assert abs(b_value_ms_um2(whole, 123.2) - expected) < 1e-9 * expected
            assert b_value_ms_um2(whole, 5.0) > 100.0 * expected

    #*************#
    #   storage   #
    #*************#
    def test_stored_helix_keeps_attenuating_through_a_mixing_time(self):
        tm = 0.2
        steam = Sequence(Pulse(90.0), CoherenceFilter(-1), Gradient(K), Delay(DELTA),
                         Pulse(90.0), CoherenceFilter(0), Gradient(3.7), Delay(tm),
                         Pulse(90.0), CoherenceFilter(-1), Gradient(-K), Delay(0.005))
        expected = (2.0 * math.pi * K * 1e3) ** 2 * (DELTA + tm) * 1e-9
        # the TM crusher plays at coherence order zero and adds nothing, while the
        # stored helix attenuates through the whole mixing time, as a stimulated echo does
        assert abs(b_value_ms_um2(steam) - expected) < 1e-9 * expected

    def test_played_crushers_follow_the_pathway_no_filter_names(self):
        # the stimulated echo: the half's kick comes back turned over, the mixing spoiler
        # plays on the stored order
        te, tm = 0.02, 0.2
        expected = (2.0 * math.pi * 0.15 * 1e3) ** 2 * (te / 2.0 + tm) * 1e-9
        steam = Steam(te, tm, crushers=(0.15, 0.25))
        assert abs(b_value_ms_um2(steam) - expected) < 1e-9 * expected
        # a suppression train leaves the order at zero: the excitation raises it again
        assert abs(b_value_ms_um2(Chess(3) + steam) - expected) < 1e-9 * expected

    #**********#
    #   axes   #
    #**********#
    def test_axes_add_independently(self):
        crossed = Sequence(Pulse(90.0), CoherenceFilter(-1), Gradient(K, axis="x"),
                           Gradient(K, axis="y"), Delay(DELTA), Gradient(-K, axis="x"),
                           Gradient(-K, axis="y"), Delay(0.005))
        assert abs(b_value_ms_um2(crossed) - 2.0 * EXPECTED) < 1e-9 * EXPECTED

    #******************#
    #   filter pairs   #
    #******************#
    def test_a_filter_pair_weights_like_the_crushers_it_stands_for(self):
        # an editing pair keeps the order and carries opposite moments; a refocusing pair
        # carries equal moments across the order's turn: both rephase and both weight by
        # (2 pi m)^2 tau, and nothing is left helical afterwards (the trailing delay is free)
        editing = Sequence(Pulse(90.0), CoherenceFilter(-1, K), Delay(DELTA),
                           CoherenceFilter(-1, -K), Delay(0.5))
        refocusing = Sequence(Pulse(90.0), CoherenceFilter(+1, K), Delay(DELTA / 2.0),
                              Pulse(180.0, phase_deg=90.0), Delay(DELTA / 2.0),
                              CoherenceFilter(-1, K), Delay(0.5))
        for pair in (editing, refocusing):
            assert abs(b_value_ms_um2(pair) - EXPECTED) < 1e-9 * EXPECTED

    def test_the_editing_designs_carry_their_crusher_pairs(self, monkeypatch):
        # LocalizedMegaPress's two editing pairs: 2 (2 pi m)^2 tau over the design without them
        kw = dict(f0_mhz=127.77, edit_s=0.015, size_mm=30.0)
        with_pairs = b_value_ms_um2(LocalizedMegaPress(7.43, **kw))
        m = LocalizedMegaPress.EDIT_CRUSHER_PER_MM
        monkeypatch.setattr(LocalizedMegaPress, "EDIT_CRUSHER_PER_MM", 0.0)
        without = b_value_ms_um2(LocalizedMegaPress(7.43, **kw))
        pairs = 2.0 * (2.0 * math.pi * m * 1e3) ** 2 * 0.015 * 1e-9
        assert abs(with_pairs - without - pairs) < 1e-9 * pairs
        assert without < 1e-3 * pairs  # the refocusing crushers stay unplayed


    #******************#
    #   the b-matrix   #
    #******************#
    def test_the_b_matrix_carries_the_cross_terms_and_its_trace_is_b(self):
        # kicks on x and y helical over the same interval correlate: B_xy = (2 pi)^2 kx ky t;
        # the trace is the b-value the package always had
        crossed = Sequence(Pulse(90.0), CoherenceFilter(-1), Gradient(K, axis="x"),
                           Gradient(2.0 * K, axis="y"), Delay(DELTA), Gradient(-K, axis="x"),
                           Gradient(-2.0 * K, axis="y"), Delay(0.005))
        matrix = b_matrix_ms_um2(crossed)
        assert abs(matrix[0, 1] - 2.0 * EXPECTED) < 1e-9 * EXPECTED
        assert abs(matrix[0, 0] - EXPECTED) < 1e-9 * EXPECTED
        assert abs(matrix[1, 1] - 4.0 * EXPECTED) < 1e-9 * EXPECTED
        assert matrix[2, 2] == 0.0 and matrix[0, 2] == 0.0
        assert abs(np.trace(matrix) - b_value_ms_um2(crossed)) < 1e-12


#**************************************************************************************************#
#                                        Class TestCylinders                                       #
#**************************************************************************************************#
#                                                                                                  #
# The powder average of randomly oriented cylinders under a design's kicks: the sticks' closed     #
# form along one direction, exp(-b D / 3) under three axes in turn, the cylinder's form factor at  #
# long times, van Gelderen's pulses in their zero-duration limit.                                  #
#                                                                                                  #
#**************************************************************************************************#
class TestCylinders:

    D, R = 0.45, 1.5  # um^2/ms, um

    @staticmethod
    def pair(q_per_mm, delta_s, axis="x"):
        return Sequence(Pulse(90.0), CoherenceFilter(-1), Gradient(q_per_mm, axis=axis),
                        Delay(delta_s), Gradient(-q_per_mm, axis=axis), Delay(0.005))

    #************#
    #   sticks   #
    #************#
    def test_one_direction_gives_the_sticks_closed_form(self):
        design = self.pair(K, DELTA)
        b = b_value_ms_um2(design)
        closed = math.sqrt(math.pi / (4.0 * b * self.D)) * math.erf(math.sqrt(b * self.D))
        assert abs(attenuation(design, self.D) - closed) < 1e-4 * closed

    def test_three_axes_in_turn_give_the_gaussian_third(self):
        # a pair on each axis over its own interval: an isotropic b-matrix, under which every
        # stick sees b D / 3 whatever its direction
        events = [Pulse(90.0), CoherenceFilter(-1)]
        for axis in "xyz":
            events += [Gradient(K, axis=axis), Delay(DELTA), Gradient(-K, axis=axis)]
        design = Sequence(*events, Delay(0.005))
        b = b_value_ms_um2(design)
        assert abs(b - 3.0 * EXPECTED) < 1e-9 * EXPECTED
        assert abs(attenuation(design, self.D) - math.exp(-b * self.D / 3.0)) < 1e-6

    #******************#
    #   the cylinder   #
    #******************#
    def test_the_mode_sum_is_the_cylinders_eighth(self):
        assert abs(np.sum(1.0 / (ROOTS ** 2 * (ROOTS ** 2 - 1.0))) - 0.125) < 1e-6

    def test_a_long_pair_leaves_the_form_factor_across_the_fibre(self):
        # a weak pair far apart (the diffusion length past the radius): along the fibre the free
        # decay exp(-b D cos^2), across it exp(-(2 pi q)^2 R^2 / 4 sin^2), averaged over the sphere
        q, delta_s = 5.0, 1.0
        design = self.pair(q, delta_s)
        b = b_value_ms_um2(design)
        theta = (np.arange(4000) + 0.5) / 4000 * math.pi
        expected = np.sum(np.sin(theta) * np.exp(
            -b * self.D * np.cos(theta) ** 2
            - (2.0 * math.pi * q * 1e-3) ** 2 * self.R ** 2 / 4.0 * np.sin(theta) ** 2)
        ) / np.sum(np.sin(theta))
        assert abs(attenuation(design, self.D, self.R) - expected) < 1e-4 * expected

    def test_the_kicks_are_van_gelderens_pulses_at_zero_duration(self):
        # van Gelderen et al. 1994 across a cylinder for a pulsed pair (delta, Delta) with the
        # pulses a ten-thousandth of their spacing (the finite pulses differ at that order),
        # powder averaged with the free decay along the fibre, against the kicks the same
        # spacing apart
        q_per_um, big_delta_ms = 0.04, 50.0
        delta_ms = 1e-4 * big_delta_ms
        alpha = ROOTS / self.R
        x = self.D * alpha ** 2
        theta = (np.arange(4000) + 0.5) / 4000 * math.pi
        design = self.pair(q_per_um * 1e3, big_delta_ms * 1e-3)
        b = b_value_ms_um2(design)
        across = []
        for s in np.sin(theta):
            gamma_g = 2.0 * math.pi * q_per_um * s / delta_ms
            terms = (2.0 * x * delta_ms - 2.0 + 2.0 * np.exp(-x * delta_ms)
                     + 2.0 * np.exp(-x * big_delta_ms) - np.exp(-x * (big_delta_ms - delta_ms))
                     - np.exp(-x * (big_delta_ms + delta_ms)))
            across.append(np.exp(-2.0 * gamma_g ** 2 * np.sum(
                terms / (self.D ** 2 * alpha ** 6 * (alpha ** 2 * self.R ** 2 - 1.0)))))
        expected = np.sum(np.sin(theta) * np.asarray(across)
                          * np.exp(-b * self.D * np.cos(theta) ** 2)) / np.sum(np.sin(theta))
        assert abs(attenuation(design, self.D, self.R) - expected) < 1e-4 * expected
        # and the sticks are the cylinders at no radius
        assert abs(attenuation(design, self.D, 0.0) - attenuation(design, self.D)) < 1e-12


#**************************************************************************************************#
#                                       Class TestPulsedPair                                       #
#**************************************************************************************************#
#                                                                                                  #
# A diffusion pair with a duration in STEAM: the Stejskal-Tanner b-value on the ideal and the      #
# played design, van Gelderen's finite pulses across a fibre, the gradient the scanner must play,  #
# and the spins as without it.                                                                     #
#                                                                                                  #
#**************************************************************************************************#
class TestPulsedPair:

    TE, TM, DELTA_S, D = 0.040, 0.050, 0.015, 0.35  # s, s, s, um^2/ms

    #*****************#
    #   the b-value   #
    #*****************#
    def test_the_pair_weights_by_stejskal_and_tanners_b(self):
        for b in (1.0, 5.0, 25.0):
            pair = DiffusionGradient.weighting(b, self.DELTA_S, self.TE / 2.0 + self.TM)
            assert abs(b_value_ms_um2(Steam(self.TE, self.TM, diffusion=pair)) - b) < 5e-4 * b
            # the played design adds what its own pathway already carried
            own = b_value_ms_um2(LocalizedSteam(self.TE, self.TM, 123.2))
            played = b_value_ms_um2(LocalizedSteam(self.TE, self.TM, 123.2, diffusion=pair))
            assert abs(played - own - b) < 5e-4 * b

    #***********************#
    #   the finite pulses   #
    #***********************#
    def test_the_pulses_restrict_as_van_gelderens_across_a_fibre(self):
        # van Gelderen et al. 1994 for the pair's own delta and Delta, powder averaged with the
        # free decay along the fibre: kicks of no duration miss it by a fifth at 2 um
        b, big_delta_ms, delta_ms = 25.0, (self.TE / 2.0 + self.TM) * 1e3, self.DELTA_S * 1e3
        pair = DiffusionGradient.weighting(b, self.DELTA_S, self.TE / 2.0 + self.TM)
        cos = 1.0 - 2.0 * (np.arange(20000) + 0.5) / 20000
        for radius in (0.25, 1.0, 2.0):
            x = self.D * (ROOTS / radius) ** 2
            terms = (2.0 * x * delta_ms - 2.0 + 2.0 * np.exp(-x * delta_ms)
                     + 2.0 * np.exp(-x * big_delta_ms) - np.exp(-x * (big_delta_ms - delta_ms))
                     - np.exp(-x * (big_delta_ms + delta_ms)))
            across = 2.0 * (2.0 * math.pi * pair.moment_per_mm * 1e-3 / delta_ms) ** 2 * np.sum(
                terms / (self.D ** 2 * (ROOTS / radius) ** 6 * (ROOTS ** 2 - 1.0)))
            expected = np.mean(np.exp(-b * self.D * cos ** 2 - across * (1.0 - cos ** 2)))
            got = attenuation(Steam(self.TE, self.TM, diffusion=pair), self.D, radius)
            assert abs(got - expected) < 3e-3 * expected

    #******************#
    #   the hardware   #
    #******************#
    def test_the_scanner_must_have_the_gradient_and_the_time(self):
        scanner = Scanner.preset("siemens_prisma_3t")
        pair = DiffusionGradient.weighting(5.0, self.DELTA_S, self.TE / 2.0 + self.TM)
        assert not Steam(self.TE, self.TM, diffusion=pair).violations(scanner)
        strong = DiffusionGradient.weighting(25.0, self.DELTA_S, self.TE / 2.0 + self.TM)
        assert Steam(self.TE, self.TM, diffusion=strong).violations(scanner)[0].startswith(
            "diffusion gradient 154.5 mT/m")
        long = DiffusionGradient.weighting(5.0, 0.030, self.TE / 2.0 + self.TM)
        assert "too short" in Steam(self.TE, self.TM, diffusion=long).violations(scanner)[-1]

    #***************#
    #   the spins   #
    #***************#
    def test_the_spins_play_as_without_the_pair_on_one_graph(self):
        (lactate,) = SpinSystem.from_database("Lac")
        engine = Engine(3.0)
        weak, strong = (Steam(self.TE, self.TM, diffusion=DiffusionGradient.weighting(
            b, self.DELTA_S, self.TE / 2.0 + self.TM)) for b in (1.0, 5.0))
        assert weak.structure() == strong.structure()
        plain, weighted = (ops.convert_to_numpy(engine.lines(design, lactate)[1])
                           for design in (Steam(self.TE, self.TM), strong))
        np.testing.assert_allclose(weighted, plain, atol=1e-6)


#**************************************************************************************************#
#                                       Class TestAttenuation                                      #
#**************************************************************************************************#
class TestAttenuation:

    #**********************#
    #   the rendered law   #
    #**********************#
    @pytest.mark.render  # a full-scan render, skipped on the tensorflow CI leg
    def test_rendered_amplitudes_fade_by_exp_minus_b_adc(self):
        brain = Brain.load("icbm152")
        weighted = Sequence(Pulse(90.0), CoherenceFilter(+1), Gradient(30.0),
                            Delay(0.020), Pulse(180.0, phase_deg=90.0), CoherenceFilter(-1),
                            Delay(0.020), Gradient(30.0), Delay(0.005))
        b = (2.0 * math.pi * 30.0 * 1e3) ** 2 * 0.040 * 1e-9  # the independent expectation
        conc = {name: 0.0 for name in VirtualScan.default_params().conc}
        conc["sIns"] = 5.0
        quiet = Params(noise=dict(sigma=0.0), spurious=dict(amplitude=0.0),
                       acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0,
                                        delay_s=0.0, eddy_transient_rad=0.0),
                       conc=conc,
                       # pin the drawn mm ADC so both trees consume the same randomness
                       diffusion=dict(mm=0.0075))
        frozen = quiet | Params(diffusion=dict(
            adc={name: 0.0 for name in conc}, water=0.0, mm=0.0, lipids=0.0))
        kw = dict(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)
        pieces = (Scanner.preset("generic_3t"), weighted)
        sources = dict(water=NoWater(), lipids=NoLipids(), mm=NoMM())
        still = VirtualScan(brain, *pieces, params=frozen, **sources).voxel(**kw)
        fading = VirtualScan(brain, *pieces, params=quiet, **sources).voxel(**kw)
        _, reference = still.spectrum(seed=7, npoints=2048)
        truth = fading.sample(seed=7)
        adc = truth.diffusion.adc["sIns"]
        f = fading.fractions
        total = f.gm + f.wm + f.csf
        adc = (f.gm * adc.gm + f.wm * adc.wm + f.csf * adc.csf) / total
        # the metabolite decay law is the drawn model: the monoexponential
        # representation, or the consensus sticks whose powder average is
        # sqrt(pi / (4 b D)) erf(sqrt(b D)) with D = 3 ADC (Ligneul 2024, 5.1)
        x = b * adc
        sticks = math.sqrt(math.pi / (12.0 * x)) * math.erf(math.sqrt(3.0 * x))
        for model, law in (("gaussian", math.exp(-x)), ("sticks", sticks)):
            modelled = VirtualScan(brain, *pieces,
                                   params=quiet | Params(diffusion=dict(model=model)),
                                   **sources).voxel(**kw)
            _, attenuated = modelled.spectrum(seed=7, npoints=2048)
            ratio = np.abs(np.asarray(attenuated)).max() / np.abs(np.asarray(reference)).max()
            assert abs(ratio - law) < 1e-3 * law
        # a drawn radius restricts across the fibres on top: the rendered decay is the
        # cylinders' under the design's own kicks, below the sticks'
        radius = 1.5
        restricted = VirtualScan(brain, *pieces,
                                 params=quiet | Params(diffusion=dict(radius_um=radius)),
                                 **sources).voxel(**kw)
        _, attenuated = restricted.spectrum(seed=7, npoints=2048)
        ratio = np.abs(np.asarray(attenuated)).max() / np.abs(np.asarray(reference)).max()
        law = attenuation(weighted, 3.0 * adc, radius)
        assert abs(ratio - law) < 1e-3 * law and law < sticks
        # the sticks decay is weaker than the Gaussian one at this b and the two
        # agree to first order at low b (the ADC is the same low-b slope)
        assert sticks > math.exp(-x)
        low = 0.05 * adc
        assert abs(math.sqrt(math.pi / (12.0 * low)) * math.erf(math.sqrt(3.0 * low))
                   - math.exp(-low)) < 1e-3

    #*********************#
    #   the water parts   #
    #*********************#
    @pytest.mark.render
    def test_each_water_part_fades_with_its_tissues_adc(self):
        # the water's parts, one per tissue, each faded by exp(-b ADC) of its own tissue:
        # with the relaxation pinned equal across the tissues the parts are one line apart
        # from their shares, so the peak falls by the share-weighted mean of the fadings;
        # a CSF ADC alone fades the CSF's share by exp(-b 3.0) and nothing else
        brain = Brain.load("icbm152")
        pair = Sequence(Pulse(90.0), CoherenceFilter(-1, K / 3.0), Delay(DELTA),
                        CoherenceFilter(-1, -K / 3.0), Delay(0.005))
        b = EXPECTED / 9.0
        conc = {name: 0.0 for name in VirtualScan.default_params().conc}
        quiet = Params(noise=dict(sigma=0.0), spurious=dict(amplitude=0.0),
                       acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0,
                                        delay_s=0.0, eddy_transient_rad=0.0),
                       conc=conc, diffusion=dict(mm=0.0075), lineshape=dict(contrast=1.0, csf=1.0),
                       water=dict(t1_s=PerTissue(1.0, 1.0, 1.0), t2_s=PerTissue(0.08, 0.08, 0.08)))
        kw = dict(position_mm=(0.0, -20.0, 20.0), size_mm=20.0)
        pieces = (Scanner.preset("generic_3t"), pair)
        sources = dict(water=Unsuppressed(), lipids=NoLipids(), mm=NoMM())

        def peak(water_adc):
            params = quiet | Params(diffusion=dict(water=water_adc))
            voxel = VirtualScan(brain, *pieces, params=params, **sources).voxel(**kw)
            _, spectrum = voxel.spectrum(seed=7, npoints=2048)
            return np.abs(np.asarray(spectrum)).max(), voxel

        still, voxel = peak(PerTissue(0.0, 0.0, 0.0))
        f, content = voxel.fractions, brain.water_content
        share = {t: getattr(f, t) * content[t] for t in ("gm", "wm", "csf")}
        assert share["csf"] > 0.1 * sum(share.values())
        csf_only, _ = peak(PerTissue(0.0, 0.0, 3.0))
        law = (share["gm"] + share["wm"] + share["csf"] * math.exp(-b * 3.0)) / sum(share.values())
        assert abs(csf_only / still - law) < 1e-3 * law
        # the tissues' water takes the kurtosis term too (Latt et al.'s pooled 0.795 and 1.05),
        # the free CSF none
        drawn, voxel = peak(VirtualScan.default_params().diffusion.water)
        truth = voxel.sample(seed=7).diffusion
        adc, k = truth.water, truth.water_kurtosis
        assert (k.gm, k.wm, k.csf) == pytest.approx((0.795, 1.05, 0.0))
        law = sum(share[t] * math.exp(-b * getattr(adc, t) + (b * getattr(adc, t)) ** 2
                                      * getattr(k, t) / 6.0) for t in share) / sum(share.values())
        assert abs(drawn / still - law) < 1e-3 * law
        # past its turn at b ADC = 3 / K the expansion is held: white matter keeps exp(-1.5 / K)
        fade = voxel._diffusion_factor(voxel.sample(seed=7))
        held = VirtualScan(brain, Scanner.preset("generic_3t"), Sequence(
            Pulse(90.0), CoherenceFilter(-1, 3.0 * K), Delay(DELTA), CoherenceFilter(-1, -3.0 * K),
            Delay(0.005)), **sources).voxel(**kw)._diffusion_factor(voxel.sample(seed=7))
        assert fade(0.75, kurtosis=0.0) == pytest.approx(math.exp(-b * 0.75))
        assert held(0.75, kurtosis=1.05) == pytest.approx(math.exp(-1.5 / 1.05))

    #*************************#
    #   per metabolite adcs   #
    #*************************#
    def test_the_major_metabolites_carry_their_measured_adc_ratios(self):
        # NAA's is Lundell et al. 2021's stick diffusivity in parietal white matter over three,
        # in every tissue; Deelchand et al. 2018's tNAA 0.13, tCr 0.13, tCho 0.12, Glu 0.15, mIns
        # 0.11 scale the others to it; a metabolite without a row sits at the five's mean, 0.128
        adc = VirtualScan.default_params().sample(0).diffusion.adc
        assert adc["NAA"].wm == pytest.approx(0.58 / 3.0) and adc["NAA"].gm == adc["NAA"].wm
        assert adc["GABA"].wm == pytest.approx(0.58 / 3.0 * 0.128 / 0.13)
        assert abs(adc["Glu"].gm / adc["Ins"].gm - 0.15 / 0.11) < 1e-9
        assert adc["NAA"].wm == adc["NAAG"].wm == adc["PCr"].wm
        assert adc["GPC"].wm == pytest.approx(0.58 / 3.0 * 0.12 / 0.13)
