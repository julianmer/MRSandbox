####################################################################################################
#                                        test_relaxation.py                                        #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 03/09/26                                                                                #
#                                                                                                  #
# Purpose: Relaxation gate: in-sequence relaxation follows the analytic laws. Echo attenuation is  #
#          exactly exp(-TE/T2), a shaped pulse relaxes over its duration, suppression-train        #
#          recovery is exactly 1 - exp(-delay/T1), systems without relaxation stay purely          #
#          coherent, and the scan path carries the TE dependence.                                  #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import copy
import math

import numpy as np
import pytest
from keras import ops

from mrsandbox import (Brain, CoherenceFilter, Delay, Engine, Params, Press, Pulse, PulseAcquire,
                       Scanner, Sequence, ShapedPulse, SpinSystem, SuppressionTrain, VirtualScan)
from mrsandbox.phantom.water import WaterSource


#*************#
#   helpers   #
#*************#
@pytest.fixture(scope="module")
def engine():
    return Engine(3.0)


def total_amplitude(engine, sequence, system, b1_scale=1.0):
    _, amps = engine.lines(sequence, system, b1_scale=b1_scale)
    return float(np.abs(ops.convert_to_numpy(amps)).sum())


def unrecovered(event):
    """A shaped pulse with its recovery left out; any other event as it is."""
    if isinstance(event, ShapedPulse):
        event = copy.copy(event)
        event.recover = False
    return event


#**************************************************************************************************#
#                                  Class TestInSequenceRelaxation                                  #
#**************************************************************************************************#
class TestInSequenceRelaxation:

    #**********************#
    #   echo attenuation   #
    #**********************#
    def test_echo_attenuation_is_exp_minus_te_over_t2(self, engine):
        (scyllo,) = SpinSystem.from_database("sIns")
        relaxed = scyllo.with_relaxation(t1_s=1.3, t2_s=0.1)
        reference = total_amplitude(engine, PulseAcquire(), relaxed)
        for te in (0.03, 0.06, 0.144):
            ratio = total_amplitude(engine, Press(te / 2, te / 2), relaxed) / reference
            assert abs(ratio - math.exp(-te / 0.1)) < 1e-3

    #*******************#
    #   shaped pulses   #
    #*******************#
    def test_a_shaped_pulse_relaxes_over_its_duration(self, engine):
        # an echo whose 180 is a 15 ms Gaussian decays through the pulse too, not over its
        # delays alone: by exp(-TE/T2) between the pulse centres were the magnetization
        # transverse throughout, a little less since the turn passes through the
        # longitudinal axis, where it recovers with T1 instead (the Bloch picture, which
        # the per-step reference reproduces to a part in a thousand)
        (scyllo,) = SpinSystem.from_database("sIns")
        relaxed = scyllo.with_relaxation(t1_s=1.3, t2_s=0.1)
        reference = total_amplitude(engine, PulseAcquire(), relaxed)
        length, te = 0.015, 0.068
        gaussian = ShapedPulse.gaussian(180.0, length, offset_ppm=3.34, truncation=0.0571)
        echo = Sequence(Pulse(90.0), CoherenceFilter(+1), Delay(te / 2.0 - length / 2.0), gaussian,
                        CoherenceFilter(-1), Delay(te / 2.0 - length / 2.0))
        ratio = total_amplitude(engine, echo, relaxed) / reference
        assert math.exp(-te / 0.1) < ratio < math.exp(-(te - length / 2.0) / 0.1)
        assert abs(ratio - math.exp(-te / 0.1)) < 0.03 * math.exp(-te / 0.1)

    #*****************#
    #   t1 recovery   #
    #*****************#
    def test_suppression_recovery_is_one_minus_exp(self, engine):
        water = WaterSource.system(gamma_mhz_t=42.5774785).with_relaxation(t1_s=1.0, t2_s=0.05)
        full = total_amplitude(engine, PulseAcquire(), water)
        for delay in (0.1, 0.3, 1.0):
            train = SuppressionTrain([90.0], delays_s=[delay]) + PulseAcquire()
            recovered = total_amplitude(engine, train, water) / full
            assert abs(recovered - (1.0 - math.exp(-delay / 1.0))) < 1e-3

    #**********************#
    #   coherent default   #
    #**********************#
    def test_without_relaxation_delays_stay_coherent(self, engine):
        (scyllo,) = SpinSystem.from_database("sIns")
        reference = total_amplitude(engine, PulseAcquire(), scyllo)
        echoed = total_amplitude(engine, Press(0.072, 0.072), scyllo)
        assert abs(echoed - reference) < 1e-4 * reference

    #********************#
    #   t1-only delays   #
    #********************#
    def test_t1_only_recovers_and_keeps_the_coherences(self, engine):
        # a missing partner means an infinite time, never no relaxation at all: a
        # T1-only system still recovers longitudinally while its echo does not decay
        water = WaterSource.system(gamma_mhz_t=42.5774785).with_relaxation(t1_s=1.0)
        full = total_amplitude(engine, PulseAcquire(), water)
        train = SuppressionTrain([90.0], delays_s=[0.3]) + PulseAcquire()
        recovered = total_amplitude(engine, train, water) / full
        assert abs(recovered - (1.0 - math.exp(-0.3 / 1.0))) < 1e-3
        echoed = total_amplitude(engine, Press(0.072, 0.072), water) / full
        assert abs(echoed - 1.0) < 1e-3

    #*********************#
    #   scan carries it   #
    #*********************#
    @pytest.mark.render  # a full-scan render, skipped on the tensorflow CI leg
    def test_scan_amplitudes_carry_the_te_dependence(self):
        brain = Brain.load("icbm152")
        # quiet receiver: the real-part peak reads an absorption line only without the
        # drawn shift, phase, eddy, and spurious content (each gated by its own test)
        from mrsandbox import NoDownfield, NoMM, NoWater

        # NAA alone: every neighbour (NAAG at 2.04, the glutamate multiplets, the
        # macromolecule at 2.04, the water tail) decays on its own T2 and would drift
        # the 2.008 ppm bin, so the gate on the NAA law reads NAA by itself
        alone = {name: 0.0 for name in VirtualScan.default_params().conc if name != "NAA"}
        quiet = Params(acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0,
                                        delay_s=0.0, eddy_transient_rad=0.0),
                       spurious=dict(amplitude=0.0), conc=alone)
        heights, truth = [], None
        for te in (0.03, 0.06):
            scan = VirtualScan(brain, Scanner.preset("generic_3t"), Press(te / 2, te / 2),
                               params=quiet, water=NoWater(), mm=NoMM(), downfield=NoDownfield())
            voxel = scan.voxel(position_mm=(10, -20, 5), size_mm=20)
            truth = voxel.sample(seed=7)  # same seed, same draw for both scans
            ppm, spec = voxel.spectrum(seed=7, npoints=8192)
            ppm, spec = np.asarray(ops.convert_to_numpy(ppm)), ops.convert_to_numpy(spec)
            heights.append(float(spec.real[np.argmin(np.abs(ppm - 2.008))]))
        # the drawn Gudmundson-pooled NAA T2s, the tissues' mean the voxel replays under
        expected = math.exp(-0.03 / voxel.t2(truth, "NAA"))
        assert abs(heights[1] / heights[0] - expected) < 1e-2


#**************************************************************************************************#
#                                       Class TestRepetition                                       #
#**************************************************************************************************#
#                                                                                                  #
# A sequence with a TR reaches the spoiled steady state: the T1 saturation of the excitation and   #
# the inversion of the recovered magnetization by refocusing pulses follow the analytic laws.      #
#                                                                                                  #
#**************************************************************************************************#
class TestRepetition:

    #*************#
    #   helpers   #
    #*************#
    @staticmethod
    def system(t1_s=1.3):
        return SpinSystem.from_database("sIns")[0].with_relaxation(t1_s=t1_s, t2_s=100.0)

    #*******************#
    #   pulse acquire   #
    #*******************#
    def test_pulse_acquire_saturates_by_one_minus_exp(self, engine):
        from mrsandbox import Sequence

        relaxed = total_amplitude(engine, PulseAcquire(), self.system())
        for tr in (0.5, 1.0, 2.0, 5.0):
            ratio = total_amplitude(engine, PulseAcquire(tr_s=tr), self.system()) / relaxed
            assert abs(ratio - (1.0 - math.exp(-tr / 1.3))) < 1e-5
        with pytest.raises(ValueError):
            Sequence(Delay(0.5), tr_s=0.2)

    #***************#
    #   spin echo   #
    #***************#
    def test_spin_echo_inverts_the_recovered_magnetization(self, engine):
        # 90 - tau - 180 - tau: what recovers during the first tau is inverted by the
        # 180, so the steady state is 1 - 2 exp(-(TR - tau) / T1) + exp(-TR / T1) with
        # physical crushers; a coherence filter on the detected order drops the
        # recovered longitudinal part, the stated O(tau / T1) idealization, and the
        # steady state becomes 1 - exp(-(TR - tau) / T1)
        from mrsandbox import CoherenceFilter, Gradient, Pulse, Sequence

        tau, t1 = 0.030, 1.3

        def crushed(tr):
            return Sequence(Pulse(90.0), Gradient(30.0), Delay(tau), Pulse(180.0, phase_deg=90.0),
                            Gradient(30.0), Delay(tau), tr_s=tr)

        def filtered(tr):
            return Sequence(Pulse(90.0), CoherenceFilter(+1), Delay(tau),
                            Pulse(180.0, phase_deg=90.0), CoherenceFilter(-1), Delay(tau),
                            tr_s=tr)

        for tr in (0.5, 2.0):
            exact = 1.0 - 2.0 * math.exp(-(tr - tau) / t1) + math.exp(-tr / t1)
            ratio = (total_amplitude(engine, crushed(tr), self.system(t1))
                     / total_amplitude(engine, crushed(None), self.system(t1)))
            assert abs(ratio - exact) < 1e-3
            ratio = (total_amplitude(engine, filtered(tr), self.system(t1))
                     / total_amplitude(engine, filtered(None), self.system(t1)))
            assert abs(ratio - (1.0 - math.exp(-(tr - tau) / t1))) < 1e-5

    #*********************#
    #   recovered water   #
    #*********************#
    def test_nulled_water_stays_nulled_through_imperfect_pulses(self, engine):
        # a train that nulls the water exactly, then the design with every pulse 2 percent
        # over nominal: what recovers during the delays, or inside a played pulse, is tipped by
        # the imperfect 180s, or by STEAM's third pulse, where a crusher dephases it; the
        # filters on both sides of each pulse drop it, the pulses between crushers and STEAM's
        # mixing time leave their recovery out
        from mrsandbox.sequences import (Chess, LocalizedPress, LocalizedSteam, MegaPress,
                                         SemiLaser, Steam)

        water = WaterSource.system(42.5774785).with_relaxation(t1_s=1.3, t2_s=0.08)
        train = Chess(flip_deg=90.0 / 1.02)
        f0_mhz = 3.0 * 42.5774785
        for design in (Press(0.011, 0.023, tr_s=2.0), Steam(0.034, 0.010, tr_s=2.0),
                       MegaPress(tr_s=2.0), SemiLaser(0.034, tr_s=2.0),
                       LocalizedPress(0.014, 0.020, f0_mhz, tr_s=2.0),
                       LocalizedSteam(0.034, 0.010, f0_mhz, tr_s=2.0)):
            full = total_amplitude(engine, design, water, 1.02)
            left = total_amplitude(engine, train + design, water, 1.02)
            if any(isinstance(event, ShapedPulse) and event.gradient_hz_per_mm
                   for event in design.events):
                # a played excitation's own recovery, tipped by its remainder, is residual
                # water a scanner has too; with it left out as well, nothing is left
                assert 1e-4 * full < left < 3e-3 * full, (type(design).__name__, left / full)
                quiet = copy.copy(design)
                quiet.events = tuple(unrecovered(event) for event in design.events)
                left = total_amplitude(engine, train + quiet, water, 1.02)
            assert left < 1e-5 * full, (type(design).__name__, left / full)

    #*****************#
    #   convergence   #
    #*****************#
    def test_cycles_converge_for_an_imperfect_excitation(self, engine):
        # with b1 off nominal some longitudinal magnetization survives the 90 and the
        # first cycle is off by its cos(flip) exp(-TR / T1) fraction; more cycles close it
        from mrsandbox import CoherenceFilter, Pulse, Sequence

        def amplitude(cycles):
            sequence = Sequence(Pulse(90.0), CoherenceFilter(-1), tr_s=0.5, cycles=cycles)
            _, amps = engine.lines(sequence, self.system(), b1_scale=0.7)
            return float(np.abs(ops.convert_to_numpy(amps)).sum())

        one, four, eight = amplitude(1), amplitude(4), amplitude(8)
        assert abs(one - eight) / eight < 0.2
        assert abs(four - eight) / eight < 1e-3

    #******************#
    #   graph inputs   #
    #******************#
    def test_tr_is_a_timing_of_the_design(self):
        # two repetition times of one design share the graph; None is another design
        assert (Press(0.011, 0.019, tr_s=1.0).structure()
                == Press(0.011, 0.019, tr_s=2.0).structure())
        assert Press(0.011, 0.019, tr_s=1.0).structure() != Press(0.011, 0.019).structure()
        assert Press(0.011, 0.019, tr_s=2.0).timings()[-1] == (2.0,)
        assert Press(0.011, 0.019).timings()[-1] == ()
        assert abs(Press(0.011, 0.019).duration_s - 0.030) < 1e-12

    #***********#
    #   prior   #
    #***********#
    def test_a_design_after_another_reads_out_of_the_others_steady_state(self, engine):
        # TE 30 at TR 1 s after TE 144 at TR 2 s is the prior's pass, its spoiling and its TR's
        # recovery, then the design, eager and through the compiled graph; the first transient
        # at the shorter TR recovered over the longer one
        system = SpinSystem.from_database("NAA")[0].with_relaxation(t1_s=1.3, t2_s=0.15)
        prior, design = Press(0.072, 0.072, tr_s=2.0), Press(0.015, 0.015, tr_s=1.0)
        after = design.after(prior)
        by_hand = Sequence(*prior.events, CoherenceFilter(0), Delay(2.0 - prior.duration_s),
                           *design.events)
        reference = np.asarray(ops.convert_to_numpy(engine.lines(by_hand, system)[1]))
        eager = np.asarray(ops.convert_to_numpy(engine.lines(after, system)[1]))
        args = tuple(ops.convert_to_tensor(np.float32(v)) for v in (1.3, 0.15, 1.0, 0.0))
        compiled = np.asarray(ops.convert_to_numpy(engine.compiled(after, system)(*args)[1]))
        np.testing.assert_allclose(eager, reference, atol=1e-6 * np.abs(reference).max())
        np.testing.assert_allclose(compiled, reference, atol=1e-5 * np.abs(reference).max())
        assert np.abs(eager).sum() > 1.3 * total_amplitude(engine, design, system)
        # the prior is part of the graph's key, its TR a timing
        assert after.structure() != design.structure()
        assert after.structure() == design.after(Press(0.072, 0.072, tr_s=3.0)).structure()

    def test_a_prior_plays_the_events_it_shares_with_the_design_as_the_designs(self):
        # an equal event of the prior is the design's own object, so its propagator is built
        # once; which events are shared is part of the graph's key
        design = Press(0.015, 0.015, tr_s=1.0)
        same, longer = Press(0.015, 0.015, tr_s=2.0), Press(0.072, 0.072, tr_s=2.0)
        own = {id(event) for event in design.events}
        assert all(id(event) in own for event in design.after(same).prior.events)
        assert not all(id(event) in own for event in design.after(longer).prior.events)
        assert design.after(same).structure() != design.after(longer).structure()

    #*************#
    #   spoiler   #
    #*************#
    def test_a_played_spoiler_leaves_what_the_ideal_one_cannot(self, engine):
        # a 30 degree FLASH-like repetition (pulse, 2 ms to the readout, TR 50 ms) on a singlet:
        # a spoiler of zero moment is no spoiling (the pass, the recovery, the pass by hand);
        # with T2 far below TR any spoiler leaves what the ideal filter leaves; with a long T2
        # the played spoiler shapes the steady state; a projected design refuses one
        from mrsandbox import Gradient, Projection

        def design(spoiler=None, tr_s=0.05):
            return Sequence(Pulse(30.0), Delay(0.002), tr_s=tr_s, spoiler=spoiler)

        def lines(sequence, t2_s):
            system = SpinSystem.from_database("sIns")[0].with_relaxation(t1_s=1.0, t2_s=t2_s)
            return np.asarray(ops.convert_to_numpy(engine.lines(sequence, system)[1])).sum()

        still = (Gradient(0.0, 20.0, axis="x"),)
        by_hand = Sequence(Pulse(30.0), Delay(0.002), Delay(0.048), Pulse(30.0), Delay(0.002))
        reference = lines(by_hand, 0.5)
        assert abs(lines(design(still), 0.5) - reference) < 1e-6 * abs(reference)
        strong = (Gradient(8.0 / 20.0, 20.0, axis="x"),)
        ideal_short, played_short = lines(design(), 0.002), lines(design(strong), 0.002)
        assert abs(played_short - ideal_short) < 1e-4 * abs(ideal_short)
        ideal, played, open_ = (lines(design(s), 0.5) for s in (None, strong, still))
        assert abs(played - open_) > 1e-2 * abs(ideal)
        with pytest.raises(ValueError, match="Projection"):
            Sequence(Pulse(90.0), Projection(1.0), Delay(0.002), tr_s=0.05, spoiler=strong)
        # the spoiler is part of the design's key and its timings rebuild it
        assert design(strong).structure() != design().structure()
        rebuilt = design(strong).bound(design(strong).timings())
        assert rebuilt.spoiler[0].moment_per_mm == 8.0 / 20.0 and rebuilt.tr_s == 0.05

    def test_a_localized_design_played_whole_equals_its_projections_and_takes_a_spoiler(self):
        # a separable localization played as one three-dimensional ensemble gives what its
        # projections factorize; played whole it takes a spoiler between repetitions, which
        # its projected form refuses
        from mrsandbox import Gradient
        from mrsandbox.sequences.library import LocalizedPress

        small = Engine(3.0, isochromats=8)
        system = SpinSystem.from_database("sIns")[0].with_relaxation(t1_s=1.0, t2_s=0.5)
        press = LocalizedPress(te1_s=0.015, te2_s=0.015, f0_mhz=3.0 * 42.5774785, tr_s=0.5)
        detected = lambda design: np.asarray(ops.convert_to_numpy(
            small.lines(design, system)[1])).astype(np.complex128).sum()
        projected, whole = detected(press), detected(press.as_whole())
        assert abs(whole - projected) < 2e-3 * abs(projected)
        assert press.as_whole().structure() != press.structure()
        spoiler = (Gradient(2.0 / 60.0, 60.0, axis="z"),)
        with pytest.raises(ValueError, match="as_whole"):
            Sequence(*press.events, tr_s=0.5, spoiler=spoiler)
        assert np.isfinite(detected(press.as_whole(spoiler=spoiler)))
