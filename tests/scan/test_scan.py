####################################################################################################
#                                           test_scan.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 03/09/26                                                                                #
#                                                                                                  #
# Purpose: Scan gate: the north-star script works end to end. Defaults derive from the database    #
#          (including the Cho interval built from GPC plus PCho), acquisitions are seeded and      #
#          deterministic, the NIfTI-MRS header carries the full provenance, and knocking a         #
#          metabolite out of the params removes its peak.                                          #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import numpy as np
import pytest
from keras import ops

from mrsandbox import (Brain, Engine, Fixed, Normal, Params, PerTissue, Press, Scanner,
                       Uniform, VirtualScan, scanner_view)
from mrsandbox.scan.voxel import CARRIER_PPM

# full-scan integration renders: the tensorflow CI leg skips these (-m 'not render')
pytestmark = pytest.mark.render


#*****************#
#   shared scan   #
#*****************#
def typed_truth(voxel, seed):
    """The recorded truth of an acquisition as the header carries it (a JSON round trip)."""
    import json

    return json.loads(json.dumps(voxel.acquire(seed=seed, npoints=256)
                                 .hdr_ext["SimulationGroundTruth"]["params"]))


@pytest.fixture(scope="module")
def scan():
    return VirtualScan(Brain.load("icbm152"), Scanner.preset("generic_3t"),
                       Press(te1_s=0.011, te2_s=0.019))


#**************************************************************************************************#
#                                       Class TestVirtualScan                                      #
#**************************************************************************************************#
class TestVirtualScan:

    #**************#
    #   defaults   #
    #**************#
    def test_default_params_derive_from_the_database(self, scan):
        # every metabolite with a spin system has a leaf, those outside a healthy brain's spectrum
        # (free choline, valine, ATP held) at 0 mM
        assert len(scan.params.conc) == 44
        assert sum(1 for name in scan.params.conc if scan.params.conc[name] != Fixed(0.0)) == 21
        assert scan.params.conc.NAA == Uniform(7.5, 12.0)
        assert scan.params.conc.Glu == Uniform(6.0, 12.5)
        assert scan.params.conc.Cho == scan.params.conc.Val == scan.params.conc.ATP == Fixed(0.0)
        assert isinstance(scan.params.t2.NAA, PerTissue)  # pooled from Gudmundson per tissue
        assert 0.2 < scan.params.t2.NAA.gm.mean < scan.params.t2.NAA.wm.mean < 0.35
        assert scan.params.t2.Ser == Fixed(0.160)  # no rows: the stated fallback
        assert isinstance(scan.params.t1.NAA, Normal)  # pooled from the typed literature
        assert 1.3 < scan.params.t1.NAA.mean < 1.5
        assert scan.params.t1.Ser == Fixed(1.300)  # no rows: the stated fallback
        assert scan.params.b1_scale == Normal(1.0, 0.03)  # transmit scatter, stated

    #*****************#
    #   determinism   #
    #*****************#
    def test_acquisitions_are_seeded(self, scan):
        voxel = scan.voxel(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)
        _, fid_a = voxel.fid(seed=7)
        _, fid_b = voxel.fid(seed=7)
        _, fid_c = voxel.fid(seed=8)
        np.testing.assert_array_equal(ops.convert_to_numpy(fid_a), ops.convert_to_numpy(fid_b))
        assert np.abs(ops.convert_to_numpy(fid_a) - ops.convert_to_numpy(fid_c)).max() > 0.0

    #*****************#
    #   isochromats   #
    #*****************#
    def test_isochromats_reach_the_engine(self, scan):
        assert scan.engine.isochromats == 32  # the stated default
        eight = VirtualScan(scan.brain, scan.scanner, scan.sequence, isochromats=8)
        assert eight.engine.isochromats == 8

    #***********#
    #   spins   #
    #***********#
    def test_each_metabolite_plays_the_spin_table_chosen_for_it(self, scan):
        # one table for all, or one per metabolite with the rest on the default
        from mrsandbox import SpinSystem

        mixed = VirtualScan(scan.brain, scan.scanner, scan.sequence,
                            spins={"GABA": "degraaf_2019"})
        assert mixed.systems("GABA") == SpinSystem.from_database("GABA", source="degraaf_2019")
        assert mixed.systems("Glu") == SpinSystem.from_database("Glu")
        whole = VirtualScan(scan.brain, scan.scanner, scan.sequence, spins="degraaf_2019")
        assert whole.systems("Glu") == SpinSystem.from_database("Glu", source="degraaf_2019")
        assert scan.systems("GABA") == SpinSystem.from_database("GABA")

    #*****************#
    #   temperature   #
    #*****************#
    def test_the_temperature_spread_draws_the_measured_spread_between_people(self, scan):
        # off by default (the scan's temperature, fixed); on, the draws spread about it with the
        # healthy adults' 0.4 C of MRS thermometry
        temperatures = lambda s: np.array([float(s.params.sample(k).water.temperature_c)
                                           for k in range(400)])
        assert np.all(temperatures(scan) == 37.0)
        spread = VirtualScan(scan.brain, scan.scanner, scan.sequence, temperature_spread=True)
        drawn = temperatures(spread)
        assert abs(drawn.mean() - 37.0) < 0.08 and 0.33 < drawn.std() < 0.47

    #***********************#
    #   serializable seed   #
    #***********************#
    def test_acquire_records_a_regenerating_seed(self, scan):
        # seed None must still yield a file that regenerates itself: a fresh seed is
        # drawn and recorded; a Generator cannot be recorded and is refused
        voxel = scan.voxel(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)
        data = voxel.acquire(seed=None, npoints=256)
        recorded = data.hdr_ext["SimulationGroundTruth"]["seed"]
        assert isinstance(recorded, int)
        again = voxel.acquire(seed=recorded, npoints=256)
        np.testing.assert_array_equal(np.asarray(data[:]), np.asarray(again[:]))
        with pytest.raises(TypeError):
            voxel.acquire(seed=np.random.default_rng(3), npoints=256)
        # one integer is one subject everywhere: the sampled truth, the quick-look
        # FID, and the acquisition of a seed agree, and the noise is the seed's own
        assert voxel.sample(seed=11).to_dict() == typed_truth(voxel, 11)
        _, fid = voxel.fid(seed=11, npoints=256)
        # the file holds that FID in the standard's frame, the receiver's centre at 4.65 ppm
        turn = np.exp(-2j * np.pi * 4.65 * voxel._f0_mhz() * np.arange(256) / 4000.0)
        np.testing.assert_allclose(np.asarray(voxel.acquire(seed=11, npoints=256)[:])[0, 0, 0],
                                   fid * turn, atol=1e-5 * np.abs(fid).max())
        # a numpy integer (a loop drawing seeds from its own generator) records as a
        # plain int and means the same acquisition
        typed = voxel.acquire(seed=np.int64(11), npoints=256)
        assert type(typed.hdr_ext["SimulationGroundTruth"]["seed"]) is int
        assert typed.hdr_ext["SimulationGroundTruth"]["params"] == typed_truth(voxel, 11)
        np.testing.assert_array_equal(np.asarray(typed[:]),
                                      np.asarray(voxel.acquire(seed=11, npoints=256)[:]))

    #****************#
    #   provenance   #
    #****************#
    def test_acquire_returns_nifti_mrs_with_provenance(self, scan):
        voxel = scan.voxel(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)
        data = voxel.acquire(seed=7, npoints=1024, dwell_s=1.0 / 4000.0)
        assert data.shape == (1, 1, 1, 1024, 1) and data.dim_tags[0] == "DIM_COIL"
        assert abs(data.dwelltime - 1.0 / 4000.0) < 1e-12
        truth = data.hdr_ext["SimulationGroundTruth"]
        assert truth["seed"] == 7
        assert len(truth["params"]["conc"]) == 44
        assert {"NAA", "Glu", "Ins", "GABA", "Lac"} <= set(truth["params"]["conc"])
        assert 0.0 <= truth["tissue_fractions"]["gm"] <= 1.0
        assert data.hdr_ext["SimulationSequence"]["name"] == "Press"
        assert data.hdr_ext["SimulationSequence"]["te1_s"] == 0.011
        assert data.hdr_ext["SimulationPhantom"]["brain"] == "icbm152"
        # the scanner's own fields: the echo time, the design's name; a generic scanner has no
        # maker, and a design played once from equilibrium no repetition time
        assert data.hdr_ext["EchoTime"] == pytest.approx(0.030)
        assert data.hdr_ext["SequenceName"] == "Press"
        assert not {"RepetitionTime", "Manufacturer"} & set(data.hdr_ext.to_dict())
        # what a scanner hands over, and the truth apart
        view, truth = scanner_view(data)
        assert set(truth) == {"SimulationGroundTruth", "SimulationSequence", "SimulationPhantom"}
        assert not [key for key in view.hdr_ext.to_dict() if key.startswith("Simulation")]
        assert np.array_equal(view[:], data[:]) and view.hdr_ext["EchoTime"] == 0.030
        assert truth["SimulationGroundTruth"]["seed"] == 7  # the original keeps it
        assert data.hdr_ext["SimulationGroundTruth"]["seed"] == 7

    #********************#
    #   gm wm contrast   #
    #********************#
    def test_concentrations_split_by_the_pooled_contrast(self, scan):
        from mrsandbox import Brain, Empirical

        shape = (8, 8, 8)
        affine = np.eye(4)
        affine[:3, 3] = -3.5
        zeros = np.zeros(shape, dtype=np.float32)
        # one T2 for both tissues, so the amplitudes carry the levels alone
        still = Params(t2={name: 0.2 for name in VirtualScan.default_params().conc})

        def amplitudes(gm, wm):
            brain = Brain.from_maps(gm=gm, wm=wm, csf=zeros, affine=affine)
            source = VirtualScan(brain, scan.scanner, scan.sequence, params=still)
            voxel = source.voxel(position_mm=(0.0, 0.0, 0.0), size_mm=4.0)
            truth = voxel.sample(seed=7)
            parts = voxel.components(truth)
            return truth, {name: float(np.abs(ops.convert_to_numpy(parts[i][1])).sum())
                           for i, name in enumerate(truth.conc)}

        ones = np.ones(shape, dtype=np.float32)
        truth, in_gm = amplitudes(ones, zeros)
        _, in_wm = amplitudes(zeros, ones)
        _, mixed = amplitudes(ones * 0.5, ones * 0.5)
        # NAA's contrast a population of the 3 T studies' ratios, the draw inside their range,
        # and pure tissues realize exactly the drawn ratio
        ratios = scan.params.contrast.NAA.values
        assert isinstance(scan.params.contrast.NAA, Empirical) and len(ratios) == 5
        assert min(ratios) <= truth.contrast.NAA <= max(ratios)
        assert abs(in_gm["NAA"] / in_wm["NAA"] - truth.contrast.NAA) < 1e-4
        assert abs(in_gm["NAAG"] / in_wm["NAAG"] - 1.40 / 2.60) < 1e-4  # the challenge's row
        assert abs(in_gm["Asp"] / in_wm["Asp"] - 3.70 / 2.07) < 1e-4  # no study measures it
        assert abs(in_gm["Ser"] / in_wm["Ser"] - 1.0) < 1e-4  # no study, no row: flat
        # an equal mix keeps exactly the drawn value, the mean of the pure tissues
        for name in ("NAA", "Ser", "GABA"):
            assert abs(mixed[name] - (in_gm[name] + in_wm[name]) / 2.0) < 1e-4 * mixed[name]

    #*************#
    #   regions   #
    #*************#
    def test_each_region_holds_its_published_level(self, scan):
        from mrsandbox import Brain
        from mrsandbox.phantom.regions import REGIONS

        shape, affine = (8, 8, 8), np.eye(4)
        affine[:3, 3] = -3.5
        ones, zeros = np.ones(shape, np.float32), np.zeros(shape, np.float32)
        labels = np.full(shape, REGIONS.index("frontal"), np.uint8)
        labels[4:] = REGIONS.index("thalamus")

        def voxels(regions):
            brain = Brain(gm=ones, wm=zeros, csf=zeros, affine=affine, regions=regions)
            # the borders hard and the texture still: these are the levels' own gates
            source = VirtualScan(brain, scan.scanner, scan.sequence,
                                 params=Params(texture=dict(sd=0.0)))
            voxels = [source.voxel(position_mm=(x, 0.0, 0.0), size_mm=2.0) for x in (-2.0, 2.0)]
            for voxel in voxels:
                voxel._parts = brain.parts(voxel.position_mm, voxel.size_mm, soft_mm=0.0)
            return voxels

        frontal, thalamus = voxels(labels)
        truth = frontal.sample(seed=7)
        r = truth.contrast.NAA
        # a nucleus holds one level over the drawn value: Hangel et al.'s thalamic total creatine
        # over the mean of their cortex and white matter
        assert thalamus.share(truth, "Cr") == pytest.approx(8.81 / ((7.07 + 7.24) / 2.0))
        # a lobe its tissue's level: Wright et al.'s frontal grey NAA over their lobes' mean, the
        # newest source where Hangel et al. and Pouwels and Frahm give the lobe too
        assert frontal.share(truth, "NAA") == pytest.approx(
            2.0 * r / (1.0 + r) * 9.39 / ((9.39 + 10.23 + 10.4) / 3.0))
        # the amplitudes follow the shares; a metabolite no study gives keeps its tissue's level
        parts = [voxel.components(truth) for voxel in (frontal, thalamus)]
        index = list(truth.conc).index("Cr")
        cr = [float(np.abs(ops.convert_to_numpy(p[index][1])).sum()) for p in parts]
        assert cr[1] / cr[0] == pytest.approx(thalamus.share(truth, "Cr")
                                              / frontal.share(truth, "Cr"), rel=1e-4)
        assert thalamus.share(truth, "Ser") == frontal.share(truth, "Ser")
        # a brain without regions follows its tissue alone
        plain, _ = voxels(None)
        assert plain.share(truth, "NAA") == pytest.approx(2.0 * r / (1.0 + r))

    #*************#
    #   texture   #
    #*************#
    def test_the_levels_carry_a_smooth_texture_within_a_region(self, scan):
        from mrsandbox import Brain
        from mrsandbox.phantom.regions import REGIONS

        # one region throughout: the levels still vary from place to place by the drawn spread,
        # smoothly (neighbours alike, far places not), the same field for the same truth, every
        # metabolite its own; a zero spread is the tissue formula exactly
        shape, affine = (40, 40, 40), np.eye(4)
        affine[:3, 3] = -19.5
        ones, zeros = np.ones(shape, np.float32), np.zeros(shape, np.float32)
        brain = Brain(gm=ones, wm=zeros, csf=zeros, affine=affine,
                      regions=np.full(shape, REGIONS.index("frontal"), np.uint8))
        source = VirtualScan(brain, scan.scanner, scan.sequence,
                             params=Params(texture=dict(sd=0.1, scale_mm=20.0, seed=5.0)))
        at = lambda x: source.voxel(position_mm=(x, 0.0, 0.0), size_mm=2.0)
        truth = at(0.0).sample(seed=3)
        frontal = float(truth.regions.NAA.frontal.gm) * 2.0 * truth.contrast.NAA / (
            1.0 + truth.contrast.NAA)
        grains = [at(x).share(truth, "NAA") / frontal for x in (-15.0, -14.0, 0.0, 15.0)]
        assert grains[0] == pytest.approx(grains[1], abs=0.02)
        assert abs(grains[0] - grains[3]) > 0.02 and abs(grains[2] - 1.0) < 0.4
        assert at(-15.0).share(truth, "NAA") == at(-15.0).share(truth, "NAA")
        assert at(0.0).texture(truth)["NAA"] != at(0.0).texture(truth)["Cr"]
        still = VirtualScan(brain, scan.scanner, scan.sequence,
                            params=Params(texture=dict(sd=0.0)))
        quiet = still.voxel(position_mm=(0.0, 0.0, 0.0), size_mm=2.0)
        assert quiet.texture(quiet.sample(seed=3)) == {}

    #*******************************#
    #   physics through the stack   #
    #*******************************#
    def test_a_metabolite_added_without_its_leaves_is_refused(self):
        with pytest.raises(ValueError, match="Foo in conc but not in t1"):
            VirtualScan(Brain.load("icbm152"), Scanner.preset("generic_3t"),
                        Press(te1_s=0.011, te2_s=0.019), params=Params(conc=dict(Foo=1.0)))

    def test_knocking_out_naa_removes_its_peak(self, scan):
        # quiet the receiver-side imperfections: this gates composition, and a drawn
        # frequency shift, phase, or spurious echo would move or pollute the read bin
        quiet = Params(acquisition=dict(shift_hz=0.0, phase_deg=0.0),
                       spurious=dict(amplitude=0.0))
        clean = VirtualScan(scan.brain, scan.scanner, scan.sequence, params=quiet)
        knockout = VirtualScan(
            scan.brain, scan.scanner, scan.sequence, params=quiet | Params(conc=dict(NAA=0.0))
        )
        heights = []
        for source in (clean, knockout):
            voxel = source.voxel(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)
            ppm, spec = voxel.spectrum(seed=7, npoints=8192)
            ppm, spec = np.asarray(ppm), ops.convert_to_numpy(spec)
            heights.append(spec.real[np.argmin(np.abs(ppm - 2.008))])
        # NAA must dominate its own peak: its contribution (the difference) exceeds the
        # genuine neighbors that remain there (NAAG acetyl, Glu, Gln, GABA), as in vivo.
        assert heights[0] - heights[1] > max(heights[1], 0.0)


#**************************************************************************************************#
#                                Class TestAcquisitionImperfections                                #
#**************************************************************************************************#
#                                                                                                  #
# The drawn acquisition imperfections modulate the FID by exactly the analytic factor.             #
#                                                                                                  #
#**************************************************************************************************#
class TestAcquisitionImperfections:

    #**********************#
    #   exact modulation   #
    #**********************#
    def test_shift_and_phase_modulate_the_fid_exactly(self, scan):
        # the frequency error also runs the sequence off resonance; with exact 180s
        # the spin echo refocuses it and the readout is a pure modulation (an
        # imperfect 180 tips T1-recovered magnetization the echo never refocuses,
        # a physical offset-dependent residue the coherence filters let through)
        brain, pieces = scan.brain, (Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019))
        clean = Params(noise=dict(sigma=0.0), b1_scale=1.0,
                       acquisition=dict(shift_hz=0.0, phase_deg=0.0, delay_s=0.0,
                                        eddy_transient_rad=0.0))
        bent = Params(noise=dict(sigma=0.0), b1_scale=1.0,
                      acquisition=dict(shift_hz=5.0, phase_deg=90.0, delay_s=0.0,
                                       eddy_transient_rad=0.0))
        base = VirtualScan(brain, *pieces, params=clean).voxel(position_mm=(10, -20, 5), size_mm=20)
        warp = VirtualScan(brain, *pieces, params=bent).voxel(position_mm=(10, -20, 5), size_mm=20)
        _, fid0 = base.fid(seed=7, npoints=512)
        _, fid1 = warp.fid(seed=7, npoints=512)
        t = np.arange(512) / 4000.0
        expected = fid0 * np.exp(1j * (2.0 * np.pi * 5.0 * t + np.pi / 2.0))
        assert np.abs(fid1 - expected).max() < 1e-4 * np.abs(fid0).max()

    def test_a_per_tissue_t1_is_not_diluted_by_the_csf(self, scan):
        # the CSF holds no metabolites: a T1 typed per tissue resolves over grey and white alone
        from mrsandbox import PerTissue

        voxel = VirtualScan(scan.brain, Scanner.preset("generic_3t"), Press(0.011, 0.019),
                            params=Params(t1=dict(NAA=PerTissue(gm=1.4, wm=1.4)))).voxel(
            position_mm=(0, -20, 20), size_mm=30)
        assert voxel.fractions.csf > 0.05
        assert voxel.t1(voxel.sample(0), "NAA") == pytest.approx(1.4)

    def test_a_frequency_error_moves_the_pulses_as_it_moves_the_lines(self, scan):
        # an editing band whose edge lies 5 Hz under NAA's singlet: an error that shows the lines
        # 10 Hz lower brings NAA into the band, where the crusher pair dephases it, and one that
        # shows them 10 Hz higher leaves it out
        from mrsandbox import MegaPress, NoLipids, NoMM, NoWater

        scanner, place = Scanner.preset("generic_3t"), dict(position_mm=(10, -20, 5), size_mm=20)
        f0 = scan.voxel(**place)._f0_mhz()

        def naa(shift):
            params = Params(noise=dict(sigma=0.0), b1_scale=1.0, spurious=dict(amplitude=0.0),
                            oov=dict(fraction=0.0),
                            acquisition=dict(shift_hz=shift, phase_deg=0.0, delay_s=0.0,
                                             eddy_std_rad=0.0, eddy_transient_rad=0.0))
            voxel = VirtualScan(scan.brain, scanner, MegaPress(edit_ppm=2.008 - 35.0 / f0),
                                params=params, water=NoWater(), lipids=NoLipids(),
                                mm=NoMM()).voxel(**place)
            _, fid = voxel.fid(seed=7, npoints=2048)
            hz = np.fft.fftfreq(2048, 1.0 / 4000.0)
            return np.abs(np.fft.fft(fid))[np.abs(hz - (2.008 * f0 + shift)) < 4.0].max()

        assert naa(10.0) > 10.0 * naa(-10.0)

    #************************#
    #   compiled ensembles   #
    #************************#
    @pytest.mark.slow
    def test_a_shaped_ensemble_design_compiles_per_algebra_to_the_same_fid(self, scan):
        # shaped pulses on an isochromat ensemble compile one graph per operator algebra (a
        # graph holds its intermediates), its systems as one batch; the FID is the plain path's
        from mrsandbox import CoherenceFilter, Delay, Gradient, Projection, Sequence, ShapedPulse

        design = Sequence(
            ShapedPulse.sinc(90.0, 0.002, offset_ppm=3.0, steps=32, gradient_hz_per_mm=150.0,
                             gradient_axis="z", extent_mm=40.0),
            Gradient(-0.5 * 150.0 * 0.002, 40.0, axis="z"), CoherenceFilter(-1), Projection(2.0),
            Delay(0.004))
        quiet = Params(noise=dict(sigma=0.0))
        source = VirtualScan(scan.brain, scan.scanner, design, params=quiet, isochromats=16)
        kw = dict(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)
        _, plain = source.voxel(**kw).fid(seed=5, npoints=256)
        voxel = source.voxel(**kw, compiled=True)
        _, fast = voxel.fid(seed=5, npoints=256)
        # the metabolites played: those of a concentration above zero here
        played = voxel.frame(voxel.sample(seed=5))[0]
        algebras = {Engine.algebra(s) for name in played for s in source.systems(name)}
        assert len(played) > 10 > len(algebras)
        # each algebra's full and pruned graph, the water's beside them
        assert 2 * len(algebras) <= len(source.engine._compiled) < 2 * len(played)
        np.testing.assert_allclose(fast, plain, atol=1e-4 * np.abs(plain).max())

    #*****************#
    #   temperature   #
    #*****************#
    def test_temperature_moves_the_water_against_the_metabolites(self, scan):
        # two degrees of fever: the water component is the 37 C one turned by
        # -2 / 94.0 ppm (Cady 1995), the metabolites move a little with their own typed
        # functions of the temperature, the measured backgrounds are untouched
        brain, pieces = scan.brain, (Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019))
        quiet = dict(noise=dict(sigma=0.0), spurious=dict(amplitude=0.0),
                     acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                      eddy_transient_rad=0.0), oov=dict(fraction=0.0))

        def parts(temperature_c):
            voxel = VirtualScan(brain, *pieces, params=Params(
                **quiet, water=dict(temperature_c=temperature_c))).voxel(position_mm=(10, -20, 5),
                                                                         size_mm=20)
            return voxel._component_fids(voxel.sample(seed=7), 512, 1.0 / 4000.0), voxel._f0_mhz()

        (body, f0_mhz), (fever, _) = parts(37.0), parts(39.0)
        t = np.arange(512) / 4000.0
        turned = body["water"] * np.exp(-2j * np.pi * (2.0 / 94.0) * f0_mhz * t)
        np.testing.assert_allclose(fever["water"], turned, atol=1e-4 * np.abs(turned).max())
        assert np.abs(fever["water"] - body["water"]).max() > 0.1 * np.abs(turned).max()
        for name in ("mm", "downfield"):
            np.testing.assert_array_equal(fever[name], body[name])
        moved = (np.abs(fever["metabolites"] - body["metabolites"]).max()
                 / np.abs(body["metabolites"]).max())
        assert 1e-6 < moved < 0.05

    #********************#
    #   receiver delay   #
    #********************#
    def test_receiver_delay_samples_the_same_fid_later(self, scan):
        # a delay of k dwells is the undelayed FID advanced by k samples, every
        # component alike (metabolites, water, lipids, MM, downfield, the field
        # kernel, the microscopic envelope, the shift and the phase); half a dwell
        # lands on the points of the grid twice as fine. The receiver stands at the
        # carrier, so in the engine's frame the delay also turns the FID by the carrier's
        # phase over it
        carrier_hz = CARRIER_PPM * 42.5774785 * 3.0
        brain, pieces = scan.brain, (Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019))
        quiet = dict(noise=dict(sigma=0.0), spurious=dict(amplitude=0.0))

        def fid(delay_s, npoints, dwell_s=1.0 / 4000.0):
            params = Params(**quiet, acquisition=dict(shift_hz=5.0, phase_deg=30.0,
                                                      eddy_std_rad=0.0, eddy_transient_rad=0.0,
                                                      delay_s=delay_s))
            voxel = VirtualScan(brain, *pieces, params=params).voxel(position_mm=(10, -20, 5),
                                                                     size_mm=20)
            return voxel.fid(seed=7, npoints=npoints, dwell_s=dwell_s)[1]

        prompt = fid(0.0, 512 + 8)
        np.testing.assert_allclose(fid(8 / 4000.0, 512),
                                   prompt[8:] * np.exp(-2j * np.pi * carrier_hz * 8 / 4000.0),
                                   atol=1e-4 * np.abs(prompt).max())
        fine = fid(0.0, 1024, dwell_s=1.0 / 8000.0)
        np.testing.assert_allclose(fid(1 / 8000.0, 512),
                                   fine[1::2] * np.exp(-2j * np.pi * carrier_hz / 8000.0),
                                   atol=1e-4 * np.abs(prompt).max())

    def test_receiver_delay_moves_the_spurious_echo_with_the_clock(self, scan):
        brain, pieces = scan.brain, (Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019))
        ghost = dict(amplitude=0.1, tau_s=0.1, width_s2=2000.0, ppm=2.5, phase_deg=40.0)

        def echo(delay_s, npoints):
            params = Params(noise=dict(sigma=0.0), spurious=ghost,
                            acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0,
                                             eddy_transient_rad=0.0, delay_s=delay_s))
            voxel = VirtualScan(brain, *pieces, params=params).voxel(position_mm=(10, -20, 5),
                                                                     size_mm=20)
            truth = voxel.sample(seed=7)
            fids = voxel._component_fids(truth, npoints, 1.0 / 4000.0)
            # the echo is drawn against the voxel's signal without its water
            return fids["spurious"] / np.abs(sum(fid for name, fid in fids.items()
                                                 if name not in ("spurious", "water"))).max()

        turn = np.exp(-2j * np.pi * CARRIER_PPM * 42.5774785 * 3.0 * 8 / 4000.0)
        np.testing.assert_allclose(echo(8 / 4000.0, 512), echo(0.0, 520)[8:] * turn, atol=1e-4)

    #****************#
    #   eddy phase   #
    #****************#
    def test_eddy_phase_is_augmentrums_seeded_trajectory(self, scan):
        # the eddy phase is Augmentrum's synthetic trajectory: a pure phase that
        # regenerates from the drawn seed, and exactly what its module applies to
        # the clean FID
        from augmentrum.augmentation import EddyCurrent

        brain, pieces = scan.brain, (Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019))
        quiet = dict(noise=dict(sigma=0.0), spurious=dict(amplitude=0.0))
        still = Params(**quiet, acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0,
                                                 delay_s=0.0, eddy_transient_rad=0.0),
                       oov=dict(fraction=0.0))

        def rung(seed, std=0.5):
            return Params(**quiet, acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=std,
                                                    delay_s=0.0, eddy_transient_rad=0.0,
                                                    eddy_lp_cut_hz=25.0, eddy_seed=float(seed)),
                          oov=dict(fraction=0.0))

        def fid(params):
            voxel = VirtualScan(brain, *pieces, params=params).voxel(position_mm=(10, -20, 5),
                                                                     size_mm=20)
            return voxel.fid(seed=7, npoints=512)[1]

        clean, warped, again, other = fid(still), fid(rung(11)), fid(rung(11)), fid(rung(12))
        np.testing.assert_allclose(np.abs(warped), np.abs(clean), rtol=1e-5)  # a pure phase
        np.testing.assert_array_equal(warped, again)
        # not nothing: at this seed half a percent of the largest point and more
        assert np.abs(warped - clean).max() > 5e-3 * np.abs(clean).max()
        assert np.abs(other - warped).max() > 5e-3 * np.abs(clean).max()
        expected = EddyCurrent(std_rad=0.5, lp_cut_hz=25.0, seed=11).process_tensor(
            clean[None, :], sw_hz=4000.0)[0][0]
        np.testing.assert_allclose(warped, expected, atol=1e-5 * np.abs(clean).max())

    #*******************#
    #   spurious echo   #
    #*******************#
    def test_spurious_echo_rides_at_its_drawn_position(self, scan):
        brain, pieces = scan.brain, (Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019))
        still = dict(noise=dict(sigma=0.0),
                     acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                      eddy_transient_rad=0.0), oov=dict(fraction=0.0))
        ghost = dict(tau_s=0.1, width_s2=2000.0, ppm=2.5, phase_deg=0.0)
        off = Params(**still, spurious=dict(amplitude=0.0, **ghost))
        on = Params(**still, spurious=dict(amplitude=0.1, **ghost))
        base = VirtualScan(brain, *pieces, params=off).voxel(position_mm=(10, -20, 5), size_mm=20)
        warp = VirtualScan(brain, *pieces, params=on).voxel(position_mm=(10, -20, 5), size_mm=20)
        _, fid0 = base.fid(seed=7, npoints=1024)
        _, fid1 = warp.fid(seed=7, npoints=1024)
        t = np.arange(1024) / 4000.0
        f0_mhz = 42.5774785 * 3.0
        # a tenth of the voxel's signal without its water: what comes from outside does not follow
        # the water inside
        parts = base._component_fids(base.sample(seed=7), 1024, 1.0 / 4000.0)
        waterless = np.abs(sum(fid for name, fid in parts.items() if name != "water")).max()
        echo = 0.1 * waterless * np.exp(-2000.0 * (t - 0.1) ** 2) * np.exp(
            1j * 2.0 * np.pi * 2.5 * f0_mhz * t)
        assert np.abs((fid1 - fid0) - echo).max() < 1e-4 * np.abs(fid0).max()

    #**************#
    #   baseline   #
    #**************#
    def test_a_drawn_baseline_is_a_smooth_component_of_its_own(self, scan):
        brain, pieces = scan.brain, (Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019))
        still = dict(noise=dict(sigma=0.0), spurious=dict(amplitude=0.0),
                     acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                      eddy_transient_rad=0.0), oov=dict(fraction=0.0))
        n, dwell_s = 1024, 1.0 / 4000.0
        off = VirtualScan(brain, *pieces, params=Params(**still)).voxel((10, -20, 5), 20)
        on = VirtualScan(brain, *pieces, params=Params(
            **still, baseline=dict(fraction=0.1, ed_per_ppm=2.0))).voxel((10, -20, 5), 20)
        # off unless asked for; asked for, the last component, the others as they were
        plain = off._component_fids(off.sample(seed=7), n, dwell_s)
        truth = on.sample(seed=7)
        parts = on._component_fids(truth, n, dwell_s)
        assert "baseline" not in plain and list(parts) == [*plain, "baseline"]
        assert all(np.array_equal(parts[name], fid) for name, fid in plain.items())
        assert np.allclose(on.fid(seed=7, npoints=n)[1], sum(parts.values()), atol=1e-6)
        # as a file shows it: a real curve peaking at a tenth of the largest real peak of the
        # spectrum without its water, smooth (it turns a few times a ppm, where noise would
        # turn at two bins of three)
        turn = np.exp(-2j * np.pi * CARRIER_PPM * 42.5774785 * 3.0 * dwell_s * np.arange(n))
        rest = np.fft.fftshift(np.fft.ifft(turn * sum(
            fid for name, fid in plain.items() if name != "water")))
        curve = np.fft.fftshift(np.fft.ifft(turn * parts["baseline"]))
        peak = np.abs(curve.real).max()
        assert peak == pytest.approx(0.1 * np.abs(rest.real).max(), rel=1e-3)
        steps = np.diff(curve.real)
        assert np.sum(np.sign(steps[1:]) != np.sign(steps[:-1])) < n // 10
        # causal: its FID lies at the start, nothing wrapped to the end
        assert np.abs(parts["baseline"][n // 2:]).max() < 0.02 * np.abs(parts["baseline"]).max()
        # the truth regenerates it; another subject draws another curve
        again = on._component_fids(truth, n, dwell_s)["baseline"]
        other = on._component_fids(on.sample(seed=8), n, dwell_s)["baseline"]
        assert np.array_equal(again, parts["baseline"])
        assert np.abs(other - again).max() > 0.1 * np.abs(again).max()


#**************************************************************************************************#
#                                          Class TestMaps                                          #
#**************************************************************************************************#
#                                                                                                  #
# Map-valued leaves: the voxel resolves them over its box, and the header records the result.      #
#                                                                                                  #
#**************************************************************************************************#
class TestMaps:

    #*************#
    #   helpers   #
    #*************#
    @staticmethod
    def uniform_scan(scan, params, **kwargs):
        from mrsandbox import Brain

        shape = (8, 8, 8)
        affine = np.eye(4)
        affine[:3, 3] = -3.5
        ones, zeros = np.ones(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
        brain = Brain.from_maps(gm=ones, wm=zeros, csf=zeros, affine=affine)
        return VirtualScan(brain, scan.scanner, scan.sequence, params=params, **kwargs)

    @staticmethod
    def naa_amplitude(voxel, truth):
        parts = voxel.components(truth)
        index = list(truth.conc).index("NAA")
        return float(np.abs(ops.convert_to_numpy(parts[index][1])).sum())

    #*************#
    #   resolve   #
    #*************#
    def test_resolve_weighs_tissues_reads_maps_and_passes_scalars(self, scan):
        from mrsandbox import Tissues, Volume

        voxel = self.uniform_scan(scan, None).voxel(position_mm=(0.0, 0.0, 0.0), size_mm=4.0)
        assert voxel.resolve(2.5) == 2.5
        assert voxel.resolve(Tissues(gm=1.0, wm=3.0, csf=5.0)) == 1.0  # a pure GM voxel
        ramp = np.broadcast_to(np.arange(8, dtype=np.float64)[:, None, None], (8, 8, 8))
        affine = np.eye(4)
        affine[:3, 3] = -3.5
        volume = Volume(ramp.copy(), affine)
        assert abs(voxel.resolve(volume) - 3.5) < 1e-12  # the box mean of the ramp
        assert voxel.resolve(Volume(ramp.copy(), np.eye(4) * 100.0)) == 0.0  # outside

    #*******************#
    #   mapped offset   #
    #*******************#
    def test_mapped_offset_runs_the_sequence_and_shifts_the_readout(self, scan):
        # a B0 offset map resolves at the voxel for both the sequence frame and the
        # receiver modulation, so a flat 30 Hz map is the fixed 30 Hz world exactly
        from mrsandbox import Mapped, Volume

        affine = np.eye(4)
        affine[:3, 3] = -3.5
        flat = Volume(np.full((8, 8, 8), 30.0), affine, name="offset_flat")

        def fid(shift):
            params = Params(acquisition=dict(shift_hz=shift))
            voxel = self.uniform_scan(scan, params).voxel(position_mm=(0.0, 0.0, 0.0), size_mm=2.0)
            return voxel._clean_fid(voxel.sample(seed=7), 256, 1.0 / 4000.0)[1]

        np.testing.assert_allclose(fid(Mapped(flat)), fid(30.0), rtol=1e-6)

    #**************************#
    #   mapped concentration   #
    #**************************#
    def test_mapped_concentration_reads_the_box_mean(self, scan):
        from mrsandbox import Mapped, Volume

        affine = np.eye(4)
        affine[:3, 3] = -3.5
        flat = Volume(np.full((8, 8, 8), 10.0), affine, name="naa_flat")
        ramp = Volume(np.broadcast_to(np.arange(8, dtype=np.float64)[:, None, None],
                                      (8, 8, 8)).copy() * 2.0, affine, name="naa_ramp")

        def amplitude(params, position):
            voxel = self.uniform_scan(scan, params).voxel(position_mm=position, size_mm=2.0)
            return self.naa_amplitude(voxel, voxel.sample(seed=7))

        fixed = amplitude(Params(conc=dict(NAA=10.0)), (0.0, 0.0, 0.0))
        mapped = amplitude(Params(conc=dict(NAA=Mapped(flat))), (0.0, 0.0, 0.0))
        assert abs(mapped - fixed) < 1e-6 * fixed  # a flat 10 mM map is a fixed 10 mM
        assert (abs(amplitude(Params(conc=dict(NAA=5.0)), (0.0, 0.0, 0.0)) - fixed / 2.0)
                < 1e-6 * fixed)
        # the ramp reads 2 x (box mean of the index): 2 x 3.5 at the centre, 2 x 5.5 at +2
        centre = amplitude(Params(conc=dict(NAA=Mapped(ramp))), (0.0, 0.0, 0.0))
        shifted = amplitude(Params(conc=dict(NAA=Mapped(ramp))), (2.0, 0.0, 0.0))
        assert abs(centre / fixed - 0.7) < 1e-6 and abs(shifted / fixed - 1.1) < 1e-6

    #************#
    #   header   #
    #************#
    def test_header_records_the_resolved_local_values(self, scan):
        from mrsandbox import Mapped, Volume

        affine = np.eye(4)
        affine[:3, 3] = -3.5
        t1 = Volume(np.full((8, 8, 8), 1.3), affine, name="t1_synthetic")
        params = Params(water=dict(t1_s=Mapped(t1)), conc=dict(NAA=Mapped(t1)))
        voxel = self.uniform_scan(scan, params).voxel(position_mm=(0.0, 0.0, 0.0), size_mm=4.0)
        data = voxel.acquire(seed=7, npoints=64)
        truth = data.hdr_ext["SimulationGroundTruth"]
        assert truth["params"]["water"]["t1_s"] == "t1_synthetic"
        assert truth["local"] == {"conc.NAA": 1.3, "water.t1_s": 1.3}

    #**************#
    #   transmit   #
    #**************#
    def test_transmit_map_scales_the_pulses_like_b1_scale(self, scan):
        from mrsandbox import Volume

        affine = np.eye(4)
        affine[:3, 3] = -3.5
        # the relative B1+ ramps along x: 0.9 at the centre box (index mean 3.5),
        # 1.1 two millimetres over (index mean 5.5)
        ramp = Volume(0.55 + 0.1 * np.broadcast_to(np.arange(8, dtype=np.float64)[:, None, None],
                                                    (8, 8, 8)).copy(), affine, name="b1_ramp")
        nominal = Params(b1_scale=1.0)

        def fid(params, position, **kwargs):
            voxel = self.uniform_scan(scan, params, **kwargs).voxel(position_mm=position,
                                                                     size_mm=2.0)
            return voxel.fid(seed=7, npoints=256)[1]

        mapped_centre = fid(nominal, (0.0, 0.0, 0.0), transmit=ramp)
        mapped_over = fid(nominal, (2.0, 0.0, 0.0), transmit=ramp)
        np.testing.assert_allclose(mapped_centre, fid(Params(b1_scale=0.9), (0.0, 0.0, 0.0)),
                                   atol=1e-6 * np.abs(mapped_centre).max())
        np.testing.assert_allclose(mapped_over, fid(Params(b1_scale=1.1), (2.0, 0.0, 0.0)),
                                   atol=1e-6 * np.abs(mapped_over).max())
        # the header records the map and the scale the pulses ran at
        voxel = self.uniform_scan(scan, nominal, transmit=ramp).voxel(position_mm=(0.0, 0.0, 0.0),
                                                                      size_mm=2.0)
        data = voxel.acquire(seed=7, npoints=64)
        assert abs(data.hdr_ext["SimulationGroundTruth"]["local"]["b1_scale"] - 0.9) < 1e-12
        assert data.hdr_ext["SimulationPhantom"]["transmit"] == "b1_ramp"


#**************************************************************************************************#
#                                        Class TestLineshape                                       #
#**************************************************************************************************#
#                                                                                                  #
# The microscopic field term: an exact Gaussian envelope on the spin-system components, and none   #
# on the parameterized background whose widths already carry it.                                   #
#                                                                                                  #
#**************************************************************************************************#
class TestLineshape:
    STILL = dict(noise=dict(sigma=0.0), spurious=dict(amplitude=0.0),
                 acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                  eddy_transient_rad=0.0), oov=dict(fraction=0.0))

    #********************#
    #   exact envelope   #
    #********************#
    def test_gaussian_width_is_an_exact_envelope_on_the_spin_systems(self, scan):
        from mrsandbox import NoDownfield, NoMM

        def fid(gauss_hz):
            # the tissues at one width: the envelope is the voxel's alone
            params = Params(**self.STILL, lineshape=dict(gauss_hz=gauss_hz, contrast=1.0, csf=1.0))
            voxel = VirtualScan(scan.brain, scan.scanner, scan.sequence, params=params,
                                mm=NoMM(), downfield=NoDownfield()).voxel(
                position_mm=(10, -20, 5), size_mm=20)
            return voxel.fid(seed=7, npoints=512)[1]

        sharp, broad = fid(0.0), fid(4.0)
        t = np.arange(512) / 4000.0
        envelope = np.exp(-(np.pi * 4.0) ** 2 / (4.0 * np.log(2.0)) * t * t)
        np.testing.assert_allclose(broad, sharp * envelope, atol=1e-5 * np.abs(sharp).max())
        assert np.abs(broad[-1]) < 0.5 * np.abs(sharp[-1])  # the tail is damped

    #*****************#
    #   under a map   #
    #*****************#
    def test_a_field_map_takes_its_own_width_out_of_the_drawn_broadening(self, scan):
        # the width records are read against twins without a map: under one, the voxel plays
        # the drawn Gaussian less the map's width here in quadrature, none when the map is wider
        from mrsandbox import FieldMap, NoDownfield, NoMM

        place = (10.0, -20.0, 5.0)
        affine = np.eye(4)
        affine[:3, 3] = np.asarray(place) - 24.5
        gradient = np.tile(np.linspace(-10.0, 10.0, 50), (50, 50, 1)).astype(np.float32)

        def voxel(field):
            params = Params(**self.STILL, lineshape=dict(gauss_hz=12.0))
            return VirtualScan(scan.brain, scan.scanner, scan.sequence, params=params,
                               field=field, mm=NoMM(), downfield=NoDownfield()).voxel(
                position_mm=place, size_mm=20)

        field = FieldMap.from_map(gradient, affine, shim="none")
        truth = voxel(None).sample(7)
        assert voxel(None).gauss_hz(truth) == 12.0
        width = field.linewidth(place, 20.0) - 1.0
        assert 6.0 < width < 10.0
        assert voxel(field).gauss_hz(truth) == pytest.approx(np.sqrt(144.0 - width ** 2), abs=1e-6)
        assert voxel(FieldMap.from_map(3.0 * gradient, affine, shim="none")).gauss_hz(truth) == 0.0

    #****************#
    #   per tissue   #
    #****************#
    def test_the_tissues_part_the_broadening_by_the_drawn_contrast(self, scan):
        # grey and white part the voxel's width by lineshape.contrast as the levels part by
        # theirs, the CSF water plays its drawn fraction: a pure tissue plays its own width on
        # every line, an equal mix reads as the draw
        from mrsandbox import Brain, NoDownfield, NoLipids, NoMM, Unsuppressed

        shape, affine = (8, 8, 8), np.eye(4)
        affine[:3, 3] = -3.5
        ones = np.ones(shape, np.float32)

        def fid(gm, wm, csf, **lineshape):
            # the water unsuppressed, a part per tissue (the suppressed residual is one line at
            # the voxel's values); the lipids from outside keep the voxel's width: left out
            brain = Brain.from_maps(gm=gm * ones, wm=wm * ones, csf=csf * ones, affine=affine)
            params = Params(**self.STILL, lineshape={**dict(gauss_hz=4.0, contrast=1.5, csf=0.25),
                                                    **lineshape})
            voxel = VirtualScan(brain, scan.scanner, scan.sequence, params=params, mm=NoMM(),
                                downfield=NoDownfield(), lipids=NoLipids(),
                                water=Unsuppressed()).voxel(position_mm=(0.0, 0.0, 0.0),
                                                            size_mm=2.0)
            return voxel.fid(seed=7, npoints=512)[1]

        t = np.arange(512) / 4000.0

        def envelope(hz):
            return np.exp(-(np.pi * hz) ** 2 / (4.0 * np.log(2.0)) * t * t)

        for tissue, width in (("gm", 4.0 * 2.0 * 1.5 / 2.5), ("wm", 4.0 * 2.0 / 2.5),
                              ("csf", 4.0 * 0.25)):
            pure = {"gm": 0.0, "wm": 0.0, "csf": 0.0, tissue: 1.0}
            sharp, broad = fid(**pure, gauss_hz=0.0), fid(**pure)
            assert np.abs(sharp).max() > 0.0
            np.testing.assert_allclose(broad, sharp * envelope(width),
                                       atol=1e-5 * np.abs(sharp).max())
        # the equal mix: the grey and the white envelopes together read as the draw's over the
        # metabolite band within two percent of its tallest line, though not the same
        mixed, drawn = fid(0.5, 0.5, 0.0), fid(0.5, 0.5, 0.0, contrast=1.0)
        spectra = [np.abs(np.fft.fft(f, 8192)) for f in (mixed, drawn)]
        hz = np.fft.fftfreq(8192, 1.0 / 4000.0) / (scan.scanner.b0_t * 42.577)
        band = (hz > 0.5) & (hz < 4.0)
        assert np.abs(spectra[0] - spectra[1])[band].max() < 0.02 * spectra[1][band].max()
        assert np.abs(mixed - drawn).max() > 1e-4 * np.abs(drawn).max()

    #*******************#
    #   t2 per tissue   #
    #*******************#
    def test_each_tissue_plays_its_own_t2_from_one_replay(self, scan):
        # a voxel of grey and white matter replays its lines once, under the T2 its share of
        # each tissue weighs, and gives each tissue's part its own decay: on PRESS, what that
        # tissue's own replay gives; a pure tissue renders under its own T2
        from mrsandbox import Tissues

        voxel = scan.voxel(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)
        assert voxel.fractions.gm > 0.1 and voxel.fractions.wm > 0.1
        truth = voxel.sample(seed=7)
        own = {"NAA": Tissues(0.20, 0.30), "Ins": Tissues(0.16, 0.09)}
        for name, value in own.items():
            dict.__setitem__(truth.t2, name, value)
        replay, t = voxel._metabolite_lines(truth), np.arange(512) / 4000.0

        def fid(lines, lw_hz, echo=1.0):
            freqs, amps = lines
            return (np.exp(2j * np.pi * np.outer(t, freqs)) @ (amps * echo)
                    * np.exp(-np.pi * lw_hz * t))

        assert set(voxel._metabolite_widths(truth)) == {"gm", "wm"}
        for name, value in own.items():
            assert min(value) < voxel.t2(truth, name) < max(value)
            for tissue in ("gm", "wm"):
                lw_hz, echo = voxel._decay(truth, name, tissue)
                dict.__setitem__(truth.t2, name, getattr(value, tissue))
                exact = fid(voxel._metabolite_lines(truth)[name], 1.0 / (np.pi * truth.t2[name]))
                dict.__setitem__(truth.t2, name, value)
                np.testing.assert_allclose(fid(replay[name], lw_hz, echo), exact,
                                           atol=1e-5 * np.abs(exact).max())
        affine, ones = np.eye(4), np.ones((8, 8, 8), np.float32)
        affine[:3, 3] = -3.5
        white = VirtualScan(Brain.from_maps(gm=0.0 * ones, wm=ones, csf=0.0 * ones, affine=affine),
                            scan.scanner, scan.sequence).voxel(position_mm=(0.0, 0.0, 0.0),
                                                               size_mm=2.0)
        assert set(white._metabolite_widths(truth)) == {"wm"}
        assert white._decay(truth, "Ins", "wm") == (1.0 / (np.pi * 0.09), pytest.approx(
            np.exp(-0.030 * (1.0 / 0.09 - 1.0 / 0.125))))

    #********************#
    #   eddy transient   #
    #********************#
    def test_the_eddy_transient_is_an_exact_phase_on_the_fid(self, scan):
        # the phase transient at the FID's start (scan.calibrations EDDY_PHASE records):
        # exp(-t / tau) grown back from 5 ms, on every component, scaled so that the reader's
        # measure of it (the phase 5 ms after the first sample beyond the line through 20 to
        # 60 ms) is the leaf
        from mrsandbox import NoDownfield, NoMM
        from mrsandbox.scan.calibrate import _eddy_transient

        def fid(transient_rad):
            params = Params(**{**self.STILL, "acquisition": dict(self.STILL["acquisition"],
                                                                 eddy_transient_rad=transient_rad,
                                                                 eddy_transient_tau_s=0.01)})
            voxel = VirtualScan(scan.brain, scan.scanner, scan.sequence, params=params,
                                mm=NoMM(), downfield=NoDownfield()).voxel(
                position_mm=(10, -20, 5), size_mm=20)
            return voxel.fid(seed=7, npoints=512)[1]

        plain, turned = fid(0.0), fid(0.5)
        t = np.arange(512) / 4000.0
        shape = np.exp((0.005 - t) / 0.01)
        phase = 0.5 / _eddy_transient(shape, 1 / 4000.0) * shape
        np.testing.assert_allclose(turned, plain * np.exp(1j * phase),
                                   atol=1e-5 * np.abs(plain).max())
        assert abs(_eddy_transient(phase, 1 / 4000.0) - 0.5) < 1e-9
        assert 0.5 < phase[int(0.005 / (1 / 4000.0))] < 0.7 and phase[0] > phase[20]

    #***********************#
    #   background exempt   #
    #***********************#
    def test_parameterized_background_keeps_its_own_widths(self, scan):
        from mrsandbox import NoLipids, NoWater, ParameterizedMM

        def fid(gauss_hz):
            params = Params(**self.STILL, lineshape=dict(gauss_hz=gauss_hz),
                            conc={name: 0.0 for name in scan.params.conc})
            voxel = VirtualScan(scan.brain, scan.scanner, scan.sequence, params=params,
                                water=NoWater(), lipids=NoLipids(),
                                mm=ParameterizedMM()).voxel(position_mm=(10, -20, 5), size_mm=20)
            return voxel.fid(seed=7, npoints=512)[1]

        only_background = fid(0.0)
        assert np.abs(only_background).max() > 0.0
        np.testing.assert_array_equal(fid(6.0), only_background)


#**************************************************************************************************#
#                                       Class TestNoiseModel                                       #
#**************************************************************************************************#
#                                                                                                  #
# The drawn sigma belongs to one transient of the 8 mL reference voxel at 3 T and 5 kHz; averages, #
# volume, field, and bandwidth scale it, and a step of one seed is fresh noise on one subject.     #
#                                                                                                  #
#**************************************************************************************************#
class TestNoiseModel:

    def test_the_calibration_carries_its_conditions_and_names_departures(self):
        # the prior comes from the record, and a scan away from the record's scanner,
        # field, or sequence says so
        from mrsandbox import Steam
        from mrsandbox import SemiLaser
        from mrsandbox.scan.calibrations import calibrations

        # the generic 3 T pools every system's rows; the Trio its own rows
        assert calibrations("generic_3t")["noise.sigma"].scanner["vendor"] == "pooled"
        record = calibrations("siemens_trio_3t")["noise.sigma"]
        assert (record.source["dataset"].startswith("pooled over")
                and record.source["dataset"].endswith("big_gaba_trio"))
        brain = Brain.load("icbm152")
        same = VirtualScan(brain, Scanner.preset("siemens_trio_3t"), Press(0.011, 0.024))
        prior = same.params["noise"]["sigma"]
        assert (prior.low, prior.high) == pytest.approx(record.prior)
        assert record.departures(same) == {}
        other = VirtualScan(brain, Scanner.preset("generic_7t"), Steam(te_s=0.01, tm_s=0.02))
        assert set(record.departures(other)) == {"field_t", "sequence"}
        # the 7 T preset has rows of its own, so its field is no departure
        seven = calibrations(other.scanner)["noise.sigma"]
        assert seven.scanner["field_t"] > 6.9 and set(seven.departures(other)) == {"sequence"}
        # quieter than the 3 T law gives
        assert other.params["noise"]["sigma"].low < record.prior[0]
        philips = VirtualScan(brain, Scanner.preset("philips_elition_3t"), Press(0.011, 0.024))
        assert record.departures(philips) == {"vendor": ("siemens", "philips")}
        # a preset with rows of its own takes them: the Prisma's are COWS, semi-LASER
        prisma = VirtualScan(brain, Scanner.preset("siemens_prisma_3t"), SemiLaser(te_s=0.026))
        served = calibrations(prisma.scanner)["noise.sigma"]
        assert served.source["dataset"].endswith("cows_prisma")
        assert (prisma.params["noise"]["sigma"].low,
                prisma.params["noise"]["sigma"].high) == pytest.approx(served.prior)
        assert served.departures(prisma) == {}
        achieva = VirtualScan(brain, Scanner.preset("philips_achieva_3t"), Press(0.009, 0.013))
        birdcage = calibrations(achieva.scanner)["noise.sigma"]
        assert birdcage.coil["channels"] == (1,) and birdcage.departures(achieva) == {}
        assert calibrations("siemens_trio_3t")["noise.sigma"] == record

    def test_averages_volume_field_and_bandwidth_scale_the_noise(self, scan):
        from mrsandbox.scan.voxel import noise_scale

        truth = scan.params.sample(seed=3)
        dwell = 1.0 / 5000.0  # the calibration's bandwidth
        reference = scan.voxel(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)
        assert reference.noise_sigma(truth, dwell) == pytest.approx(truth.noise.sigma)
        assert reference.noise_sigma(truth, dwell, averages=16) == pytest.approx(
            truth.noise.sigma / 4.0)
        small = scan.voxel(position_mm=(10.0, -20.0, 5.0), size_mm=10.0)
        assert small.noise_sigma(truth, dwell) == pytest.approx(8.0 * truth.noise.sigma)
        slab = scan.voxel(position_mm=(10.0, -20.0, 5.0), size_mm=(20.0, 20.0, 10.0))
        assert slab.noise_sigma(truth, dwell) == pytest.approx(2.0 * truth.noise.sigma)
        assert noise_scale(8.0, 7.0, dwell) == pytest.approx(3.0 / 7.0)
        # white receiver noise: four times the bandwidth doubles the per-point sigma
        assert reference.noise_sigma(truth, dwell / 4.0) == pytest.approx(2.0 * truth.noise.sigma)
        # the empirical check: sixteen averages quarter the added noise
        quiet = VirtualScan(scan.brain, scan.scanner, scan.sequence,
                            params=Params(noise=dict(sigma=0.0)))
        loud = VirtualScan(scan.brain, scan.scanner, scan.sequence,
                           params=Params(noise=dict(sigma=2.0)))
        kw = dict(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)
        grid = dict(npoints=1024, dwell_s=dwell)
        _, clean = quiet.voxel(**kw).fid(seed=5, **grid)
        _, one = loud.voxel(**kw).fid(seed=5, **grid)
        _, sixteen = loud.voxel(**kw).fid(seed=5, **grid, averages=16)
        assert abs(np.std((one - clean).real) - 2.0) < 0.2
        assert abs(np.std((sixteen - clean).real) - 0.5) < 0.05
        # and the spectrum's noise at a fixed duration does not depend on the bandwidth
        _, wide = loud.voxel(**kw).fid(seed=5, npoints=2048, dwell_s=dwell / 2.0)
        _, calm = quiet.voxel(**kw).fid(seed=5, npoints=2048, dwell_s=dwell / 2.0)
        narrow_floor = np.std(np.fft.fft(one - clean) * dwell)
        wide_floor = np.std(np.fft.fft(wide - calm) * dwell / 2.0)
        assert abs(wide_floor / narrow_floor - 1.0) < 0.1

    def test_the_default_noise_reproduces_the_in_vivo_naa_snr(self, scan):
        # the calibration of the noise prior (scan.defaults): at Big GABA's PRESS conditions (3 T,
        # TE 35 ms, TR 2 s, a 30 mm cube, 2048 points at 2 kHz, one transient) the Trio's pooled
        # rows give the single-transient NAA SNR measured on its Siemens subjects (26 to 55, by
        # the consensus definition, the channels whitened and combined) when the twin is as wide
        # as those subjects' lines, since
        # every row's sigma is read against its own run's width; at the literature width,
        # narrower, the SNR lies above. The record's sigma is the apodized reading's, so the
        # simulated SNR lies a little above the plain one and a little below the apodized one
        calm = Params(spurious=dict(amplitude=0.0),
                      acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                       eddy_transient_rad=0.0),
                      gradients=dict(b0_short_hz_per_mt_m=0.0, b0_long_hz_per_mt_m=0.0,
                                     linear_short=0.0, linear_long=0.0))
        calibration = VirtualScan(scan.brain, Scanner.preset("siemens_trio_3t"),
                                  Press(te1_s=0.011, te2_s=0.024, tr_s=2.0), params=calm)
        calibration.params = calibration.params.select(**{"lineshape.gauss_hz": "pooled"})
        voxel = calibration.voxel(position_mm=(0.0, -45.0, 35.0), size_mm=30.0)
        n, bw, cf = 2048, 2000.0, voxel._f0_mhz()
        # the FID is referenced to 0 ppm and a line at f hertz is exp(+i 2 pi f t): the
        # plain transform puts NAA at 2.01 ppm (a conjugate and a 4.65 ppm carrier,
        # the NIfTI-MRS reading, would read the multiplets at 2.64 ppm in its place)
        ppm = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / bw)) / cf
        snrs, apodized = [], []
        for seed in range(12):
            _, fid = voxel.fid(seed=seed, npoints=n, dwell_s=1.0 / bw)
            real = np.fft.fftshift(np.fft.fft(fid)).real
            near = np.abs(ppm - 2.01) < 0.05
            assert abs(ppm[near][np.argmax(real[near])] - 2.008) < 0.02
            noise = (ppm > -7.0) & (ppm < -3.0)  # upfield of every signal
            floor = real[noise] - np.polyval(np.polyfit(ppm[noise], real[noise], 1), ppm[noise])
            snrs.append(real[near].max() / floor.std())
            # the record's own reading: a 10 Hz apodization takes the linewidth out
            broad = np.fft.fftshift(np.fft.fft(
                fid * np.exp(-np.pi * 10.0 * np.arange(n) / bw))).real
            floor = broad[noise] - np.polyval(np.polyfit(ppm[noise], broad[noise], 1), ppm[noise])
            apodized.append(broad[near].max() / floor.std())
        assert 30.0 < np.median(snrs) < 58.0, snrs  # the in vivo SNR and the draws' spread
        assert 125.0 < np.median(apodized) < 225.0, apodized  # about the in vivo apodized SNR

    def test_total_creatine_stands_to_naa_as_in_vivo(self, scan):
        # scan.calibrations CREATINE_THREE_DATASETS_3T: at Big GABA's conditions the 3.03 ppm
        # singlet reaches 0.62 of the NAA singlet's height in vivo (0.56 to 0.63 over three
        # datasets)
        quiet = Params(noise=dict(sigma=0.0), spurious=dict(amplitude=0.0),
                       acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                        eddy_transient_rad=0.0), oov=dict(fraction=0.0))
        voxel = VirtualScan(scan.brain, scan.scanner, Press(te1_s=0.011, te2_s=0.024, tr_s=2.0),
                            params=quiet).voxel(position_mm=(0.0, -45.0, 35.0), size_mm=30.0)
        n, bw = 2048, 2000.0
        ppm = np.fft.fftshift(np.fft.fftfreq(4 * n, 1.0 / bw)) / voxel._f0_mhz()
        ratios = []
        for seed in range(8):
            _, fid = voxel.fid(seed=seed, npoints=n, dwell_s=1.0 / bw)
            fid = np.asarray(fid) * np.exp(-np.pi * 2.0 * np.arange(n) / bw)
            real = np.fft.fftshift(np.fft.fft(
                np.concatenate([fid, np.zeros(3 * n, dtype=fid.dtype)]))).real
            ratios.append(real[np.abs(ppm - 3.03) < 0.04].max()
                          / real[np.abs(ppm - 2.01) < 0.04].max())
        assert 0.5 < np.median(ratios) < 0.72, ratios

    def test_a_step_is_fresh_noise_on_the_same_subject(self, scan):
        voxel = scan.voxel(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)
        first = voxel.acquire(seed=11, npoints=256, step=0)
        second = voxel.acquire(seed=11, npoints=256, step=1)
        assert (first.hdr_ext["SimulationGroundTruth"]["params"]
                == second.hdr_ext["SimulationGroundTruth"]["params"])
        assert second.hdr_ext["SimulationGroundTruth"]["step"] == 1
        assert np.abs(np.asarray(first[:]) - np.asarray(second[:])).max() > 0.0
        np.testing.assert_array_equal(np.asarray(first[:]),
                                      np.asarray(voxel.acquire(seed=11, npoints=256)[:]))

    def test_two_acquisitions_of_one_seed_never_share_their_noise(self, scan):
        from mrsandbox.scan.voxel import draw

        def noise(scan, position_mm):
            voxel = scan.voxel(position_mm=position_mm, size_mm=20.0)
            return draw(scan.params, 11, 0, voxel._stream())[2].normal(size=8)

        longer = VirtualScan(scan.brain, scan.scanner, Press(te1_s=0.011, te2_s=0.029))
        here = noise(scan, (10.0, -20.0, 5.0))
        np.testing.assert_array_equal(here, noise(scan, (10.0, -20.0, 5.0)))
        assert np.abs(here - noise(scan, (12.0, -20.0, 5.0))).min() > 0.0
        assert np.abs(here - noise(longer, (10.0, -20.0, 5.0))).min() > 0.0


#**************************************************************************************************#
#                                       Class TestComponents                                       #
#**************************************************************************************************#
class TestComponents:
    # The component-separated acquisition: the same subject and noise as the
    # acquisition, split on DIM_USER_0 into parts that sum back to it exactly.

    def test_components_sum_to_the_acquisition(self, scan):
        from mrsandbox import CoilArray

        voxel = scan.voxel(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)
        whole = voxel.acquire(seed=11, npoints=256, step=1)
        parts = voxel.acquire_components(seed=11, npoints=256, step=1)
        names = parts.hdr_ext["SimulationComponents"]["names"]
        assert parts.dim_tags[:2] == ["DIM_COIL", "DIM_USER_0"]
        assert parts.shape == (1, 1, 1, 256, 1, len(names))
        assert names[:2] == ["metabolites", "water"] and names[-1] == "noise"
        assert {"mm", "downfield", "spurious"} <= set(names)  # no fat layer mid-brain
        assert parts.hdr_ext["SimulationGroundTruth"] == whole.hdr_ext["SimulationGroundTruth"]
        summed = np.asarray(parts[:]).sum(axis=-1)
        np.testing.assert_allclose(summed, np.asarray(whole[:]).reshape(summed.shape),
                                   atol=1e-5 * np.abs(summed).max())
        # every component carries signal of its own
        for k, name in enumerate(names):
            assert np.abs(np.asarray(parts[:])[0, 0, 0, :, 0, k]).max() > 0.0, name
        # with coils: DIM_COIL first, the components after it, the noise correlated
        coiled = VirtualScan(scan.brain, scan.scanner, scan.sequence, coils=CoilArray.ring(4))
        voxel = coiled.voxel(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)
        whole = voxel.acquire(seed=11, npoints=256)
        parts = voxel.acquire_components(seed=11, npoints=256)
        assert parts.dim_tags[:2] == ["DIM_COIL", "DIM_USER_0"]
        assert parts.shape == (1, 1, 1, 256, 4, len(names))
        summed = np.asarray(parts[:]).sum(axis=-1)
        np.testing.assert_allclose(summed, np.asarray(whole[:]).reshape(summed.shape),
                                   atol=1e-5 * np.abs(summed).max())

    def test_frame_is_the_key_of_the_rendered_lines(self, scan):
        voxel = scan.voxel(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)
        truth = voxel.sample(seed=3)
        names, t1, t2, b1, offset = voxel.frame(truth)
        # the metabolites present: a compound at 0 mM (valine by default) is not simulated
        assert len(names) == len(t1) == len(t2) and "Val" in truth.conc and "Val" not in names
        assert names == tuple(name for name in truth.conc if truth.conc[name] != 0.0)
        assert t1[names.index("NAA")] == pytest.approx(float(voxel.resolve(truth.t1.NAA)))
        assert b1 == voxel.b1_scale(truth) and offset == voxel.offset_hz(truth)
        assert set(voxel._metabolite_lines(truth)) == set(names)
        # and the draw's temperature
        assert (False, truth.water.temperature_c) + voxel.frame(truth) in scan._frame_lines
        # a truth held still (a lattice's render) keeps its frame, the offset read each time;
        # any other truth's frame is resolved anew
        other, fresh = voxel.sample(seed=4), scan.voxel(position_mm=(10.0, -20.0, 5.0),
                                                        size_mm=20.0)
        voxel._held = (other, {})
        assert voxel.frame(other) == fresh.frame(other) != voxel.frame(truth)
        assert "frame" in voxel._held[1]
        voxel._field_offset_hz = 7.0
        assert voxel.frame(other)[4] == fresh.frame(other)[4] - 7.0
        voxel._field_offset_hz, voxel._held = 0.0, (None, {})
        # set, it plays
        valine = VirtualScan(scan.brain, scan.scanner, scan.sequence,
                             params=Params(conc=dict(Val=1.0)))
        voxel = valine.voxel(position_mm=(10.0, -20.0, 5.0), size_mm=20.0)
        truth = voxel.sample(seed=3)
        assert "Val" in voxel.frame(truth)[0] and voxel._metabolite_lines(truth)["Val"][0].size


#**************************************************************************************************#
#                                    Class TestDrawnTemperature                                    #
#**************************************************************************************************#
class TestDrawnTemperature:

    def test_the_metabolites_follow_the_temperature_of_the_draw(self):
        brain, press = Brain.load("icbm152"), Press(te1_s=0.011, te2_s=0.019)
        lines = {}
        for celsius in (32.0, 37.0, 40.0):
            scan = VirtualScan(brain, Scanner.preset("generic_3t"), press,
                               params=Params(water=dict(temperature_c=celsius)))
            voxel = scan.voxel((0.0, -45.0, 35.0), 20.0)
            truth = voxel.sample(3)
            assert truth.water.temperature_c == celsius
            lines[celsius] = voxel._metabolite_lines(truth)["NAA"][0] / voxel._f0_mhz()
        # the typed functions move NAA's amide proton by 0.06 ppm over these eight degrees, its
        # methyl singlet hardly; at 37 C the draw's systems are the scan's own
        moved = np.abs(np.sort(lines[40.0]) - np.sort(lines[32.0]))
        assert 0.03 < moved.max() < 0.1 and moved.min() < 0.002
        plain = VirtualScan(brain, Scanner.preset("generic_3t"), press)
        assert (plain.systems("NAA", 37.0) is plain.systems("NAA")
                and plain.systems("NAA", 37.1) is plain.systems("NAA"))
        assert plain.systems("NAA", 39.0) is not plain.systems("NAA")
