####################################################################################################
#                                           test_mrsi.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 05/09/26                                                                                #
#                                                                                                  #
# Purpose: MRSI gate: the slice lattice lands where the affine says, one truth serves the grid,    #
#          spatial contrast emerges from the physics (metabolites inside, the lipid ring at the    #
#          boundary, silence outside), acquisition is seeded, and coils add their dimension.       #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import importlib.util

import numpy as np
import pytest

from mrsandbox import Brain, CoilArray, Params, PerTissue, Press, Scanner, VirtualScan

# full-scan integration renders: the tensorflow CI leg skips these (-m 'not render')
pytestmark = pytest.mark.render

QUIET = Params(noise=dict(sigma=0.0), spurious=dict(amplitude=0.0),
               acquisition=dict(shift_hz=0.0, phase_deg=0.0, eddy_std_rad=0.0, delay_s=0.0,
                                eddy_transient_rad=0.0), oov=dict(fraction=0.0),
               gradients=dict(b0_short_hz_per_mt_m=0.0, b0_long_hz_per_mt_m=0.0,
                              linear_short=0.0, linear_long=0.0))


#*************#
#   helpers   #
#*************#
@pytest.fixture(scope="module")
def scan():
    return VirtualScan(Brain.load("icbm152"), Scanner.preset("generic_3t"),
                       Press(te1_s=0.011, te2_s=0.019), params=QUIET)


@pytest.fixture(scope="module")
def acquisition(scan):
    mrsi = scan.mrsi(run=False, center_mm=(0.0, -20.0, 5.0), matrix=(8, 8), voxel_mm=20.0)
    return mrsi, mrsi.acquire(seed=7, npoints=128)


#**************************************************************************************************#
#                                         Class TestLattice                                        #
#**************************************************************************************************#
class TestLattice:

    #**************#
    #   geometry   #
    #**************#
    def test_grid_is_centred_and_the_affine_matches(self, scan):
        mrsi = scan.mrsi(run=False, center_mm=(10.0, -20.0, 5.0), matrix=(8, 8), voxel_mm=20.0)
        positions = np.array([[mrsi.position(i, j) for j in range(8)] for i in range(8)])
        assert np.allclose(positions.mean(axis=(0, 1)), (10.0, -20.0, 5.0))
        # the affine maps grid indices to world positions
        for i, j in ((0, 0), (3, 5), (7, 7)):
            world = mrsi.affine @ np.array([i, j, 0.0, 1.0])
            assert np.allclose(world[:3], mrsi.position(i, j))

    def test_acquisition_shape_and_affine(self, acquisition):
        mrsi, data = acquisition
        assert data.shape == (8, 8, 1, 128, 1) and data.dim_tags[0] == "DIM_COIL"
        assert np.allclose(np.asarray(data.voxToWorldMat), mrsi.affine)

    #**************#
    #   the slab   #
    #**************#
    def test_source_voxels_keep_the_slab_thickness(self, scan):
        # oversampling refines in plane only: every source voxel spans the full slab
        fine = scan.mrsi(run=False, center_mm=(0.0, -20.0, 5.0), matrix=(4, 4), voxel_mm=8.0,
                         oversampling=2)
        assert fine.voxels[0][0][0].size_mm == (4.0, 4.0, 8.0)
        thick = scan.mrsi(run=False, center_mm=(0.0, -20.0, 5.0), matrix=(4, 4), voxel_mm=8.0,
                          thickness_mm=12.0)
        assert thick.voxels[0][0][0].size_mm == (8.0, 8.0, 12.0)
        # a profile splits the slab into that many sub-slabs, centres spanning it
        shaped = scan.mrsi(run=False, center_mm=(0.0, -20.0, 5.0), matrix=(4, 4), voxel_mm=8.0,
                           thickness_mm=12.0, profile=np.ones(3))
        cell = shaped.voxels[0][0]
        assert [v.size_mm for v in cell] == [(8.0, 8.0, 4.0)] * 3
        assert [v.position_mm[2] for v in cell] == [1.0, 5.0, 9.0]


#**************************************************************************************************#
#                                        Class TestContrast                                        #
#**************************************************************************************************#
class TestContrast:

    #*********************#
    #   spatial physics   #
    #*********************#
    def test_contrast_follows_the_anatomy(self, scan, acquisition):
        mrsi, data = acquisition
        volume = np.asarray(data[:])[:, :, 0]
        power = np.abs(volume).sum(axis=-1)
        tissue = np.array([
            [sum(scan.brain.fractions(mrsi.position(i, j), 20.0)[:2]) for j in range(8)]
            for i in range(8)
        ])
        lipid = np.array([
            [scan.brain.lipid_weight(mrsi.position(i, j), 20.0) for j in range(8)]
            for i in range(8)
        ])
        deep = power[(tissue > 0.7) & (lipid == 0.0)]
        ring = power[lipid > 0.1]
        outside = power[(tissue < 0.01) & (lipid == 0.0)]
        assert deep.size and ring.size and outside.size  # the grid spans all three zones
        assert ring.min() > deep.max()  # the lipid ring dominates, as in vivo
        assert deep.min() > 100.0 * (outside.max() + 1e-9)  # noise-free outside is silent

    #*****************#
    #   metabolites   #
    #*****************#
    def test_interior_voxels_carry_the_naa_peak(self, scan, acquisition):
        mrsi, data = acquisition
        volume = np.asarray(data[:])[:, :, 0]
        spec = np.abs(np.fft.fft(volume[4, 4]))
        # the file's frame: the centre at 4.65 ppm
        ppm = 4.65 + np.fft.fftfreq(128, d=1.0 / 4000.0) / (42.5774785 * 3.0)
        naa = spec[np.abs(ppm - 2.008) < 0.3].max()
        empty = spec[(ppm > 6.0) & (ppm < 8.0)].max()
        # at 128 points the broad MM components leak across the short spectrum, so the
        # empty region carries truncation ringing; three to one still proves the peak
        assert naa > 3.0 * empty

    #****************#
    #   provenance   #
    #****************#
    def test_one_truth_serves_the_grid(self, acquisition):
        _, data = acquisition
        header = data.hdr_ext.to_dict()
        assert "NAA" in header["SimulationGroundTruth"]["params"]["conc"]
        assert header["SimulationGrid"]["matrix"] == [8, 8]


#**************************************************************************************************#
#                                          Class TestSeeds                                         #
#**************************************************************************************************#
class TestSeeds:

    #*****************#
    #   determinism   #
    #*****************#
    def test_same_seed_reproduces_the_slice(self, scan):
        mrsi = scan.mrsi(run=False, center_mm=(0.0, -20.0, 5.0), matrix=(3, 3), voxel_mm=20.0)
        a = np.asarray(mrsi.acquire(seed=3, npoints=64)[:])
        b = np.asarray(mrsi.acquire(seed=3, npoints=64)[:])
        np.testing.assert_array_equal(a, b)

    def test_a_step_is_fresh_noise_on_the_same_subject(self, scan):
        # two acquisitions of one subject in a session take their own noise, and say which
        noisy = VirtualScan(scan.brain, scan.scanner, scan.sequence,
                            params=QUIET | Params(noise=dict(sigma=1.0)))
        mrsi = noisy.mrsi(run=False, center_mm=(0.0, -20.0, 5.0), matrix=(3, 3), voxel_mm=20.0)
        first, second = (mrsi.acquire(seed=3, npoints=64, step=step) for step in (0, 1))
        assert (first.hdr_ext["SimulationGroundTruth"]["params"]
                == second.hdr_ext["SimulationGroundTruth"]["params"])
        assert second.hdr_ext["SimulationGroundTruth"]["step"] == 1
        assert np.abs(np.asarray(first[:]) - np.asarray(second[:])).max() > 0.0

    #***********#
    #   coils   #
    #***********#
    def test_a_subjects_source_grid_is_rendered_once(self, scan, monkeypatch):
        from mrsandbox.scan.voxel import Voxel

        rendered, clean = [], Voxel._clean_fid
        monkeypatch.setattr(Voxel, "_clean_fid", lambda voxel, *args, **kwargs: (
            rendered.append(voxel), clean(voxel, *args, **kwargs))[1])
        lattice = dict(run=False, center_mm=(0.0, -20.0, 5.0), matrix=(6, 6), voxel_mm=24.0)
        mrsi = scan.mrsi(**lattice)
        first = np.asarray(mrsi.acquire(seed=5, npoints=64)[:])
        cells = len(rendered)
        assert cells > 0
        # the same subject again, and under another sampling on a lattice of its own: no render
        again = np.asarray(mrsi.acquire(seed=5, npoints=64)[:])
        scan.mrsi(sampling="elliptical", **lattice).acquire(seed=5, npoints=64)
        assert len(rendered) == cells and np.array_equal(first, again)
        # a file's data is its own: changed, it leaves the kept grid as it was
        first[...] = 0.0
        assert np.array_equal(np.asarray(mrsi.acquire(seed=5, npoints=64)[:]), again)
        # another subject, another readout, another lattice: each rendered anew
        mrsi.acquire(seed=6, npoints=64)
        mrsi.acquire(seed=6, npoints=32)
        scan.mrsi(**(lattice | dict(center_mm=(0.0, -20.0, 15.0)))).acquire(seed=6, npoints=32)
        assert len(rendered) == 4 * cells

    def test_coils_add_their_dimension(self, scan):
        coiled = VirtualScan(scan.brain, scan.scanner, scan.sequence, params=QUIET,
                             coils=CoilArray.ring(4))
        mrsi = coiled.mrsi(run=False, center_mm=(0.0, -20.0, 5.0), matrix=(3, 3), voxel_mm=20.0)
        data = mrsi.acquire(seed=3, npoints=64)
        assert data.shape == (3, 3, 1, 64, 4)
        assert data.dim_tags[0] == "DIM_COIL"

    def test_components_sum_to_the_acquisition(self, scan):
        # the second file of a training pair: the same seed, split on DIM_USER_0 into
        # the named components plus the noise, summing back to the acquisition;
        # quiet and with the drawn noise, plain and with coils, on a weighted lattice
        brain = scan.brain
        for params, coils in ((QUIET, None), (Params(), None), (Params(), CoilArray.ring(4))):
            noisy = VirtualScan(brain, scan.scanner, scan.sequence, params=params, coils=coils)
            mrsi = noisy.mrsi(run=False, center_mm=(0.0, -20.0, 5.0), matrix=(3, 3), voxel_mm=20.0,
                              weighting="hamming")
            whole = mrsi.acquire(seed=3, npoints=64)
            parts = mrsi.acquire_components(seed=3, npoints=64)
            names = parts.hdr_ext.to_dict()["SimulationComponents"]["names"]
            assert names[0] == "metabolites" and names[-1] == "noise" and "water" in names
            assert parts.shape == whole.shape + (len(names),)
            assert parts.dim_tags[:2] == ["DIM_COIL", "DIM_USER_0"]
            summed = np.asarray(parts[:]).sum(axis=-1)
            np.testing.assert_allclose(summed, np.asarray(whole[:]).reshape(summed.shape),
                                       atol=1e-5 * np.abs(summed).max())
            noise = np.asarray(parts[:])[..., -1]
            assert (np.abs(noise).max() == 0.0) == (params is QUIET)
            assert (parts.hdr_ext.to_dict()["SimulationGroundTruth"]
                    == whole.hdr_ext.to_dict()["SimulationGroundTruth"])


#**************************************************************************************************#
#                                        Class TestEncoding                                        #
#**************************************************************************************************#
#                                                                                                  #
# The k-space encoding imprints the real point spread function and preserves amplitudes.           #
#                                                                                                  #
#**************************************************************************************************#
class TestEncoding:

    #*************#
    #   helpers   #
    #*************#
    @staticmethod
    def point_brain(n=64, hot=(33, 33)):
        """A synthetic brain with tissue in exactly one 1 mm voxel, placed so it straddles
        two 2 mm source cells (its centre at 2.0 mm, spanning 1.5 to 2.5): an object off
        the acquired grid, which the k-space truncation therefore rings around. A cell
        aligned with the acquired grid would be its own point spread function."""
        gm = np.zeros((n, n, 3), dtype=np.float32)
        gm[hot[0], hot[1], 1] = 1.0
        affine = np.eye(4)
        affine[:3, 3] = (-(n / 2.0 - 1.0), -(n / 2.0 - 1.0), -1.0)
        return Brain.from_maps(gm=gm, wm=np.zeros_like(gm), csf=np.zeros_like(gm), affine=affine)

    def acquire_point(self, weighting):
        from mrsandbox import NoLipids, NoMM, NoWater

        brain = self.point_brain()
        scan = VirtualScan(brain, Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019),
                           params=QUIET, water=NoWater(), lipids=NoLipids(), mm=NoMM())
        mrsi = scan.mrsi(run=False, center_mm=(0.0, 0.0, 0.0), matrix=(8, 8), voxel_mm=4.0,
                         oversampling=2, weighting=weighting)
        data = mrsi.acquire(seed=3, npoints=32)
        return np.abs(np.asarray(data[:])[:, :, 0]).sum(axis=-1)

    #*************#
    #   the psf   #
    #*************#
    def test_a_point_source_bleeds_into_neighbours(self):
        power = self.acquire_point(weighting=None)
        centre = np.unravel_index(np.argmax(power), power.shape)
        assert centre == (4, 4)  # the hot voxel's acquired cell keeps the maximum
        neighbours = power[3, 4], power[5, 4], power[4, 3], power[4, 5]
        assert all(n > 0.01 * power[centre] for n in neighbours)  # Gibbs bleed exists

    def test_an_oversampled_lattice_sits_on_its_affine(self, scan):
        # a source filling the fine cells of one acquired cell is centred on that cell, so it
        # bleeds the same into the neighbours on either side
        mrsi = scan.mrsi(run=False, center_mm=(0.0, 0.0, 0.0), matrix=(8, 8), voxel_mm=4.0,
                         oversampling=2)
        source = np.zeros(mrsi.source_matrix + (1,), dtype=np.complex64)
        source[6:8, 6:8] = 1.0
        decoded = np.abs(mrsi._image(mrsi._kspace(source, None, 1, 1.0, 0), 1))[:, :, 0, 0]
        assert decoded[2, 3] == pytest.approx(decoded[4, 3], rel=1e-5)
        assert decoded[3, 2] == pytest.approx(decoded[3, 4], rel=1e-5)

    def test_hamming_suppresses_the_far_sidelobes(self):
        plain = self.acquire_point(weighting=None)
        hamming = self.acquire_point(weighting="hamming")
        # away from the main lobe the weighted PSF must sit well below the plain one
        far_plain = plain[0, 4] + plain[4, 0] + plain[7, 4] + plain[4, 7]
        far_hamming = hamming[0, 4] + hamming[4, 0] + hamming[7, 4] + hamming[4, 7]
        assert far_hamming < 0.5 * far_plain
        # and the main lobe broadens: nearest neighbours gain relative to the centre
        assert (hamming[3, 4] / hamming[4, 4]) > (plain[3, 4] / plain[4, 4])

    #**************************#
    #   dc-centred weighting   #
    #**************************#
    def test_hamming_preserves_a_uniform_object_exactly(self):
        from mrsandbox import NoLipids, NoMM, NoWater

        n = 64
        gm = np.ones((n, n, 3), dtype=np.float32)
        affine = np.eye(4)
        affine[:3, 3] = (-(n - 1) / 2.0, -(n - 1) / 2.0, -1.0)
        brain = Brain.from_maps(gm=gm, wm=np.zeros_like(gm), csf=np.zeros_like(gm),
                                affine=affine)
        scan = VirtualScan(brain, Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019),
                           params=QUIET, water=NoWater(), lipids=NoLipids(), mm=NoMM())
        kw = dict(center_mm=(0.0, 0.0, 0.0), matrix=(4, 4), voxel_mm=4.0)
        a = np.asarray(scan.mrsi(run=False, **kw).acquire(seed=3, npoints=16)[:])[:, :, 0]
        b = np.asarray(scan.mrsi(run=False, **kw, weighting="hamming").acquire(
            seed=3, npoints=16)[:])[:, :, 0]
        # a uniform object lives at DC alone, where the centred window is exactly one;
        # a window peaking between samples (numpy's) attenuates this by 4.6 percent
        np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-6 * np.abs(a).max())

    #*******************#
    #   explicit mask   #
    #*******************#
    def test_explicit_mask_reproduces_the_named_ellipse(self):
        from mrsandbox import NoLipids, NoMM, NoWater

        brain = self.point_brain()
        scan = VirtualScan(brain, Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019),
                           params=QUIET, water=NoWater(), lipids=NoLipids(), mm=NoMM())
        u = (np.arange(8) - 4) / 4.0
        mask = ((u[:, None] ** 2 + u[None, :] ** 2) <= 1.0 + 1e-9).astype(np.float32)
        kw = dict(center_mm=(0.0, 0.0, 0.0), matrix=(8, 8), voxel_mm=4.0, oversampling=2)
        named = scan.mrsi(run=False, **kw, sampling="elliptical").acquire(seed=3, npoints=32)
        custom = scan.mrsi(run=False, **kw, sampling=mask).acquire(seed=3, npoints=32)
        np.testing.assert_array_equal(np.asarray(custom[:]), np.asarray(named[:]))
        assert custom.hdr_ext.to_dict()["SimulationGrid"]["sampling"] == mask.tolist()

    #*************************#
    #   elliptical sampling   #
    #*************************#
    def test_elliptical_sampling_never_measures_the_corners(self):
        from mrsandbox import NoLipids, NoMM, NoWater

        brain = self.point_brain()
        scan = VirtualScan(brain, Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019),
                           params=QUIET, water=NoWater(), lipids=NoLipids(), mm=NoMM())
        volumes = {}
        for sampling in (None, "elliptical"):
            mrsi = scan.mrsi(run=False, center_mm=(0.0, 0.0, 0.0), matrix=(8, 8), voxel_mm=4.0,
                             oversampling=2, sampling=sampling)
            data = mrsi.acquire(seed=3, npoints=32)
            assert data.hdr_ext.to_dict()["SimulationGrid"]["sampling"] == sampling
            volumes[sampling] = np.asarray(data[:])[:, :, 0]
        k_full = np.fft.fftshift(np.fft.fft2(volumes[None], axes=(0, 1)), axes=(0, 1))
        k_ell = np.fft.fftshift(np.fft.fft2(volumes["elliptical"], axes=(0, 1)), axes=(0, 1))
        scale = np.abs(k_full[4, 4]).max()
        assert np.abs(k_full[0, 0]).max() > 1e-3 * scale  # full sampling measures the corner
        assert np.abs(k_ell[0, 0]).max() < 1e-6 * scale  # elliptical never does
        assert np.abs(k_ell[0, 4]).max() > 1e-3 * scale  # the axis edge stays measured

    #*******************#
    #   normalization   #
    #*******************#
    def test_ideal_and_encoded_agree_deep_inside_the_brain(self, scan):
        ideal = scan.mrsi(run=False, center_mm=(0.0, -20.0, 5.0), matrix=(4, 4), voxel_mm=16.0)
        encoded = scan.mrsi(run=False, center_mm=(0.0, -20.0, 5.0), matrix=(4, 4), voxel_mm=16.0,
                            oversampling=2)
        elliptical = scan.mrsi(center_mm=(0.0, -20.0, 5.0), matrix=(4, 4), voxel_mm=16.0,
                               oversampling=2, sampling="elliptical", run=False)
        # a central 4x4 patch deep in the brain is nearly uniform, so encoding at twice
        # the source resolution must reproduce the ideal amplitudes closely; dropping
        # the k corners barely moves a smooth object (Maudsley's argument); how uniform the
        # patch is goes with the drawn tissue water, so five draws, the median
        encoded_off, elliptical_off = [], []
        for seed in range(3, 8):
            a, b, c = (np.abs(np.asarray(grid.acquire(seed=seed, npoints=32)[:])[:, :, 0])
                       .sum(axis=-1) for grid in (ideal, encoded, elliptical))
            encoded_off.append(np.abs(a - b).max() / a.max())
            elliptical_off.append(np.abs(a - c).max() / a.max())
        assert np.median(encoded_off) < 0.15 and np.median(elliptical_off) < 0.15


#**************************************************************************************************#
#                                      Class TestSliceProfile                                      #
#**************************************************************************************************#
#                                                                                                  #
# The z profile weights sub-slab signals: an all-ones profile is the box, a soft profile keeps     #
# its mean excitation, and the weights select what the slab sees along z.                          #
#                                                                                                  #
#**************************************************************************************************#
class TestSliceProfile:

    #*************#
    #   helpers   #
    #*************#
    @staticmethod
    def synthetic_scan(gm):
        from mrsandbox import NoLipids, NoMM, NoWater

        n = gm.shape[0]
        affine = np.eye(4)
        affine[:3, 3] = (-(n - 1) / 2.0, -(n - 1) / 2.0, -(gm.shape[2] - 1) / 2.0)
        brain = Brain.from_maps(gm=gm, wm=np.zeros_like(gm), csf=np.zeros_like(gm),
                                affine=affine)
        return VirtualScan(brain, Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019),
                           params=QUIET, water=NoWater(), lipids=NoLipids(), mm=NoMM())

    #***********************#
    #   box and mean gate   #
    #***********************#
    def test_flat_profile_is_the_box_and_gaussian_keeps_its_mean(self):
        scan = self.synthetic_scan(np.ones((64, 64, 9), dtype=np.float32))
        kw = dict(center_mm=(0.0, 0.0, 0.0), matrix=(2, 2), voxel_mm=4.0)
        box = np.asarray(scan.mrsi(run=False, **kw).acquire(seed=3, npoints=32)[:])[:, :, 0]
        flat = np.asarray(scan.mrsi(run=False, **kw, profile=np.ones(3)).acquire(
            seed=3, npoints=32)[:])[:, :, 0]
        np.testing.assert_allclose(flat, box, rtol=1e-5, atol=1e-6 * np.abs(box).max())
        soft = scan.mrsi(run=False, **kw, profile="gaussian")
        data = soft.acquire(seed=3, npoints=32)
        gaussian = np.asarray(data[:])[:, :, 0]
        # every sub-slab of a uniform object is identical, so the soft slab keeps
        # exactly the mean excitation of its profile: the signal a soft pulse loses
        np.testing.assert_allclose(gaussian, soft.profile.mean() * box, rtol=1e-4,
                                   atol=1e-6 * np.abs(box).max())
        assert data.hdr_ext.to_dict()["SimulationGrid"]["profile"] == soft.profile.tolist()

    #*****************#
    #   z selection   #
    #*****************#
    def test_profile_selects_what_the_slab_sees_along_z(self):
        gm = np.zeros((16, 16, 9), dtype=np.float32)
        gm[:, :, 6:] = 1.0  # tissue only above the slab centre
        scan = self.synthetic_scan(gm)
        kw = dict(center_mm=(0.0, 0.0, 0.0), matrix=(2, 2), voxel_mm=4.0, thickness_mm=6.0)
        bottom = np.asarray(scan.mrsi(run=False, **kw, profile=[1.0, 0.0, 0.0])
                            .acquire(seed=3, npoints=32)[:])[:, :, 0]
        top = np.asarray(scan.mrsi(run=False, **kw, profile=[0.0, 0.0, 1.0])
                         .acquire(seed=3, npoints=32)[:])[:, :, 0]
        assert np.abs(top).max() > 0.0  # the upper sub-slab reaches the tissue
        assert np.abs(bottom).max() < 1e-12 * np.abs(top).max()  # the lower never does


#**************************************************************************************************#
#                                  Class TestAcquisitionWeighting                                  #
#**************************************************************************************************#
#                                                                                                  #
# Acquisition-weighted averaging: quantized per-encode counts weight the signal, weak encodes      #
# drop out, and averaging buys the square root noise gain.                                         #
#                                                                                                  #
#**************************************************************************************************#
class TestAcquisitionWeighting:

    #*********************#
    #   realized counts   #
    #*********************#
    def test_realized_counts_weight_the_signal_and_the_header(self):
        scan = TestSliceProfile.synthetic_scan(np.ones((64, 64, 9), dtype=np.float32))
        kw = dict(center_mm=(0.0, 0.0, 0.0), matrix=(8, 8), voxel_mm=2.0)
        plain = scan.mrsi(run=False, **kw)
        weighted = scan.mrsi(run=False, **kw, weighting="hamming", averages=8)
        for bad in ("four", 0, 2.5):  # non-numeric included: always the stated error
            with pytest.raises(ValueError, match="positive integer"):
                scan.mrsi(run=False, **kw, averages=bad)
        counts = weighted._averages_map()
        assert counts[4, 4] == 8  # the k-space centre gets the full count
        assert counts[0, 0] == 0  # the hamming corner rounds to unmeasured
        np.testing.assert_array_equal(counts, np.rint(8.0 * weighted._weight_map()).astype(int))
        a = np.asarray(plain.acquire(seed=3, npoints=16)[:])[:, :, 0]
        acquired = weighted.acquire(seed=3, npoints=16)
        b = np.asarray(acquired[:])[:, :, 0]
        # a uniform object lives at DC alone, where the count normalization is one
        np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-6 * np.abs(a).max())
        grid = acquired.hdr_ext.to_dict()["SimulationGrid"]
        assert grid["averages"] == 8
        assert grid["transients"] == int(counts.sum()) == int(np.sum(counts))

    #******************#
    #   the snr gain   #
    #******************#
    def test_averaging_buys_the_square_root_noise_gain(self):
        from mrsandbox import NoLipids, NoMM, NoWater

        gm = np.zeros((16, 16, 3), dtype=np.float32)
        affine = np.eye(4)
        affine[:3, 3] = (-7.5, -7.5, -1.0)
        brain = Brain.from_maps(gm=gm, wm=np.zeros_like(gm), csf=np.zeros_like(gm),
                                affine=affine)
        scan = VirtualScan(brain, Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019),
                           params=Params(noise=dict(sigma=2.0)), water=NoWater(),
                           lipids=NoLipids(), mm=NoMM())
        kw = dict(center_mm=(0.0, 0.0, 0.0), matrix=(2, 2), voxel_mm=4.0)
        single = np.asarray(scan.mrsi(run=False, **kw, averages=1).acquire(seed=3, npoints=256)[:])
        four = np.asarray(scan.mrsi(run=False, **kw, averages=4).acquire(seed=5, npoints=256)[:])
        # the drawn sigma scaled to the acquired cell (a 4 mm cube is 0.064 mL against the 8 mL
        # reference) is one excitation's; the reconstruction averages the four encodes' noise
        # (a voxel holds sigma over the root of their number), and four transients halve it again
        from mrsandbox.scan.voxel import noise_scale

        sigma = 2.0 * noise_scale(0.064, 3.0, 1.0 / 4000.0)
        assert abs(np.std(single.real) - sigma / 2.0) < 0.1 * sigma / 2.0
        assert abs(np.std(four.real) - sigma / 4.0) < 0.05 * sigma / 4.0


#**************************************************************************************************#
#                                         Class TestSlab3D                                         #
#**************************************************************************************************#
#                                                                                                  #
# The 3D slab: partitions resolve z, the sampling ellipsoid and 3D weighting extend over kz, and   #
# the profile weights the partitions.                                                              #
#                                                                                                  #
#**************************************************************************************************#
class TestSlab3D:

    #****************#
    #   z resolved   #
    #****************#
    def test_partitions_resolve_the_z_axis(self):
        gm = np.zeros((16, 16, 9), dtype=np.float32)
        gm[:, :, 6:] = 1.0  # tissue only in the upper third of the maps
        scan = TestSliceProfile.synthetic_scan(gm)
        mrsi = scan.mrsi(run=False, center_mm=(0.0, 0.0, 0.0), matrix=(2, 2, 3), voxel_mm=4.0,
                         thickness_mm=2.0)
        data = mrsi.acquire(seed=3, npoints=16)
        assert data.shape == (2, 2, 3, 16, 1)
        assert data.hdr_ext.to_dict()["SimulationGrid"]["matrix"] == [2, 2, 3]
        assert mrsi.position(0, 0, 0)[2] == -2.0 and mrsi.position(0, 0, 2)[2] == 2.0
        assert np.allclose(np.diag(mrsi.affine)[:3], (4.0, 4.0, 2.0))
        power = np.abs(np.asarray(data[:])).sum(axis=(0, 1, 3))
        assert power[2] > 0.0  # the top partition reaches the tissue
        assert power[0] < 1e-12 * power[2]  # the bottom partition never does

    #*******************#
    #   the ellipsoid   #
    #*******************#
    def test_spherical_sampling_and_3d_weighting(self):
        scan = TestSliceProfile.synthetic_scan(np.ones((64, 64, 9), dtype=np.float32))
        kw = dict(center_mm=(0.0, 0.0, 0.0), matrix=(2, 2, 4), voxel_mm=4.0,
                  thickness_mm=1.0)
        mask = scan.mrsi(run=False, **kw, sampling="elliptical")._sampling_mask()
        assert mask.shape == (2, 2, 4)
        assert mask[0, 0, 0] == 0.0  # the ellipsoid corner is never measured
        assert mask[0, 1, 2] == 1.0  # the axis edge stays measured
        # a uniform object lives at DC alone, where every 3D map normalizes to one
        plain = np.asarray(scan.mrsi(run=False, **kw).acquire(seed=3, npoints=8)[:])
        soft = np.asarray(scan.mrsi(run=False, **kw, weighting="hamming", averages=8)
                          .acquire(seed=3, npoints=8)[:])
        np.testing.assert_allclose(soft, plain, rtol=1e-4, atol=1e-6 * np.abs(plain).max())

    #***********************#
    #   partition profile   #
    #***********************#
    def test_profile_weights_the_partitions(self):
        scan = TestSliceProfile.synthetic_scan(np.ones((64, 64, 9), dtype=np.float32))
        kw = dict(center_mm=(0.0, 0.0, 0.0), matrix=(2, 2, 3), voxel_mm=4.0,
                  thickness_mm=1.0)
        box = np.asarray(scan.mrsi(run=False, **kw).acquire(seed=3, npoints=8)[:])
        shaped = scan.mrsi(run=False, **kw, profile="gaussian")
        assert shaped.profile.size == 3  # sampled at the partition centres
        data = np.asarray(shaped.acquire(seed=3, npoints=8)[:])
        for l in range(3):  # a uniform object realizes the profile weight exactly
            np.testing.assert_allclose(data[:, :, l], shaped.profile[l] * box[:, :, l],
                                       rtol=1e-4, atol=1e-6 * np.abs(box).max())
        with pytest.raises(ValueError, match="per partition"):
            scan.mrsi(run=False, **kw, profile=np.ones(5))


#**************************************************************************************************#
#                                       Class TestTrajectory                                       #
#**************************************************************************************************#
#                                                                                                  #
# The EPSI readout: k lines sampled at their visit times, so the flyback clock shift is exact      #
# and the bidirectional odd-even ghost emerges at half the spectral width.                         #
#                                                                                                  #
#**************************************************************************************************#
class TestTrajectory:

    #*************#
    #   helpers   #
    #*************#
    @staticmethod
    def singlet_scan():
        from mrsandbox import NoLipids, NoMM, NoWater

        gm = np.ones((64, 64, 9), dtype=np.float32)
        affine = np.eye(4)
        affine[:3, 3] = (-31.5, -31.5, -4.0)
        brain = Brain.from_maps(gm=gm, wm=np.zeros_like(gm), csf=np.zeros_like(gm),
                                affine=affine)
        conc = {name: 0.0 for name in VirtualScan.default_params().conc}
        conc["sIns"] = 5.0  # the scyllo-inositol singlet: one exponential line
        params = QUIET | Params(conc=conc)
        from mrsandbox import NoDownfield

        return VirtualScan(brain, Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019),
                           params=params, water=NoWater(), lipids=NoLipids(), mm=NoMM(),
                           downfield=NoDownfield())

    def acquired(self, scan, npoints=64, **kw):
        data = scan.mrsi(run=False, limits=False, center_mm=(0.0, 0.0, 0.0), matrix=(4, 4),
                         voxel_mm=4.0, **kw)
        # back in the engine's frame (0 ppm on the carrier), where the singlet falls on a bin and
        # its ghost half the band away
        turn = np.exp(2j * np.pi * 4.65 * 3.0 * 42.5774785 * np.arange(npoints) / 4000.0)
        return data, np.asarray(data.acquire(seed=3, npoints=npoints)[:])[:, :, 0] * turn

    #*********************#
    #   the exact clock   #
    #*********************#
    def test_flyback_shifts_the_sampling_clock_exactly(self):
        scan = self.singlet_scan()
        _, csi = self.acquired(scan)
        mrsi, epsi = self.acquired(scan, trajectory="epsi")
        # a uniform single-line object lives at kx DC, visited mid sweep: every voxel
        # FID is the CSI one advanced by that visit time, one constant complex factor
        # for a single exponential line
        ratio = epsi[2, 2] / csi[2, 2]
        assert np.std(ratio) < 1e-3 * np.abs(np.mean(ratio))
        assert abs(np.angle(np.mean(ratio))) > 0.05  # the line is genuinely off DC
        grid = mrsi.acquire(seed=3, npoints=8).hdr_ext.to_dict()["SimulationGrid"]
        assert grid["trajectory"] == "epsi"
        assert grid["visit_order"] == [0, 1, 2, 3] == grid["visit_order_odd"]

    #***************#
    #   the ghost   #
    #***************#
    def test_bidirectional_ghosts_at_half_the_bandwidth(self):
        scan = self.singlet_scan()
        _, flyback = self.acquired(scan, trajectory="epsi")
        _, bidirectional = self.acquired(scan, trajectory="epsi-bidirectional")
        fly = np.abs(np.fft.fft(flyback[2, 2]))
        bid = np.abs(np.fft.fft(bidirectional[2, 2]))
        peak = int(np.argmax(fly))
        ghost = (peak + 32) % 64  # half the spectral width away
        assert bid[peak] > bid[ghost]  # the main line still dominates
        assert bid[ghost] > 10.0 * fly[ghost]  # the odd-even ghost is bidirectional only

    #****************#
    #   odd sweeps   #
    #****************#
    def test_odd_sweeps_carry_their_own_gain_phase_and_delay(self):
        # the decode is linear per spectral period: a gain and a phase on the odd
        # sweeps multiply the odd FID points and leave the even ones, a delay reads
        # their samples off place, and the ghost at half the width grows
        scan = self.singlet_scan()
        _, plain = self.acquired(scan, trajectory="epsi-bidirectional")
        mrsi, off = self.acquired(scan, trajectory="epsi-bidirectional",
                                  odd_sweeps=dict(gain=0.9, phase_deg=40.0))
        np.testing.assert_array_equal(off[..., 0::2], plain[..., 0::2])
        np.testing.assert_allclose(off[..., 1::2],
                                   0.9 * np.exp(1j * np.radians(40.0)) * plain[..., 1::2],
                                   atol=1e-5 * np.abs(plain).max())
        peak = int(np.argmax(np.abs(np.fft.fft(plain[2, 2]))))
        ghost = (peak + 32) % 64
        assert np.abs(np.fft.fft(off[2, 2]))[ghost] > 2.0 * np.abs(np.fft.fft(plain[2, 2]))[ghost]
        assert mrsi.acquire(seed=3, npoints=8).hdr_ext["SimulationGrid"]["odd_sweeps"] == {
            "delay_s": 0.0, "gain": 0.9, "phase_deg": 40.0}
        # a delay of half a k step (the k step takes dwell / nx here)
        _, late = self.acquired(scan, trajectory="epsi-bidirectional",
                                odd_sweeps=dict(delay_s=0.5 * (1.0 / 4000.0) / 4))
        np.testing.assert_array_equal(late[..., 0::2], plain[..., 0::2])
        # every sample of an odd sweep holds the cells, as they are at its own time, half a
        # step short of its nominal place, about the lattice's centre
        still = dict(center_mm=(0.0, 0.0, 0.0), matrix=(4, 4), voxel_mm=4.0, run=False)
        raw = scan.mrsi(**still, limits=False, trajectory="epsi-bidirectional",
                        odd_sweeps=dict(delay_s=0.5 * (1.0 / 4000.0) / 4)).acquire_raw(
            seed=3, npoints=8)
        cells = np.asarray(scan.mrsi(**still).acquire(seed=3, npoints=32,
                                                     dwell_s=(1.0 / 4000.0) / 4)[:])
        cells = cells.reshape(16, 32) * np.exp(2j * np.pi * 4.65 * 3.0 * 42.5774785 * raw.t_s)
        places = 0.004 * np.stack(np.meshgrid(np.arange(4) - 1.5, np.arange(4) - 1.5,
                                              indexing="ij"), axis=-1).reshape(16, 2)
        k = raw.k_per_m.copy()
        k[:, (np.arange(32) // 4) % 2 == 1, 0] -= 0.5 / (4 * 0.004)
        want = np.einsum("eic,ci->ei", np.exp(-2j * np.pi * (k @ places.T)), cells)
        np.testing.assert_allclose(raw.data[..., 0], want, atol=1e-5 * np.abs(want).max())
        with pytest.raises(ValueError):
            scan.mrsi(matrix=(4, 4), voxel_mm=4.0, trajectory="epsi", odd_sweeps=dict(gain=0.9))

    #********************#
    #   finite flyback   #
    #********************#
    def test_finite_flyback_keeps_the_clock_identity(self):
        # the visits compress into dwell - dead: the uniform singlet still lives at
        # kx DC with one constant advance, and the realized dead time is quantized
        # to fine samples and recorded
        scan = self.singlet_scan()
        _, csi = self.acquired(scan)
        mrsi, epsi = self.acquired(scan, trajectory="epsi", dead_time_s=0.5e-4)
        ratio = epsi[2, 2] / csi[2, 2]
        assert np.std(ratio) < 1e-3 * np.abs(np.mean(ratio))
        grid = mrsi.acquire(seed=3, npoints=8).hdr_ext.to_dict()["SimulationGrid"]
        # dwell 2.5e-4, nx 4: n_dead = round(0.5e-4 * 4 / 2e-4) = 1 fine sample
        assert abs(grid["dead_time_s"] - 2.5e-4 / 5.0) < 1e-12

    def test_dead_time_compresses_the_sweep_and_shrinks_the_ghost(self):
        # the spectral dwell is fixed, so a turnaround dead time compresses the nx
        # visits into dwell - dead: the odd-even visit offsets and with them the
        # ghost shrink, while the ghost still dwarfs the flyback residue
        scan = self.singlet_scan()
        _, flyback = self.acquired(scan, trajectory="epsi")
        _, tight = self.acquired(scan, trajectory="epsi-bidirectional")
        _, loose = self.acquired(scan, trajectory="epsi-bidirectional", dead_time_s=0.5e-4)
        peak = int(np.argmax(np.abs(np.fft.fft(tight[2, 2]))))
        ghost = (peak + 32) % 64
        assert np.abs(np.fft.fft(loose[2, 2]))[ghost] < np.abs(np.fft.fft(tight[2, 2]))[ghost]
        assert (np.abs(np.fft.fft(loose[2, 2]))[ghost]
                > 5.0 * np.abs(np.fft.fft(flyback[2, 2]))[ghost])

    #*****************#
    #   slab sweeps   #
    #*****************#
    def test_slab_partitions_resolve_under_epsi(self):
        gm = np.zeros((16, 16, 9), dtype=np.float32)
        gm[:, :, 6:] = 1.0  # tissue only in the upper third of the maps
        scan = TestSliceProfile.synthetic_scan(gm)
        mrsi = scan.mrsi(run=False, center_mm=(0.0, 0.0, 0.0), matrix=(2, 2, 3), voxel_mm=4.0,
                         thickness_mm=2.0, trajectory="epsi", limits=False)
        data = mrsi.acquire(seed=3, npoints=16)
        assert data.shape == (2, 2, 3, 16, 1)
        power = np.abs(np.asarray(data[:])).sum(axis=(0, 1, 3))
        assert power[2] > 0.0  # the top partition reaches the tissue
        # kz still resolves under EPSI: only float32 FFT round-trip noise leaks (the
        # CSI slab takes its identity shortcut and lands at exactly zero instead)
        assert power[0] < 1e-6 * power[2]

    #*****************#
    #   composition   #
    #*****************#
    def test_trajectory_rejects_the_csi_knobs(self):
        scan = self.singlet_scan()
        kw = dict(center_mm=(0.0, 0.0, 0.0), matrix=(4, 4), voxel_mm=4.0)
        for bad in (dict(weighting="hamming"), dict(oversampling=2), dict(averages=4),
                    dict(sampling="elliptical")):
            with pytest.raises(ValueError, match="conventional CSI"):
                scan.mrsi(run=False, **kw, trajectory="epsi", **bad)
        with pytest.raises(ValueError, match="needs a trajectory"):
            scan.mrsi(run=False, **kw, dead_time_s=1e-5)
        with pytest.raises(ValueError, match="below the spectral dwell"):
            scan.mrsi(**kw, trajectory="epsi", dead_time_s=1.0).acquire(seed=3, npoints=8)


#**************************************************************************************************#
#                                       Class TestNonuniform                                       #
#**************************************************************************************************#
#                                                                                                  #
# Augmentrum trajectories: rosettes and rings read the sources at their visit times through the    #
# gridding NUFFT, the reconstruction keeps a uniform object and places a point source.             #
#                                                                                                  #
#**************************************************************************************************#
@pytest.mark.skipif(importlib.util.find_spec("augmentrum") is None,
                    reason="Augmentrum not installed (mrsandbox[augment])")
class TestNonuniform:

    #******************#
    #   uniform gate   #
    #******************#
    def test_rosette_keeps_a_uniform_singlet_object(self):
        # every rosette shot starts at DC, so a uniform single-line object is read at
        # slot zero of every period: the reconstruction is the CSI slice up to the
        # gridding of the padded field of view, uniform across the grid
        scan = TestTrajectory.singlet_scan()
        _, csi = TestTrajectory().acquired(scan)
        mrsi, rosette = TestTrajectory().acquired(
            scan, trajectory="rosette_2d",
            trajectory_params=dict(n_shots=4, samples_per_shot=64))
        ratio = np.abs(rosette).sum(axis=-1) / np.abs(csi).sum(axis=-1)
        assert abs(ratio.mean() - 1.0) < 0.1  # the stated scalar gain normalization
        assert ratio.std() < 0.1 * ratio.mean()
        # the line sits where CSI puts it
        for spectrum in (np.abs(np.fft.fft(csi[2, 2])), np.abs(np.fft.fft(rosette[2, 2]))):
            assert np.argmax(spectrum) == np.argmax(np.abs(np.fft.fft(csi[1, 1])))
        grid = mrsi.acquire(seed=3, npoints=8).hdr_ext.to_dict()["SimulationGrid"]
        assert grid["trajectory"] == "rosette_2d" and grid["shots"] == 4
        assert grid["samples_per_shot"] == 64 and "visit_order" not in grid
        assert grid["trajectory_params"] == {"n_shots": 4, "samples_per_shot": 64}

    #******************#
    #   point source   #
    #******************#
    def test_rings_place_a_point_source(self):
        from mrsandbox import NoLipids, NoMM, NoWater

        brain = TestEncoding.point_brain()  # the hot cell lies in source cell (4, 4)
        scan = VirtualScan(brain, Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019),
                           params=QUIET, water=NoWater(), lipids=NoLipids(), mm=NoMM())
        mrsi = scan.mrsi(run=False, center_mm=(0.0, 0.0, 0.0), matrix=(8, 8), voxel_mm=4.0,
                         trajectory="concentric_rings_2d", limits=False,
                         trajectory_params=dict(n_rings=4, samples_per_ring=48))
        power = np.abs(np.asarray(mrsi.acquire(seed=3, npoints=32)[:])[:, :, 0]).sum(axis=-1)
        assert np.unravel_index(np.argmax(power), power.shape) == (4, 4)
        assert power[4, 4] > 3.0 * np.sort(power.ravel())[-2]  # the peak stands clear

    #******************#
    #   closed paths   #
    #******************#
    def test_a_closed_path_runs_on_from_period_to_period(self):
        # sixteen samples around every ring, the last a step short of the first
        scan = TestTrajectory.singlet_scan()
        rings = scan.mrsi(matrix=(4, 4), voxel_mm=4.0, trajectory="concentric_rings_2d",
                          trajectory_params=dict(n_rings=2, samples_per_ring=16))
        assert rings.shots.shape == (2, 16, 2)
        steps = np.linalg.norm(np.diff(rings.shots, axis=1, append=rings.shots[:, :1]), axis=-1)
        np.testing.assert_allclose(steps, steps[:, :1] * np.ones(16), rtol=1e-5)
        radii = np.linalg.norm(rings.shots, axis=-1)
        np.testing.assert_allclose(radii, radii[:, :1] * np.ones(16), rtol=1e-5)
        assert radii[1, 0] == pytest.approx(0.5)  # the outer ring at the edge of k

    #****************#
    #   the guards   #
    #****************#
    def test_unequal_shots_are_refused(self):
        scan = TestTrajectory.singlet_scan()
        with pytest.raises(ValueError, match="same sample count"):
            scan.mrsi(run=False, matrix=(4, 4), voxel_mm=4.0, trajectory="concentric_rings_2d")
        with pytest.raises(ValueError, match="trajectory_params"):
            scan.mrsi(run=False, matrix=(4, 4), voxel_mm=4.0, trajectory="epsi",
                      trajectory_params=dict(n_shots=2))
        with pytest.raises(ValueError, match="Unknown trajectory"):
            scan.mrsi(run=False, matrix=(4, 4), voxel_mm=4.0, trajectory="helix_2d")


#**************************************************************************************************#
#                                           Class TestRaw                                          #
#**************************************************************************************************#
#                                                                                                  #
# The raw output: k-space per excitation at its stated places, reconstructing to the acquisition,  #
# its noise drawn per sample.                                                                      #
#                                                                                                  #
#**************************************************************************************************#
class TestRaw:
    ROSETTE = dict(trajectory="rosette_2d", limits=False,
                   trajectory_params=dict(n_shots=6, samples_per_shot=48))
    SAMPLERS = [
        dict(),
        dict(oversampling=2, sampling="elliptical", weighting="hamming"),
        dict(weighting="hamming", averages=8),
        dict(trajectory="epsi-bidirectional", dead_time_s=0.5e-4,
             odd_sweeps=dict(gain=0.9, phase_deg=40.0, delay_s=2e-6)),
        pytest.param(ROSETTE, marks=pytest.mark.skipif(
            importlib.util.find_spec("augmentrum") is None,
            reason="Augmentrum not installed (mrsandbox[augment])")),
    ]

    #********************#
    #   the round trip   #
    #********************#
    @pytest.mark.parametrize("kw", SAMPLERS)
    def test_a_noiseless_raw_reconstructs_to_the_acquisition(self, scan, kw):
        coiled = VirtualScan(scan.brain, scan.scanner, scan.sequence, params=QUIET,
                             coils=CoilArray.ring(3))
        for subject, matrix in ((scan, (6, 4)), (scan, (5, 4, 3)), (coiled, (6, 4))):
            mrsi = subject.mrsi(center_mm=(0.0, -20.0, 5.0), matrix=matrix, voxel_mm=20.0,
                                thickness_mm=None if len(matrix) == 2 else 10.0, run=False, **kw)
            acquired = mrsi.acquire(seed=7, npoints=16)
            raw = mrsi.acquire_raw(seed=7, npoints=16)
            back = mrsi.reconstruct(raw)
            assert back.shape == acquired.shape
            assert back.hdr_ext.to_dict() == acquired.hdr_ext.to_dict()
            a, b = np.asarray(acquired[:]), np.asarray(back[:])
            np.testing.assert_allclose(b, a, atol=1e-5 * np.abs(a).max())
            excitations, samples, channels = raw.data.shape
            assert channels == (3 if subject is coiled else 1)
            assert raw.k_per_m.shape == (excitations, samples, len(matrix))
            assert raw.t_s.shape == (samples,) and raw.dwell_s == 1.0 / 4000.0

    #****************#
    #   the places   #
    #****************#
    @pytest.mark.parametrize("kw, rtol", [
        (dict(), 1e-5), (dict(trajectory="epsi-bidirectional"), 1e-5),
        pytest.param(ROSETTE, 1e-2, marks=pytest.mark.skipif(
            importlib.util.find_spec("augmentrum") is None,
            reason="Augmentrum not installed (mrsandbox[augment])"))])
    def test_a_sample_is_the_sum_over_the_cells_at_its_place(self, scan, kw, rtol):
        # the first sample of every excitation is read at the first spectral point, where the
        # cells hold what the bare lattice acquires: their sum under exp(-2 pi i k r), r each
        # cell's place from the lattice's centre
        for matrix in ((6, 4), (5, 4, 3)):
            geometry = dict(center_mm=(0.0, -20.0, 5.0), matrix=matrix, voxel_mm=20.0,
                            thickness_mm=None if len(matrix) == 2 else 10.0, run=False)
            cells = np.asarray(scan.mrsi(**geometry).acquire(seed=7, npoints=4)[:])[:, :, :, 0]
            raw = scan.mrsi(**geometry, **kw).acquire_raw(seed=7, npoints=4)
            pitch = np.array([0.020, 0.020, 0.010][:len(matrix)])
            places = np.stack(np.meshgrid(*[np.arange(n) - (n - 1) / 2.0 for n in matrix],
                                          indexing="ij"), axis=-1).reshape(-1, len(matrix)) * pitch
            want = np.exp(-2j * np.pi * (raw.k_per_m[:, 0] @ places.T)) @ cells.reshape(-1)
            assert raw.t_s[0] == 0.0
            np.testing.assert_allclose(raw.data[:, 0, 0], want, atol=rtol * np.abs(want).max())

    def test_the_rows_follow_the_readout(self, scan):
        kw = dict(center_mm=(0.0, -20.0, 5.0), matrix=(6, 4), voxel_mm=20.0)
        step = 1.0 / (6 * 0.020)  # one k step along x, in cycles per metre
        # phase encoding: one FID per measured encode, held at its place
        csi = scan.mrsi(run=False, **kw, sampling="elliptical")
        raw = csi.acquire_raw(seed=7, npoints=8)
        assert len(raw.data) == int(csi._sampling_mask().sum()) < 24
        assert np.all(raw.k_per_m == raw.k_per_m[:, :1])
        np.testing.assert_allclose(raw.t_s, np.arange(8) / 4000.0)
        np.testing.assert_allclose(np.unique(raw.k_per_m[..., 0]), (np.arange(6) - 3) * step)
        # EPSI: one train per ky line, the sweeps alternating, the dead time unread
        epsi = scan.mrsi(run=False, **kw, trajectory="epsi-bidirectional", dead_time_s=0.5e-4)
        raw = epsi.acquire_raw(seed=7, npoints=8)
        assert raw.data.shape == (4, 8 * 6, 1)
        up = (np.arange(6) - 3) * step
        np.testing.assert_allclose(raw.k_per_m[0, :12, 0], np.concatenate([up, up[::-1]]))
        assert np.all(raw.k_per_m[..., 1] == raw.k_per_m[:, :1, 1])
        dead = raw.header.to_dict()["SimulationGrid"]["dead_time_s"]
        fine = (1.0 / 4000.0 - dead) / 6
        np.testing.assert_allclose(raw.t_s[:6], np.arange(6) * fine)
        np.testing.assert_allclose(raw.t_s[6], 1.0 / 4000.0)

    #***************#
    #   the noise   #
    #***************#
    def test_the_noise_is_drawn_per_sample_at_the_readouts_bandwidth(self):
        from mrsandbox import NoLipids, NoMM, NoWater
        from mrsandbox.scan.voxel import noise_scale

        gm = np.zeros((16, 16, 3), dtype=np.float32)
        affine = np.eye(4)
        affine[:3, 3] = (-7.5, -7.5, -1.0)
        brain = Brain.from_maps(gm=gm, wm=np.zeros_like(gm), csf=np.zeros_like(gm),
                                affine=affine)
        scan = VirtualScan(brain, Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019),
                           params=Params(noise=dict(sigma=2.0)), water=NoWater(),
                           lipids=NoLipids(), mm=NoMM())
        sigma = 2.0 * noise_scale(0.064, 3.0, 1.0 / 4000.0)  # one excitation's, per FID point

        def levels(**kw):
            mrsi = scan.mrsi(center_mm=(0.0, 0.0, 0.0), matrix=(4, 4), voxel_mm=4.0, run=False,
                             limits=False, **kw)
            raw = mrsi.acquire_raw(seed=3, npoints=512)
            acquired = np.asarray(mrsi.acquire(seed=3, npoints=512)[:])
            # one draw serves both: the acquisition is the raw's standard reconstruction
            np.testing.assert_allclose(np.asarray(mrsi.reconstruct(raw)[:]), acquired,
                                       atol=1e-5 * np.abs(acquired).max())
            return np.std(raw.data.real) / sigma, np.std(acquired.real) / sigma

        # an encode's FID holds one excitation's noise and the sixteen encodes average in a
        # voxel; a train reads four samples per spectral dwell, five with the dead time, at that
        # many times the band, and its four lines average
        assert levels() == pytest.approx((1.0, 0.25), rel=0.05)
        assert levels(trajectory="epsi") == pytest.approx((2.0, 0.5), rel=0.05)
        assert levels(trajectory="epsi", dead_time_s=0.5e-4) == pytest.approx(
            (np.sqrt(5.0), 0.5 * np.sqrt(5.0 / 4.0)), rel=0.05)
        # under averages an encode sums its transients over the centre's count
        assert levels(averages=4) == pytest.approx((0.5, 0.125), rel=0.05)
        # a weighting without averages filters the noise with the signal, by the window's rms
        window = 0.54 + 0.46 * np.cos(np.pi * (np.arange(4) - 2) / 2.0)
        assert levels(weighting="hamming") == pytest.approx(
            (1.0, 0.25 * np.mean(window ** 2)), rel=0.05)
        if importlib.util.find_spec("augmentrum") is not None:
            # a rosette's density compensation costs noise over its four shots' average
            sample, voxel = levels(trajectory="rosette_2d",
                                   trajectory_params=dict(n_shots=4, samples_per_shot=64))
            assert sample == pytest.approx(8.0, rel=0.05) and 1.05 < voxel / 0.5 < 1.3


#**************************************************************************************************#
#                                           Class TestRun                                          #
#**************************************************************************************************#
#                                                                                                  #
# The run over the excitations: each takes its transient's frequency, phase, amplitude,            #
# broadening and move, the header's record reproduces the raw, and the lipid ring smears.          #
#                                                                                                  #
#**************************************************************************************************#
class TestRun:
    GEOMETRY = dict(center_mm=(0.0, -20.0, 5.0), voxel_mm=20.0)
    OFF = dict(drift_hz_per_min=0.0, ar_sigma_hz=0.0, resp_amp_hz=0.0, phase_jitter_deg=0.0,
               amp_jitter_frac=0.0, broaden_hz=0.0, events_per_min=0.0, motion_mm=0.0,
               cardiac_amp_hz=0.0, cardiac_csf_amp=0.0)

    #*************#
    #   helpers   #
    #*************#
    @staticmethod
    def replayed(raw, still, pulsing=None):
        # the still raw under the run the header records: every transient's factor on its
        # excitation's samples, the tissue at r read at r plus the head's move, the heart's
        # swing on the CSF's share (`pulsing`, its k-space), an encode the mean of its transients
        run = raw.header.to_dict()["SimulationRun"]
        t, k = raw.t_s, raw.k_per_m
        count = np.bincount(run["excitation"], minlength=len(k))
        moved = run["displacement_mm"] or np.zeros((len(run["excitation"]), 3))
        want = np.zeros(still.data.shape, dtype=complex)
        for j, e in enumerate(run["excitation"]):
            factor = run["amplitude"][j] * np.exp(
                -np.pi * run["broadening_hz"][j] * t
                + 1j * (2.0 * np.pi * run["frequency_hz"][j] * t + np.radians(run["phase_deg"][j]))
                - 2j * np.pi * (k[e] @ np.asarray(moved[j])[:k.shape[-1]]) / 1000.0)
            row = still.data[e]
            if pulsing is not None:
                heart = run["cardiac"]
                row = row + pulsing[e] * heart["csf_amp"] * np.cos(
                    2.0 * np.pi * heart["rate_hz"] * run["tr_s"] * j
                    + np.radians(heart["phase_deg"][1]))
            want[e] += factor[:, None] * row / count[e]
        return want, run

    #****************#
    #   the record   #
    #****************#
    def test_the_recorded_run_reproduces_the_raw(self, scan):
        live = VirtualScan(scan.brain, scan.scanner, scan.sequence, params=QUIET | Params(
            run=dict(motion_mm=3.0, events_per_min=3.0, cardiac_csf_amp=0.0)))
        cases = [dict(matrix=(6, 4)), dict(matrix=(5, 4, 3), thickness_mm=10.0),
                 dict(matrix=(6, 4), weighting="hamming", averages=4),
                 dict(matrix=(6, 4), order=np.arange(24)[::-1]),
                 dict(matrix=(6, 4), trajectory="epsi-bidirectional", dead_time_s=0.5e-4)]
        if importlib.util.find_spec("augmentrum") is not None:
            cases.append(dict(matrix=(6, 4), **TestRaw.ROSETTE))
        moved = []
        for kw in cases:
            mrsi = live.mrsi(**self.GEOMETRY, **kw, tr_s=1.5)
            raw = mrsi.acquire_raw(seed=7, npoints=16)
            still = live.mrsi(**self.GEOMETRY, **kw, run=False).acquire_raw(seed=7, npoints=16)
            want, run = self.replayed(raw, still)
            top = np.abs(want).max()
            assert np.abs(raw.data - still.data).max() > 0.005 * top  # the run is in the data
            np.testing.assert_allclose(raw.data, want, atol=1e-5 * top)
            # one transient per excitation in the order asked, an encode's averages in a row
            counts = (mrsi._averages_map()[mrsi._measured()] if "averages" in kw
                      else np.ones(len(raw.data), dtype=int))
            order = kw.get("order", np.arange(len(raw.data)))
            assert run["excitation"] == np.repeat(order, counts[order]).tolist()
            assert run["tr_s"] == raw.header.to_dict()["RepetitionTime"] == 1.5
            assert "SimulationRun" not in still.header.to_dict()
            # the acquisition and its components are the raw's reconstruction
            acquired = np.asarray(mrsi.acquire(seed=7, npoints=16)[:])
            np.testing.assert_allclose(np.asarray(mrsi.reconstruct(raw)[:]), acquired,
                                       atol=1e-5 * np.abs(acquired).max())
            parts = np.asarray(mrsi.acquire_components(seed=7, npoints=16)[:]).sum(axis=-1)
            np.testing.assert_allclose(parts.reshape(acquired.shape), acquired,
                                       atol=1e-5 * np.abs(acquired).max())
            moved.append(run["displacement_mm"] is not None)
        assert any(moved)  # a motion event moved the head in some case

    def test_the_heart_swings_each_cell_by_its_csf(self, scan):
        heart = VirtualScan(scan.brain, scan.scanner, scan.sequence, params=QUIET | Params(
            run={**self.OFF, "cardiac_csf_amp": 0.05}))
        for matrix in ((6, 4), (5, 4, 3)):
            kw = dict(**self.GEOMETRY, matrix=matrix,
                      thickness_mm=None if len(matrix) == 2 else 10.0)
            mrsi = heart.mrsi(**kw, averages=2)
            raw = mrsi.acquire_raw(seed=7, npoints=16)
            still = heart.mrsi(**kw, averages=2, run=False).acquire_raw(seed=7, npoints=16)
            # the cells' own signals in the engine's frame, and their CSF's share in k-space
            cells = np.asarray(heart.mrsi(**kw, run=False).acquire(seed=7, npoints=16)[:])
            f0_mhz = raw.header.to_dict()["SpectrometerFrequency"][0]
            cells = cells.reshape(-1, 16) * np.exp(2j * np.pi * 4.65 * f0_mhz * raw.t_s)
            csf = np.array([[[voxel.fractions.csf for voxel in cell] for cell in column]
                            for column in mrsi.voxels]).reshape(-1)
            pitch = np.array([0.020, 0.020, 0.010][:len(matrix)])
            places = np.stack(np.meshgrid(*[np.arange(n) - (n - 1) / 2.0 for n in matrix],
                                          indexing="ij"), axis=-1).reshape(-1, len(matrix)) * pitch
            pulsing = np.exp(-2j * np.pi * (raw.k_per_m[:, 0] @ places.T)) @ (csf[:, None] * cells)
            want, _ = self.replayed(raw, still, pulsing[..., None])
            top = np.abs(want).max()
            assert np.abs(raw.data - still.data).max() > 0.0005 * top
            np.testing.assert_allclose(raw.data, want, atol=1e-5 * top)

    #***************#
    #   the still   #
    #***************#
    def test_a_run_of_zeroed_leaves_is_the_still_scanner(self, scan):
        calm = VirtualScan(scan.brain, scan.scanner, scan.sequence,
                           params=QUIET | Params(run=self.OFF))
        for kw in (dict(), dict(trajectory="epsi-bidirectional")):
            played = calm.mrsi(**self.GEOMETRY, matrix=(6, 4), **kw).acquire(seed=7, npoints=16)
            still = np.asarray(calm.mrsi(**self.GEOMETRY, matrix=(6, 4), run=False, **kw).acquire(
                seed=7, npoints=16)[:])
            np.testing.assert_allclose(np.asarray(played[:]), still,
                                       atol=1e-5 * np.abs(still).max())
            run = played.hdr_ext.to_dict()["SimulationRun"]
            assert not np.any(run["frequency_hz"]) and not np.any(run["phase_deg"])
            assert run["amplitude"] == [1.0] * len(run["amplitude"])

    def test_the_order_holds_every_excitation_once(self, scan):
        for order in ([0, 1, 2], np.zeros(24, dtype=int), np.arange(1, 25)):
            with pytest.raises(ValueError, match="each of the 24 excitations once"):
                scan.mrsi(**self.GEOMETRY, matrix=(6, 4), order=order)

    #***************#
    #   the smear   #
    #***************#
    def test_the_run_smears_the_lipid_ring_over_the_lattice(self, scan, acquisition):
        # the scalp's lipids outweigh the tissue, so what the run's instabilities scatter of
        # them over the encodes lands on every cell: the cells outside the head, silent on a
        # still scanner, read a good part of the deep tissue's level
        still, _ = acquisition
        power = np.abs(np.asarray(scan.mrsi(center_mm=(0.0, -20.0, 5.0), matrix=(8, 8),
                                            voxel_mm=20.0).acquire(seed=7, npoints=128)[:])
                       [:, :, 0]).sum(axis=-1)
        tissue = np.array([[sum(scan.brain.fractions(still.position(i, j), 20.0)[:2])
                            for j in range(8)] for i in range(8)])
        lipid = np.array([[scan.brain.lipid_weight(still.position(i, j), 20.0)
                           for j in range(8)] for i in range(8)])
        deep = power[(tissue > 0.7) & (lipid == 0.0)]
        outside = power[(tissue < 0.01) & (lipid == 0.0)]
        assert outside.max() > 0.1 * deep.min()


#**************************************************************************************************#
#                                        Class TestGradients                                       #
#**************************************************************************************************#
#                                                                                                  #
# What a readout asks of the scanner's gradients: the mean gradient between consecutive samples    #
# and its change, held against the scanner's limits.                                               #
#                                                                                                  #
#**************************************************************************************************#
class TestGradients:
    # four cells of 4 mm on the generic 3 T system (40 mT/m, 200 T/m/s)
    KW = dict(center_mm=(0.0, 0.0, 0.0), matrix=(4, 4), voxel_mm=4.0)

    #***************#
    #   the sweep   #
    #***************#
    def test_an_epsi_sweep_states_its_gradient_and_its_turns(self):
        scan = TestTrajectory.singlet_scan()
        # phase encoding reads without a gradient
        encoded = scan.mrsi(**self.KW).gradients()
        assert not np.any(encoded["waveform_mt_m"]) and encoded["problems"] == ()
        # a flyback sweep crosses one k step, 1 / (4 x 4 mm), per quarter dwell, and all three
        # back in the next
        fine = (1.0 / 4000.0) / 4
        step = 62.5 / (42.5774785e3 * fine)  # mT/m
        flyback = scan.mrsi(**self.KW, trajectory="epsi").gradients()
        assert flyback["waveform_mt_m"].shape == (4, 9, 2)
        np.testing.assert_allclose(flyback["waveform_mt_m"][0, :5, 0],
                                   [3 * step, -step, -step, -step, 3 * step], rtol=1e-6)
        np.testing.assert_allclose(flyback["t_s"][:3], fine * np.array([3, 4, 5]))
        assert not np.any(flyback["waveform_mt_m"][..., 1])  # ky is phase encoded
        assert flyback["peak_mt_m"] == pytest.approx(3 * step)
        assert flyback["slew_t_m_s"] == pytest.approx(4 * step / fine / 1e3)
        assert flyback["problems"][0] == "the readout needs 70.5 mT/m, the scanner gives 40"
        assert flyback["problems"][1].endswith("T/m/s, the scanner gives 200")
        # a dead time is the flyback's to take: seven fine steps a dwell, four of them back
        rested = scan.mrsi(**self.KW, trajectory="epsi", dead_time_s=1e-4).gradients()
        np.testing.assert_allclose(rested["waveform_mt_m"][0, :2, 0],
                                   np.array([3 / 4, -1]) * step * 7 / 4, rtol=1e-6)
        # a bidirectional sweep turns where it stands; slower, with a dead time, it is playable
        turning = scan.mrsi(**self.KW, trajectory="epsi-bidirectional").gradients()
        np.testing.assert_allclose(turning["waveform_mt_m"][0, :6, 0],
                                   [0, step, step, step, 0, -step], rtol=1e-6, atol=1e-9)
        assert len(turning["problems"]) == 1 and "T/m/s" in turning["problems"][0]
        assert scan.mrsi(**self.KW, trajectory="epsi-bidirectional",
                         dead_time_s=2e-4).gradients(1.0 / 1250.0)["problems"] == ()

    #***************#
    #   the rings   #
    #***************#
    @pytest.mark.skipif(importlib.util.find_spec("augmentrum") is None,
                        reason="Augmentrum not installed (mrsandbox[augment])")
    def test_a_ring_asks_more_the_faster_it_turns(self):
        scan = TestTrajectory.singlet_scan()
        rings = scan.mrsi(**self.KW, trajectory="concentric_rings_2d",
                          trajectory_params=dict(n_rings=2, samples_per_ring=16))
        slow, fast = rings.gradients(1.0 / 400.0), rings.gradients(1.0 / 4000.0)
        # the outer ring's chords: sixteen samples around 1 / (2 x 4 mm), running on
        chord = 2.0 * 125.0 * np.sin(np.pi / 16.0) / (42.5774785e3 * (1.0 / 400.0) / 16)
        assert np.linalg.norm(slow["waveform_mt_m"], axis=-1).max() == pytest.approx(
            chord, rel=1e-4)
        assert slow["problems"] == () and len(fast["problems"]) == 2
        assert fast["peak_mt_m"] == pytest.approx(10.0 * slow["peak_mt_m"], rel=1e-4)
        assert fast["slew_t_m_s"] == pytest.approx(100.0 * slow["slew_t_m_s"], rel=1e-4)


    #****************#
    #   the limits   #
    #****************#
    def test_a_readout_the_scanner_cannot_play_refuses_to_acquire(self):
        scan = TestTrajectory.singlet_scan()
        fast = dict(**self.KW, trajectory="epsi", run=False)
        with pytest.raises(ValueError, match="cannot play this readout: the readout needs 70.5"):
            scan.mrsi(**fast).acquire(seed=3, npoints=8)
        with pytest.raises(ValueError, match="limits=False plays it anyway"):
            scan.mrsi(**fast).acquire_raw(seed=3, npoints=8)
        assert scan.mrsi(**fast, limits=False).acquire(seed=3, npoints=8).shape == (4, 4, 1, 8, 1)
        # slower, turning in a dead time, the scanner plays it
        slow = scan.mrsi(**self.KW, trajectory="epsi-bidirectional", dead_time_s=2e-4, run=False)
        assert slow.acquire(seed=3, npoints=8, dwell_s=1.0 / 1250.0).shape == (4, 4, 1, 8, 1)

    #******************#
    #   the response   #
    #******************#
    def test_the_gradients_response_moves_the_samples(self, scan):
        # terms far slower than the readout follow its gradient: the first-order one takes
        # the fraction off it, so a sample falls that much short of the way from the readout's
        # first place, about the isocentre; the B0 one turns it by its hertz per mT/m over
        # the gradient's integral. Each sample then holds the cells, as they are at its own
        # time, at the place it was taken to
        fraction, b0 = 0.02, 3.0
        slow = VirtualScan(scan.brain, scan.scanner, scan.sequence, params=QUIET | Params(
            gradients=dict(tau_short_s=1e6, tau_long_s=1e6, b0_short_hz_per_mt_m=0.0,
                           b0_long_hz_per_mt_m=b0, linear_short=0.0, linear_long=fraction)))
        centre = (10.0, -20.0, 5.0)
        cases = [(dict(trajectory="epsi", dead_time_s=0.5e-4), (6, 4), 1),
                 (dict(trajectory="epsi-bidirectional"), (5, 4, 3), 1)]
        if importlib.util.find_spec("augmentrum") is not None:
            cases.append((dict(trajectory="concentric_rings_2d",
                               trajectory_params=dict(n_rings=3, samples_per_ring=24)),
                          (5, 4, 3), 2))
        for kw, matrix, along in cases:
            still = dict(center_mm=centre, matrix=matrix, voxel_mm=20.0, run=False,
                         thickness_mm=None if len(matrix) == 2 else 10.0)
            mrsi = slow.mrsi(**still, limits=False, **kw)
            raw = mrsi.acquire_raw(seed=7, npoints=8, dwell_s=1.0 / 2000.0)
            period = mrsi.samples_per_period + mrsi._dead_points(1.0 / 2000.0)
            cells = np.asarray(slow.mrsi(**still).acquire(
                seed=7, npoints=8 * period, dwell_s=(1.0 / 2000.0) / period)[:])
            f0_mhz = raw.header.to_dict()["SpectrometerFrequency"][0]
            read = np.rint(raw.t_s * 2000.0 * period).astype(int)  # the samples' fine points
            cells = (cells.reshape(-1, 8 * period)[:, read]
                     * np.exp(2j * np.pi * 4.65 * f0_mhz * raw.t_s))
            pitch = np.array([0.020, 0.020, 0.010][:len(matrix)])
            places = np.stack(np.meshgrid(*[np.arange(n) - (n - 1) / 2.0 for n in matrix],
                                          indexing="ij"), axis=-1).reshape(-1, len(matrix)) * pitch
            gone = np.zeros(raw.k_per_m.shape)
            gone[..., :along] = raw.k_per_m[..., :along] - raw.k_per_m[:, :1, :along]
            moved = -fraction * gone
            turn = -b0 * gone.sum(axis=-1) / 42.5774785e3
            want = np.einsum("eic,ci->ei", np.exp(-2j * np.pi * (
                (raw.k_per_m + moved) @ places.T
                + (moved @ (np.array(centre)[:len(matrix)] / 1000.0))[..., None])), cells)
            want = want * np.exp(2j * np.pi * turn)
            nominal = scan.mrsi(**still, limits=False, **kw).acquire_raw(
                seed=7, npoints=8, dwell_s=1.0 / 2000.0).data
            top = np.abs(want).max()
            assert np.abs(raw.data - nominal).max() > 0.01 * top  # the response is in the data
            np.testing.assert_allclose(raw.data[..., 0], want, atol=1e-5 * top)


#**************************************************************************************************#
#                                       Class TestSuppression                                      #
#**************************************************************************************************#
#                                                                                                  #
# One shim serves the lattice, so a train misses the water where the field is off, and a           #
# saturation slab lies where the lattice puts it.                                                  #
#                                                                                                  #
#**************************************************************************************************#
class TestSuppression:

    #*************#
    #   helpers   #
    #*************#
    @staticmethod
    def slab_scan(design, **kw):
        """A uniform slab of grey matter holding the scyllo-inositol singlet, six cells of 8 mm
        along x and y, under a field 60 Hz higher in the outer cells along x than in the four
        between them (and bowed a little along y, so no cell is of one offset alone)."""
        from mrsandbox import FieldMap, NoDownfield, NoLipids, NoMM, NoWater

        gm = np.ones((64, 64, 9), dtype=np.float32)
        affine = np.eye(4)
        affine[:3, 3] = (-31.5, -31.5, -4.0)
        brain = Brain.from_maps(gm=gm, wm=np.zeros_like(gm), csf=np.zeros_like(gm),
                                affine=affine)
        conc = {name: 0.0 for name in VirtualScan.default_params().conc}
        conc["sIns"] = 5.0
        x = np.arange(64) - 31.5
        offsets = (7.0 + np.where(np.abs(x) > 16.0, 60.0, 0.0)[:, None, None]
                   + 0.05 * (x * x)[None, :, None]) * gm
        return VirtualScan(brain, Scanner.preset("generic_3t"), design, **(dict(
            params=QUIET | Params(conc=conc, b1_scale=1.0), water=NoWater(), lipids=NoLipids(),
            mm=NoMM(), downfield=NoDownfield(), field=FieldMap.from_map(offsets, affine)) | kw))

    LATTICE = dict(run=False, center_mm=(0.0, 0.0, 0.0), voxel_mm=8.0)

    #**************#
    #   the shim   #
    #**************#
    def test_one_shim_serves_the_lattice(self):
        from mrsandbox import PulseAcquire

        scan = self.slab_scan(PulseAcquire())
        mrsi = scan.mrsi(matrix=(6, 2), **self.LATTICE)
        own = scan.mrsi(matrix=(6, 2), shim="cells", **self.LATTICE)
        fields = [[lattice.voxels[i][0][0].field.offsets(lattice.position(i, 0), 8.0).mean()
                   for i in range(6)] for lattice in (mrsi, own)]
        # the shim takes the lattice's mean, 20 Hz: the outer cells sit 40 Hz up, the others
        # 20 Hz down; shimmed on its own every cell sits at zero
        np.testing.assert_allclose(fields[0], [40.0, -20.0, -20.0, -20.0, -20.0, 40.0], atol=1e-3)
        np.testing.assert_allclose(fields[1], 0.0, atol=1e-3)
        assert scan.field.shim_box is None  # the scan's own map is left as it was
        data = mrsi.acquire(seed=3, npoints=256)
        assert data.hdr_ext.to_dict()["SimulationGrid"]["shim_box_mm"] == [
            [0.0, 0.0, 0.0], [48.0, 16.0, 8.0]]
        # the singlet's line moves with its cell's field
        hz = np.fft.fftfreq(4096, 1.0 / 4000.0)
        peaks = [hz[np.abs(np.fft.fft(np.asarray(found[:])[:, 0, 0, :], 4096)).argmax(axis=-1)]
                 for found in (data, own.acquire(seed=3, npoints=256))]
        assert abs(abs(peaks[0][0] - peaks[0][2]) - 60.0) < 2.0
        assert abs(peaks[1][0] - peaks[1][2]) < 2.0

    def test_a_train_misses_the_water_where_the_field_is_off(self):
        from mrsandbox import PulseAcquire, Unsuppressed, Wet

        first = {}
        for name, design in (("bare", PulseAcquire(tr_s=1.5)),
                             ("wet", Wet() + PulseAcquire(tr_s=1.5))):
            scan = self.slab_scan(design, water=Unsuppressed())
            for shim in ("lattice", "cells"):
                data = scan.mrsi(matrix=(6, 2), shim=shim, **self.LATTICE).acquire(
                    seed=3, npoints=32)
                first[name, shim] = np.abs(np.asarray(data[:])[:, 0, 0, 0])
        left = first["wet", "lattice"] / first["bare", "lattice"]
        # the train's band is 60 Hz wide: the cells 20 Hz off lose their water, the two
        # 40 Hz off keep it
        assert left[1:5].max() < 0.01 and left[[0, 5]].min() > 0.9
        assert (first["wet", "cells"] / first["bare", "cells"]).max() < 0.01

    def test_the_cells_water_plays_in_one_replay(self, monkeypatch):
        from mrsandbox import PulseAcquire, Unsuppressed, Wet

        scan = self.slab_scan(Wet() + PulseAcquire(tr_s=1.5), water=Unsuppressed())
        rows, plain = [], scan.engine.replay_draws

        def counted(sequence, groups, **kwargs):
            replay, kept = plain(sequence, groups, **kwargs)
            if groups[0][0].name != "water":
                return replay, kept
            return (lambda *draws: (rows.append(len(draws[0])), replay(*draws))[1]), kept

        monkeypatch.setattr(scan.engine, "replay_draws", counted)
        scan.mrsi(matrix=(6, 2), **self.LATTICE).acquire(seed=3, npoints=32)
        # every cell at rest and at its eight field groups: one replay, not one a cell
        assert len(rows) == 1 and rows[0] > 9

    #***************#
    #   the slabs   #
    #***************#
    def test_a_saturation_slab_lies_where_the_lattice_puts_it(self):
        from mrsandbox import OuterVolumeSuppression, PulseAcquire

        f0_mhz = 3.0 * 42.5774785

        def first(*bands):
            design = PulseAcquire()
            if bands:
                design = OuterVolumeSuppression(bands, f0_mhz, extent_mm=8.0) + design
            mrsi = self.slab_scan(design, field=None, isochromats=8).mrsi(
                matrix=(2, 6), **self.LATTICE)
            return mrsi, np.abs(np.asarray(mrsi.acquire(seed=3, npoints=32)[:])[:, :, 0, 0])

        _, bare = first()
        # a slab over y from 16 to 24 mm of the lattice's centre: its last row
        mrsi, straight = first(("y", 20.0, 8.0))
        left = straight / bare
        assert left[:, 5].max() < 0.1
        np.testing.assert_allclose(left[:, :5], 1.0, atol=0.02)
        # the row under the slab and the row its edge reaches play at their own place, the
        # rest share the centre
        assert (mrsi.cells["edge"], mrsi.cells["whole"]) == (4, 8)
        # tilted in the plane the slab cuts the last row's cells unequally
        _, tilted = first(("y", 20.0, 8.0, (0.6, 0.8, 0.0)))
        left = tilted / bare
        assert left[1, 5] < 0.6 < left[0, 5] and left[1, 5] < left[1, 4]
        np.testing.assert_allclose(left[:, :3], 1.0, atol=0.02)


#**************************************************************************************************#
#                                          Class TestBasis                                         #
#**************************************************************************************************#
#                                                                                                  #
# The per-truth metabolite basis reproduces the per-voxel render exactly: what MRSI relies on.     #
#                                                                                                  #
#**************************************************************************************************#
class TestBasis:

    #******************#
    #   the identity   #
    #******************#
    def test_basis_render_equals_the_per_voxel_render(self):
        # every source cell of a lattice: weights @ basis plus the other sources equals
        # the plain per-voxel render, quiet and with the drawn echo and eddy phase
        brain = Brain.load("icbm152")
        pieces = (Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019))
        for params in (QUIET, Params(noise=dict(sigma=0.0))):
            scan = VirtualScan(brain, *pieces, params=params)
            mrsi = scan.mrsi(run=False, center_mm=(0.0, -20.0, 5.0), matrix=(3, 3), voxel_mm=20.0)
            truth = scan.params.sample(seed=5)
            for row in mrsi.voxels:
                for cell in row:
                    voxel = cell[0]
                    _, plain = voxel._clean_fid(truth, 256, 1.0 / 4000.0)
                    basis = voxel.metabolite_basis(truth, 256, 1.0 / 4000.0)
                    _, formed = voxel._clean_fid(truth, 256, 1.0 / 4000.0, basis=basis)
                    assert basis.shape == (len(truth.conc), 256)
                    np.testing.assert_allclose(formed, plain, atol=1e-4 * np.abs(plain).max())
            # one basis per truth, and one per tissue where the T2s part by tissue: the cache
            # serves every cell of the lattice
            assert len(scan._basis[1]) == 3

    def test_basis_frame_follows_a_per_tissue_t1(self):
        # cells of equal T2 but different resolved T1 (a per-tissue leaf, b1 off
        # nominal so recovery reaches the echo) must not share one basis
        brain = Brain.load("icbm152")
        params = QUIET | Params(t1=dict(NAA=PerTissue(gm=0.3, wm=3.0)), b1_scale=0.8)
        scan = VirtualScan(brain, Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019),
                           params=params)
        mrsi = scan.mrsi(run=False, center_mm=(0.0, -20.0, 5.0), matrix=(3, 3), voxel_mm=20.0)
        truth = scan.params.sample(seed=5)
        for row in mrsi.voxels:
            for cell in row:
                voxel = cell[0]
                _, plain = voxel._clean_fid(truth, 256, 1.0 / 4000.0)
                basis = voxel.metabolite_basis(truth, 256, 1.0 / 4000.0)
                _, formed = voxel._clean_fid(truth, 256, 1.0 / 4000.0, basis=basis)
                np.testing.assert_allclose(formed, plain, atol=1e-4 * np.abs(plain).max())
        assert len(scan._basis[1]) > 1


#**************************************************************************************************#
#                                       Class TestExcitedBox                                       #
#**************************************************************************************************#
#                                                                                                  #
# A localized design on the scan is the box the lattice is excited in: every cell plays it at      #
# its own place.                                                                                   #
#                                                                                                  #
#**************************************************************************************************#
class TestExcitedBox:

    @pytest.mark.slow

    def test_cells_inside_the_box_carry_signal_and_cells_beyond_it_do_not(self):
        from mrsandbox import LocalizedPress, NoDownfield, NoLipids, NoMM, NoWater

        shape = (60, 60, 30)
        affine = np.eye(4)
        affine[:3, 3] = (-29.5, -29.5, -14.5)
        ones = np.ones(shape, dtype=np.float32)
        brain = Brain.from_maps(gm=ones, wm=0.0 * ones, csf=0.0 * ones, affine=affine)
        conc = {name: 0.0 for name in VirtualScan.default_params().conc}
        conc["sIns"] = 5.0
        params = QUIET | Params(conc=conc, b1_scale=1.0, gradients=dict(
            b0_short_hz_per_mt_m=0.0, b0_long_hz_per_mt_m=0.0, linear_short=0.0, linear_long=0.0))
        f0_mhz = 3.0 * 42.5774785
        design = LocalizedPress(0.015, 0.015, f0_mhz, size_mm=(20.0, 20.0, 15.0))
        # four isochromats: the gate holds, in a quarter of the time
        scan = VirtualScan(brain, Scanner.preset("generic_3t"), design, params=params,
                           water=NoWater(), lipids=NoLipids(), mm=NoMM(), downfield=NoDownfield(),
                           isochromats=4)
        mrsi = scan.mrsi(center_mm=(0.0, 0.0, 0.0), matrix=(4, 4), voxel_mm=10.0,
                         thickness_mm=15.0, run=False)
        data = mrsi.acquire(seed=3, npoints=64)
        first = np.abs(np.asarray(data[:])[:, :, 0, 0])
        inner, outer = first[1:3, 1:3], np.concatenate([first[0], first[3], first[1:3, 0],
                                                        first[1:3, 3]])
        # the four cells inside the 20 mm box hold the scyllo line, each its own share
        # (its 3.34 ppm slab sits a little off the 3.0 ppm box), the twelve beyond hold
        # what the transition bands leave
        assert inner.min() > 0.6 * inner.max()
        assert outer.max() < 0.3 * inner.max()
        # a cell is the box's voxel at that place
        cell = scan.voxel((5.0, 5.0, 0.0), (10.0, 10.0, 15.0), box_center_mm=(0.0, 0.0, 0.0),
                          box_axes="xy").fid(seed=3, npoints=64)[1]
        # the file has its centre at 4.65 ppm, the FID at 0
        turn = np.exp(-2j * np.pi * 4.65 * f0_mhz * np.arange(64) / 4000.0)
        np.testing.assert_allclose(np.asarray(data[:])[2, 2, 0], cell * turn,
                                   atol=1e-4 * np.abs(cell).max())
        grid = data.hdr_ext["SimulationGrid"]
        assert grid["box_center_mm"] == [0.0, 0.0, 0.0] and sum(grid["cells"].values()) == 16
        # a design without a localization excites every cell alike
        plain = VirtualScan(brain, Scanner.preset("generic_3t"), Press(te1_s=0.015, te2_s=0.015),
                            params=params, water=NoWater(), lipids=NoLipids(), mm=NoMM(),
                            downfield=NoDownfield())
        lattice = plain.mrsi(run=False, center_mm=(0.0, 0.0, 0.0), matrix=(4, 4), voxel_mm=10.0,
                             thickness_mm=15.0)
        assert lattice.box_center_mm is None and lattice.cells["whole"] == 16
