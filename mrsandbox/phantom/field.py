####################################################################################################
#                                             field.py                                             #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 05/09/26                                                                                #
#                                                                                                  #
# Purpose: B0 inhomogeneity as a field offset map: every point of the voxel box precesses at its   #
#          own frequency, so the ensemble average over the box is a complex modulation of the      #
#          FID. That is the physical intra-voxel lineshape: shift from the mean offset,            #
#          broadening and non-Lorentzian shape from the spread.                                    #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import math

import numpy as np
import scipy.fft

from mrsandbox.phantom.volume import Volume


#******************#
#   exponentials   #
#******************#
def exponentials(weights, rates, start, step, n):
    """sum_k w_k exp(r_k t) at the `n` times start + step * arange(n), the rates complex
    per second, complex128. The exponential of a time is that of its block's start times
    that of its place in the block (exp(a + b) = exp(a) exp(b)), so the sum is one matrix
    product of the terms over the blocks and over a block, in place of an exponential per
    term and time. Terms slow against a block (a field's offsets on a train's fine grid)
    are, within a block, their Taylor series about its middle to rounding: the terms then
    sum once per power and block, and the powers spread over the block."""
    block = int(np.ceil(np.sqrt(n)))
    rates = np.asarray(rates, dtype=np.complex128)[:, None]
    at = start + step * block * np.arange(-(-n // block))
    half = step * (block - 1) / 2.0
    reach = float(np.abs(rates).max(initial=0.0)) * half
    order = next((m for m in range(2, 13) if reach ** m < 1e-10 * math.factorial(m)), None)
    if order is None:
        starts = np.asarray(weights)[:, None] * np.exp(rates * at[None, :])
        return (starts.T @ np.exp(rates * (step * np.arange(block))[None, :])).ravel()[:n]
    # the terms at the blocks' middles, each block's from the one before
    middles = np.cumprod(np.concatenate([
        np.asarray(weights)[:, None] * np.exp(rates * (start + half)),
        np.broadcast_to(np.exp(rates * (step * block)), (len(rates), at.size - 1))], axis=1),
        axis=1)
    powers = np.arange(order)
    within = ((np.arange(block) / (max(block - 1, 1) / 2.0) - 1.0)[None, :] ** powers[:, None]
              / np.array([math.factorial(m) for m in powers])[:, None])
    return ((middles.T @ (rates * half) ** powers) @ within).ravel()[:n]


#**************************************************************************************************#
#                                          Class FieldMap                                          #
#**************************************************************************************************#
#                                                                                                  #
# A B0 offset map in Hz with a world affine, answering: how does a voxel box dephase.              #
#                                                                                                  #
#**************************************************************************************************#
class FieldMap:
    """A B0 offset map in Hz with a world affine, answering: how does a voxel box dephase.

    The dephasing kernel of a box is the isochromat average k(t) = sum_j w_j exp(i 2 pi f_j t)
    over the offsets inside the box, each map cell weighted by its overlap with the box
    (see phantom.Volume), computed from a weighted histogram of the offsets so the cost
    is independent of map resolution. Multiplying a noise-free FID by k(t) applies the
    shift of the mean offset and the broadening of the spread at once.

    Args:
        offsets_hz: Offset volume in Hz.
        affine: 4x4 voxel-to-world matrix (world coordinates in mm).
        name: Identifier stored in provenance.
        shim: The voxel shim every lookup applies unless told otherwise: "none",
            "mean" (the frequency adjustment), "linear" (plus the first-order shims,
            the default), or "quadratic" (plus the five second-order shims).

    Attributes:
        shim_box: None, or (centre_mm, size_mm) of a shim volume of the operator's own, or
            (centre_mm, size_mm, turn) of one turned by that rotation: the shim is then fitted
            over that box and every voxel sits under its fields, as on a scanner whose shim box
            is not the voxel. None fits over the voxel itself.
    """

    PRESETS = ("bigbrain_mr", "bigbrain_mr_background", "qsm_rc2", "qsm_rc2_measured")
    SHIMS = ("none", "mean", "linear", "quadratic")

    #**********#
    #   init   #
    #**********#
    def __init__(self, offsets_hz, affine, name="custom", shim="linear"):
        if shim not in self.SHIMS:
            raise ValueError(f"unknown shim {shim!r}; known: {', '.join(self.SHIMS)}")
        self.volume = Volume(np.asarray(offsets_hz, dtype=np.float32), affine, name=name)
        self.offsets_hz = self.volume.data
        self.affine = self.volume.affine
        self.name = name
        self.shim = shim
        self.shim_box = None
        self._fit = (None, None, None)
        # a Volume of what holds signal (a brain's water content per cell) weighs the cells of a
        # box; None counts every cell alike, so a box reaching into bone or air dephases by cells
        # that carry no signal
        self.weights = None

    #*************#
    #   loading   #
    #*************#
    @classmethod
    def load(cls, name="bigbrain_mr", b0_t=3.0, shim="linear", space=None):
        """Load a named field map preset, fetched on first use and cached.

        The BigBrain-MR background field (V-SHARP from 7 T ME-GRE, 400 um) is stored as
        Hz x 10 and measured at 7 T; susceptibility-induced offsets scale linearly with
        the field, so the map is scaled by b0_t / 7. The shipped file carries no world
        origin, so the origin moves to the volume centre, the same stated convention as
        the BigBrain-MR brain. "bigbrain_mr" adds the tissue's own field, which V-SHARP
        took off: the dipole field (`from_susceptibility`) of BigBrain-MR's QSM map inside
        its brain, on the map's 0.8 mm grid, the background averaged onto it over the
        cells that hold it. "bigbrain_mr_background" is the background alone.

        Args:
            name: Preset name.
            b0_t: Field strength of the simulation in tesla.
            shim: The default voxel shim, as for the constructor.
            space: The brain preset (phantom.Brain.PRESETS) the BigBrain-MR fields are read
                on: carried onto that brain by `registration`. None, or "bigbrain_mr",
                keeps their own frame; the QSM head's fields always keep theirs.
        """
        if name not in cls.PRESETS:
            raise KeyError(f"unknown field map {name!r}; known: {', '.join(cls.PRESETS)}")
        if name == "qsm_rc2_measured":
            # the measured total field of the QSM challenge 2.0 head at 7 T on the model's
            # grid at 0.64 mm, with the texture the susceptibility model lacks and that
            # session's shim in it; ppm scales with the field. Placed by hand (resources.qsm)
            ppm = Volume.load("qsm_rc2/total_field")
            return cls(offsets_hz=ppm.data * np.float32(42.5774785 * float(b0_t)),
                       affine=ppm.affine, name=name, shim=shim)
        if name == "qsm_rc2":
            # the whole-head susceptibility model of the QSM challenge 2.0 head (air,
            # bone, and tissue), halved to 1.28 mm cells; placed by hand (resources.qsm)
            chi = Volume.load("qsm_rc2/chi")
            nx, ny, nz = (n // 2 for n in chi.shape)
            coarse = (chi.data[:2 * nx, :2 * ny, :2 * nz].reshape(nx, 2, ny, 2, nz, 2)
                      .mean(axis=(1, 3, 5)))
            halved = chi.affine @ np.array([[2.0, 0.0, 0.0, 0.5], [0.0, 2.0, 0.0, 0.5],
                                            [0.0, 0.0, 2.0, 0.5], [0.0, 0.0, 0.0, 1.0]])
            return cls.from_susceptibility(coarse, halved, b0_t, name=name, shim=shim)
        volume = Volume.load("bigbrain_mr/background_field_400um")
        offsets, affine = volume.data, volume.affine
        if name == "bigbrain_mr":
            qsm = Volume.load("bigbrain_mr/qsm_800um")
            n = qsm.shape
            blocks = offsets.reshape(n[0], 2, n[1], 2, n[2], 2)
            held = (blocks != 0.0).sum(axis=(1, 3, 5))
            background = np.where(held > 0, blocks.sum(axis=(1, 3, 5)) / np.maximum(held, 1), 0.0)
            local = cls.from_susceptibility(qsm.data, qsm.affine, 7.0).offsets_hz
            offsets = np.where(background != 0.0, background + local * (qsm.data != 0.0), 0.0)
            affine = qsm.affine
        if space not in (None, "bigbrain_mr"):
            affine = cls.registration(space) @ affine
        return cls(offsets_hz=offsets.astype(np.float32) * np.float32(float(b0_t) / 7.0),
                   affine=affine, name=name, shim=shim)

    @classmethod
    def registration(cls, space):
        """The world-to-world affine carrying BigBrain-MR's world onto another brain preset's,
        fitted once and cached: a shape fit (phantom.registration.register) of BigBrain-MR's
        brain tissue against the preset's. An affine follows the size and the pose of the
        other brain, not its folds (stated)."""
        from mrsandbox.phantom.brain import Brain
        from mrsandbox.phantom.registration import register
        from mrsandbox.resources import Resources

        if space not in Brain.PRESETS:
            raise KeyError(f"unknown brain {space!r}; known: {', '.join(Brain.PRESETS)}")
        cache = Resources.cache_dir() / f"bigbrain_mr/to_{space}.npy"
        if not cache.exists():
            source, target = Brain.load("bigbrain_mr"), Brain.load(space)
            np.save(cache, register(
                *(Volume((b.maps.data.sum(axis=-1) > 0.5).astype(np.float32), b.affine)
                  for b in (source, target))))
        return np.load(cache)

    @classmethod
    def from_susceptibility(cls, chi_ppm, affine, b0_t, axis=2, gamma_mhz_t=42.5774785,
                            name="custom", shim="linear"):
        """The field a susceptibility distribution makes in a main field along the
        index axis `axis`, by the k-space dipole model (Salomir et al. 2003, Concepts
        Magn Reson B 19:26; Marques and Bowtell 2005, Concepts Magn Reson B 25:65):
        the relative field is the inverse transform of (1/3 - k_B^2 / k^2) times the
        transform of chi, the sphere of Lorentz included, zero at k = 0. The volume
        is padded to twice its size with its corner value (the air around a head, as
        the QSM challenge 2.0 simulation pads), so the periodic copies stay away, and
        a whole head then carries the fields of its sinuses and its skull.

        Args:
            chi_ppm: Susceptibility volume in ppm, any reference.
            affine: 4x4 voxel-to-world matrix (mm); the cell sizes set the kernel.
            b0_t: Main field in tesla.
            axis: The index axis the main field lies along (2: inferior to superior).
        """
        chi = np.asarray(chi_ppm, dtype=np.float32)
        padded = np.full(tuple(2 * n for n in chi.shape), chi[-1, -1, -1], dtype=np.float32)
        padded[:chi.shape[0], :chi.shape[1], :chi.shape[2]] = chi
        cell = np.linalg.norm(np.asarray(affine, dtype=np.float64)[:3, :3], axis=0)
        k = [np.fft.fftfreq(n, d=d).astype(np.float32) for n, d in zip(padded.shape, cell)]
        k[2] = np.fft.rfftfreq(padded.shape[2], d=cell[2]).astype(np.float32)
        k2 = k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2
        along = (k[axis] ** 2).reshape([-1 if a == axis else 1 for a in range(3)])
        kernel = 1.0 / 3.0 - along / np.where(k2 > 0.0, k2, 1.0)
        kernel[0, 0, 0] = 0.0
        field = scipy.fft.irfftn(scipy.fft.rfftn(padded) * kernel, s=padded.shape)
        field = field[:chi.shape[0], :chi.shape[1], :chi.shape[2]]
        return cls(offsets_hz=field * np.float32(gamma_mhz_t * float(b0_t)), affine=affine,
                   name=name, shim=shim)

    @classmethod
    def from_map(cls, offsets_hz, affine, name="custom", shim="linear"):
        """Wrap your own offset map (for example a measured B0 map in Hz)."""
        return cls(offsets_hz=offsets_hz, affine=affine, name=name, shim=shim)

    #*************#
    #   offsets   #
    #*************#
    def offsets(self, position_mm, size_mm, shim=None, shim_at_mm=None, turn=None):
        """The Hz offsets of the map cells a voxel box (cubic, or per-axis edges)
        overlaps, after the voxel shim, flat.

        A real MRS acquisition shims the voxel first, so the parts of the field a shim
        can null must not broaden the line: `shim` removes nothing ("none"), the mean
        ("mean", the frequency adjustment), the best-fit linear field over the box
        ("linear", frequency plus the first-order shims), or the best-fit field of
        first plus second order ("quadratic": the five second-order spherical
        harmonics 2z^2 - x^2 - y^2, xz, yz, x^2 - y^2, xy in world coordinates, the
        terms a second-order shim set provides; a non-harmonic r^2 component stays,
        as it does on a scanner), every fit weighted by the cells' overlap with the
        box. None takes the map's own default. Empty outside the map. A turned box (`turn`,
        its rotation from its own frame to the world's) is shimmed as it stands.
        """
        values, _ = self._shimmed(position_mm, size_mm, shim, shim_at_mm, turn)
        return values

    def _shimmed(self, position_mm, size_mm, shim, shim_at_mm=None, turn=None):
        """The post-shim offsets of the overlapped cells and their overlap weights.
        With `shim_at_mm` the shim is the one fitted for the box at that place and
        kept in the scanner while the object moved: the box now at `position_mm` in
        the object's frame sits under the shim fields of the planned place."""
        values, weights = self.volume.box(position_mm, size_mm, turn)
        # a cell the map holds nothing for (exactly zero, the void beyond its head) is no signal
        keep = (weights > 0.0) & (values != 0.0)
        xyz = (self.volume.centres(position_mm, size_mm, turn)[keep] if keep.any()
               else np.empty((0, 3)))
        v, w = values[keep].astype(np.float64), weights[keep]
        if self.weights is not None and xyz.size:
            w = w * np.asarray(self.weights.at(xyz), dtype=np.float64)
            keep = w > 0.0
            v, w, xyz = v[keep], w[keep], xyz[keep]
        # the moved box's cells under the planned shim: where they sit in the scanner
        moved = (0.0 if shim_at_mm is None
                 else np.asarray(shim_at_mm, float) - np.asarray(position_mm, float))
        return v - self.shim_field(xyz + moved,
                                   position_mm if shim_at_mm is None else shim_at_mm,
                                   size_mm, shim, turn), w

    def shim_field(self, xyz_mm, position_mm, size_mm, shim=None, turn=None):
        """The field in Hz the shim set plays at the world points `xyz_mm` (n, 3), once fitted
        for the voxel box at `position_mm` (or for `shim_box` where the operator set one): what
        the adjustment takes off the map everywhere, not in the box alone. Zeros for "none",
        outside the map, and for no points."""
        shim = self.shim if shim is None else shim
        if shim not in self.SHIMS:
            raise ValueError(f"unknown shim {shim!r}; known: {', '.join(self.SHIMS)}")
        # the operator's shim box stands square unless it carries a turn; the voxel's turns with it
        at, size, around = ((*self.shim_box, None)[:3] if self.shim_box is not None
                            else (position_mm, size_mm, turn))

        def columns(xyz, centre):
            x, y, z = (xyz - centre).T
            out = [np.ones(len(xyz)), x, y, z]
            if shim == "quadratic":
                out += [2.0 * z * z - x * x - y * y, x * z, y * z, x * x - y * y, x * y]
            return np.stack(out if shim != "mean" else out[:1], axis=1)

        # the last fit is kept: every voxel under one shim box asks for the same one
        key = (shim, tuple(np.ravel(at).tolist()), tuple(np.ravel(size).tolist()),
               None if around is None else np.asarray(around).tobytes())
        if self._fit[0] != key:
            values, weights = self.volume.box(at, size, around)
            keep = (weights > 0.0) & (values != 0.0)  # the void beyond the map's head fits nothing
            if shim == "none" or not keep.any():
                self._fit = (key, None, None)
            else:
                planned = self.volume.centres(at, size, around)[keep]
                centre = np.average(planned, axis=0, weights=weights[keep])
                root = np.sqrt(weights[keep])
                fit, *_ = np.linalg.lstsq(columns(planned, centre) * root[:, None],
                                          values[keep].astype(np.float64) * root, rcond=None)
                self._fit = (key, centre, fit)
        _, centre, fit = self._fit
        if fit is None or len(xyz_mm) == 0:
            return np.zeros(len(xyz_mm))
        return columns(np.asarray(xyz_mm, dtype=np.float64), centre) @ fit

    #************#
    #   kernel   #
    #************#
    def kernel(self, position_mm, size_mm, t_s, shim=None, bins=256, shim_at_mm=None,
               turn=None):
        """The complex dephasing kernel k(t) of a voxel box on a time grid.

        The post-shim box offsets are histogrammed with their overlap weights (the
        isochromat weights), then k(t) = sum_b w_b exp(i 2 pi f_b t); `shim` as for
        `offsets`, None taking the map's default. A box outside the map dephases
        nothing.
        """
        t = np.asarray(t_s, dtype=np.float64)
        offsets, overlap = self._shimmed(position_mm, size_mm, shim, shim_at_mm, turn)
        if offsets.size == 0:
            return np.ones_like(t, dtype=np.complex64)
        return self._dephasing(offsets, overlap, t, bins)

    #***************#
    #   linewidth   #
    #***************#
    def linewidth(self, position_mm, size_mm, shim=None, shim_at_mm=None, turn=None):
        """The width in Hz the field gives a line of the voxel box after the shim: the full
        width at half maximum of the box's dephased line under a 1 Hz Lorentzian (which
        keeps a perfect shim finite), between the outermost crossings (a coarse map's cells
        give a comb of lines, one width); `shim`, `shim_at_mm` and `turn` as for `kernel`."""
        t = np.arange(8192) / 1000.0
        line = np.fft.fft(self.kernel(position_mm, size_mm, t, shim, shim_at_mm=shim_at_mm,
                                      turn=turn) * np.exp(-np.pi * t), 8 * t.size).real
        above = np.flatnonzero(np.fft.fftshift(line) > 0.5 * line.max())
        return float((above[-1] - above[0] + 1) * 1000.0 / (8 * t.size))

    def groups(self, position_mm, size_mm, t_s, count, shim=None, bins=256, shim_at_mm=None,
               spread_hz=0.0, turn=None):
        """The box's post-shim offsets split into `count` groups of equal weight along
        the offset axis, as [(mean_hz, weight, kernel)]: each group's mean offset, its
        share of the box, and its own dephasing kernel, so the weighted kernels sum
        to `kernel`. What a sequence does at an offset (an editing pulse off its
        band, a selective pulse off its line) can then be played per group at the
        group's mean. An empty box is one group at rest.

        `spread_hz` smears every cell's offset by a Gaussian of that FWHM (the
        microscopic field below the map's resolution, scan.defaults lineshape.gauss_hz)
        before the split, so the groups carry the spread and their kernels sum to
        `kernel` times the Gaussian's envelope: a spin is then played at the frequency
        it actually has, not at the map's mean over its cell."""
        t = np.asarray(t_s, dtype=np.float64)
        offsets, overlap = self._shimmed(position_mm, size_mm, shim, shim_at_mm, turn)
        if offsets.size == 0:
            return [(0.0, 1.0, np.ones_like(t, dtype=np.complex64))]
        # the spread as Gauss-Hermite nodes: every cell sits at each node with the node's share
        nodes, shares = (np.polynomial.hermite_e.hermegauss(32) if spread_hz > 0.0
                         else (np.zeros(1), np.ones(1)))
        shifts = spread_hz / (2.0 * np.sqrt(2.0 * np.log(2.0))) * nodes
        shares = shares / shares.sum()
        # one fine weighted histogram along the offset axis (`bins` per group, the kernel's
        # resolution), each bin's weight and first moment, in place of the sorted points: a
        # fine map's cells at 32 nodes each are millions of points
        total = bins * count
        lo, hi = offsets.min() + shifts.min(), offsets.max() + shifts.max()
        width = max((hi - lo) / total, 1e-12)
        weight, moment = np.zeros(total), np.zeros(total)
        for shift, share in zip(shifts, shares):
            at = np.minimum(((offsets + shift - lo) / width).astype(int), total - 1)
            weight += np.bincount(at, overlap * share, total)
            moment += np.bincount(at, overlap * share * (offsets + shift), total)
        # equal shares of the weight along the axis; a bin astride a boundary is split between
        # its groups by the share on each side
        share = np.cumsum(weight) / weight.sum()
        start = share - weight / weight.sum()
        out = []
        for g in range(count):
            part = np.clip(np.minimum(share, (g + 1) / count) - np.maximum(start, g / count),
                           0.0, None)
            inside = part > 0.0
            if inside.any():
                w, centres = part[inside] * weight.sum(), moment[inside] / weight[inside]
                out.append((float((w * centres).sum() / w.sum()), float(w.sum() / weight.sum()),
                            self._summed(w / w.sum(), centres, t)))
        return out

    @staticmethod
    def _dephasing(offsets, overlap, t, bins):
        """sum_b w_b exp(i 2 pi f_b t) over a weighted histogram of the offsets."""
        counts, edges = np.histogram(offsets, bins=bins, weights=overlap)
        sums, _ = np.histogram(offsets, bins=edges, weights=overlap * offsets)
        filled = counts > 0
        centres = sums[filled] / counts[filled]  # per-bin mean, exact for narrow content
        return FieldMap._summed(counts[filled] / counts.sum(), centres, t)

    @staticmethod
    def _summed(weights, centres, t):
        """sum_b w_b exp(i 2 pi f_b t) over the times `t`, complex64: on an even time grid
        as one matrix product (`exponentials`), otherwise an exponential per bin and time."""
        n = t.size
        step = (t[-1] - t[0]) / max(n - 1, 1)
        if n < 64 or not np.allclose(t, t[0] + step * np.arange(n), rtol=0.0,
                                     atol=1e-9 * abs(step)):
            return (weights[:, None] * np.exp(2j * np.pi * centres[:, None] * t[None, :])
                    ).sum(axis=0).astype(np.complex64)
        return exponentials(weights, 2j * np.pi * centres, t[0], step, n).astype(np.complex64)
