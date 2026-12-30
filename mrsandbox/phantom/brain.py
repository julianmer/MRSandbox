####################################################################################################
#                                             brain.py                                             #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 03/09/26                                                                                #
#                                                                                                  #
# Purpose: The virtual brain: continuous tissue probability maps with a world affine, answering    #
#          one question for any voxel box in millimetres: what fractions of grey matter, white     #
#          matter, and CSF sit inside. Every preset is fetched on first use through resources      #
#          (ICBM152 from TemplateFlow, BigBrain-MR from Zenodo); your own maps load through the    #
#          same interface. The wheel ships no data.                                                #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import numpy as np

from mrsandbox.database import tissue
from mrsandbox.params import Tissues
from mrsandbox.phantom import regions
from mrsandbox.phantom.volume import Volume


#**************************************************************************************************#
#                                            Class Brain                                           #
#**************************************************************************************************#
#                                                                                                  #
# Tissue probability maps plus the affine that places them in world millimetres.                   #
#                                                                                                  #
#**************************************************************************************************#
class Brain:
    """Tissue probability maps plus the affine that places them in world millimetres.

    Args:
        gm, wm, csf: Probability volumes with a shared shape, values in [0, 1].
        affine: 4x4 voxel-to-world matrix (world coordinates in mm).
        name: Identifier stored in provenance.
        fat: Optional map of the fat-bearing tissue around the skull, an array on the
            same grid or a Volume on its own; with it the lipid layer is that tissue,
            without it the brain boundary.
        regions: Optional region of every cell on the same grid (indices into
            phantom.regions REGIONS), or "cerebra" for the CerebrA atlas carried onto the
            grid on first use (a brain in the MNI frame); without it the brain has no
            regions and every metabolite follows its tissue alone.
    """

    # the NIHPD pediatric templates, one per age band in years (resources.icbm NIHPD_BANDS)
    PRESETS = ("icbm152", "bigbrain_mr", "qsm_rc2", "colin27", "nihpd_4.5-18.5", "nihpd_4.5-8.5",
               "nihpd_7-11", "nihpd_7.5-13.5", "nihpd_10-14", "nihpd_13-18.5")

    # the water content per tissue class that anchors the water signal (phantom.water): the
    # newest measurement (database.tissue WATER_CONTENT)
    water_content = tissue.WATER_CONTENT

    # BigBrain-MR atlas labels (Sainz Martinez et al. 2023, Table I) grouped by tissue.
    # Stated conventions for the mixed structures: the brainstem counts as white matter,
    # the ventral diencephalon and pineal gland as gray matter.
    BIGBRAIN_TISSUES = {
        "wm": (1, 4, 13),
        "gm": (2, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20),
        "csf": (3,),
    }

    # QSM challenge 2.0 head labels (resources.qsm LABELS) grouped by tissue. Stated:
    # the deep nuclei count as gray matter, blood and calcification as no tissue, and
    # the extracranial soft tissue (the deposit's "muscle"; its "fat" label is empty, so
    # scalp fat and muscle are one class) is the fat-bearing layer, beyond the bone only:
    # the same label also lines the brain as the meninges. SCALP_FROM_MM parts the two
    # sheets and SCALP_MM is where a brain without a fat map takes its scalp to lie, both
    # in mm from the brain as the head's labels place them.
    QSM_TISSUES = {"gm": (1, 2, 3, 4, 5, 6, 7, 9), "wm": (8,), "csf": (10,), "fat": (15,)}
    SCALP_FROM_MM, SCALP_MM = 6.0, (9.0, 15.0)

    #**********#
    #   init   #
    #**********#
    def __init__(self, gm, wm, csf, affine, name="custom", fat=None, regions=None):
        maps = tuple(np.asarray(m, dtype=np.float32) for m in (gm, wm, csf))
        if not (maps[0].shape == maps[1].shape == maps[2].shape):
            raise ValueError("gm, wm, and csf maps must share one shape")
        self.fat = (fat if fat is None or isinstance(fat, Volume)
                    else Volume(np.asarray(fat, dtype=np.float32), affine, name=name))
        self.maps = Volume(np.stack(maps, axis=-1), affine, name=name)
        self.gm, self.wm, self.csf = (self.maps.data[..., i] for i in range(3))
        self.affine = self.maps.affine
        self.name = name
        self._shell = None
        self._regions = regions

    #*************#
    #   loading   #
    #*************#
    @classmethod
    def load(cls, name="icbm152", fat=None):
        """Load a named brain preset; its maps are fetched on first use and cached. A
        "nihpd_<band>" preset is the pediatric template of that age band, a child's tissue in
        the ICBM152 frame; "colin27" one subject's fuzzy classes with the scalp's fat as the
        fat layer. `fat="qsm_rc2"` lends a preset without a scalp the fat-bearing layer
        of the QSM challenge head, carried into its world (resources.QSMHead.fat; the head's
        files are placed by hand)."""
        if name not in cls.PRESETS:
            raise KeyError(f"unknown brain {name!r}; known: {', '.join(cls.PRESETS)}")
        if fat is not None:
            from mrsandbox.resources.qsm import QSMHead

            if fat != "qsm_rc2" or name == "qsm_rc2":
                raise KeyError(f"unknown fat layer {fat!r} for {name!r}; known: qsm_rc2, for "
                               f"icbm152 and bigbrain_mr")
            brain = cls.load(name)
            brain.fat = QSMHead.fat(name)
            return brain
        if name == "bigbrain_mr":
            return cls._load_bigbrain()
        if name == "qsm_rc2":
            return cls._load_qsm()
        if name == "colin27":
            return cls._load_colin27()
        import nibabel as nib

        from mrsandbox.resources import Resources

        images = {
            label: nib.load(str(Resources.path(f"{name}/{label}_2mm")))
            for label in ("gm", "wm", "csf")
        }
        return cls(
            gm=images["gm"].get_fdata(),
            wm=images["wm"].get_fdata(),
            csf=images["csf"].get_fdata(),
            affine=images["gm"].affine,
            name=name,
            regions="cerebra",
        )

    @classmethod
    def _load_bigbrain(cls):
        """The BigBrain-MR atlas at 800 um, tissue maps from the 20-ROI labels.

        The label volume is fetched from Zenodo on first use (about half a megabyte)
        and cached; partial volumes at voxel boundaries emerge from box averaging the
        binary tissue masks, exactly as for probability maps. The shipped files carry
        no world origin (the affine is a bare 0.8 mm scaling), so by stated convention
        the origin is moved to the volume centre (Volume.load), which puts (0, 0, 0)
        mid brain the way ICBM coordinates do.
        """
        volume = Volume.load("bigbrain_mr/labels_800um")
        labels = np.asarray(volume.data, dtype=np.uint8)
        masks = {
            tissue: np.isin(labels, cls.BIGBRAIN_TISSUES[tissue]).astype(np.float32)
            for tissue in ("gm", "wm", "csf")
        }
        return cls(gm=masks["gm"], wm=masks["wm"], csf=masks["csf"],
                   affine=volume.affine, name="bigbrain_mr",
                   regions=regions.numbered(labels, regions.BIGBRAIN))

    @classmethod
    def _load_qsm(cls):
        """The QSM challenge 2.0 head at 0.64 mm: a whole head, so the skull, the air,
        and the extracranial tissue are labelled and the fat layer has its geometry.
        The deposit is not redistributed; `Resources.path` says where to get it and
        where to place it (resources.qsm)."""
        volume = Volume.load("qsm_rc2/labels")
        labels = np.asarray(volume.data, dtype=np.uint8)
        masks = {tissue: np.isin(labels, members).astype(np.float32)
                 for tissue, members in cls.QSM_TISSUES.items()}
        masks["fat"] = cls.scalp(masks["fat"], masks["gm"] + masks["wm"] + masks["csf"],
                                 volume.affine)
        return cls(affine=volume.affine, name="qsm_rc2", **masks)

    @classmethod
    def _load_colin27(cls):
        """The Colin27 2008 fuzzy phantom: one subject's tissue classes at 0.5 mm, each a
        fraction of the cell (resources.colin27), of which grey, white and CSF, and the
        scalp's fat with the skull's marrow as the fat-bearing layer (the classes part the
        scalp's fat from its muscle, so no distance rule is needed)."""
        import nibabel as nib

        from mrsandbox.resources import Resources

        images = {label: nib.load(str(Resources.path(f"colin27/{label}")))
                  for label in ("gm", "wm", "csf", "fat", "marrow")}
        # the files hold the fractions, 0 to 1; their header's slope is NaN, under which
        # nibabel's scaled read shrinks them, so they are read as stored
        maps = {label: np.asarray(image.dataobj.get_unscaled(), dtype=np.float32)
                for label, image in images.items()}
        return cls(gm=maps["gm"], wm=maps["wm"], csf=maps["csf"], affine=images["gm"].affine,
                   name="colin27", fat=maps["fat"] + maps["marrow"], regions="cerebra")

    #***********#
    #   scalp   #
    #***********#
    @classmethod
    def scalp(cls, layer, brain, affine):
        """The part of a soft tissue layer that lies beyond the bone, SCALP_FROM_MM or
        more from the brain: the sheet that lines the brain is not fat."""
        import scipy.ndimage

        cell = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
        distance = scipy.ndimage.distance_transform_edt(brain < 0.5, sampling=cell)
        return (layer * (distance >= cls.SCALP_FROM_MM)).astype(np.float32)

    @classmethod
    def from_maps(cls, gm, wm, csf, affine, name="custom", fat=None):
        """Wrap your own probability maps (for example an MPRAGE segmentation)."""
        return cls(gm=gm, wm=wm, csf=csf, affine=affine, name=name, fat=fat)

    #**************#
    #   geometry   #
    #**************#
    @property
    def shape(self):
        """Map shape in voxels."""
        return self.gm.shape

    #**********************#
    #   tissue fractions   #
    #**********************#
    def fractions(self, position_mm, size_mm, turn=None):
        """Mean tissue fractions inside a voxel box, the map cells weighted by their
        overlap with the box (see phantom.Volume).

        Args:
            position_mm: Voxel centre in world millimetres (x, y, z).
            size_mm: Edge length of the cubic voxel in millimetres, or the three
                (x, y, z) edges of an anisotropic box.
            turn: The box's rotation from its own frame to the world's, or None.

        Returns:
            Tissues(gm, wm, csf) mean probabilities; all zero when the box lies
            outside the maps.
        """
        mean = self.maps.mean(position_mm, size_mm, turn)
        if mean is None:
            return Tissues(gm=0.0, wm=0.0, csf=0.0)
        return Tissues(gm=float(mean[0]), wm=float(mean[1]), csf=float(mean[2]))

    #*************#
    #   regions   #
    #*************#
    @property
    def regions(self):
        """The region of every cell (indices into phantom.regions REGIONS) as a Volume on the
        maps' grid, an atlas named at construction carried onto it on first use; None for a
        brain without regions."""
        if isinstance(self._regions, str):
            self._regions = regions.resample(*getattr(regions, self._regions)(), self.affine,
                                             self.shape)
        if self._regions is not None and not isinstance(self._regions, Volume):
            self._regions = Volume(np.asarray(self._regions, dtype=np.uint8), self.affine,
                                   name=self.name)
        return self._regions

    def parts(self, position_mm, size_mm, turn=None, soft_mm=None):
        """The tissue fractions inside a voxel box split by region, {region: Tissues}, the
        parts summing to `fractions`; each cell belongs to the regions by memberships smoothed
        over `soft_mm` (regions.SOFT_MM when None, 0 the atlas's hard borders), so a level
        ramps across a border instead of stepping; empty for a brain without regions or a
        box outside the maps."""
        if self.regions is None:
            return {}
        values, weights = self.maps.box(position_mm, size_mm, turn)
        span = self.regions._span(position_mm, size_mm, turn)
        total = weights.sum()
        if span is None or total <= 0.0:
            return {}
        # the labels around the box as far as the smoothing reaches, the box's cells inside
        first, last = span[0], span[1]
        soft = regions.SOFT_MM if soft_mm is None else float(soft_mm)
        sigma = soft / np.linalg.norm(self.affine[:3, :3], axis=0) / np.sqrt(8.0 * np.log(2.0))
        margin = np.ceil(3.0 * sigma).astype(int)
        low = np.maximum(first - margin, 0)
        high = np.minimum(last + margin, np.asarray(self.regions.shape[:3]) - 1)
        labels = self.regions.data[tuple(slice(lo, hi + 1) for lo, hi in zip(low, high))]
        inside = tuple(slice(f - lo, l - lo + 1) for f, l, lo in zip(first, last, low))
        weights = weights / total
        parts = {}
        for index, membership in regions.memberships(labels, sigma).items():
            weighed = weights * membership[inside]
            sums = [float((weighed * values[..., k]).sum()) for k in range(3)]
            if sum(sums) > 0.0:
                parts[regions.REGIONS[index]] = Tissues(*sums)
        return parts

    def region(self, position_mm, size_mm, turn=None):
        """The region most of a voxel box's tissue lies in (phantom.regions REGIONS): the
        voxel's place by name; None for a brain without regions or a box outside the maps."""
        parts = self.parts(position_mm, size_mm, turn)
        return max(parts, key=lambda region: sum(parts[region])) if parts else None

    #******************#
    #   lipid weight   #
    #******************#
    def lipid_weight(self, position_mm, size_mm, turn=None):
        """Fraction of the voxel box that holds scalp, the fat layer.

        A brain with a `fat` map weighs the box by that tissue. The tissue probability
        maps of the other presets carry no scalp, so the shell SCALP_MM from the brain
        stands in for it (the distance the scalp keeps on the QSM head, beyond the
        meninges and the bone): a voxel that touches the cortex holds none, as in vivo,
        and one that reaches a centimetre beyond the brain clips it. Counted only when
        the box holds brain as well.
        """
        if self.fat is None:
            values, weights = self.maps.box(position_mm, size_mm, turn)
            if (weights.sum() <= 0.0
                    or not bool((values.sum(axis=-1)[weights > 0.0] > 0.5).any())):
                return 0.0
        mean = self.layer.mean(position_mm, size_mm, turn)
        return 0.0 if mean is None else float(mean)

    @property
    def layer(self):
        """The fat layer as a Volume: the `fat` map, or without one the shell SCALP_MM
        from the brain, built on first use."""
        if self.fat is not None:
            return self.fat
        if self._shell is None:
            import scipy.ndimage

            cell = np.linalg.norm(self.affine[:3, :3], axis=0)
            distance = scipy.ndimage.distance_transform_edt(self.maps.data.sum(axis=-1) < 0.5,
                                                            sampling=cell)
            shell = (distance >= self.SCALP_MM[0]) & (distance <= self.SCALP_MM[1])
            self._shell = Volume(shell.astype(np.float32), self.affine,
                                 name=self.name + "/scalp")
        return self._shell

    #**********************#
    #   saturation slabs   #
    #**********************#
    def saturation_slabs(self, center_mm, thickness_mm, count=8, gap_mm=2.0):
        """The outer-volume suppression slabs of an axial slice, laid along the scalp as an
        operator lays them: `count` slabs with their normals evenly round the slice's plane,
        each from `gap_mm` beyond the outermost tissue along its normal (a face tangent to the
        brain, which it leaves alone) to `gap_mm` beyond the outermost fat, ((axis, centre_mm,
        thickness_mm[, normal]), ...) in mm from `center_mm`, as
        sequences.OuterVolumeSuppression takes them; a slab along x or y stands on its axis,
        the others carry their normal. The fat in the corners between two slabs' faces and
        the brain stays, as it does on a scanner. Empty where the slice holds no tissue."""
        centre = np.asarray(center_mm, dtype=np.float64)
        box = (1.0e4, 1.0e4, float(thickness_mm))
        held = []
        for volume in (self.maps, self.layer):
            values, weights = volume.box(centre, box)
            there = (values.sum(axis=-1) if values.ndim == 4 else values) * weights > 0.5
            held.append(volume.centres(centre, box)[there] - centre)
        brain, fat = held
        slabs = []
        for angle in 2.0 * np.pi * np.arange(count) / count:
            normal = np.round([np.cos(angle), np.sin(angle), 0.0], 12)
            if not brain.size or not fat.size:
                continue
            inner, outer = (brain @ normal).max() + gap_mm, (fat @ normal).max() + gap_mm
            if outer <= inner:
                continue
            axis = int(abs(normal[1]) > abs(normal[0]))
            slabs.append(("xy"[axis], float(normal[axis] * (inner + outer) / 2.0),
                          float(outer - inner)) if abs(normal[axis]) == 1.0
                         else ("xy"[axis], float((inner + outer) / 2.0), float(outer - inner),
                               tuple(float(n) for n in normal)))
        return tuple(slabs)

    def lipid_cells(self, position_mm, size_mm, turn=None):
        """The fat inside a box, cell by cell: (offsets, volumes) with the cell centres
        in mm from the box centre along the box's own axes, (n, 3), and the fat each
        holds inside the box in cubic mm, (n,); empty outside the layer."""
        values, weights = self.layer.box(position_mm, size_mm, turn)
        held = (values * weights).ravel()
        if held.size == 0 or held.sum() <= 0.0:
            return np.empty((0, 3)), np.empty(0)
        keep = held > 0.0
        centres = self.layer.centres(position_mm, size_mm, turn).reshape(-1, 3)[keep]
        cell_mm3 = abs(float(np.linalg.det(self.layer.affine[:3, :3])))
        offsets = centres - np.asarray(position_mm, dtype=np.float64)
        return (offsets if turn is None else offsets @ turn), held[keep] * cell_mm3

    def lipid_offset(self, position_mm, size_mm, turn=None):
        """Where the fat layer sits: the centroid of the box's fat (the `layer` cells
        `lipid_weight` counts) relative to the voxel centre, in millimetres along the
        box's own axes; zeros when the box holds none."""
        source = self.layer
        values, weights = source.box(position_mm, size_mm, turn)
        if weights.sum() <= 0.0:
            return np.zeros(3)
        outside = weights * values
        if outside.sum() <= 0.0:
            return np.zeros(3)
        centres = source.centres(position_mm, size_mm, turn).reshape(-1, 3)
        offset = (np.average(centres, axis=0, weights=outside.ravel())
                  - np.asarray(position_mm, dtype=np.float64))
        return offset if turn is None else offset @ turn
