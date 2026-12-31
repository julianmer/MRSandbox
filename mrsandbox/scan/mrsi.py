####################################################################################################
#                                              mrsi.py                                             #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 05/09/26                                                                                #
#                                                                                                  #
# Purpose: The spatial dimension: an MRSI slice as a lattice of voxels over the virtual brain.     #
#          One realized truth serves the whole acquisition; spatial contrast emerges from the      #
#          physics (tissue fractions, the lipid ring at the boundary, per-voxel B0 dephasing,      #
#          per-position coil sensitivities), and the result is NIfTI-MRS with real spatial         #
#          dimensions and a world affine.                                                          #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import concurrent.futures
import copy
import dataclasses
import json
import numbers
import os

import numpy as np

from mrsandbox.scan.multiplex import run_tracks
from mrsandbox.scan.voxel import (CARRIER_PPM, draw, nifti_mrs, noise_scale, receiver_noise,
                                  scanner_fields, stream)
from mrsandbox.sequences.events import (CoherenceFilter, Delay, Projection, Pulse, Sequence,
                                        ShapedPulse)


#**************************************************************************************************#
#                                             Class Raw                                            #
#**************************************************************************************************#
#                                                                                                  #
# What the scanner hands over of one MRSI acquisition: k-space before any reconstruction.          #
#                                                                                                  #
#**************************************************************************************************#
@dataclasses.dataclass
class Raw:
    """What the scanner hands over of one MRSI acquisition: k-space before any reconstruction.

    One row per excitation, its samples in the order the receiver reads them. A sample at
    k is the sum over the cells of their signal times exp(-2 pi i k r), r the cell's place
    from the lattice's centre (a uniform object of unit cells gives the cell count at the
    centre of k), in the engine's frame, 0 ppm on the carrier; `MRSI.reconstruct` gives
    the file `MRSI.acquire` gives.

    Args:
        data: The samples, (excitations, samples, coils) complex64; one channel without an
            array.
        k_per_m: Where each sample is asked to lie in k-space, (excitations, samples, 2 or
            3) in cycles per metre along x, y and, for a slab, z: the nominal places (the
            gradients' response takes the samples themselves off them).
        t_s: When each sample of an excitation is read, (samples,) in seconds from the
            first.
        dwell_s: The spectral dwell, the time between two visits of one place in k-space.
        header: The NIfTI-MRS header extension of the acquisition (MRSI.acquire's).
    """

    data: np.ndarray
    k_per_m: np.ndarray
    t_s: np.ndarray
    dwell_s: float
    header: object


#**************************************************************************************************#
#                                            Class MRSI                                            #
#**************************************************************************************************#
#                                                                                                  #
# One MRSI slice acquisition: a grid of voxels sharing one realized parameter tree.                #
#                                                                                                  #
#**************************************************************************************************#
class MRSI:
    """One MRSI slice acquisition: a grid of voxels sharing one realized parameter tree.

    The lattice lies in the axial plane at the given centre; every grid point is a
    full Voxel, so tissue weighting, water, lipids, macromolecules, B0 dephasing, and
    coil reception all apply per position. With `oversampling` above one, the object is
    simulated on a finer source grid and phase encoded through k-space: the acquisition
    keeps only the central matrix of k, which imprints the real point spread function
    (Gibbs ringing, the lipid ring bleeding inward).

    The k-space conventions, exactly: after the spatial FFT the acquired grid holds the
    centred k indices p = i - n//2 per axis, so DC sits at index n//2 and an even
    matrix carries its single Nyquist row at p = -n/2. `weighting="hamming"` multiplies
    k by the DC-centred window w(p) = 0.54 + 0.46 cos(pi p / (n/2)) per axis (w(0) = 1,
    so a uniform object keeps its amplitude; w = 0.08 at the Nyquist edge). Note that
    numpy's window peaks between samples on an even grid and would both attenuate DC
    and shift the point spread function by half a k step. `sampling="elliptical"`
    measures only the encodes with (2 px / nx)^2 + (2 py / ny)^2 <= 1, edge inclusive,
    the standard reduced phase encoding (Maudsley et al. 1994): the corners (about
    1 - pi/4, one fifth of the encodes) are never measured and stay zero, buying
    acquisition time for a slightly broader response function. `sampling` also accepts
    an explicit (nx, ny) array multiplying k, ordered like the acquired grid with DC at
    (nx//2, ny//2): booleans give an arbitrary measured-point mask, floats an arbitrary
    acquisition density. Amplitudes are normalized so full sampling of a uniform object
    is exactly the identity.

    The slab is shaped in z by `profile`: the given weights are the relative excitation
    at the centres of that many equal sub-slabs spanning thickness_mm, every source
    cell renders one voxel per sub-slab, and the cell signal is their weighted mean.
    The ideal box slab is the all-ones profile (the default, one sub-slab); a soft
    profile both tapers what the slab edges see and loses the total signal a real soft
    excitation loses. "gaussian" gives the truncated Gaussian of the pulse factories
    (de Graaf 2019 Eq 5.15 at 1 percent truncation, seven sub-slabs) over the slab's whole
    thickness: thickness_mm is the slab from edge to edge, where the Gaussian has fallen to
    1 percent, and 0.39 of it is the width at half height; an explicit array supplies any
    measured or computed profile, e.g. one read off the engine's own slice-profile
    machinery. Rendering cost scales with the number of sub-slabs.

    With `averages`, the weighting becomes a real acquisition-weighted averaging scheme
    (Pohmann and von Kienlin 2001): every encode is acquired NA(k) = round(averages
    times W(k)) times, W being the product the sampling and weighting knobs already
    define (all ones bare). The signal then carries the realized quantized weighting
    NA(k)/NA(0), receiver noise enters per encode in k-space with standard deviation
    proportional to sqrt(NA(k)) (encodes rounded to zero are never measured and
    contribute neither signal nor noise), and the header records the realized map and
    the total transient count, the scan time currency. Without `averages` the
    weighting is the reconstruction's filter on k, on the signal and the noise alike.
    Either way the noise is drawn per k-space sample (`acquire_raw`), one excitation's
    at the cell's volume, and a voxel holds what the reconstruction makes of it.

    An acquisition takes its excitations one repetition time apart, and the scanner and
    the subject evolve across them as over a single voxel's transients
    (Multiplex.transients): Augmentrum's TransientSynthesizer draws, from the truth's
    run leaves, a frequency, a phase, an amplitude and a Lorentzian broadening per
    transient (the drift, the wander, the breathing, the jitters, the motion events'
    kicks) with the heart's swings on them, and each multiplies its excitation's
    samples in k-space, a exp(-pi L t) exp(i (2 pi f t + phi)) over the readout's own
    times. The heart's swing of the signal goes by each cell's CSF (a cell's sub-slabs
    share their mean). With run.motion_mm above zero every motion event also moves the
    head by a step of that size in a random direction, for the event's transients and
    for good when it is persistent: along the encoded axes the tissue moves as the
    cells hold it, a phase ramp over k (through a slice, and under a localized
    design's box, which stays with the scanner, the move is not played). The exam's
    spurious echo stays whole in every excitation. The header records the realized
    tracks per transient, so corrections can be scored against the truth; `run=False`
    is the still scanner and subject.

    A readout that runs through k (an EPSI's sweeps, a trajectory) is held against the
    scanner's gradients: `gradients` states the amplitude and the slew rate it asks, and
    one past the scanner's limits refuses to acquire (`limits=False` plays it anyway).
    Its own waveform also passes the scan's gradient response, the one the voxels play
    their design through (a measured impulse response, VirtualScan girf, else the
    truth's drawn exponential terms): what that induces from the readout's start takes
    every sample off its nominal place (the first-order terms, about the isocentre)
    and turns it (the B0 term), and each sample holds the cells as they are at its own
    time at the place it was taken to. The reconstruction, and `Raw.k_per_m`, keep the
    nominal places, as a scanner without a trajectory correction does. Gradient leaves
    of zero leave the samples where they are asked.

    Under a field map the acquisition has one shim, as on a scanner: fitted over the
    lattice's whole extent (or over the shim box the operator set on the map), at the
    map's order, and every cell sits under its fields. A cell then keeps its own mean
    offset, which moves its lines, and the part of the field's slope the one shim cannot
    take, which broadens them. The water plays the design in eight groups of the cell's
    field, each at its own offset (VirtualScan water_groups, eight for a lattice unless
    set), so a water suppression train misses the water where the field puts it off the
    train's band; the other sources see the field in their pulses with VirtualScan
    field_groups. `shim="cells"` shims every cell on its own, the idealization.

    Saturation slabs before a design without a box (outer-volume suppression: a pulse
    under a gradient followed by a filter keeping the longitudinal magnetization alone)
    lie where the design puts them from the lattice's centre (`box_center_mm`), tilted
    ones along their normals. Each slab is probed alone with an uncoupled spin: what it
    leaves of the longitudinal magnetization along its normal, displaced for another
    shift by its distance over the slab's gradient. A cell the slabs take nothing from
    (within SAME, for the two ends of the spectrum) plays the design without the slabs'
    pulses, their time kept, and shares its lines with the others. A cell under a slab
    plays the design at its own place: its water and its fat through the slabs' pulses
    there, recovering after them, and its metabolites as the lines without the slabs,
    each weighed by what the slabs leave of its spins over the cell at the cell's
    transmit field (a factor per metabolite, the mean over the spins its lines hold;
    their recovery in the few milliseconds after the slabs left out).

    A three-long `matrix` makes the acquisition a 3D slab: nz phase-encoded partitions
    of thickness_mm each, spanning nz times thickness_mm around the centre, output
    (nx, ny, nz, npoints). The sampling, weighting, and averages maps then extend over
    kz (the ellipse becomes the inscribed ellipsoid, Maudsley's spherical encoding, and
    the Hamming window multiplies separably along every encoded axis), while the
    excitation profile weights the partitions across the slab instead of sub-slabs
    (an explicit profile must then carry one weight per partition). The z axis is
    phase encoded at the acquired resolution: oversampling refines in plane only.

    `trajectory` replaces the one-encode-per-excitation CSI readout with an echo
    planar traversal (EPSI): within every spectral dwell the ADC sweeps the whole kx
    axis (one sample per kx line), so each k line is sampled at its own visit time
    inside the period. The samples are exact FID values at those times, which is the
    whole physics: off-resonance phase accrues during the traversal, T2 star decays
    across it, and "epsi-bidirectional" (alternating sweep direction, no flyback)
    shows the classic odd-even ghost at half the spectral width, while "epsi" flies
    back between sweeps. `dead_time_s` is the finite flyback (or turnaround) time at
    the end of every sweep: the nx visits then compress into dwell_s - dead, spaced
    dwell_s / (nx + n_dead) with the dead time quantized to n_dead of those fine
    steps (the realized value is recorded); zero idealizes it away. ky stays phase
    encoded, and a slab additionally phase encodes its kz partitions, every partition
    sharing the kx visit clock. The header records the kx visit order so
    reconstruction can be scored against it; the standard reconstruction here ignores
    the visit times, as an uncorrected recon would. Any 2-D trajectory of Augmentrum's
    registry (rosette_2d, concentric_rings_2d, spiral_2d, ...) plays the same way:
    Augmentrum generates the shots for this lattice's geometry (`trajectory_params`
    are its parameters, e.g. n_shots or samples_per_ring), every shot traverses its
    samples once per spectral dwell (so every shot must carry the same sample count,
    the visit clock being shared), each sample reads the source at its visit time
    through Augmentrum's gridding NUFFT (the forward transform of the fine-grid
    image at that slot, Kaiser-Bessel), and the acquired grid is the density
    compensated adjoint of all samples, ignoring the visit times, scaled so a uniform
    object keeps its amplitude (one scalar gridding gain, stated). A trajectory
    composes with the z profile and with slab partitions, but not with oversampling,
    sampling, weighting, or averages.

    Stated limits: oversampling and its truncation PSF are in-plane only; the z profile
    is an excitation weighting, not a per-metabolite run under the slice gradient;
    trajectories run idealized gradients (the sweep timing is the model, not the
    gradient waveform).

    Args:
        scan: The VirtualScan to acquire with.
        center_mm: World centre of the slice or slab (x, y, z).
        matrix: Acquired grid, (nx, ny) for a slice or (nx, ny, nz) for a slab.
        voxel_mm: Nominal in-plane voxel edge (also the acquired grid spacing).
        thickness_mm: Slice thickness, or partition thickness of a slab; defaults to
            voxel_mm.
        oversampling: Source grid refinement per in-plane dimension; 1 gives ideal box
            voxels.
        weighting: None, or "hamming" k-space acquisition weighting.
        sampling: None (full Cartesian), "elliptical" corner-free coverage, or an
            explicit mask or density array matching the encoded grid.
        profile: None (an ideal box slab), "gaussian", or explicit excitation weights
            along z (per sub-slab for a slice, per partition for a slab).
        averages: None (one ideal acquisition per encode), or the transient count at
            the k-space centre of the acquisition-weighted scheme.
        trajectory: None (conventional CSI), "epsi" (flyback), "epsi-bidirectional"
            (alternating sweep direction), or the name of a 2-D Augmentrum trajectory.
        trajectory_params: Parameters of the Augmentrum trajectory.
        dead_time_s: Flyback or turnaround time at the end of every trajectory sweep,
            quantized to fine-grid samples; 0 idealizes it away.
        odd_sweeps: What sets the odd sweeps of "epsi-bidirectional" apart from the
            even ones beyond their direction, dict(delay_s, gain, phase_deg): a
            timing offset between the readout and its gradient (the k line is read
            that much off its nominal place, a linear phase across x), an amplitude
            factor, and a zero-order phase. They feed the ghost at half the spectral
            width; the ranges Weis et al. (Sci Rep 2025, s41598-025-28277-y)
            simulate between echo trains are 1 to 3.5 us, 0.7 to 1.3, and 20 to 60
            degrees, the phase the one that matters. None idealizes them away.
        box_center_mm: With a localized design on the scan (one with `Projection`
            events: its size is the box the lattice is excited in, as in PRESS or
            semi-LASER MRSI), the centre of that box; None takes the lattice's
            centre. Every cell then plays the design confined to itself, at its own
            place in the box, sorted axis by axis: along an axis where the two ends of
            the spectrum see the same pulse profile over the cell (within SAME of
            each other: no chemical shift displacement there) the cell is the box's
            centre times that profile, one complex factor with the passband's ripple
            in it, so cells that differ only there share their lines; a cell where a
            profile has died (under SILENT) stays silent; what remains, the cells at
            the box's edge where the displaced slabs part, is simulated place by
            place. An axis the lattice does not resolve (the slab of a slice) is one
            place for every cell. With saturation slabs and no box, the centre the
            slabs are placed from. Other designs excite every cell alike.
        tr_s: The repetition time, the clock of the run over the excitations; None takes
            the design's, 2 s for a design played once from equilibrium.
        order: The order the excitations are played in, every row of `acquire_raw` once
            (its j-th entry the excitation played j-th); None plays them as the rows
            lie, line by line. Under `averages` an encode's transients follow each
            other at its turn.
        run: Whether the scanner and the subject evolve over the excitations (see
            above); False holds both still.
        limits: Whether the readout is held against the scanner's gradient amplitude and
            slew rate (`gradients`): one the scanner cannot play then refuses to
            acquire. False plays any readout.
        shim: "lattice" (one shim over the lattice's extent, or over the field map's own
            shim box) or "cells" (every cell shimmed on its own).
    """

    SAME, SILENT = 0.01, 0.01
    PROBE_PPM = 4.7
    WORKERS = 2

    #**********#
    #   init   #
    #**********#
    def __init__(self, scan, center_mm=(0.0, 0.0, 0.0), matrix=(16, 16), voxel_mm=10.0,
                 thickness_mm=None, oversampling=1, weighting=None, sampling=None,
                 profile=None, averages=None, trajectory=None, trajectory_params=None,
                 dead_time_s=0.0, odd_sweeps=None, box_center_mm=None, tr_s=None, order=None,
                 run=True, limits=True, shim="lattice"):
        if weighting not in (None, "hamming"):
            raise ValueError(f"unknown weighting {weighting!r}; known: None, hamming")
        if shim not in ("lattice", "cells"):
            raise ValueError(f"unknown shim {shim!r}; known: lattice, cells")
        if averages is not None and (not isinstance(averages, numbers.Real)
                                     or int(averages) != averages or averages < 1):
            raise ValueError(f"averages must be a positive integer, got {averages!r}")
        self.averages = int(averages) if averages is not None else None
        self.scan = scan
        self.center_mm = tuple(float(x) for x in center_mm)
        self.matrix = tuple(int(n) for n in matrix)
        if len(self.matrix) not in (2, 3):
            raise ValueError(f"matrix must be (nx, ny) or (nx, ny, nz), got {matrix!r}")
        self.partitions = self.matrix[2] if len(self.matrix) == 3 else 1
        self.voxel_mm = float(voxel_mm)
        self.thickness_mm = float(thickness_mm) if thickness_mm is not None else self.voxel_mm
        self.oversampling = int(oversampling)
        self.weighting = weighting
        # z render voxels per cell: sub-slabs of one slice, or the slab's partitions
        renders = self.partitions if self.partitions > 1 else None
        if profile is None:
            self.profile = None
        elif isinstance(profile, str):
            if profile != "gaussian":
                raise ValueError(f"unknown profile {profile!r}; known: None, gaussian, or an array")
            steps = renders if renders is not None else 7
            tau = ((np.arange(steps) + 0.5) / steps) * 2.0 - 1.0
            self.profile = np.exp(np.log(0.01) * tau * tau)
        else:
            self.profile = np.asarray(profile, dtype=np.float64)
            if self.profile.ndim != 1 or self.profile.size < 1:
                raise ValueError("profile must be a one dimensional array of weights")
            if renders is not None and self.profile.size != renders:
                raise ValueError(f"a slab profile needs one weight per partition: "
                                 f"{self.profile.size} given for {renders} partitions")
        if sampling is None or (isinstance(sampling, str) and sampling == "elliptical"):
            self.sampling = sampling
        elif isinstance(sampling, str):
            raise ValueError(f"unknown sampling {sampling!r}; known: None, elliptical, or an array")
        else:
            mask = np.asarray(sampling, dtype=np.float32)
            if mask.shape != self.dims:
                raise ValueError(f"sampling mask shape {mask.shape} does not match the "
                                 f"encoded grid {self.dims}")
            self.sampling = mask
        nx, ny = self.source_matrix
        source_mm = self.voxel_mm / self.oversampling
        # in-plane the source grid refines with the oversampling; along z every source
        # cell holds its render voxels spanning the excited slab: the profile's
        # sub-slabs of the single slice, or one full-thickness box per slab partition
        span = self.thickness_mm * self.partitions
        nzr = renders if renders is not None else (
            self.profile.size if self.profile is not None else 1)
        sub = (source_mm, source_mm, span / nzr)

        # one shim for the acquisition, every cell under its fields: fitted over the lattice,
        # or over the box the operator set on the map; "cells" shims each cell on its own
        field = None if scan.field is None else copy.copy(scan.field)
        if field is not None:
            field.shim_box = (None if shim == "cells" else field.shim_box
                              if field.shim_box is not None
                              else (self.center_mm, (nx * source_mm, ny * source_mm, span)))
        self.shim_box = None if field is None else field.shim_box

        events = scan.sequence.events
        localized = any(isinstance(event, Projection) for event in events)
        # the saturation slabs of a design without a box: a pulse under a gradient, then a
        # filter keeping the longitudinal magnetization alone
        slabs = [] if localized else [
            event for event, after in zip(events, events[1:])
            if isinstance(event, ShapedPulse) and event.gradient_hz_per_mm
            and isinstance(after, CoherenceFilter) and after.orders == (0,)]
        self.box_center_mm = (tuple(float(c) for c in (box_center_mm if box_center_mm is not None
                                                       else center_mm))
                              if localized or slabs else None)
        kind = (self._excitation(scan, sub) if localized
                else (lambda position: ("whole", None, 1.0)))
        self.slabs, bare = [], scan
        if slabs:
            from mrsandbox.spins import SpinSystem

            # each slab as `_saturated` probes it: its normal, the shift of its place per ppm,
            # and the slab played alone and upright before an ideal 90; over this reach, with
            # an uncoupled spin at PROBE_PPM
            gamma = scan.database.gamma("1H")
            reach = np.hypot(nx * source_mm, ny * source_mm) / 2.0 + span / 2.0 + 2.0 * max(sub)
            self._probe = (SpinSystem(name="probe", nucleus="1H", shifts_ppm=(self.PROBE_PPM,),
                                      j_hz=((0.0,),), scale=1.0, gamma_mhz_t=gamma),
                           np.arange(-reach, reach + 0.125, 0.25), {})
            for slab in slabs:
                upright = copy.copy(slab)
                upright.gradient_normal = None
                self.slabs.append((
                    np.eye(3)["xyz".index(slab.gradient_axis)] if slab.gradient_normal is None
                    else np.asarray(slab.gradient_normal, dtype=np.float64),
                    gamma * scan.engine.b0_t / float(slab.gradient_hz_per_mm),
                    Sequence(upright, CoherenceFilter(0), Pulse(90.0)), slab.gradient_axis))
            # the points a cell is read at: 32 along every edge a slab's normal has a part of
            steps = (np.arange(32) + 0.5) / 32.0 - 0.5
            points = np.stack(np.meshgrid(*(
                steps * edge if any(normal[k] for normal, *_ in self.slabs) else np.zeros(1)
                for k, edge in enumerate(sub)), indexing="ij"), axis=-1).reshape(-1, 3)
            # the design without its slabs' pulses, their time kept: what a cell the slabs take
            # nothing from plays, and every cell's metabolites
            still = copy.copy(scan.sequence)
            still.events = tuple(Delay(event.duration_s)
                                 if any(event is slab for slab in slabs) else event
                                 for event in events)
            bare = scan.playing(still)
            kind = (lambda position: ("edge", self.box_center_mm, 1.0) if any(
                np.abs(self._saturated(np.subtract(position, self.box_center_mm) + points, ppm)
                       - 1.0).max() > self.SAME for ppm in (0.9, 4.7)) else ("whole", None, 1.0))
        self.cells = {"whole": 0, "interior": 0, "edge": 0, "silent": 0}
        self.silent, self.gains = set(), {}

        def cell(i, j):
            x, y, z0 = self.source_position(i, j)
            centres = z0 + ((np.arange(nzr) + 0.5) / nzr - 0.5) * span
            voxels = []
            for z in centres:
                position = (x, y, float(z))
                found, centre, gain = kind(position)
                self.cells[found] += 1
                voxels.append((bare if found == "whole" else scan).voxel(
                    position, sub, compiled=True, box_center_mm=centre,
                    box_axes="xyz" if self.partitions > 1 else "xy", field=field,
                    water_groups=scan.water_groups or 8))
                self.gains[voxels[-1]] = np.complex64(gain)
                if self.slabs and found == "edge":
                    # under a slab the water and the fat play the slabs at the cell's place; the
                    # metabolites take the lines without the slabs, each weighed by what the
                    # slabs leave of its spins over the cell
                    places = np.subtract(position, self.box_center_mm) + points

                    def weights(truth, places=places, voxel=voxels[-1]):
                        held = voxel._of(truth)
                        if "slabs" not in held:
                            # the spins the render keeps: the resonant nucleus, below the
                            # cutoff of an empirical downfield source
                            cutoff = scan.downfield.replaces_above_ppm
                            spins = [[(system.scale, ppm) for system in scan.systems(name)
                                      for k, ppm in enumerate(system.shifts_ppm)
                                      if (system.nuclei is None
                                          or system.nuclei[k] == system.nucleus)
                                      and (cutoff is None or ppm <= cutoff)]
                                     for name in truth.conc]
                            shifts = np.unique([ppm for own in spins for _, ppm in own])
                            left = dict(zip(shifts, self._saturated(
                                places, shifts, voxel.b1_scale(truth)).mean(axis=-1)))
                            held["slabs"] = np.array([
                                sum(scale * left[ppm] for scale, ppm in own)
                                / sum(scale for scale, _ in own) for own in spins])
                        return held["slabs"]

                    voxels[-1].metabolites_from = (
                        bare.voxel(position, sub, compiled=True, field=field), weights)
                if found == "silent":
                    self.silent.add(voxels[-1])
            return voxels

        self.voxels = [[cell(i, j) for j in range(ny)] for i in range(nx)]
        self.trajectory_params = dict(trajectory_params or {})
        self.shots, self.trajectory_meta = None, None
        if trajectory in (None, "epsi", "epsi-bidirectional"):
            if self.trajectory_params:
                raise ValueError("trajectory_params belong to an Augmentrum trajectory")
        elif isinstance(trajectory, str):
            self.shots, self.trajectory_meta = self._augmentrum_shots(trajectory)
        else:
            raise ValueError(f"unknown trajectory {trajectory!r}; known: None, epsi, "
                             f"epsi-bidirectional, or an Augmentrum trajectory name")
        self.trajectory = trajectory
        if trajectory is not None and (
                self.oversampling != 1 or self.weighting is not None
                or self.sampling is not None or self.averages is not None):
            raise ValueError("a trajectory composes only with the z profile and slab "
                             "partitions: oversampling, sampling, weighting, and "
                             "averages stay conventional CSI")
        if dead_time_s and trajectory is None:
            raise ValueError("dead_time_s needs a trajectory: conventional CSI has no sweep")
        if dead_time_s < 0.0:
            raise ValueError(f"dead_time_s must be non-negative, got {dead_time_s!r}")
        self.dead_time_s = float(dead_time_s)
        if odd_sweeps is not None and trajectory != "epsi-bidirectional":
            raise ValueError("odd_sweeps needs the epsi-bidirectional trajectory: the other "
                             "readouts have no odd sweeps")
        unknown = set(odd_sweeps or {}) - {"delay_s", "gain", "phase_deg"}
        if unknown:
            raise ValueError(f"unknown odd_sweeps keys {sorted(unknown)}; known: delay_s, gain, "
                             f"phase_deg")
        self.odd_sweeps = None if odd_sweeps is None else {
            "delay_s": 0.0, "gain": 1.0, "phase_deg": 0.0, **odd_sweeps}
        self.run, self.limits = bool(run), bool(limits)
        self.tr_s = float(next(tr for tr in (tr_s, scan.sequence.tr_s, 2.0) if tr is not None))
        excitations = len(self._readout(1, 1.0, 0)[0])
        self.order = np.arange(excitations) if order is None else np.asarray(order, dtype=int)
        if not np.array_equal(np.sort(self.order), np.arange(excitations)):
            raise ValueError(f"order must hold each of the {excitations} excitations once")

    #**************#
    #   geometry   #
    #**************#
    @property
    def dims(self):
        """The encoded k grid, (nx, ny) for a slice or (nx, ny, nz) for a slab."""
        return self.matrix if len(self.matrix) == 3 else self.matrix[:2]

    @property
    def source_matrix(self):
        """The simulated in-plane source grid, `oversampling` times finer than the
        acquisition."""
        return (self.matrix[0] * self.oversampling, self.matrix[1] * self.oversampling)

    @property
    def samples_per_period(self):
        """Readout samples inside one spectral dwell: the kx lines of an EPSI sweep,
        or the samples of every shot of an Augmentrum trajectory."""
        return self.matrix[0] if self.shots is None else self.shots.shape[1]

    def _augmentrum_shots(self, name):
        """The shots of a named Augmentrum trajectory for this lattice, as normalized
        coordinates (n_shots, samples, 2) in [-0.5, 0.5) per axis, and its metadata."""
        try:
            from augmentrum.sampling.kspace_sampling import TrajectoryRegistry
        except ImportError as error:
            raise ImportError("non-Cartesian trajectories need Augmentrum (pip install "
                              "augmentrum)") from error
        nx, ny = self.matrix[0], self.matrix[1]
        geometry = {"matrix": (nx, ny, self.partitions),
                    "fov_mm": (nx * self.voxel_mm, ny * self.voxel_mm,
                               self.partitions * self.thickness_mm)}

        def generated(params):
            shots, meta = TrajectoryRegistry.create(name, **params).generate(geometry)
            counts = {int(np.asarray(shot).shape[0]) for shot in shots}
            if len(counts) != 1:
                raise ValueError(f"every shot must carry the same sample count per spectral "
                                 f"dwell (the shared visit clock); {name!r} gave "
                                 f"{sorted(counts)}: set its per-shot sample parameter in "
                                 f"trajectory_params")
            kmax = np.asarray(meta["kmax"], dtype=np.float64)[:2]
            stacked = np.stack([np.asarray(shot, dtype=np.float64)[:, :2] for shot in shots])
            return (stacked / (2.0 * kmax)).astype(np.float32), meta

        shots, meta = generated(self.trajectory_params)
        if np.allclose(shots[:, 0], shots[:, -1], atol=1e-6):
            # a closed path comes with both its ends, its last sample the first again: taken
            # with one sample more and without the last, it runs on from period to period
            key = ("samples_per_ring" if "samples_per_ring" in self.trajectory_params
                   else "samples_per_shot")
            shots, meta = generated({**self.trajectory_params, key: shots.shape[1] + 1})
            shots = shots[:, :-1]
        return shots, meta

    def position(self, i, j, l=0):
        """World position of acquired grid point (i, j, l), the lattice centred on
        center_mm; l indexes the slab partition (0 for a slice)."""
        nx, ny = self.matrix[0], self.matrix[1]
        return (self.center_mm[0] + (i - (nx - 1) / 2.0) * self.voxel_mm,
                self.center_mm[1] + (j - (ny - 1) / 2.0) * self.voxel_mm,
                self.center_mm[2] + (l - (self.partitions - 1) / 2.0) * self.thickness_mm)

    def source_position(self, i, j):
        """World in-plane position of source grid point (i, j), at the slab centre."""
        nx, ny = self.source_matrix
        spacing = self.voxel_mm / self.oversampling
        return (self.center_mm[0] + (i - (nx - 1) / 2.0) * spacing,
                self.center_mm[1] + (j - (ny - 1) / 2.0) * spacing,
                self.center_mm[2])

    @property
    def affine(self):
        """Voxel-to-world matrix of the acquisition grid; the third axis steps one
        partition (or the slice thickness)."""
        affine = np.diag([self.voxel_mm, self.voxel_mm, self.thickness_mm, 1.0])
        affine[:3, 3] = self.position(0, 0, 0)
        return affine

    #***************#
    #   gradients   #
    #***************#
    def gradients(self, dwell_s=1.0 / 4000.0):
        """What the readout asks of the scanner's gradients, as {"waveform_mt_m", "t_s",
        "peak_mt_m", "slew_t_m_s", "problems"}.

        Between two consecutive samples of an excitation the gradient is at least the
        mean one that carries k from the one to the other (a sample at k holds the cells
        under exp(-2 pi i k r), a gradient G turns them by exp(2 pi i gamma G r t), so
        it is minus the step in k over gamma and the time): `waveform_mt_m` holds it,
        (excitations, steps, 2 or 3) along x, y and a slab's z, over two spectral periods
        of the readout's steady state (a bidirectional sweep's even and odd) with the
        steps into and out of them, the dead time part of the step that spans it;
        `t_s` is when each step starts. `peak_mt_m` is the largest along any axis and
        `slew_t_m_s` the largest change between consecutive steps over the time between
        their middles, in tesla per metre per second; `problems` says in words where
        either passes the scanner's limit, empty for a readout the scanner can play.
        These are lower bounds (a real waveform also ramps). A phase encoded lattice
        reads without a gradient: its encoding lobes come before the readout."""
        k, t = self._readout(4, dwell_s, self._dead_points(dwell_s))
        steps = slice(t.size // 4 - 1, 3 * (t.size // 4) + 1)
        k, t = k[:, steps], t[steps]
        waveform = -(np.diff(k, axis=1) / np.diff(t)[None, :, None]
                     / (1e3 * self.scan.database.gamma("1H")))
        middles = 0.5 * (t[1:] + t[:-1])
        slew = np.diff(waveform, axis=1) / np.diff(middles)[None, :, None] / 1e3
        peak, slew = float(np.abs(waveform).max()), float(np.abs(slew).max(initial=0.0))
        scanner = self.scan.scanner
        problems = tuple(
            f"the readout needs {round(needs, 1):g} {unit}, the scanner gives {limit:g}"
            for needs, limit, unit in ((peak, scanner.max_grad_mt_m, "mT/m"),
                                       (slew, scanner.max_slew_t_m_s, "T/m/s"))
            if needs > limit)
        return {"waveform_mt_m": waveform, "t_s": t[:-1], "peak_mt_m": peak,
                "slew_t_m_s": slew, "problems": problems}

    #*****************#
    #   acquisition   #
    #*****************#
    def acquire(self, seed=None, npoints=512, dwell_s=1.0 / 4000.0, step=0):
        """Acquire the slice and return NIfTI-MRS carrying the full provenance.

        One parameter draw serves every voxel (a subject has one set of concentrations);
        `step` selects the noise stream of the seed (scan.voxel draw), so two acquisitions
        of one subject take their own noise.
        The clean source grid is phase encoded (spatial FFT), truncated to the central
        acquisition matrix of k with the optional weighting, and decoded back; receiver
        noise is drawn per k-space sample and per coil and reconstructed with the signal:
        the standard reconstruction of `acquire_raw` with the same arguments. The
        channels lie on DIM_COIL, a CoilArray's or the one ideal channel.
        """
        seed, truth, rng = draw(self.scan.params, seed, step, self._stream())
        data, _, n_dead, played = self._decoded(truth, seed, step, npoints, dwell_s)
        noise = self._noise(truth, rng, npoints, dwell_s, n_dead)
        if noise is not None:
            data = data + self._image(noise, npoints)
        if self.scan.coils is None:
            data = data[..., None]
        hdr = self._header(seed, step, truth, dwell_s, n_dead, played)
        return nifti_mrs(data, dwell_s, hdr, affine=self.affine)

    def acquire_components(self, seed=None, npoints=512, dwell_s=1.0 / 4000.0, step=0):
        """Acquire the slice component by component and return NIfTI-MRS on DIM_COIL
        then DIM_USER_0: the same subject, noise, header, and
        provenance as `acquire` with the same arguments, every cell split into the
        signal components named in the header's SimulationComponents (the union over
        the cells in order of appearance, noise last), each encoded and decoded on
        its own, so the components sum to the acquisition exactly (the encoding is
        linear). The second file of a training pair (Voxel.acquire_components)."""
        seed, truth, rng = draw(self.scan.params, seed, step, self._stream())
        data, names, n_dead, played = self._decoded(truth, seed, step, npoints, dwell_s,
                                                    components=True)
        noise = self._noise(truth, rng, npoints, dwell_s, n_dead)
        noise = (np.zeros(data.shape[:-1], dtype=np.complex64) if noise is None
                 else self._image(noise, npoints))
        data = np.concatenate([data, noise[..., None]], axis=-1)
        if self.scan.coils is None:
            data = data[..., None, :]
        names = names + ["noise"]
        hdr = self._header(seed, step, truth, dwell_s, n_dead, played)
        hdr.set_dim_info(1, "DIM_USER_0",
                         info="MRSandbox: the signal components named in SimulationComponents.")
        hdr.set_user_def("SimulationComponents", {"names": names},
                         "MRSandbox: the components on DIM_USER_0, in order; they sum to "
                         "the acquisition of the same seed.")
        return nifti_mrs(data, dwell_s, hdr, affine=self.affine)

    def acquire_raw(self, seed=None, npoints=512, dwell_s=1.0 / 4000.0, step=0):
        """Acquire the lattice as the scanner hands it over, a `Raw`: the subject and the
        header of `acquire` with the same arguments, k-space before any reconstruction.

        A phase encoded acquisition gives one FID per measured encode (the sum of its
        transients over the centre's count under `averages`), an EPSI one echo train per
        ky and kz line, an Augmentrum trajectory one train per shot and kz partition.
        Receiver noise is drawn per sample, one excitation's at the cell's volume and
        at the readout's own bandwidth (a train reads its samples per period times as
        fast as the spectral dwell, dead time included, and takes that much more noise
        power), per channel of an array, so what a reconstruction makes of it, its
        filter on k and a trajectory's density compensation included, is in the
        reconstructed noise."""
        seed, truth, rng = draw(self.scan.params, seed, step, self._stream())
        source, _, n_dead = self._source(truth, npoints, dwell_s)
        data, played = self._played(source, truth, seed, step, npoints, dwell_s, n_dead)
        data = data[..., 0]
        noise = self._noise(truth, rng, npoints, dwell_s, n_dead)
        if noise is not None:
            data = data + noise
        if self.scan.coils is None:
            data = data[..., None]
        k, t = self._readout(npoints, dwell_s, n_dead)
        # the transforms count their phases from a cell, the samples from the lattice's centre
        data = data * np.exp(-2j * np.pi * (k @ self._transform_origin()))[..., None]
        return Raw(data.astype(np.complex64), k, t, dwell_s,
                   self._header(seed, step, truth, dwell_s, n_dead, played))

    def reconstruct(self, raw):
        """The standard reconstruction of a `Raw` of this lattice, as NIfTI-MRS: the inverse
        transform of a phase encoded grid (encodes never measured stay zero), of an EPSI
        its lines taken at their nominal places, of a trajectory the density compensated
        adjoint, each ignoring when a sample was read as an uncorrected reconstruction
        would. The `Raw` of `acquire_raw` gives the data of `acquire`."""
        rows = raw.data * np.exp(2j * np.pi * (raw.k_per_m @ self._transform_origin()))[..., None]
        samples = 1 if self.trajectory is None else self.samples_per_period
        return nifti_mrs(self._image(rows, raw.t_s.size // samples), raw.dwell_s, raw.header,
                         affine=self.affine)

    def _decoded(self, truth, seed, step, npoints, dwell_s, components=False):
        """The clean decoded lattice of one truth, (nx, ny, nz, npoints[, coils]) or with
        `components` a trailing axis over the signal components, as (data, the
        component names, the dead points per period, the run's record)."""
        source, names, n_dead = self._source(truth, npoints, dwell_s, components)
        # still box voxels fully phase encoded decode to themselves
        if (self.trajectory is None and self.oversampling == 1 and self.weighting is None
                and self.sampling is None and self.averages is None and not self.run):
            played = None
            data = source.reshape(self.matrix[:2] + (self.partitions,)
                                  + source.shape[len(self.dims):]).copy()
        else:
            rows, played = self._played(source, truth, seed, step, npoints, dwell_s, n_dead)
            data = self._image(rows, npoints)
        return (data if components else data[..., 0]), names, n_dead, played

    def _played(self, source, truth, seed, step, npoints, dwell_s, n_dead):
        """The k-space of `_kspace` as the run over the excitations leaves it, with the
        run's record for the header (None for a still scanner): every transient's
        frequency, phase, amplitude and broadening on its excitation's samples over the
        readout's times, its move a phase ramp over k, the heart's swing of the signal
        by each cell's CSF; an encode under `averages` is the mean of its transients'."""
        if not self.run:
            return self._kspace(source, truth, npoints, dwell_s, n_dead), None
        import augmentrum

        k, t = self._readout(npoints, dwell_s, n_dead)
        # the excitation of every transient: an encode's averages follow each other
        counts = (self._averages_map()[self._measured()] if self.averages is not None
                  else np.ones(len(k), dtype=int))
        excitation = np.repeat(self.order, counts[self.order])
        n = excitation.size
        # the course is the acquisition's own, beside its noise
        course = int(np.random.default_rng(np.random.SeedSequence(
            seed, spawn_key=(int(step), int(self._stream()), 1))).integers(2 ** 31))
        (freq_hz, phase_rad, amplitude, broaden_hz), synth, synthesis, cardiac = run_tracks(
            truth, n, self.tr_s, n, course, lambda: 0.0)
        moved = np.zeros((n, 3))
        size_mm = float(truth["run"].get("motion_mm", 0.0)) if "run" in truth else 0.0
        if size_mm > 0.0:
            steps = np.random.default_rng([course, 1])
            for event in synth.last_events_:
                direction = steps.standard_normal(3)
                moved[event["start"]:None if event["persistent"] else event["stop"]] += (
                    size_mm * direction / np.linalg.norm(direction))
        swing, pulsing = np.zeros(n), cardiac is not None and cardiac["csf_amp"] > 0.0
        if pulsing:
            swing = cardiac["csf_amp"] * np.cos(
                2.0 * np.pi * cardiac["rate_hz"] * self.tr_s * np.arange(n)
                + np.radians(cardiac["phase_deg"][1]))
            # the cells' own CSF: a second k-space of the sources weighted by it
            weights = (self.profile if self.profile is not None
                       else np.ones(len(self.voxels[0][0])))
            csf = np.array([[[voxel.fractions.csf for voxel in cell] for cell in column]
                            for column in self.voxels])
            csf = csf if self.partitions > 1 else csf @ weights / weights.sum()
            source = np.stack([source, source * csf.reshape(
                csf.shape + (1,) * (source.ndim - csf.ndim))], axis=-1)
        rows = self._kspace(source, truth, npoints, dwell_s, n_dead)
        factor = np.zeros((2, len(k), t.size), dtype=np.complex128)
        for j, e in enumerate(excitation):
            one = amplitude[j] / counts[e] * np.exp(
                -np.pi * broaden_hz[j] * t + 1j * (2.0 * np.pi * freq_hz[j] * t + phase_rad[j])
                - 2j * np.pi * (k[e] @ moved[j, :k.shape[-1]]) / 1000.0)
            factor[0, e] += one
            factor[1, e] += swing[j] * one
        parts = (rows[..., 0], rows[..., 1]) if pulsing else (rows,)
        factor = factor.reshape(factor.shape + (1,) * (parts[0].ndim - 2))
        rows = sum(each * part for each, part in zip(factor, parts))
        return rows, {
            "tr_s": self.tr_s, "excitation": excitation.tolist(),
            "synthesis": {"module": "augmentrum.augmentation.TransientSynthesizer",
                          "version": augmentrum.__version__, "seed": course,
                          **{key: (list(value) if isinstance(value, tuple) else value)
                             for key, value in synthesis.items()}},
            "frequency_hz": [float(x) for x in freq_hz],
            "phase_deg": [float(np.degrees(x)) for x in phase_rad],
            "amplitude": [float(x) for x in amplitude],
            "broadening_hz": [float(x) for x in broaden_hz],
            # a head that never moved: none
            "displacement_mm": moved.tolist() if np.any(moved) else None,
            "cardiac": cardiac}

    def _source(self, truth, npoints, dwell_s, components=False):
        """The clean source grid of one truth before any encoding, (sx, sy[, nz], fine
        points[, coils], components) with one component, the sum, unless `components`, as
        (source, the component names, the dead points per period)."""
        problems = self.gradients(dwell_s)["problems"] if self.limits else ()
        if problems:
            raise ValueError("the scanner cannot play this readout: " + "; ".join(problems)
                             + " (a longer dwell, larger cells or a dead time ease it; "
                             "limits=False plays it anyway)")
        coils = self.scan.coils
        nz = self.partitions
        sx, sy = self.source_matrix
        # a trajectory samples every kx line once per spectral dwell, so the sources
        # render on the fine ADC grid and the sampler picks each line's visit times
        n_dead = self._dead_points(dwell_s)
        period = self.samples_per_period + n_dead
        fine = npoints if self.trajectory is None else npoints * period
        step = dwell_s if self.trajectory is None else dwell_s / period
        tail = (npoints,) + ((len(coils),) if coils is not None else ())
        # the source grid is the subject's under this lattice, whatever the sampling, the
        # weighting, the averages or the noise: the scan keeps the last one, for the next
        # acquisition of that subject
        key = (json.dumps(truth.to_dict(), sort_keys=True, default=str), self.center_mm,
               self.matrix, self.voxel_mm, self.thickness_mm, self.oversampling,
               len(self.voxels[0][0]), None if self.profile is None else self.profile.tobytes(),
               repr(self.shim_box), self.box_center_mm, fine, step, components)
        if self.scan._lattice is not None and self.scan._lattice[0] == key:
            return (*self.scan._lattice[1], n_dead)
        weights = (self.profile if self.profile is not None
                   else np.ones(len(self.voxels[0][0])))
        # every cell's FIDs, {component: fid} per voxel of the cell (one component,
        # the sum, without `components`), the metabolites rendered once per truth
        # (and resolved frame) as unit FIDs every voxel forms its own from
        # the truth stays as it is through the render, so the voxels keep what they resolve
        # of it (`Voxel._of`)
        twins = [voxel for row in self.voxels for cell in row for voxel in cell]
        twins += [voxel.metabolites_from[0] for voxel in twins if voxel.metabolites_from]
        for voxel in twins:
            voxel._held = (truth, {})
        cells, names = {}, []
        try:
            self._warm(truth, fine, step)

            def rendered(voxel):
                basis = voxel.metabolite_basis(truth, fine, step)
                fids = (voxel._component_fids(truth, fine, step, basis=basis) if components
                        else {"": voxel._clean_fid(truth, fine, step, basis=basis)[1]})
                gain = self.gains[voxel]
                return fids if gain == 1.0 else {name: fid * gain for name, fid in fids.items()}

            # a cell that plays the design at its own place (inside a box, under a slab)
            # waits on the engine, and such cells are independent: after the first (it
            # compiles and opens the truth's caches) the rest render side by side in
            # `WORKERS` threads, the backends releasing the interpreter while they compute.
            # The results are the same to the last bit
            own = [voxel for row in self.voxels for cell in row for voxel in cell
                   if voxel not in self.silent and voxel.box_center_mm is not None]
            ready = {voxel: rendered(voxel) for voxel in own[:1]}
            with concurrent.futures.ThreadPoolExecutor(
                    min(self.WORKERS, os.cpu_count() or 1)) as pool:
                ready.update(zip(own[1:], pool.map(rendered, own[1:])))
            for i in range(sx):
                for j in range(sy):
                    cells[i, j] = [{} if voxel in self.silent else ready[voxel]
                                   if voxel in ready else rendered(voxel)
                                   for voxel in self.voxels[i][j]]
                    for fids in cells[i, j]:
                        names += [name for name in fids if components and name not in names]
        finally:
            for voxel in twins:
                voxel._held = (None, {})
        components_names = names
        names = names or [""]
        zero = np.zeros(fine, dtype=np.complex64)
        source = np.zeros((sx, sy) + ((nz,) if nz > 1 else ()) + (fine,) + tail[1:]
                          + (len(names),), dtype=np.complex64)
        for (i, j), cell in cells.items():
            for k, name in enumerate(names):
                fids = [f.get(name, zero) for f in cell]
                if nz == 1:
                    if coils is None:
                        source[i, j, ..., k] = (sum(w * fid for w, fid in zip(weights, fids))
                                                / weights.size)
                    else:
                        channels = sum(
                            w * coils.sensitivities(voxel.position_mm, voxel.size_mm)[:, None]
                            * fid[None, :]
                            for w, voxel, fid in zip(weights, self.voxels[i][j], fids)
                        ) / weights.size
                        source[i, j, ..., k] = np.transpose(channels)
                else:
                    for l, (w, voxel, fid) in enumerate(zip(weights, self.voxels[i][j], fids)):
                        channel = w * fid if coils is None else np.transpose(
                            w * coils.sensitivities(voxel.position_mm, voxel.size_mm)[:, None]
                            * fid[None, :])
                        source[i, j, l, ..., k] = channel

        self.scan._lattice = (key, (source, components_names))
        return source, components_names, n_dead

    #***************#
    #   the slabs   #
    #***************#
    def _saturated(self, places, ppm, b1_scale=1.0):
        """What the saturation slabs leave of the longitudinal magnetization of a spin at
        `ppm` (or of each of several, a leading axis), at `places` (n, 3) in mm from the
        centre the slabs are placed from, under the transmit scale `b1_scale`: the product
        of the slabs' profiles along their normals, each the slab played alone and read by
        an ideal 90 against the 90 alone for the probe spin (kept per transmit scale),
        displaced from the probe's by the shift's distance from it over the slab's
        gradient."""
        probe, grid, profiles = self._probe
        away = (self.PROBE_PPM - np.asarray(ppm, dtype=np.float64))[..., None]
        left = 1.0
        for k, (normal, mm_per_ppm, played, axis) in enumerate(self.slabs):
            key = (k, round(float(b1_scale), 4))
            if key not in profiles:
                _, amps = self.scan.engine.profile(played, probe, axis, grid, key[1])
                _, alone = self.scan.engine.lines(Sequence(Pulse(90.0)), probe, b1_scale=key[1])
                alone = np.asarray(alone)
                line = np.argmax(np.abs(alone))
                profiles[key] = (amps[:, line] / alone[line]).real
            left = left * np.interp(places @ normal - away * mm_per_ppm, grid, profiles[key])
        return left

    #*************#
    #   warm up   #
    #*************#
    def _warm(self, truth, npoints, dwell_s):
        """The water of every cell at its field groups' offsets, ahead of the cells'
        renders: the cells that play one design at one place (all those outside a box and
        clear of the slabs) in one replay."""
        if self.scan.field is None or self.scan.field_groups != 1:
            return
        receiver = self.scan.receiver
        grid = (npoints, dwell_s) if receiver is None else receiver.grid(npoints, dwell_s)
        alike = {}
        for voxel in (voxel for row in self.voxels for cell in row for voxel in cell
                      if voxel not in self.silent):
            fields = [mean for mean, _, _ in voxel._water_groups(truth, *grid)]
            if fields:
                alike.setdefault((id(voxel.design(truth)), str(voxel.shift_mm)),
                                 []).append((voxel, [0.0, *fields]))
        for cells in alike.values():
            first = cells[0][0]
            self.scan.water.prepare(self.scan.engine, first.design(truth),
                                    [voxel for voxel, _ in cells], [truth] * len(cells),
                                    first._f0_mhz(), [fields for _, fields in cells])

    #***********#
    #   noise   #
    #***********#
    def _stream(self):
        return stream((self.scan.sequence,), self.center_mm, self.matrix, self.voxel_mm,
                      self.thickness_mm)

    def _noise(self, truth, rng, npoints, dwell_s, n_dead):
        """The receiver noise of one acquisition where `_kspace` holds its samples,
        (excitations, samples[, coils]), or None when the drawn sigma is zero: drawn per
        sample, one excitation's at the acquired cell's volume (its in-plane size times
        the slab thickness), the field and the readout's own bandwidth (a train reads
        its samples per period times as fast as the spectral dwell, dead time included,
        and takes that much more noise power), per channel of an array; under `averages`
        an encode sums its transients over the centre's count, sigma sqrt(NA) over
        NA(0)."""
        coils, receiver = self.scan.coils, self.scan.receiver
        period = 1 if self.trajectory is None else self.samples_per_period + n_dead
        sigma = truth.noise.sigma * noise_scale(
            self.voxel_mm ** 2 * self.thickness_mm / 1000.0, self.scan.engine.b0_t,
            dwell_s / period)
        if sigma <= 0.0:
            return None
        k, t = self._readout(npoints, dwell_s, n_dead)
        scale = np.ones(len(k))
        if self.averages is not None:
            counts = self._averages_map()
            scale = np.sqrt(counts[self._measured()]) / counts[tuple(n // 2 for n in self.dims)]
        noise = np.stack([receiver_noise(rng, sigma * factor, t.size, receiver, coils)
                          for factor in scale])
        # the receiver reads about the lattice's centre (the transforms count their phases
        # from a cell), and its filter leaves its band about its own centre, not about 0 ppm
        turn = np.exp(2j * np.pi * (k @ self._transform_origin()))
        if receiver is not None:
            turn = turn * np.exp(2j * np.pi * CARRIER_PPM * self.voxels[0][0][0]._f0_mhz() * t)
        return noise * turn if coils is None else np.swapaxes(noise, 1, 2) * turn[..., None]

    def _dead_points(self, dwell_s):
        """The unread fine samples a finite dead time appends to every spectral period:
        the dead time quantized to fine-grid samples (the visits occupy dwell - dead, so
        the fine step is dwell over the visits plus these, and the realized dead time is
        this many of those steps); zero without a trajectory."""
        if self.trajectory is None:
            return 0
        if not self.dead_time_s < dwell_s:
            raise ValueError(f"dead_time_s must stay below the spectral dwell: got "
                             f"{self.dead_time_s} at dwell {dwell_s}")
        return int(round(self.dead_time_s * self.samples_per_period
                         / (dwell_s - self.dead_time_s)))

    def _readout(self, npoints, dwell_s, n_dead):
        """Where and when an acquisition's samples are read, as (k, t): k (excitations,
        samples, 2 or 3) in cycles per metre from the centre of k, an encode staying at
        its place and a train moving along its path; t (samples,) in seconds from the
        first sample."""
        samples = 1 if self.trajectory is None else self.samples_per_period
        t = ((np.arange(npoints)[:, None] * (samples + n_dead) + np.arange(samples)).ravel()
             * dwell_s / (samples + n_dead))
        ndim = len(self.dims)
        centre = np.array(self.dims) // 2
        spans = np.array(self.dims) * np.array([self.voxel_mm, self.voxel_mm,
                                                self.thickness_mm][:ndim]) / 1000.0
        if self.trajectory is None:
            encodes = (np.argwhere(self._measured()) - centre) / spans
            return np.broadcast_to(encodes[:, None, :], (len(encodes), npoints, ndim)), t
        encoded = self.dims[1:] if self.shots is None else self.dims[2:]
        lines = ((np.argwhere(np.ones(encoded, dtype=bool)) - centre[ndim - len(encoded):])
                 / spans[ndim - len(encoded):])
        if self.shots is None:
            sweep = (np.arange(self.matrix[0]) - centre[0]) / spans[0]
            path = np.concatenate([
                sweep[::-1] if n % 2 and self.trajectory == "epsi-bidirectional" else sweep
                for n in range(npoints)])[None, :, None]
        else:
            path = np.tile(self.shots * 1000.0 / self.voxel_mm, (1, npoints, 1))
        both = (len(path), len(lines), t.size)
        k = np.concatenate([np.broadcast_to(path[:, None], both + path.shape[-1:]),
                            np.broadcast_to(lines[None, :, None], both + lines.shape[-1:])],
                           axis=-1).reshape(-1, t.size, ndim)
        return k, t

    def _header(self, seed, step, truth, dwell_s, n_dead, played):
        """The header extension every acquisition of the lattice carries, the run's
        record (`_played`) in it."""
        from nifti_mrs.hdr_ext import Hdr_Ext

        period = self.samples_per_period + n_dead
        hdr = Hdr_Ext(self.voxels[0][0][0]._f0_mhz(), "1H")
        hdr.set_dim_info(0, "DIM_COIL")
        scanner_fields(hdr, self.scan.scanner, self.scan.sequence,
                       tr_s=None if played is None else self.tr_s)
        hdr.set_user_def(
            "SimulationGroundTruth",
            {"seed": seed, "step": int(step), "params": truth.to_dict()},
            "MRSandbox: the realized parameter tree of this acquisition.",
        )
        if played is not None:
            hdr.set_user_def(
                "SimulationRun", played,
                "MRSandbox: the run over the excitations: per transient, one every tr_s, the "
                "excitation it plays (the raw's row) and the realized Augmentrum instability "
                "tracks (the heart's swings inside them, its rate and amplitudes under "
                "cardiac), and where the head is from its planned place.",
            )
        hdr.set_user_def(
            "SimulationGrid",
            {"brain": self.scan.brain.name, "center_mm": list(self.center_mm),
             "matrix": list(self.matrix), "voxel_mm": self.voxel_mm,
             "thickness_mm": self.thickness_mm, "oversampling": self.oversampling,
             "weighting": self.weighting,
             "sampling": self.sampling.tolist() if isinstance(self.sampling, np.ndarray)
             else self.sampling,
             "profile": self.profile.tolist() if self.profile is not None else None,
             "averages": self.averages, "trajectory": self.trajectory,
             **({"shim_box_mm": [list(edge) if np.ndim(edge) else float(edge)
                                 for edge in self.shim_box[:2]]}
                if self.shim_box is not None else {}),
             **({"box_center_mm": list(self.box_center_mm),
                 "cells": {k: v for k, v in self.cells.items() if k != "whole"}}
                if self.box_center_mm is not None else {}),
             **({"dead_time_s": n_dead * dwell_s / period}
                if self.trajectory is not None else {}),
             **({"odd_sweeps": self.odd_sweeps} if self.odd_sweeps is not None else {}),
             **({"visit_order": self._visit_order(0).tolist(),
                 "visit_order_odd": self._visit_order(1).tolist()}
                if self.trajectory is not None and self.shots is None else {}),
             **({"trajectory_params": self.trajectory_params,
                 "shots": int(self.shots.shape[0]),
                 "samples_per_shot": int(self.shots.shape[1]),
                 "kmax_per_m": [float(k) for k in self.trajectory_meta["kmax"][:2]]}
                if self.shots is not None else {}),
             **({"transients": int(self._averages_map().sum()),
                 "averages_map": self._averages_map().tolist()}
                if self.averages is not None else {})},
            "MRSandbox: the virtual brain and the slice lattice.",
        )
        return hdr

    #**************#
    #   encoding   #
    #**************#
    def _kspace(self, source, truth, npoints, dwell_s, n_dead):
        """The k-space an acquisition measures of the source grid, one row per excitation
        with its samples in the order they are read, (excitations, samples, ...): a
        sample is the sum of the cells' signals under its encoding phase.

        Phase encoding transforms the oversampled source grid and keeps the central
        matrix of k, each measured encode one row (under `averages` the sum of its
        transients over the centre's count). A train (an EPSI's line per ky and kz, an
        Augmentrum trajectory's shot per kz) reads every sample at its own time (exact
        FID values, no interpolation; a finite dead time occupies the last n_dead fine
        samples of every period, so the visits compress into its front) and at the
        place the gradients take it to, the sum over the cells there: the nominal place
        moved by what the readout's own waveform induces through the scan's gradient
        response (the voxels', a measured one or the drawn exponential terms: the
        first-order terms about the isocentre, the B0 term a phase), and for the odd
        sweeps of a bidirectional EPSI by their delay, about the lattice's centre, with
        their gain and phase."""
        nx, ny = self.matrix[0], self.matrix[1]
        axes = tuple(range(len(self.dims)))
        tail = source.shape[len(axes) + 1:]
        if self.trajectory is not None:
            samples, period = self.samples_per_period, self.samples_per_period + n_dead
            paths, along = (1, 1) if self.shots is None else (len(self.shots), 2)
            # the nominal places along each path, (paths, npoints, samples, axes)
            k = self._readout(npoints, dwell_s, n_dead)[0].reshape(
                paths, -1, npoints, samples, len(axes))[:, 0]
            # what the readout's gradients induce, integrated from its start to each sample:
            # the places' move in cycles per metre along x, y, z and the B0 term's cycles
            moved, turn = np.zeros(k.shape[:3] + (3,)), np.zeros(k.shape[:3])
            response = self.voxels[0][0][0]._response(truth)
            if response is not None:
                step, gamma = dwell_s / period, 1e3 * self.scan.database.gamma("1H")
                at = (np.arange(npoints)[:, None] * period + np.arange(samples)).ravel()
                for path in range(paths):
                    fields = {}
                    for axis in range(along):
                        # the mean gradient on every fine step, the dead ones the way back
                        line = np.interp(np.arange(npoints * period + 1), at,
                                         k[path, :, :, axis].ravel())
                        induced = response[1]("xyz"[axis], -np.diff(line) / step / gamma, step,
                                              1.0 / step)
                        for term, field in induced.items():
                            fields[term] = fields.get(term, 0.0) + field
                    for term, field in fields.items():
                        until = (step * np.concatenate([[0.0], np.cumsum(field)])[at]).reshape(
                            npoints, samples)
                        if term == "b0":
                            turn[path] = until
                        else:
                            moved[path, ..., "xyz".index(term)] = -gamma * until
            factor = np.exp(2j * np.pi * (turn - moved @ (np.array(self.center_mm) / 1000.0)))
            if self.odd_sweeps is not None:
                # the odd sweeps' own gain and phase, and their k lines read off place by
                # the delay over the time one k step takes (a linear phase across x, none at
                # the lattice's centre)
                factor[:, 1::2] *= (self.odd_sweeps["gain"]
                                    * np.exp(1j * np.radians(self.odd_sweeps["phase_deg"])))
                moved[:, 1::2, :, 0] -= (self.odd_sweeps["delay_s"] / (dwell_s / period)
                                         / (nx * self.voxel_mm / 1000.0))
            # the cells' places as the transforms count them
            pitch = np.array([self.voxel_mm, self.voxel_mm, self.thickness_mm]) / 1000.0
            origin = self._transform_origin()
            places = [(np.arange(n) - (n - 1) / 2.0) * pitch[axis] - origin[axis]
                      for axis, n in enumerate(self.dims)]
            factor = factor * np.exp(-2j * np.pi * (moved[..., :len(axes)] @ origin))
            k = k + moved[..., :len(axes)]
            encoded = tuple(range(2, 2 + len(axes) - along))
            fids = np.moveaxis(source, len(axes), 0)  # (fine, nx, ny[, nz], ...)
            rows = np.empty((paths,) + self.dims[along:] + (npoints, samples) + tail,
                            dtype=np.complex64)
            for n in range(npoints):
                read = fids[n * period:n * period + samples]
                # along the path the sum over the cells at each sample's own place
                across = (factor[:, n, :, None] * np.exp(
                    -2j * np.pi * k[:, n, :, 0, None] * places[0])).astype(np.complex64)
                if along == 1:
                    line = np.einsum("hsx,sx...->hs...", across, read)
                else:
                    down = np.exp(-2j * np.pi * k[:, n, :, 1, None] * places[1])
                    line = np.einsum("hsx,hsx...->hs...", across, np.einsum(
                        "hsy,sxy...->hsx...", down.astype(np.complex64), read))
                # across the encoded axes the move's ramp, then the encodes' own transform
                for axis in encoded:
                    ramp = np.exp(-2j * np.pi * moved[:, n, :, axis - 2 + along, None]
                                  * places[axis - 2 + along])
                    line = line * ramp.reshape(ramp.shape[:2] + tuple(
                        -1 if a == axis else 1 for a in range(2, line.ndim)))
                line = np.fft.fftshift(np.fft.fftn(line, axes=encoded), axes=encoded)
                rows[(slice(None),) * (1 + len(encoded)) + (n,)] = np.moveaxis(
                    line, 1, 1 + len(encoded))
            return rows.reshape((-1, npoints * samples) + tail)
        k = np.fft.fftshift(np.fft.fftn(source, axes=axes), axes=axes)
        sx, sy = self.source_matrix
        cx, cy = sx // 2, sy // 2
        k = k[cx - nx // 2:cx - nx // 2 + nx, cy - ny // 2:cy - ny // 2 + ny]
        # an acquired cell is centred on the middle of its fine cells, (oversampling - 1) / 2
        # of them past the first, where the transform alone would read it: a shift, in k
        for axis, (n, fine) in enumerate(((nx, sx), (ny, sy))):
            ramp = np.exp(1j * np.pi * (self.oversampling - 1) * (np.arange(n) - n // 2) / fine)
            k = k * ramp.reshape([n if a == axis else 1 for a in range(k.ndim)])
        # the fine cells of one acquired cell sum to it
        k = k / self.oversampling ** 2
        if self.averages is not None:
            counts = self._averages_map()
            k = k * (counts / counts[tuple(n // 2 for n in self.dims)]).reshape(
                self.dims + (1,) * (k.ndim - len(axes)))
        return k[self._measured()]

    def _image(self, rows, npoints):
        """The standard reconstruction of `_kspace`'s rows, (nx, ny, nz, npoints, ...),
        ignoring when a sample was read as an uncorrected reconstruction would.

        A phase encoded grid takes the inverse transform over the acquired matrix
        (encodes never measured stay zero, a weighting without `averages` filters k):
        with oversampling 1 and every encode measured unweighted this is exactly the
        identity (ideal box voxels), otherwise the truncation imprints the point spread
        function, a uniform object keeping its amplitude (the weighting is 1 at the
        centre of k). An EPSI takes its lines at their nominal places. A trajectory
        takes the density compensated (Pipe) adjoint of all samples, divided by the
        gridding gain of a uniform object (one scalar, stated)."""
        nx, ny = self.matrix[0], self.matrix[1]
        axes = tuple(range(len(self.dims)))
        tail = rows.shape[2:]
        lattice = (nx, ny, self.partitions, npoints) + tail
        if self.shots is not None:
            from augmentrum.sampling.kspace_reconstructor import GriddingNUFFT

            n_shots, samples = self.shots.shape[0], self.shots.shape[1]
            kdata = np.moveaxis(
                rows.reshape((n_shots,) + self.dims[2:] + (npoints, samples) + tail),
                (0, len(axes)), (-2, -1))
            if self.partitions > 1:
                kdata = np.fft.ifft(np.fft.ifftshift(kdata, axes=0), axis=0)
            lead = kdata.shape[:-2]
            nufft = GriddingNUFFT((nx, ny))
            coords = self.shots.reshape(-1, 2)
            weights = nufft.density_weights(coords)[None, :]
            # the adjoint takes samples as the gridding NUFFT's forward gives them: of a
            # uniform unit object at the centre of k its own number, not the cell count
            ones = np.ones((1, nx, ny), dtype=np.complex64)
            scale = float(np.abs(np.asarray(nufft.forward(
                ones, np.zeros((1, 2), dtype=np.float32)))).ravel()[0]) / (nx * ny)
            image = np.asarray(nufft.adjoint(
                (kdata.reshape(-1, n_shots * samples) * scale * weights).astype(np.complex64),
                coords))
            # the gain of a uniform unit object through the same sampling and reconstruction
            gain = np.asarray(nufft.adjoint(
                np.asarray(nufft.forward(ones, coords)) * weights, coords))
            image = image / np.abs(gain).mean()
            decoded = np.moveaxis(image.reshape(lead + (nx, ny)), (-2, -1), (0, 1))
            return decoded.astype(np.complex64).reshape(lattice)
        if self.trajectory is not None:
            read = np.moveaxis(rows.reshape(self.dims[1:] + (npoints, nx) + tail), len(axes), 0)
            k = read.copy()
            if self.trajectory == "epsi-bidirectional":
                # the odd periods ran from high to low kx
                odd = (slice(None),) * len(axes) + (slice(1, None, 2),)
                k[odd] = read[::-1][odd]
        else:
            k = np.zeros(self.dims + rows.shape[1:], dtype=rows.dtype)
            k[self._measured()] = rows
            weight = self._weight_map()
            if self.averages is None and weight is not None:
                k = k * weight.reshape(self.dims + (1,) * (k.ndim - len(axes)))
        decoded = np.fft.ifftn(np.fft.ifftshift(k, axes=axes), axes=axes)
        return decoded.astype(np.complex64).reshape(lattice)

    def _transform_origin(self):
        """Where `_kspace` counts its phases from, in metres from the lattice's centre
        along each encoded axis: the first cell, or cell n // 2 in the plane of an
        Augmentrum trajectory."""
        cell = np.array([n // 2 if self.shots is not None and axis < 2 else 0
                         for axis, n in enumerate(self.dims)])
        pitch = np.array([self.voxel_mm, self.voxel_mm, self.thickness_mm][:len(self.dims)])
        return (cell - (np.array(self.dims) - 1) / 2.0) * pitch / 1000.0

    def _measured(self):
        """The phase encodes an acquisition measures, a boolean map on the encoded k
        grid: under `averages` the encodes of a nonzero count, else those the sampling
        mask keeps."""
        if self.averages is not None:
            return self._averages_map() > 0
        mask = self._sampling_mask()
        return np.ones(self.dims, dtype=bool) if mask is None else mask != 0

    def _sampling_mask(self):
        """The sampling mask on the encoded k grid as float32, or None for full
        Cartesian: the inscribed ellipse sum((2 p / n)^2) <= 1 over the encoded axes
        (edge inclusive; the ellipsoid of a slab) for "elliptical", or the user's
        explicit array verbatim."""
        if self.sampling is None:
            return None
        if isinstance(self.sampling, np.ndarray):
            return self.sampling
        radius = np.zeros(self.dims, dtype=np.float64)
        for axis, n in enumerate(self.dims):
            u = (np.arange(n) - n // 2) / (n / 2.0)
            shape = [1] * len(self.dims)
            shape[axis] = n
            radius = radius + (u ** 2).reshape(shape)
        return (radius <= 1.0 + 1e-9).astype(np.float32)

    def _weight_map(self):
        """The combined sampling times weighting map on the encoded k grid, or None
        when both knobs are absent (full uniform Cartesian)."""
        weight = self._sampling_mask()
        if self.weighting == "hamming":
            # the k-space Hamming centred on DC, one factor per encoded axis:
            # w(p) = 0.54 + 0.46 cos(pi p / (n/2)), w(0) exactly 1; numpy's np.hamming
            # peaks between samples on an even grid and would attenuate DC and shift
            # the point spread function half a k step
            window = np.ones(self.dims, dtype=np.float64)
            for axis, n in enumerate(self.dims):
                w = 0.54 + 0.46 * np.cos(np.pi * (np.arange(n) - n // 2) / (n / 2.0))
                shape = [1] * len(self.dims)
                shape[axis] = n
                window = window * w.reshape(shape)
            window = window.astype(np.float32)
            weight = window if weight is None else weight * window
        return weight

    def _averages_map(self):
        """The realized per-encode transient counts NA(k) = round(averages x W(k)),
        the quantized acquisition weighting; encodes rounded to zero are unmeasured."""
        weight = self._weight_map()
        if weight is None:
            weight = np.ones(self.dims, dtype=np.float32)
        return np.rint(self.averages * weight).astype(int)

    #****************#
    #   trajectory   #
    #****************#
    def _excitation(self, scan, size_mm):
        """What a localized design leaves along each of its axes, probed once with
        uncoupled spins at the two ends of the spectrum (0.9 and 4.7 ppm, so the
        displaced slabs of both count), as a function giving a cell at `position` its
        kind, the box centre it plays the design about, and its factor on the result:
        "silent" (some profile under SILENT of the centre's all over the cell, for
        both probes), "edge" (along a resolved axis the two probes' profiles differ
        by more than SAME over the cell), else "interior"; along an axis where the
        probes agree the centre is the cell's own coordinate (no shift there) and
        the factor takes the profile's mean over the cell."""
        from mrsandbox.spins import SpinSystem

        engine, design = scan.engine, scan.sequence
        gamma = scan.database.gamma("1H")
        extents = engine.extents(design)
        tables = {}
        for axis in extents:
            k = "xyz".index(axis)
            reach = extents[axis] / 2.0 + size_mm[k]
            grid = np.append(np.arange(-reach, reach + 0.25, 0.5), 0.0)
            kept = []
            for ppm in (0.9, 4.7):
                probe = SpinSystem(name="probe", nucleus="1H", shifts_ppm=(ppm,), j_hz=((0.0,),),
                                   scale=1.0, gamma_mhz_t=gamma)
                _, amps = engine.profile(design, probe, axis, grid)
                line = np.argmax(np.abs(amps[-1]))
                kept.append(amps[:-1, line] / amps[-1, line])
            tables[axis] = (grid[:-1], np.array(kept))

        def kind(position):
            centre, edges, gain = list(position), 0, 1.0
            for axis, (grid, kept) in tables.items():
                k = "xyz".index(axis)
                place = position[k] - self.box_center_mm[k]
                inside = np.abs(grid - place) <= size_mm[k] / 2.0
                if not inside.any() or np.all(np.abs(kept[:, inside]) < self.SILENT):
                    return "silent", self.box_center_mm, 0.0  # nothing is left there
                if k == 2 and self.partitions == 1:
                    # the slab of a slice: not resolved, the design keeps its own extent
                    centre[k] = self.box_center_mm[k]
                elif np.all(np.abs(kept[0, inside] - kept[1, inside]) < self.SAME):
                    gain = gain * kept[:, inside].mean()
                else:
                    centre[k] = self.box_center_mm[k]
                    edges += 1
            return ("edge" if edges else "interior"), tuple(centre), gain

        return kind


    def _visit_order(self, parity):
        """Sample slot of every centred kx index inside one spectral period: the sweep
        runs from low to high kx; bidirectional periods of odd parity reverse it."""
        order = np.arange(self.matrix[0])
        if self.trajectory == "epsi-bidirectional" and parity == 1:
            return order[::-1].copy()
        return order
