####################################################################################################
#                                           diffusion.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 09/09/26                                                                                #
#                                                                                                  #
# Purpose: The diffusion weighting a sequence's own gradient events build up, following the dMRS   #
#          consensus (Ligneul et al. 2024, MRM 91:860): the b-matrix from the squared accumulated  #
#          gradient moments, crushers and their cross terms included by construction, and the      #
#          powder-averaged decay of randomly oriented cylinders (the sticks at zero radius) under  #
#          those kicks, so standard sequences come out slightly diffusion weighted, as on a        #
#          scanner, and a dMRS design decays as the consensus's minimal model says.                #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import math

import numpy as np
import scipy.special

from mrsandbox.sequences.events import (CoherenceFilter, Delay, DiffusionGradient, Gradient,
                                        Projection, Pulse, ShapedPulse)

# the roots of J1' (the cylinder's radial modes) and the directions the powder average sums
# over, a Fibonacci sphere (stated: smooth on the sphere to a part in ten thousand)
ROOTS = scipy.special.jnp_zeros(1, 24)
DIRECTIONS = 1024
# the kicks a pulsed gradient of a duration is spread into: the helix's ramp as a staircase,
# which overstates the delta / 3 of the b-value by one part in 2 STEPS^2
STEPS = 16
# the spin the walk follows where a pulse selects by its frequency alone, in ppm (stated: the
# localized designs' reference), and the turn below which a pulse leaves that spin's pathway
# (stated: nearer no pulse than a 90)
DETECTED_PPM = 3.0
PASSED_DEG = 45.0


#**********#
#   turn   #
#**********#
def turn_deg(pulse, away_hz=None):
    """The angle a shaped pulse turns one spin away from z, the steps' rotations composed
    at the amplitude the pulse plays: the spin `away_hz` above the pulse's carrier, or the
    one the pulse is centred on, at the power-weighted mean of its frequency track."""
    f1 = np.asarray(pulse.envelope, dtype=np.float64)
    dt = float(pulse.duration_s) / f1.size
    f1 = f1 * (float(pulse.peak_hz) if pulse.peak_hz is not None
               else float(pulse.flip_deg) / 360.0 / (f1.sum() * dt))
    off = (np.zeros_like(f1) if pulse.frequency_hz is None
           else np.asarray(pulse.frequency_hz, dtype=np.float64))
    off = off - (np.sum(off * f1 * f1) / np.sum(f1 * f1) if away_hz is None else away_hz)
    rate = np.hypot(f1, off)
    turn, sine = np.cos(np.pi * rate * dt), np.pi * dt * np.sinc(rate * dt)
    up, down = 1.0, 0.0
    for a, b in zip(turn - 1j * sine * off, -1j * sine * f1):
        up, down = a * up + b * down, b * up + np.conj(a) * down
    return float(np.degrees(np.arccos(np.clip(abs(up) ** 2 - abs(down) ** 2, -1.0, 1.0))))


#***********#
#   kicks   #
#***********#
def kicks(sequence, f0_mhz=None):
    """The gradient kicks the detected pathway sees, as (the readout's start in s,
    [(t_s, (kx, ky, kz) in cycles per mm)]) with the pathway's order folded into every
    kick; `f0_mhz` is the spectrometer frequency of the scan that plays the sequence.

    Following the consensus formulation (Ligneul et al. 2024, Box 2), every Gradient
    event adds its moment times the coherence order of the detected pathway to the
    running helix of its axis. The pathway order is set by the CoherenceFilters where the
    sequence declares them. Where none does, it is zero before the excitation, +1 after
    it, negates at refocusing pulses (flip >= 135 degrees), and a smaller flip stores a
    transverse order along z and brings a stored one back at the opposite sign, the
    stimulated echo; kicks played at order zero (a STEAM mixing time) add nothing while
    the stored helix keeps attenuating, exactly as a stimulated echo does. A shaped pulse
    that states no flip (an adiabatic passage, a pulse read from a file: its amplitude in
    hertz alone) counts by the angle it turns the spin it is centred on, at the
    power-weighted mean of its frequency track, away from z (`turn_deg`). A shaped pulse
    without a slice gradient selects by its frequency alone: where `f0_mhz` is given, one
    that turns the detected spin, the one at DETECTED_PPM, by less than PASSED_DEG is
    passed over, a suppression or editing pulse whose band misses that spin (stated: so
    is an excitation that small); without `f0_mhz` nothing places the spin and every
    pulse counts. A filter
    standing for a crusher (its crusher_per_mm) kicks on the order it retains, along z
    (stated: the filter names no axis), so a pair around a pulse of length tau weights
    by (2 pi m)^2 tau and rephases. Gradient events are
    instantaneous kicks, the zero-duration limit of the Stejskal-Tanner delta/3 term; a
    DiffusionGradient is a rectangular pulse of its duration from where it stands,
    spread into STEPS equal kicks at the midpoints of as many intervals, so the kicks
    come back in the order of their times; a shaped pulse's slice gradient is two kicks,
    its halves at their midpoints, the first on the order before the pulse and the second
    on the order after it (stated: the order turns at the pulse's middle), so a rephasing
    lobe finds what it rephases.
    """
    order, stored, now, found = 0, -1, 0.0, []
    for k, event in enumerate(sequence.events):
        if isinstance(event, CoherenceFilter):
            order = event.orders[0]
            if event.crusher_per_mm:
                found.append((now, (0.0, 0.0, order * float(event.crusher_per_mm))))
        elif isinstance(event, Gradient):
            kick = [0.0, 0.0, 0.0]
            kick["xyz".index(event.axis)] = order * float(event.moment_per_mm)
            found.append((now, tuple(kick)))
        elif isinstance(event, DiffusionGradient):
            kick = [0.0, 0.0, 0.0]
            kick["xyz".index(event.axis)] = order * float(event.moment_per_mm) / STEPS
            found.extend((now + (step + 0.5) * float(event.duration_s) / STEPS, tuple(kick))
                         for step in range(STEPS))
        elif isinstance(event, Delay):
            now += float(event.t_s)
        elif isinstance(event, (ShapedPulse, Pulse)):
            flip_deg, before = event.flip_deg, order
            shaped = isinstance(event, ShapedPulse)
            if shaped and flip_deg is None:
                flip_deg = turn_deg(event)
            # a pulse that selects by its frequency alone and misses the detected spin
            missed = (shaped and f0_mhz is not None and not event.gradient_hz_per_mm
                      and turn_deg(event, (DETECTED_PPM - float(event.offset_ppm)) * f0_mhz)
                      < PASSED_DEG)
            if not missed and float(flip_deg) >= 135.0:
                order = -order
            elif not missed:
                # a transverse order goes along z, a stored one comes back turned over
                order, stored = (0, order) if order else (-stored, stored)
            # a filter that follows before time passes declares the order the pulse leaves
            declared = next((e for e in sequence.events[k + 1:]
                             if not isinstance(e, (Gradient, Projection))), None)
            if isinstance(declared, CoherenceFilter):
                order = declared.orders[0]
            if shaped:
                duration = float(event.duration_s)
                if event.gradient_hz_per_mm:
                    # the slice gradient's two halves, the order turning between them
                    shape = (np.ones(2) if event.gradient_shape is None
                             else np.asarray(event.gradient_shape, dtype=np.float64))
                    along = (np.eye(3)["xyz".index(event.gradient_axis)]
                             if event.gradient_normal is None else event.gradient_normal)
                    halves = (shape[:shape.size // 2].mean(), shape[shape.size // 2:].mean())
                    for half, played in enumerate((before, order)):
                        moment = (played * float(event.gradient_hz_per_mm) * halves[half]
                                  * duration / 2.0)
                        found.append((now + (0.25 + 0.5 * half) * duration,
                                      tuple(float(m) for m in moment * along)))
                now += duration
    return now, sorted(found, key=lambda kick: kick[0])


#**************#
#   b matrix   #
#**************#
def b_matrix_ms_um2(sequence, f0_mhz=None):
    """The b-matrix of a sequence in ms per um^2, (3, 3): B_ij = (2 pi)^2 times the
    integral of kappa_i kappa_j over time, kappa the helix the kicks build per axis, so
    the crushers' cross terms between the axes are in it; its trace is `b_value_ms_um2`.
    `f0_mhz` as for `kicks`."""
    end, found = kicks(sequence, f0_mhz)
    helix, matrix = np.zeros(3), np.zeros((3, 3))
    for (t_s, kick), until in zip(found, [t for t, _ in found[1:]] + [end]):
        helix = helix + np.asarray(kick)
        matrix = matrix + np.outer(helix, helix) * (until - t_s)
    return matrix * (2.0 * math.pi * 1e3) ** 2 * 1e-9  # 1/m^2 s to ms/um^2


#*************#
#   b value   #
#*************#
def b_value_ms_um2(sequence, f0_mhz=None):
    """The b-value of a sequence in ms per um^2, the trace of its b-matrix: standard
    sequences come out slightly diffusion weighted by their crushers, as on a scanner.
    `f0_mhz` as for `kicks`."""
    return float(np.trace(b_matrix_ms_um2(sequence, f0_mhz)))


#*****************#
#   attenuation   #
#*****************#
def attenuation(sequence, d_um2_ms, radius_um=0.0, f0_mhz=None):
    """The powder-averaged signal of randomly oriented infinitely long cylinders under
    the sequence's own kicks: the consensus minimal model (Ligneul et al. 2024, section
    5.1) with the diffusivity D along the fibre and the radius R across it, the sticks at
    R = 0.

    Along a cylinder of direction n the diffusion is free, exp(-D n^T B n) with the
    b-matrix B, so a single-direction b gives exp(-b D cos^2 theta) and three-axis
    crushers nearly exp(-b D / 3). Across it the diffusion is restricted, in the Gaussian
    phase approximation of van Gelderen et al. 1994 (JMR B 103:255) taken to the kicks'
    zero-duration limit: ln E = -(2 pi)^2 sum_m c_m sum_ij (k_i . k_j across n)
    exp(-D a_m^2 |t_i - t_j|), with a_m the roots of J1' over R and c_m = 1 / (a_m^2
    (a_m^2 R^2 - 1)); a kick pair q apart by Delta is van Gelderen's pulsed pair at
    delta -> 0, and at long Delta it is the cylinder's form factor exp(-(2 pi q)^2
    R^2 / 4). The average over the fibre directions, a uniform powder (stated: the
    voxel carries no fibre orientation), is summed over DIRECTIONS points of a
    Fibonacci sphere, which reproduces the sticks' closed form sqrt(pi / (4 b D))
    erf(sqrt(b D)) for a single-direction b. Units: D in um^2/ms, R in um; `f0_mhz` as
    for `kicks`.
    """
    end, found = kicks(sequence, f0_mhz)
    if not found:
        return 1.0
    times = np.asarray([t for t, _ in found]) * 1e3                       # ms
    moments = np.asarray([kick for _, kick in found]) * 1e-3               # cycles per um
    matrix = b_matrix_ms_um2(sequence, f0_mhz)
    k = np.arange(DIRECTIONS) + 0.5
    polar, azimuth = np.arccos(1.0 - 2.0 * k / DIRECTIONS), math.pi * (1.0 + math.sqrt(5.0)) * k
    n = np.stack([np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth),
                  np.cos(polar)], axis=1)                                   # (directions, 3)
    along = np.einsum("di,ij,dj->d", n, matrix, n) * d_um2_ms
    if radius_um > 0.0:
        # the kicks' components across every direction, and their pairwise correlation
        # through the cylinder's modes
        across = (moments[None, :, :]
                  - np.einsum("dj,kj->dk", n, moments)[:, :, None] * n[:, None, :])
        pairs = np.einsum("dik,djk->dij", across, across)                  # (directions, k, k)
        gaps = np.abs(times[:, None] - times[None, :])                     # ms
        alpha = ROOTS / radius_um
        weights = 1.0 / (alpha ** 2 * (ROOTS ** 2 - 1.0))
        decay = np.exp(-d_um2_ms * alpha[:, None, None] ** 2 * gaps[None, :, :])
        along = along + (2.0 * math.pi) ** 2 * np.einsum(
            "dij,ij->d", pairs, np.einsum("m,mij->ij", weights, decay))
    return float(np.mean(np.exp(-along)))
