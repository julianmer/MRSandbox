####################################################################################################
#                                           multiplex.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 05/09/26                                                                                #
#                                                                                                  #
# Purpose: Multiplexed acquisition: several named conditions (edited ON and OFF, a TE series, any  #
#          set of sequences) acquired against ONE realized truth, stacked on the standard          #
#          NIfTI-MRS editing dimension. This is the object a closed acquisition loop reasons       #
#          over: what the conditions measure jointly about one subject.                            #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import numpy as np

from mrsandbox.engine import Engine
from mrsandbox.phantom.macromolecules import CoupledMM
from mrsandbox.phantom.solution import Phantom
from mrsandbox.phantom.volume import turning
from mrsandbox.scan.virtual_scan import VirtualScan
from mrsandbox.scan.voxel import draw, nifti_mrs, scanner_fields, stream


#**************#
#   run keys   #
#**************#
# the run's leaves of the parameter tree (scan.defaults) that are the synthesizer's arguments
RUN_KEYS = ("drift_hz_per_min", "ar_sigma_hz", "resp_freq_hz", "resp_amp_hz", "phase_jitter_deg",
            "amp_jitter_frac", "broaden_hz", "events_per_min")


#**************************************************************************************************#
#                                          Class Multiplex                                         #
#**************************************************************************************************#
#                                                                                                  #
# Named acquisition conditions sharing one brain, scanner, parameter tree, and truth draw.         #
#                                                                                                  #
#**************************************************************************************************#
class Multiplex:
    """Named acquisition conditions sharing one brain, scanner, parameter tree, and
    truth draw.

    Every condition is a full VirtualScan differing only in its sequence, so water,
    lipids, macromolecules, B0, and coils apply identically; one parameter draw serves
    all conditions (the subject does not change between sub-acquisitions), while noise
    is drawn per condition. `acquire` stacks the conditions on DIM_EDIT in their given
    order, after the receive channels on DIM_COIL (an array's, or the one ideal channel).

    Args:
        brain, scanner: As for VirtualScan.
        sequences: Mapping of condition name to Sequence (e.g. MegaPress.pair()).
        combinations: Optional mapping of combination name to per-condition weights
            (e.g. Hermes.combinations); recorded in the header and applied by combine().
        compiled: Run the conditions through the engine's jitted per-system graphs, as
            VirtualScan.voxel does: the first acquisition compiles every system of every
            condition (seconds), every further one replays. Worth it for a closed loop
            acquiring many times from one Multiplex; a one-shot acquisition is faster
            plain.
        **kwargs: Forwarded to every condition's VirtualScan (params, water, coils...).
    """

    #**********#
    #   init   #
    #**********#
    def __init__(self, brain, scanner, sequences, combinations=None, compiled=False, **kwargs):
        self.conditions = ()
        self.combinations = dict(combinations) if combinations else {}
        self.compiled = compiled
        self.brain = brain
        self.scanner = scanner
        # one engine for every condition: designs of one structure share its graphs; a caller
        # that builds room after room (the console, exam after exam) passes its own, so the
        # graphs outlive the room
        isochromats = kwargs.pop("isochromats", 32)
        if self.combinations and "mm" not in kwargs and not isinstance(brain, Phantom):
            # a weighted difference edits: the coupled systems, as VirtualScan gives an
            # editing design
            kwargs["mm"] = CoupledMM()
        self._kwargs = dict(kwargs, engine=kwargs.pop("engine", None)
                            or Engine(scanner, isochromats=isochromats))
        self.scans = {}
        for name, sequence in sequences.items():
            self.add(name, sequence)
        self.params = self.scans[self.conditions[0]].params

    #****************#
    #   conditions   #
    #****************#
    def add(self, name, sequence):
        """Register one more condition (a loop's next candidate) on the shared
        engine, brain, scanner, and parameter tree."""
        self.scans[name] = VirtualScan(self.brain, self.scanner, sequence, **self._kwargs)
        self.conditions = self.conditions + (name,)

    #*****************#
    #   acquisition   #
    #*****************#
    def acquire(self, position_mm, size_mm, seed=None, npoints=2048, dwell_s=1.0 / 4000.0,
                conditions=None, step=0, averages=1):
        """Acquire conditions of one voxel and return NIfTI-MRS on DIM_COIL then DIM_EDIT.

        Returns data of shape (1, 1, 1, npoints, channels, n_conditions); the header records the
        condition order, the shared realized truth, and the voxel placement. The
        subject is the seed's; `conditions` selects a subset in the given order
        (default all), `step` the noise stream of the seed (a loop acquiring one
        subject over many steps takes fresh noise each time), and every condition is
        the average of `averages` transients.
        """
        conditions = tuple(self.conditions if conditions is None else conditions)
        seed, truth, rng = draw(self.params, seed, step,
                                self._stream(position_mm, size_mm))
        stack = []
        for name in conditions:
            voxel = self.scans[name].voxel(position_mm, size_mm, compiled=self.compiled)
            _, fid = voxel._clean_fid(truth, npoints, dwell_s)
            stack.append(voxel.sensitivities()[:, None] * fid[None, :]
                         + voxel.noise(truth, rng, npoints, dwell_s, averages))
        data = np.swapaxes(np.stack(stack, axis=-1), 0, 1)[None, None, None]
        hdr = self._header(conditions, position_mm, size_mm, seed, step, averages, truth)
        return nifti_mrs(data, dwell_s, hdr)

    def acquire_components(self, position_mm, size_mm, seed=None, npoints=2048,
                           dwell_s=1.0 / 4000.0, conditions=None, step=0, averages=1):
        """Acquire the conditions component by component and return NIfTI-MRS on DIM_COIL,
        DIM_EDIT then DIM_USER_0: the same subject, noise, header, and provenance as
        `acquire` with the same arguments, every condition split into the signal
        components named in the header's SimulationComponents (the union over the
        conditions in order of appearance, a component silent in a condition being
        zero there, and noise last), so the components sum to the acquisition
        exactly. The second file of a training pair (Voxel.acquire_components)."""
        conditions = tuple(self.conditions if conditions is None else conditions)
        seed, truth, rng = draw(self.params, seed, step,
                                self._stream(position_mm, size_mm))
        parts, names = [], []
        for name in conditions:
            voxel = self.scans[name].voxel(position_mm, size_mm, compiled=self.compiled)
            sensitivities = voxel.sensitivities()
            fids = {n: sensitivities[:, None] * fid[None, :]
                    for n, fid in voxel._component_fids(truth, npoints, dwell_s).items()}
            names += [n for n in fids if n not in names]
            fids["noise"] = voxel.noise(truth, rng, npoints, dwell_s, averages)
            parts.append(fids)
        names.append("noise")
        zero = np.zeros_like(parts[0]["noise"])
        # (channels, npoints, conditions, components), the channels then moved behind the time
        data = np.stack([np.stack([fids.get(n, zero) for n in names], axis=-1) for fids in parts],
                        axis=-2)
        data = np.swapaxes(data, 0, 1)[None, None, None]
        hdr = self._header(conditions, position_mm, size_mm, seed, step, averages, truth)
        hdr.set_dim_info(2, "DIM_USER_0",
                         info="MRSandbox: the signal components named in SimulationComponents.")
        hdr.set_user_def("SimulationComponents", {"names": names},
                         "MRSandbox: the components on DIM_USER_0, in order; they sum to "
                         "the acquisition of the same seed and step.")
        return nifti_mrs(data, dwell_s, hdr)

    def _stream(self, position_mm, size_mm):
        """The number of the stack's noise stream at a voxel: every condition's sequence,
        whichever of them are acquired."""
        return stream([self.scans[name].sequence for name in self.conditions],
                      list(self.conditions), tuple(float(x) for x in position_mm),
                      tuple(float(x) for x in np.broadcast_to(size_mm, 3)))

    def _header(self, conditions, position_mm, size_mm, seed, step, averages, truth):
        """The header extension every acquisition of a condition stack carries."""
        from nifti_mrs.hdr_ext import Hdr_Ext

        voxel = self.scans[conditions[0]].voxel(position_mm, size_mm)
        hdr = Hdr_Ext(voxel._f0_mhz(), "1H")
        hdr.set_dim_info(0, "DIM_COIL")
        hdr.set_dim_info(1, "DIM_EDIT")
        scanner_fields(hdr, voxel.scan.scanner, voxel.scan.sequence)
        hdr.set_user_def(
            "SimulationGroundTruth",
            {"seed": seed, "step": int(step), "averages": int(averages), "params": truth.to_dict(),
             "tissue_fractions": dict(voxel.fractions._asdict())},
            "MRSandbox: the one realized parameter tree shared by every condition.",
        )
        record = {"names": list(conditions),
                  "sequences": [type(self.scans[n].sequence).__name__ for n in conditions]}
        if self.combinations:
            record["combinations"] = self.combinations
        hdr.set_user_def(
            "SimulationConditions",
            record,
            "MRSandbox: the multiplexed conditions on DIM_EDIT, in order.",
        )
        hdr.set_user_def(
            "SimulationPhantom",
            {"brain": self.brain.name, "position_mm": [float(x) for x in position_mm],
             "size_mm": list(size_mm) if hasattr(size_mm, "__len__") else float(size_mm)},
            "MRSandbox: the virtual brain and the voxel placement.",
        )
        return hdr

    #*************#
    #   combine   #
    #*************#
    def combine(self, acquisition, name):
        """One named combination of an acquired condition stack (e.g. the Hadamard GABA
        difference): the weighted sum over DIM_EDIT, returned as a complex array of
        the voxel's remaining dimensions (the FID by the channels, or by the channels and
        the components of an `acquire_components` file)."""
        weights = self.combinations[name]
        # the file's own conditions, in its order (an acquisition of some, or in another order)
        names = acquisition.hdr_ext["SimulationConditions"]["names"]
        if set(weights) - set(names):
            raise ValueError(f"the acquisition lacks {sorted(set(weights) - set(names))} of the "
                             f"{name} combination")
        w = np.asarray([weights[c] for c in names], dtype=np.float32)
        axis = 4 + acquisition.dim_tags.index("DIM_EDIT")
        return np.tensordot(np.asarray(acquisition[:])[0, 0, 0], w, axes=([axis - 3], [0]))

    #****************#
    #   transients   #
    #****************#
    def transients(self, position_mm, size_mm, schedule, tr_s=2.0, seed=None,
                   npoints=2048, dwell_s=1.0 / 4000.0, synthesis=None, displacement_mm=None,
                   motion_mm=None, rotation_deg=None, pivot_mm=(0.0, 0.0, 0.0), step=0,
                   frequency_start_hz=0.0, turn_deg=None, paradigm=None, block=None):
        """Acquire a schedule of transients and return NIfTI-MRS on DIM_COIL then DIM_DYN.

        The schedule names one condition per transient (a closed loop may interleave
        them arbitrarily); an integer repeats the first condition. One truth serves the
        whole run, while the scanner and the subject evolve across it through
        Augmentrum's TransientSynthesizer: frequency drift, autoregressive wander and
        breathing, a phase coupled to the frequency plus receiver jitter, amplitude
        wander, growing broadening, and sparse motion events, its 3 T envelope by
        default. Its four per-transient tracks (frequency, phase, amplitude, extra
        Lorentzian broadening) multiply every transient's clean FID as Augmentrum's own
        train factor does, a exp(-pi L t) exp(i (2 pi f t + phi)), and receiver noise is
        drawn per transient. The heart (run.cardiac_hz, cardiac_amp_hz, cardiac_csf_amp)
        swings the frequency and, through the synthesizer's coupling, the phase at its rate,
        which the TR aliases, and the amplitude by its fraction per unit of the voxel's CSF.
        The realized tracks are recorded in the header, so alignment algorithms can be
        scored against the truth.

        The spurious echo comes and goes over the run: the exam's echo (its timing,
        width, place and typical size are the geometry's, drawn once in the truth) is
        carried by the transients that spurious.rate picks and by every transient of a
        motion event (a head that moved spoils the crushing), each at its own size about
        the typical one (spurious.spread) and its own phase; the others are clean. The
        header records the size and phase per transient, so a processing step that
        rejects transients can be scored. A single acquisition (`acquire`) carries the
        exam's echo whole.

        Args:
            position_mm, size_mm: The voxel placement.
            schedule: Condition names per transient, or a transient count.
            tr_s: Repetition time, the acquisition clock of the tracks.
            seed: As for acquire; the synthesizer's own seed derives from it.
            npoints, dwell_s: The readout grid.
            synthesis: Keyword arguments for Augmentrum's TransientSynthesizer (its
                ranges, e.g. drift_hz_per_min=0.0 and events_per_min=0.0 for a still
                scanner and subject) and the heart's leaves (cardiac_hz, cardiac_amp_hz,
                cardiac_csf_amp); the transient count, TR, and seed are set here.
            displacement_mm: Where the head is at every transient, (transients, 3) in
                mm from its planned place, or None for a head that stays. The voxel
                stays where the scanner put it, so a displaced transient is rendered
                at the planned position minus the displacement: its tissue fractions,
                water, fat, field, and transmit map are the moved head's, the truth is
                the one subject's, and the shim is still the one fitted for the planned
                place, which the move spoils (motion within a transient is not
                modelled). Recorded in the header.
            motion_mm: A (low, high) range in mm, or None: every motion event of the
                synthesizer (the ones that kick its frequency, phase, and amplitude
                tracks) also moves the head by a step of that size in a random
                direction, for the event's transients, and for good when the event is
                persistent. The range is the user's (stated: no measured distribution
                is typed); the steps add to `displacement_mm` and are drawn after
                everything else, so a run without them is unchanged.
            rotation_deg: How the head is turned at every transient, (transients, 3)
                angles about x, y, z in degrees (applied in that order) about
                `pivot_mm`, the phantom's origin unless given, before the displacement;
                None for a head that does not turn. The voxel's box stays aligned with
                the head's axes (small angles; stated).
            turn_deg: The voxel's own turn as the scanner placed it, angles about x, y, z
                in degrees applied in that order (phantom.volume.turning); None leaves it
                square to the world. Recorded in the header.
            pivot_mm: The point the head turns about.
            frequency_start_hz: Where the scanner's frequency stands when the run starts, added to
                the whole frequency track: a scanner that drifted through earlier runs and was
                not centred again. Zero is a run that starts on resonance.
            step: Which noise stream of the seed this run takes (scan.voxel draw): one
                seed is one subject, and every further run of that subject takes another
                step for fresh noise and a fresh course of the scanner's instabilities.
            paradigm: A scan.paradigm.Paradigm, when the run is functional: the levels of the
                metabolites the truth's fmrs.effect names follow the task through the
                paradigm's response, each with its own drawn rise and decay, at its drawn
                fractional change at the plateau; the BOLD effect rides the broadening track
                with its own fast course, the lines narrowing by the drawn hertz per tesla
                and the heights rising by the drawn fraction. The courses are exact: each
                metabolite's plateau is rendered through the same path and the difference
                scaled by its response (the basis is linear in the levels). The header records
                the paradigm, every response and course and the BOLD track per transient.
            block: This call as a block of a run that goes on over several calls, (step, start,
                length), or None for a run of these transients alone: the run's course (the
                synthesizer's tracks, the heart, the motion events, the spurious echoes, a task's
                time) is drawn for its `length` transients from that step of the seed, and these
                transients are the ones from `start` on. Blocks acquired one after the other, each
                with its own conditions and voxel, so follow one course, while each takes noise
                of its own (`step`). Recorded in the header.
        """
        try:
            import augmentrum
            from augmentrum.augmentation import TransientSynthesizer
        except ImportError as error:
            raise ImportError("transients need Augmentrum (pip install augmentrum)") from error
        from nifti_mrs.hdr_ext import Hdr_Ext

        if isinstance(schedule, int):
            schedule = [self.conditions[0]] * schedule
        schedule = list(schedule)
        seed, truth, rng = draw(self.params, seed, step,
                                self._stream(position_mm, size_mm))

        n = len(schedule)
        start, total = (0, n) if block is None else (int(block[1]), int(block[2]))
        # the run's leaves of the drawn truth are the synthesizer's arguments unless
        # `synthesis` sets them
        drawn = {key: float(truth["run"][key]) for key in RUN_KEYS
                 if "run" in truth and key in truth["run"]}
        synthesis = {**drawn, **dict(synthesis or {})}
        if motion_mm is None and "run" in truth and float(truth["run"].get("motion_mm", 0.0)) > 0.0:
            motion_mm = (float(truth["run"]["motion_mm"]), float(truth["run"]["motion_mm"]))
        synth_seed = int((rng if block is None else np.random.default_rng(
            np.random.SeedSequence(seed, spawn_key=(int(block[0]), 0)))).integers(2 ** 31))
        # the heart beside the breathing: the frequency swings at the subject's rate (which the
        # TR aliases), the phase follows it as the synthesizer couples it to the frequency, and
        # the signal swings with the voxel's CSF, each from a phase of its own
        # (its leaves ride with the synthesis arguments, so a still recipe pins them too)
        heart = {key: float(synthesis.pop(f"cardiac_{key}",
                                          truth.get("run", {}).get(f"cardiac_{key}", 0.0)))
                 for key in ("hz", "amp_hz", "csf_amp")}
        synth = TransientSynthesizer(n_transients=total, tr_s=float(tr_s), seed=synth_seed,
                                     **synthesis)
        # the realized tracks, which Augmentrum applies through the same factor
        freq_hz, phase_rad, amplitude, broaden_hz = synth.tracks(synth.rng.numpy_rng())
        freq_hz = freq_hz + float(frequency_start_hz)
        if heart["amp_hz"] > 0.0 or heart["csf_amp"] > 0.0:
            beats = 2.0 * np.pi * heart["hz"] * np.arange(total) * float(tr_s)
            turns = np.random.default_rng([synth_seed, 3]).uniform(0.0, 2.0 * np.pi, 2)
            swing = heart["amp_hz"] * np.cos(beats + turns[0])
            freq_hz = freq_hz + swing
            # the synthesizer draws its coupling inside its tracks: the middle of its range here
            coupling = synth.phase_coupling_deg_per_hz
            phase_rad = phase_rad + np.radians(float(np.mean(coupling))) * swing
            csf = self.scans[schedule[0]].voxel(position_mm, size_mm).fractions.csf
            amplitude = amplitude * (1.0 + heart["csf_amp"] * csf
                                     * np.cos(beats + turns[1]))

        moved = np.zeros((total, 3))
        if motion_mm is not None:
            if not hasattr(synth, "last_events_"):
                raise ImportError("motion_mm needs an Augmentrum whose TransientSynthesizer "
                                  "records its motion events (last_events_)")
            steps = np.random.default_rng([synth_seed, 1])
            for event in synth.last_events_:
                direction = steps.standard_normal(3)
                jump = steps.uniform(*motion_mm) * direction / np.linalg.norm(direction)
                moved[event["start"]:total if event["persistent"] else event["stop"]] += jump
        # this call's transients of the run
        played = slice(start, start + n)
        freq_hz, phase_rad, amplitude, broaden_hz, moved = (
            track[played] for track in (freq_hz, phase_rad, amplitude, broaden_hz, moved))
        if displacement_mm is not None:
            moved = moved + np.asarray(displacement_mm, dtype=np.float64).reshape(n, 3)
        # where the voxel, fixed in the scanner, sits in the frame of the moved head:
        # the head went p -> R (p - pivot) + pivot + d, so the voxel reads the head at
        # R^T (p - pivot - d) + pivot
        planned = np.asarray(position_mm, dtype=np.float64)
        pivot = np.asarray(pivot_mm, dtype=np.float64)
        turned = (np.zeros((n, 3)) if rotation_deg is None
                  else np.asarray(rotation_deg, dtype=np.float64).reshape(n, 3))
        places = []
        for shift, angles in zip(moved, turned):
            places.append(tuple(np.round(turning(angles).T @ (planned - pivot - shift) + pivot,
                                         9)))
        box = None if turn_deg is None or not np.any(turn_deg) else turning(turn_deg)
        clean, echo, voxels = {}, {}, {}
        for name, place in set(zip(schedule, places)):
            still = np.allclose(place, planned)
            voxel = self.scans[name].voxel(place, size_mm, compiled=self.compiled,
                                           shim_at_mm=None if still else tuple(planned),
                                           turn=box)
            parts = voxel._component_fids(truth, npoints, dwell_s)
            echo[name, place] = parts.pop("spurious", None)
            clean[name, place] = sum(parts.values())
            voxels[name, place] = voxel
        # the task's courses: each course metabolite's response per transient and its change
        # at the plateau rendered on the one truth (its level set for the render and put back:
        # the lines are the same, the weights read the levels), and the BOLD track
        responses, course, bold, bold_hz, bold_rise = {}, {}, None, 0.0, 0.0
        if paradigm is not None:
            times = (start + np.arange(n)) * float(tr_s)
            effects = {name: float(value) for name, value in truth.fmrs.effect.items()
                       if name in truth.conc and float(value) != 0.0}
            for name, effect in effects.items():
                responses[name] = paradigm.response(times, float(truth.fmrs.rise_s[name]),
                                                    float(truth.fmrs.decay_s[name]))
                level = float(truth.conc[name])
                dict.__setitem__(truth.conc, name, level * (1.0 + effect))
                try:
                    for (condition, place), voxel in voxels.items():
                        parts = voxel._component_fids(truth, npoints, dwell_s)
                        parts.pop("spurious", None)
                        course[name, condition, place] = (sum(parts.values())
                                                          - clean[condition, place])
                finally:
                    dict.__setitem__(truth.conc, name, level)
            bold = paradigm.response(times, float(truth.fmrs.bold_s), float(truth.fmrs.bold_s))
            bold_hz = float(truth.fmrs.bold_hz_per_t) * self.scanner.b0_t
            bold_rise = float(truth.fmrs.bold_amplitude)
        # which transients carry the exam's echo, at what size and phase (scan.defaults spurious)
        spur = truth.spurious
        ghosts = np.random.default_rng([synth_seed, 2])
        carries = ghosts.random(total) < spur.rate
        for event in getattr(synth, "last_events_", ()):
            carries[event["start"]:event["stop"]] = True
        size = np.where(carries, spur.amplitude * ghosts.uniform(1.0 - spur.spread,
                                                                 1.0 + spur.spread, total), 0.0)
        turn = ghosts.uniform(0.0, 360.0, total)
        carries, size, turn = carries[played], size[played], turn[played]

        grid = np.arange(npoints) * dwell_s
        # the voxel as the scanner placed it: the channels and their noise do not follow the head
        voxel = self.scans[schedule[0]].voxel(position_mm, size_mm, turn=box)
        sensitivities = voxel.sensitivities()
        data = np.zeros((1, 1, 1, npoints, sensitivities.size, n), dtype=np.complex64)
        for k, name in enumerate(schedule):
            modulation = amplitude[k] * np.exp(-np.pi * broaden_hz[k] * grid) * np.exp(
                1j * (2.0 * np.pi * freq_hz[k] * grid + phase_rad[k]))
            fid = clean[name, places[k]]
            if bold is not None:
                for metabolite, response in responses.items():
                    fid = fid + response[k] * course[metabolite, name, places[k]]
                modulation = modulation * (1.0 + bold_rise * bold[k]) * np.exp(
                    np.pi * bold_hz * bold[k] * grid)
            if size[k] > 0.0:
                # the rendered echo, scaled to this transient's size and turned to its phase
                fid = fid + echo[name, places[k]] * (size[k] / spur.amplitude) * np.exp(
                    1j * np.radians(turn[k] - spur.phase_deg))
            data[0, 0, 0, :, :, k] = np.transpose(
                sensitivities[:, None] * (fid * modulation)[None, :]
                + voxel.noise(truth, rng, npoints, dwell_s))

        hdr = Hdr_Ext(voxel._f0_mhz(), "1H")
        hdr.set_dim_info(0, "DIM_COIL")
        hdr.set_dim_info(1, "DIM_DYN")
        first = self.scans[schedule[0]]
        scanner_fields(hdr, first.scanner, first.sequence, tr_s=tr_s)
        hdr.set_user_def(
            "SimulationGroundTruth",
            {"seed": seed, "step": int(step), "params": truth.to_dict(),
             "tissue_fractions": dict(voxel.fractions._asdict())},
            "MRSandbox: the one realized parameter tree shared by every transient.",
        )
        hdr.set_user_def(
            "SimulationSchedule",
            {"conditions": schedule, "tr_s": float(tr_s),
             "block": None if block is None else {"step": int(block[0]), "start": start,
                                                  "length": total},
             "synthesis": {"module": "augmentrum.augmentation.TransientSynthesizer",
                           "version": augmentrum.__version__, "seed": synth_seed,
                           **{key: (list(value) if isinstance(value, tuple) else value)
                              for key, value in synthesis.items()}},
             "frequency_hz": [float(x) for x in freq_hz],
             "phase_deg": [float(np.degrees(x)) for x in phase_rad],
             "amplitude": [float(x) for x in amplitude],
             "broadening_hz": [float(x) for x in broaden_hz],
             # a head that never moved: none
             "displacement_mm": (None if displacement_mm is None and not np.any(moved)
                                 else moved.tolist()),
             "motion_mm": None if motion_mm is None else [float(x) for x in motion_mm],
             "rotation_deg": None if rotation_deg is None else turned.tolist(),
             "pivot_mm": [float(x) for x in pivot],
             "cardiac": ({"rate_hz": heart["hz"], "amp_hz": heart.get("amp_hz", 0.0),
                          "csf_amp": heart.get("csf_amp", 0.0),
                          "phase_deg": [float(np.degrees(t)) for t in turns]}
                         if heart.get("amp_hz", 0.0) > 0.0 or heart.get("csf_amp", 0.0) > 0.0
                         else None),
             "spurious": {"amplitude": [float(x) for x in size],
                          "phase_deg": [float(t) if c else None for t, c in zip(turn, carries)]},
             # a functional run: the task, how far the levels followed it, every course as the
             # fraction of the level per transient, and the BOLD track
             "task": None if bold is None else {
                 "paradigm": paradigm.to_dict(),
                 "responses": {name: [float(r) for r in response]
                               for name, response in responses.items()},
                 "courses": {name: [float(effects[name] * r) for r in response]
                             for name, response in responses.items()},
                 "bold": [float(r) for r in bold],
                 "bold_narrowing_hz": [float(bold_hz * r) for r in bold],
                 "bold_amplitude": [float(bold_rise * r) for r in bold]}},
            "MRSandbox: per transient condition, the realized Augmentrum instability "
            "tracks (the heart's swings inside them, its rate and amplitudes under cardiac), "
            "the spurious echo's size and phase (0 and None where it is absent), and a "
            "functional run's task, courses and BOLD track.",
        )
        hdr.set_user_def(
            "SimulationPhantom",
            {"brain": self.brain.name, "position_mm": [float(x) for x in position_mm],
             "size_mm": list(size_mm) if hasattr(size_mm, "__len__") else float(size_mm),
             "turn_deg": None if box is None else [float(x) for x in turn_deg]},
            "MRSandbox: the virtual brain and the voxel placement.",
        )
        return nifti_mrs(data, dwell_s, hdr)
