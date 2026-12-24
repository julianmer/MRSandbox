####################################################################################################
#                                           test_face.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 22/12/26                                                                                #
#                                                                                                  #
# Purpose: Gates of console.face: an agent's acquisition hands over what a scanner does and        #
#          nothing of the subject, whose truth the session keeps.                                  #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import dataclasses
import inspect

import numpy as np
import pytest
from augmentrum.augmentation import TransientSynthesizer

from mrsandbox.console.face import ScannerFace
from mrsandbox.console.session import Session

ICBM = "Brain, ICBM152 average, 2 mm"


#**************************************************************************************************#
#                                        Class TestScannerFace                                     #
#**************************************************************************************************#
@pytest.mark.render
class TestScannerFace:

    def test_the_agent_sees_the_scanner_and_the_session_keeps_the_truth(self):
        session = Session(ICBM)
        # ideal pulses, the loop's choice of fidelity, made before the face
        session.protocol.real = False
        face = ScannerFace(session)
        picture, affine = face.localizer()
        assert picture.ndim == 3 and picture.dtype == np.uint8 and affine.shape == (4, 4)
        face.place((0.0, -40.0, 25.0), (20.0, 20.0, 20.0))
        assert session.position_mm == [0.0, -40.0, 25.0]
        # a quick card: no train, two averages
        face.card.water_suppression = "assumed residual"
        face.card.averages, face.card.npoints = 2, 1024
        look = face.outlook()
        assert set(look) <= set(ScannerFace.OUTLOOK) and look["violations"] == ()
        assert not {"subject", "gm", "wm", "csf", "lipid_mm", "linewidth_hz"} & set(look)
        acquired = face.acquire()
        assert [a["name"] for a in acquired] == ["1 PRESS water reference", "2 PRESS TE 30"]
        for a, exam in zip(acquired, session.queue):
            header = a["data"].hdr_ext.to_dict()
            assert "EchoTime" in header and not any(k.startswith("Simulation") for k in header)
            assert set(a["prescan"]) == {"frequency_mhz", "water_linewidth_hz",
                                         "water_suppression_factor"}
            # the session behind the face keeps what the agent does not see
            assert exam.truth and "SimulationGroundTruth" in exam.data.hdr_ext.to_dict()
        assert face.clock_s > 0.0
        # a card already run is not run again
        assert len(face.acquire()) == 2 and len(session.queue) == 4


#**************************************************************************************************#
#                                     Class TestFaceSettings                                       #
#**************************************************************************************************#
class TestFaceSettings:

    def test_the_agent_sets_the_adjustments_and_not_the_fidelity_the_loop_chose(self):
        session = Session(ICBM)
        session.protocol.real = False
        face = ScannerFace(session)
        # a scanner has no switch between ideal and real pulses, nor a rendering under a cell
        face.card.real, face.card.mrsi_oversampling = True, 1
        face.outlook()
        assert face.card.real is False and face.card.mrsi_oversampling == 2
        face.adjust("linear", 30, 123.25)
        assert (session.shim, session.shim_mm, session.frequency_mhz) == ("linear", 30.0, 123.25)
        face.adjust()
        assert (session.shim, session.shim_mm, session.frequency_mhz) == ("quadratic", None, None)


#**************************************************************************************************#
#                                          Class TestRun                                           #
#**************************************************************************************************#
@pytest.mark.render
@pytest.mark.skipif("times_s" not in inspect.signature(TransientSynthesizer.tracks).parameters,
                    reason="a run in blocks needs an Augmentrum that draws tracks at given times")
class TestRun:

    def test_a_run_goes_on_over_the_blocks_the_agent_acquires_as_it_acts(self):
        tracks = []
        for blocks in ((8,), (4, 4)):
            session = Session(ICBM)
            session.seed, session.protocol.real = 3, False
            face = ScannerFace(session)
            face.card.water_suppression, face.card.water_reference = "assumed residual", 0
            face.card.npoints = 1024
            face.start(60.0)
            for k, averages in enumerate(blocks):
                face.card.averages = averages
                # the agent moves the voxel between the blocks
                if k:
                    face.place((0.0, -30.0, 25.0), (20.0, 20.0, 20.0))
                face.acquire()
            tracks.append(np.concatenate([exam.tracks["frequency_hz"] for exam in session.queue]))
        # one course through the blocks, a clock of the transients played
        assert np.allclose(tracks[0], tracks[1])
        assert face.clock_s == pytest.approx(8 * face.card.tr_ms / 1000.0)
        # the moved voxel kept the run's adjustment: its shim box and its prescan
        first, moved = session.queue
        assert session.fields()["field"].shim_box[0] == first.position_mm
        assert moved.prescan == first.prescan
        # adjusting again shims and centres the next block at its own voxel
        face.adjust()
        face.card.averages = 2
        face.acquire()
        assert session.fields()["field"].shim_box[0] == moved.position_mm
        assert session.queue[-1].prescan != first.prescan
        # a run keeps to its length
        face.card.averages = 100
        with pytest.raises(ValueError):
            face.acquire()
        face.stop()
        assert session.live is None

    def test_a_run_goes_on_through_a_change_of_tr(self):
        tracks = []
        for blocks in (((4, 2000.0), (4, 1500.0)), ((4, 2000.0), (2, 1500.0), (2, 1500.0))):
            session = Session(ICBM)
            session.seed, session.protocol.real = 3, False
            face = ScannerFace(session)
            face.card.water_suppression, face.card.water_reference = "assumed residual", 0
            face.card.npoints = 1024
            face.start(60.0)
            for averages, tr_ms in blocks:
                face.card.averages, face.card.tr_ms = averages, tr_ms
                face.acquire()
            tracks.append(np.concatenate([exam.tracks["frequency_hz"] for exam in session.queue]))
            times = np.concatenate([exam.data.hdr_ext.to_dict()["SimulationSchedule"]["block"][
                "times_s"] for exam in session.queue])
            # each transient where its repetition starts, the clock what they took
            assert np.allclose(times, [0.0, 2.0, 4.0, 6.0, 8.0, 9.5, 11.0, 12.5])
            assert face.clock_s == pytest.approx(14.0)
        assert np.allclose(tracks[0], tracks[1])

    def test_a_blocks_first_transient_follows_the_last_blocks_design(self):
        session = Session(ICBM)
        session.seed, session.protocol.real = 3, False
        face = ScannerFace(session)
        face.card.water_suppression, face.card.water_reference = "assumed residual", 0
        face.card.averages, face.card.npoints = 2, 1024
        face.start(60.0)
        face.acquire()
        last = session.live["prior"]
        face.card.tr_ms = 1000.0
        face.acquire()
        (room,) = [room for room in session.live["rooms"].values()
                   if any(key[2] is last for key in room._renders)]
        clean = {key[2] is last: render[1] for key, render in room._renders.items()}
        # the first repetition at 1 s recovered over the 2 s of the one before it
        assert np.abs(clean[True]).max() > 1.2 * np.abs(clean[False]).max()
        # the block after an adjustment starts from dummy scans of its own design
        face.adjust()
        face.acquire()
        (room,) = session.live["rooms"].values()
        assert all(key[2] is None for key in room._renders)

    def test_a_block_that_changes_nothing_plays_the_renders_again_exactly(self):
        data = []
        for fresh in (False, True):
            session = Session(ICBM)
            session.seed, session.protocol.real = 3, False
            face = ScannerFace(session)
            face.card.water_suppression, face.card.water_reference = "assumed residual", 0
            face.card.averages, face.card.npoints = 4, 1024
            face.start(60.0)
            face.acquire()
            if fresh:
                # renders anew, after the dummy scans of the design the last block played
                session.live["rooms"].clear()
                session.live["prior"] = None
            face.acquire()
            assert len(session.live["rooms"]) == 1
            data.append(np.asarray(session.queue[-1].data[:]))
        assert np.array_equal(data[0], data[1])

    def test_a_card_prepared_ahead_plays_its_renders_without_moving_the_run(self):
        data = []
        for prepared in (False, True):
            session = Session(ICBM)
            session.seed, session.protocol.real = 3, False
            face = ScannerFace(session)
            face.card.water_suppression, face.card.water_reference = "assumed residual", 0
            face.card.averages, face.card.npoints = 4, 1024
            face.start(60.0)
            face.acquire()
            longer = dataclasses.replace(face.card, te_ms=40.0)
            if prepared:
                clock, times = face.clock_s, list(session.live["times"])
                face.prepare(longer)
                assert (face.clock_s, session.live["times"]) == (clock, times)
                rooms = dict(session.live["rooms"])
                renders = {held: set(room._renders) for held, room in rooms.items()}
            face.card = longer
            face.acquire()
            if prepared:
                # the block rendered nothing of its own
                assert session.live["rooms"] == rooms
                assert {held: set(room._renders) for held, room in rooms.items()} == renders
            data.append(np.asarray(session.queue[-1].data[:]))
        assert np.array_equal(data[0], data[1])
