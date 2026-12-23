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
import numpy as np
import pytest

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
