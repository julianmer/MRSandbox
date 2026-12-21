####################################################################################################
#                                       test_spectroscopy.py                                       #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 21/12/26                                                                                #
#                                                                                                  #
# Purpose: The spectroscopy recipes' own loaders read their datasets' files as stored, where a     #
#          local copy is placed.                                                                   #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import pathlib

import pytest

from mrsandbox.resources.spectroscopy import Tinnitus
from mrsandbox.scan.calibrate import SpectrumReading

TINNITUS = pathlib.Path(__file__).resolve().parents[2] / "data" / "tinnitus_prisma_3t"


#**************************************************************************************************#
#                                        Class TestTinnitus                                        #
#**************************************************************************************************#
@pytest.mark.skipif(not (TINNITUS / "rda").is_dir(), reason="the tinnitus set is not placed")
class TestTinnitus:

    def test_an_rda_reads_as_one_stored_average_whose_naa_the_reader_finds(self):
        x, dwell_s, f0_mhz, header = Tinnitus._rda(TINNITUS / "rda" / "001_L_F.rda")
        assert x.shape == (1024, 1, 1) and dwell_s == pytest.approx(833e-6)
        assert f0_mhz == pytest.approx(123.254817)
        assert header["ManufacturersModelName"] == "Prisma_Fit"
        assert (header["EchoTime"], header["RepetitionTime"]) == (0.04, 2.0)
        # stored as the conjugate of the engine's sense: the reader turns the axis round
        reading = SpectrumReading.from_arrays(x, dwell_s, f0_mhz, header)
        assert 4.0 < reading.naa_fwhm_hz < 12.0 and 0.3 < reading.creatine_over_naa < 1.0
