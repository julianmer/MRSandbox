####################################################################################################
#                                           test_marss.py                                          #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 04/12/26                                                                                #
#                                                                                                  #
# Purpose: MARSS input gate: a written input reads into the events it states, in each of its       #
#          amplitude units, and MARSS's vendor templates played by the engine give MARSS's         #
#          own published basis.                                                                    #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
import math
import pathlib

import numpy as np
import pytest
import scipy.io

from mrsandbox import Engine, SpinSystem
from mrsandbox.io import read_marss
from mrsandbox.io.fsl import fsl_fid
from mrsandbox.sequences.events import CoherenceFilter, Delay, Gradient, Projection, ShapedPulse

GAMMA = 42.5774785
MARSS = pathlib.Path(__file__).resolve().parents[2] / "data" / "marss"
PUBLISHED = (("PRESSGETE30ms", "press/lcmodel/ge/RawBasis_for_PRESSGE_TE_30"),
             ("PRESSPhilipsTE30ms", "press/lcmodel/philips/RawBasis_for_PRESSPhilips_TE_30"),
             ("PRESSSiemensTE30ms", "press/lcmodel/siemens/RawBasis_for_PRESSSiemens_TE_30"),
             ("STEAMGETE20msTM10ms", "steam/lcmodel/ge/RawBasis_for_STEAMGE_TE_20_TM_10"),
             ("STEAMPhilipsTE20msTM16ms",
              "steam/lcmodel/philips/RawBasis_for_STEAMPhilips_TE_20_TM_10"),
             ("STEAMSiemensTE20msTM10ms",
              "steam/lcmodel/siemens/RawBasis_for_STEAMSTEAM_TE_20_TM_10"))


#*************#
#   helpers   #
#*************#
def written(path, pulse, unit="Hz", **changed):
    """A three-pulse MARSS input at 3 T written to `path`: `pulse` under y, x and z (GE's
    order), the first one's rephase lobe on y beside a lobe on x for the second."""
    pulses = np.empty(3, dtype=object)
    pulses[:] = [pulse, pulse, pulse]
    scipy.io.savemat(path, {
        "rfPulses": pulses, "amplitudeUnit": unit, "durations": [0.0036, 0.0052, 0.0052],
        "delays": [0.003, 0.010, 0.004], "B0": 3.0, "rfOffsets": [300.0, 300.0, 300.0],
        "G": [[0.0, 2.5, 0.0], [1.5, 0.0, 0.0], [0.0, 0.0, 1.5]],
        "rephaseAreas": [[-0.001, -0.004, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        "coherencePathway": [-1, 1, -1], "phaseShifts": [0.0, 0.0, 0.0, 1.0],
        "x": np.linspace(-30, 30, 64), "y": np.linspace(-30, 30, 64),
        "z": np.linspace(-30, 30, 64), "Npoints": 2048, "bandwidth": 5000, **changed})
    return path


#**************************************************************************************************#
#                                          Class TestMarss                                         #
#**************************************************************************************************#
class TestMarss:

    #*********************#
    #   a written input   #
    #*********************#
    def test_a_written_input_reads_as_the_events_it_states(self, tmp_path):
        sinc = 600.0 * np.sinc(3.0 * ((np.arange(200) + 0.5) / 200 * 2.0 - 1.0))
        sequence = read_marss(written(tmp_path / "PRESSTest.mat", sinc))
        assert (sequence.name, sequence.b0_t, sequence.center_ppm) == ("PRESSTest", 3.0, 4.65)
        assert (sequence.npoints, sequence.dwell_s, sequence.resolution) == (2048, 2e-4, (64,) * 3)
        assert sequence.receiver_phase_deg == pytest.approx(math.degrees(1.0))
        # per pulse: the waveform under its own axis, then the dead time and the order kept; the
        # first one's own lobe before the projection that the lobe on the next axis brings
        kinds = [type(e) for e in sequence.events]
        block = [ShapedPulse, Delay, CoherenceFilter]
        assert kinds == ([ShapedPulse, Gradient, Projection, Gradient, Delay, CoherenceFilter]
                         + block + [Projection] + block)
        pulses = [e for e in sequence.events if isinstance(e, ShapedPulse)]
        assert [p.gradient_axis for p in pulses] == ["y", "x", "z"]
        assert [p.gradient_hz_per_mm for p in pulses] == pytest.approx(
            [GAMMA * 2.5, GAMMA * 1.5, GAMMA * 1.5])
        assert [p.duration_s for p in pulses] == [0.0036, 0.0052, 0.0052]
        for pulse in pulses:
            # the carrier in Hz from 0 ppm, the amplitude as written, the positions' span
            assert pulse.offset_ppm == pytest.approx(300.0 / (GAMMA * 3.0))
            assert (pulse.peak_hz, pulse.extent_mm) == (pytest.approx(sinc.max()), 60.0)
            np.testing.assert_allclose(pulse.envelope, sinc / sinc.max(), rtol=1e-6)
        kicks = [(e.axis, e.moment_per_mm) for e in sequence.events if isinstance(e, Gradient)]
        assert kicks == [("y", pytest.approx(GAMMA * -0.004)), ("x", pytest.approx(GAMMA * -0.001))]
        assert [e.t_s for e in sequence.events if isinstance(e, Delay)] == [0.003, 0.010, 0.004]
        assert [e.orders for e in sequence.events
                if isinstance(e, CoherenceFilter)] == [(-1,), (1,), (-1,)]

    def test_gauss_radians_and_a_phase_column_read_as_the_same_pulse(self, tmp_path):
        sinc = 600.0 * np.sinc(3.0 * ((np.arange(200) + 0.5) / 200 * 2.0 - 1.0))
        columns = np.stack([np.abs(sinc), np.where(sinc < 0, math.pi, 0.0)], axis=1)
        plain = read_marss(written(tmp_path / "hz.mat", sinc)).events[0]
        for unit, pulse in (("Gauss", sinc / (100.0 * GAMMA)), ("rad", 2.0 * math.pi * sinc),
                            ("Hz", columns)):
            read = read_marss(written(tmp_path / "other.mat", pulse, unit)).events[0]
            assert read.peak_hz == pytest.approx(plain.peak_hz, rel=1e-6)
            np.testing.assert_allclose(read.envelope, plain.envelope, atol=1e-6)

    #**************#
    #   refusals   #
    #**************#
    def test_a_phase_cycle_and_a_gradient_waveform_are_refused(self, tmp_path):
        sinc = 600.0 * np.sinc(3.0 * ((np.arange(200) + 0.5) / 200 * 2.0 - 1.0))
        with pytest.raises(ValueError, match="phase cycle of 2 steps"):
            read_marss(written(tmp_path / "cycled.mat", sinc,
                               phaseShifts=[[0.0, 0.0, 0.0, 0.0], [0.0, math.pi, 0.0, 0.0]]))
        shaped = np.empty(3, dtype=object)
        shaped[:] = [np.ones((200, 3)), np.zeros(3), np.zeros(3)]
        with pytest.raises(ValueError, match="gradient waveform"):
            read_marss(written(tmp_path / "shaped.mat", sinc, G=shaped))

    #**************************#
    #   the vendor templates   #
    #**************************#
    @pytest.mark.parametrize("template, basis", PUBLISHED)
    def test_a_vendor_template_gives_marss_published_basis(self, template, basis):
        # MARSS's own template of a vendor's PRESS or STEAM (a placed copy of the download in
        # data/) against the basis MARSS published of it (mr-science-lab/mrs-basis-sets, a
        # clone beside it): lactate with Govindaraju's table, as MARSS's, on the template's
        # own positions, in MARSS's frame (the frequency axis mirrored, its 1 Hz Lorentzian)
        template = MARSS / "MARSS-v.20230730" / "Templates" / f"{template}.mat"
        basis = MARSS / "mrs-basis-sets" / f"{basis}_BW_4000_NPts_2048" / "Lac.raw"
        if not template.exists() or not basis.exists():
            pytest.skip("MARSS's templates and published basis sets are not placed")
        sequence = read_marss(template)
        engine = Engine(sequence.b0_t, isochromats=sequence.resolution[0])
        lines = engine.lines(sequence, *SpinSystem.from_database("Lac", source="govindaraju"))
        ours = np.fft.fft(np.conj(fsl_fid(*(np.asarray(v) for v in lines), 2048, 1.0 / 4000.0,
                                          GAMMA * sequence.b0_t, sequence.center_ppm, 1.0)))
        values = np.array(basis.read_text().split("$END", 1)[1].split(), dtype=float)
        theirs = np.fft.fft(values[0::2] + 1j * values[1::2])
        scale = np.vdot(ours, theirs) / np.vdot(ours, ours)
        assert np.abs(theirs - scale * ours).max() < 0.01 * np.abs(theirs).max()
