####################################################################################################
#                                              face.py                                             #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 22/12/26                                                                                #
#                                                                                                  #
# Purpose: The console as an agent operates it: what a scanner hands its operator and nothing of   #
#          the subject, whose truth the session behind it keeps for scoring.                       #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
from mrsandbox.scan import scanner_view


#**************************************************************************************************#
#                                        Class ScannerFace                                         #
#**************************************************************************************************#
#                                                                                                  #
# What a scanner's console hands its operator, and nothing of the subject.                         #
#                                                                                                  #
#**************************************************************************************************#
class ScannerFace:
    """What a scanner's console hands its operator, and nothing of the subject.

    An agent plays the scanner through this face. The Session behind it, which the loop keeps
    for itself, holds the truth for scoring (exam.truth, exam.tracks, the data's simulation
    keys) and the room the loop sets (the scanner, the subject, the seed). The face hands over
    the localizer, places the voxel, edits the card, sets the adjustments (the shim, its box,
    the frequency), reads the card's outlook as the console's own checks do, and acquires: each
    exam's data as the scanner writes it (scan.scanner_view) with its prescan report. Between
    `start` and `stop` every acquisition is a block of one run, which the agent acts in as its
    data arrive: the subject's course goes on across the blocks, and each block plays the card
    and the voxel as they stand then (Session.live). What of
    the card is the simulation's and no scanner's (real pulses or ideal ones, the rendering
    under an MRSI cell) stays as the loop set it when the face was made.

    Args:
        session: The console.session.Session the face plays.
    """

    # the outlook a scanner shows before a scan, what the design and the scanner decide; the
    # subject's draw, its tissue, its lipid layer and its field's linewidth are the truth's
    OUTLOOK = ("scan_time_s", "needs_s", "limits", "encoding", "displaced", "violations",
               "records")
    # what of the card is the simulation's fidelity, the loop's choice
    PINNED = ("real", "mrsi_oversampling")

    #**********#
    #   init   #
    #**********#
    def __init__(self, session):
        self._session = session
        self._pinned = {name: getattr(session.protocol, name) for name in self.PINNED}

    #***************#
    #   localizer   #
    #***************#
    def localizer(self):
        """The localizer: 8 bits on the subject's grid, and the grid's affine to mm."""
        return self._session.picture(), self._session.body().affine

    #***********#
    #   place   #
    #***********#
    def place(self, position_mm, size_mm, turn_deg=(0.0, 0.0, 0.0)):
        """Set the voxel: its centre and edges in mm, its turn about x, y and z in degrees."""
        self._session.position_mm = [float(v) for v in position_mm]
        self._session.size_mm = [float(v) for v in size_mm]
        self._session.turn_deg = [float(v) for v in turn_deg]

    #**********#
    #   card   #
    #**********#
    @property
    def card(self):
        """The protocol card the next acquisition plays (console.session.Protocol)."""
        return self._session.protocol

    @card.setter
    def card(self, card):
        self._session.protocol = card

    #************#
    #   adjust   #
    #************#
    def adjust(self, shim="quadratic", box_mm=None, frequency_mhz=None):
        """Set what the scanner's adjustments take for the next acquisitions: the shim's order
        (none, mean, linear, quadratic), the edge of its box about the voxel in mm (None: the
        voxel itself), and the frequency to play at in MHz (None: the one the prescan finds).
        During a run the next block adjusts again with them, at its voxel."""
        session = self._session
        session.shim, session.shim_mm = shim, None if box_mm is None else float(box_mm)
        session.frequency_mhz = None if frequency_mhz is None else float(frequency_mhz)
        if session.live is not None:
            session.live["adjust"] = True

    #*********#
    #   run   #
    #*********#
    def start(self, length_s):
        """Start a run of at most `length_s` seconds of scanner time: the acquisitions until `stop`
        are its blocks, each at its card's TR."""
        self._session.live = {"length_s": float(length_s)}

    def prepare(self, *cards):
        """Render cards ahead during a run, after its first block, at the voxel and with the
        adjustment as they stand: a later block playing one of them, nothing else changed, then
        costs only its transients. No transient plays and the clock does not move."""
        session = self._session
        kept = session.protocol
        try:
            for card in cards:
                session.protocol = card
                vars(card).update(self._pinned)
                session.acquire(session.plan(queued=False), prepare=True)
        finally:
            session.protocol = kept

    def stop(self):
        """End the run: the clock has counted the transients it played, and the next acquisition
        is a run of its own."""
        self._session.live = None

    #*************#
    #   outlook   #
    #*************#
    def outlook(self):
        """What the card promises before it runs, as the scanner shows it: the scan time, the
        time one repetition needs, the scanner's limits, the encoding, the shifts' displacement,
        the violations (empty when the design plays) and the calibration records."""
        vars(self._session.protocol).update(self._pinned)
        return {key: value for key, value in self._session.outlook().items()
                if key in self.OUTLOOK}

    #*************#
    #   acquire   #
    #*************#
    def acquire(self):
        """Plan the card with the voxel as they stand (its water reference before it when
        the card asks for one) and run it: per exam its name, its data as the scanner writes
        it and its prescan report (the frequency set, the water's linewidth after the shim,
        the suppression's factor), in the order they ran."""
        session = self._session
        vars(session.protocol).update(self._pinned)
        session.plan()
        acquired = []
        for exam in [exam for exam in session.queue if exam.status == "planned"]:
            session.run(exam)
            acquired.append({"name": exam.name, "data": scanner_view(exam.data)[0],
                             "prescan": exam.prescan})
        return acquired

    #***********#
    #   clock   #
    #***********#
    @property
    def clock_s(self):
        """The scanner time this session has spent, in seconds."""
        return self._session.clock_s
