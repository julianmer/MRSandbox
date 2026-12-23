<div align="center">
  <img src="https://raw.githubusercontent.com/julianmer/MRSandbox/main/assets/logo/logo.png" alt="MRSandbox Logo" width="130" style="margin-bottom: -30px;"/>
  <h1 style="margin-top: 5px; margin-bottom: 5px;">MRSandbox</h1>
  <p style="margin-top: 0px;"><em>A simulation sandbox for magnetic resonance spectroscopy</em></p>
</div>

---

MRSandbox creates magnetic resonance spectra from first principles. A virtual brain provides the
tissue composition at any voxel position, a virtual scanner provides the field strength and the
hardware limits, and fully flexible pulse sequences probe both through a density matrix engine.
Every quantity is a configurable parameter that can be fixed, sampled from literature ranges, or
read from a quantitative map. The simulations are written with Keras operations and run batched
and differentiable on JAX, PyTorch, and TensorFlow.

```python
from mrsandbox import Brain, Press, Scanner, VirtualScan

brain = Brain.load("icbm152")                      # the MNI average brain, fetched once and cached
scan  = VirtualScan(brain, Scanner.preset("generic_3t"), Press(te1_s=0.011, te2_s=0.019))
data  = scan.voxel(position_mm=(10, -20, 5), size_mm=20).acquire(seed=7)    # NIfTI-MRS
```

> MRSandbox is a toolbox intended to support research in magnetic resonance spectroscopy. It is under active development.

## Install

```
pip install "mrsandbox[jax]"
```

Python 3.11 or newer. The package runs on one Keras backend, and the extras `mrsandbox[jax]`, `mrsandbox[torch]` and `mrsandbox[tensorflow]` add one. Where several are installed, `KERAS_BACKEND` names the one used. Public data is fetched on first use into `~/.cache/mrsandbox`.

## What it does

The examples follow on from the one above after `from mrsandbox import *`. The `my_` paths stand for your own files.

```python
# a scanner as the data know it: the Prisma's noise record, read off raw in vivo scans, comes with it
profile = ScannerProfile.preset("siemens_prisma_3t")
scan = profile.scan(brain, SemiLaser(te_s=0.026, tr_s=2.0))

# or your own scanner, replicated from one of its raw files (coils and transients apart)
mine = ScannerProfile.read("my_scan.nii.gz", scan.voxel((0, -45, 35), 20, compiled=True), "my Prisma")
mine.save("my_prisma.json")

# or a whole folder of scans at once (spectra with their water references, a T1 image, maps, a
# noise scan): the room that comes back says what every file gave, and scans as that scanner
room = replicate("my_session_folder")
scan = room.twin(SemiLaser(te_s=0.026, tr_s=2.0))
```

```python
# J-difference editing emerges from the density matrix; HERMES and HERCULES ship too
gaba = Multiplex(brain, Scanner.preset("generic_3t"), MegaPress.pair(),
                 combinations={"difference": {"on": 1.0, "off": -1.0}})
stack = gaba.acquire((0, -45, 35), 30.0, seed=1)          # NIfTI-MRS on DIM_COIL and DIM_EDIT, one truth
edited = gaba.combine(stack, "difference")
```

The data are NIfTI-MRS with the receiver's centre at 4.65 ppm. The header of every acquisition carries its ground truth: the drawn parameters, the tissue in the voxel, the calibration records in force and where the scan departs from the conditions they were measured under.

## The console

<img src="https://raw.githubusercontent.com/julianmer/MRSandbox/main/assets/console.png" alt="The virtual scanner console: three exam cards planned and run on the QSM challenge head, the last one's spectrum live" width="100%"/>

<sub>The head is the QSM reconstruction challenge 2.0 head (Marques et al. 2021, MRM 86:526). Data were provided (in part) by the Donders Institute for Brain, Cognition and Behaviour.</sub>

```
uvx --from "mrsandbox[console]" mrsandbox-console
```

A virtual scanner console. Choose the scanner, the receive array, and who lies on the table, place the voxel or the MRSI grid, fill the exam cards, and run them: the spectrum builds up over the transients. Design your own sequence from blocks and open any parameter of the simulation as a number, a range, or a map. Export what a scanner exports: the raw transients as NIfTI-MRS and the sequence as Pulseq.

## Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/julianmer/MRSandbox/main/assets/overview_dark.png"/>
  <img src="https://raw.githubusercontent.com/julianmer/MRSandbox/main/assets/overview.png" alt="Overview: values feed the virtual world of scanner, subject and sequences, the virtual scan runs it through the physics, and NIfTI-MRS data come out" width="100%"/>
</picture>

One line per folder; the docstrings hold the rest.

* `params/` holds the parameter system: values that are fixed, drawn, or mapped.
* `database/` stores the literature values with their citations.
* `phantom/` defines the subjects: brains, phantoms, and their signal sources.
* `resources/` fetches public datasets on first use. The wheel ships no data.
* `hardware/` describes scanners, receivers, and receive arrays.
* `sequences/` builds the pulse sequences as event lists.
* `spins/` and `engine/` hold the spin systems and run the density matrix.
* `scan/` composes it all into virtual scans, scanner profiles, and calibrations.
* `io/` reads and writes Pulseq and reads vendor sequence and data files.
* `console/` is the virtual scanner console.
* `backend/` contains the propagator mathematics; `tests/` mirrors the package.
