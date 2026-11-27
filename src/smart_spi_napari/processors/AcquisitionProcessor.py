#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   AcquisitionProcessor.py
@Time    :   2024/11/05 15:31:25
@Author  :   Marcos Obando
@Version :   1.0
@Contact :   marcos.obando@cwi.nl
@License :   None
@Desc    :   None
'''
import os
import threading
import time
from enum import Enum

import numpy as np
from PIL import Image

from ..hardware import make_daq, make_dmd, resolve_simulate
from .patternGeneration import CSpattern
from .reconstruction import reconstruct


class Order_modes(Enum):
    N_4 = 4
    N_8 = 8
    N_16 = 16
    N_32 = 32
    N_64 = 64
    N_128 = 128


class AcquisitionProcessor:

    def __init__(self, simulate=None, phantom=None, noise=0.0):
        """
        Variables for acquisition processor.

        Parameters
        ----------
        simulate : bool or None
            True  -> simulated DMD + DAQ, no drivers needed.
            False -> real Vialux DMD and NI-DAQ.
            None  -> auto: simulate unless this machine can drive the hardware
                     (see smart_spi_napari.hardware.resolve_simulate).
        phantom : str, path, ndarray or None
            Object the simulated DAQ measures: a bundled sample image name
            (see hardware.available_phantoms), a path to an image, an array,
            or None for the default sample image.
        noise : float
            Standard deviation of the noise added to the simulated signal.
        """
        self.simulate = resolve_simulate(simulate)
        self.pattern_size = 16
        self.sample_rate = 20000
        self.samples = 150000
        self.number_of_patterns = 256
        self.starting_pattern = 0
        self.drop_samples = 2
        self.load_patterns = False
        self.dmd1 = make_dmd(self.simulate)          # DMD
        self.daq = make_daq(self.simulate, phantom=phantom, noise=noise)
        self.patterns_folder = "."
        self.trigger_channel = ""
        self.signal_channel = ""
        self.p = CSpattern('hadamard', self.pattern_size)
        self.pattern_time = 1
        self.sequence_type = "hadamard"
        self.pattern_size_dmd = 350
        self.rotation_pattern = 0
        # Where the pattern square sits on the DMD panel. These are driven by
        # the "X/Y center" settings in the Patterns panel, which previously had
        # no effect because build_sequence hard-coded 512/384.
        self.x_center = 512
        self.y_center = 384
        self.index = 0
        self.sequence_time = 1
        self.invert = True
        self.sleep_time = 6
        self.pattern_folder = ""
        # Settling time before the DMD starts projecting. The real device needs
        # about a second to close the projection thread; the simulator does not.
        self.projection_settle = 0.05 if self.simulate else 1.0
        self.alp_version = '4.3'
        self.alp_lib_path = r'C:\Program Files\ALP-4.3\ALP-4.3 API'
        # Reconstruction: see processors/reconstruction.py
        self.reconstruction_method = "backprojection"
        self.ridge_alpha = 1e-2
        self.tv_weight = 0.02
        self.tv_iterations = 60
        self.dpir_noise = 0.02  # DPIR noise std, relative to image range
        self.diffusion_prior = "auto"  # DPS/DDS: auto, mnist (32), pcam (128)
        self.dps_guidance = 10.0  # DPS step on the residual-norm gradient
        self.diffusion_samples = 4  # DPS/DDS posterior samples averaged

    @property
    def dmd_connected(self):
        """True once init_dmd() has succeeded."""
        return getattr(self.dmd1, "DMDconnected", False)

    def use_pattern_matrix(self, matrix):
        """
        Reconstruct with a pattern matrix recorded elsewhere.

        ``matrix`` is ``(n_patterns, side**2)``, one flattened pattern per row
        (see :func:`processors.user_data.load_pattern_matrix`). It replaces
        the current pattern set for reconstruction only; nothing is sent to
        the DMD, and building patterns in the Patterns tab replaces it again.
        """
        matrix = np.asarray(matrix, dtype=float)
        side = int(round(np.sqrt(matrix.shape[1])))
        if matrix.ndim != 2 or side * side != matrix.shape[1]:
            raise ValueError(
                f"Pattern matrix must be (n_patterns, side**2), got {matrix.shape}."
            )
        self.sequence_type = 'from_matrix'
        self.pattern_size = side
        self.number_of_patterns = matrix.shape[0]
        self.p = CSpattern('from_matrix', ext_M=matrix)
        return self.p

    def use_ground_truth(self, source):
        """
        Set the object the simulator images (a path, sample name or array).

        On real hardware there is nothing to set; the ground truth is only a
        reference layer then. Returns True if the simulator now images it.
        """
        if not self.simulate:
            return False
        self.daq.phantom = source
        return True

    def simulated_target(self):
        """
        Ground truth the simulated detector is measuring, at the current
        pattern size. Returns None when running on real hardware.
        """
        if not self.simulate:
            return None
        return self.daq.target(int(self.pattern_size))

    def list_daq_channels(self):
        """Analog-input channels offered by the active DAQ backend."""
        return self.daq.list_channels()

    def init_dmd(self):

        self.dmd1.initDMD(self.alp_version, self.alp_lib_path)

    def close_dmd(self):
        """
        Close DMD
        """

        self.dmd1.closeDMD()

    def release_sequence(self):
        """
        Releases sequence at current index
        """

        self.dmd1.releaseSequence(self.index)

    def nidaq_acquire(self, data=None):
        """
        Acquisition routine and data extraction. Stores ``[2, n_samples]`` on
        ``self.data``: row 0 is the DMD trigger, row 1 the detector signal.
        """

        print("start acquisition", time.time())
        self.data = self.daq.read(
            trigger_channel=self.trigger_channel,
            signal_channel=self.signal_channel,
            sample_rate=self.sample_rate,
            n_patterns=self.number_of_patterns,
            sequence_time=self.sequence_time,
            settle_time=self.sleep_time,
            patterns=self.p,
        )

    def build_sequence(self, load_from_folder=False):

        if not self.dmd_connected:
            raise RuntimeError(
                "DMD is not initialized. Press 'Initialize DMD' before "
                "building or loading a pattern sequence."
            )

        if load_from_folder is True:
            self.sequence_type = 'from_matrix'
            patterns_paths = [os.path.join(self.pattern_folder, f) for f in os.listdir(self.pattern_folder)]
            patterns = np.stack([np.array(Image.open(f)) for f in patterns_paths])
            self.number_of_patterns = patterns.shape[0]
            self.pattern_size = patterns.shape[1]

            patterns = patterns.reshape(patterns.shape[0], np.prod(patterns.shape[1:3]))
            self.p = CSpattern(self.sequence_type, ext_M=patterns)
            # self.p.ConvertToPosNeg()

        if load_from_folder is False:
            self.p = CSpattern(self.sequence_type, int(self.pattern_size))

        # BUTTON
        # self.p.ConvertToPosNeg()

        self.p.resample([self.pattern_size_dmd, self.pattern_size_dmd])
        self.p.RotateStack(self.rotation_pattern)
        xc = self.x_center
        yc = self.y_center
        x = int(xc-self.p.stack.shape[0]/2) # find ul corner coord. from center xc yc
        y = int(yc-self.p.stack.shape[1]/2)
        self.p.padToFitDim3([self.dmd1.DMD.nSizeX,self.dmd1.DMD.nSizeY],[x,y])
        self.p.PermuteStack()
        print(self.p.stack.max(), self.p.stack.min())
        # In place: at order 64 the stack is 3.2 GB, so `2*stack-1` would hold
        # both the old and the new array at once. Same values, half the peak.
        stack = self.p.stack
        np.multiply(stack, 2, out=stack)
        np.subtract(stack, 1, out=stack)

    def load_current_sequence(self):

        self.dmd1.loadSequence(self.p.stack) # numpy ndarray pattern

        self.dmd1.setTrigger('MASTER','HIGH','RISING')
        self.dmd1.waitDMD()
        # dmd1.setSynchOut1(1, 1, [1])

    def inversion(self):

        self.dmd1.setInversion(self.invert)

    def set_sequence(self):

        self.dmd1.setSequence(self.index, self.starting_pattern, self.number_of_patterns-1, bitDepth=1, inversion = self.invert, uninterrupted=True)

    def dmd_project(self, p):
         # some time is needed when numLoopSinglePattern>1 in order to close the thread
        time.sleep(self.projection_settle)
        print("start proj", time.time())
        self.dmd1.startSequence(projContinuous=False, numLoopSinglePattern=1)
        self.dmd1.DMD.Wait()
        # self.dmd1.interruptProjection()

    def acquire(self):

        self.data = []
        errors = []

        def guarded(target, *args):
            def run():
                try:
                    target(*args)
                except BaseException as exc:  # noqa: BLE001 - reported below
                    errors.append(exc)
            return run

        t2 = threading.Thread(target=guarded(self.dmd_project, self.p))
        t1 = threading.Thread(target=guarded(self.nidaq_acquire, self.data))

        t1.start()
        t2.start()

        t2.join()
        t1.join()

        if errors:
            raise errors[0]

        print(np.stack(self.data).shape)

        return np.stack(self.data)

    def chopper(self, data, trigger, l=3):

        trigger = np.asarray(trigger, dtype=float).copy()
        data = np.asarray(data, dtype=float)

        trigger[trigger<0.5] = 0
        trigger[trigger>0.5] = 1

        trigger_flanks = np.diff(trigger)
        trigger_flanks_idx_start = np.where(trigger_flanks==1)
        trigger_flanks_idx_end = np.where(trigger_flanks==-1)

        meas = []

        for trig_start, trig_end in zip(trigger_flanks_idx_start[0], trigger_flanks_idx_end[0]):

            meas.append(np.array(data[trig_start+l:trig_end ]).mean())

        meas = np.stack(meas)

        side = int(np.sqrt(meas.shape[0]))
        if side * side != meas.shape[0]:
            raise ValueError(
                f"Chopper found {meas.shape[0]} trigger pulses, which is not a "
                "square number: the measurement cannot be reshaped into an "
                "image. Check the trigger channel and the projection timing."
            )

        meas = meas.reshape(side, side)

        return meas

    def reconstruct(self, meas, method=None, **params):
        """
        Reconstruct an image from a chopped measurement.

        ``method`` defaults to :attr:`reconstruction_method`; any parameter not
        given falls back to the corresponding attribute, so the GUI can set the
        defaults once and call this with no arguments.
        """
        meas = np.asarray(meas, dtype=float).reshape(-1)
        matrix = np.asarray(self.p.Mmatrix, dtype=float)
        if matrix.shape[0] != meas.shape[0]:
            raise ValueError(
                f"Measurement has {meas.shape[0]} points but the pattern matrix "
                f"has {matrix.shape[0]} rows. Rebuild the pattern set that "
                "acquired the data, or load its pattern matrix (Measure tab, "
                "'Your own data')."
            )

        settings = self.reconstruction_params()
        settings.update(params)
        image = reconstruct(
            matrix,
            meas,
            (self.pattern_size, self.pattern_size),
            method=method or self.reconstruction_method,
            **settings,
        )

        return image + 1e-10

    def reconstruction_params(self):
        """Parameters handed to the reconstruction method."""
        return {
            "alpha": self.ridge_alpha,
            "weight": self.tv_weight,
            "iterations": self.tv_iterations,
            "prior": self.diffusion_prior,
            "noise_level": self.dpir_noise,
            "guidance_scale": self.dps_guidance,
            "n_samples": self.diffusion_samples,
        }
