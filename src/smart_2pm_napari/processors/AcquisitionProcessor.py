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
import os, sys 

file_dir = "/".join(os.path.abspath(__file__).split("/")[:-3])
sys.path.append(file_dir)

import numpy as np
import os
import pathlib
from pathlib import Path
import scipy.ndimage as ndi

import matplotlib.pyplot as plt
import cv2
from processors.ALP4 import *
from enum import Enum
import tqdm
import os, sys
from processors.patternGeneration import CSpattern
import matplotlib.pyplot as plt
from processors.DMD_class import DMDVialux
import nidaqmx
import time
import threading
import numpy as np
from queue import Queue
from PIL import Image
import numpy as np

class Order_modes(Enum):
    N_4 = 4
    N_8 = 8
    N_16 = 16
    N_32 = 32
    N_64 = 64
    N_128 = 128

class AcquisitionProcessor:

    def __init__(self):
        """
        Variables for acquisition processor
        """
        self.pattern_size = 16
        self.sample_rate = 20000
        self.samples = 150000
        self.number_of_patterns = 256
        self.starting_pattern = 0
        self.drop_samples = 2
        self.load_patterns = False
        self.dmd1 = DMDVialux()         # DMD
        self.patterns_folder = "."
        self.trigger_channel = ""
        self.signal_channel = ""
        self.p = CSpattern('hadamard', self.pattern_size) 
        self.pattern_time = 1
        self.sequence_type = "hadamard"
        self.pattern_size_dmd = 350
        self.rotation_pattern = 0
        self.set_acquisition_process()
        self.index = 0
        self.sequence_time = 1
        self.invert = True
        self.sleep_time = 6
        self.pattern_folder = ""
    
    def init_dmd(self):
        self.dmd1.initDMD('4.3','C:\Program Files\ALP-4.3\ALP-4.3 API')
    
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

    def nidaq_acquire(self, data):
        """
        NI-DAQ acquisition routine and data extraction
        """

        with nidaqmx.Task() as task:
            print(self.trigger_channel, self.signal_channel)
            task.ai_channels.add_ai_voltage_chan(self.trigger_channel, min_val=-1.0, max_val=1.0)
            task.ai_channels.add_ai_voltage_chan(self.signal_channel, min_val=-1.0, max_val=1.0)
            
            sr = self.sample_rate
            samples = int(self.number_of_patterns*1e-3*self.sample_rate*self.sequence_time+self.sample_rate*self.sleep_time)
            
            timeout = 4*samples/sr
            
            cont_mode = nidaqmx.constants.AcquisitionType.CONTINUOUS
            
            task.timing.cfg_samp_clk_timing(sr, sample_mode = cont_mode, samps_per_chan=sr)
            print("start nidaq", time.time())
            self.data = []
            # print("Samplesssss", samples)
            for t in range(int(timeout)):
                
                self.data.append(task.read(number_of_samples_per_channel = sr))
        
        self.data = np.concatenate(self.data, axis = 1)

    def build_sequence(self, load_from_folder = False):

        if load_from_folder == True:
            self.sequence_type = 'from_matrix'
            patterns_paths = [os.path.join(self.pattern_folder, f) for f in os.listdir(self.pattern_folder)]
            patterns = np.stack([np.array(Image.open(f)) for f in patterns_paths])
            self.number_of_patterns = 2*patterns.shape[0]
            self.pattern_size = patterns.shape[1]
            
            patterns = patterns.reshape(patterns.shape[0], np.prod(patterns.shape[1:3]))
            self.p = CSpattern(self.sequence_type, ext_M=patterns) 
            self.p.ConvertToPosNeg()

        if load_from_folder == False:
            self.p = CSpattern(self.sequence_type, int(self.pattern_size)) 
        print("Number patterns", self.number_of_patterns)
        # BUTTON
        # self.p.ConvertToPosNeg()

        self.p.resample([self.pattern_size_dmd,self.pattern_size_dmd])
        self.p.RotateStack(self.rotation_pattern)
        xc = 512
        yc = 384
        x = int(xc-self.p.stack.shape[0]/2) # find ul corner coord. from center xc yc
        y = int(yc-self.p.stack.shape[1]/2)
        self.p.padToFitDim3([self.dmd1.DMD.nSizeX,self.dmd1.DMD.nSizeY],[x,y])
        self.p.PermuteStack()
        print(self.p.stack.max(), self.p.stack.min())
        self.p.stack = 2*self.p.stack-1

    def load_current_sequence(self):
        
        
        self.dmd1.loadSequence(self.p.stack) # numpy ndarray pattern
        
        self.dmd1.setTrigger('MASTER','HIGH','RISING')
        self.dmd1.waitDMD()
        # dmd1.setSynchOut1(1, 1, [1]) 
    def inversion(self):
        
        if self.invert:
            self.dmd1.DMD.ProjControl(ALP_PROJ_INVERSION, 1)
        else:
            self.dmd1.DMD.ProjControl(ALP_PROJ_INVERSION, 0)
        
    def set_sequence(self):

        self.dmd1.setSequence(self.index, self.starting_pattern, self.number_of_patterns-1, bitDepth=1, inversion = self.invert, uninterrupted=True)

    def dmd_project(self, p):
         # some time is needed when numLoopSinglePattern>1 in order to close the thread 
        time.sleep(1)
        print("start proj", time.time())
        self.dmd1.startSequence(projContinuous=False, numLoopSinglePattern=1)
        self.dmd1.DMD.Wait()
        # self.dmd1.interruptProjection()

    def acquire(self):

        self.data = []

        t2= threading.Thread(target=self.dmd_project, args=(self.p,))
        t1  = threading.Thread(target=self.nidaq_acquire, args=(self.data,))

        t1.start()
        t2.start()

        t2.join()
        t1.join()
        
        print(np.stack(self.data).shape)

        return np.stack(self.data)
    
    def chopper(self, data, trigger, l=3):
        
        trigger[trigger<0.5] = 0 
        trigger[trigger>0.5] = 1
        
        trigger_flanks = np.diff(trigger)
        trigger_flanks_idx_start = np.where(trigger_flanks==1)
        trigger_flanks_idx_end = np.where(trigger_flanks==-1)
        
        meas = []
        
        for trig_start, trig_end in zip(trigger_flanks_idx_start[0], trigger_flanks_idx_end[0]):

            meas.append(np.array(data[trig_start+l:trig_end ]).mean())
        
        print(trigger_flanks_idx_start, trigger_flanks_idx_end)
        meas = np.stack(meas)
        
        meas = meas.reshape(int(np.sqrt(meas.shape[0])),int(np.sqrt(meas.shape[0]))) 
        
        return meas
    
    def reconstruct(self, meas):
        print(self.p.Mmatrix.shape, meas.shape)
        R_r=np.matmul(self.p.Mmatrix.T, meas)
        Y_r=np.reshape(R_r,(self.pattern_size,self.pattern_size))+1e-10

        return Y_r

