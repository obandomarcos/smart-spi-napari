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
import scipy.ndimage as ndi

import matplotlib.pyplot as plt
import cv2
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
        self.load_patterns = True
        self.dmd1 = DMDVialux()         # DMD
        self.patterns_folder = "."

        self.set_acquisition_process()
        

        self.p = CSpattern('hadamard', self.pattern_size) 
        self.p.ConvertToPosNeg() 
        # self.p.saveMmatrix2('mat')
        #p.stack[p.stack<0] = 0

        self.p.resample([350,350])
        self.p.RotateStack(45)
        xc = 512
        yc = 384
        x = int(xc-self.p.stack.shape[0]/2) # find ul corner coord. from center xc yc
        y = int(yc-self.p.stack.shape[1]/2)
        self.p.padToFitDim3([1024,768],[x,y])
        #p.completeBank()
        self.p.PermuteStack()

    def set_acquisition_process(self):

        if self.load_patterns == True:
            print(self.patterns_folder)
        
    def nidaq_acquire(self, data):
    
        with nidaqmx.Task() as task:
            task.ai_channels.add_ai_voltage_chan("Dev1/ai3", min_val=-1.0, max_val=1.0)
            task.ai_channels.add_ai_voltage_chan("Dev1/ai0", min_val=-1.0, max_val=1.0)
            sr = self.sample_rate
            samples = self.samples
            task.timing.cfg_samp_clk_timing(sr, samps_per_chan=samples)
            data.put(task.read(nidaqmx.constants.READ_ALL_AVAILABLE, timeout=2.0*samples/sr))

    def dmd_project(self, p):

        p.stack = 2*p.stack-1
        # p.stack = -np.ones(p.stack.shape)  

        self.dmd1.initDMD('4.3','C:\Program Files\ALP-4.3\ALP-4.3 API')
        self.dmd1.loadSequence(p.stack) # numpy ndarray pattern
        
        self.dmd1.setTrigger('MASTER','HIGH','RISING')
        self.dmd1.waitDMD()
        # dmd1.setSynchOut1(1, 1, [1]) 
        self.dmd1.setSequence(0, self.starting_pattern, self.number_of_patterns, bitDepth=1)

        
        self.dmd1.setTiming(0.5)
        self.dmd1.checkTiming()
        self.dmd1.startSequence(projContinuous=False, numLoopSinglePattern=1)
        self.dmd1.DMD.Wait()
        self.dmd1.interruptProjection()
        # time.sleep(5) # some time is needed when numLoopSinglePattern>1 in order to close the thread 
        self.dmd1.closeDMD()
    
    def acquire(self):

        que = Queue() 

        t2= threading.Thread(target=self.dmd_project, args=(self.p,))
        t1  = threading.Thread(target=self.nidaq_acquire, args=(que,))

        t1.start()
        t2.start()

        t2.join()
        t1.join()

        self.data = que.get()
        
        return np.array(self.data)
    
    def chopper(self, data, trigger, l):

        trigger[trigger<0.5] = 0 
        trigger[trigger>0.5] = 1

        trigger_flanks = np.diff(trigger)
        trigger_flanks_idx_start = np.where(trigger_flanks==1)

        meas = []

        for i in range(len(trigger_flanks_idx_start[0])-1):

            meas.append(np.array(data[trigger_flanks_idx_start[0][i]+l:trigger_flanks_idx_start[0][i+1]]))
    
        meas = np.array(meas)
        meas = meas.mean(1)
        meas = meas.reshape(int(np.sqrt(meas.shape[0])),int(np.sqrt(meas.shape[0]))) 
        
        return meas
