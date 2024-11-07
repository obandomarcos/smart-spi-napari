# -*- coding: utf-8 -*-
"""
Created on Fri Aug  4 11:17:18 2023
@author: Valerio Gandolfi
"""

import sys
import time

import h5py
import scipy.io
import numpy as np

from processors.ALP4 import *
from PIL import Image as pim
from PyQt5 import uic, QtGui
from PyQt5.QtCore import QThread
from PyQt5.QtWidgets import QApplication,QMainWindow,QStyle,QFileDialog,QMessageBox

# only to set the icon
import ctypes as ct
myappid = 'FLUOLAB.DMD.multiSeq.1' # arbitrary string
ct.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)

#%% Class for Start Loop thread

class StartLoopThread(QThread):
    
    def __init__(self, core, numReps, patternRange, seqNumber, numRepsPatt):
        super().__init__()
        self.core = core
        self.numReps = numReps
        self.patternRange = patternRange
        self.seqNumber = seqNumber
        self.numRepsPatt = numRepsPatt
        
    def run(self):
        for i in range(self.numReps):
            for j in self.patternRange:
                # print('stopLoop thread: ', self.core.stopLoop)
                if self.core.stopLoop == True:
                    self.core.stopLoop = False
                    self.core.isLoop = False
                    self.core.DMD.Halt()
                    self.core.DMD.SeqControl(ALP_LASTFRAME, self.core.numFrames[self.core.seqNumberIndex]-1, self.seqNumber)
                    self.core.DMD.SeqControl(ALP_FIRSTFRAME, 0, self.seqNumber)
                    return
                else:
                    #print('Loop: numRep = '+str(self.numRepsPatt)+'; numPattern = '+str(j))
                    self.core.ui.statusBar.showMessage('Loop: numRep = '+str(i)+'; numPattern = '+str(j))
                    self.core.DMD.SeqControl(ALP_LASTFRAME, j, self.seqNumber)
                    self.core.DMD.SeqControl(ALP_FIRSTFRAME, j, self.seqNumber)
                    self.core.DMD.SeqControl(ALP_SEQ_REPEAT, self.numRepsPatt, self.seqNumber)
                    self.core.DMD.Run(self.seqNumber, loop=False)
                    self.core.DMD.Wait()
        #print('Loop Finished')
        self.core.ui.statusBar.showMessage('Loop finished',1000)
        self.core.isLoop = False

#%% DMD functions

class DMDcontrol:
    
        
    # dict with dmd types
    dictDMD_Description = { 1:'ALP_DMDTYPE_XGA', 
                            2:'ALP_DMDTYPE_SXGA_PLUS',
                            3:'ALP_DMDTYPE_1080P_095A',
                            4:'ALP_DMDTYPE_XGA_07A',
                            5:'ALP_DMDTYPE_XGA_055A',
                            6:'ALP_DMDTYPE_XGA_055X',
                            7:'ALP_DMDTYPE_WUXGA_096A',
                            8:'ALP_DMDTYPE_WQXGA_400MHZ_090A',
                            9:'ALP_DMDTYPE_WQXGA_480MHZ_090A',
                            12:'ALP_DMDTYPE_WXGA_S450',
                            255:'ALP_DMDTYPE_DISCONNECT' }
    
    # dict with dmd minimum dark time
    dictDMD_minDark = { 1:44,
                        2:50,
                        3:56,
                        4:44,
                        5:44,
                        6:44,
                        7:61,
                        8:90,
                        9:90,
                        12:93,
                        255:0 }
    
    def __init__(self,ui):
        # connection with UI
        self.ui = ui
        # ALP lib
        #self.versionALP = 0 # '4.2'
        #self.locationALPlib = 'C:/Program Files/ALP-4.2/ALP-4.2 high-speed API'
        self.versionALP = 1 #'4.3'
        self.locationALPlib = 'C:/Program Files/ALP-4.3/ALP-4.3 API'
        self.DMDconnected = False
        # patterns
        self.seqNumberIndex = 0 # index for selecting sequence number
        self.seqNumber = [] # sequence number/id (must be a 4-byte unsigned integer)
        self.numSeqLoaded = 0 # number of loaded sequences
        self.imgSeqRaw = []
        self.imgSeq = []
        self.patternsPath_temp = ''
        self.patternsPath = []
        self.bitDepth = []
        self.bitDepthLoad = []
        self.bitDepthProj = []
        self.order = []
        self.pattType = []
        self.cw = []
        self.pattKind = []
        self.numFrames = []
        # timing
        self.minDarkTime = 44 # in microsec (it depends on DMD TYPE: look at ALP guide)
        self.exposureTime = 100  # in millisec
        self.darkTime = 50 # in microsec
        self.triggerOutPulseWidth = 50
        self.triggerOutDelay = 0
        self.triggerInDelay = 0
        self.timeContProj = 30
        # trigger
        self.syncOut = 'HIGH'
        self.triggerInEdge = 'RISING'
        self.synchOut1_ON = False
        # projection
        self.projMode = 'MASTER'
        # sequence 
        self.firstFrame = []
        self.lastFrame = []
        self.numReps = []
        self.numRepsPatt = []
        self.projContinuous = False
        self.isLoop = False
        self.stopLoop = False
        
    def initDMD(self):
        self.ui.statusBar.showMessage('Initializing DMD')
        self.versionALP = self.ui.comboBox_ALPver.currentText()
        self.locationALPlib = self.ui.lineEdit_ALPpath.text()
        if self.DMDconnected:
            self.closeDMD()
        try:
            self.DMD = ALP4(version = self.versionALP, libDir = self.locationALPlib)
            self.DMD.Initialize()
            self.DMDconnected = True
            self.setTrigger()
        except FileNotFoundError:
            self.errHandler('FileNotFoundError', 'Could not find ALP libraries!')
            self.DMDconnected = False
            # print('Could not find ALP libraries!')
        except ALPError:
            self.errHandler('ALPError', 'ALP device not found!')
            self.DMDconnected = False
            # print('ALP device not found!')
        # change else to finally: for debug
        else:
            self.ui.groupBox_patterns.setEnabled(True)
            self.ui.groupBox_sequence.setEnabled(True)
            self.ui.groupBox_timing.setEnabled(True)
            self.ui.groupBox_trigger.setEnabled(True)
            self.ui.groupBox_bitPlanes.setEnabled(True)
            self.ui.button_freeDMD.setEnabled(True)
            self.ui.checkBox_syncOut1.setEnabled(True)
            self.getDeviceStatus()            
            self.ui.spinBox_deadTime.setMinimum(self.minDarkTime)
            self.ui.statusBar.showMessage('DMD Initialized',1000)
            
    def getDeviceStatus(self):
        try:
            # get
            self.dmdType = self.DMD.DevInquire(ALP_DEV_DMDTYPE)
            self.dmdSerial = self.DMD.DevInquire(ALP_DEVICE_NUMBER)
            self.availableMemory = self.DMD.DevInquire(ALP_AVAIL_MEMORY)
            self.getSynchOutPolarity = self.DMD.DevInquire(ALP_SYNCH_POLARITY)
            self.getSynchInEdge = self.DMD.DevInquire(ALP_TRIGGER_EDGE)
            self.getProjMode = self.DMD.ProjInquire(ALP_PROJ_MODE)
            self.projStatus = self.DMD.ProjInquire(ALP_PROJ_STATE)
        except (ALPError,AttributeError) as err:
            # error
            if type(err) == AttributeError:
                self.errHandler('ERROR', 'Check device connection')
            else:
                self.errHandler(str(type(err)), str(err))
            self.dmdType = 'NO_DEVICE'
            self.ui.lineEdit_dmdType.setText(self.dmdType)
            self.ui.lineEdit_availMem.setText('')
            self.ui.lineEdit_projMode.setText('')
            self.ui.lineEdit_projStatus.setText('')
            self.ui.lineEdit_synchOutPol.setText('')
            self.ui.lineEdit_synchInEdge.setText('')
        else:
            # if get is OK set dmdtype
            index = int(self.dmdType)
            text = str(self.dictDMD_Description[index])
            self.ui.lineEdit_dmdType.setText(text[12:]+'('+str(self.dmdSerial)+')')
            self.minDarkTime = int(self.dictDMD_minDark[index])
            # available memory
            self.ui.lineEdit_availMem.setText(str(self.availableMemory))
            # projection mode
            if self.getProjMode == ALP_MASTER:
                self.ui.lineEdit_projMode.setText('MASTER')
            elif self.getProjMode == ALP_SLAVE:
                self.ui.lineEdit_projMode.setText('SLAVE')
            else:
                self.ui.lineEdit_projMode.setText(str(self.getProjMode))
            # projection status    
            if self.projStatus == 1200:
                self.ui.lineEdit_projStatus.setText('PROJ_ACTIVE')
            elif self.projStatus == 1201:
                self.ui.lineEdit_projStatus.setText('PROJ_IDLE')
            else:
                self.ui.lineEdit_projStatus.setText(str(self.projStatus))
            # synch out polarity
            if self.getSynchOutPolarity == ALP_LEVEL_HIGH:
                self.ui.lineEdit_synchOutPol.setText('HIGH')
            elif self.getSynchOutPolarity == ALP_LEVEL_LOW:
                self.ui.lineEdit_synchOutPol.setText('LOW')
            else:
                self.ui.lineEdit_synchOutPol.setText(str(self.getSynchOutPolarity))
            # synch in edge
            if self.getSynchInEdge == ALP_EDGE_FALLING:
                self.ui.lineEdit_synchInEdge.setText('FALLING')
            elif self.getSynchInEdge == ALP_EDGE_RISING:
                self.ui.lineEdit_synchInEdge.setText('RISING')
            else:
                self.ui.lineEdit_synchInEdge.setText(str(self.getSynchInEdge))
            
    def filterHDFattr(self,at):
        return None if isinstance(at, h5py._hl.base.Empty) else at
    
    def loadSequence(self):
        # The stack must be in the format [Frames,X,Y]
        # Load image from file
        # bitDepth is set as the input pattern stack file (1-12 bitdepth)
        self.getDeviceStatus()
        if len(self.patternsPath_temp) == 0:
            self.errHandler('Error', 'No patterns file selected. \nPlease select a file.')
            return
        self.ui.statusBar.showMessage('Loading Patterns from File')
        self.numSeqLoaded += 1
        self.seqNumberIndex = self.numSeqLoaded-1
        print('Loading SeqIndex: '+str(self.seqNumberIndex))
        self.patternsPath.append(self.patternsPath_temp)
        patternsPath = self.patternsPath_temp
        pattFileFormat = patternsPath[len(patternsPath)-4:]
        pattFileFormat = pattFileFormat.lower()
        if pattFileFormat == 'hdf5':
            f = h5py.File(patternsPath,'r')
            #self.imgSeqRaw = np.transpose(np.array(f['Sequence']),(2,1,0))
            self.imgSeqRaw = np.array(f['Sequence'])
            self.order.append(self.filterHDFattr(f['Sequence'].attrs['order']))
            self.pattType.append(self.filterHDFattr(f['Sequence'].attrs['type']))
            self.cw.append(self.filterHDFattr(f['Sequence'].attrs['cw']))
            self.pattKind.append(self.filterHDFattr(f['Sequence'].attrs['kind']))
            self.bitDepth.append(int(np.floor(np.log(np.max(self.imgSeqRaw))/np.log(2))+1))   
            f.close()
            if len(np.shape(self.imgSeqRaw))==2:
                self.numFrames.append(1)
            else:
                self.numFrames.append(self.imgSeqRaw.shape[0])
            f.close()
        elif pattFileFormat == '.mat': # (not used now)
            # possibility to save order, bitdepth, cw... in mat file
            f = scipy.io.loadmat(patternsPath)
            self.imgSeqRaw = np.array(f['Sequence'])
            if len(np.shape(self.imgSeqRaw))==2:
                self.numFrames.append(1)
            else:
                self.numFrames.append(self.imgSeqRaw.shape[0])
        elif pattFileFormat in ['.npy','.npz']:
            # possibility to save order, bitdepth, cw... in numpy file (not used now)
            self.imgSeqRaw = np.load(patternsPath)["arr_0"]
            self.numFrames.append(self.imgSeqRaw.shape[0])
            self.pattType.append('from_numpy_arr')
            self.pattKind.append('from_numpy_arr')
            self.order.append(int(np.sqrt(self.imgSeqRaw.shape[0])))
            self.cw.append('-')
            self.bitDepth.append(int(np.floor(np.log(np.max(self.imgSeqRaw))/np.log(2))+1))
            if self.bitDepth[self.seqNumberIndex] == 1:
                self.imgSeqRaw = 255*self.imgSeqRaw # convert to 8bit scale (python does not support 1bit data)
        elif pattFileFormat in ['.png','.jpg','jpeg']:
            self.imgSeqRaw = np.asarray(pim.open(patternsPath))
            self.numFrames.append(1)
            self.pattType.append('single')
            self.pattKind.append('image')
            self.order.append('-')
            self.cw.append('-')
            self.bitDepth.append(int(np.floor(np.log(np.max(self.imgSeqRaw))/np.log(2))+1))
            if self.bitDepth[self.seqNumberIndex] == 1:
                self.imgSeqRaw = 255*self.imgSeqRaw # convert to 8bit scale (python does not support 1bit data)
        elif pattFileFormat == '.tif':
            self.imgSeqRaw = []
            with pim.open(patternsPath) as im:
                self.imgSeqRaw.append(np.asarray(im))
                try:
                    while 1:
                        im.seek(im.tell() + 1)
                        self.imgSeqRaw.append(np.asarray(im))
                except EOFError:
                    pass
            self.numFrames.append(len(self.imgSeqRaw))
            self.pattType.append('tiff file')
            if self.numFrames[self.seqNumberIndex] > 1:
                self.pattKind.append('sequence')
            else:
                self.pattKind.append('single im.')
            self.order.append('-')
            self.cw.append('-')
            self.imgSeqRaw = np.asarray(self.imgSeqRaw)
            self.bitDepth.append(int(np.floor(np.log(np.max(self.imgSeqRaw))/np.log(2))+1))
            if self.bitDepth[self.seqNumberIndex] == 1:
                self.imgSeqRaw = 255*self.imgSeqRaw # convert to 8bit scale (python does not support 1bit data)
        else:
            self.errHandler('Function: loadImages', 'ERROR: unkonwn pattern stack file format')
            #print('ERROR: unkonwn pattern stack file format')
            return
        if pattFileFormat == 'hdf5' or self.numFrames[self.seqNumberIndex]>1:
            if self.imgSeqRaw.shape[1]!=768 or self.imgSeqRaw.shape[2]!=1024:
                self.errHandler('PatternStackError','Pattern stack is not in the correct format.\nIt must be [nFrames*768*1024]')
                self.imgSeqRaw = []
        else:
            if self.imgSeqRaw.shape[0]!=768 or self.imgSeqRaw.shape[1]!=1024:
                self.errHandler('PatternStackError','The image does not have the correct size.\nIt must be width=1024 heigth=768.')
                self.imgSeqRaw = []
        if len(self.imgSeqRaw) == 0:
            self.errHandler('Error', 'No patterns stack loaded!')
            return
        # Load sequence on DMD
        self.ui.statusBar.showMessage('Loading sequence on DMD',0)
        self.bitDepthLoad.append(self.ui.spinBox_bitPlanesLoad.value())
        self.bitDepthProj.append(self.bitDepthLoad[self.seqNumberIndex])
        if self.availableMemory-self.numFrames[self.seqNumberIndex]*self.bitDepthLoad[self.seqNumberIndex]<0:
            self.errHandler('ERROR', 'Sequence cannot be loaded: no sufficient available memory!')
            return 
        if self.bitDepthLoad > self.bitDepth:
            self.errHandler('Warning', 'Uploading sequence with bitPlanes(Load) > than original bitdepth. If you press OK the sequence will be loaded anyway.')
        tic = time.time()
        self.imgSeq = np.reshape(self.imgSeqRaw,-1)
        seqNum = self.DMD.SeqAlloc(self.numFrames[self.seqNumberIndex], bitDepth = self.bitDepthLoad[self.seqNumberIndex])
        print('Sequence number: ',seqNum)
        self.seqNumber.append(seqNum)
        self.DMD.SeqPut(imgData = self.imgSeq, SequenceId = self.seqNumber[self.seqNumberIndex])
        toc = time.time()
        print('Elapsed time: ',str(toc-tic))
        self.lastFrame.append(self.numFrames[self.seqNumberIndex]-1)
        self.firstFrame.append(0)
        self.numReps.append(1)
        self.numRepsPatt.append(1)
        # Update interface with new info
        self.ui.lineEdit_order.setText(str(self.order[self.seqNumberIndex]))
        self.ui.lineEdit_cw.setText(str(self.cw[self.seqNumberIndex]))
        self.ui.lineEdit_type.setText(str(self.pattType[self.seqNumberIndex]))
        self.ui.lineEdit_kind.setText(str(self.pattKind[self.seqNumberIndex]))
        self.ui.lineEdit_frames.setText(str(self.numFrames[self.seqNumberIndex]))
        self.ui.lineEdit_imageBitDepth.setText(str(self.bitDepth[self.seqNumberIndex]))
        # self.ui.spinBox_bitPlanesProj.setMaximum(self.bitDepthLoad[self.seqNumberIndex])
        # Update interface (lastFrame)
        self.ui.spinBox_lastFrame.setValue(self.lastFrame[self.seqNumberIndex])
        self.ui.spinBox_lastFrame.setMaximum(self.lastFrame[self.seqNumberIndex])
        self.ui.spinBox_firstFrame.setMaximum(self.lastFrame[self.seqNumberIndex])
        self.ui.spinBox_numRep.setValue(self.numReps[self.seqNumberIndex])
        self.ui.spinBox_numRepPatt.setValue(self.numRepsPatt[self.seqNumberIndex])
        self.ui.spinBox_bitPlanesProj.setValue(self.bitDepthProj[self.seqNumberIndex])
        # Update interface (enable buttons)
        if self.numSeqLoaded > 0:
            self.ui.button_start.setEnabled(True)
            self.ui.button_halt.setEnabled(True)
            self.ui.spinBox_seqNum.setEnabled(True)
        self.ui.spinBox_seqNum.setMaximum(self.seqNumberIndex)
        self.ui.spinBox_seqNum.setValue(self.seqNumberIndex)
        self.ui.statusBar.showMessage('Sequence loaded on DMD',1000)
        print('LOADED')  
        
    def setTrigger(self):
        # Grab settings from interface
        self.ui.statusBar.showMessage('Setting Trigger')
        self.syncOut = self.ui.comboBox_synch.currentText()
        self.triggerInEdge = self.ui.comboBox_trgIn.currentText()
        self.projMode = self.ui.comboBox_proj.currentText()
        # Set trigger and projection mode        
        if self.syncOut == 'LOW':
            self.DMD.DevControl(ALP_SYNCH_POLARITY, ALP_LEVEL_LOW)
            polarity = 0
        else:
            self.DMD.DevControl(ALP_SYNCH_POLARITY, ALP_LEVEL_HIGH) # default 
            polarity = 1
        if self.triggerInEdge == 'RISING':
            self.DMD.DevControl(ALP_TRIGGER_EDGE, ALP_EDGE_RISING)
        else:
            self.DMD.DevControl(ALP_TRIGGER_EDGE, ALP_EDGE_FALLING) # defalut
        if self.projMode == 'SLAVE':
            self.DMD.ProjControl(ALP_PROJ_MODE, ALP_SLAVE)
        else:
            self.DMD.ProjControl(ALP_PROJ_MODE, ALP_MASTER) #default
        if self.ui.checkBox_syncOut1.checkState():
            self.setSynchOut1(1, polarity, [1])
            self.synchOut1_ON = True
        else:
            self.setSynchOut1(1, polarity, [0])
            self.synchOut1_ON = False
        self.getDeviceStatus()
        self.ui.statusBar.showMessage('Trigger Set',1000)
        
    def setSynchOut1(self,period,polarity,gate):
        # configure sync_out_1 (turn on with period=1, polarity=1, gate=[1], turn off with period=1, polarity=1, gate=[0])
        period_bytes = (ct.c_ubyte)(period)
        polarity_bytes = (ct.c_ubyte)(polarity)
        gate_bytes = (ct.c_ubyte*16)(*list(bytearray(gate)))
        struct = tAlpDynSynchOutGate(period_bytes, polarity_bytes, gate_bytes)
        self.DMD.DevControlEx(ALP_DEV_DYN_SYNCH_OUT1_GATE, struct)
            
    def setTiming(self):
        flag = 0
        # Grab settings from interface
        self.ui.statusBar.showMessage('Setting Timing')
        self.exposureTime = self.ui.spinBox_timeOn.value()*1e3
        self.darkTime = self.ui.spinBox_deadTime.value()
        self.triggerOutDelay = self.ui.spinBox_trgOutDelay.value()
        self.triggerInDelay = self.ui.spinBox_trgInDelay.value()
        # if self.ui.checkBox_uninterrupted.checkState():
        #     self.triggerOutPulseWidth = int(self.exposureTime/2)
        #     self.ui.spinBox_pulseWidth.setValue(self.triggerOutPulseWidth)
        # else:
        #     self.triggerOutPulseWidth = self.ui.spinBox_pulseWidth.value()
        self.triggerOutPulseWidth = self.ui.spinBox_pulseWidth.value()
        # Check timing (according to ALP guide pag.16)
        flag = self.checkTiming()
        if flag == 1:
            return 1
        # Set timing
        self.DMD.SetTiming(SequenceId=self.seqNumber[self.seqNumberIndex], illuminationTime = int(self.exposureTime), pictureTime = int(self.exposureTime+self.darkTime), synchDelay=int(self.triggerOutDelay), synchPulseWidth=int(self.triggerOutPulseWidth), triggerInDelay=int(self.triggerInDelay))
        self.ui.statusBar.showMessage('Timing Set',1000)
        
    def checkTiming(self):
        if self.exposureTime+self.darkTime < self.DMD.SeqInquire(ALP_MIN_PICTURE_TIME, self.seqNumber[self.seqNumberIndex]):
            self.errHandler("ERROR", "TimeOn + DarkTime < minimum time possible with current settings.")
            return 1
        if self.triggerOutDelay > self.darkTime-2:
            self.errHandler('WARNING: INCORRECT TIMING', 'Should be: SynchOutDelay<DeadTime-2')
            return 1
        if self.triggerOutPulseWidth > self.exposureTime+self.darkTime-self.triggerInDelay-1:
            self.errHandler('WARNING: INCORRECT TIMING', 'Should be: SynchOutWidth<(TimeOn+DeadTime)-SynchInDelay-1')
            return 1

    def setSequence(self):
        # Grab settings from interface
        self.ui.statusBar.showMessage('Setting Sequence')
        self.seqNumberIndex = self.ui.spinBox_seqNum.value()
        self.firstFrame[self.seqNumberIndex] = self.ui.spinBox_firstFrame.value()
        self.lastFrame[self.seqNumberIndex] = self.ui.spinBox_lastFrame.value()
        if self.firstFrame[self.seqNumberIndex]>self.lastFrame[self.seqNumberIndex]:
            self.errHandler('ERROR in setSequence', 'Must be: \nFirstFrame <= LastFrame!')
            return 1
        self.numReps[self.seqNumberIndex] = self.ui.spinBox_numRep.value()
        self.bitDepthProj[self.seqNumberIndex] = self.ui.spinBox_bitPlanesProj.value()
        if self.bitDepthProj[self.seqNumberIndex] > self.bitDepthLoad[self.seqNumberIndex]:
            self.errHandler('Error', 'bitPlanes(Proj) > bitPlanes(Load) for selected sequence!')
            return 1
        # Set sequence
        if self.ui.checkBox_invert.checkState():
            self.DMD.ProjControl(ALP_PROJ_INVERSION, 1)
        else:
            self.DMD.ProjControl(ALP_PROJ_INVERSION, 0)
        self.DMD.SeqControl(ALP_LASTFRAME, self.lastFrame[self.seqNumberIndex], self.seqNumber[self.seqNumberIndex])
        self.DMD.SeqControl(ALP_FIRSTFRAME, self.firstFrame[self.seqNumberIndex], self.seqNumber[self.seqNumberIndex])
        self.DMD.SeqControl(ALP_SEQ_REPEAT, self.numReps[self.seqNumberIndex], self.seqNumber[self.seqNumberIndex])
        self.DMD.SeqControl(ALP_BITNUM, self.bitDepthProj[self.seqNumberIndex], self.seqNumber[self.seqNumberIndex])
        if self.ui.checkBox_uninterrupted.checkState():
            if self.bitDepthProj[self.seqNumberIndex]!=1:
                self.errHandler('Uninterrupted mode error', 'Uninterrupted mode requires bitdepth = 1')
                return 1
            self.DMD.SeqControl(ALP_BIN_MODE, ALP_BIN_UNINTERRUPTED, self.seqNumber[self.seqNumberIndex])
        else:
            self.DMD.SeqControl(ALP_BIN_MODE, ALP_BIN_NORMAL, self.seqNumber[self.seqNumberIndex])
        self.ui.statusBar.showMessage('Sequence Set',1000)
        return 0
        
    def checkUninterrupted(self):
        if self.ui.spinBox_bitPlanesProj.value() > 1 and self.ui.checkBox_uninterrupted.checkState():
            self.ui.checkBox_uninterrupted.setCheckState(False)
            self.errHandler('UNINTERRUPTED MODE ERROR', 'Uninterrupted mode requires bitPlanes(Proj) = 1')
        
    def startSequence(self):
        flag = 0
        if self.DMD.ProjInquire(ALP_PROJ_STATE) == 1200:
            reply1 = QMessageBox.question(self.ui, "PROJECTION ERROR","DMD is already projecting! \nDo you want to interrupt current projection and make new one?")
            if reply1 == QMessageBox.Yes:
                self.interruptProjection()
            else:
                self.ui.statusBar.showMessage('Projection Started...')
                return               
        self.numRepsPatt[self.seqNumberIndex] = self.ui.spinBox_numRepPatt.value()
        if self.numRepsPatt[self.seqNumberIndex] > 1:
            self.numReps[self.seqNumberIndex] = self.ui.spinBox_numRep.value()
            self.isLoop = True
            self.startLoop()
        else:
            self.projContinuous = self.ui.checkBox_projCont.checkState()
            flag = self.setTrigger()
            if flag == 1:
                return
            if self.synchOut1_ON == False:
                reply2 = QMessageBox.question(self.ui, "Warning", "SyncOut1 is disabled! Do you want to continue anyway?")
                if reply2 == QMessageBox.No:
                    return 
            flag = self.setSequence()
            if flag == 1:
                return
            flag = self.setTiming()
            if flag == 1:
                return
            if self.projContinuous:
                self.DMD.Run(self.seqNumber[self.seqNumberIndex], loop=True)
                self.ui.statusBar.showMessage('Projection Started...')
                #time.sleep(self.timeContProj)
                #self.DMD.Halt()
            else:
                self.DMD.Run(self.seqNumber[self.seqNumberIndex], loop=False)
                time_bar = int(max(self.exposureTime*1e-3*(self.lastFrame[self.seqNumberIndex]+1-self.firstFrame[self.seqNumberIndex])*self.numReps[self.seqNumberIndex],1))
                self.ui.statusBar.showMessage('Projection Started...',time_bar)
                #self.DMD.Wait()   
            
    def startLoop(self):
        self.setTiming()
        self.ui.statusBar.showMessage('Setting up Loop')
        self.firstFrame[self.seqNumberIndex] = self.ui.spinBox_firstFrame.value()
        self.lastFrame[self.seqNumberIndex] = self.ui.spinBox_lastFrame.value()
        if self.firstFrame[self.seqNumberIndex]>self.lastFrame[self.seqNumberIndex]:
            self.errHandler('ERROR in setSequence(loop)', 'Must be: \nFirstFrame <= LastFrame!')
            return
        patternRange = np.arange(self.firstFrame[self.seqNumberIndex],self.lastFrame[self.seqNumberIndex]+1)
        self.bitDepthProj[self.seqNumberIndex] = self.ui.spinBox_bitPlanesProj.value()
        if self.bitDepthProj[self.seqNumberIndex] > self.bitDepthLoad[self.seqNumberIndex]:
            self.errHandler('Error', 'bitPlanes(Proj) > bitPlanes(Load) for selected sequence!')
            return
        self.DMD.SeqControl(ALP_BITNUM, self.bitDepthProj[self.seqNumberIndex], self.seqNumber[self.seqNumberIndex])
        if self.ui.checkBox_invert.checkState():
            self.DMD.ProjControl(ALP_PROJ_INVERSION, 1)
        else:
            self.DMD.ProjControl(ALP_PROJ_INVERSION, 0)
        if self.ui.checkBox_uninterrupted.checkState():
            if self.bitDepthProj[self.seqNumberIndex]!=1:
                self.errHandler('UNINTERRUPTED MODE ERROR', 'Uninterrupted mode requires bitdepth = 1')
                return
            self.DMD.SeqControl(ALP_BIN_MODE, ALP_BIN_UNINTERRUPTED, self.seqNumber[self.seqNumberIndex])
        else:
            self.DMD.SeqControl(ALP_BIN_MODE, ALP_BIN_NORMAL, self.seqNumber[self.seqNumberIndex])
        self.loopThread = StartLoopThread(self,self.numReps[self.seqNumberIndex],patternRange,self.seqNumber[self.seqNumberIndex],self.numRepsPatt[self.seqNumberIndex])
        self.loopThread.finished.connect(self.closeLoopThread)
        self.loopThread.start()
        #print('Finished startLoop function')
        # old frame (working but not stoppable with interrupt button)
        # for i in range(self.numReps[self.seqNumberIndex]):
        #     for j in patternRange:
        #         print('Loop: numRep = '+str(i)+'; numPattern = '+str(j))
        #         self.ui.statusBar.showMessage('Loop: numRep = '+str(i)+'; numPattern = '+str(j))
        #         self.DMD.SeqControl(ALP_LASTFRAME, j, self.seqNumber[self.seqNumberIndex])
        #         self.DMD.SeqControl(ALP_FIRSTFRAME, j, self.seqNumber[self.seqNumberIndex])
        #         self.DMD.SeqControl(ALP_SEQ_REPEAT, self.numRepsPatt[self.seqNumberIndex], self.seqNumber[self.seqNumberIndex])
        #         self.DMD.Run(self.seqNumber[self.seqNumberIndex], loop=False)
        #         self.DMD.Wait()
        
    def closeLoopThread(self):
        self.isLoop = False
        self.loopThread.terminate()
        self.DMD.SeqControl(ALP_LASTFRAME, self.numFrames[self.seqNumberIndex]-1, self.seqNumber[self.seqNumberIndex])
        self.DMD.SeqControl(ALP_FIRSTFRAME, 0, self.seqNumber[self.seqNumberIndex])
        self.ui.statusBar.showMessage('Loop thread terminated',2000)
                
    def releaseSequence(self):
        # Release sequence ONLY on the DMD (loaded image is kept)
        if self.numSeqLoaded == 0:
            self.errHandler('Error: FreeSeq', 'No sequence allocated!')
            return
        else:
            self.DMD.FreeSeq(self.seqNumber[self.seqNumberIndex])
            self.ui.statusBar.showMessage('De-allocated Sequence',2000)
            del self.patternsPath[self.seqNumberIndex] 
            del self.bitDepth[self.seqNumberIndex]
            del self.bitDepthLoad[self.seqNumberIndex]
            del self.bitDepthProj[self.seqNumberIndex]
            del self.order[self.seqNumberIndex]
            del self.pattType[self.seqNumberIndex]
            del self.cw[self.seqNumberIndex]
            del self.pattKind[self.seqNumberIndex]
            del self.numFrames[self.seqNumberIndex]
            del self.firstFrame[self.seqNumberIndex]
            del self.lastFrame[self.seqNumberIndex] 
            del self.numReps[self.seqNumberIndex]
            del self.numRepsPatt[self.seqNumberIndex]
            del self.seqNumber[self.seqNumberIndex]
            self.numSeqLoaded -= 1
            self.seqNumberIndex = max(0,self.numSeqLoaded-1)
            self.ui.spinBox_seqNum.setValue(self.seqNumberIndex)
            self.ui.spinBox_seqNum.setMaximum(self.seqNumberIndex)
        if self.numSeqLoaded == 0:
            self.ui.button_start.setEnabled(False)
            self.ui.button_halt.setEnabled(False)
        self.updateInterface()
            
    def updateInterface(self):
            # Update interface with new info
            if self.numSeqLoaded == 0:
                self.ui.spinBox_seqNum.setEnabled(False)
                self.ui.lineEdit_patternPath.setText('')
                self.ui.lineEdit_imageBitDepth.setText('')
                self.ui.lineEdit_order.setText('')
                self.ui.lineEdit_type.setText('')
                self.ui.lineEdit_cw.setText('')
                self.ui.lineEdit_kind.setText('')
                self.ui.lineEdit_frames.setText('')
            else:
                self.seqNumberIndex = self.ui.spinBox_seqNum.value()
                self.ui.lineEdit_patternPath.setText(self.patternsPath[self.seqNumberIndex])
                self.ui.lineEdit_imageBitDepth.setText(str(self.bitDepth[self.seqNumberIndex]))
                self.ui.lineEdit_order.setText(str(self.order[self.seqNumberIndex]))
                self.ui.lineEdit_type.setText(self.pattType[self.seqNumberIndex])
                self.ui.lineEdit_cw.setText(str(self.cw[self.seqNumberIndex]))
                self.ui.lineEdit_kind.setText(self.pattKind[self.seqNumberIndex])
                self.ui.lineEdit_frames.setText(str(self.numFrames[self.seqNumberIndex]))
                self.ui.spinBox_lastFrame.setMaximum(self.numFrames[self.seqNumberIndex]-1)
                self.ui.spinBox_firstFrame.setMaximum(self.numFrames[self.seqNumberIndex]-1)
                self.ui.spinBox_lastFrame.setValue(self.numFrames[self.seqNumberIndex]-1)
                self.ui.spinBox_firstFrame.setValue(0)
                self.ui.spinBox_numRep.setValue(self.numReps[self.seqNumberIndex])
                self.ui.spinBox_numRepPatt.setValue(self.numRepsPatt[self.seqNumberIndex])
                #self.ui.spinBox_bitPlanes.setMaximum(self.bitDepthLoad[self.seqNumberIndex])
                self.ui.spinBox_bitPlanesProj.setValue(self.bitDepthProj[self.seqNumberIndex])
                self.ui.spinBox_bitPlanesLoad.setValue(self.bitDepthLoad[self.seqNumberIndex])
    
    def closeDMD(self):
        if self.DMDconnected == True:
            self.DMD.Free()
            self.DMDconnected = False
            self.ui.statusBar.showMessage('DMD Released!',2000)
            self.dmdType = 'NO_DEVICE'
            self.ui.lineEdit_dmdType.setText(self.dmdType)
            self.ui.lineEdit_availMem.setText('')
            self.ui.lineEdit_projMode.setText('')
            self.ui.lineEdit_projStatus.setText('')
            self.ui.lineEdit_synchOutPol.setText('')
            self.ui.lineEdit_synchInEdge.setText('')
            self.ui.groupBox_patterns.setEnabled(False)
            self.ui.groupBox_sequence.setEnabled(False)
            self.ui.groupBox_timing.setEnabled(False)
            self.ui.groupBox_trigger.setEnabled(False)
            self.ui.groupBox_bitPlanes.setEnabled(False)
            self.ui.button_start.setEnabled(False)
            self.ui.button_halt.setEnabled(False)
            self.ui.button_freeDMD.setEnabled(False)
        else:
            self.errHandler('Close DMD', 'No device is allocated!')  
        
    def interruptProjection(self):
        if self.isLoop == True:
            self.stopLoop = True
            #print('Stop loop: ', self.stopLoop)
        else:
            self.DMD.Halt()
            self.ui.statusBar.showMessage('Projection Stopped by user',2000)
        
    def openFile(self):
        fname = QFileDialog.getOpenFileName(self.ui, 'Open file', 'C:/Programmi laboratorio/CS-FLIM/Patterns',"Pattern files (*.hdf5 *.mat *.tif *.png *.jpeg *.jpg *.npy *.npz)") # customize according to the positon of patterns
        #fname = QFileDialog.getOpenFileName(self.ui, 'Open file', 'C:/Users/Valerio/Desktop/fluo',"Pattern files (*.hdf5 *.mat *.tif *.png *.jpeg *.jpg)")
        self.patternsPath_temp = fname[0]
        self.ui.lineEdit_patternPath.setText(self.patternsPath_temp)
            
    def openDir(self):
        self.locationALPlib = QFileDialog.getExistingDirectory(self.ui, 'Open directory', 'C:/Program Files')
        self.ui.lineEdit_ALPpath.setText(self.locationALPlib)
        
    def alpVerChanged(self):
        val = self.ui.comboBox_ALPver.currentIndex()
        if val == 0:
            self.locationALPlib = 'C:/Program Files/ALP-4.2/ALP-4.2 high-speed API'
        elif val == 1:
            self.locationALPlib = 'C:/Program Files/ALP-4.3/ALP-4.3 API'
        else:
            self.errHandler('ALPver Error', 'ALP version not supported')
        self.ui.lineEdit_ALPpath.setText(self.locationALPlib)
        
    def errHandler(self,errType,errMessage):
        self.ui.statusBar.clearMessage()
        msg = QMessageBox()
        msg.setIcon(QMessageBox.Critical)
        msg.setText(errType)
        msg.setInformativeText(errMessage)
        msg.setWindowTitle("Error")
        msg.exec_()
        
#%% UI Class
    
class DMDcontrolUI(QMainWindow):
    
    def __init__(self):
        super().__init__()
        uic.loadUi('DMDcontrol_gui.ui',self)
        self.d = DMDcontrol(self)
        self.button_initDMD.clicked.connect(self.d.initDMD)
        self.button_openDir.setIcon(self.style().standardIcon(getattr(QStyle, 'SP_FileDialogNewFolder')))
        self.button_openDir.clicked.connect(self.d.openDir)
        self.button_openPatt.setIcon(self.style().standardIcon(getattr(QStyle, 'SP_FileDialogNewFolder')))
        self.button_openPatt.clicked.connect(self.d.openFile)
        self.button_getStatus.clicked.connect(self.d.getDeviceStatus)
        self.button_loadSeq.clicked.connect(self.d.loadSequence)
        self.button_freeSeq.clicked.connect(self.d.releaseSequence)
        self.button_start.setIcon(self.style().standardIcon(getattr(QStyle, 'SP_MediaPlay')))
        self.button_start.clicked.connect(self.d.startSequence)
        self.button_halt.setIcon(self.style().standardIcon(getattr(QStyle, 'SP_MediaStop')))
        self.button_halt.clicked.connect(self.d.interruptProjection)
        self.button_freeDMD.setIcon(self.style().standardIcon(getattr(QStyle, 'SP_DialogDiscardButton')))
        self.button_freeDMD.clicked.connect(self.d.closeDMD)
        self.button_exit.setIcon(self.style().standardIcon(getattr(QStyle, 'SP_TitleBarCloseButton')))
        self.button_exit.clicked.connect(self.exitFunction)
        self.comboBox_ALPver.currentIndexChanged.connect(self.d.alpVerChanged)
        self.comboBox_ALPver.setCurrentIndex(self.d.versionALP)
        self.lineEdit_ALPpath.setText(self.d.locationALPlib)
        self.exposureTime = self.spinBox_timeOn.setValue(self.d.exposureTime)
        self.darkTime = self.spinBox_deadTime.setValue(self.d.darkTime)
        self.triggerOutPulseWidth = self.spinBox_pulseWidth.setValue(self.d.triggerOutPulseWidth)
        self.triggerOutDelay = self.spinBox_trgOutDelay.setValue(self.d.triggerOutDelay)
        self.triggerInDelay = self.spinBox_trgInDelay.setValue(self.d.triggerInDelay)
        self.spinBox_seqNum.valueChanged.connect(self.d.updateInterface)
        self.checkBox_uninterrupted.toggled.connect(self.d.checkUninterrupted)
        
    def exitFunction(self):
        if self.d.DMDconnected == True:
            self.d.closeDMD()
        self.close()

#%% Program with UI

if __name__ == '__main__':
    app = QApplication(sys.argv)
    app_icon = QtGui.QIcon('dmdicon.ico')
    app.setWindowIcon(app_icon)
    window = DMDcontrolUI()
    window.setWindowIcon(app_icon)
    window.show()
    ret = app.exec_()
    window.exitFunction()
    sys.exit(ret)    

#%% Program without UI (test)

# if __name__ == '__main__':
#     d = DMDcontrol()
#     d.openFile()
#     d.loadImages(d.patternsPath,d.pattFileFormat)
#     if d.imgSeqRaw.any == None:
#         print('No patterns to show!')
#     else:
#         d.loadSequence()
#         d.setSequence()
#         d.setTiming()
#         d.startSequence()
#         #d.DMD.Wait() # già presente in startSequence
#         d.releaseSequence()
#     d.closeDMD()
        

