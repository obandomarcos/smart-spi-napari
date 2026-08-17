# -*- coding: utf-8 -*-
"""
CLASS to control the VIALUX DMDs (ALP 4.2 and ALP 4.3 supported)
Requires installation of ALP downloadable form:
https://www.vialux.de/en/download.html
"""

from qtpy.QtCore import QThread
import numpy as np
from .ALP4 import *
import PIL
import time
import h5py
import scipy.io
import logging

#%% Class for Start Loop thread

class StartLoopThread(QThread):
    """
    This class manages the repetitions of single pattern when using DMDVialux class.
    """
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
                    # self.core.DMD.Halt()
                    return
                else:
                    #print('Loop: numRep = '+str(self.numRepsPatt)+'; numPattern = '+str(j))
                    self.core.log.info('Loop: numRep = '+str(i)+'; numPattern = '+str(j))
                    self.core.DMD.SeqControl(ALP_LASTFRAME, j, self.seqNumber)
                    self.core.DMD.SeqControl(ALP_FIRSTFRAME, j, self.seqNumber)
                    self.core.DMD.SeqControl(ALP_SEQ_REPEAT, self.numRepsPatt, self.seqNumber)
                    self.core.DMD.Run(self.seqNumber, loop=False)
                    self.core.DMD.Wait()
        #print('Loop Finished')
        self.core.log.info('Loop finished')
        self.core.isLoop = False

#%% DMD functions

class DMDVialux:
    """
    Class to control Vialux DMDs (ALP 4.2, ALP 4.3 supported)
    """
    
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

    # logger
    log = logging.getLogger("DMD")
    
    def __init__(self):
        # ALP lib
        #self.versionALP = '4.2'
        #self.locationALPlib = 'C:/Program Files/ALP-4.2/ALP-4.2 high-speed API'
        self.versionALP = '4.3'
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
        self.exposureTime = 100 # in millisec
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
        
    def initDMD(self,ALPver,ALPlibPath):
        """
        Initialize connection with the DMD.
        """
        self.log.info('Initializing DMD')
        self.versionALP = ALPver
        self.locationALPlib = ALPlibPath
        if self.DMDconnected:
            self.closeDMD()
        try:
            self.DMD = ALP4(version = self.versionALP, libDir = self.locationALPlib)
            self.DMD.Initialize()
            self.DMDconnected = True
            self.setTrigger()
            self.setSynchOut1(1, 1, [1])
        except FileNotFoundError:
            self.errHandler('FileNotFoundError', 'Could not find ALP libraries!')
            self.DMDconnected = False
            raise FileNotFoundError("Could not find ALP libraries!")
            # print('Could not find ALP libraries!')
        except ALPError:
            self.errHandler('ALPError', 'ALP device not found!')
            self.DMDconnected = False
            raise FileNotFoundError("Could not find ALP device!")
            # print('ALP device not found!')
        # change else to finally: for debug
        else:
            self.log.info('DMD Connected')
            self.getDeviceStatus()            
            
    def getDeviceStatus(self):
        """
        Get current setting and status of the DMD and prints on the console.
        [DMDTYPE; DEVICE_NUMBER; AVAIL_MEMORY; SYNCH_POLARITY; TRIGGER_EDGE; PROJ_MODE; PROJ_STATE]
        """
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
            self.log.info(self.dmdType)
        else:
            # if get is OK set dmdtype
            index = int(self.dmdType)
            text = str(self.dictDMD_Description[index])
            self.log.info('DMD Type:'+text[12:]+'('+str(self.dmdSerial)+')')
            self.minDarkTime = int(self.dictDMD_minDark[index])
            # available memory
            self.log.info('Available Memory:'+str(self.availableMemory))
            # projection mode
            if self.getProjMode == ALP_MASTER:
                self.log.info('Projection Mode:MASTER')
            elif self.getProjMode == ALP_SLAVE:
                self.log.info('Projection Mode:SLAVE')
            else:
                self.log.info('Projection Mode:'+str(self.getProjMode))
            # projection status    
            if self.projStatus == 1200:
                self.log.info('Projection Status:PROJ_ACTIVE')
            elif self.projStatus == 1201:
                self.log.info('Projection Status:PROJ_IDLE')
            else:
                self.log.info('Projection Status:'+str(self.projStatus))
            # synch out polarity
            if self.getSynchOutPolarity == ALP_LEVEL_HIGH:
                self.log.info('Sync OUT Polarity:HIGH')
            elif self.getSynchOutPolarity == ALP_LEVEL_LOW:
                self.log.info('Sync OUT Polarity:LOW')
            else:
                self.log.info('Sync OUT Polarity:'+str(self.getSynchOutPolarity))
            # synch in edge
            if self.getSynchInEdge == ALP_EDGE_FALLING:
                self.log.info('Sync IN Edge:FALLING')
            elif self.getSynchInEdge == ALP_EDGE_RISING:
                self.log.info('Sync IN Edge:RISING')
            else:
                self.log.info('Sync IN Edge:'+str(self.getSynchInEdge))
            
    def filterHDFattr(self,at):
        """
        Support function to filter hdf5 file attribute in the case they are empty.
        """
        return None if isinstance(at, h5py._hl.base.Empty) else at
    
    def loadSequence(self,patternsFile,bitDepthLoad=8):
        """
        Load sequence of patterns on the DMD. It is possible to load more than one sequence and select them with an index (zero based).
        ----------
        patternsFile =  np.ndarray [nFrames,768,1024] or str with the path of the files where patterns are saved.
                        (supported file formats: hdf5, png, jpg, jpeg, tif)
        bitDepthLoad =  bitdepth with shich the pattern is loaded in DMD memory.
        ----------
        Returns: -1 in case of errors.
        """
        # The pattern stack must be in the format [Frames,X,Y]
        self.getDeviceStatus()
        self.patternsPath_temp = patternsFile
        if len(self.patternsPath_temp) == 0:
            self.errHandler('Error', 'No patterns file selected. Please select a file.')
            return -1
        if isinstance(patternsFile, np.ndarray):
            self.imgSeqRaw = patternsFile.astype(np.uint8)
            self.order.append(0)
            self.pattType.append('numpy_array')
            self.cw.append(0)
            self.pattKind.append('numpy_array')
            self.bitDepth.append(int(np.floor(np.log(np.max(self.imgSeqRaw[1])) / np.log(2)) + 1))
            self.numFrames.append(int(patternsFile.shape[0]))
            self.numSeqLoaded += 1
            self.seqNumberIndex = self.numSeqLoaded - 1
            self.log.info('Loading SeqIndex: ' + str(self.seqNumberIndex))
            self.patternsPath.append(self.patternsPath_temp)
            pattFileFormat = 'numpy_array'
        else:
            self.log.info('Loading Patterns from File: '+self.patternsPath_temp)
            self.numSeqLoaded += 1
            self.seqNumberIndex = self.numSeqLoaded-1
            self.log.info('Loading SeqIndex: '+str(self.seqNumberIndex))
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
            elif pattFileFormat == '.mat': # NOT TESTED
                # possibility to save order, bitdepth, cw... in numpy file (not used now)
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
                self.imgSeqRaw = np.asarray(PIL.Image.open(patternsPath))
                self.numFrames.append(1)
                self.pattType.append('single')
                self.pattKind.append('image')
                self.order.append(0)
                self.cw.append(1)
                self.bitDepth.append(int(np.floor(np.log(np.max(self.imgSeqRaw))/np.log(2))+1))
                if self.bitDepth[self.seqNumberIndex] == 1:
                    self.imgSeqRaw = 255*self.imgSeqRaw # convert to 8bit scale (python does not support 1bit data)
            elif pattFileFormat == '.tif':
                self.imgSeqRaw = []
                with PIL.Image.open(patternsPath) as im:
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
                self.order.append(0)
                self.cw.append(1)
                self.imgSeqRaw = np.asarray(self.imgSeqRaw)
                self.bitDepth.append(int(np.floor(np.log(np.max(self.imgSeqRaw))/np.log(2))+1))
                if self.bitDepth[self.seqNumberIndex] == 1:
                    self.imgSeqRaw = 255*self.imgSeqRaw # convert to 8bit scale (python does not support 1bit data)
            else:
                self.errHandler('Function: loadImages', 'ERROR: unkonwn pattern stack file format')
                #print('ERROR: unkonwn pattern stack file format')
                return -1
        # if pattFileFormat == 'hdf5' or self.numFrames[self.seqNumberIndex]>1:
        #     if self.imgSeqRaw.shape[1]!=768 or self.imgSeqRaw.shape[2]!=1024:
        #         self.errHandler('PatternStackError','Pattern stack is not in the correct format.\nIt must be [nFrames*768*1024]')
        #         self.imgSeqRaw = []
        # else:
        #     if self.imgSeqRaw.shape[0]!=768 or self.imgSeqRaw.shape[1]!=1024:
        #         self.errHandler('PatternStackError','The image does not have the correct size.\nIt must be width=1024 heigth=768.')
        #         self.imgSeqRaw = []
        if len(self.imgSeqRaw) == 0:
            self.errHandler('Error', 'No patterns stack loaded!')
            return -1
        # Load sequence on DMD
        self.log.info('Loading sequence on DMD')
        self.bitDepthLoad.append(bitDepthLoad)
        self.bitDepthProj.append(self.bitDepthLoad[self.seqNumberIndex])
        if self.availableMemory-self.numFrames[self.seqNumberIndex]*self.bitDepthLoad[self.seqNumberIndex]<0:
            self.errHandler('ERROR', 'Sequence cannot be loaded: no sufficient available memory!')
            return -1
        if self.bitDepthLoad > self.bitDepth:
            self.errHandler('Warning', 'Uploading sequence with bitPlanes(Load) > than original bitdepth.')
        tic = time.time()
        self.imgSeq = np.reshape(self.imgSeqRaw,-1)
        seqNum = self.DMD.SeqAlloc(self.numFrames[self.seqNumberIndex], bitDepth = self.bitDepthLoad[self.seqNumberIndex])
        self.log.info('Sequence number: '+str(seqNum))
        self.seqNumber.append(seqNum)
        self.DMD.SeqPut(imgData = self.imgSeq, SequenceId = self.seqNumber[self.seqNumberIndex])
        toc = time.time()
        self.log.info('Elapsed time: '+str(toc-tic))
        self.lastFrame.append(self.numFrames[self.seqNumberIndex]-1)
        self.firstFrame.append(0)
        self.numReps.append(1)
        self.numRepsPatt.append(1)
        self.log.info('LOADED')  
        
    def setTrigger(self, projMode='MASTER', syncOut='HIGH', triggerInEdge='RISING'):
        """
        Set the projection mode and trigger setting of the DMD.
        ----------
        projMode = "MASTER" / "SLAVE" (SLAVE = wait for ext trigger to change pattern. Note: The syncOut is always active)
        syncOut = "HIGH" / "LOW" (level when projection is running HIGH = 5V, LOW = 0V)
        triggerInEdge = "RISING" / "FALLING" (kind of input trigger edge on which take actions)
        ----------
        Note: if this function is not called the DMD is set by default to: projMode = MASTER; syncOut = HIGH; triggerInEdge = FALLING. 
        """
        self.log.info('Setting Trigger')
        self.syncOut = syncOut
        self.triggerInEdge = triggerInEdge
        self.projMode = projMode
        # Set trigger and projection mode        
        if self.syncOut == 'LOW':
            self.DMD.DevControl(ALP_SYNCH_POLARITY, ALP_LEVEL_LOW)
        else:
            self.DMD.DevControl(ALP_SYNCH_POLARITY, ALP_LEVEL_HIGH) # default 
        if self.triggerInEdge == 'RISING':
            self.DMD.DevControl(ALP_TRIGGER_EDGE, ALP_EDGE_RISING)
        else:
            self.DMD.DevControl(ALP_TRIGGER_EDGE, ALP_EDGE_FALLING) # defalut
        if self.projMode == 'SLAVE':
            self.DMD.ProjControl(ALP_PROJ_MODE, ALP_SLAVE)
        else:
            self.DMD.ProjControl(ALP_PROJ_MODE, ALP_MASTER) #default
        self.log.info('Trigger Set')
        self.getDeviceStatus()
            
    def setInversion(self, inversion):
        """
        Invert the colors of the projected patterns.
        """
        self.DMD.ProjControl(ALP_PROJ_INVERSION, 1 if inversion else 0)

    def setTiming(self, expTime, darkTime=50, triggerOUTdelay=0, triggerINdelay=0, triggerOUTpulsewidth=50):
        """
        Set the timing for the last uploaded or set (setSequence) sequence.
        ---------
        expTime = projection time in ms.
        darkTime = dark time between projection of patterns in us (default 50).
        triggerOUTdelay = delay between start of projection and change of sync out trigger in us (default 0).
        triggerINdelay = delay between received ext trigger and start of pattern projection in us (default 0).
        triggerOUTpulsewidth = width of the sync out pulse in us (default 50).
        --------
        Note: timing should respect the constaints reported in DMD API guide. Function checkTiming called inside this function checks for it.
        """
        # Grab settings from interface
        self.log.info('Setting Timing')
        self.exposureTime = expTime*1e3
        self.darkTime = darkTime
        self.triggerOutDelay = triggerOUTdelay
        self.triggerInDelay = triggerINdelay
        # if self.ui.checkBox_uninterrupted.checkState():
        #     self.triggerOutPulseWidth = int(self.exposureTime/2)
        #     self.ui.spinBox_pulseWidth.setValue(self.triggerOutPulseWidth)
        # else:
        #     self.triggerOutPulseWidth = self.ui.spinBox_pulseWidth.value()
        self.triggerOutPulseWidth = triggerOUTpulsewidth
        # Check timing (according to ALP guide pag.16)
        self.checkTiming()
        # Set timing
        self.DMD.SetTiming(SequenceId=self.seqNumber[self.seqNumberIndex], illuminationTime = int(self.exposureTime), pictureTime = int(self.exposureTime+self.darkTime), synchDelay=int(self.triggerOutDelay), synchPulseWidth=int(self.triggerOutPulseWidth), triggerInDelay=int(self.triggerInDelay))
        self.log.info('Timing Set')
        
    def checkTiming(self):
        """
        Check that constaints on timing setting are fulfilled.
        """
        print(self.DMD.SeqInquire(ALP_MIN_PICTURE_TIME, self.seqNumber[self.seqNumberIndex]))
        if self.exposureTime+self.darkTime < self.DMD.SeqInquire(ALP_MIN_PICTURE_TIME, self.seqNumber[self.seqNumberIndex]):
            self.errHandler("ERROR", "TimeOn + DarkTime < minimum time possible with current settings.")
        if self.triggerOutDelay > self.darkTime-2:
            self.errHandler('WARNING: INCORRECT TIMING', 'Should be: SynchOutDelay<DeadTime-2')
        if self.triggerOutPulseWidth > self.exposureTime+self.darkTime-self.triggerInDelay-1:
            self.errHandler('WARNING: INCORRECT TIMING', 'Should be: SynchOutWidth<(TimeOn+DeadTime)-SynchInDelay-1')

    def setSequence(self, seqNumIndex, firstFrame, lastFrame, numReps=1, bitDepth=8, inversion=False, uninterrupted=False):
        """
        Prepare a sequence for projection.
        ---------
        seqNumIndex = number of loaded sequence to set for projection (zero based).
        firstFrame = first frame of the sequence to project (zero based).
        lastFrame = last frame of the sequence to project (zero based).
        numReps = repetitions of the sequence.
        bitDepth = bitdepth with which the sequence is projected (should be < bitDepthLoad)
        inversion = True / False, invert the colors of the pattern (note: after you change this option the first pattern will be projected with the previous setting. Project a dummy sequence)
        uninterrupted = True / False, to project patterns without dark time (note: it works only when bitdepth = 1)
        ----------
        Returns: -1 in case of errors, 0 otherwise.
        """
        self.log.info('Setting Sequence')
        self.seqNumberIndex = seqNumIndex
        self.firstFrame[self.seqNumberIndex] = firstFrame
        self.lastFrame[self.seqNumberIndex] = lastFrame
        if self.firstFrame[self.seqNumberIndex]>self.lastFrame[self.seqNumberIndex]:
            self.errHandler('ERROR in setSequence', 'Must be: \nFirstFrame <= LastFrame!')
            return -1
        self.numReps[self.seqNumberIndex] = numReps
        self.bitDepthProj[self.seqNumberIndex] = bitDepth
        if self.bitDepthProj[self.seqNumberIndex] > self.bitDepthLoad[self.seqNumberIndex]:
            self.errHandler('Error', 'bitPlanes(Proj) > bitPlanes(Load) for selected sequence!')
            return -1
        # Set sequence
        if inversion:
            self.DMD.ProjControl(ALP_PROJ_INVERSION, 1)
        else:
            self.DMD.ProjControl(ALP_PROJ_INVERSION, 0)
        
        
        self.DMD.SeqControl(ALP_LASTFRAME, self.lastFrame[self.seqNumberIndex], self.seqNumber[self.seqNumberIndex])
        self.DMD.SeqControl(ALP_FIRSTFRAME, self.firstFrame[self.seqNumberIndex], self.seqNumber[self.seqNumberIndex])
        self.DMD.SeqControl(ALP_SEQ_REPEAT, self.numReps[self.seqNumberIndex], self.seqNumber[self.seqNumberIndex])
        self.DMD.SeqControl(ALP_BITNUM, self.bitDepthProj[self.seqNumberIndex], self.seqNumber[self.seqNumberIndex])
        if uninterrupted:
            if self.bitDepthProj[self.seqNumberIndex]!=1:
                self.errHandler('Uninterrupted mode error', 'Uninterrupted mode requires bitdepth = 1')
                return -1
            self.DMD.SeqControl(ALP_BIN_MODE, ALP_BIN_UNINTERRUPTED, self.seqNumber[self.seqNumberIndex])
        else:
            self.DMD.SeqControl(ALP_BIN_MODE, ALP_BIN_NORMAL, self.seqNumber[self.seqNumberIndex])
        self.log.info('Sequence Set')
        return 0
        
    def startSequence(self, projContinuous=False, numLoopSinglePattern=1):
        """
        Start the projection of a sequence previously set with setSequence.
        ---------
        projContinuous = True / False, to project continuously the sequence (as if numReps = Inf).
        numLoopSinglePatterns = repetitions of the single pattern (e.g. numLoopSinglePattern = 2 -> patt0 patt0 patt1 patt1 ...).
        ---------
        Note: the control is given back to the main program. To wait the end of projection call waitDMD function.
        """
        if self.DMD.ProjInquire(ALP_PROJ_STATE) == 1200:
            self.errHandler('PROJECTION ERROR','DMD is already projecting! Wait the projection is finished or stop.')
            return -1
        if self.synchOut1_ON == False:
            self.log.warn('Sync_Out1 might be OFF!')
        self.numRepsPatt[self.seqNumberIndex] = numLoopSinglePattern
        if self.numRepsPatt[self.seqNumberIndex] > 1:
            self.isLoop = True
            self.startLoop()
        else:
            self.projContinuous = projContinuous
            if self.projContinuous:
                self.DMD.Run(self.seqNumber[self.seqNumberIndex], loop=True)
                self.log.info('Projection Started...')
                #time.sleep(self.timeContProj)
                #self.DMD.Halt()
            else:
                self.DMD.Run(self.seqNumber[self.seqNumberIndex], loop=False)
                time_p = int(max(self.exposureTime*1e-3*(self.lastFrame[self.seqNumberIndex]+1-self.firstFrame[self.seqNumberIndex])*self.numReps[self.seqNumberIndex],1))
                self.log.info('Projection Started... time: '+str(time_p))
                #self.DMD.Wait()   
            
    def startLoop(self):
        """
        Function to start the multithread loop to manage repetitions of the single pattern (numLoopSinglePattern > 1).
        """
        self.log.info('Setting up Loop')
        patternRange = np.arange(self.firstFrame[self.seqNumberIndex],self.lastFrame[self.seqNumberIndex]+1)
        self.loopThread = StartLoopThread(self,self.numReps[self.seqNumberIndex],patternRange,self.seqNumber[self.seqNumberIndex],self.numRepsPatt[self.seqNumberIndex])
        self.loopThread.finished.connect(self.closeLoopThread)
        self.loopThread.start()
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
        """
        Function to close the multithread loop used for repetitions of single pattern.
        """
        self.isLoop = False
        self.loopThread.terminate()
        self.log.info('Loop thread terminated')
                
    def releaseSequence(self, seqNumIndex):
        """
        Deallocate memory of the sequence at index seqNumIndex.
        Note: the index of the other sequences will be shifthed. 
        (e.g you have [index=1]seq1 [index=2]seq2 [index=3]seq3 -> release index=2(seq2) -> [index=1]seq1 [index=2]seq3)
        """
        self.seqNumberIndex = seqNumIndex
        if self.numSeqLoaded == 0:
            self.errHandler('Error: FreeSeq', 'No sequence allocated!')
            return
        else:
            self.DMD.FreeSeq(self.seqNumber[self.seqNumberIndex])
            self.log.info('De-allocated Sequence: '+str(self.seqNumber[self.seqNumberIndex]))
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
    
    def waitDMD(self):
        """
        Wait the end of projection. Block the main program execution until the projection is finished.
        """
        self.DMD.Wait()
    
    def closeDMD(self):
        """
        Close the connection with the DMD
        """
        if self.DMDconnected == True:
            self.DMD.Free()
            self.DMDconnected = False
            self.log.info('DMD Released!')
        else:
            self.errHandler('Close DMD', 'No device is allocated!')  
        
    def interruptProjection(self):
        """
        Stop the projection.
        Note: in case numLoopSinglePattern > 1 this is not immediate because the projection is stopped at next iteration of the loop.
        """
        if self.isLoop == True:
            self.stopLoop = True
            #print('Stop loop: ', self.stopLoop)
        else:
            self.DMD.Halt()
            print('Projection Stopped')
            
    def setSynchOut1(self,period,polarity,gate):
        """
        Configure dynamic SYNCH_OUT_1.
        ---------
        period = periodicity of the setup given by gate.
        polarity = 0 (active low) / 1 (active high).
        gate = list with trigger setup. (e.g. [0,1] patt0 NO trigger, patt1 trigger, patt2 NO trigger, patt3 trigger ...).
        ---------
        Note:   to disable trigger period = 1, polarity = 1, gate = [0]
                to enable trigger period = 1, polarity = 1, gate = [1]
        """
        period_bytes = (ct.c_ubyte)(period)
        polarity_bytes = (ct.c_ubyte)(polarity)
        gate_bytes = (ct.c_ubyte*16)(*list(bytearray(gate)))

        struct = tAlpDynSynchOutGate(period_bytes, polarity_bytes, gate_bytes)
        self.DMD.DevControlEx(ALP_DEV_DYN_SYNCH_OUT1_GATE, struct)
        if gate == [1]:
            self.synchOut1_ON = True
        else:
            self.synchOut1_ON = False
        
    def errHandler(self,errType,errMessage):
        """
        Function called to manage errors occurred.
        """
        self.log.error('***'+errType+': '+errMessage)
        raise ValueError(errType+': '+errMessage)
        
if __name__ == '__main__':

    # pattern = np.zeros([5,768,1024])
    # pattern[0, 0:500, 0:500] = 255
    # pattern[1, 500:767, 0:500] = 255
    # pattern[2, 0:500, 500:1000] = 255
    # pattern[3, 0:500, 0:500] = 255
    # pattern[4, 250:700, 512:650] = 255

    dmd1 = DMDVialux()
    dmd1.initDMD('4.3','C:/Program Files/ALP-4.3/ALP-4.3 API')
    # dmd1.loadSequence(pattern) # numpy ndarray pattern
    # dmd1.loadSequence("C:/Programmi laboratorio/CS-FLIM/Patterns/WHCW_DMD2_0_0.PNG") # pattern path lab
    dmd1.loadSequence("C:/Programmi laboratorio/CS-FLIM/Patterns/WHCW_DMD2_0_0.PNG") # pattern path my pc
    dmd1.setTrigger('MASTER','HIGH','RISING')
    dmd1.waitDMD()
    dmd1.setSynchOut1(1, 1, [1]) 
    dmd1.setSequence(0, 0, 1023, bitDepth=1)
    dmd1.setTiming(1)
    dmd1.checkTiming()
    dmd1.startSequence(projContinuous=False, numLoopSinglePattern=1)
    dmd1.DMD.Wait()
    dmd1.interruptProjection()
    time.sleep(5) # some time is needed when numLoopSinglePattern>1 in order to close the thread 
    dmd1.closeDMD()
