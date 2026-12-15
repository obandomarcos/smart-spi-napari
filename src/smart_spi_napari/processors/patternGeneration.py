# -*- coding: utf-8 -*-
"""
Created on Fri Sep 15 12:08:26 2023
@author: Valerio Gandolfi
RE-Writing of Matlab code CSpatterns.m
"""

import numpy as np
import matplotlib.pyplot as plt
import PIL
from scipy.linalg import hadamard
from scipy.io import savemat

from .matrix_cache import get_matrix

# h5py is only needed by the save* methods below; importing it lazily keeps the
# GUI (and the simulated acquisition) usable without it installed.

## GO TO END FOR PARAMETERS

def sequency_order(matrix, side):
    """
    Row indices of a pattern matrix, lowest 2-D sequency first.

    The sequency of a pattern is its number of sign changes along x plus
    along y (for a Sylvester Hadamard set, whose patterns are separable Walsh
    functions, these are the 1-D sequencies of its two factors). Ties are
    broken by the larger of the two, then by the original index, so the
    order grows in rings from the DC pattern. Keeping the first s rows in
    this order samples the low spatial frequencies, where most of an image's
    energy is, which is the usual way to subsample a Hadamard basis.
    """
    patterns = np.sign(np.asarray(matrix, dtype=float)).reshape(-1, side, side)
    seq_x = (patterns[:, 0, 1:] != patterns[:, 0, :-1]).sum(axis=1)
    seq_y = (patterns[:, 1:, 0] != patterns[:, :-1, 0]).sum(axis=1)
    index = np.arange(patterns.shape[0])
    return np.lexsort((index, np.maximum(seq_x, seq_y), seq_x + seq_y))


class CSpattern:
    """
    This class creates/allocates/save 2D patterns
    """
    
    def __init__(self, pType:str, order:int = 1, seed:int = 122, ext_M = None, fourierPar = [0,0,0], use_cache:bool = True,):
        """
        Initialization of this class
        create measurement matrix M and patterns
        stack       % image stacks
        Tmatrix     % matrix of true patterns (used for backup)
        Mmatrix     % measurement matrix

        Parameters
        ----------
        pType : str
            pattern type: hadamard / scrambledh / bernoulli / fourier(must specify fouPar) / raster_scan / from_matrix(must specify ext_M).
        order : int
            order of the pattern (pixels x pixels) (default 1).
        seed : int
            seed for random generation (default 122).
        ext_M : matrix
            matrix with patterns as rows (default None).
        fourierPar : array [nSin nPhase L]
            parameters to generate sinusoidal patterns (nSin->frequencies, nPhase->phases, L->sampling).
        use_cache : bool
            Take the measurement matrix from the on-disk cache, building and
            storing it on a miss (see processors/matrix_cache.py). False forces
            a rebuild in memory.
        """
        self.pType = pType
        self.order = order
        self.seed = seed
        self.kind = ''
        np.random.seed(self.seed)
        if pType == 'hadamard':
            self.dim = [order,order]
            self.Mmatrix = get_matrix('hadamard', order, seed, use_cache=use_cache)
            self.Tmatrix = self.Mmatrix;
            self.stack = np.reshape(self.Mmatrix,(order,order,order**2))
            self.cw = 1
        elif pType == 'scrambledh':
            self.dim = [order,order]
            K = order**2
            # Permutations are regenerated here (cheap) so Pr/Pc stay available
            # for saveMmatrix2; the matrix itself comes from the cache.
            np.random.seed(self.seed)
            self.perm_r = np.random.permutation(K)
            self.perm_c = np.random.permutation(K)
            self.Mmatrix = get_matrix('scrambledh', order, seed, use_cache=use_cache)
            self.Tmatrix = self.Mmatrix
            self.stack = np.reshape(self.Tmatrix,(order,order,order**2))
            self.cw = 1
        elif pType == 'bernoulli':
            self.dim = [order,order]
            self.Mmatrix = get_matrix('bernoulli', order, seed, use_cache=use_cache)
            self.Tmatrix = self.Mmatrix;
            self.stack = np.reshape(self.Mmatrix,(order,order,order**2))
            self.cw = 0
        elif pType == 'fourier':
            # fourierPar = [Nsin Nphase L]
            # no Mmatrix and Tmatrix are created
            nSin = fourierPar[0]
            nPhase = fourierPar[1]
            L = fourierPar[2]
            self.dim = [L,L];
            self.order = int(nSin)
            self.cw = 1;
            self.kind = str(nPhase)+'_phase'
            x = np.arange(0,L) 
            y = np.arange(0,L)
            [xx,yy] = np.meshgrid(x,y)
            self.stack = np.zeros((L,L,nSin*nPhase)) 
            # manually create nphase CW patterns
            self.stack[:,:,0:nPhase] = 0.5
            for i in range(nPhase,nSin*nPhase):
                 Tx = L/(np.floor(i/nPhase))
                 phase = 2*np.pi/nPhase*i
                 self.stack[:,:,i] = 0.5 + 0.5*np.sin(2*np.pi/Tx*xx + phase)
        elif pType == 'raster_scan':
            self.dim = [order,order]
            self.Mmatrix = get_matrix('raster_scan', order, seed, use_cache=use_cache)
            self.Tmatrix = self.Mmatrix
            self.stack = np.reshape(self.Mmatrix.T,(order,order,order**2))
            self.cw = 0
        elif pType == 'from_matrix':
            self.order = np.sqrt(ext_M.shape[1]).astype(int)
            self.dim = [self.order,self.order]
            self.Mmatrix = ext_M
            self.Tmatrix = self.Mmatrix;
            self.stack = np.reshape(self.Mmatrix.T,(self.order,self.order,ext_M.shape[0]))
            self.cw = 0
        else:
            raise Exception("Specified Pattern Type (pType) not found!")
            return
        self.Npatt = self.stack.shape[2]

    @property
    def Pr(self):
        """
        Row permutation matrix of a 'scrambledh' set, built on access.

        Stored as a permutation vector instead: the dense form is order**4
        bytes (256 MB at order 128) and is only needed by saveMmatrix2.
        """
        return self._permutation_matrix("perm_r")

    @property
    def Pc(self):
        """Column permutation matrix of a 'scrambledh' set, built on access."""
        return self._permutation_matrix("perm_c")

    def _permutation_matrix(self, attribute):
        permutation = getattr(self, attribute, None)
        if permutation is None:
            raise AttributeError(
                f"{attribute} only exists for 'scrambledh' patterns, "
                f"not '{self.pType}'"
            )
        return np.eye(len(permutation), dtype=np.int8)[permutation, :]

    def restore(self):
        """
        Restore pattern to original matrix
        """
        self.Mmatrix = self.Tmatrix
        self.stack = np.reshape(self.Mmatrix,(self.order,self.order,self.order**2))
        self.dim = [self.order,self.order]
        self.Npatt = self.stack.shape[2]
        self.cw = 1
        self.kind = ''
        
    def resample(self,dim):
        """
        Resample the pattern on a dim = [dim1,dim2]
        """
        fast = self._resample_upscaled(dim)
        if fast is not None:
            self.stack = fast
            self.dim = dim
            return

        rstack = np.zeros((dim[0],dim[1],self.Npatt))
        for i in range(self.Npatt):
            im = PIL.Image.fromarray(self.stack[:,:,i])
            rstack[:,:,i] = np.array(im.resize((dim[0],dim[1]),resample=PIL.Image.Resampling.BOX))
        self.stack = rstack
        self.dim = dim

    def _resample_upscaled(self, dim):
        """
        Whole-stack replacement for the per-pattern PIL loop, or None when the
        loop has to be used after all.

        Enlarging with a BOX filter samples one source pixel per output pixel,
        which is plain nearest-neighbour: the same result as the loop, in one
        vectorised indexing operation instead of Npatt PIL round trips. Only
        valid for upscaling -- shrinking really does average over a box, so
        that case falls back.

        PIL maps an int8 array through mode 'I', which reinterprets the bytes
        (-1 becomes 255); viewing as uint8 reproduces that exactly.
        """
        height, width = self.stack.shape[0], self.stack.shape[1]
        if dim[0] != dim[1] or height != width:
            # The loop feeds resize() as (dim[0], dim[1]) = (width, height) but
            # stores into [dim[0], dim[1]] = (height, width); only the square
            # case is unambiguous, so leave anything else to the original path.
            return None
        if dim[0] < height:
            return None

        source = self.stack
        if source.dtype == np.int8:
            source = source.view(np.uint8)
        elif source.dtype not in (np.uint8, np.float32, np.float64):
            return None

        index = np.minimum(
            ((np.arange(dim[0]) + 0.5) * height / dim[0]).astype(np.intp),
            height - 1,
        )
        resampled = source[np.ix_(index, index)]
        # The loop's output buffer is float64 for float input and, in every
        # pattern case, is immediately narrowed to uint8 by RotateStack.
        if resampled.dtype == np.uint8:
            return np.ascontiguousarray(resampled)
        return np.ascontiguousarray(resampled, dtype=np.float64)
    
    def ConvertToPosNeg(self):
        """
        Convert generated patterns in a stack of pos-neg patterns
        """
        if len(self.kind) > 0:
            print('Patterns already converted to '+self.kind)
            return
        nrow = self.Npatt
        ncol = self.order**2
        Mpos = self.Mmatrix
        Mneg = -self.Mmatrix
        Mpos[self.Mmatrix<0] = 0
        Mneg[self.Mmatrix>0] = 0
        M = np.zeros((2*nrow,ncol))
        M[0::2,:] = Mpos
        M[1::2,:] = Mneg
        self.Mmatrix = M
        self.stack = np.reshape(np.transpose(self.Mmatrix),(self.dim[0],self.dim[1],2*self.Npatt))
        self.Npatt = 2 * self.Npatt
        self.kind = 'posneg'
    
    def ConvertToShifted(self):
        """
        Convert generated patterns in a shifted set (patt + min(patt))/max(patt) 
        """
        if len(self.kind) > 0:
            print('Patterns already converted to '+self.kind)
            return
        self.Mmatrix = self.Mmatrix + np.abs(np.min(self.Mmatrix))
        self.Mmatrix = self.Mmatrix/np.max(self.Mmatrix)
        self.stack = np.reshape(np.transpose(self.Mmatrix),(self.dim[0],self.dim[1],self.Npatt))
        self.kind = 'shifted' 
        
    def padToFitDim(self,dim2):
        """
        Pad pattern with 0 values to fit a dimension dim2 = [dim2x,dim2y]
        """
        if dim2[0]<=self.dim[0] or dim2[1]<=self.dim[1]:
            print('Impossible to pad to fit lower dimension!')
            return
        dd = []
        dd.append(int((dim2[0]-self.dim[0])/2))
        dd.append(int((dim2[1]-self.dim[1])/2))
        rstack = np.pad(self.stack,((dd[0],dd[0]),(dd[1],dd[1]),(0,0)),mode='constant',constant_values=0)
        #check dimensions
        if rstack.shape[0] != dim2[0]:
            delta = rstack.shape[0] - dim2[0]
            rstack = np.delete(rstack,range(rstack.shape[0]-delta+1,rstack.shape[0]),axis=0) 
        if rstack.shape[1] != dim2[1]:
            delta = rstack.shape[1] - dim2[1]
            rstack = np.delete(rstack,range(rstack.shape[1]-delta+1,rstack.shape[1]),axis=1)  
        self.dim = dim2
        self.stack = rstack 

    def padToFitDim2(self,dim2 = [1024,768],ulcorner = [256,128]):
        """
        Pad pattern with 0 values to fit a dimension dim2 = [dim2x,dim2y] (default 1024*768)
        ulcorner defines the position in pixels of the upper corner (default 256*128 to center a 512*512 pattern)
        """
        if dim2[0]<=self.dim[0] or dim2[1]<=self.dim[1]:
            print('Impossible to pad to fit lower dimension!')
            return
        rstack = np.zeros((dim2[0],dim2[1],self.Npatt),np.int8)
        for i in range(self.Npatt):
            im = PIL.Image.fromarray(rstack[:,:,i])
            im2 = PIL.Image.fromarray(self.stack[:,:,i])
            im.paste(im2,(ulcorner[1],ulcorner[0]))
            rstack[:,:,i] = np.array(im)
        self.stack = rstack
        
    def padToFitDim3(self,dim2 = [1024,768],ulcorner = [256,128]):
        """
        Pad pattern with 0 values to fit a dimension dim2 = [dim2x,dim2y] (default 1024*768)
        ulcorner defines the position in pixels of the upper corner (default 256*128 to center a 512*512 pattern)
        """
        if dim2[0]<=self.dim[0] or dim2[1]<=self.dim[1]:
            print('Impossible to pad to fit lower dimension!')
            return
        rstack = np.zeros((dim2[0],dim2[1],self.Npatt),np.uint8)
        size = self.stack.shape[0]
        rstack[ulcorner[0]:ulcorner[0]+size,ulcorner[1]:ulcorner[1]+size] = self.stack
        self.stack = rstack
    
    def TransposeStack(self):
        """
        Transpose the stack of patterns (inverted x y axes)
        """
        self.stack = np.transpose(self.stack,(1,0,2))
        temp = self.dim[0]
        self.dim[0] = self.dim[1]
        self.dim[1] = temp
        
    def RotateStack(self,a):
        """
        Rotate each pattern by angle = a (note:it expands the image)
        """
        if a % 360 == 0:
            # Rotating by zero is a no-op, but the loop below still pays for a
            # PIL round trip per pattern -- seconds at higher orders, for the
            # default setting. Its only lasting effect is the uint8 output
            # buffer, so reproduce just that.
            self.stack = self.stack.astype(np.uint8)
            return

        for i in range(self.stack.shape[2]):
            im = PIL.Image.fromarray(self.stack[:,:,i])
            im2 = im.rotate(a, expand=True)
            if i == 0:
                im3 = np.array(im2)
                rstack = np.zeros((im3.shape[0],im3.shape[1],self.stack.shape[2]),np.uint8)
            rstack[:,:,i] = np.array(im2)
        self.stack = rstack            
        
    def FlipStack(self):
        """
        Flip the order of the patterns in the stack
        """
        self.stack = np.flip(self.stack,axis=2)
        self.Mmatrix = np.flip(self.Mmatrix,axis=0)
        #self.Tmatrix = np.flip(self.Tmatrix,axis=0)
        
    def PermuteStack(self):
        """
        Change the first dimension with the last one [X,Y,Frames] --> [Frames,Y,X]
        Call just before save pattern
        """
        self.stack = np.transpose(self.stack,(2,1,0))
        temp = self.dim[0]
        self.dim[0] = self.dim[1]
        self.dim[1] = temp
        
    def DeleteCW(self):
        """
        Remove the pattern giving CW contribution
        """
        if self.cw == 0:
            print('This pattern does not have a CW')
            return
        a = np.sum(self.Mmatrix,axis=1)
        imax = np.argmax(a)
        self.Mmatrix = np.delete(self.Mmatrix,imax,axis=0)
        self.stack = np.delete(self.stack,imax,axis=2)
        self.Npatt = self.Npatt - 1
        self.cw = 0
        
    def TurnOffCW(self):
        """
        Substitute CW pattern with a black one
        """
        if self.cw == 0:
            print('This pattern does not have a CW')
        a = np.sum(self.Mmatrix,axis=1)
        imax = np.argmax(a)
        self.stack[:,:,imax] = np.zeros(self.stack[:,:,0].shape)
        self.cw = 0
        
    def ConvertToCWShifted(self,num):
        """
        Keep only positive patterns with except of the first "num" patterns (only for hadamard, wh, scrambled)
        """
        if self.pType == 'fourier':
            print('This does not work for Fourier patterns')
            return
        if self.cw == 1:
            print('Please Delete the CW!')
            return
        if self.kind != 'posneg':
            print('Please convert to posneg!')
            return
        self.indexCW = np.zeros(self.Npatt)
        self.indexCW[0::2] = 1
        if num == 1:
            self.indexCW[1] = 1
        else:
            d = np.squeeze(np.argwhere(self.indexCW == 0)) 
            b = np.linspace(0,len(d)-1,num,dtype=int)
            self.indexCW[d[b]] = 1
        self.Npatt = int(np.sum(self.indexCW))
        self.Mmatrix = np.delete(self.Mmatrix,np.logical_not(self.indexCW),axis=0)
        self.stack = np.delete(self.stack,np.logical_not(self.indexCW),axis=2)
        self.kind = 'shiftedCW'
        
    def AddZeroPattern(self):
        """
        Adds a pattern of all zeros at the beginning of the measurement matrix M and of the stack of patterns
        """
        d = np.zeros((1,self.Mmatrix.shape[1]))
        self.Mmatrix = np.vstack((d,self.Mmatrix))
        self.Npatt = self.Npatt + 1;
        self.stack = np.reshape(np.transpose(self.Mmatrix),[self.dim[0],self.dim[1],self.Npatt])
    
    def ShowPatterns(self,space:int=1):
        """
        Shows patterns as mosaic. Space defines the separation between patterns
        (It works only before padding)
        """
        Nx = self.stack.shape[0]
        Ny = self.stack.shape[1]
        stride = Nx + space
        qDim = int(np.ceil(np.sqrt(self.Npatt)))
        sqDim = stride*qDim
        A = np.mean(self.stack)*np.ones((sqDim,sqDim))
        for ip in range(self.Npatt):
            d = np.zeros((stride,stride))
            d[space:stride+1,:Ny] = self.stack[:,:,ip]
            idxd = np.zeros((qDim,qDim))
            idxd.flat[ip] = 1
            A = A + np.kron(idxd,d)
        plt.figure()
        plt.gca().set_aspect('equal')
        plt.gca().invert_yaxis()
        plt.pcolormesh(A)
        plt.show()
        
    def ShowMmatrix(self):
        """
        Shows the measurement matrix
        """
        plt.figure()
        plt.gca().set_aspect('equal')
        plt.gca().invert_yaxis()
        plt.pcolormesh(self.Mmatrix)
        plt.show()
    
    def SaveStack(self,bitdepth,fmt,suffix='',path='',onlyPatterns=False):
        """
        Saves the stack of patterns to a file.
        bitdepth --> bitdepth of the image (only 1 or 8)
        fmt --> format of the output file (png/tif/mat/hdf)
        suffix --> suffix added to the name of the output file
        path --> path where output is saved (if void save in the current working dir)
        onlyPatterns --> if False also the M matrix is saved in the file
        """
        if np.sum(self.Mmatrix<0) > 0:
            print('Convert to positive before save!')
            return
        if bitdepth == 1:
            s = self.stack.astype(bool)
            dataType = bool
        elif bitdepth == 8:
            rescalefactor = 255/np.max(self.stack)
            s = self.stack*rescalefactor
            s = s.astype(np.uint8) 
            dataType = np.uint8
        if len(suffix) == 0:
            filename = self.pType+'_'+str(self.order)
        else:
            filename = self.pType+'_'+str(self.order)+'_'+suffix
        if fmt == 'png':
            for i in range(self.Npatt):
                im = PIL.Image.fromarray(s[i,:,:])
                im.save(path+'/'+filename+'_'+str(i)+'.png',bitdepth=bitdepth)
        elif fmt == 'tif':
            im = []
            for i in range(self.Npatt):
                im.append(PIL.Image.fromarray(s[i,:,:]))
            im[0].save(path+'/'+filename+'.tif',save_all=True,append_images=im[1:],bitdepth=bitdepth)
        elif fmt == 'mat':
            if onlyPatterns:
                dic = {"pattern":s,"order":self.order,"type":self.type,"kind":self.kind,"bitdepth":self.bitdepth,"seed":self.seed}
            else:
                dic = {"pattern":s, "M":self.Mmatrix,"order":self.order,"type":self.type,"kind":self.kind,"bitdepth":self.bitdepth,"seed":self.seed}
            savemat(path+'/'+filename+'.mat',dic)
        elif fmt == 'hdf':
            import h5py
            f = h5py.File(path+'/'+filename+'.hdf5', 'w')
            dset = f.create_dataset("Sequence", s.shape, dtype=dataType, data=s)
            dset.attrs['type'] = self.pType
            dset.attrs['order'] = self.order
            dset.attrs['kind'] = self.kind
            dset.attrs['seed'] = self.seed
            dset.attrs['cw'] = self.cw
            if not onlyPatterns:
                dsetM = f.create_dataset("Mmatrix", self.Mmatrix.shape, data=self.Mmatrix) # uncomment to save Mmatrix in the same file of pattern stack
                dsetM.attrs['type'] = self.pType
                dsetM.attrs['order'] = self.order
                dsetM.attrs['kind'] = self.kind
                dsetM.attrs['seed'] = self.seed
                dsetM.attrs['cw'] = self.cw
            f.close()
        else:
            print('Invalide file format!')
            
    def saveMmatrix(self,fmt,suffix='',path=''):
        """
        Save the Mmatrix of the generated pattern (needed for image reconstruction)
        fmt --> format of the output file (txt/mat/hdf)
        suffix --> suffix added to the name of the output file
        path --> path where output is saved (if void save in the current working dir)
        """
        if len(suffix) == 0:
            filename = self.pType+'_'+str(self.order)
        else:
            filename = self.pType+'_'+str(self.order)+'_'+suffix
        filename = filename+'_Mmatrix'
        if fmt == 'txt':
            np.savetxt(path+'/'+filename, self.Mmatrix)
        elif fmt == 'mat':
            dic = {"M":self.Mmatrix,"seed":self.seed}
            savemat(path+'/'+filename+'.mat',dic)
        elif fmt == 'hdf':
            import h5py
            f = h5py.File(path+'/'+filename+'.hdf5', 'w')
            dset = f.create_dataset("Mmatrix", self.Mmatrix.shape, data=self.Mmatrix)
            dset.attrs['type'] = self.pType
            dset.attrs['order'] = self.order
            dset.attrs['kind'] = self.kind
            dset.attrs['seed'] = self.seed
            dset.attrs['cw'] = self.cw
            f.close()
        else:
            print('Invalide file format!')
        
    def saveMmatrix2(self,fmt,suffix='',path=''):
        """
        Save Mmatrix for usage in MATLAB apps for CS-FLIM analysis
        fmt --> format of the output file (txt/mat/hdf)
        suffix --> suffix added to the name of the output file
        path --> path where output is saved (if void save in the current working dir)
        """
        if len(suffix) == 0:
            filename = self.pType+'_'+str(self.order)
        else:
            filename = self.pType+'_'+str(self.order)+'_'+suffix
        filename = filename+'_Mmatrix2'
        if fmt == 'npz':
            dic = {"type":self.pType,"K":self.order**2,"M":self.Mmatrix,"Pc":self.Pc,"Pr":self.Pr,"seed":self.seed}
            np.savez(path+filename+'.npz',dic)
        elif fmt == 'mat':
            dic = {"type":self.pType,"K":self.order**2,"M":self.Mmatrix,"Nsub":self.order**2,"Pc":self.Pc,"Pr":self.Pr,"posneg":1,"seed":self.seed}
            savemat(path+filename+'.mat',dic)
        elif fmt == 'hdf':
            import h5py
            f = h5py.File(path+filename+'.hdf5', 'w')
            dset = f.create_dataset("Mmatrix", self.Mmatrix.shape, data=self.Mmatrix)
            dset.attrs['type'] = self.pType
            dset.attrs['order'] = self.order
            dset.attrs['kind'] = self.kind
            dset.attrs['seed'] = self.seed
            dset.attrs['cw'] = self.cw
            f.create_dataset("Pc", self.Pc.shape, data=self.Pc)
            f.create_dataset("Pr", self.Pr.shape, data=self.Pr)
            f.close()
        else:
            print('Invalide file format!')
            
    def completeBank(self,framesXbank=32):
        """
        Complete the stack of patterns with black patterns to fill the last bank of B&H TCSPC
        must be called before PermuteStack
        stack = [X,Y,numFrames]
        """
        if self.Npatt % framesXbank == 0:
            print('no need to add banks')
        else:
            necessaryBanks = np.ceil(self.Npatt/framesXbank)
            print('necessary banks: '+str(necessaryBanks))
            newDim = int(necessaryBanks*framesXbank)
            self.stack = np.append(self.stack, np.zeros((self.stack.shape[0],self.stack.shape[1],newDim-self.stack.shape[2]),dtype=int),axis=2)
            self.Npatt = newDim

#%% Cristian patterns

# if __name__ == '__main__':
    
#     patterns = np.load("C:\\Users\\Valerio\\Downloads\\patterns_64to64_512_learned_simple_0.01noise.npy")
#     A = patterns.reshape((512,64*64))
#     p = CSpattern('from_matrix', ext_M=A)
#     p.resample([512,512])
#     p.TransposeStack()
#     xc = 512
#     yc = 384
#     x = int(xc-p.stack.shape[0]/2) # find ul corner coord. from center xc yc
#     y = int(yc-p.stack.shape[1]/2)
#     p.padToFitDim3([1024,768],[x,y])
#     p.PermuteStack() # set stack in format [NumFrames,Y,X] as required by the dmd
#     p.ShowMmatrix()
#     for i in range(1):
#         plt.figure()
#         plt.gca().set_aspect('equal')
#         plt.pcolormesh(p.stack[i,:,:])
#         plt.show()
#     #p.SaveStack(8,'hdf',suffix='cristianPatterns_512',path='C:/Users/Valerio/Desktop/fluo/hdfPatterns',onlyPatterns=True)
#     #p.saveMmatrix('hdf',suffix='cristianPatterns_512',path='C:/Users/Valerio/Desktop/fluo/hdfPatterns')


    
    
#%% For testing and debugging
            
# if __name__ == '__main__':
    
#     p = CSpattern('scrambledh',32) 
#     #p.saveMmatrix2('mat',path='C:/Users/Valerio/Desktop/fluo/Patterns_Adaptive/')
#     p.DeleteCW()
#     p.ConvertToPosNeg()
#     p.ConvertToCWShifted(1)
#     #p.TransposeStack() # per rendeli uguali al codice matlab nel caso 'hadamard'
#     p.resample([256,256])
#     xc = 640
#     yc = 512
#     x = int(xc-p.stack.shape[0]/2) # find ul corner coord. from center xc yc
#     y = int(yc-p.stack.shape[1]/2)
#     p.padToFitDim3([1024,768],[x,y])
#     #p.completeBank()
#     p.PermuteStack() # set stack in format [NumFrames,Y,X] as required by the dmd
#     p.ShowMmatrix()
#     for i in range(10):
#         plt.gca().set_aspect('equal')
#         plt.pcolormesh(p.stack[i,:,:])
#         plt.colorbar()
#         plt.show()
#     p.SaveStack(1,'tif',suffix='test',path='C:/Users/Valerio/Desktop/fluo/Patterns_Adaptive',onlyPatterns=True)
#     #p.saveMmatrix('hdf',suffix='',path='C:/Users/Valerio/Desktop/fluo/Patterns_Adaptive')

            

#%% Example: workflow for pattern generation (MACRO)
            
if __name__ == '__main__':
    p = CSpattern('scrambledh',32) 
    p.ConvertToPosNeg() 
    #p.saveMmatrix2('mat')
    #p.stack[p.stack<0] = 0
    p.resample([350,350])
    p.RotateStack(45)
    xc = 512
    yc = 384
    x = int(xc-p.stack.shape[0]/2) # find ul corner coord. from center xc yc
    y = int(yc-p.stack.shape[1]/2)
    p.padToFitDim3([1024,768],[x,y])
    #p.completeBank()
    p.PermuteStack() # set stack in format [NumFrames,Y,X] as required by the dmd
    #p.ShowMmatrix()    
    for i in range(1,10):
        plt.gca().set_aspect('equal')
        plt.pcolormesh(p.stack[i,:,:])
        plt.colorbar()
        plt.show()
    p.SaveStack(8,'hdf',suffix='',path='C:\\Programmi laboratorio\\DOT\\Patterns',onlyPatterns=True)
    p.saveMmatrix('mat',suffix='',path='C:\\Programmi laboratorio\\DOT\\Patterns')

#%% Example: workflow for pattern generation (CS-FLIM)
            
# if __name__ == '__main__':
#     p = CSpattern('scrambledh',32) 
#     #p.saveMmatrix2('mat')
#     p.DeleteCW()
#     p.ConvertToCWShifted(1)
#     #p.TransposeStack() # per rendeli uguali al codice matlab nel caso 'hadamard'
#     p.resample([512,512])
#     xc = 512
#     yc = 384
#     x = int(xc-p.stack.shape[0]/2) # find ul corner coord. from center xc yc
#     y = int(yc-p.stack.shape[1]/2)
#     p.padToFitDim3([1024,768],[x,y])
#     #p.completeBank()
#     p.PermuteStack() # set stack in format [NumFrames,Y,X] as required by the dmd
#     p.ShowMmatrix()
#     for i in range(p.Npatt):
#         plt.gca().set_aspect('equal')
#         plt.pcolormesh(p.stack[i,:,:])
#         plt.colorbar()
#         plt.show()
#     #p.SaveStack(8,'hdf',suffix='shifted_nocw',path='hdfPatterns',onlyPatterns=True)
#     #p.saveMmatrix('hdf',suffix='shifted_nocw',path='hdfPatterns')
    



