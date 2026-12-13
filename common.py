import os
os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
import pickle, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from multiprocessing import Pool
from nn import *
plt.rcParams.update({'figure.dpi':130,'font.size':9,'axes.grid':True,'grid.alpha':.3,'axes.spines.top':False,'axes.spines.right':False})
os.makedirs('fig',exist_ok=True)
def save(name,obj): pickle.dump(obj,open(name+'.pkl','wb'))
def load_(name): return pickle.load(open(name+'.pkl','rb'))
_D=None
def D():
    global _D
    if _D is None: _D=prepare()
    return _D
