import os as _os; ROOT=_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # polaron_code/code
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'mathtext.fontset':'cm','font.size':9,
 'axes.labelsize':9,'legend.fontsize':7.5,'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':0.7,
 'lines.linewidth':1.3,'figure.dpi':150,'savefig.bbox':'tight','axes.grid':True,'grid.alpha':0.25,'grid.linewidth':0.5})
C=['#1f4e79','#c0392b','#2e8b57','#8e44ad','#d68910','#5d6d7e']
OUT=ROOT+'/../figs/'
