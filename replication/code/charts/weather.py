"""Figure 6. Same-index projection weights and sensitivity to individual economies."""
from journal import RES, plt, INK, MID, MUTED, GREY, PALE, save
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np

INDEX = ['storm','flood','drought','heat','cold']
LABELS = ['Storms','Floods','Droughts','Heatwaves','Cold spells']

def main():
    t=pd.read_csv(RES/'weather_plot.csv').set_index(['index','lag'])
    fig,axs = plt.subplots(1,2,figsize=(7.1,2.90),gridspec_kw=dict(width_ratios=[2.9,2],wspace=.16))
    fig.subplots_adjust(top=.798,bottom=.16,left=.13,right=.985)
    keys=[Line2D([],[],ls='none',marker='D',mec=INK,mfc='white',ms=4.7,label='All 196 economies'),
          Line2D([],[],ls='none',marker='o',mec=INK,mfc=INK,ms=5,label='16 economies with date changes'),
          Line2D([],[],ls='-',lw=2.8,color='0.54',label='Range omitting one of the 16 at a time')]
    fig.legend(handles=keys,ncol=3,bbox_to_anchor=(.5,1.008),loc='upper center',fontsize=9.1,handletextpad=.52,columnspacing=1.05,handlelength=1.22,borderpad=0)
    for k,ax in enumerate(axs):
        ax.set_title(['(a) In the same year','(b) One year later'][k],loc='left',weight='bold',fontsize=10.4,pad=5)
        ax.set_yticks(range(5),LABELS if k==0 else ['']*5)
        ax.tick_params(axis='y',length=0,pad=6,labelsize=9.8)
        ax.tick_params(axis='x',labelsize=9.2)
        ax.set_ylim(4.49,-.47)
        ax.set_xlim((30,107) if k==0 else (-7,35))
        ax.set_xticks(np.arange(30,101,10) if k==0 else np.arange(0,31,5))
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x',lw=.5,color='0.84')
        ax.axvline(100 if k==0 else 0,color='0.34',lw=.9,zorder=1)
        ax.set_xlabel('Percent of assumed response',labelpad=3)
        for row,v in enumerate(INDEX):
            s=t.loc[(v,k)]
            a,b,lo,hi=[100*s[q] for q in ['all','affected','min','max']]
            assert ax.get_xlim()[0]<min(a,b,lo) and max(a,b,hi)<ax.get_xlim()[1]
            ax.plot([lo,hi],[row+.13]*2,color='0.54',lw=2.65,solid_capstyle='butt',zorder=2)
            ax.plot(b,row+.13,'o',mec=INK,mfc=INK,ms=5,zorder=4)
            ax.plot(a,row-.13,'D',mfc='white',mec=INK,ms=4.7,mew=1,zorder=4)
            right=k==0
            ax.text((102.6 if right else -1.7),row-.13,f'{round(a):d}',ha='left' if right else 'right',va='center',color=MID,fontsize=9.3)
            ax.text(b,row-.185,f'{round(b):d}',ha='center',va='center',weight='bold',fontsize=9.45,
                    bbox=dict(boxstyle="square,pad=0.03",fc='white',ec='none'))
    save(fig,'fig_weather')
