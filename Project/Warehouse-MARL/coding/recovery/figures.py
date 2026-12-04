"""Create shareable table figures directly from independently audited data."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT.parent/'documentation/recovery_results'


def main():
    rows=json.loads((DEST/'audited_tables.json').read_text())
    images=DEST/'images';images.mkdir(exist_ok=True)
    for warehouse,robots in dict.fromkeys((r['warehouse'],r['robots']) for r in rows):
        selected=[r for r in rows if (r['warehouse'],r['robots'])==(warehouse,robots)]
        cells=[]
        for r in selected:
            sd=f" ± {r['training_seed_sd']:.2f}" if r['training_seed_sd']!='' else ''
            cells.append([r['method'],f"{r['throughput']:.2f}{sd}",f"{r['per_robot']:.2f}",f"{r['zero_delivery_percent']:.1f}%",f"{r['blocked_forward_percent']:.2f}%"])
        fig,ax=plt.subplots(figsize=(13,5.4));ax.axis('off')
        table=ax.table(cellText=cells,colLabels=['Task selector + navigation','Deliveries / 1,000\nteam steps ± SD','Per robot','Zero-delivery\nepisodes','Blocked\nforward attempts'],
                       colWidths=[.35,.23,.13,.15,.14],loc='center',cellLoc='center')
        table.auto_set_font_size(False);table.set_fontsize(11);table.scale(1,2.2)
        for (r,c),cell in table.get_celld().items():
            cell.set_edgecolor('#d7dce4')
            if r==0:
                cell.set_height(cell.get_height()*1.35)
                cell.set_facecolor('#173b65');cell.set_text_props(color='white',weight='bold')
            else:cell.set_facecolor('#f0f4f8' if r%2 else 'white')
            if c==0 and r>0:cell.set_text_props(ha='left')
        fig.suptitle(f'{warehouse.title()} warehouse | {robots} robots',fontsize=18,weight='bold',y=.98)
        fig.text(.04,.055,'Same explicit A* controller for all rows. Global task features at execution. 30 held-out episodes per policy.',fontsize=10)
        fig.text(.04,.018,'Learned rows: 3 policy seeds; SD across policies. Heuristics: no training-seed SD. Only small / 2 robots used for training.',fontsize=10)
        fig.subplots_adjust(left=.03,right=.97,top=.87,bottom=.15)
        fig.savefig(images/f'{warehouse}_{robots}_robots.png',dpi=180,facecolor='white');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,condition in zip(axes,['ppo_sparse','ppo_cost','imitation_ppo']):
        for folder in sorted((ROOT/'runs/recovery_20261123/training'/condition).glob('seed_*')):
            with (folder/'validation.csv').open(newline='') as f:data=list(csv.DictReader(f))
            ax.plot([float(r['episode']) for r in data],[float(r['throughput']) for r in data],marker='.',label=folder.name)
        ax.set_title(condition.replace('_',' '));ax.set_xlabel('PPO training episode');ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set_ylabel('Validation deliveries / 1,000 joint steps')
    fig.suptitle('Validation only: fixed 5 episodes, not final-test performance')
    fig.tight_layout();fig.savefig(images/'validation_curves.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(13,7));ax.set_xlim(0,13);ax.set_ylim(0,7);ax.axis('off')
    def box(x,y,w,h,title,detail,color='#edf3f8'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06',facecolor=color,edgecolor='#39516b',linewidth=1.4))
        ax.text(x+w/2,y+h*.72,title,ha='center',va='center',fontsize=12,weight='bold')
        ax.text(x+w/2,y+h*.35,detail,ha='center',va='center',fontsize=10)
    def arrow(a,b,label='',dashed=False):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=15,linewidth=1.5,color='#39516b',linestyle='--' if dashed else '-'))
        if label:ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.12,label,ha='center',fontsize=9,color='#173b65')
    box(.25,4.65,3.4,1.2,'Shared neural task selector','PPO actor: shelf candidate scores\nGreedy requested-shelf choice')
    box(4.8,4.65,3.6,1.2,'Task dispatcher','Idle-robot assignment\nShelf reservations + job phases')
    box(9.35,4.65,3.35,1.2,'Explicit A* controller','Global map + robot positions\nPickup / deliver / return routes')
    box(2.9,1.9,7.3,1.2,'RWARE warehouse simulator','Physical shelves, robot actions and delivery goals\nReal delivery events and movement instrumentation','#e8f2ea')
    box(.25,.15,3.7,1.05,'Global task features','Shelf/robot distances, map costs\nAvailable during execution','#fff3dc')
    box(9,.15,3.7,1.05,'Training only','PPO critic + optimizer\nOptional imitation teacher','#f3edf7')
    arrow((3.7,5.25),(4.72,5.25),'task')
    arrow((8.45,5.25),(9.28,5.25),'job')
    arrow((11,4.58),(9.6,3.17),'primitive actions')
    arrow((4.1,2.4),(2.05,1.28),'state')
    arrow((1.95,1.28),(1.95,4.55),'task features')
    arrow((10.25,2.65),(12.2,4.58),'map + robot state')
    arrow((10.1,2.1),(10.8,1.28),'transitions / rewards',True)
    ax.plot([12.75,12.92,12.92,1.95],[.7,.7,6.18,6.18],color='#39516b',linestyle='--',linewidth=1.4)
    arrow((1.95,6.18),(1.95,5.92),dashed=True)
    ax.text(6.5,6.3,'Actor parameter updates during training only',ha='center',fontsize=10,color='#39516b')
    ax.text(6.5,6.8,'Planner-assisted learned task allocation',ha='center',fontsize=20,weight='bold')
    ax.text(6.5,3.75,'Reservations and navigation are explicit; primitive actions are not learned.',ha='center',fontsize=11)
    ax.text(6.5,1.45,'Controls replace the neural task selector with random / nearest / roundtrip rules.',ha='center',fontsize=11)
    fig.tight_layout();fig.savefig(images/'system_architecture.png',dpi=180,facecolor='white');fig.savefig(images/'system_architecture.svg');plt.close(fig)
    print(images)


if __name__=='__main__':main()
