"""Regenerate report tables and PGFPlots from archived experiment artifacts."""
import csv
import json
import statistics as st
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent

def read(path): return json.loads((ROOT/path).read_text())
def tex(s): return str(s).replace('_',r'\_').replace('%',r'\%')
def trainpath(env,alg,seed):
 if alg=='neat':
  if env=='cartpole':return f'runs/neat_cartpole_s{seed}'
  if env=='carracing' and seed==0:return 'runs/neat_carracing_v2_s0_pilot'
 return f'runs/{env}/{alg}/s{seed}_train'
def evalpath(env,alg,seed,limit):
 if env=='cartpole':
  return f'runs/neat_cartpole_s{seed}_test' if alg=='neat' else f'runs/cartpole/{alg}/s{seed}_test'
 if env=='carracing':return f'runs/carracing/{alg}/s{seed}_test'+('' if limit==1000 else '_limit2500')
 if alg=='neat':return f'runs/trackmania/neat/s{seed}_val_250k'+('' if seed==2 and limit==1000 else f'_limit{limit}')
 return f'runs/trackmania/{alg}/s{seed}_eval_250k'+('' if limit==1000 else '_limit2500')
rows=[]; accounts=[]
for env in ('cartpole','carracing','trackmania'):
 for alg in ('neat','dqn','ppo'):
  for seed in range(3):
   tp=trainpath(env,alg,seed);training=read(tp+'/summary.json')
   accounts.append(dict(training, environment=env,algorithm=alg,seed=seed,source=tp))
   for limit in ([500] if env=='cartpole' else [1000,2500]):
    ep=evalpath(env,alg,seed,limit);d=read(ep+'/summary.json')
    assert d['episodes']==(5 if env=='trackmania' else 30)
    assert d['seed_start']==20000
    assert d['protocol']['max_episode_steps']==limit
    rows.append(dict(environment=env,algorithm=alg,seed=seed,limit=limit,source=ep,mean_return=d['mean_return'],successes=round(d['success_rate']*d['episodes']),episodes=d['episodes']))
(OUT/'evidence.json').write_text(json.dumps(dict(evaluations=rows,training=accounts),indent=2))
names={'cartpole':'CartPole','carracing':'CarRacing','trackmania':'Trackmania'}
lines=[r'\begin{table}[htbp]\centering\small',r'\caption{Final evaluation returns. Entries are mean $\pm$ sample SD across three training-seed means. Success counts pool repeated attempts; they are not independent training runs.}\label{tab:results}',r'\begin{tabular}{llrrr}\toprule',r'Environment & Algorithm & Limit & Return & Successes \\\midrule']
for env in names:
 for limit in ([500] if env=='cartpole' else [1000,2500]):
  for alg in ('neat','dqn','ppo'):
   rs=[r for r in rows if (r['environment'],r['algorithm'],r['limit'])==(env,alg,limit)]
   vals=[r['mean_return'] for r in rs]
   lines.append(f"{names[env]} & {alg.upper()} & {limit:,} & ${st.mean(vals):.2f} \\pm {st.stdev(vals):.2f}$ & {sum(r['successes'] for r in rs)}/{sum(r['episodes'] for r in rs)} \\\\")
  lines.append(r'\addlinespace')
lines +=[r'\bottomrule\end{tabular}\end{table}']
(OUT/'generated_results.tex').write_text('\n'.join(lines))
lines=[r'\begin{center}\small\begin{tabular}{llrrrr}\toprule',r'Environment & Agent & Seed & Training steps & Validation steps & Minutes \\\midrule']
for r in accounts:
 lines.append(f"{names[r['environment']]} & {r['algorithm'].upper()} & {r['seed']} & {r['training_steps']:,} & {r['validation_steps']:,} & {r['wall_seconds']/60:.1f} \\\\")
lines +=[r'\bottomrule\end{tabular}\end{center}',r'Wall times include training and validation and were recorded on different computers. They are descriptive, not a controlled hardware-efficiency comparison.']
(OUT/'generated_accounting.tex').write_text('\n'.join(lines))
lines=[r'\begin{table}[htbp]\centering\small',r'\caption{Recorded baseline settings. Trackmania DQN uses $10^{-4}$; tuned CarRacing DQN also uses $10^{-4}$. Other listed baseline settings are unchanged by that CarRacing tuning winner.}\label{tab:hp}',r'\begin{tabular}{lrrr}\toprule',r'Parameter & CartPole & CarRacing & Trackmania \\\midrule']
for alg in ('dqn','ppo'):
 hps=[read(f'configs/{alg}_{e}.json') for e in ['cartpole','carracing_v2','trackmania']]
 keys=['hidden','learning_rate','gamma','batch_size','warmup_steps','target_sync_every','epsilon_decay_steps'] if alg=='dqn' else ['hidden','learning_rate','gamma','clip_eps','gae_lambda','entropy_coef','rollout_steps','update_epochs','minibatch_size']
 for key in keys:
  vals=[str(h[key]) for h in hps]
  lines.append(tex(alg.upper()+' '+key)+' & '+' & '.join(vals)+r' \\')
 lines.append(r'\addlinespace')
lines +=[r'\bottomrule\end{tabular}\end{table}']
(OUT/'generated_hyperparameters.tex').write_text('\n'.join(lines))
colors=['blue!70!black','red!70!black','green!50!black']
lines=[r'\begin{figure}[htbp]\centering']
for env,limit in [('cartpole',500),('carracing',1000),('trackmania',1000)]:
 lines+=[r'\begin{minipage}{0.32\linewidth}\centering',r'\begin{tikzpicture}',r'\begin{axis}[width=\linewidth,height=5cm,title={'+names[env]+r'},xtick={1,2,3},xticklabels={NEAT,DQN,PPO},tick label style={font=\scriptsize},title style={font=\small},xmin=0.5,xmax=3.5,ylabel={Return},ylabel style={font=\scriptsize},scaled y ticks=false]']
 for i,alg in enumerate(('neat','dqn','ppo'),1):
  vals=[r['mean_return'] for r in rows if (r['environment'],r['algorithm'],r['limit'])==(env,alg,limit)]
  lines.append(r'\addplot+[only marks,mark=square*,color='+colors[i-1]+r',error bars/.cd,y dir=both,y explicit] coordinates {'+f'({i},{st.mean(vals):.6f}) +- (0,{st.stdev(vals):.6f})'+r'};')
  coords=' '.join(f'({i+(j-1)*0.10},{v:.6f})' for j,v in enumerate(vals))
  lines.append(r'\addplot+[only marks,mark=o,mark size=2pt,color=black] coordinates {'+coords+r'};')
 lines +=[r'\end{axis}\end{tikzpicture}\end{minipage}']
lines +=[r'\caption{Benchmark-limit return. Hollow circles show individual training seeds; squares and error bars show their mean and sample SD. Each panel has its own return scale. CartPole uses 500 steps; racing panels use 1,000.}\label{fig:returns}',r'\end{figure}']
(OUT/'generated_figures.tex').write_text('\n'.join(lines))
lines=[]
for env in names:
 lines +=[r'\begin{figure}[p]\centering']
 for ai,alg in enumerate(('neat','dqn','ppo')):
  lines +=[r'\begin{minipage}{0.32\linewidth}\centering\begin{tikzpicture}',r'\begin{axis}[width=\linewidth,height=5cm,title={'+alg.upper()+r'},xlabel={Training steps (thousands)},ylabel={Validation return},label style={font=\scriptsize},tick label style={font=\scriptsize},title style={font=\small},scaled ticks=false]']
  for seed in range(3):
   path=ROOT/trainpath(env,alg,seed)/('generations.csv' if alg=='neat' else 'rounds.csv')
   with path.open() as f: records=list(csv.DictReader(f))
   coords=' '.join(f"({float(r['training_steps'])/1000:.3f},{float(r['validation_return']):.4f})" for r in records)
   lines.append(r'\addplot+[no marks,thin,color='+colors[seed]+r'] coordinates {'+coords+r'};')
  lines +=[r'\end{axis}\end{tikzpicture}\end{minipage}']
 lines +=[r'\caption{'+names[env]+r' validation curves. Blue, red, and green denote training seeds 0, 1, and 2. Axes may differ between algorithms; these lines show recorded validation passes rather than test performance.}',r'\end{figure}']
(OUT/'generated_curves.tex').write_text('\n'.join(lines))
print(f'Generated tables, figures and evidence for {len(rows)} evaluations and {len(accounts)} training runs.')

