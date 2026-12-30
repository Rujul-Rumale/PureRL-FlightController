"""Post-run comparison. An experimental pilot cannot qualify a research policy."""
from pathlib import Path
import json
import gzip
import numpy as np
from src.rl.parallel_eval import make_eval_pool,evaluate_parallel
from src.rl.curriculum import CurriculumManager
from scripts import rev8_review as review

def report(root):
    manifest=json.loads((root/'manifest.json').read_text())
    cfg=manifest['config']
    phases=cfg['phases']
    stage=manifest['history'][-1]['stage_id']
    candidate=json.loads((root/f'best_{stage}.json').read_text())['checkpoint']
    review.OUT=Path('reports/rev8/agile')
    review.OUT.mkdir(exist_ok=True)
    review.ROOT=root
    rows=review.progress()
    review.reward_chart(rows)
    results=[]
    cases=[]
    qualified=len(manifest['passed_stages'])==len(phases)
    with make_eval_pool(4) as pool:
        for i,phase in enumerate(phases):
            seeds=list(range(10200+i*6,10206+i*6))
            for label,path in [('baseline',cfg['initial_policy']),('agile',candidate)]:
                metrics,traces=evaluate_parallel(pool,path,cfg,phase['stage_id'],seeds,None,True)
                if label=='agile':
                    qualified &= CurriculumManager(phases,[]).check_gate(phase['stage_id'],phase['gate'],metrics).passed
                    qualified &= all(not ep['violations'] for ep in metrics.episodes)
                with gzip.open(review.OUT/f"{phase['stage_id']}_{label}.json.gz",'wt') as f:
                    json.dump(dict(metrics=metrics.to_dict(),trajectories=traces),f)
                for ep,t in zip(metrics.episodes,traces):
                    nav=[p['nav'] for p in t['points']]
                    results.append(dict(controller=label,stage=phase["stage_id"],wh=nav[-1]["estimated_wh"],
                        max_g=max(x['load_g'] for x in nav),min_margin=min(x['stall_margin_proxy_deg'] for x in nav),
                        **ep))
                cases.append((phase["stage_id"]+" / "+label,metrics.episodes[0],traces[0],
                              rows[-1]['actual_steps'] if label=='agile' else json.loads(Path(path).with_suffix('.training.json').read_text())['actual_steps']))
            review.table("paired",results)
        old=json.loads(Path("configs/training/rev8_altitude.json").read_text())
        for p in old["phases"]:
            m,_=evaluate_parallel(pool,candidate,old,p["stage_id"],old["val_seeds"],None,False)
            qualified &= CurriculumManager(old["phases"],[]).check_gate(p["stage_id"],p["gate"],m).passed
    def score(label):
        group=[r for r in results if r['controller']==label]
        return np.mean([r['route_completed'] for r in group]),np.mean([r['alt_rms_m'] for r in group])
    a,b=score('agile'),score('baseline')
    qualified &= a[0]>=.9 and (a[0]>b[0] or (a[0]==b[0] and a[1]<b[1]))
    (review.OUT/'acceptance.json').write_text(json.dumps(dict(qualified=bool(qualified),agile=a,baseline=b,checkpoint=candidate)))
    review.video("paired_replays",cases)
    review.video("learning",review.learning(rows))
