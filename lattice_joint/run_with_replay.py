"""Run the unchanged default pipeline and export its accepted validation paths.

python -m lattice_joint.run_with_replay --model castle10
The observer only retains the successful Validator result; no search or validation
decision is changed. Replay generation happens after the timed planner returns.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',default='castle10')
    ap.add_argument('--run-dir',type=Path)
    a=ap.parse_args()
    root=a.run_dir or Path(__file__).parent/'_output'/f'{a.model}_full_{datetime.now():%Y%m%d_%H%M%S_%f}'
    root.mkdir(parents=True,exist_ok=False)
    meta=dict(model=a.model,started_at=datetime.now().astimezone().isoformat(),
              run_dir=str(root.resolve()),cache_mode='new experiment cache',status='running')
    def save():
        (root/'run_meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    save();print(f'RUN_DIR={root.resolve()}',flush=True)
    from curobo_bridge.runtime import prepare
    prepare()
    from joint_search.validate import Validator
    from .merged.sga import MergedSGA
    from .run import main as run_main
    original=Validator.validate
    original_sga=MergedSGA.run
    accepted={}
    def observe(self,node):
        r=original(self,node)
        if r[0]:accepted.update(validator=self,node=node,result=r)
        return r
    Validator.validate=observe
    def observe_sga(self,*args,**kwargs):
        r=original_sga(self,*args,**kwargs)
        diagnostics=dict(states=r.states,n_orders=r.n_orders,stats=r.stats,
            rejected=[dict(installed=list(S),part=p,reason=reason) for (S,p),reason in r.rejected.items()],
            edges=[dict(installed=list(S),part=p,**e) for (S,p),e in r.edges.items()])
        (root/'sga_diagnostics.json').write_text(json.dumps(diagnostics,ensure_ascii=False,indent=2,default=float),encoding='utf-8')
        return r
    MergedSGA.run=observe_sga
    t=perf_counter()
    try:
        code=run_main(['--model',a.model,'--quiet','--cache-dir',str(root/'cache'),
                       '--output-dir',str(root/'out')])
        meta['planner_call_wall_s']=perf_counter()-t
        meta['exit_code']=code
        result=json.loads((root/'out'/f'{a.model}.json').read_text(encoding='utf-8'))
        meta['validated']=bool(result.get('validated') and result['validated']['passed'])
        if code==0:
            from .validated_replay import export
            t=perf_counter()
            paths=export(accepted['validator'],accepted['node'],accepted['result'],result,root)
            meta['replay_export_s']=perf_counter()-t
            meta['replay']=paths
            meta['status']='completed'
        else:meta['status']='planner_failed'
        return code
    except Exception as e:
        meta['status']='error';meta['error']=f'{type(e).__name__}: {e}'
        meta.setdefault('planner_call_wall_s',perf_counter()-t)
        raise
    finally:
        Validator.validate=original
        MergedSGA.run=original_sga
        meta['finished_at']=datetime.now().astimezone().isoformat();save()


if __name__=='__main__':
    raise SystemExit(main())
