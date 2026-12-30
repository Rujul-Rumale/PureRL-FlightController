"""Materialize a relocatable offline Windows folder from the tested CPU environment."""
from pathlib import Path
import sys,shutil,zipfile,json
from scripts.rev8_agile import baseline
D=Path("REV8_Training_Lab")
R=D/"runtime"

def copy(src,dst):
    src=Path(src)
    if src.is_dir():
        shutil.copytree(src,dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__","*.pyc","*.pdb","*.lib","test","tests" if "site-packages" not in str(src) else "__pycache__"))
    else:
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(src,dst)

def runtime():
    home=Path(sys.base_prefix)
    for name in ['python.exe','python311.dll','python3.dll','LICENSE.txt','vcruntime140.dll','vcruntime140_1.dll','DLLs','Lib']:
        if name=='Lib':
            shutil.copytree(home/name,R/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('site-packages','test','__pycache__','idlelib','tkinter','turtledemo','ensurepip'))
        else:copy(home/name,R/name)
    site=Path(sys.prefix)/'Lib/site-packages'
    excluded={'pip','esp_ppq','onnx','onnxruntime','onnxscript','onnx_ir','onnxsim','trimesh','manifold3d','scipy','docx','pptx','lxml','pytest','_pytest','neural_fixedwing_autopilot','__pycache__','__editable__','cryptography','imageio_ffmpeg'}
    for p in site.iterdir():
        if p.name.split('-')[0].split('.')[0] in excluded or p.suffix=='.pth':continue
        copy(p,R/'Lib/site-packages'/p.name)
    (R/'python311._pth').write_text('.\nLib\nDLLs\nLib/site-packages\n..\nimport site\n')

def app_local():
    for name in ['msvcp140.dll','msvcp140_atomic_wait.dll','msvcp140_1.dll','msvcp140_2.dll','vcruntime140_threads.dll','vcruntime140.dll','vcruntime140_1.dll']:
        if not (R/name).exists():copy(Path('C:/Windows/System32')/name,R/name)

def sources():
    for name in ['src/__init__.py','src/envs','src/sim','src/rl','models/aircraft/rev8_22','models/rev8/parts',
                 'scripts/rev8_web','scripts/rev8_live.py','configs/aircraft/rev8_22.json','configs/sensors/cots_esp32s3_suite.json']:
        copy(name,D/name)
    for folder in ['training','environment','reward']:
        for tag in ['altitude','agile']:
            p=Path(f'configs/{folder}/rev8_{tag}.json')
            copy(p,D/p)
    (D/'scripts/__init__.py').write_text('')
    js=D/'scripts/rev8_web/studio.js'
    js.write_text(js.read_text(encoding="utf8").replace("function send(op){", """let model='agile',ias=11
window.addEventListener('message',e=>{if(e.origin===location.origin&&e.data.model){model=e.data.model;ias=e.data.ias}})
function send(op){
  parent.postMessage({mission:data()},location.origin)""").replace("JSON.stringify({op,revision,rate:","JSON.stringify({op,model,ias,revision,rate:"),encoding="utf8")
    html=D/'scripts/rev8_web/index.html'
    html.write_text(html.read_text(encoding="utf8").replace('<a href="/rev8_live.html">Classic 2D editor</a>',""),encoding="utf8")
    faculty=Path('experiments/runs/rev8_agile_faculty')
    best=faculty/'best_A1_energy.json'
    selected=Path(json.loads(best.read_text())['checkpoint']) if best.exists() else Path('experiments/runs/rev8_agile_pilot/final_model.zip')
    for name,p in [('baseline',baseline()),('agile',selected)]:
        if not p.exists():continue
        dest=D/'checkpoints'/name
        for suffix in ['.zip','.vecnormalize.pkl']:
            copy(p.with_suffix(suffix),dest/('model'+suffix))
        s=json.loads(p.with_suffix('.training.json').read_text())
        summary={}
        history=p.parent.parent/'validation_history.jsonl'
        if history.exists():
            match=[r for r in map(json.loads,history.read_text().splitlines()) if r['actual_steps']==s['actual_steps']]
            if match:
                row=match[-1]
                metric = "route_completion_rate" if row["stage_id"].startswith(("S6","S7","A")) else "survival_rate"
                label = "complete" if metric == "route_completion_rate" else "survived"
                summary=dict(stage=row["stage_id"],validation=f"Experimental / {row[metric]:.0%} {label} on {len(s['config']['val_seeds'])} validation seeds")
        (dest/'info.json').write_text(json.dumps(dict(source=p.name,steps=s['actual_steps'],**summary,
            passed=s['passed_stages'],experimental=True,base=s['config'].get('initial_policy','')),indent=2))

if __name__=='__main__':
    if '--runtime' in sys.argv:runtime()
    if '--crt' in sys.argv:app_local()
    cache=Path(".rev8tools/runtime.zip")
    if "--cache" in sys.argv:
        with zipfile.ZipFile(cache,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for p in R.rglob("*"):
                if "__pycache__" not in p.parts and p.is_file():z.write(p)
    if '--sources' in sys.argv:sources()
    if '--zip' in sys.argv:
        if "--use-cache" in sys.argv:copy(cache,D.with_suffix('.zip'))
        with zipfile.ZipFile(D.with_suffix('.zip'),'a' if '--use-cache' in sys.argv else 'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for p in D.rglob('*'):
                if '--use-cache' in sys.argv and 'runtime' in p.parts:continue
                if 'results' in p.parts or '__pycache__' in p.parts:continue
                if p.is_file():z.write(p)
            z.mkdir(D.name+'/results/')
        with zipfile.ZipFile(D.with_suffix('.zip')) as z:
            if z.testzip():raise RuntimeError('Archive corrupt')
