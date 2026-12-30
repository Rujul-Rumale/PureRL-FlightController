"""Exercise the real classroom learner offline. Run in a separate test copy."""
import time
import sys
import json
from lab import lab, OUT,torch
duration=float(sys.argv[1]) if len(sys.argv)>1 else 1800
lab.start(dict(mode="agile",workers=4))
start=time.monotonic()
initial=None
while time.monotonic()-start<duration:
    if not lab.thread.is_alive():raise RuntimeError(lab.meta)
    if lab.current and initial is None:initial=next(lab.current.module.parameters()).detach().clone()
    time.sleep(5)
    print(round(time.monotonic()-start),lab.meta,flush=True)
lab.stop=True
lab.thread.join()
assert lab.meta["phase"]=="Stopped and saved",lab.meta
assert lab.meta["updates"]>=1 and not torch.equal(initial,next(lab.current.module.parameters()))
print("PASS",duration,lab.meta,flush=True)
