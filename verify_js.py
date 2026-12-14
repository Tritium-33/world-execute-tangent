"""Compare browser-side inference and gradient steps with the original tensors."""

import subprocess as sp, json, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
script = """
require('./network-data.js')
require('./decoder.js')
const {ids,load,run,learn,sample}=gestureNet
let P=[],M=[],H=[],A=[],C=[],S=[],R=[],Y=[],T=[]
let w=load(0)
for(let j=0;j<=6;j++){
  const m=run(load(j),ids)
  P.push(m.output.map(a=>[...a]))
  H.push(m.hidden.map(a=>[...a]))
  M.push(m.modes.map(a=>[...a]))
  A.push(m.activity.map(a=>[...a]))
  C.push(m.stay)
  R.push(run(w,ids).stay)
  if(j<6){
    const update=learn(w,ids,6,j)
    w=update.weights
    S.push([update.loss,update.norm,update.rate])
  }
}
let seq=ids
for(let i=0;i<9;i++){
  const r=sample(w,seq)
  Y.push([...r.p]);seq=r.seq
}
w=load(0)
for(let i=0;i<6;i++){
 const z=learn(w,ids,7,i); w=z.weights; T.push(run(w,ids).stay)
}
console.log(JSON.stringify({P,M,H,A,C,S,R,Y,T,weights:w.length}))
"""
v = json.loads(
    sp.run(["node", "-e", script], cwd=ROOT, capture_output=True, text=True, check=True).stdout
)
a, b = np.load(ROOT / "gesture.npz"), np.load(ROOT / "circuit.npz")
for key, z in zip(
    "PMHACSRY",
    [
        a["prediction"],
        a["weights"],
        a["hidden"],
        b["neurons"],
        a["choice"][:, 0],
        b["gradients"],
        a["choice"][:, 0],
        b["outputs"],
    ],
):
    d = abs(z - np.asarray(v[key]).reshape(z.shape))
    print(key, z.shape, d.max())
    assert d.max() < 1.2e-5
print("all blocked", v["R"])
print("corrected", v["T"])
assert v["T"][-1] < 0.1 and v["weights"] == 9992
print("Model parity checks passed")
