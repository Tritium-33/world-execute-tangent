/* node verify_probe.js [--film]
 * The optional parity pass reads original tensors using the rendering Python.
 * Set PYTHON to the path of that interpreter if it is not on PATH.
 */
'use strict'
const assert=require('node:assert/strict')
const {cue,inspect,folio,aperture}=require('./probe.js')
const {run,learn,load,ids}=gestureNet
const abs=Math.abs
const check=(value,ref,eps=1e-6)=>assert.ok(abs(value-ref)<eps,value+' vs '+ref)
const clock=b=>.166+b*60/130
const frozen=[]
for(let i=0;i<=6;i++){
  const w=load(i),state=run(w,ids)
  frozen.push(inspect(w,state,17))
  const {attention,pairs}=frozen.at(-1)
  for(let h=0;h<3;h++){
    const p=attention[h]
    check(p.reduce((a,b)=>a+b,0),1,1e-12)
    const logits=p.map((_,k)=>pairs.slice(4*h,4*h+4).reduce((s,t)=>s+t[k],0))
    const exp=logits.map(Math.exp), z=exp.reduce((a,b)=>a+b,0)
    p.forEach((v,k)=>check(v,exp[k]/z,1e-12))
  }
}
let marks=0, slots=0, plates=0
for(let i=-5;i<=17;i++)for(const s of [-1,1]){
  const {cells}=folio(i,s)
  assert.ok(cells.every(({q,k})=>k<=q))
  marks+=cells.filter(p=>p.glint).length
  slots+=cells.length
  plates++
}
assert.deepEqual([plates,slots,marks],[46,9660,771])
const shot=cue(143)
assert.deepEqual([shot.query,shot.key,shot.checkpoint],[19,15,6])
check(frozen[6].attention[1][17],.8139872)
assert.equal(cue(-1).mode,'standby')
assert.equal(cue(clock(19)).mode,'fit')
assert.equal(cue(clock(344.4)).checkpoint,1)
assert.equal(cue(clock(349.95)).checkpoint,6)
assert.equal(cue(clock(349.95)).typed,'leave')
assert.equal(cue(clock(350.12)).strike,13)
assert.equal(aperture(1).reduce((a,b)=>a+b,0),0)
assert.deepEqual(aperture(13),Array(12).fill(1))
let corrected
for(const target of [6,7]){
  let w=load(0)
  for(let i=0;i<6;i++)w=learn(w,ids,target,i).weights
  const state=run(w,ids)
  check(state.stay,target===6?.9945546:.015123)
  if(target===7)corrected=inspect(w,state,17)
}
assert.ok(corrected.blades.some((v,j)=>abs(v.depth-frozen[6].blades[j].depth)>.1))
console.log('7 checkpoints, 46 plates, 9,660 attention cells, 771 highlights, paired updates OK')

if(process.argv.includes('--film')){
  const code=`
import json
import numpy as np
from emissions import route,ODDS
from ledger import probe,state,SEND,STROKE_TIMES
from lock import shutter
from memory import correlation
from studio import ORIGIN, SCALE, s

def point(t):
    b=(t-ORIGIN)/SCALE
    if b<24:
        return None
    if 320<=b<344:
        k,phase,_=shutter(t)
        return [6,17,1.,int(k),phase]
    if 344<=b<350:
        dt=b-344
        done=int(np.searchsorted(SEND,dt,side="right"))
        delta=SEND[done-1] if done else 0.
        tau=min(.72,.95*(STROKE_TIMES[done]-delta))
        phase=min(1.,(dt-delta)/tau) if done else 1.
        raw=float(ODDS[max(0,done-1),0])
        gauge=raw+(float(ODDS[done,0])-raw)*s(.745,.949,phase)
        return [done,13+done if done else 19,gauge,0,phase]
    if 350<=b<352:
        return [6,17,1.,13,0.]
    j,k,f=state(b)
    key,phase=probe(b)
    start=float(ODDS[j,0])
    gauge=1. if 267.76<=b<344 else start+(float(ODDS[k,0])-start)*f
    return [int(round(j+(k-j)*f)),int(key),gauge,0,phase]

def snapshot(i):
    _,_,pairs,attn=correlation(i,1,19)
    return [pairs.real.reshape(20,12).T.tolist(),attn.T.tolist(),
            [[x.tolist() for x in route(i,k)] for k in range(14,20)]]

print(json.dumps([[snapshot(i) for i in range(7)],[point(f/60) for f in range(12800)]]))
`
  const result=require('node:child_process').spawnSync(process.env.PYTHON||'python',['-B','-c',code],
    {cwd:__dirname,encoding:'utf8',maxBuffer:12*1024*1024,windowsHide:true})
  if(result.error)throw result.error
  assert.equal(result.status,0,result.stderr)
  const [tensors,frames]=JSON.parse(result.stdout)
  let maxError=0, samples=0
  function parity(value,ref){
    if(Array.isArray(ref)){
      assert.equal(value.length,ref.length)
      for(let i=0;i<ref.length;i++)parity(value[i],ref[i])
    }else{
      maxError=Math.max(maxError,abs(value-ref))
      samples++
      check(value,ref,1.2e-5)
    }
  }
  tensors.forEach(([pairs,p,routes],i)=>{
    const w=load(i),state=run(w,ids)
    parity(frozen[i].pairs,pairs)
    parity(frozen[i].attention,p)
    routes.forEach((route,j)=>{
      const data=inspect(w,state,j+14)
      parity(['first','values','last','stem','branch','read'].map(name=>data[name]),route)
    })
  })
  let strikes=new Set()
  frames.forEach((ref,i)=>{
    if(!ref)return
    const a=cue(i/60)
    const [index,k,gauge,strike,phase]=ref
    assert.deepEqual([a.checkpoint,a.key],[index,k],'sync error at song frame '+i)
    check(a.gauge,gauge)
    if(strike){
      assert.equal(a.strike,strike)
      strikes.add(strike)
    }
    // The monitor holds its angle between exposures to allow inspection.
    if(a.mode!=='folds'||strike)check(a.phase,phase)
  })
  assert.equal(strikes.size,13)
  console.log(samples,'values checked against emissions.route & memory.correlation; max error',maxError)
  console.log('For every post-fit song frame, keys, gauges, checkpoints and exposure phases agree.')
}
