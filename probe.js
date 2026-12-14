/* Offline film instrument. Load network-data.js, decoder.js, then this file.
 * All times are seconds in the song. All tensor indices are zero based.
 * No DOM, clock, storage, random input or mutation of the decoder's state.
 * With Node: const {cue, inspect, folio} = require('./probe.js')
 */
'use strict'
;(() => {
  if(typeof module!=='undefined' && module.exports && !globalThis.gestureNet){
    require('./network-data.js')
    require('./decoder.js')
  }
  const {load, run, ids, probe} = globalThis.gestureNet
  const {freq} = globalThis.networkData
  const vector=(n,fn)=>Float64Array.from({length:n},(_,i)=>fn(i))
  const rows=(n,fn)=>Array.from({length:n},(_,i)=>fn(i))
  const sum=x=>x.reduce((a,b)=>a+b,0)
  const clamp=(x,l=0,h=1)=>Math.max(l,Math.min(x,h))
  const lerp=(a,b,t)=>a+(b-a)*t
  const smooth=(lo,hi,u)=>{
    const x=clamp((u-lo)/(hi-lo))
    return x*x*(3-2*x)
  }
  const attacks=[148.311,149.251,150.166,151.096,152.011,152.941,
                 153.866,154.791,155.696,156.636,157.556,158.476]
  const starts=[0,1.027,1.947,2.908,3.803,4.68,5.619]
  const spans=[.344,.285,.351,.236,.207,.159,.52]
  const sent=starts.slice(0,-1).map((v,i)=>v+spans[i])
  const scores=[]
  const stay=i=>scores[i]??(scores[i]=run(load(i),ids).stay)

  // lock.shutter. Hold the last exposed angle between strikes for inspection.
  function shutter(t){
    let strike=0, phase=0
    for(let j=0;j<attacks.length;j++){
      const delta=t-attacks[j], into=.271-.143*j/11, out=.472-.207*j/11
      if(delta < -into)break
      strike=j+1
      phase=Math.min(1,delta/(delta<0?into:out))
    }
    return {strike,phase}
  }

  // ledger.probe, ledger.state and ledger.countdown. The value on the gauge
  // interpolates BETWEEN saved runs; the wires always use one whole checkpoint.
  function cue(seconds){
    if(!Number.isFinite(seconds))throw new RangeError('Invalid song time')
    const b=(seconds-.166)/(60/130)
    const pace=b*.858
    const info={beat:b, query:19, key:14+Math.floor(pace%6), phase:pace%1,
                gate:b>=267.76&&b<344||b>=350&&b<352, checkpoint:b<240?0:6,
                mode:'route',strike:0,fit:null,typed:null,gauge:null}
    if(seconds<0)return {...info,mode:'standby',key:19}
    if(b<24){
      const fit=Math.round(39*smooth(4,24,b))
      // pack_data.py packs only slot 19 of the five pretraining residuals.
      return {...info,mode:'fit',fit,gauge:probe[2*fit],key:19}
    }
    if(b>=240&&b<256){
      const trial=clamp(Math.floor((b-240-.17)/2),0,5)
      const phase=clamp((b-240-.17-2*trial)/2)
      const f=smooth(.819,.983,phase)
      if(b<252.17)Object.assign(info,{key:14+trial,phase})
      info.checkpoint=Math.round(trial+f)
      info.gauge=lerp(stay(trial),stay(trial+1),f)
    }
    if(b>=320&&b<344)Object.assign(info,shutter(seconds),{mode:'folds',key:17})
    if(b>=344&&b<350){
      const beat=b-344, j=starts.filter(t=>t<=beat).length-1
      const typed='leave()'.slice(0,Math.floor(7*smooth(-.022,spans[j],beat-starts[j])+.35))
      const done=sent.filter(t=>t<=beat).length
      const start=done?sent[done-1]:0
      const duration=Math.min(.72,.95*(starts[done]-start))
      const phase=done?clamp((beat-start)/duration):1
      const gauge=lerp(stay(Math.max(0,done-1)),stay(done),smooth(.745,.949,phase))
      Object.assign(info,{mode:'count',typed,key:done?13+done:19,phase,checkpoint:done,gauge})
    }
    if(b>=350&&b<352)Object.assign(info,{mode:'folds',key:17,phase:0,strike:13})
    if(info.gauge==null)info.gauge=info.gate?1:stay(info.checkpoint)
    return info
  }

  function row(x,i,n=24){return x.subarray(i*n,(i+1)*n)}
  function stats(x){
    const mean=sum(x)/24
    const std=Math.sqrt(x.reduce((s,v)=>s+(v-mean)**2,0)/24+1e-5)
    return {mean,std}
  }
  function linear(w,offset,n,x){
    return vector(n,j=>{
      const at=offset+j*x.length
      let v=0
      for(let k=0;k<x.length;k++)v+=w[at+k]*x[k]
      return v
    })
  }
  function project(w,state,i){
    const x=row(state.hidden[2],i), {mean,std}=stats(x)
    const y=x.map((v,k)=>(v-mean)/std*w[4968+k]+w[4992+k])
    return linear(w,5016,72,y)
  }
  // Fixed denominator, centred linear part of LayerNorm. Bias and skip paths
  // contribute to the measured activations, not to the drawn edges.
  function norm(w,offset,x){
    const {std}=stats(x)
    return rows(24,i=>vector(24,j=>((i===j?1:0)-1/24)*w[offset+i]/std))
  }
  function matrix(w,offset,m,n){return rows(m,i=>row(w.subarray(offset),i,n))}
  const multiply=(a,b)=>a.map(line=>vector(b[0].length,j=>
      line.reduce((v,x,k)=>v+x*b[k][j],0)))

  // emissions.route: GELU1[K] → weighted V → GELU2[Q19] → two logits.
  // These are signed contributions, not derivatives or causal attributions.
  function route(w,state,key,projected){
    const h=state.hidden
    const first=row(state.activity[0],key,48), last=row(state.activity[1],19,48)
    const a=vector(24,j=>state.modes[1][Math.floor(j/8)*400+19*20+key])
    const values=a.map((p,j)=>p*projected[key][48+j])
    const v=multiply(matrix(w,6168,24,24),norm(w,4968,row(h[2],key)))
    const stem=multiply(v,matrix(w,3792,24,48)).map((line,i)=>line.map((x,j)=>a[i]*x*first[j]))
    const z=row(h[2],19).map((x,i)=>x+h[3][19*24+i])
    const p=multiply(norm(w,7320,z),matrix(w,6744,24,24))
    const branch=multiply(matrix(w,7368,48,24),p).map(line=>line.map((x,i)=>x*values[i]))
    const r=multiply(matrix(w,9936,2,24),norm(w,9744,row(h[4],19)))
    const read=multiply(r,matrix(w,8568,24,48)).map(line=>line.map((x,i)=>x*last[i]))
    return {first,values,last,stem,branch,read}
  }

  // memory.correlation and kepler.influence. Rotating Q and K separately
  // is equivalent to rotating the query through their relative phase.
  // Pass a custom run(weights, sequence) to inspect an experiment. Omitting
  // state probes the film's original 20 gestures. Layer 1 is the second layer.
  function inspect(weights,state=run(weights,ids),key=17){
    if(weights.length!==9992||state.output.length!==20)throw new RangeError('Expected 20 positions')
    if(!Number.isInteger(key)||key<0||key>19)throw new RangeError('Invalid historical key')
    const projected=rows(20,i=>project(weights,state,i))
    const pairs=rows(12,j=>vector(20,k=>{
      const theta=(19-k)*freq[j%4], c=Math.cos(theta),s=Math.sin(theta)
      const qx=projected[19][2*j],qy=projected[19][2*j+1]
      const kx=projected[k][24+2*j],ky=projected[k][25+2*j]
      return ((c*qx-s*qy)*kx+(s*qx+c*qy)*ky)/Math.sqrt(8)
    }))
    const attention=rows(3,h=>row(state.modes[1],h*20+19,20))
    const blades=pairs.map((p,j)=>{
      const charge=Math.tanh(Math.abs(p[17])*.61)
      const depth=.54+1.53*charge+.197*j+1.55*(.5+.5*Math.sin(1.92*j))
      const radius=1.238+.498*charge+.078*(j%4)
      const lengths=p.map(x=>.089*(.07+.96*Math.tanh(Math.abs(x))))
      return {charge,depth,radius,lengths,light:attention[j>>2].map(Math.sqrt)}
    })
    return {key,query:19,layer:1,attention,pairs,blades,...route(weights,state,key,projected)}
  }

  // A single physical lower triangle from cathedral.folios. An archive
  // plate is a fixed observation; a live edit never overwrites its weights.
  function folio(i,side){
    if(!Number.isInteger(i)||i< -5||i>17||![-1,1].includes(side))throw new RangeError('Invalid folio')
    const checkpoint=clamp(i+3,0,6), layer=(i+side+6)%2, head=(i+side+6)%3
    const attention=run(load(checkpoint),ids).modes[layer].subarray(400*head,400*(head+1))
    const cells=[]
    for(let q=0;q<20;q++)for(let k=0;k<=q;k++){
      const value=attention[q*20+k], relief=value**.431
      cells.push({q,k,value,relief,glint:relief>.66})
    }
    return {checkpoint,layer,head,cells}
  }
  // The leaf widths are cued by the score, as in kepler.aperture. The
  // radii, depths and contacts in inspect() come from the transformer.
  function aperture(strike=13,phase=0){
    const force=[0,.356,.818,.735,.67,.496,.59,.42,.421,.356,.268,.04]
    return rows(12,j=>j+1<strike?1:j+1>strike?0:force[j]*smooth(-.814,-.12,phase))
  }
  globalThis.gestureProbe=Object.freeze({cue,inspect,folio,aperture})
  if(typeof module!=='undefined' && module.exports)module.exports=globalThis.gestureProbe
})()
