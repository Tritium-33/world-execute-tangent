/* Projection-room side panels. The film is read-only. A take lives until the user
 * returns to the recorded probe or closes this tab. */
'use strict'
;(() => {
  const $=id=>document.getElementById(id)
  const {load,run,learn,sample,ids,training,snapshots,probe}=gestureNet
  const symbols=['·','↗','→','Ⅱ','↖','↘','STAY','LEAVE']
  const vectors=[[0,0],[2.82,1.54],[1.94,0],[0,0],[-1.42,1.41],[3.26,-1.38]]
  const colors=['#f6ebd8','#fa3826']
  let manual=false, depth=0, last=-1, head=0, gate=false, shown=false
  let weights=load(0), sequence=ids.slice(), selected=19
  let state=run(weights,sequence), comparison=null
  let history=[], sampleSeq=null, samples=[], changes=[], previous=''
  let filmBeat=0, phase=0, lastTick=-1, priorIndex=-1
  const clamp=(x,a,b)=>Math.max(a,Math.min(x,b))
  const percent=x=>(100*x).toFixed(2)+'%'
  const argmax=p=>p.indexOf(Math.max(...p))
  const fmt=x=>x.toFixed(3)
  function ramp(a,b,t){
    const x=clamp((t-a)/(b-a),0,1)
    return x*x*(3-2*x)
  }
  const checkpoint=b=>Math.round(39*ramp(4,24,b))
  // Same key events as ledger.countdown. The partial command never reaches
  // the decoder. Seek directly to any frame without replaying the keystrokes.
  const keysAt=[0,1.027,1.947,2.908,3.803,4.68,5.619]
  const spans=[.344,.285,.351,.236,.207,.159,.52]
  const sent=keysAt.slice(0,-1).map((v,i)=>v+spans[i])
  function counts(b){
    if(b<344||b>=350)return null
    const beat=b-344, k=keysAt.filter(t=>t<=beat).length-1
    const typed=ramp(-.022,spans[k],beat-keysAt[k])
    const done=sent.filter(t=>t<=beat).length, start=done?sent[done-1]:0
    const duration=Math.min(.72,.95*(keysAt[done]-start))
    const pulse=done?clamp((beat-start)/duration,0,1):1
    return {prompt:'leave()'.slice(0,Math.floor(typed*7+.35)),key:done?13+done:19,
            pulse,depth:done-Number(pulse<.847)}
  }
  function live(){
    if(manual)return
    $('v').pause()
    manual=true
    depth=clamp(depth,0,6)
    history=[]
    changes=[]
    priorIndex=-1
    sampleSeq=null
    samples=[]
    state=run(weights,sequence)
  }
  function snapshot(){
    live()
    comparison={state,weights}
    history.push({sequence:sequence.slice(),depth,gate,weights,changes:changes.slice(),
                  sampleSeq:sampleSeq?.slice(),samples:samples.slice(),selected,previous})
    if(history.length>100)history.shift()
  }
  function restart(){
    comparison=null
    depth=0
    weights=load(0)
    gate=false
    sampleSeq=null
    sequence=ids.slice()
    samples=[]
    changes=[]
    selected=19
    previous=''
  }
  function update(msg=''){
    if(msg)previous=msg
    state=run(weights,sampleSeq||sequence)
    readout()
    paint()
  }
  function remember(target){
    snapshot()
    sampleSeq=null
    samples=[]
    gate=false
    const before=run(weights,sequence).stay
    const q=learn(weights,sequence,target,depth)
    changes.push(target)
    weights=q.weights
    depth++
    selected=19
    update('STAY  '+percent(before)+' → '+percent(run(weights,sequence).stay))
  }
  function change(i){
    snapshot()
    sampleSeq=null
    samples=[]
    const old=sequence[15+i]
    sequence[15+i]=i===2&&old===3?2:(i===2&&old===2?3:old%5+1)
    selected=15+i
    const pred=run(weights,sequence).output[selected-1]
    const id=argmax(pred)
    update('预测 '+symbols[id]+'  '+percent(pred[id])+'   输入 '+symbols[sequence[selected]])
  }
  function next(){
    snapshot()
    const seq=sampleSeq||sequence
    const p=Array.from(run(weights,seq).output[19])
    if(gate)p[7]=0
    const idx=argmax(p)
    sampleSeq=[...seq,idx].slice(-20)
    samples.push(idx)
    selected=19
    update('新符号已写回。NEXT 显示最近 20 项之后最可能的两个符号。')
  }
  $('undo').onclick=()=>{
    if(!history.length)return
    comparison={state,weights}
    ;({sequence,depth,gate,weights,changes,sampleSeq,samples,selected,previous}=history.pop())
    update()
  }
  $('rewind').onclick=()=>{
    snapshot()
    restart()
    update('恢复 390 步预训练后的权重。')
  }
  $('sync').onclick=()=>{
    manual=false;history=[];restart()
    last=-1;lastTick=-1;priorIndex=-1
    step($('v').currentTime)
  }
  $('keep').onclick=()=>remember(6)
  $('exit').onclick=()=>remember(7)
  $('mask').onclick=()=>{
    snapshot()
    gate=!gate
    update(gate?'屏蔽只改变可选项，原始权重保持不变。':'恢复两个可选项。')
  }
  $('extrapolate').onclick=next
  $('heads').onclick=()=>{head=(head+1)%4;readout();paint()}
  for(let i=0;i<5;i++){
    const k=document.createElement('button')
    k.onclick=()=>change(i)
    k.type='button'
    $('keys').append(k)
  }
  function readout(){
    const pre=!manual&&filmBeat>=4&&filmBeat<24
    const cp=checkpoint(filmBeat)
    const count=!manual&&counts(filmBeat)
    const odds=gate?1:pre?probe[2*cp]:state.stay
    $('sourceTag').textContent=manual?'本次实验':(pre?'训练回放':'跟随影片')
    $('sourceTag').classList.toggle('lit',manual)
    $('signal').textContent=count?count.prompt:sampleSeq?'sample --greedy':pre?'fit --batch 48':changes.length?'step --target '+symbols[changes.at(-1)]:'decode --last 20'
    $('statusLog').textContent=pre?'adamw   step '+(10*cp):'L2   H3   d24   ff48  /  '+(gate?'mask':'open')
    $('length').textContent=count?'live':depth?'update '+String(depth).padStart(2,'0'):'5 tokens'
    ;[...$('keys').children].forEach((node,i)=>{
      const code=sequence[15+i]
      node.textContent=symbols[code]
      node.title=i===2?'在停顿和向右之间切换':'依次切换动作'
      node.setAttribute('aria-label','动作 '+(i+1)+'，当前 '+symbols[code]+'，按下更改')
      node.classList.toggle('focus',i+15===selected)
    })
    // During continuation the film retains the original probe. Keep that value
    // above the ranked next symbols of the rolling, self-generated sequence.
    let ranked=null
    if(sampleSeq){
      const p=Array.from(state.output[19])
      if(gate)p[7]=0
      const total=p.reduce((a,b)=>a+b,0)
      ranked=p.map((v,i)=>[v/total,i]).sort((a,b)=>b[0]-a[0])
    }
    for(let j=0;j<2;j++){
      const val=ranked?ranked[j][0]:(j?1-odds:odds)
      $('cand'+j).textContent=ranked?'NEXT '+(j+1)+'  '+symbols[ranked[j][1]]:symbols[6+j]
      $('prob'+j).textContent=percent(val)
      $('p'+j).style.width=percent(val)
    }
    if(pre)head=0
    $("heads").disabled=pre
    $('viewTitle').textContent=pre?"FIT / 390":head?'ATTN.02 / '+head:manual?'FFN.02':'FFN.02 · '+selected
    $('heads').textContent=head===0?'看注意力 ↗':head<3?'下一头 →':'看激活 ↗'
    $('undo').disabled=!history.length
    $('sync').disabled=!manual
    $('mask').setAttribute('aria-pressed',String(gate))
    $('mask').textContent=gate?'恢复 LEAVE':'屏蔽 LEAVE'
    $('metricLabel').textContent=pre?'training loss':(gate?'P(raw STAY)':'−log P(STAY)')
    $('meter').textContent=pre?(cp?fmt(training[10*cp-1]):'—'):gate?percent(state.stay):fmt(-Math.log(Math.max(1.e-9,state.stay)))
    if(sampleSeq){
      $('metricLabel').textContent='原手势 · P(STAY)'
      $('meter').textContent=percent(run(weights,sequence).stay)
    }
    let line=samples.length?samples.slice(-6).map(t=>symbols[t]).join(' '):changes.length?changes.slice(-4).map(t=>symbols[t]).join('  '):sequence.slice(-5).map(t=>symbols[t]).join(' ')
    if(!manual&&!samples.length&&depth)line=Array(Math.min(3,depth)).fill('STAY').join('  ')
    $('stream').textContent=(samples.length?'out  ':changes.length||(!manual&&depth)?'set  ':'in   ')+line
    const msg=pre?'从训练记录每十步取一次样本。':samples.length?'NEXT 显示新上下文里概率最高的两个符号。上方保留原手势的判断。':gate?'输出端已屏蔽 LEAVE，原始概率仍然存在。':'概率只比较留下和离开。可改第三步，或用另一种标签训练一次。'
    const desc=manual&&previous?previous:msg
    if($('netStatus').textContent!==desc)$('netStatus').textContent=desc
  }
  function step(seconds){
    if(!shown||manual)return
    const b=filmBeat=(seconds-.166)*130/60
    const now=Math.round(seconds*60)
    if(now===lastTick)return
    lastTick=now
    // Load the preceding state on seek. During normal playback redo the actual
    // gradient update on the first frame after the sample has been stored.
    let index=clamp(1+Math.floor((b-240.17-2*.819)/2),0,6)
    const count=counts(b)
    if(count)index=count.depth
    const pre=b>=4&&b<24
    const cp=checkpoint(b)
    const tick=b>=240&&b<252.17?clamp((b-240.17)/2,0,5.9999):Math.max(0,b*.858)
    phase=count?count.pulse:tick%1
    const chosen=count?count.key:b>=8&&b<16?clamp(Math.floor((b-8)*.717+15),15,19):
                   b>=52&&b<64?clamp(15+Math.floor((b-52)*.46),15,19):
                   pre||b<24||b>=320&&b<384?19:14+Math.floor(tick%6)
    const s=b>=352&&b<384?clamp(Math.floor((b-352+1.04)/1.84)+2,0,9):0
    const mask=b>=267.74&&b<344||b>=350&&b<352
    const key=[index,pre?cp:-1,chosen,s,mask].join('/')
    if(key!==last){
      last=key
      if(priorIndex!==index){
        weights=index===priorIndex+1&&priorIndex>=0?learn(weights,ids,6,priorIndex).weights:load(index)
        priorIndex=index
      }
      depth=index
      selected=chosen
      gate=mask
      sampleSeq=null;samples=[]
      for(let j=0;j<s;j++){
        const next=sample(weights,sampleSeq||sequence)
        sampleSeq=next.seq;samples.push(next.idx)
      }
      state=run(weights,sampleSeq||sequence)
      readout()
    }
    if(count&&$('signal').textContent!==count.prompt)$('signal').textContent=count.prompt
    paint()
  }
  // Only the traces on the glass follow the power cut. A pause, seek or
  // experiment can always bring the two probes back for inspection.
  function refreshGlass(){if(shown&&!manual&&filmBeat>=445)paint()}
  $('v').addEventListener('pause',refreshGlass)
  $('v').addEventListener('play',refreshGlass)
  function paint(){
    const m=$('movement').getContext('2d'),g=$('neurons').getContext('2d')
    const cream=colors[0],red=colors[1]
    function label(c,x,y,text){
      c.globalAlpha=.86;c.fillStyle=cream
      c.font='22px Consolas, monospace';c.fillText(text,x,y)
    }
    function line(c,x0,y0,x1,y1,hue,alpha,w=2){
      c.strokeStyle=hue;c.globalAlpha=alpha;c.lineWidth=w
      c.beginPath();c.moveTo(x0,y0);c.lineTo(x1,y1);c.stroke()
    }
    function dot(c,x,y,r,hue,on=1){
      c.fillStyle=hue;c.globalAlpha=on
      c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fill()
    }
    m.clearRect(0,0,520,172)
    g.clearRect(0,0,520,315)
    const pre=!manual&&filmBeat>=4&&filmBeat<24
    const probeIndex=checkpoint(filmBeat)
    const off=filmBeat-445
    const shrinking=!manual&&!head&&(!$('v').paused||$('v').ended)&&off>=0
    if(shrinking&&off>=1.176)return
    if(shrinking){
      const h=1-ramp(0,.268,off)
      for(const [ctx,mid] of [[m,86],[g,157.5]]){
        ctx.save()
        ctx.setTransform(1,0,0,h,0,mid*(1-h))
      }
    }
    if(pre){
      const n=probeIndex*10
      for(let i=1;i<training.length;i++){
        let y0=156-training[i-1]*61, y1=156-training[i]*61
        if(i<=n)line(m,11+i*1.27,y0,12.27+i*1.27,y1,i%5?cream:red,.86,2.3)
      }
      line(m,11+n*1.27,5,11+n*1.27,159,red,1)
    }else{
      const live=sampleSeq||sequence
      for(let j=0;j<2;j++){
        let y=0
        const series=Array.from({length:5},(_,i)=>j?argmax(state.output[14+i]):live[15+i])
        let span=0
        const gain=Math.min(11,31/Math.max(1,...series.map(code=>Math.abs(span+=(vectors[code]?.[1]||0)))))
        for(let i=0;i<5;i++){
          const code=series[i]
          const nominal=live[15+i]
          let dy=vectors[code]?.[1]||0
          const y0=87-y*gain+(j-.5)*81
          const y1=y0-dy*gain
          let x=16+i*98
          let shade=j?red:cream
          line(m,x,y0,x+95,y1,shade,.86,3.9)
          dot(m,x,y0,4,shade)
          if(code===3){
            for(const col of [42,52])line(m,x+col,y0-13,x+col,y0+13,shade,1,6)
          }else if(code===0||code>=6){
            m.fillStyle='#0d0e10';m.fillRect(x+12,y0-12,68,24)
            label(m,x+(code===0?38:17),y0+8,symbols[code],shade)
          }else{
            const [vx,vy]=vectors[code]
            const mag=Math.hypot(vx,vy),rx=vx/mag,ry=-vy/mag
            const sx=x+47+6*rx, sy=.5*(y0+y1)+6*ry
            line(m,sx-14*rx,sy-14*ry,sx,sy,shade,1,3)
            for(const side of [-1,1])
              line(m,sx-10*rx-6*side*ry,sy-10*ry+6*side*rx,sx,sy,shade,1,3)
          }
          if(i+15===selected){
            dot(m,x+94,y1,j?9:11,shade)
            if(!j)dot(m,x+94,y1,7,'#0d0e10')
          }
          if(j&&nominal!==code)line(m,x+91,y1+9,x+91,y1+21,red,1,6)
          y+=dy
        }
      }
    }
    if(head){
      const i0=(head-1)*400
      const attention=state.modes[1]
      const dotAt=(i,j)=>[16+j*15,14+i*14.86]
      for(let i=0;i<20;i++)for(let j=0;j<=i;j++){
        const a=attention[i0+i*20+j]
        const [x,y]=dotAt(i,j)
        g.fillStyle=a>.21?cream:red
        g.globalAlpha=Math.min(1,.096+Math.sqrt(a)*1.63+(i===selected?.19:0))
        g.fillRect(x-5.92,y-5.85,12,12)
      }
      const [a,b]=dotAt(selected,selected)
      const items=Array.from({length:selected+1},(_,j)=>[attention[i0+selected*20+j],j]).sort((a,b)=>b[0]-a[0])
      line(g,7,b+7,307,b+7,cream,.84)
      label(g,338,44,'Q'+String(selected).padStart(2,'0'))
      items.slice(0,4).forEach(([weight,j],k)=>{
        const y=93+k*56
        label(g,336,y,'K'+String(j).padStart(2,'0')+' '+(100*weight).toFixed(1)+'%')
        line(g,336,y+12,336+162*weight,y+12,red,.95,6)
      })
    }else{
      // A true slice of the second FFN. Draw the largest signed products at each
      // receiving unit. Front-end sampling of the sparse wiring changes no prediction.
      const sampleAt=(position,cp,record=state,w=weights)=>{
        if(pre){
          const slice=k=>snapshots.subarray(cp*120+24*k,cp*120+24*(k+1))
          return [slice(0),slice(2),slice(4)]
        }
        const base=position*24
        const x=record.hidden[2].slice(base,base+24).map((v,i)=>v+record.hidden[3][base+i])
        const avg=x.reduce((s,v)=>s+v,0)/24
        const std=Math.sqrt(x.reduce((s,v)=>s+(v-avg)**2,0)/24+1e-5)
        const normalized=x.map((v,i)=>(v-avg)/std*w[7320+i]+w[7344+i])
        const gelu=record.activity[1].subarray(position*48,position*48+48)
        const delta=record.hidden[4].slice(base,base+24).map((v,i)=>v-x[i])
        return [normalized,gelu,delta]
      }
      const slices=sampleAt(selected,probeIndex)
      const previous=manual
        ?(comparison?sampleAt(selected,probeIndex,comparison.state,comparison.weights):slices)
        :sampleAt(selected<=14?19:selected-1,Math.max(0,probeIndex-1))
      const digit=(t,k)=>{
        const columns=slices[t].length/8
        const start=[12,columns===6?214:241,469][t]
        return [start+18*(k%columns),47+Math.floor(k/columns)*32]
      }
      for(let j=0;j<2;j++){
        const from=slices[j], to=slices[j+1]
        for(let k=0;k<to.length;k++){
          const offset=(j===0?7368:8568)+k*from.length
          const top=pre?[[k,to[k]-from[k]]]:Array.from(from,(v,i)=>[i,v*weights[offset+i]])
            .sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).slice(0,2)
          for(const [i,val] of top){
            const [x0,y0]=digit(j,i),[x1,y1]=digit(j+1,k)
            const f=Math.abs(Math.tanh(1.8*val))
            const p=manual?.6:(phase-.065-.37*j)/.316-.135*(1-f)
            line(g,x0,y0,x1,y1,val>0?red:cream,.064+.462*f,1.52)
            if(f>.174&&p>0&&p<1){
              const x=x0+p*(x1-x0),y=y0+p*(y1-y0)
              if(!manual){
                const tail=Math.max(0,p-.19)
                line(g,x0+tail*(x1-x0),y0+tail*(y1-y0),x,y,val>0?red:cream,.89*f,2.9)
              }
              dot(g,x,y,1.83+2.17*f,cream,.93*f)
            }
          }
        }
      }
      for(let j=0;j<3;j++){
        label(g,[5,242,474][j],19,String(slices[j].length))
        // In a paused experiment, leave a small signed difference under each
        // cell. No animation timer advances while the user studies a change.
        const peakDelta=Math.max(1e-8,...slices[j].map((v,i)=>Math.abs(v-previous[j][i])))
        slices[j].forEach((val,i)=>{
          const [x,y]=digit(j,i)
          const amp=Math.abs(Math.tanh(val))
          const change=Math.tanh(Math.abs(val-previous[j][i]))
          const peak=manual?0:Math.exp(-(((phase-.073-.37*j)/.142)**2))
          const power=manual?amp:Math.min(1,.46*amp+.19*change+peak*(.56*amp+.43*change))
          g.globalAlpha=1
          g.fillStyle='#221b1e'
          g.fillRect(x-7,y-9,14,18)
          g.fillStyle=val>0?red:cream
          g.globalAlpha=.098+.902*power
          const dy=manual?9:3.7+5.3*power
          g.fillRect(x-7,y-dy,14,2*dy)
          if(manual){
            const diff=(val-previous[j][i])/peakDelta
            if(Math.abs(diff)>.06)line(g,x-7,y+12,x-7+14*Math.abs(diff),y+12,diff>0?red:cream,.98,2)
          }
        })
      }
      label(g,8,312,pre?'TRAIN / hidden[19]':'LayerNorm   /   GELU   /   W2')
    }
    if(shrinking){
      const energy=ramp(.13,.262,off)*(1-ramp(.603,1.176,off))
      const radius=247*(1-ramp(.377,.685,off))
      for(const [ctx,mid,hue] of [[m,86,cream],[g,157.5,red]]){
        ctx.restore()
        if(energy<=0)continue
        ctx.save()
        ctx.shadowColor=hue
        ctx.shadowBlur=17
        line(ctx,260-radius,mid,260+radius,mid,hue,energy,4)
        dot(ctx,260,mid,6,hue,ramp(.35,.667,off)*energy)
        ctx.restore()
      }
    }
  }
  globalThis.booth={
    step,
    show(on){shown=on;lastTick=-1;last=-1;if(on){step($('v').currentTime);readout();paint()}},
    get active(){return shown},
    get manual(){return manual},
    clear(){$('sync').click()}
  }
})()
