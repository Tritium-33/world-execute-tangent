/* Projection-room side panels. The film is read-only. A take lives until the user
 * returns to the recorded probe or closes this tab. */
'use strict'
;(() => {
  const $=id=>document.getElementById(id)
  const {load,run,learn,sample,ids,training,snapshots}=gestureNet
  const {cue,inspect}=gestureProbe
  const symbols=['·','↗','→','Ⅱ','↖','↘','STAY','LEAVE']
  const vectors=[[0,0],[2.82,1.54],[1.94,0],[0,0],[-1.42,1.41],[3.26,-1.38]]
  const colors=['#f6ebd8','#fa3826']
  let manual=false, depth=0, last=-1, head=0, gate=false, shown=false
  let weights=load(0), sequence=ids.slice(), selected=19
  let state=run(weights,sequence), comparison=null
  let history=[], sampleSeq=null, samples=[], changes=[], previous=''
  let filmBeat=0, phase=0, lastTick=-Infinity, priorIndex=-1
  let at=cue(0), blade=7, mode=null, projected
  const lens=document.createElement('button')
  lens.type='button'
  lens.id='folds'
  lens.textContent='折叶'
  lens.setAttribute('aria-label','切换十二片折叶与神经元连线')
  $('heads').after(lens)
  const cv=$('neurons')
  const pad=x=>String(x).padStart(2,'0')
  const isPre=()=>!manual&&(at.mode==='fit'||at.mode==='standby')
  const folding=()=>!isPre()&&(mode==='folds'||mode===null&&at.mode==='folds')
  const focus=()=>folding()?17:selected
  const trace=()=>{
    if(projected?.state!==state||projected.key!==focus()){
      projected={state,key:focus(),...inspect(weights,state,focus())}
    }
    return projected
  }
  const clamp=(x,a,b)=>Math.max(a,Math.min(x,b))
  const percent=x=>(100*x).toFixed(2)+'%'
  const argmax=p=>p.indexOf(Math.max(...p))
  const fmt=x=>x.toFixed(3)
  function ramp(a,b,t){
    const x=clamp((t-a)/(b-a),0,1)
    return x*x*(3-2*x)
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
    state=run(weights,sampleSeq||sequence)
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
    mode=null;head=0
    last=-1;lastTick=-Infinity;priorIndex=-1
    step(booth.clock())
  }
  $('keep').onclick=()=>remember(6)
  $('exit').onclick=()=>remember(7)
  $('mask').onclick=()=>{
    snapshot()
    gate=!gate
    update(gate?'屏蔽只改变可选项，原始权重保持不变。':'恢复两个可选项。')
  }
  $('extrapolate').onclick=next
  $('heads').onclick=()=>{
    head=folding()?1:(head+1)%4
    mode='route'
    readout();paint()
  }
  lens.onclick=()=>{
    mode=folding()?'route':'folds'
    head=0
    readout();paint()
  }
  function chooseBlade(i){
    blade=(i+12)%12
    readout();paint()
  }
  cv.addEventListener('keydown',event=>{
    if(!folding())return
    const delta={ArrowLeft:-1,ArrowRight:1,ArrowDown:-1,ArrowUp:1,
                 Home:-blade,End:11-blade}[event.key]
    if(delta===undefined)return
    event.preventDefault()
    event.stopPropagation()
    chooseBlade(blade+delta)
  })
  cv.addEventListener('click',event=>{
    if(!folding())return
    // The narrow layout applies object-fit:contain to this canvas.
    const rect=cv.getBoundingClientRect()
    const scale=Math.min(rect.width/cv.width,rect.height/cv.height)
    const x=(event.clientX-rect.left-rect.width/2)/scale+cv.width/2-154
    const y=(event.clientY-rect.top-rect.height/2)/scale+cv.height/2-157
    if(Math.hypot(x,y)>150)return
    chooseBlade(Math.floor((Math.atan2(y,x)+Math.PI/2)*6/Math.PI))
    cv.focus({preventScroll:true})
  })
  for(let i=0;i<5;i++){
    const k=document.createElement('button')
    k.onclick=()=>change(i)
    k.type='button'
    $('keys').append(k)
  }
  function readout(){
    const pre=isPre(), standby=!manual&&at.mode==='standby'
    const cp=at.fit??0, count=!manual&&at.mode==='count'
    const odds=gate?1:manual?state.stay:at.gauge??0
    const folds=folding()
    $('sourceTag').textContent=manual?'本次实验':standby?'待机':pre?'训练回放':'跟随影片'
    $('sourceTag').classList.toggle('lit',manual)
    $('signal').textContent=standby?'_':count?at.typed:sampleSeq?'sample --greedy':pre?'fit --batch 48':changes.length?'step --target '+symbols[changes.at(-1)]:'decode --last 20'
    $('statusLog').textContent=standby?'':pre?'adamw   step '+(10*cp):
      'L2 · 3 heads · '+(manual?'step ':'ckpt ')+pad(depth)+(gate?' / mask':'')
    $('length').textContent=count?'live':depth?'update '+String(depth).padStart(2,'0'):'5 tokens'
    ;[...$('keys').children].forEach((node,i)=>{
      const code=sequence[15+i]
      node.textContent=symbols[code]
      node.title=i===2?'在停顿和向右之间切换':'依次切换动作'
      node.setAttribute('aria-label','动作 '+(i+1)+'，当前 '+symbols[code]+'，按下更改')
      node.classList.toggle('focus',!pre&&i+15===focus())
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
      $('prob'+j).textContent=standby?'—':percent(val)
      $('p'+j).style.width=standby?'0%':percent(val)
    }
    if(pre){head=0;mode=null}
    $('heads').disabled=pre
    lens.disabled=pre
    lens.setAttribute('aria-pressed',String(folds))
    lens.textContent=folds?'连线':'折叶'
    lens.title=folds?'回到两层激活与加权值通道':'查看三个头对应的十二片折叶'
    $('viewTitle').textContent=standby?'OFF':pre?'FIT / 390':folds?'K17 → Q19':
      head?'L2 · H'+head:'K'+pad(selected)+' → Q19'
    $('heads').textContent=head===0?'注意力':head<3?'下一头 →':'连线'
    cv.style.cursor=folds?'pointer':''
    cv.tabIndex=folds?0:-1
    cv.setAttribute('role',folds?'slider':'img')
    if(folds){
      const term=trace().pairs[blade][17]
      cv.setAttribute('aria-label','查看折叶，方向键切换')
      cv.setAttribute('aria-valuemin','1')
      cv.setAttribute('aria-valuemax','12')
      cv.setAttribute('aria-valuenow',String(blade+1))
      cv.setAttribute('aria-valuetext','第 '+(1+(blade>>2))+' 头，第 '+(1+blade%4)+' 对，点积分项 '+term.toFixed(4))
    }else{
      cv.setAttribute('aria-label',pre?'训练隐藏状态':head?'末位查询对每个历史动作的注意力':'从第一层历史动作到第二层末位的激活')
      for(const attr of ['min','max','now','text'])cv.removeAttribute('aria-value'+attr)
    }
    $('undo').disabled=!history.length
    $('sync').disabled=!manual&&mode===null
    $('mask').setAttribute('aria-pressed',String(gate))
    $('mask').textContent=gate?'恢复 LEAVE':'屏蔽 LEAVE'
    const raw=gate||count||!manual&&filmBeat>=240&&filmBeat<256
    $('metricLabel').textContent=pre?'training loss':(raw?'P(raw STAY)':'−log P(STAY)')
    $('meter').textContent=pre?(cp?fmt(training[10*cp-1]):'—'):raw?percent(state.stay):fmt(-Math.log(Math.max(1.e-9,state.stay)))
    if(sampleSeq){
      $('metricLabel').textContent='原手势 · P(STAY)'
      $('meter').textContent=percent(run(weights,sequence).stay)
    }
    let line=standby?'':samples.length?samples.slice(-6).map(t=>symbols[t]).join(' '):changes.length?changes.slice(-4).map(t=>symbols[t]).join('  '):sequence.slice(-5).map(t=>symbols[t]).join(' ')
    if(!manual&&!samples.length&&depth)line=Array(Math.min(3,depth)).fill('STAY').join('  ')
    $('stream').textContent=standby?'':(samples.length?'out  ':changes.length||(!manual&&depth)?'set  ':'in   ')+line
    const msg=standby?'播放开始后，双终端会随影片启动。':pre?'每十步回放一次末位隐藏状态。修改手势将从训练完成后开始。':
      samples.length?'NEXT 显示续写窗口的前两名。上方保留原手势的判断。':
      gate?'出口已关闭。上方仍保留模型给出的原始概率。':
      count?'收到一次完整请求，连线就换一组。概率条稍后追上这次计算。':
      '第一层的动作经过三个注意力头，传到第二层末位。试试换一种标签。'
    let desc=manual&&previous?previous:msg
    if(folds){
      const h=blade>>2
      desc='第 '+(h+1)+' 头，第 '+(blade%4+1)+' 对。点积分项 '+fmt(trace().pairs[blade][17])+
        ' 影响叶深，K17 的注意力为 '+percent(trace().attention[h][17])+'。点选其他折叶可对比。'
    }else if(head){
      desc='底行是 Q19，白框里的 K'+pad(selected)+' 占 '+percent(trace().attention[head-1][selected])+
        '。右侧另列出最受关注的三个位置。'
    }
    // Live region updates belong to discrete user edits, not every frame of the song.
    $('netStatus').setAttribute('aria-live',manual?'polite':'off')
    if($('netStatus').textContent!==desc)$('netStatus').textContent=desc
  }
  function step(seconds){
    if(!shown||manual)return
    const now=Math.round(seconds*60)
    if(now===lastTick)return
    lastTick=now
    const oldStrike=at.strike
    at=cue(seconds)
    const advanced=at.strike!==oldStrike&&at.mode==='folds'&&at.strike>0
    if(advanced)blade=Math.min(11,at.strike-1)
    const b=filmBeat=at.beat
    const {checkpoint:index,key:chosen,gate:mask}=at
    phase=at.phase
    const s=b>=352&&b<384?clamp(Math.floor((b-352+1.04)/1.84)+2,0,9):0
    const key=[index,at.fit,chosen,s,mask,at.mode].join('/')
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
    else if(advanced||at.mode==='count'||b>=240&&b<253)readout()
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
    const pre=isPre(), probeIndex=at.fit??0
    if(!manual&&at.mode==='standby')return
    const off=filmBeat-445
    const shrinking=!manual&&(!$('v').paused||$('v').ended)&&off>=0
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
          if(i+15===focus()){
            dot(m,x+94,y1,j?9:11,shade)
            if(!j)dot(m,x+94,y1,7,'#0d0e10')
          }
          if(j&&nominal!==code)line(m,x+91,y1+9,x+91,y1+21,red,1,6)
          y+=dy
        }
      }
    }
    function heatmap(){
      const offset=(head-1)*400
      const a=state.modes[1]
      const xy=(q,k)=>[15+k*15,11+q*14.9]
      for(let q=0;q<20;q++)for(let k=0;k<=q;k++){
        const intensity=a[offset+q*20+k]**.431
        const [x,y]=xy(q,k)
        g.fillStyle=intensity>.66?cream:red
        g.globalAlpha=Math.min(1,.09+intensity*1.5+(q===19?.18:0))
        g.fillRect(x-5.92,y-5.85,12,12)
      }
      const [x,y]=xy(19,selected)
      line(g,7,y+11,308,y+11,cream,.84)
      g.globalAlpha=1
      g.strokeStyle=cream
      g.lineWidth=2.5
      g.strokeRect(x-8,y-8,16,16)
      const last=trace().attention[head-1]
      const ranked=Array.from(last,(v,i)=>[v,i]).sort((p,q)=>q[0]-p[0])
      label(g,330,32,'Q19')
      ;[[last[selected],selected],...ranked.slice(0,3)].forEach(([weight,k],i)=>{
        const yy=76+i*57+(i?25:0)
        label(g,329,yy,'K'+pad(k)+' '+(100*weight).toFixed(2)+'%')
        line(g,330,yy+13,500,yy+13,cream,.11,5)
        line(g,330,yy+13,330+170*weight,yy+13,i?red:cream,1,6)
        if(i===0)line(g,330,yy+40,505,yy+40,cream,.41,1)
      })
    }
    function iris(){
      const {pairs,attention,blades}=trace()
      const matching=!manual&&at.mode==='folds'
      const angles=matching?gestureProbe.aperture(at.strike,at.phase):gestureProbe.aperture()
      const r=2*Math.PI/12, cx=154, cy=157
      const point=(length,t)=>[cx+length*Math.cos(t),cy+length*Math.sin(t)]
      function ray(a,b,c,alpha,w=2){line(g,...a,...b,c,alpha,w)}
      function area(pts,ink,alpha){
        g.fillStyle=ink;g.globalAlpha=alpha
        g.beginPath()
        g.moveTo(...pts[0]);for(const p of pts.slice(1))g.lineTo(...p)
        g.closePath();g.fill()
      }
      // Front elevation of the physical blades. The three sectors of
      // the rotor use one head each, with four RoPE pairs to a head.
      g.lineWidth=1.5
      for(const j of [0,1,2]){
        const t=j*4*r-Math.PI/2
        g.strokeStyle=j===(blade>>2)?cream:red;g.globalAlpha=.83
        g.beginPath();g.arc(cx,cy,147,t+.019,t+4*r-.019);g.stroke()
        ray(point(139,t),point(151,t),cream,.99,3)
      }
      const active=angles.filter(f=>f>0).length
      if(active<12||angles[11]<1){
        g.beginPath();g.arc(cx,cy,32,0,2*Math.PI)
        g.strokeStyle=cream;g.globalAlpha=.98;g.lineWidth=7;g.stroke()
      }
      for(let j=0;j<12;j++){
        const chosen=blade===j, entry=blades[j]
        const t=j*r-Math.PI/2
        const reach=72*entry.radius
        const u=point(reach,t+r*.69)
        // The faint rail is the footprint of a leaf, even before it seats.
        ray(point(59,t),point(135,t+.14),red,.28)
        ray(point(reach-4,t+r*.69),point(reach+6,t+r*.69),chosen?cream:red,1,5)
        if(angles[j]<.005)continue
        const end=t+angles[j]*r
        const a=point(2,t), b=point(2,end)
        const c=point(56,end), d=point(56,t)
        const tip=point(reach,end+.145)
        const ridge=point(reach-12,t+.23)
        area([b,a,d,c],['#e12a20','#a31b17','#cc211e','#831412'][j%4],1)
        area([d,c,u],chosen?cream:red,.48+.42*entry.charge)
        area([d,ridge,u],red,.39)
        area([c,u,tip],red,.19+.057*entry.depth)
        for(const [p,q] of [[d,ridge],[ridge,u],[u,tip],[c,tip],[d,c]]){
          ray(p,q,chosen?cream:red,chosen?1:.84,chosen?2.6:1.5)
        }
        if(angles[j]>.22){
          for(let k=0;k<20;k++){
            const h=t+(end-t)*.83, rad=11+2.14*k
            const mark=point(rad,h)
            const len=entry.lengths[k]*127
            const hit=chosen&&k===17
            ray(mark,[mark[0]+len*Math.sin(h),mark[1]-len*Math.cos(h)],
                cream,hit?1:.13+.84*entry.light[k],hit?2.8:1.47)
          }
        }
      }
      const h=blade>>2, p=pairs[blade][17], a=attention[h][17]
      label(g,321,32,'H'+(h+1)+' / '+pad(1+blade%4))
      label(g,321,81,'Q·K / √8')
      label(g,321,110,(p>=0?'+':'')+p.toFixed(4))
      label(g,321,154,'A [17]')
      label(g,321,183,percent(a))
      label(g,321,227,'Z  '+blades[blade].depth.toFixed(3))
      // All twelve signed pair products, grouped by head. Selection of the
      // longest product is NOT required to see a small one.
      line(g,319,277,515,277,cream,.4)
      for(let j=0;j<12;j++){
        const x=325+j*15+(j>>2)*10
        const term=pairs[j][17]
        line(g,x,277,x,277-33*Math.tanh(term),blade===j?cream:red,.92,10)
        if(j===blade)dot(g,x,310,3,cream)
      }
    }
    function network(){
      const route=pre?null:trace()
      const units=pre?[0,2,4].map(j=>snapshots.subarray(120*probeIndex+24*j,120*probeIndex+24*j+24)):
        [route.first,route.values,route.last]
      const clock=manual?null:at.mode==='count'?phase:(phase-.095)/.905
      const tall=!manual&&at.mode==='count'
      const first=tall?.095:.105, last=tall?.566:.774
      const peaks=[first,(first+last)/2,last]
      const cell=(j,k)=>{
        if(j===1&&!pre)return [260,39.5+10*k]
        const cols=units[j].length/8
        return [[65,260,455][j]+(k%cols-(cols-1)/2)*20,44+Math.floor(k/cols)*32]
      }
      const heading=pre?['h[0]','h[2]','h[4]']:['FF1 K'+pad(selected),'A · V','FF2 Q19']
      for(let j=0;j<3;j++)label(g,[13,224,403][j],19,heading[j])
      function bundle(weights,layer,n){
        // Keep the strongest incoming term for each receiver, then select
        // the 19 or 24 strongest, exactly as the centre plate does.
        const edges=weights.map((row,to)=>{
          let from=0
          for(let k=1;k<row.length;k++)if(Math.abs(row[k])>Math.abs(row[from]))from=k
          return {from,to,val:row[from]}
        }).sort((a,b)=>Math.abs(b.val)-Math.abs(a.val)).slice(0,n)
        const max=Math.abs(edges[0].val)+1e-9
        for(const {from,to,val} of edges){
          const [x0,y0]=cell(layer,from),[x1,y1]=cell(layer+1,to)
          const strength=Math.sqrt(Math.abs(val)/max)
          const hue=val>0?red:cream
          line(g,x0,y0,x1,y1,hue,.11+.54*strength,1+1.49*strength)
          if(clock===null)continue
          const t=(clock-peaks[layer])/(peaks[layer+1]-peaks[layer])
          const u=clamp(1.15*t-.1*(1-strength),0,1)
          if(u<=0||u>=1)continue
          const x=x0+u*(x1-x0), y=y0+u*(y1-y0)
          const tail=Math.max(0,u-.18)
          const hot=Math.sin(Math.PI*u)**.62
          line(g,x0+tail*(x1-x0),y0+tail*(y1-y0),x,y,hue,strength*hot,4)
          dot(g,x,y,2.2+2.6*strength,cream,hot)
        }
      }
      if(pre){
        for(let j=0;j<2;j++)for(let i=0;i<24;i++){
          line(g,...cell(j,i),...cell(j+1,i),units[j+1][i]>units[j][i]?red:cream,.23)
        }
      }else{
        bundle(route.stem,0,19)
        bundle(route.branch,1,24)
      }
      for(let j=0;j<3;j++){
        const peak=clock===null?0:Math.exp(-(((clock-peaks[j])/.115)**2))
        const mean=units[j].reduce((s,v)=>s+Math.abs(v),0)/units[j].length
        units[j].forEach((value,k)=>{
          const [x,y]=cell(j,k), hue=value>0?red:cream
          const f=Math.tanh(Math.abs(value)/(1.7*mean+1e-9))
          const power=Math.min(1,.16+.77*f+peak*.5)
          if(j===1&&!pre){
            const w=(4+(28+17*peak)*f)*Math.sign(value)
            line(g,x,y,x+w,y,hue,power,6)
            return
          }
          g.globalAlpha=1
          g.fillStyle='#221b1e';g.fillRect(x-8,y-11,16,22)
          g.globalAlpha=power;g.fillStyle=hue
          const h=3+8*f
          g.fillRect(x-8,y-h,16,2*h)
          if(manual&&comparison){
            const prev=j===0?comparison.state.activity[0][selected*48+k]:
              comparison.state.activity[1][19*48+k]
            const d=Math.tanh(3*(value-prev))
            if(Math.abs(d)>.005)line(g,x-8,y+13,x-8+16*Math.abs(d),y+13,d>0?red:cream,.99,2)
          }
        })
      }
      if(!pre){
        for(let j=1;j<3;j++)line(g,218,34.5+80*j,302,34.5+80*j,cream,.23)
        line(g,260,35,260,276,cream,.51,1.2)
      }
      label(g,49,309,pre?'24':'48')
      label(g,pre?244:228,309,pre?'24':'3 × 8')
      label(g,440,309,pre?'24':'48')
    }
    if(folding())iris()
    else if(head)heatmap()
    else network()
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
    clock:()=>$('v').currentTime,
    show(on){shown=on;lastTick=-Infinity;last=-1;if(on){step(this.clock());readout();paint()}},
    get reading(){
      if(!shown||isPre())return null
      const key=focus()
      return {query:19,key,checkpoint:manual?null:depth,raw:state.stay,masked:gate,
              mode:folding()?'folds':head?'attention':'route',head:head||null,
              attention:trace().attention.map(p=>p[key]),blade,termKey:17,term:trace().pairs[blade][17]}
    },
    get active(){return shown},
    get manual(){return manual},
    // Pin the same coordinate pair as the central press without changing its weights.
    leaf(i){
      if(!shown||isPre())return
      mode='folds';head=0
      chooseBlade(Math.max(0,Math.min(11,i|0)))
    },
    clear(){$('sync').click()}
  }
})()
