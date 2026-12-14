/* The 9,992-weight causal gesture decoder in the projection booth.
 * Computation and backpropagation use typed arrays. No service, persistent storage
 * or external runtime. The film and the in-memory counterfactual never share state.
 */
'use strict'
;(() => {
  const unpack = text => {
    const bytes = Uint8Array.from(atob(text), ch=>ch.charCodeAt(0))
    return new Float32Array(bytes.buffer)
  }
  const {ids,freq,learningRates} = networkData
  const archive = unpack(networkData.weights)
  const snapshots = unpack(networkData.trajectory)
  const probe = unpack(networkData.probe)
  const training = unpack(networkData.training)
  const arr = n => new Float64Array(n)
  const load = n => {
    if(!Number.isInteger(n)||n<0||n>6) throw new Error('Unknown checkpoint')
    return Float64Array.from(archive.subarray(n*9992,(n+1)*9992))
  }
  function gaussian(x) {
    // Standard normal CDF, using an even rational approximation of the tail.
    const z = Math.abs(x)
    if(z>9) return x<0 ? 0:1
    let q=0
    if (z < 7.07106781186547) {
      const p=((((((.0352624965998911*z+.700383064443688)*z+6.37396220353165)*z+33.912866078383)*z+112.079291497871)*z+221.213596169931)*z+220.206867912376)
      const r=(((((((.0883883476483184*z+1.75566716318264)*z+16.064177579207)*z+86.7807322029461)*z+296.564248779674)*z+637.333633378831)*z+793.826512519948)*z+440.413735824752)
      q = Math.exp(-.5*z*z)*p/r
    }else q = Math.exp(-.5*z*z)/Math.sqrt(2*Math.PI)/(z+1/(z+2/(z+3/(z+4/(z+.65)))))
    return x<0 ? q:1-q
  }
  function run(weights, sequence=ids, target=null){
    const n=sequence.length, training=target!==null
    if (n<1||n>20||sequence.some(a=>!Number.isInteger(a)||a<0||a>7)) throw new RangeError('Invalid token')
    if(weights.length!==9992) throw new RangeError('Invalid weight count')
    if(training&&target!==6&&target!==7) throw new RangeError('Expected STAY or LEAVE')
    const w=weights, dw=training?arr(w.length):null
    const value=(d)=>({d,x:arr(n*d),g:training?arr(n*d):null})
    const tape=[], modes=[], hidden=[], activity=[]
    let cursor=8*24
    const embeddings=value(24)
    sequence.forEach((token,i)=>embeddings.x.set(w.subarray(token*24,token*24+24),24*i))
    const save=fn=>{if(training)tape.push(fn)}
    function add(a,b){
      const y=value(a.d)
      for(let i=0;i<a.x.length;i++) y.x[i]=a.x[i]+b.x[i]
      save(()=>{
        for(let i=0;i<y.x.length;i++){
          a.g[i]+=y.g[i]; b.g[i]+=y.g[i]
        }
      })
      return y
    }
    function norm(a){
      const d=a.d, offset=cursor, beta=offset+d
      cursor+=2*d
      const y=value(d), xhat=arr(n*d), inv=arr(n)
      for(let i=0;i<n;i++){
        const k=i*d
        let mu=0,v=0
        for(let j=0;j<d;j++) mu+=a.x[k+j]
        mu/=d
        for(let j=0;j<d;j++) v+=(a.x[k+j]-mu)**2
        inv[i]=1/Math.sqrt(v/d+1.e-5)
        for(let j=0;j<d;j++){
          xhat[k+j]=(a.x[k+j]-mu)*inv[i]
          y.x[k+j]=xhat[k+j]*w[offset+j]+w[beta+j]
        }
      }
      save(()=>{
        for(let i=0;i<n;i++){
          const k=i*d
          let sum=0, c=0
          for(let j=0;j<d;j++){
            const grad=y.g[k+j]
            sum+=w[offset+j]*grad
            c+=w[offset+j]*grad*xhat[k+j]
            dw[offset+j]+=grad*xhat[k+j]; dw[beta+j]+=grad
          }
          for(let j=0;j<d;j++) a.g[k+j]+=inv[i]*(w[offset+j]*y.g[k+j]-(sum+xhat[k+j]*c)/d)
        }
      })
      return y
    }
    function linear(a,out,bias){
      const y=value(out),d=a.d,weight=cursor,b=cursor+d*out
      cursor=b+(bias?out:0)
      for(let i=0;i<n;i++){
        for(let j=0;j<out;j++){
          let v=bias?w[b+j]:0
          const off=weight+j*d
          for(let k=0;k<d;k++) v+=w[off+k]*a.x[i*d+k]
          y.x[i*out+j]=v
        }
      }
      save(()=>{
        for(let i=0;i<n;i++)for(let j=0;j<out;j++){
          const grad=y.g[i*out+j],off=weight+j*d
          if(bias) dw[b+j]+=grad
          for(let k=0;k<d;k++){
            a.g[i*d+k]+=w[off+k]*grad
            dw[off+k]+=a.x[i*d+k]*grad
          }
        }
      })
      return y
    }
    function activate(a){
      const y=value(a.d),phi=arr(y.x.length)
      for(let i=0;i<y.x.length;i++){
        phi[i]=gaussian(a.x[i])
        y.x[i]=a.x[i]*phi[i]
      }
      save(()=>{
        for(let j=0;j<y.x.length;j++){
          const x=a.x[j]
          a.g[j]+=y.g[j]*(phi[j]+x*Math.exp(-.5*x*x)/Math.sqrt(2*Math.PI))
        }
      })
      return y
    }
    function rotary(a){
      const y=value(72)
      function rotate(from,to,inverse){
        for(let i=0;i<n;i++){
          for(let k=0;k<48;k+=2){
            const index=i*72+k, theta=i*freq[(k%8)>>1]
            const c=Math.cos(theta),s=Math.sin(theta)*(inverse?-1:1)
            to[index]+=c*from[index]-s*from[index+1]
            to[index+1]+=s*from[index]+c*from[index+1]
          }
          for(let k=48;k<72;k++) to[i*72+k]+=from[i*72+k]
        }
      }
      rotate(a.x,y.x,false)
      save(()=>rotate(y.g,a.g,true))
      return y
    }
    function attend(qkv){
      const y=value(24),p=arr(3*n*n),scale=1/Math.sqrt(8)
      const a=qkv.x
      for(let h=0;h<3;h++)for(let i=0;i<n;i++){
        const qi=72*i+h*8,k0=24+h*8,out=i*24+h*8,row=(h*n+i)*n
        let max=-Infinity,total=0
        for(let j=0;j<=i;j++){
          let v=0
          for(let k=0;k<8;k++)v+=a[qi+k]*a[72*j+k0+k]
          p[row+j]=v*scale
          max=Math.max(max,p[row+j])
        }
        for(let j=0;j<=i;j++)total+=p[row+j]=Math.exp(p[row+j]-max)
        for(let j=0;j<=i;j++){
          const alpha=p[row+j]/=total
          for(let k=0;k<8;k++)y.x[out+k]+=alpha*a[72*j+k0+24+k]
        }
      }
      modes.push(p)
      save(()=>{
        const da=qkv.g
        for(let h=0;h<3;h++)for(let i=0;i<n;i++){
          const qi=72*i+h*8,out=i*24+h*8,row=(h*n+i)*n
          for(let j=0;j<=i;j++){
            const ki=72*j+24+h*8,vi=ki+24
            let v=0
            for(let k=0;k<8;k++){
              da[vi+k]+=y.g[out+k]*p[row+j]
              v+=y.g[out+k]*(a[vi+k]-y.x[out+k])
            }
            const ds=scale*v*p[row+j]
            for(let k=0;k<8;k++){
              da[qi+k]+=ds*a[ki+k]
              da[ki+k]+=ds*a[qi+k]
            }
          }
        }
      })
      return y
    }
    function layer(x){
      const h=linear(attend(rotary(linear(norm(x),72,false))),24,false)
      const z=add(x,h)
      const inner=activate(linear(norm(z),48,true))
      const y=add(z,linear(inner,24,true))
      hidden.push(h.x,y.x)
      activity.push(inner.x)
      return y
    }
    hidden.push(embeddings.x)
    const logits=linear(norm(layer(layer(embeddings))),8,true)
    if(cursor!==9992)throw new Error('Weight cursor mismatch')
    const output=Array.from({length:n},(_,i)=>{
      const a=logits.x.subarray(i*8,i*8+8)
      const max=Math.max(...a)
      const p=a.map(x=>Math.exp(x-max))
      const norm=p.reduce((s,x)=>s+x,0)
      return p.map(x=>x/norm)
    })
    const i=n*8-2
    const stay=1/(1+Math.exp(logits.x[i+1]-logits.x[i]))
    const answer={output,stay,modes,hidden,activity,logits:logits.x}
    if(training){
      const loss=-Math.log(Math.max(1.e-14,target===6?stay:1-stay))
      logits.g[i]=stay-(target===6?1:0)
      logits.g[i+1]=-logits.g[i]
      for(let k=tape.length-1;k>=0;k--)tape[k]()
      for(let k=0;k<n;k++)for(let j=0;j<24;j++)dw[sequence[k]*24+j]+=embeddings.g[24*k+j]
      const norm=Math.sqrt(dw.reduce((r,x)=>r+x*x,0))
      Object.assign(answer,{loss,norm,dw})
    }
    return answer
  }
  function learn(weights,sequence,target,index){
    const {loss,norm,dw}=run(weights,sequence,target)
    const rate=learningRates[Math.min(index,learningRates.length-1)]
    const coefficient=rate/Math.max(1,norm+1e-6)
    const next=weights.map((v,i)=>v-coefficient*dw[i])
    return {weights:next,norm,loss,rate}
  }
  function sample(weights,seq){
    const {output}=run(weights,seq)
    const p=output[output.length-1]
    const idx=p.indexOf(Math.max(...p))
    return {seq:[...seq,idx].slice(-20),idx,p}
  }
  globalThis.gestureNet={load,run,learn,sample,ids:[...ids],snapshots,training,probe}
})()
