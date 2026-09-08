// SI units throughout. The same code runs in Node for experiments and in the browser.
const Thermal = (() => {
  const pi = Math.PI
  const defaults = {L:[0.12,0.09,0.08], k:45, rho:7850, cp:470,
    wall:20, rise:60, power:4e6, shape:'offset', duration:60, width:16, adaptive:true}

  // One-hidden-layer tanh network. u maps [0,infinity) to [0,1).
  // Hard trial function f=(1-u)*(1+NN(u)-NN(0)).
  function evaluate(net,z,gradient=false) {
    const v=1/(1+z), u=z*v
    let h=1, dh=0
    const jac=[]
    for (const [w,a,b] of net) {
      const t=Math.tanh(a*u+b), t0=Math.tanh(b)
      const d=1-t*t, base=t-t0
      h+=w*base
      dh+=w*a*d
      // Residual r = v*u*h + v^3*dh/du. Jacobian w.r.t. (w,a,b).
      if(gradient) jac.push(
        v*u*base+v**3*a*d,
        w*(v*u*u*d+v**3*d*(1-2*t*a*u)),
        w*(v*u*(d-1+t0*t0)-2*v**3*a*t*d))
    }
    return {f:v*h,r:v*u*h+v**3*dh,jac}
  }

  // Cholesky solve of the damped Gauss-Newton system.
  function solve(A,b) {
    const n=b.length
    for(let i=0;i<n;i++) {
      for(let j=0;j<=i;j++) {
        let x=A[i][j]
        for(let k=0;k<j;k++) x-=A[i][k]*A[j][k]
        A[i][j]=i===j?Math.sqrt(x):x/A[j][j]
      }
      for(let j=0;j<i;j++) b[i]-=A[i][j]*b[j]
      b[i]/=A[i][i]
    }
    for(let i=n-1;i>=0;i--) {
      for(let j=i+1;j<n;j++) b[i]-=A[j][i]*b[j]
      b[i]/=A[i][i]
    }
    return b
  }

  function train(width=16,adaptive=true) {
    let net=Array.from({length:width},(_,i)=>{
      const a=2+4*((i*7)%11)/10
      return [0,a,-a*(i+.5)/width]
    })
    const samples=n=>Array.from({length:n},(_,i)=>i/(n-i))
    const points=samples(96), pool=samples(511)
    const loss=model=>points.reduce((s,z)=>s+evaluate(model,z).r**2,0)/points.length
    const history=[loss(net)], n=3*width
    let damping=1e-5
    for(let step=0;step<120;step++) {
      if(step===55) {
        const extra=adaptive?pool.map(z=>[z,Math.abs(evaluate(net,z).r)])
          .sort((a,b)=>b[1]-a[1]).slice(0,32).map(p=>p[0]):
          Array.from({length:32},(_,i)=>(i+.5)/(31.5-i))
        points.push(...extra)
      }
      const A=Array.from({length:n},()=>new Float64Array(n)), b=new Float64Array(n)
      for(const z of points) {
        const {r,jac}=evaluate(net,z,true)
        for(let i=0;i<n;i++) {
          b[i]-=jac[i]*r
          for(let j=0;j<=i;j++) A[i][j]+=jac[i]*jac[j]
        }
      }
      for(let i=0;i<n;i++) A[i][i]+=damping
      const delta=solve(A,b)
      const candidate=net.map((row,i)=>row.map((x,j)=>x+delta[3*i+j]))
      if(loss(candidate)<loss(net)) {
        net=candidate
        damping=Math.max(1e-14,damping*.4)
      } else damping*=8
      history.push(loss(net))
    }
    const held=Array.from({length:500},(_,i)=>evaluate(net,(i+.5)/(499.5-i)).r)
    return {net,history,rms:Math.sqrt(held.reduce((s,r)=>s+r*r,0)/held.length)}
  }

  function modes(c) {
    const basis=c.shape==='focus'?[[1,.75],[3,-.25]]:
      c.shape==='offset'?[[1,1],[2,.4]]:[[1,1]]
    const out=[]
    for(const [i,a] of basis) for(const [j,b] of basis) for(const [l,d] of basis) {
      const wave=[i,j,l].map((x,p)=>x*pi/c.L[p])
      const lambda=c.k/(c.rho*c.cp)*wave.reduce((s,x)=>s+x*x,0)
      out.push({wave,lambda,initial:i+j+l===3?c.rise:0,source:c.power*a*b*d})
    }
    return out
  }

  function field(c,net,time) {
    const terms=modes(c).map(m=>{
      const steady=m.source/(c.rho*c.cp*m.lambda)
      const z=m.lambda*time
      const {f,r}=net?evaluate(net,z):{f:Math.exp(-z),r:0}
      return {...m,amp:steady+(m.initial-steady)*f,
        residual:(m.initial-steady)*m.lambda*r}
    })
    return (x,y,z)=>{
      let T=c.wall,qx=0,qy=0,qz=0,R=0,Q=0
      for(const m of terms) {
        const [a,b,d]=m.wave, sx=Math.sin(a*x),sy=Math.sin(b*y),sz=Math.sin(d*z)
        const phi=sx*sy*sz, scale=-c.k*m.amp
        T+=m.amp*phi
        qx+=scale*a*Math.cos(a*x)*sy*sz
        qy+=scale*b*sx*Math.cos(b*y)*sz
        qz+=scale*d*sx*sy*Math.cos(d*z)
        R+=m.residual*phi
        Q+=m.source*phi
      }
      return {T,qx,qy,qz,R,Q,flux:Math.hypot(qx,qy,qz)}
    }
  }

  // Integrate modal temperature over volume and Fourier flux over all six faces.
  function balance(c,net,time) {
    let energy=0,input=0,out=0,storage=0
    const capacity=c.rho*c.cp
    for(const m of modes(c)) {
      const integrals=m.wave.map((w,i)=>(1-Math.cos(w*c.L[i]))/w)
      const volume=integrals.reduce((a,b)=>a*b)
      const steady=m.source/(capacity*m.lambda)
      const {f,r}=evaluate(net,m.lambda*time)
      const amp=steady+(m.initial-steady)*f
      energy+=capacity*amp*volume
      input+=m.source*volume
      storage+=capacity*volume*(m.initial-steady)*m.lambda*(r-f)
      m.wave.forEach((w,i)=>{
        out+=c.k*amp*w*(1-Math.cos(w*c.L[i]))*integrals[(i+1)%3]*integrals[(i+2)%3]
      })
    }
    return {energy,input,out,storage,imbalance:storage+out-input}
  }

  // Independent seven-point finite differences and forward Euler, zero excess on walls.
  function finite(c,N) {
    const n=N+1, strides=[n*n,n,1], size=n**3
    const rates=c.L.map(l=>c.k/(c.rho*c.cp)*(N/l)**2)
    const steps=Math.max(1,Math.ceil(c.duration*rates.reduce((a,b)=>a+b)/.45))
    if(steps*N**3>6e7) return null
    const dt=c.duration/steps, [a,b,d]=rates.map(v=>v*dt)
    let U=new Float64Array(size), V=U.slice(), S=U.slice()
    const shape=x=>c.shape==='focus'?Math.sin(x)**3:
      Math.sin(x)*(c.shape==='offset'?1+.8*Math.cos(x):1)
    for(let i=1;i<N;i++) for(let j=1;j<N;j++) for(let k=1;k<N;k++) {
      const p=i*n*n+j*n+k,x=i*pi/N,y=j*pi/N,z=k*pi/N
      U[p]=c.rise*Math.sin(x)*Math.sin(y)*Math.sin(z)
      S[p]=dt*c.power*shape(x)*shape(y)*shape(z)/(c.rho*c.cp)
    }
    const mid=1-2*(a+b+d)
    for(let step=0;step<steps;step++) {
      for(let i=1;i<N;i++) for(let j=1;j<N;j++) {
        let p=i*n*n+j*n+1
        for(let k=1;k<N;k++,p++) V[p]=mid*U[p]+S[p]+a*(U[p-n*n]+U[p+n*n])+
          b*(U[p-n]+U[p+n])+d*(U[p-1]+U[p+1])
      }
      ;[U,V]=[V,U]
    }
    return {steps,at:(i,j,k)=>U[i*strides[0]+j*n+k]+c.wall}
  }

  function validate(c,net,N=12) {
    const fd=finite(c,N), exact=field(c,null,c.duration), predict=field(c,net,c.duration)
    let mse=0,fdm=0,max=0,flux=0,count=0
    for(let i=1;i<N;i++) for(let j=1;j<N;j++) for(let k=1;k<N;k++) {
      const p=[i,j,k].map((v,a)=>v*c.L[a]/N), ref=exact(...p), val=predict(...p)
      const error=Math.abs(val.T-ref.T)
      mse+=error**2
      flux+=(val.qx-ref.qx)**2+(val.qy-ref.qy)**2+(val.qz-ref.qz)**2
      max=Math.max(max,error)
      if(fd) fdm+=(fd.at(i,j,k)-ref.T)**2
      count++
    }
    return {N,count,rmse:Math.sqrt(mse/count),max,fluxRMSE:Math.sqrt(flux/count),
      fdRMSE:fd?Math.sqrt(fdm/count):null,steps:fd?.steps}
  }

  // Bounded scalar least squares for conductivity from a fixed sensor.
  function infer(c,net,p,rows) {
    const mse=k=>rows.reduce((s,[time,T])=>s+(field({...c,k},net,time)(...p).T-T)**2,0)/rows.length
    let lo=.1,hi=500
    if(Math.abs(mse(lo)-mse(hi))<1e-10 && Math.abs(mse(lo)-mse(20))<1e-10)
      throw Error('Sensor has no sensitivity. Choose an interior point and positive times.')
    // Bracket the best sampled minimum before local refinement.
    const grid=Array.from({length:81},(_,i)=>lo*(hi/lo)**(i/80))
    const errors=grid.map(mse)
    const best=errors.indexOf(Math.min(...errors))
    lo=grid[Math.max(0,best-1)]
    hi=grid[Math.min(80,best+1)]
    for(let i=0;i<60;i++) {
      const a=(2*lo+hi)/3,b=(lo+2*hi)/3
      if(mse(a)<mse(b)) hi=b
      else lo=a
    }
    const k=(lo+hi)/2
    return {k,rmse:Math.sqrt(mse(k))}
  }
  return {solve,defaults,balance,evaluate,train,modes,field,finite,validate,infer}
})()
if(typeof module!=='undefined') module.exports=Thermal
