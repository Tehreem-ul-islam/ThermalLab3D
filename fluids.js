// Fully developed rectangular-duct momentum and marching thermal transport, SI.
const Fluids=(()=>{
  const {solve}=typeof module==='undefined'?Thermal:require('./physics')
  const fluids={
    Water:{rho:997,cp:4180,k:.6,mu:.00089},
    Air:{rho:1.18,cp:1006,k:.026,mu:.0000185},
    'Light oil':{rho:850,cp:2000,k:.13,mu:.032},
    'Glycol blend':{rho:1060,cp:3400,k:.39,mu:.0037}
  }
  const defaults={...fluids.Water,name:'Water',W:.012,H:.008,L:.6,speed:.08,
    inlet:20,wall:65,wallK:16,thickness:.001,h:850,load:60,bc:'jacket',n:20,steps:80}

  // Extreme learning machine with symmetric features and exact no-slip factors.
  // Fit -H² Laplacian(phi) = 1 by linear least squares on interior points.
  function momentum(W,H){
    const ratio=(H/W)**2
    const features=[[0,0,1]]
    for(let i=1;i<=64;i++){
      const a=1+(i*17%23)/5,b=1+(i*31%29)/6
      features.push([a,i%2?b:-b,-a*((i*13)%37)/37-(i%2?b:-b)*((i*7)%31)/31])
    }
    function basis(y,z,residual){
      const x=y*y,t=z*z,P=(1-x)*(1-t)
      return features.map(([a,b,c])=>{
        const f=Math.tanh(a*x+b*t+c),d=1-f*f
        if(!residual)return P*f
        function second(u,v,m){
          const first=-(1-v)*f+P*m*d
          const next=-2*(1-v)*m*d-2*P*m*m*f*d
          return 2*first+4*u*next
        }
        return -4*(ratio*second(x,t,a)+second(t,x,b))
      })
    }
    const N=features.length,A=features.map(()=>new Float64Array(N)),B=new Float64Array(N)
    for(let i=0;i<28;i++)for(let j=0;j<28;j++){
      const row=basis((i+.5)/28,(j+.5)/28,true)
      for(let a=0;a<N;a++){
        B[a]+=row[a]
        for(let b=0;b<=a;b++)A[a][b]+=row[a]*row[b]
      }
    }
    for(let i=0;i<N;i++)A[i][i]+=1e-7
    const weights=Array.from(solve(A,B))
    const predict=(y,z,r=false)=>basis(y,z,r).reduce((sum,x,i)=>sum+x*weights[i],0)
    let mse=0
    for(let i=0;i<21;i++)for(let j=0;j<21;j++)
      mse+=(predict((i+.5)/21,(j+.5)/21,true)-1)**2
    return {predict,weights,rms:Math.sqrt(mse/441)}
  }

  // Mean speed for a unit pressure gradient from separation of variables.
  function reference(W,H){
    const a=Math.max(W,H),b=Math.min(W,H)
    let sum=0
    for(let m=1;m<160;m+=2)sum+=Math.tanh(m*Math.PI*a/(2*b))/m**5
    return b*b/12*(1-192*b*sum/(Math.PI**5*a))
  }

  // Lower triangle of a symmetric band matrix, stored by distance from diagonal.
  function factor(A,n){
    const N=A.length
    for(let i=0;i<N;i++)for(let j=Math.max(0,i-n);j<=i;j++){
      let v=A[i][i-j]
      for(let k=Math.max(0,i-n);k<j;k++)v-=A[i][i-k]*A[j][j-k]
      A[i][i-j]=i===j?Math.sqrt(v):v/A[j][0]
    }
    return b=>{
      for(let i=0;i<N;i++){
        for(let j=1;j<=Math.min(i,n);j++)b[i]-=A[i][j]*b[i-j]
        b[i]/=A[i][0]
      }
      for(let i=N-1;i>=0;i--){
        for(let j=1;j<=Math.min(N-1-i,n);j++)b[i]-=A[i+j][j]*b[i+j]
        b[i]/=A[i][0]
      }
      return b
    }
  }
  function channel(c,model=momentum(c.W,c.H)){
    const {W,H,L,n,steps,rho,cp,mu,k,speed}=c
    const dy=W/n,dz=H/n,dx=L/steps,size=n*n,D=2*W*H/(W+H)
    const vel=Array.from({length:size},(_,i)=>model.predict(2*(i%n+.5)/n-1,2*(Math.floor(i/n)+.5)/n-1))
    const mean=vel.reduce((a,b)=>a+b)/size
    if(Math.min(...vel)<=0||!Number.isFinite(mean))throw Error('Unresolved velocity profile. Use a less extreme aspect ratio.')
    const pressure=mu*L*speed/(mean*H*H),exact=mu*L*speed/reference(W,H)
    const flow=speed*W*H,mass=flow*rho,C=mass*cp
    const Re=rho*speed*D/mu,Pr=mu*cp/k
    const diag=vel.map((v,i)=>{
      vel[i]=v*speed/mean
      return vel[i]*rho*cp*dy*dz
    })
    const A=vel.map(()=>new Float64Array(n+1)),g=vel.map(()=>0),q=vel.map(()=>0)
    for(let i=0;i<size;i++){
      const y=i%n,z=Math.floor(i/n)
      A[i][0]=diag[i]
      function face(offset,inside,area,delta,bottom=false){
        if(inside){
          const conduct=k*area/delta
          A[i][0]+=conduct
          if(offset<0)A[i][-offset]=-conduct
        }else if(c.bc==='jacket'){
          g[i]+=area/(delta/(2*k)+c.thickness/c.wallK+1/c.h)
        }else if(bottom)q[i]=c.load*area/(W*L)
      }
      face(-1,y>0,dz*dx,dy)
      face(1,y<n-1,dz*dx,dy)
      face(-n,z>0,dy*dx,dz,true)
      face(n,z<n-1,dy*dx,dz)
      A[i][0]+=g[i]
    }
    const step=factor(A,n)
    const T=[vel.map(()=>c.inlet)],bulk=[c.inlet],heat=[0],surface=[c.inlet]
    let min=c.inlet,max=c.inlet
    for(let s=1;s<=steps;s++){
      const current=step(T[s-1].map((v,i)=>diag[i]*v+g[i]*c.wall+q[i]))
      T.push(current)
      bulk.push(current.reduce((sum,t,i)=>sum+t*diag[i],0)/C)
      heat.push(heat[s-1]+current.reduce((sum,t,i)=>sum+g[i]*(c.wall-t)+q[i],0))
      min=Math.min(min,...current)
      max=Math.max(max,...current)
      // Bottom outer wall, reconstructed from the local series resistance.
      const R=dz/(2*k)+c.thickness/c.wallK
      surface.push(Math.max(...current.slice(0,n).map(t=>t+R*(c.bc==='jacket'?(c.wall-t)/(R+1/c.h):c.load/(W*L)))))
    }
    const outlet=bulk[steps],power=C*(outlet-c.inlet)
    return {vel,T,bulk,surface,heat,min,max,pressure,exact,flow,mass,C,Re,Pr,Pe:Re*Pr,
      pump:pressure*flow,outlet,power,imbalance:power-heat[steps],D,
      friction:2*pressure*D/(rho*speed*speed*L),rms:model.rms,weights:model.weights}
  }

  function exchanger({hot,cold,Ch,Cc,U,area,counter}){
    const min=Math.min(Ch,Cc),ratio=min/Math.max(Ch,Cc),ntu=U*area/min
    const e=Math.exp(-ntu*(1-ratio))
    const effectiveness=counter?(Math.abs(1-ratio)<1e-8?ntu/(1+ntu):(1-e)/(1-ratio*e)):
      -Math.expm1(-ntu*(1+ratio))/(1+ratio)
    const duty=effectiveness*min*(hot-cold),ho=hot-duty/Ch,co=cold+duty/Cc
    // Integrate the coupled stream energy balances along the hot stream.
    const exponent=U*area*((counter?1:-1)/Cc-1/Ch)
    const profiles=Array.from({length:101},(_,i)=>{
      const x=i/100
      const fraction=Math.abs(exponent)<1e-8?x:exponent>50?
        Math.exp(exponent*(x-1))*(-Math.expm1(-exponent*x))/(-Math.expm1(-exponent)):
        Math.expm1(exponent*x)/Math.expm1(exponent)
      return [x,hot-duty*fraction/Ch,counter?co-duty*fraction/Cc:cold+duty*fraction/Cc]
    })
    return {ntu,effectiveness,duty,ho,co,profiles}
  }
  function size(config,target){
    const {hot,cold,Ch,Cc,U,counter}=config,min=Math.min(Ch,Cc),r=min/Math.max(Ch,Cc)
    const e=Ch*(hot-target)/(min*(hot-cold))
    if(e<0||e>=(counter?1:1/(1+r)))return null
    return min/U*(counter?(Math.abs(r-1)<1e-8?e/(1-e):Math.log((1-e*r)/(1-e))/(1-r)):
      -Math.log1p(-e*(1+r))/(1+r))
  }
  return {fluids,defaults,momentum,channel,reference,exchanger,size}
})()
if(typeof module!=='undefined')module.exports=Fluids
