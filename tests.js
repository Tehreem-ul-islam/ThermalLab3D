const test=require('node:test')
const assert=require('node:assert/strict')
const T=require('./physics')
const c=T.defaults,{net,rms}=T.train()
const p=c.L.map(x=>.4*x)
function near(x,y,tol){assert.ok(Math.abs(x-y)<tol,`${x} differs from ${y}`)}
test('hard initial and six wall conditions',()=>{
  near(T.field(c,net,0)(...p).T,c.wall+c.rise*Math.sin(.4*Math.PI)**3,1e-10)
  for(let i=0;i<3;i++) for(const edge of [0,c.L[i]]){
    const q=p.slice()
    q[i]=edge
    near(T.field(c,net,30)(...q).T,c.wall,1e-10)
  }
})
test('network residual and analytic parameter Jacobian',()=>{
  assert.ok(rms<.001)
  const z=.6,eps=1e-6,{f,r,jac}=T.evaluate(net,z,true)
  near(r,f+(T.evaluate(net,z+eps).f-T.evaluate(net,z-eps).f)/(2*eps),1e-7)
  jac.forEach((d,i)=>{
    const copy=net.map(row=>row.slice())
    copy[Math.floor(i/3)][i%3]+=eps
    const upper=T.evaluate(copy,z).r
    copy[Math.floor(i/3)][i%3]-=2*eps
    near(d,(upper-T.evaluate(copy,z).r)/(2*eps),1e-7)
  })
})
test('all flux components match numerical temperature gradients',()=>{
  const field=T.field(c,net,20),v=field(...p)
  for(let i=0;i<3;i++){
    const q=p.slice(),dx=1e-7
    q[i]+=dx
    const a=field(...q).T
    q[i]-=2*dx
    near([v.qx,v.qy,v.qz][i],-c.k*(a-field(...q).T)/(2*dx),1e-4)
  }
})
test('independent finite differences converge for three heat sources',()=>{
  for(const shape of ['focus','offset','sine']){
    const config={...c,shape},coarse=T.validate(config,net,8),fine=T.validate(config,net,16)
    assert.ok(fine.fdRMSE<coarse.fdRMSE)
    assert.ok(fine.rmse<.01)
  }
})
test('whole-block power conservation and stored energy derivative',()=>{
  const B=t=>T.balance(c,net,t)
  near(B(27).imbalance,0,.2)
  near(B(27).storage,(B(27.001).energy-B(26.999).energy)/.002,.001)
  near(B(27).input,c.power*c.L.reduce((x,y)=>x*2*y/Math.PI,1),1e-9)
})
test('zero load and uniform initial temperature remain uniform',()=>{
  const config={...c,rise:0,power:0}
  assert.equal(T.field(config,net,99)(...p).T,c.wall)
  assert.equal(T.field(config,net,99)(...p).flux,0)
})
test('recover unknown conductivity and reject insensitive probes',()=>{
  const rows=[1,10,30,60].map(t=>[t,T.field(c,null,t)(...p).T])
  near(T.infer({...c,k:300},net,p,rows).k,c.k,.02)
  assert.throws(()=>T.infer(c,net,[0,0,0],rows))
})
test('skip oversized explicit simulations',()=>{
  assert.equal(T.finite({...c,duration:86400},20),null)
})

const F=require('./fluids'),fc=F.defaults,momentum=F.momentum(fc.W,fc.H)
test('duct network enforces no slip and symmetry',()=>{
  for(const v of [-1,-.65,0,.3,1]){
    near(momentum.predict(v,1),0,1e-13)
    near(momentum.predict(-1,v),0,1e-13)
    near(momentum.predict(v,.6),momentum.predict(-v,-.6),1e-12)
  }
  assert.ok(momentum.rms<.05)
})
test('mass flow, energy, pressure and bounded jacket temperature',()=>{
  const r=F.channel(fc,momentum)
  near(r.vel.reduce((a,b)=>a+b)/r.vel.length,fc.speed,1e-12)
  near(r.imbalance,0,1e-8)
  near(r.pressure/r.exact,1,.005)
  assert.ok(r.min>=fc.inlet-1e-8&&r.max<fc.wall&&r.power>0)
  const cooler=F.channel({...fc,wall:5},momentum)
  assert.ok(cooler.power<0&&cooler.min>5&&cooler.max<=fc.inlet+1e-8)
})
test('imposed power from a solid snapshot equals fluid enthalpy gain',()=>{
  const load=T.balance(c,net,27).out
  const r=F.channel({...fc,load,bc:'load'},momentum)
  near(r.power,load,1e-8)
  near(r.outlet,fc.inlet+load/r.C,1e-9)
})
test('zero driving temperature gives zero heat transfer',()=>{
  near(F.channel({...fc,wall:fc.inlet},momentum).power,0,1e-8)
})
test('pressure converges to the series solution and outlet stabilizes',()=>{
  const [a,b,d]=[12,20,32].map(n=>F.channel({...fc,n,steps:4*n},momentum))
  assert.ok(Math.abs(d.pressure-d.exact)<Math.abs(b.pressure-b.exact))
  assert.ok(Math.abs(d.outlet-b.outlet)<Math.abs(b.outlet-a.outlet))
})
test('both exchanger arrangements conserve heat and recover their area',()=>{
  for(const counter of [true,false])for(const Cc of [20,50,100]){
    const setup={hot:70,cold:15,Ch:50,Cc,U:350,area:.065,counter}
    const r=F.exchanger(setup)
    near((70-r.ho)*50,(r.co-15)*Cc,1e-9)
    near(F.size(setup,r.ho),setup.area,1e-10)
    near(r.profiles[0][2],counter?r.co:15,1e-9)
    near(r.profiles[100][2],counter?15:r.co,1e-9)
    near(r.profiles[100][1],r.ho,1e-9)
    assert.equal(F.size(setup,10),null)
    assert.ok(r.profiles.every(([x,h,c])=>h>c))
  }
})
test('parallel channels preserve the full solid load',()=>{
  const power=T.balance(c,net,27).out
  const r=F.channel({...fc,bc:'load',load:power/16},momentum)
  near(r.power*16,power,1e-7)
  near(r.outlet,22.484,.001)
})
