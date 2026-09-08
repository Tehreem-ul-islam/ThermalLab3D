// Reproducible comparisons. No fitting to analytical target values.
const T=require('./physics'),fs=require('node:fs'),path=require('node:path')
const c=T.defaults
function save(name,rows){
  const keys=Object.keys(rows[0])
  fs.writeFileSync(path.join(__dirname,name+'.csv'),[keys.join(','),...rows.map(row=>keys.map(k=>row[k]).join(','))].join('\n')+'\n')
}
const sweep=[],sensors=[]
for(const width of [8,16,24]) for(const adaptive of [false,true]){
  const {net,rms}=T.train(width,adaptive)
  for(const shape of ['offset','focus','sine'])for(const duration of [5,30,60]){
    const config={...c,shape,duration}
    const {rmse,max,fluxRMSE,fdRMSE}=T.validate(config,net,12)
    sweep.push({width,adaptive,shape,duration_s:duration,residualRMS:rms,rmse_K:rmse,
      max_K:max,fluxRMSE_W_m2:fluxRMSE,fdRMSE_K:fdRMSE,balance_W:T.balance(config,net,duration).imbalance})
  }
}
save('benchmark',sweep)
const {net}=T.train()
for(const fraction of [.1,.25,.4,.5]) for(const noise of [0,.05,.5,1]){
  const p=c.L.map(l=>l*fraction)
  const rows=Array.from({length:15},(_,i)=>{
    const t=c.duration*(i+1)/15
    return [t,T.field(c,null,t)(...p).T+noise*Math.sin(13.7*i)]
  })
  const {k,rmse}=T.infer(c,net,p,rows)
  sensors.push({fraction,noise_K:noise,true_k:c.k,estimated_k:k,relative_error_pct:100*Math.abs(k-c.k)/c.k,rmse_K:rmse})
}
save('inverse-study',sensors)
for(const width of [8,16,24])for(const adaptive of [false,true]){
  const rows=sweep.filter(r=>r.width===width&&r.adaptive===adaptive)
  console.log({width,adaptive,meanRMSE:rows.reduce((a,r)=>a+r.rmse_K,0)/rows.length,worstMax:Math.max(...rows.map(r=>r.max_K))})
}

const F=require('./fluids'),duct=F.defaults,model=F.momentum(duct.W,duct.H)
const runs=[]
for(const [name,fluid] of Object.entries(F.fluids)){
  for(const bc of ['jacket','load'])for(const n of [12,20,32]){
    // Air has much lower heat capacity per volume. Use a smaller load.
    const speed=name==='Air'?1.5:.08,load=name==='Air'?0.2:10
    const cfg={...duct,...fluid,name,bc,speed,load,n,steps:n*4}
    const r=F.channel(cfg,model)
    runs.push({name,bc,n,steps:cfg.steps,speed_m_s:speed,load_W:bc==='load'?load:'',
      Re:r.Re,Pe:r.Pe,outlet_C:r.outlet,power_W:r.power,pressure_Pa:r.pressure,
      ref_Pa:r.exact,error_pct:100*Math.abs(r.pressure/r.exact-1),balance_W:r.imbalance,
      peak_bottom_C:Math.max(...r.surface.slice(1)),pump_W:r.pump})
  }
}
save('channel-study',runs)
const channel=F.channel(duct,model)
const comparison=[]
for(const counter of [true,false])for(const area of [.01,.025,.05,.09,.12,.2]){
  const setup={hot:channel.outlet,cold:10,Ch:channel.C,Cc:.015*4180,U:450,area,counter}
  const r=F.exchanger(setup)
  comparison.push({counter,area_m2:area,hot_out_C:r.ho,cold_out_C:r.co,
    recovered_W:r.duty,effectiveness:r.effectiveness,required_m2_to_16C:F.size(setup,16)})
}
save('exchanger-study',comparison)
