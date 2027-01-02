// Optional local TensorFlow backend. Offline mode never sends the user's settings.
const deepUI=(()=>{
  const runPath='/api/runs'
  const terminal=['complete','cancelled','error']
  const fields=['L','k','rho','cp','wall','rise','power','shape','duration']
  const fmt=x=>Number(x).toPrecision(4)
  let key='',state,visible=false,connected=false,poll,requestID=0,cache
  for(const [id,label,v,min,max] of [
    ['depth','Hidden layers',3,2,6],['units','Layer width',32,8,128],
    ['points','Batch points',256,32,4096],['seed','Seed',42,0,2147483647],
    ['adam','Adam steps',200,1,5000],['lbfgs','L-BFGS steps',30,0,300]
  ]){
    input(['adam','lbfgs'].includes(id)?'optFields':'netFields',id,label,v,min,max)
    $(id).step='1'
  }
  function setup(){
    const heat=$('problem').value==='heat'
    $('nuLabel').hidden=$('nu').disabled=heat
    $('deepSetup').textContent=heat?
      'Uses the last solved Simulator settings. '+c.material+' · '+c.L.map(l=>+(l*1000).toFixed(2)).join(' × ')+' mm · '+c.duration+' s · '+c.shape:
      'Periodic ABC vortex on [0, 2π]³, t = 0–1. This benchmark runs separately from the Fluids duct.'
    if(!state)$('deepMethod').textContent=heat?
      'Predict temperature directly from x, y, z and time with hard initial and wall conditions.':
      'Train velocity and pressure with three momentum equations, incompressibility and periodic boundaries.'
  }
  $('problem').onchange=setup
  async function api(path,body){
    const response=await fetch(path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})
    const data=await response.json()
    if(!response.ok)throw Error(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail))
    return data
  }
  const notice=e=>$('deepInfo').textContent=e.message||String(e)
  const url=()=>runPath+'/'+key
  function paint(id,values,low,high){
    const {ctx,w,h}=canvas(id),n=cache.n
    values.forEach((v,i)=>{
      ctx.fillStyle='rgb('+rgb((v-low)/(high-low||1)).map(Math.round).join(',')+')'
      ctx.fillRect(i%n*w/n,(n-1-Math.floor(i/n))*h/n,w/n+.5,h/n+.5)
    })
  }
  function maps(){
    if(!cache||!visible)return
    const index=num('component')
    const a=cache.predicted.map(v=>v[index]),b=cache.exact.map(v=>v[index])
    const err=a.map((v,i)=>Math.abs(v-b[i])),lo=Math.min(...a,...b),hi=Math.max(...a,...b)
    paint('predMap',a,lo,hi)
    paint('exactMap',b,lo,hi)
    paint('errMap',err,0,Math.max(...err))
    $('deepRange').textContent='Blue → red · Shared field range '+fmt(lo)+' to '+fmt(hi)+' · Error range 0 to '+fmt(Math.max(...err))
  }
  async function slice(){
    if(!key||!visible||!state?.saved_step)return
    const req=++requestID,t=num('timeDeep')/100,z=num('zDeep')/100
    const heat=state.config.problem==='heat',s=state.config.solid
    $('deepT').textContent=heat?fmt(t*s.duration)+' s':fmt(t)
    $('deepZ').textContent=heat?fmt(z*s.L[2]*1000)+' mm':fmt(z*2*Math.PI)
    try{
      const data=await api(url()+'/section?time='+t+'&z='+z)
      if(req!==requestID)return
      cache=data
      maps()
    }catch(e){notice(e)}
  }
  $('zDeep').onchange=$('timeDeep').onchange=slice
  $('component').onchange=()=>{metrics();maps()}
  function metrics(){
    const m=state.metrics,i=num('component')
    const data=[['Parameters',state.parameters],['Time',state.elapsed+' s'],
      ['Last step loss',fmt(state.history.at(-1))],['Held-out RMSE',m?fmt(m.rmse[i])+(state.config.problem==='heat'?' K':''):'—']]
    $('deepMetrics').innerHTML=data.map(([name,val])=>'<div><small>'+name+'</small><b>'+val+'</b></div>').join('')
    $('deepResidual').textContent=m?'Held-out residual RMS · '+(state.config.problem==='heat'?'heat':'x, y, z momentum and divergence')+' · '+m.equation_rms.map(fmt).join(' / '):'Evaluating at the next checkpoint.'
  }
  function chart(){
    if(visible&&state?.history?.length>1)
      plot('deepLoss',state.history.map(x=>Math.log10(Math.max(x,1e-30))),state.history.length-1,'',
        state.history.length>state.config.adam?state.config.adam:null)
  }
  function display(){
    if(visible)$("save").hidden=false
    const cfg=state.config,heat=cfg.problem==='heat',s=cfg.solid
    const done=terminal.includes(state.phase)
    $('trainTitle').textContent=(heat?'Heat conduction':'Navier–Stokes')+' · '+state.phase
    $('deepMethod').textContent=cfg.depth+' layers × '+cfg.width+' units · '+cfg.points+' collocation points · '+
      (state.device||cfg.device).toUpperCase()+' · '+(heat?s.L.map(l=>+(l*1000).toFixed(2)).join(' × ')+' mm · '+s.shape+' · '+s.duration+' s':'Periodic ABC vortex · ν = '+cfg.viscosity)
    $('progress').max=cfg.adam+cfg.lbfgs
    $('progress').value=state.phase==='complete'?$('progress').max:state.step
    $('stepLabel').textContent='Step '+state.step+' of '+(cfg.adam+cfg.lbfgs)+(state.step<cfg.adam+cfg.lbfgs&&state.phase==='complete'?' · converged early':'')+(state.saved_step?' · Checkpoint '+state.saved_step:'')
    $('deepStart').disabled=!connected||!done
    $('deepStop').hidden=done
    $('runList').disabled=!done
    $('deepMetrics').hidden=$('trainChart').hidden=!state.history?.length
    $('weights').hidden=!state.saved_step
    $('weights').href=url()+'/weights'
    $('compare').hidden=!state.saved_step
    if(state.history?.length){metrics();chart()}
    if(state.error)notice(state.error)
  }
  async function refresh(){
    const selected=key
    clearTimeout(poll)
    try{
      const data=await api(url())
      if(selected!==key)return
      const changed=data.saved_step!==state?.saved_step
      if(!state){
        const labels=data.config.problem==='heat'?['Temperature · °C']:['Velocity x','Velocity y','Velocity z','Pressure']
        $('component').replaceChildren(...labels.map((v,i)=>new Option(v,i)))
      }
      state=data
      display()
      if(changed||!cache&&state.saved_step)await slice()
      if(selected===key&&visible&&!terminal.includes(state.phase))poll=setTimeout(refresh,650)
    }catch(e){notice(e);$('deepStart').disabled=false}
  }
  function select(id){
    key=id
    cache=state=null
    $('deepStart').disabled=true
    $('compare').hidden=$('trainChart').hidden=$('deepMetrics').hidden=$('weights').hidden=true
    requestID++
    $('runList').value=id
    $('deepInfo').textContent=id.startsWith('demo-')?'Viewing a saved CPU example. Train to apply the settings above.':''
    refresh()
  }
  $('runList').onchange=()=>select($('runList').value)
  $('deepForm').onsubmit=async e=>{
    e.preventDefault()
    $('deepStart').disabled=true
    try{
      const data=await api(runPath,{problem:$('problem').value,solid:Object.fromEntries(fields.map(f=>[f,c[f]])),
        viscosity:$('nu').disabled ? .1 : num('nu'),device:$('compute').value,seed:num('seed'),
        width:num('units'),depth:num('depth'),points:num('points'),adam:num('adam'),lbfgs:num('lbfgs')})
      $('runList').replaceChildren(new Option($('problem').value+' · '+data.id.slice(0,8),data.id),...
        Array.from($('runList').options).filter(o=>o.value))
      select(data.id)
    }catch(e){notice(e);$('deepStart').disabled=false}
  }
  $('deepStop').onclick=()=>api(url()+'/cancel',{}).catch(notice)
  const save=$('save').onclick
  $('save').onclick=()=>visible?state&&download('pinn-'+key+'.json',JSON.stringify(state,null,2),'application/json'):save()
  window.addEventListener('resize',()=>{chart();maps()})
  return async on=>{
    visible=on
    $('deepForm').hidden=$('deepPage').hidden=!on
    $('save').hidden=on&&!state
    clearTimeout(poll)
    if(!on)return
    setup()
    try{
      if(location.protocol==='file:')throw Error('Offline mode · Start FastAPI to train.')
      const device=await api('/api/device')
      connected=true
      $('deepOffline').hidden=true
      $('runtime').textContent='TensorFlow '+device.tensorflow+' · '+device.devices.join(' / ').toUpperCase()
      if($('compute').options.length===1)device.devices.forEach(d=>$('compute').add(new Option(d.toUpperCase(),d)))
      const list=await api(runPath)
      $('deepStart').disabled=false
      if(list.length){
        $('runList').replaceChildren(...list.reverse().map(r=>new Option(r.problem+' · '+(r.id.startsWith('demo-')?'CPU example':r.id.slice(0,8)),r.id)))
        select(list.find(r=>!terminal.includes(r.phase))?.id||list.find(r=>r.id===key)?.id||list.find(r=>!r.id.startsWith('demo-'))?.id||list.find(r=>r.id==='demo-heat')?.id||list[0].id)
      }
    }catch(e){connected=false;$('deepStart').disabled=true;$('deepOffline').hidden=false;notice(e)}
  }
})()
if(location.hash==='#deep')$('deepTab').click()
