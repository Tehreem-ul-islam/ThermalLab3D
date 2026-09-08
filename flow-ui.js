const flowUI=(()=>{
  const {fluids,defaults,channel,momentum,exchanger,size}=Fluids
  let cfg,result,model,page=0,visible=false,dirty=false,anim=true,frame,box,study,hx,scene,phase=0,last
  const fmt=x=>Math.abs(x)>=1e5||Math.abs(x)>0&&Math.abs(x)<.001?x.toExponential(3):String(+x.toPrecision(5))
  const stat=(s,x,u='')=>`<div><small>${s}</small><b>${fmt(x)} <small>${u}</small></b></div>`
  const table=(heads,rows)=>'<table><tr>'+heads.map(h=>'<th>'+h+'</th>').join('')+'</tr>'+
    rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table>'
  function csv(name,headers,rows){
    download(name+'.csv',[headers,...rows.map(row=>row.join(','))].join('\n'),'text/csv')
  }
  function fields(group,rows){
    for(const r of rows)input(group,...r)
  }
  fields('fprops',[['frho','ρ (kg/m³)',997,.1,10000],['fcp','cₚ (J/kg·K)',4180,10,20000],
    ['fk','k (W/m·K)',.6,.005,500],['fmu','μ (mPa·s)',.89,.001,5000]])
  fields('fgeom',[['fL','Length (mm)',600,10,50000],['fspeed','Speed (m/s)',.08,.00001,20],
    ['fW','Width (mm)',12,.5,500],['fH','Height (mm)',8,.5,500]])
  fields('fshell',[['finlet','Inlet (°C)',20,-100,500],['fwallK','Wall k (W/m·K)',16,.01,500],
    ['fthickness','Wall (mm)',1,0,100]])
  fields('fjacket',[['fwall','Jacket (°C)',65,-100,500],['fh','h (W/m²·K)',850,1,50000]])
  fields('fheater',[['fload','Total heater power (W)',60,0,10000],['ductCount','Parallel channels sharing load',16,1,500]])
  $('ductCount').step=1
  fields('hxInputs',[['cold','Cold inlet (°C)',10,-100,500],['mass2','Cold flow (kg/s)',.015,.0001,500],
    ['cp2','Cold cₚ (J/kg·K)',4180,10,20000],['U','Overall U (W/m²·K)',450,.1,50000],
    ['area','Area (m²)',.09,.00001,500],['target','Target hot outlet (°C)',16,-100,500]])
  const indices=()=>['ax','ay','az'].map(num)
  for(const [i,id] of ['ax','ay','az'].entries()){
    $('fsliders').insertAdjacentHTML('beforeend',`<label>${['Axial x','Width y','Height z'][i]}<input id="${id}" type="range"><output id="${id}Out"></output></label>`)
    $(id).oninput=()=>{if(result)renderChannel()}
  }
  function boundary(){
    const jacket=$('fbc').value==='jacket'
    for(const [id,on] of [['fjacket',jacket],['fheater',!jacket]]){
      $(id).hidden=!on
      $(id).querySelectorAll('input').forEach(el=>el.disabled=!on)
    }
  }
  $('fbc').onchange=boundary
  $('fluidName').onchange=()=>{
    const f=fluids[$('fluidName').value]
    if(!f)return
    for(const key in f)$('f'+key).value=+(f[key]*(key==='mu'?1000:1)).toPrecision(9)
  }
  $('fprops').oninput=()=>$('fluidName').value='Custom'
  function message(text,error=false){
    $('fstatus').textContent=text
    $('fstatus').className=error?'error':''
  }
  $('flowForm').oninput=()=>{
    dirty=true
    message('Solve to apply changes. Results show the previous run.')
    $('warning').textContent='Inputs changed. Displaying the last solved channel.'
  }
  let source=null
  function updateSource(){
    const t=seconds(),out=Thermal.balance(c,solidWeights(),t).out
    $('snapshot').textContent='Solid · '+c.material+' · '+fmt(t)+' s · '+fmt(out)+' W outward'
    $('transfer').disabled=out<0||out>10000
    if($('transfer').disabled)$('snapshot').textContent+=' (outside 0–10,000 W)'
    return {seconds:t,config:{...c},out}
  }
  $('transfer').onclick=()=>{
    source=updateSource()
    $('fbc').value='load'
    boundary()
    $('fload').value=source.out
    dirty=true
    if($('flowForm').reportValidity())run()
  }
  $('fbc').oninput=$('fload').oninput=()=>{source=null}
  function run(){
    const config={name:$('fluidName').value,bc:$('fbc').value,n:num('mesh'),steps:num('mesh')*4}
    for(const key of ['rho','cp','k','wallK','speed','inlet','wall','load','h','L','W','H','mu','thickness']){
      config[key]=num('f'+key)/(['L','W','H','mu','thickness'].includes(key)?1000:1)
    }
    config.count=config.bc==='load'?num('ductCount'):1
    config.load/=config.count
    if(config.bc==='load'){config.wall=config.inlet;config.h=0}
    else config.load=0
    if(source&&config.bc==="load")config.solidSource=source
    const {W,H,rho,speed,mu}=config
    const limit=2000*mu*(W+H)/(rho*2*W*H)
    try{
      if(W/H<.25||W/H>4)throw Error('Set width / height between 0.25 and 4 for this model.')
      if(speed>=limit)throw Error('Laminar model requires Re < 2,000. Choose a speed below '+limit.toPrecision(5)+' m/s.')
      const next=momentum(W,H),r=channel(config,next)
      model=next
      cfg=config
      result=r
      study=hx=null
      dirty=false
      for(const [i,id] of ['ax','ay','az'].entries()){
        $(id).max=i===0?cfg.steps:cfg.n-1
        $(id).value=i===0?Math.round(.7*cfg.steps):Math.floor(cfg.n/2)
      }
      message('Solved · 65 neural features · '+cfg.steps+' axial steps')
      const warnings=[]
      if(config.count>1)warnings.push(config.count+' identical parallel ducts. The field and bulk CSV show one duct. Heat, pumping power and mass flow totals cover the bank.')
      if(config.solidSource)warnings.push('Steady heater uses the solid’s outward heat flow at '+fmt(source.seconds)+' s. This is a one-way snapshot.')
      if(r.Pe<100)warnings.push('Low Péclet number. Neglecting axial conduction may distort the solution.')
      if(cfg.name==='Water'&&(r.max>=100||r.min<=0||Math.max(...r.surface)>=100))warnings.push('Water may change phase. Single-phase results are unreliable.')
      if(r.max-r.min>80)warnings.push('Large temperature span. Constant properties may be inaccurate.')
      if(cfg.L<10*r.D)warnings.push('Short channel. Fully developed inlet flow must be supplied upstream.')
      $('warning').textContent=warnings.join(' ')
      show()
    }catch(e){
      dirty=true
      message(e.message,true)
      $('warning').textContent=e.message+' Previous results retained.'
    }
  }
  $('flowForm').onsubmit=e=>{e.preventDefault();run()}
  $('flowForm').onreset=()=>setTimeout(()=>{source=null;boundary();run()},0)
  $('fq').onchange=renderChannel
  function field(x,y,z){
    const id=z*cfg.n+y
    switch($('fq').value){
      case 'v':return result.vel[id]
      case 'p':return result.pressure*(1-x/cfg.steps)
      default:return result.T[x][id]
    }
  }
  function renderChannel(){
    const {n,steps,W,H,L}=cfg,[X,Y,Z]=indices(),q=$('fq').value
    const {T,vel,bulk,pressure}=result
    const [lo,hi,unit]=q==='v'?[0,Math.max(...vel),'m/s']:q==='p'?[0,pressure,'Pa']:[result.min,result.max,'°C']
    const colors=Array.from({length:256},(_,i)=>'rgb('+rgb(i/255).map(Math.round).join(',')+')')
    const color=v=>colors[Math.min(255,Math.max(0,Math.round((v-lo)/(hi-lo||1)*255)))]
    $('flegend').innerHTML=fmt(lo)+'<i style="background:linear-gradient(90deg,'+palette.join(',')+')"></i>'+fmt(hi)+' '+unit
    const {ctx,w,h}=canvas('duct')
    const span=w*.72,rise=h*.22,width=w*.16,depth=h*.30
    const project=(x,y,z)=>[w*.06+span*x+width*y,h*.90-rise*x-depth*y-depth*z]
    function face(N,M,point,get){
      const el=document.createElement('canvas')
      el.width=N;el.height=M
      const g=el.getContext('2d')
      for(let j=0;j<M;j++)for(let i=0;i<N;i++){
        g.fillStyle=color(get(i,j))
        g.fillRect(i,j,1,1)
      }
      const a=point(0,0),b=point(1,0),d=point(0,1)
      ctx.save()
      ctx.transform(b[0]-a[0],b[1]-a[1],d[0]-a[0],d[1]-a[1],...a)
      ctx.drawImage(el,0,0,1,1)
      ctx.restore()
      for(let j=0;j<=10;j++){
        const stroke=j===0||j===10?'#dff6ff99':'#deefff20'
        line(ctx,point(0,j/10),point(1,j/10),stroke)
        line(ctx,point(j/10,0),point(j/10,1),stroke)
      }
    }
    const zLevel=(Z+.5)/n
    face(steps+1,n,(x,z)=>project(x,1,z),(i,j)=>field(i,n-1,j))
    face(steps+1,n,(x,y)=>project(x,y,zLevel),(i,j)=>field(i,j,Z))
    // Side faces below the slice and a wireframe above it.
    face(steps+1,Z+1,(x,z)=>project(x,0,z*zLevel),(i,j)=>field(i,0,j))
    face(n,Z+1,(y,z)=>project(1,y,z*zLevel),(i,j)=>field(steps,i,j))
    ctx.setLineDash([5,4])
    for(const x of [0,1]){
      line(ctx,project(x,0,0),project(x,0,1),'#d8efff99')
      line(ctx,project(x,0,1),project(x,1,1),'#d8efff99')
    }
    line(ctx,project(0,0,1),project(1,0,1),'#d8efff99')
    ctx.setLineDash([])
    const x=X/steps
    line(ctx,project(x,0,zLevel),project(x,1,zLevel),'white',2)
    const probe=project(x,(Y+.5)/n,zLevel)
    ctx.beginPath();ctx.arc(...probe,4,0,2*Math.PI);ctx.fillStyle='#09111d';ctx.fill();ctx.stroke()
    ctx.fillStyle='#c8e3fc';ctx.fillText('INLET  →',w*.04,h*.98)
    ctx.textAlign='right';ctx.fillText('→  OUTLET',w*.97,h*.09)
    scene={...canvas('particles'),project,zLevel,Z}
    const map=canvas('cross'),scale=Math.min((map.w-26)/W,(map.h-24)/H)
    const a=W*scale,b=H*scale,l=(map.w-a)/2,t=(map.h-b)/2
    box={a,b,l,t}
    for(let j=0;j<n;j++)for(let i=0;i<n;i++){
      map.ctx.fillStyle=color(field(X,i,j))
      map.ctx.fillRect(l+i*a/n,t+(n-1-j)*b/n,a/n+.5,b/n+.5)
    }
    const px=l+(Y+.5)*a/n,py=t+(n-Z-.5)*b/n
    line(map.ctx,[px,t],[px,t+b],'white')
    line(map.ctx,[l,py],[l+a,py],'white')
    map.ctx.strokeStyle='white';map.ctx.strokeRect(l,t,a,b)
    ;[X*L/steps,(Y+.5)*W/n,(Z+.5)*H/n].forEach((v,i)=>$(['ax','ay','az'][i]+'Out').textContent=fmt(v*1000)+' mm')
    plot('bulkPlot',bulk,L*1000,'mm',x*L*1000)
    $('fprobe').innerHTML=stat('Local temperature',T[X][Z*n+Y],'°C')+stat('Axial velocity',vel[Z*n+Y],'m/s')+
      stat('Gauge pressure',pressure*(1-x),'Pa')+stat('Bulk at section',bulk[X],'°C')
    $('audit').innerHTML=stat('Mass flow',result.mass*cfg.count,'kg/s')+stat('Pumping power',result.pump*cfg.count*1000,'mW')+
      stat('Prandtl',result.Pr)+stat('Péclet',result.Pe)+stat('Darcy friction',result.friction)+
      stat('Pressure error',100*Math.abs(pressure/result.exact-1),'%')+
      stat('Momentum RMS',result.rms)+stat('Per-duct mismatch',Math.abs(result.imbalance),'W')+
      stat('Bottom outer wall peak',Math.max(...result.surface.slice(1)),'°C')
    $('auditText').textContent='A physics-informed neural network solves fully developed laminar momentum with no slip. A finite-volume solver marches fluid energy downstream. Wall conduction uses a through-thickness resistance. Pressure is relative to the outlet. The model neglects axial diffusion and buoyancy.'
    animate()
  }
  function animate(){
    cancelAnimationFrame(frame)
    if(!scene||page!==0||!visible)return
    const {ctx,w,h,project,zLevel,Z}=scene
    ctx.clearRect(0,0,w,h)
    if(!anim)return
    const now=performance.now()
    phase+=Math.min(60,now-(last||now))*.00023
    last=now
    for(let i=0;i<cfg.n;i++){
      const relative=result.vel[Z*cfg.n+i]/cfg.speed
      for(let j=0;j<5;j++){
        const x=(phase*relative+i*.137+j*.2)%1,y=(i+.5)/cfg.n
        line(ctx,project(x,y,zLevel),project(Math.min(1,x+.012*relative),y,zLevel),'#ffffffaa',1.5)
      }
    }
    frame=requestAnimationFrame(animate)
  }
  $('motion').onclick=()=>{
    anim=!anim
    $('motion').textContent=anim?'Pause tracers':'Show tracers'
    animate()
  }
  $('cross').onclick=e=>{
    const {a,b,l,t}=box
    if(e.offsetX<l||e.offsetX>l+a||e.offsetY<t||e.offsetY>t+b)return
    $('ay').value=Math.floor(cfg.n*(e.offsetX-l)/a)
    $('az').value=Math.floor(cfg.n*(1-(e.offsetY-t)/b))
    renderChannel()
  }
  $('flowCSV').onclick=()=>{
    const rows=[],{n,steps,L,W,H}=cfg
    for(let s=0;s<=steps;s++)for(let i=0;i<n*n;i++)
      rows.push([s*L/steps,(i%n+.5)*W/n,(Math.floor(i/n)+.5)*H/n,result.vel[i],result.T[s][i],result.pressure*(1-s/steps)])
    csv('channel','x_m,y_m,z_m,u_m_s,T_C,p_Pa',rows)
  }
  $('bulkCSV').onclick=()=>csv('bulk','x_m,Tbulk_C,heat_W',result.bulk.map((t,i)=>[i*cfg.L/cfg.steps,t,result.heat[i]]))
  function design(){
    if(!study){
      const runCase=(n,speed)=>{
        const r=channel({...cfg,speed,n,steps:4*n},model)
        return [speed,r.Re,r.outlet,r.power*cfg.count,r.pressure,r.pump*cfg.count*1000,Math.abs(r.pressure/r.exact-1)*100]
      }
      const limit=Math.min(20,cfg.speed*1999/result.Re)
      const speeds=Array.from(new Set([cfg.speed,...[.2,.35,.5,.7,.85,1.2,1.5,2,3,4].map(f=>Math.max(.00001,Math.min(limit,cfg.speed*f)))])).sort((a,b)=>a-b)
      study={sweep:speeds.map(v=>runCase(12,v)),grids:[12,20,32].map(n=>[n,...runCase(n,cfg.speed)])}
    }
    const {sweep,grids}=study
    $('refine').innerHTML=table(['Mesh','Outlet °C','Change K','Heat W','Δp Pa','Δp error %'],
      grids.map(([n,v,re,t,p,dp,pump,err],i)=>[4*n+' × '+n+'²',fmt(t),i?fmt(t-grids[i-1][3]):'—',fmt(p),fmt(dp),fmt(err)]))
    const valid=['limitT','limitP'].every(id=>$(id).value!==''&&Number.isFinite(num(id)))
    const best=valid?sweep.findIndex(row=>row[2]<=num('limitT')&&row[4]<=num('limitP')):-1
    $('optimum').textContent=!valid?'Enter both limits.':best<0?'No sampled speed meets both limits.':
      'Lowest hydraulic power among feasible samples · '+fmt(sweep[best][0])+' m/s at '+fmt(sweep[best][5])+' mW. Verify on the fine mesh.'
    $('sweep').innerHTML=table(['Speed m/s','Re','Outlet °C','Heat W','Δp Pa','Pump mW'],
      sweep.map(([v,...row],i)=>['<button data-index="'+i+'">'+fmt(v)+'</button>',...row.slice(0,5).map(fmt)]))
    $('sweep').querySelectorAll('button').forEach((btn,i)=>{
      if(i===best)btn.closest('tr').className='chosen'
      btn.onclick=()=>{
        if(dirty){$('optimum').textContent='Solve the edited inputs before applying a speed.';return}
        $('fspeed').value=sweep[i][0]
        run()
      }
    })
  }
  $('search').onclick=design
  $('limitT').oninput=$('limitP').oninput=design
  $('sweepCSV').onclick=()=>csv('design','velocity_m_s,Re,outlet_C,heat_W,pressure_Pa,pump_mW,pressure_error_pct',study.sweep)
  function recover(){
    const c={hot:result.outlet,cold:num('cold'),Ch:result.C*cfg.count,Cc:num('mass2')*num('cp2'),
      U:num('U'),area:num('area'),counter:$('layoutHX').selectedIndex===0}
    $('supply').textContent='Channel supply at '+fmt(c.hot)+' °C · Heat capacity rate '+fmt(c.Ch)+' W/K. The second stream has its own mass flow and specific heat.'
    const valid=Array.from($('hxInputs').querySelectorAll('input')).every(el=>el.checkValidity())
    $('hxStatus').textContent=!valid?'Check the exchanger input ranges.':c.hot<=c.cold?'Set the cold inlet below the channel outlet.':''
    $('hxResults').hidden=!!$('hxStatus').textContent
    if($('hxResults').hidden){hx=null;return}
    const cases=[true,false].map(counter=>{
      const config={...c,counter}
      return {...exchanger(config),required:size(config,num('target'))}
    })
    hx={config:c,target:num('target'),cases}
    const r=cases[c.counter?0:1]
    $('hxNumbers').innerHTML=stat('Recovered heat',r.duty,'W')+stat('Effectiveness',100*r.effectiveness,'%')+
      stat('Hot outlet',r.ho,'°C')+stat('Cold outlet',r.co,'°C')+stat('Transfer units',r.ntu)
    $('hxCompare').innerHTML=table(['Arrangement','Hot out °C','Cold out °C','Duty W','Required m²'],
      cases.map((v,i)=>[i?'Parallel':'Counterflow',fmt(v.ho),fmt(v.co),fmt(v.duty),v.required===null?'—':fmt(v.required)]))
    $('hxLegend').innerHTML='<span style="color:#ffac65">Hot →</span> &nbsp; <span style="color:#55dcf9">Cold '+(c.counter?'←':'→')+'</span>'
    const {ctx,w,h}=canvas('hxPlot')
    const X=x=>48+(w-74)*x,Y=t=>h-29-(h-52)*(t-c.cold)/(c.hot-c.cold)
    ctx.textAlign='right'
    for(let j=0;j<=4;j++){
      const t=c.cold+j*(c.hot-c.cold)/4
      line(ctx,[48,Y(t)],[w-26,Y(t)],'#324659')
      ctx.fillText(t.toFixed(1),42,Y(t)+4)
    }
    ctx.textAlign='center'
    for(let i=0;i<=4;i++)ctx.fillText(i*25+'%',X(i/4),h-7)
    for(let i=1;i<=100;i++)for(const j of [1,2])
      line(ctx,[X((i-1)/100),Y(r.profiles[i-1][j])],[X(i/100),Y(r.profiles[i][j])],j===1?'#ffac65':'#55dcf9',2.5)
  }
  $('hxInputs').oninput=recover
  $('hxCSV').onclick=()=>csv('exchanger','area_fraction,hot_C,cold_C',hx.cases[hx.config.counter?0:1].profiles)
  function show(){
    if(!visible||!result)return
    $('fbadge').textContent=cfg.name+' · '+fmt(cfg.speed)+' m/s · '+cfg.steps+' × '+cfg.n+'²'
    $('ftitle').textContent=['Channel flow','Cooling design','Heat recovery'][page]
    $('fmetrics').innerHTML=stat('Reynolds number',result.Re)+stat('Pressure drop',result.pressure,'Pa')+
      stat('Bulk outlet',result.outlet,'°C')+stat('Heat to fluid',result.power*cfg.count,'W')
    document.querySelectorAll('.fpane').forEach((el,i)=>el.hidden=i!==page)
    document.querySelectorAll('#ftabs button').forEach((el,i)=>el.classList.toggle('active',i===page))
    if(page===0)renderChannel()
    else{
      cancelAnimationFrame(frame)
      if(page===1)design()
      else recover()
    }
  }
  document.querySelectorAll('#ftabs button').forEach((btn,i)=>btn.onclick=()=>{page=i;show()})
  const saveSolid=$('save').onclick
  $('save').onclick=()=>{
    if(!visible)return saveSolid()
    const {T,vel,...summary}=result
    download('flow-run.json',JSON.stringify({configSI:cfg,summary,study,hx},null,2),'application/json')
  }
  window.addEventListener('resize',show)
  return on=>{
    visible=on
    if(!on)return cancelAnimationFrame(frame)
    updateSource()
    if(!result)run()
    else show()
  }
})()
function switchFlow(on){flowUI(on)}
