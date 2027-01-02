const materials={Steel:[45,7850,470],Aluminium:[205,2700,900],Copper:[400,8960,385],Concrete:[1.7,2300,880]}
const axes=['X','Y','Z']
function input(group,id,label,value,min,max){
  $(group).insertAdjacentHTML('beforeend',`<label>${label}<input required type="number" step="any" id="${id}" min="${min}" max="${max}" value="${value}"></label>`)
}
axes.forEach((name,i)=>{
  input('lengths','L'+i,name+' (mm)',[120,90,80][i],10,1000)
  $('sliders').insertAdjacentHTML('beforeend',`<label>${name}<input id="p${i}" type="range" min="0" max="1000" value="400"><output id="s${i}"></output></label>`)
})
const props=['k','rho','cp']
props.forEach((id,i)=>{
  input('props',id,['k','ρ','cₚ'][i],materials.Steel[i],[.1,100,100][i],[500,25000,6000][i])
  $(id).oninput=()=>$('material').value='Custom'
})
$('material').onchange=()=>{
  const values=materials[$('material').value]
  if(values) props.forEach((id,i)=>$(id).value=values[i])
}
input('thermal','wall','Wall (°C)',20,-100,1000)
input('thermal','rise','Initial rise (K)',60,0,1000)
input('thermal','power','Source (MW/m³)',4,0,100)
input('thermal','duration','Duration (s)',60,.01,86400)
let c,model,checks,tab=0,timer,range,fitResult
const num=id=>Number($(id).value)
const exp=x=>x.toExponential(2)
const point=()=>c.L.map((l,i)=>l*num('p'+i)/1000)
const seconds=()=>c.duration*num('time')/1000
const predict=(t,p=point())=>Thermal.field(c,model.net,t)(...p)
const series=(end,fn)=>Array.from({length:101},(_,i)=>fn(i*end/100))
function stop(){
  clearInterval(timer)
  timer=null
  $('play').textContent='▶'
}
function clearFit(){
  if($('data').dataset.synthetic){$('data').value='';delete $('data').dataset.synthetic}
  fitResult=null
  $('estimate').textContent=''
  $('fitplot').hidden=true
}
function run(){
  stop()
  clearFit()
  c={L:axes.map((_,i)=>num('L'+i)/1000),k:num('k'),rho:num('rho'),cp:num('cp'),
    material:$('material').value,wall:num('wall'),rise:num('rise'),power:num('power')*1e6,
    shape:$('shape').value,duration:num('duration'),width:num('width'),adaptive:$('sampling').value==='Adaptive'}
  model=Thermal.train(c.width,c.adaptive)
  checks=[8,12,20].map(n=>Thermal.validate(c,model.net,n))
  $('status').textContent='Trained locally · 120 optimizer steps'
  $('badge').textContent='●  '+c.material+' · '+c.L.map(x=>+(x*1000).toFixed(2)).join(' × ')+' mm'
  $('explain').textContent='At '+c.duration+' s, errors are measured at every interior grid node. N is the number of intervals per axis.'
  $('scores').innerHTML='<table><tr><th>N</th><th>Points</th><th>PINN RMSE (K)</th><th>Max (K)</th><th>Flux RMSE (W/m²)</th><th>FD RMSE (K)</th><th>Steps</th></tr>'+
    checks.map(v=>`<tr><td>${v.N}</td><td>${v.count}</td><td>${exp(v.rmse)}</td><td>${exp(v.max)}</td><td>${exp(v.fluxRMSE)}</td><td>${v.fdRMSE==null?'—':exp(v.fdRMSE)}</td><td>${v.steps||'—'}</td></tr>`).join('')+'</table>'
  $('summary').textContent=`Held-out dimensionless residual RMS = ${exp(model.rms)} on 500 points. After 55 steps, 32 ${c.adaptive?'high-residual':'uniform'} points join the original 96. The training objective changes at this step.`
  draw()
}
function draw(){
  if(tab>=3)return
  const P=point(),t=seconds(),F=Thermal.field(c,model.net,t),v=F(...P)
  const metric=(name,x,unit)=>`<div><small>${name}</small><b>${x} <small>${unit}</small></b></div>`
  $('metrics').innerHTML=metric('Probe temperature',v.T.toFixed(2),'°C')+
    metric('Heat flux magnitude',(v.flux/1000).toFixed(2),'kW/m²')+
    metric('Thermal diffusivity',exp(c.k/(c.rho*c.cp)),'m²/s')+
    metric('Final PINN RMSE',exp(checks[2].rmse),'K')
  if(tab===1)return plot('loss',model.history.map(x=>Math.log10(Math.max(x,1e-30))),120,'',55)
  if(tab===2){
    $('location').textContent='Probe (x, y, z) = ('+P.map(x=>(x*1000).toFixed(1)).join(', ')+') mm'
    if(fitResult)drawFit()
    return
  }
  const B=Thermal.balance(c,model.net,t)
  $('balance').innerHTML=metric('Generated',B.input.toFixed(2),'W')+
    metric('Outward flow',B.out.toFixed(2),'W')+metric('Storage rate',B.storage.toFixed(2),'W')+
    metric('Balance error',exp(B.imbalance),'W')+metric('Stored energy',(B.energy/1000).toFixed(2),'kJ')
  const q=$('quantity').value
  let low=q==='T'?c.wall:0,high=low
  for(let i=0;i<=10;i++)for(let j=0;j<=10;j++)for(let k=0;k<=10;k++){
    const m=valueAt(F(i*c.L[0]/10,j*c.L[1]/10,k*c.L[2]/10))
    high=Math.max(high,m)
    low=Math.min(low,m)
  }
  range=[low,high===low?low+1:high]
  const fmt=x=>Math.abs(x)<.01&&x!==0?exp(x):Number(x.toPrecision(4))
  $('legend').innerHTML=`${fmt(low)}<i style="background:linear-gradient(90deg,${palette.join(',')})"></i>${fmt(range[1])} ${{T:'°C',flux:'W/m²',R:'K/s'}[q]}`
  solid(c.L,P,F,range)
  sectionMap(c.L,P,F,range)
  P.forEach((x,i)=>$('s'+i).textContent=+(x*1000).toFixed(2)+' mm')
  $('clock').textContent=+t.toFixed(3)+' / '+c.duration+' s'
  $('vector').innerHTML=[v.qx,v.qy,v.qz].map((x,i)=>`<div class="row"><span>q${axes[i].toLowerCase()}</span>${(x/1000).toFixed(3)} kW/m²</div>`).join('')+
    '<div class="row"><span>Local source</span>'+(v.Q/1e6).toFixed(3)+' MW/m³</div>'
  plot('curve',series(c.duration,time=>predict(time,P).T),c.duration,'s',t)
}
$('settings').onsubmit=e=>{e.preventDefault();run()}
$('settings').oninput=()=>$('status').textContent='Settings changed. Train to apply.'
$('settings').onreset=()=>setTimeout(run,0)
document.querySelectorAll('nav button').forEach((btn,i)=>btn.onclick=()=>{
  stop()
  tab=i
  for(const id of ["settings","solidPage"])$(id).hidden=i>=3
  for(const id of ["flowForm","flowPage"])$(id).hidden=i!==3
  document.querySelectorAll('nav button').forEach((b,j)=>b.classList.toggle('active',i===j))
  document.querySelectorAll('article').forEach((el,j)=>el.hidden=i!==j)
  switchFlow(i===3)
  deepUI(i===4)
  if(i>=3)return
  $('title').textContent=['Solid temperature','Model validation','Inverse heat conduction'][i]
  draw()
})
for(const id of ['time','quantity','plane','p0','p1','p2'])$(id).oninput=()=>{
  if(id.startsWith('p')&&id!=='plane')clearFit()
  draw()
}
$('play').onclick=()=>{
  if(timer)return stop()
  if(num('time')===1000)$('time').value=0
  $('play').textContent='Ⅱ'
  timer=setInterval(()=>{
    $('time').value=Math.min(1000,num('time')+10)
    draw()
    if(num('time')===1000)stop()
  },90)
}
$('map').onclick=e=>{
  const {i,j,x,y,W,H}=hit
  if(e.offsetX<x||e.offsetX>x+W||e.offsetY<y||e.offsetY>y+H)return
  $('p'+i).value=1000*(e.offsetX-x)/W
  $('p'+j).value=1000*(1-(e.offsetY-y)/H)
  clearFit()
  draw()
}
$('cube').onpointerdown=e=>{
  drag=[e.clientX,e.clientY,yaw,pitch]
  $('cube').setPointerCapture(e.pointerId)
}
$('cube').onpointermove=e=>{
  if(!drag)return
  yaw=Math.max(.08,Math.min(1.49,drag[2]+(e.clientX-drag[0])*.009))
  pitch=Math.max(.08,Math.min(1.49,drag[3]+(e.clientY-drag[1])*.009))
  solid(c.L,point(),Thermal.field(c,model.net,seconds()),range)
}
$('cube').onlostpointercapture=()=>drag=null
$('home').onclick=()=>{yaw=.68;pitch=.53;draw()}
$('data').oninput=()=>{delete $('data').dataset.synthetic;clearFit()}
$('demo').onclick=()=>{
  clearFit()
  $('data').dataset.synthetic='yes'
  $('data').value=Array.from({length:15},(_,i)=>{
    const t=c.duration*(i+1)/15
    return +t.toPrecision(7)+','+(Thermal.field(c,null,t)(...point()).T+.05*Math.sin(13.7*i)).toFixed(5)
  }).join('\n')
  $('estimate').textContent='Synthetic measurements · simulated noise up to ±0.05 °C · true k = '+c.k
}
function drawFit(){
  const {rows,k}=fitResult
  const end=Math.max(...rows.map(r=>r[0]))
  plot('fitplot',series(end,t=>Thermal.field({...c,k},model.net,t)(...point()).T),end,'s',null,rows)
}
$('fit').onclick=()=>{
  fitResult=null
  $('fitplot').hidden=true
  try{
    const rows=$('data').value.trim().split(/\n/).map(r=>r.trim().split(/[,\s]+/).map(Number))
    if(rows.length<2||rows.length>2000||rows.some(r=>r.length!==2||!r.every(Number.isFinite)||r[0]<0||r[0]>1e7)||!rows.some(r=>r[0]>0))
      throw Error('Enter 2–2,000 valid time and temperature pairs. Times must be 0–10⁷ s with at least one positive time.')
    fitResult={rows,...Thermal.infer(c,model.net,point(),rows)}
    const {k,rmse}=fitResult
    $('estimate').textContent=($('data').dataset.synthetic?'Synthetic data · ':'')+`Estimated k = ${k.toFixed(3)} W/(m·K) · RMSE ${rmse.toFixed(4)} K · Gold points show readings, green shows the fitted model.`+
      (k<.101||k>499.99?' Warning: fit reached a search bound.':'')
    $('fitplot').hidden=false
    drawFit()
  }catch(e){$('estimate').textContent=e.message}
}
function download(name,body,type){
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([body],{type}))
  a.download=name
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
$('save').onclick=()=>download('thermal-run.json',JSON.stringify({configSI:c,model,checks,probeMetres:point(),timeSeconds:seconds(),balanceSI:Thermal.balance(c,model.net,seconds()),inverse:fitResult},null,2),'application/json')
const cols='T_C,qx_W_m2,qy_W_m2,qz_W_m2,residual_K_s,source_W_m3'
const values=v=>[v.T,v.qx,v.qy,v.qz,v.R,v.Q]
$('csv').onclick=()=>download('probe.csv','seconds,'+cols+'\n'+series(c.duration,t=>[t,...values(predict(t))].join(',')).join('\n'),'text/csv')
$('grid').onclick=()=>{
  const F=Thermal.field(c,model.net,seconds()),rows=['x_m,y_m,z_m,'+cols]
  for(let i=0;i<=20;i++)for(let j=0;j<=20;j++)for(let k=0;k<=20;k++){
    const p=[i,j,k].map((n,d)=>c.L[d]*n/20)
    rows.push([...p,...values(F(...p))].join(','))
  }
  download('field.csv',rows.join('\n'),'text/csv')
}
window.onresize=draw
run()
function solidWeights(){return model.net}
