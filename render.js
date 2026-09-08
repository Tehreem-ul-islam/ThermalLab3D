const $=id=>document.getElementById(id)
const palette=['#182d73','#2158b9','#188cd3','#28c9c4','#b9e788','#ffdd52','#ff9235','#f34a35','#a81643']
function rgb(t){
  const x=Math.min(.999999,Math.max(0,t))*(palette.length-1), i=Math.floor(x)
  return [1,3,5].map(k=>{
    const a=parseInt(palette[i].slice(k,k+2),16),b=parseInt(palette[i+1].slice(k,k+2),16)
    return a+(b-a)*(x-i)
  })
}
function canvas(id){
  const el=$(id),w=el.clientWidth,h=el.clientHeight
  el.width=w*2
  el.height=h*2
  const ctx=el.getContext('2d')
  ctx.scale(2,2)
  ctx.font='11px -apple-system, sans-serif'
  ctx.fillStyle='#bacde1'
  return {ctx,w,h}
}
function line(ctx,a,b,color,width=1){
  ctx.strokeStyle=color
  ctx.lineWidth=width
  ctx.beginPath()
  ctx.moveTo(...a)
  ctx.lineTo(...b)
  ctx.stroke()
}
function valueAt(v){return Math.abs(v[$('quantity').value])}
function texture(sample,range,n){
  const el=document.createElement('canvas')
  el.width=el.height=n
  const ctx=el.getContext('2d'), img=ctx.createImageData(n,n)
  for(let j=0;j<n;j++) for(let i=0;i<n;i++){
    const t=(valueAt(sample(i/(n-1),j/(n-1)))-range[0])/(range[1]-range[0])
    img.data.set([...rgb(t),255],4*(j*n+i))
  }
  ctx.putImageData(img,0,0)
  return el
}
let yaw=.68,pitch=.53,drag,hit
function solid(L,P,F,range){
  const {ctx,w,h}=canvas('cube')
  const a=Math.cos(yaw),b=Math.sin(yaw),s=Math.sin(pitch),c=Math.cos(pitch)
  const W=L[0]*a+L[1]*b,H=(L[0]*b+L[1]*a)*s+L[2]*c
  const scale=Math.min((w-55)/W,(h-48)/H)
  function project(p){
    const [x,y,z]=p.map((v,i)=>(v-L[i]/2)*scale)
    return [w/2+a*x-b*y,h/2+s*(b*x+a*y)-c*z]
  }
  // Remove the octant nearest the observer. Map each planar face affinely.
  function face(axis,level,u0,u1,v0,v1,inside){
    const i=(axis+1)%3,j=(axis+2)%3
    if(u1<=u0||v1<=v0)return
    function xyz(u,v){
      const p=[]
      p[axis]=level
      p[i]=u0+(u1-u0)*u
      p[j]=v0+(v1-v0)*v
      return p
    }
    const A=project(xyz(0,0)),B=project(xyz(1,0)),C=project(xyz(0,1))
    ctx.save()
    ctx.transform(B[0]-A[0],B[1]-A[1],C[0]-A[0],C[1]-A[1],...A)
    if(inside||$('quantity').value==='flux'){
      ctx.drawImage(texture((u,v)=>F(...xyz(u,v)),range,inside?78:36),0,0,1,1)
    }else{
      ctx.fillStyle=palette[0]
      ctx.fillRect(0,0,1,1)
    }
    ctx.fillStyle='rgba(0,10,40,'+[.15,.04,0][axis]+')'
    ctx.fillRect(0,0,1,1)
    ctx.restore()
    for(let k=0;k<=10;k++){
      const color=k===0||k===10?'#dfedff70':'#e3f4ff22'
      line(ctx,project(xyz(k/10,0)),project(xyz(k/10,1)),color,.65)
      line(ctx,project(xyz(0,k/10)),project(xyz(1,k/10)),color,.65)
    }
  }
  for(let d=0;d<3;d++){
    const i=(d+1)%3,j=(d+2)%3
    face(d,L[d],0,P[i],0,L[j],false)
    face(d,L[d],P[i],L[i],0,P[j],false)
    face(d,P[d],P[i],L[i],P[j],L[j],true)
  }
  ctx.setLineDash([4,4])
  for(let i=0;i<3;i++){
    const p=L.slice()
    p[i]=P[i]
    line(ctx,project(p),project(L),'#c4dafa99')
  }
  ctx.setLineDash([])
  const [x,y]=project(P)
  ctx.beginPath()
  ctx.arc(x,y,4.5,0,Math.PI*2)
  ctx.fillStyle='#071528'
  ctx.fill()
  ctx.strokeStyle='white'
  ctx.lineWidth=2
  ctx.stroke()
  ctx.fillStyle='#d5e6ff'
  ctx.textAlign='center'
  for(let i=0;i<3;i++){
    const p=[0,0,0]
    p[i]=L[i]
    const [x,y]=project(p)
    ctx.fillText('XYZ'[i],[x+13,x-13,x][i],[y,y,y-9][i])
  }
}
function sectionMap(L,P,F,range){
  const {ctx,w,h}=canvas('map')
  const [i,j]=[...$('plane').value].map(ch=>'XYZ'.indexOf(ch))
  const scale=Math.min((w-48)/L[i],(h-32)/L[j]),W=scale*L[i],H=scale*L[j]
  const x=(w-W)/2+8,y=(h-H)/2-6
  function sample(u,v){
    const p=P.slice()
    p[i]=u*L[i]
    p[j]=(1-v)*L[j]
    return F(...p)
  }
  hit={x,y,W,H,i,j}
  ctx.drawImage(texture(sample,range,110),x,y,W,H)
  ctx.strokeStyle='#b4ccea'
  ctx.strokeRect(x,y,W,H)
  for(let u=.1;u<.95;u+=.1)for(let v=.1;v<.95;v+=.1){
    const f=sample(u,v),q=[f.qx,f.qy,f.qz]
    if(Math.hypot(q[i],q[j])<1e-6) continue
    ctx.save()
    ctx.translate(x+u*W,y+v*H)
    ctx.rotate(Math.atan2(-q[j],q[i]))
    ctx.scale(Math.min(W,H)/190,Math.min(W,H)/190)
    for(const start of [[-5,0],[1,-3],[1,3]])line(ctx,start,[5,0],'#071225a8',1.4)
    ctx.restore()
  }
  const X=x+W*P[i]/L[i],Y=y+H*(1-P[j]/L[j])
  line(ctx,[X,y],[X,y+H],'#ffffffbb')
  line(ctx,[x,Y],[x+W,Y],'#ffffffbb')
  ctx.beginPath()
  ctx.arc(X,Y,5,0,2*Math.PI)
  ctx.fillStyle='#08192e'
  ctx.fill()
  ctx.strokeStyle='white'
  ctx.stroke()
  ctx.textAlign='center'
  ctx.fillStyle='#c6dcf2'
  ctx.fillText('XYZ'[i]+' · '+Math.round(L[i]*1000)+' mm',x+W/2,y+H+16)
  ctx.translate(x-10,y+H/2)
  ctx.rotate(-Math.PI/2)
  ctx.fillText('XYZ'[j]+' · '+Math.round(L[j]*1000)+' mm',0,0)
}
function plot(id,series,end,unit,marker=null,dots=[]){
  const {ctx,w,h}=canvas(id)
  const ys=series.concat(dots.map(p=>p[1]))
  const min=Math.min(...ys),max=Math.max(...ys),span=max-min||1
  const X=t=>55+(w-80)*t/end,Y=v=>h-28-(h-50)*(v-min)/span
  ctx.textAlign='right'
  for(let i=0;i<=4;i++){
    const v=min+span*i/4
    line(ctx,[X(0),Y(v)],[X(end),Y(v)],'#2a4053')
    ctx.fillText(Number(v.toPrecision(4)),49,Y(v)+4)
  }
  ctx.textAlign='center'
  for(let i=0;i<=4;i++) ctx.fillText(+(end*i/4).toFixed(2)+' '+unit,X(end*i/4),h-7)
  for(let i=1;i<series.length;i++) line(ctx,[X(end*(i-1)/(series.length-1)),Y(series[i-1])],
    [X(end*i/(series.length-1)),Y(series[i])],'#59e0cb',2)
  if(marker!==null)line(ctx,[X(marker),15],[X(marker),h-28],'#ffbf57')
  ctx.fillStyle='#ffbf57'
  for(const [t,v] of dots){
    ctx.beginPath()
    ctx.arc(X(t),Y(v),3,0,2*Math.PI)
    ctx.fill()
  }
}
