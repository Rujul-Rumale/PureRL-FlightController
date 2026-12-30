import * as T from 'three'
import {OrbitControls} from './OrbitControls.js'
import {Line2} from './Line2.js'
import {LineGeometry} from './LineGeometry.js'
import {LineMaterial} from './LineMaterial.js'
import {aircraft} from './aircraft.js'

const $=id=>document.getElementById(id), V=T.Vector3, world=$('world')
const scene=new T.Scene(), camera=new T.PerspectiveCamera(47,1,.02,100000)
const renderer=new T.WebGLRenderer({antialias:true,logarithmicDepthBuffer:true})
const canvas=renderer.domElement
world.append(canvas)
renderer.setPixelRatio(Math.min(devicePixelRatio,2))
const orbit=new OrbitControls(camera,canvas)
orbit.minDistance=.55
orbit.maxDistance=40000
orbit.maxPolarAngle=Math.PI*.93
orbit.screenSpacePanning=true
new ResizeObserver(()=>{
  renderer.setSize(world.clientWidth,world.clientHeight)
  camera.aspect=world.clientWidth/world.clientHeight
  camera.updateProjectionMatrix()
}).observe(world)
scene.background=new T.Color(0x193446)
scene.add(new T.HemisphereLight(0xe6f5ff,0x91abc1,1.85))
const sun=new T.DirectionalLight(0xfff4da,2.2)
sun.position.set(-3,7,4)
scene.add(sun)
const grid=new T.GridHelper(40000,800,0x598ba2,0x305568)
scene.add(grid)
scene.fog=new T.FogExp2(0x193446,.00017)
const base=new T.Mesh(new T.PlaneGeometry(80000,80000),new T.MeshBasicMaterial({color:0x10283a}))
base.rotation.x=-Math.PI/2
base.position.y=-.1
scene.add(base)
const plane=await aircraft()
scene.add(plane.body)
const pos=([n,e,h])=>new V(e,h,-n)
const fix=p=>pos([p.n,p.e,p.alt])
const markers=new T.Group()
scene.add(markers)
const ball=new T.SphereGeometry(1,16,12)
const paint=[0xffbd54,0xfff6d4,0x58ffdf].map(color=>new T.MeshBasicMaterial({color}))
let items=[],selected=-1,placing=false,raw=null,plan=null,route=[],heading=0,revision=0
let mode='fit',history=[],cursor=-1,replay=false,running=false,paused=false,flight='Ready',timer=0
let undo=[],pendingFit=true,previewTimer,drag=null,previous=null
const defaults={kind:'WAYPOINT',alt:200,radius:110,laps:2,direction:'CW',end:215}
const data=()=>raw||{origin:[+$('lat').value,+$('lon').value],items}
const socket=new WebSocket('ws://'+location.host+'/live')
function send(op){
  if(socket.readyState===1)socket.send(JSON.stringify({op,revision,rate:+$('rate').value,data:data()}))
}
function wide(color,dashed){
  const material=new LineMaterial({color,linewidth:dashed?2.6:3.4,dashed,dashSize:8,gapSize:4,fog:false})
  const obj=new Line2(new LineGeometry(),material)
  obj.visible=false
  obj.frustumCulled=false
  scene.add(obj)
  return obj
}
function path(color,dashed=false){
  const material=dashed?new T.LineDashedMaterial({color,dashSize:6,gapSize:3}):new T.LineBasicMaterial({color})
  const obj=new T.Line(new T.BufferGeometry(),material)
  scene.add(obj)
  return obj
}
const target=wide(0xffca65,true),trace=wide(0x4dffdb,false),draft=path(0xb88452),drop=path(0x88bcd2)
function plot(obj,points){
  obj.geometry.dispose()
  if(obj===target){
    obj.visible=points.length>1
    if(!obj.visible)return
    obj.geometry=new LineGeometry().setPositions(points.flatMap(v=>v.toArray()))
    obj.computeLineDistances()
  }else obj.geometry=new T.BufferGeometry().setFromPoints(points)
}
let cap=0,filled=0
function trail(index){
  if(history.length>cap||!cap){
    cap=Math.max(2048,cap*2,history.length)
    trace.geometry.dispose()
    trace.geometry=new LineGeometry().setPositions(new Float32Array(cap*3))
    filled=0
  }
  const a=trace.geometry.attributes
  while(filled+1<history.length){
    const p=history[filled],q=history[filled+1]
    a.instanceStart.setXYZ(filled,p[1],p[2],-p[0])
    a.instanceEnd.setXYZ(filled,q[1],q[2],-q[0])
    a.instanceStart.data.needsUpdate=true
    filled++
  }
  trace.geometry.instanceCount=Math.max(0,index)
  trace.visible=index>0
}
function setView(id){
  mode=id
  for(const b of document.querySelectorAll('nav button'))b.classList.toggle('sel',b.id===id)
  const p=plane.body.position
  if(id==='fit'||id==='top'){
    const box=new T.Box3().setFromPoints([pos(route[0]||[0,0,200]),...items.map(fix),...route.map(pos)])
    const center=box.getCenter(new V()),size=box.getSize(new V())
    const d=Math.max(170,size.length())*1.53/Math.min(1,camera.aspect)
    orbit.target.copy(center)
    camera.position.copy(center).addScaledVector(id==='top'?new V(0,1,.0001):new V(.43,.82,.68).normalize(),d)
  }else{
    orbit.target.copy(p)
    camera.position.copy(p).add(id==='inspect'?new V(-1.2,1.4,2.6):new V(-9,7,14))
  }
  orbit.update()
  if(id==='inspect')$('rig').open=true
}
for(const b of document.querySelectorAll('nav button'))b.onclick=()=>setView(b.id)
function place(on){
  placing=on
  $('add').classList.toggle('sel',on)
  canvas.style.cursor=on?'crosshair':'grab'
  $('hint').textContent=on?'Click to place · Drag a point to move · Esc to exit':'Drag to orbit · Right drag to pan · Wheel to zoom · Drag point to move'
}
$('add').onclick=()=>{if(!raw)place(!placing)}
$('newKind').onchange=()=>place(true)
window.addEventListener('keydown',e=>{if(e.key==='Escape')place(false)})
const ray=new T.Raycaster()
function pointer(e){
  const rect=canvas.getBoundingClientRect()
  ray.setFromCamera(new T.Vector2((e.clientX-rect.left)/rect.width*2-1,1-(e.clientY-rect.top)/rect.height*2),camera)
}
function locate(e,h){
  pointer(e)
  const v=ray.ray.intersectPlane(new T.Plane(new V(0,1,0),-h),new V())
  return v&&v.length()<30000?{n:Math.round(-v.z),e:Math.round(v.x)}:null
}
canvas.addEventListener('pointerdown',e=>{
  if(e.button!==0||raw||!$('labels').checked&&!placing)return
  pointer(e)
  const hit=markers.visible&&ray.intersectObjects(markers.children,false).find(x=>x.object.visible&&x.object.userData.i>=0)
  if(!hit&&!placing)return
  e.stopImmediatePropagation()
  canvas.setPointerCapture(e.pointerId)
  const index=hit?hit.object.userData.i:-1
  if(index>=0)select(index)
  drag={index,x:e.clientX,y:e.clientY,moved:false}
},true)
canvas.addEventListener('pointermove',e=>{
  if(!drag||drag.index<0||Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<3)return
  const p=items[drag.index],q=locate(e,p.alt)
  if(!q)return
  if(!drag.moved)remember()
  drag.moved=true
  Object.assign(p,q)
  refresh()
})
function release(e){
  if(!drag)return
  if(drag.index<0&&e.type==='pointerup'){
    const alt=items[selected]?.alt??200,q=locate(e,alt)
    if(q){
      remember()
      items.push({...defaults,...q,kind:$('newKind').value,alt,end:Math.min(500,alt+15)})
      selected=items.length-1
      refresh()
    }else $('summary').textContent='Look down at the altitude plane or use Top.'
  }
  drag=null
}
canvas.addEventListener('pointerup',release)
canvas.addEventListener('pointercancel',release)

function remember(){
  undo.push(structuredClone(data()))
  if(undo.length>50)undo.shift()
}
const keys=['kind','direction','n','e','alt','radius','laps','end']
$('kind').innerHTML=$('newKind').innerHTML
function select(i){
  selected=i
  const p=items[i]
  $('editor').hidden=!p
  if(p){
    for(const k of keys)$(k).value=p[k]
    $('height').value=p.alt
    $('title').textContent='Point '+(i+1)
    $('turn').hidden=['WAYPOINT','LINE'].includes(p.kind)
    $('direction').hidden=$('turn').hidden||p.kind==='SURVEY'
    $('spiral').hidden=p.kind!=='SPIRAL'
  }
  $('rows').replaceChildren(...items.map((item,j)=>{
    const b=document.createElement('button')
    b.classList.toggle('sel',j===i)
    b.textContent=(j+1)+'   '+item.kind
    const alt=document.createElement('span')
    alt.textContent=item.alt+' m'
    b.append(alt)
    b.onclick=()=>select(j)
    return b
  }))
  markers.clear()
  $('tags').replaceChildren()
  const points=[pos(route[0]||[0,0,200]),...items.map(fix)]
  const stems=[]
  points.forEach((v,j)=>{
    const obj=new T.Mesh(ball,paint[j===0?2:j-1===i?1:0])
    obj.position.copy(v)
    obj.userData.i=j-1
    const tag=document.createElement('div')
    tag.className='tag'+(j&&j-1===i?' sel':'')
    tag.textContent=(j?j+' · ':'START · ')+Math.round(v.y)+' m'
    $('tags').append(tag)
    obj.userData.tag=tag
    markers.add(obj)
    stems.push(v,new V(v.x,0,v.z))
  })
  plot(drop,stems)
  drop.isLineSegments=true
}
function refresh(){
  revision++
  plan=null
  route=[]
  plot(target,[])
  plot(draft,[new V(0,200,0),...items.map(fix)])
  select(selected)
  $('add').disabled=$('newKind').disabled=$('lat').disabled=$('lon').disabled=!!raw
  $('summary').textContent=raw?'Checking imported WGS84 plan…':items.length?'Validating…':'Select Place point to begin'
  clearTimeout(previewTimer)
  if(raw||items.length)previewTimer=setTimeout(()=>send('preview'),80)
}
function load(v){
  if(!Array.isArray(v.origin)||!(Array.isArray(v.commands)||Array.isArray(v.items)))throw Error('Expected origin and commands or items')
  const next=(v.items||[]).map(p=>{
    if(![p.n,p.e,p.alt].every(Number.isFinite))throw Error('Check point coordinates')
    return {...defaults,...p}
  })
  raw=v.commands?v:null
  items=next
  selected=items.length-1
  ;[$('lat').value,$('lon').value]=v.origin
  pendingFit=true
  place(false)
  refresh()
}
for(const key of keys)$(key).onchange=()=>{
  remember()
  items[selected][key]=['kind','direction'].includes(key)?$(key).value:+$(key).value
  refresh()
}
$('height').onpointerdown=remember
$('height').oninput=()=>{items[selected].alt=+$('height').value;refresh()}
for(const id of ['lat','lon'])$(id).onchange=refresh
for(const [key,d] of [['up',-1],['down',1]])$(key).onclick=()=>{
  const j=selected+d
  if(!items[j])return
  remember()
  ;[items[j],items[selected]]=[items[selected],items[j]]
  selected=j
  refresh()
}
$('del').onclick=()=>{remember();items.splice(selected,1);selected=Math.min(selected,items.length-1);refresh()}
$('undo').onclick=()=>{if(undo.length)load(undo.pop())}
$('clear').onclick=()=>{remember();load({origin:data().origin,items:[]});setView('top');place(true)}
$('load').onclick=()=>{try{remember();load(JSON.parse($('json').value))}catch(e){$('summary').textContent=e.message}}
function download(v,name){
  if(!v)return
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([JSON.stringify(v,null,2)],{type:'application/json'}))
  a.download=name+'.json'
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
$('save').onclick=()=>download(data(),'rev8-editor')
$('export').onclick=()=>download(plan,'mission')

const channels=['Roll','Pitch','Yaw','Left motor','Right motor'].map((name,i)=>{
  const label=document.createElement('label'),range=document.createElement('input')
  label.append(name,range)
  range.type='range'
  range.min=i<3?-1:0
  range.max=1
  range.step=.01
  range.value=0
  range.oninput=()=>{$('manual').checked=true}
  $('mix').append(label)
  return range
})
$('neutral').onclick=()=>{channels.forEach(c=>c.value=0);$('manual').checked=true}
function live(){
  replay=false
  cursor=-1
  $('manual').checked=false
  $('play').textContent='▶ Replay'
  trail(history.length-1)
}
function reset(){
  filled=0
  history=[]
  running=paused=false
  flight='Ready'
  live()
  $('seek').max=0
  $('seek').value=0
}
$('start').onclick=()=>send('start')
$('reset').onclick=()=>{send('reset');reset();setView('fit')}
$('apply').onclick=()=>send('apply')
$('pause').onclick=()=>{
  if(!running&&!paused)return
  paused=!paused
  running=!paused
  flight=paused?'Paused':'Flying'
  live()
  send(paused?'pause':'resume')
}
$('rate').onchange=()=>send('rate')
$('now').onclick=live
function seek(i){
  cursor=i
  timer=history[i][7]
  trail(i)
  $('manual').checked=false
}
$('seek').oninput=()=>{replay=false;seek(+$('seek').value)}
$('play').onclick=()=>{
  if(running)$('pause').click()
  if(cursor<0||cursor>=history.length-1)seek(0)
  replay=!replay
}
$('preset').onchange=()=>{
  const kind=['','ORBIT','SPIRAL','FIGURE8','SURVEY','HOLD'][$('preset').selectedIndex]
  if(!kind)return
  remember()
  const demo=kind==='SURVEY'?[{...defaults,kind,n:700,e:0,radius:60,laps:6}]:
    [{...defaults,n:280,e:0},{...defaults,n:420,e:110,kind,laps:kind==='FIGURE8'?1:2,end:250}]
  load({origin:data().origin,items:demo})
  $('preset').selectedIndex=0
}
socket.onopen=()=>{
  $('link').textContent='Local simulation'
  load({origin:[10,76],items:[{...defaults,n:280,e:0},{...defaults,n:420,e:110,kind:'ORBIT'}]})
}
socket.onclose=()=>{$('link').textContent='Disconnected · refresh to retry';running=paused=false}
socket.onmessage=e=>{
  const msg=JSON.parse(e.data)
  if(msg.error){
    if(msg.revision===revision)$('summary').textContent=msg.error
    return
  }
  if(msg.plan){
    if(msg.event==='start'){reset();running=true;flight='Flying';place(false)}
    if(msg.revision!==revision)return
    plan=msg.plan
    route=msg.line
    heading=msg.heading
    plot(target,route.map(pos))
    plot(draft,[])
    select(selected)
    $('summary').textContent=Math.round(msg.length)+' m  ·  '+Math.ceil(msg.seconds)+' s budget  ·  '+(raw?'WGS84 · edit JSON':msg.event==='apply'?'Applied':'Valid')
    $('link').textContent=msg.mode
    if(pendingFit){setView('fit');pendingFit=false}
  }
  if(msg.state){
    history.push(msg.state)
    if(cursor<0)trail(history.length-1)
    $('seek').max=history.length-1
    if(!paused)flight=msg.status
    if(msg.status!=='Flying'){running=paused=false;flight=msg.status}
  }
}
const rad=180/Math.PI
const clock=new T.Clock()
let lastHUD=''
function render(){
  requestAnimationFrame(render)
  const dt=Math.min(.1,clock.getDelta())
  if(replay){
    timer+=dt*+$('rate').value
    while(cursor<history.length-1&&history[cursor+1][7]<=timer)cursor++
    if(cursor===history.length-1)replay=false
    trail(cursor)
  }
  const state=history[cursor<0?history.length-1:cursor]||[...(route[0]||[0,0,200]),0,0,0,heading,0,0,0,0,0,0,0]
  let [n,e,h,v,r,p,y,t,xte,l,b,a,tr,tl]=state
  const override=$('manual').checked&&!running&&!replay
  if(override){
    const [roll,pitch,yaw,m1,m2]=channels.map(x=>+x.value)
    const clip=x=>Math.max(-1,Math.min(1,x))
    a=roll;tr=clip(pitch+yaw);tl=clip(pitch-yaw);l=m1;b=m2
  }
  const center=pos(state)
  plane.body.position.copy(center)
  plane.body.rotation.set(p,-y,-r,'YXZ')
  plane.animate([-20*a,-20*a,25*tr,-25*tl],[l,b],override?dt:replay?dt:running&&cursor<0?dt:0)
  if(mode==='chase'){
    orbit.target.copy(center)
    camera.position.copy(center).add(new V(-Math.sin(y)*6,1.8,Math.cos(y)*6))
  }else if((mode==='track'||mode==='inspect')&&previous){
    const delta=center.clone().sub(previous)
    orbit.target.add(delta)
    camera.position.add(delta)
  }
  previous=center
  orbit.update()
  camera.updateMatrixWorld()
  const distance=camera.position.distanceTo(center)
  const scale=$('actual').checked||['inspect','chase'].includes(mode)?1:Math.max(1,distance*.049)
  plane.body.scale.setScalar(scale)
  $('scale').textContent='Aircraft ×'+scale.toFixed(1)
  grid.visible=$('grid').checked
  const show=$('labels').checked&&mode!=='inspect'
  markers.visible=drop.visible=show
  $('tags').hidden=!show
  for(const m of markers.children){
    const d=m.position.distanceTo(camera.position)
    const point=m.position.clone().project(camera),tag=m.userData.tag
    m.scale.setScalar(d*7/world.clientHeight)
    m.visible=(m.userData.i>=0||center.distanceTo(m.position)>scale*.75)&&d>5&&point.z>=-1&&point.z<=1&&Math.abs(point.x)<1&&Math.abs(point.y)<1
    tag.hidden=!m.visible
    tag.style.left=(point.x+1)*50+'%'
    tag.style.top=(1-point.y)*50+'%'
  }
  $('needle').style.transform='rotate('+orbit.getAzimuthalAngle()+'rad)'
  $('start').disabled=$('export').disabled=$('apply').disabled=!plan
  $('pause').textContent=paused?'Resume':'Pause'
  $('pause').disabled=!running&&!paused
  $('play').disabled=!history.length
  $('play').textContent=replay?'Ⅱ Replay':'▶ Replay'
  $('seek').disabled=!history.length||running
  $('seek').value=cursor<0?Math.max(0,history.length-1):cursor
  $('clock').textContent=t.toFixed(1)+' s'
  for(const el of [...channels,$('manual'),$('neutral')])el.disabled=running||replay
  const hud=[['Status',override?'Manual':cursor>=0?'Replay':flight],['MSL · m',h.toFixed(1)],['IAS · m/s',v.toFixed(1)],
    ['Bank',(r*rad).toFixed(1)+'°'],['Pitch',(p*rad).toFixed(1)+'°'],['HDG',Math.round((y*rad+360)%360)+'°'],
    ['XTE · m',xte.toFixed(1)],['Tail R/L °',Math.round(tr*25)+' / '+Math.round(tl*25)],['Power L/R %',Math.round(l*100)+' / '+Math.round(b*100)]]
  if(state.length>=17){
    hud.push(['Target MSL',state[14].toFixed(1)+' m'],['Climb / target m/s',state[15].toFixed(2)+' / '+state[16].toFixed(2)])
    hud.find(row=>row[0].startsWith('Tail'))[1]=(tr*25).toFixed(2)+' / '+(tl*25).toFixed(2)
  }
  const key=JSON.stringify(hud)
  if(lastHUD!==key){
    $('hud').replaceChildren(...hud.map(([name,value])=>{
      const el=document.createElement('div'),small=document.createElement('small')
      small.textContent=name;el.append(small,value);return el
    }))
    lastHUD=key
  }
  scene.fog.density=.16/Math.max(900,camera.position.distanceTo(orbit.target))
  for(const obj of [target,trace])obj.material.resolution.set(world.clientWidth,world.clientHeight)
  target.material.dashScale=750/Math.max(100,camera.position.distanceTo(orbit.target))
  renderer.render(scene,camera)
}
render()
