import * as T from 'three'
import {OrbitControls} from './OrbitControls.js'
import {aircraft} from './aircraft.js'

const $=id=>document.getElementById(id),box=$('viewport'),V=T.Vector3
const colors=['#5bf29d','#5baefe','#ffae54','#d29aff']
const scene=new T.Scene(),camera=new T.PerspectiveCamera(47,1,.04,120000)
const drawCanvas=document.createElement('canvas')
box.append(drawCanvas)
let renderer,ctx
if(drawCanvas.getContext('webgl2',{antialias:true})){
  renderer=new T.WebGLRenderer({canvas:drawCanvas,antialias:true,logarithmicDepthBuffer:true})
  renderer.setPixelRatio(Math.min(1.5,devicePixelRatio))
}else{
  const flat=document.createElement('canvas');drawCanvas.replaceWith(flat);ctx=flat.getContext('2d')
  $('key').textContent='2D fallback · north up'
}
const orbit=new OrbitControls(camera,renderer?drawCanvas:ctx.canvas)
orbit.minDistance=1;orbit.maxDistance=50000
scene.background=new T.Color(0x142d40)
scene.add(new T.HemisphereLight(0xf3fbff,0x97b9cd,2))
const sun=new T.DirectionalLight(0xfff5dd,2.1);sun.position.set(-3,8,4);scene.add(sun)
scene.add(new T.GridHelper(50000,500,0x40657a,0x254658))
const planes=await Promise.all(colors.map(()=>aircraft()))
function path(color,dash){
 const line=new T.Line(new T.BufferGeometry(),dash?new T.LineDashedMaterial({color,dashSize:9,gapSize:6}):new T.LineBasicMaterial({color}))
 scene.add(line);return line
}
const target=path('#ffd881',true),trails=colors.map(c=>path(c,false))
const loc=s=>new V(s[1],s[2],-s[0])
function plot(obj,points){
 obj.geometry.dispose();obj.geometry=new T.BufferGeometry().setFromPoints(points)
 if(obj===target)obj.computeLineDistances()
}
let tab='live',focus=0,cameraMode='chase',route=[],flights=[],meta={},stream={},models={},match={},old='',chartTime=0
let pinned=null, liveMode='chase', sentFocus=-1
const $ws=path=>new WebSocket('ws://'+location.host+path)
let ws,comparison
const send=(op,args={})=>{if(ws?.readyState===1)ws.send(JSON.stringify({op,...args}))}
let custom={origin:[10,76],items:[{kind:'WAYPOINT',n:280,e:0,alt:200},{kind:'ORBIT',n:420,e:110,alt:200,radius:110,direction:'CW',laps:2}]}
const labels=planes.map(({body},i)=>{
 scene.add(body)
 body.traverse(n=>{if(n.material?.color.getHex()===0xd2e5ef)n.material.color.set(colors[i])})
 const b=document.createElement('button')
 b.style.color=colors[i];b.onclick=()=>choose(i);$('labels').append(b)
 return b
})
function choose(i){
 focus=i
 if(tab!=='compare'){pinned=i;syncFocus()}
 if(tab==='live'||tab==='compare')view(cameraMode==='chase'?'chase':'follow')
}
function syncFocus(){
 const scores=stream.frame?.scores
 if(!scores?.length||tab==='compare')return
 if(pinned>=scores.length)pinned=null
 const best=Math.max(...scores)
 focus=pinned??(scores[focus]===best?focus:scores.indexOf(best))
 if(focus!==sentFocus){send('select',{value:focus});sentFocus=focus}
 $('chase').textContent=pinned===null?'Chase leader':'Chase leader ↗'
}
function view(mode){
 cameraMode=mode
 if(tab==='live')liveMode=mode
 for(const id of ['all','top','follow','chase'])$(id).classList.toggle('active',id===mode)
 const bounds=new T.Box3().setFromPoints(route.length?route:[new V(0,200,0),new V(0,200,-700)])
 bounds.getCenter(orbit.target)
 const d=Math.max(120,bounds.getSize(new V()).length())*1.42/Math.min(1,camera.aspect)
 camera.position.copy(orbit.target).addScaledVector(mode==='top'?new V(0,1,.0001):new V(.52,.86,.51).normalize(),d)
 if(mode==='follow'&&flights[focus]){
   orbit.target.copy(loc(flights[focus].state));camera.position.copy(orbit.target).add(new V(-4,3,6))
 }
 orbit.update()
}
for(const b of $('camera').children)b.onclick=()=>view(b.id)
$('chase').onclick=()=>{
 if(tab==='live'){pinned=null;syncFocus()}
 view('chase')
}
let spread=true
$('separate').onclick=()=>{spread=!spread;$('separate').classList.toggle('active',spread)}
const links=colors.map(color=>{
 const a=path(color,false)
 plot(a,[new V(),new V()])
 a.frustumCulled=false
 return a
})
new ResizeObserver(()=>{
 if(!box.clientWidth||!box.clientHeight)return
 camera.aspect=box.clientWidth/box.clientHeight;camera.updateProjectionMatrix()
 if(renderer)renderer.setSize(box.clientWidth,box.clientHeight)
 else{ctx.canvas.width=box.clientWidth;ctx.canvas.height=box.clientHeight}
}).observe(box)
function reset(line=[]){
 route=line.map(loc)
 plot(target,route)
 flights=[];focus=0
 trails.forEach(t=>plot(t,[]))
 view(tab==='live'?liveMode:'all')
}
function update(states){
 if(!states)return
 flights=states.map((s,i)=>{
   let pts=flights[i]?.points||[]
   if(flights[i]?.state[7]>s[7])pts=[]
   if(!pts.length||pts.at(-1).distanceTo(loc(s))>.15){
     pts.push(loc(s));if(pts.length>3000)pts.splice(0,1000)
     plot(trails[i],pts)
   }
   return {state:s,points:pts}
 })
 if(focus>=flights.length)focus=0
}
function canvas2(){
 const pts=route.length?route:[new V(0,200,0),new V(0,200,-700)]
 const bb=new T.Box3().setFromPoints(pts),c=bb.getCenter(new V()),size=bb.getSize(new V())
 const w=ctx.canvas.width,h=ctx.canvas.height,k=.8*Math.min(w/Math.max(120,size.x),h/Math.max(120,size.z))
 const xy=p=>[w/2+(p.x-c.x)*k,h/2+(p.z-c.z)*k]
 ctx.fillStyle='#142d40';ctx.fillRect(0,0,w,h)
 function line(list,col){ctx.strokeStyle=col;ctx.beginPath();for(const p of list)ctx.lineTo(...xy(p));ctx.stroke()}
 line(pts,'#ffd881')
 flights.forEach((f,i)=>{line(f.points,colors[i]);ctx.fillStyle=colors[i];ctx.beginPath();ctx.arc(...xy(loc(f.state)),6,0,7);ctx.fill()})
 return xy
}
const clock=new T.Clock()
function render(){
 requestAnimationFrame(render)
 const dt=Math.min(.08,clock.getDelta())
 if(!['live','compare'].includes(tab))return
 const s=flights[focus]?.state
 if(s&&['follow','chase'].includes(cameraMode)){
    const p=loc(s)
    if(cameraMode==='chase')camera.position.copy(p).add(new V(-Math.sin(s[6])*6,2,Math.cos(s[6])*6))
    else camera.position.add(p.clone().sub(orbit.target))
    orbit.target.copy(p)
 }
 orbit.update();camera.updateMatrixWorld()
 const xy=ctx?canvas2():null
 const apart=spread&&!ctx&&['all','top'].includes(cameraMode)
 if(!ctx)$('key').textContent=apart?'Gold = target. Colored leaders point to actual positions. Aircraft enlarged.':'Reference in gold. Aircraft centered on recorded positions.'
 const right=new V(1,0,0).applyQuaternion(camera.quaternion)
 let used=[]
 planes.forEach(({body,animate},i)=>{
    const f=flights[i],l=labels[i]
    links[i].visible=false;body.visible=!!f;l.hidden=!f
    if(!f)return
    const a=f.state,p=loc(a)
    body.position.copy(p);body.rotation.set(a[5],-a[6],-a[4],'YXZ')
    const d=p.distanceTo(camera.position)
    body.scale.setScalar(Math.max(1,d*(apart ? .036 : .026)))
    if(apart){
      const offset=(i-(flights.length-1)/2)*d*.15
      body.position.addScaledVector(right,offset)
      const line=links[i],a=line.geometry.attributes.position
      a.setXYZ(0,p.x,p.y,p.z);a.setXYZ(1,...body.position.toArray())
      a.needsUpdate=true;line.visible=true
    }
    animate([-20*a[11],-20*a[11],25*a[12],-25*a[13]],[a[9],a[10]],dt)
    const q=body.position.clone().project(camera)
    if(!ctx&&q.z>1){l.hidden=true;return}
    let [x,y]=xy?xy(p):[(q.x+1)*box.clientWidth/2,(1-q.y)*box.clientHeight/2]
    y-=apart?33:14
    while(used.some(([u,v])=>Math.abs(u-x)<78&&Math.abs(v-y)<30))y-=31
    used.push([x,y]);l.textContent='0'+(i+1)+' · '+Math.round(a[2])+'m'
    l.style.left=x+'px';l.style.top=y+'px'
 })
 if(renderer)renderer.render(scene,camera)
}
view('chase');render()
function chart(canvas,name,series,col='#5befce'){
 const w=canvas.width=canvas.clientWidth||270,h=canvas.height=canvas.clientHeight||120
 const c=canvas.getContext('2d')
 c.fillStyle='#afc9dd';c.font='12px system-ui';c.fillText(name,8,18)
 if(!series.length)return
 const min=Math.min(...series),max=Math.max(...series)
 c.strokeStyle=col;c.lineWidth=2;c.beginPath()
 series.forEach((x,i)=>c.lineTo(12+(w-30)*i/Math.max(1,series.length-1),h-15-(h-55)*(x-min)/Math.max(.001,max-min)))
 c.stroke();c.fillText(series.at(-1).toFixed(2),w-72,18)
}
function brain(){
 const canvas=$('neurons'),layers=stream.layers,weights=stream.weights
 if(!layers?.length||!weights?.length)return
 const w=canvas.width=canvas.clientWidth,h=canvas.height=canvas.clientHeight
 const g=canvas.getContext('2d')
 const xy=(l,j)=>[50+l*(w-180)/3,25+(j+.5)*(h-40)/layers[l].length]
 g.font='13px system-ui'
 weights.forEach((layer,l)=>layer.forEach((row,j)=>{
   const links=row.map((v,i)=>[i,v]).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).slice(0,4)
   for(const [k,v] of links){
     g.strokeStyle=v>0?'#47ecd0':'#ff886a'
     g.globalAlpha=Math.min(.65,.1+Math.abs(v)*1.5)
     g.beginPath();g.moveTo(...xy(l,k));g.lineTo(...xy(l+1,j));g.stroke()
   }
 }))
 layers.forEach((layer,l)=>{
   g.globalAlpha=1;g.fillStyle='white';g.fillText(['Input','Hidden 1','Hidden 2','Control'][l],xy(l,0)[0]-20,14)
   layer.forEach((v,i)=>{
     g.globalAlpha=Math.min(1,.28+Math.abs(v));g.fillStyle=v>=0?'#47ecd0':'#ff886a'
     const [x,y]=xy(l,i);g.beginPath();g.arc(x,y,l===3?8:Math.min(4,h/160),0,7);g.fill()
     if(l===3){g.globalAlpha=1;g.fillText(['Roll','Pitch','Yaw','Power','Split'][i]+' '+v.toFixed(2),x+14,y+4)}
   })
 })
 $('which').textContent='Agent '+(focus+1)
}
function showWind(s){
 $('wind').hidden=!s
 if(!s)return
 const north=s[21],east=s[22],speed=Math.hypot(north,east)
 const bearing=(Math.atan2(east,north)*180/Math.PI+360)%360
 const direction=['N','NE','E','SE','S','SW','W','NW'][Math.round(bearing/45)%8]
 $('windTitle').textContent='WIND · 0'+(focus+1)
 $('windSpeed').textContent=speed.toFixed(2)+' m/s'
 $('windDir').textContent=speed<.005?'Calm':'To '+direction+' · '+Math.round(bearing)%360+'°'
 $('arrow').style.visibility=speed<.005?'hidden':'visible'
 $('arrow').style.transform='rotate('+bearing+'deg)'
}
function hud(){
 const cmp=tab==='compare',s=flights[focus]?.state
 showWind(s)
 $('status').textContent=meta.phase||'Ready'
 $('step').textContent=meta.workers?meta.workers+' env · '+meta.steps.toLocaleString()+' local steps · '+meta.updates+' updates':'CPU · local'
 $('pause').textContent=meta.phase==='Paused'?'Resume':'Pause'
 $('begin').disabled=!['Ready','Stopped and saved'].includes(meta.phase)&&!meta.phase?.startsWith('Error')
 $('title').textContent=cmp?'Matched conditions':'Training fleet'
 $('detail').textContent=cmp?'Comparison':'Session'
 if(s){
 const info=[['Altitude',s[2].toFixed(1)+' m'],['Target',s[14].toFixed(1)+' m'],['IAS',s[3].toFixed(1)],['Climb',s[15].toFixed(2)],['Bank',Math.round(s[4]*57.3)+'°'],['AoA',s[17].toFixed(1)+'°'],['Load',s[18]?.toFixed(2)??'—'],['Wh est.',s[19]?.toFixed(1)??'—'],['Tail R/L',[s[12],s[13]].map(v=>(25*v).toFixed(1)).join('/')]]
 $('instruments').innerHTML=info.map(([a,b])=>'<div><small>'+a+'</small>'+b+'</div>').join('')
 }
 const fleet=cmp?flights.map(f=>f.state):stream.frame?.states||[]
 if($('fleet').children.length!==fleet.length)$('fleet').replaceChildren(...fleet.map((_,i)=>{
    const b=document.createElement('button');b.onclick=()=>choose(i);return b
 }))
 fleet.forEach((a,i)=>{
  const b=$('fleet').children[i];b.style.color=colors[i];b.classList.toggle('active',i===focus)
  const m=match.metrics?.[i]
  b.textContent=cmp&&m?(match.models[i]+' · '+m[0]+'\nXTE '+m[1].toFixed(1)+' m · Alt '+m[2].toFixed(1)+' m\nIAS error '+m[3].toFixed(2)+' m/s\nBank '+m[4].toFixed(1)+'° · Sat '+m[5].toFixed(1)+'%\n'+m[6].toFixed(2)+' Wh estimated'):
    ('0'+(i+1)+'  '+['Nominal','Heading','Altitude','Wind / offset'][i]+'　'+a[7].toFixed(1)+' s\n'+a[3].toFixed(1)+' m/s · XTE '+a[8].toFixed(1)+' m\nScore '+stream.frame.scores[i].toFixed(1)+' · Power '+Math.round(50*(a[9]+a[10]))+'%')
 })
 $('report').textContent=cmp?'Errors are RMS over the flight.\nSat is time at a tail stop.':meta.stage?
   meta.stage+' ('+meta.stage_index+'/'+meta.stages+') · round '+meta.round+'\n'+meta.episodes+' episodes · '+meta.inherited+' inherited steps\n'+meta.validation:'Start training to see live flights.'
 $('events').textContent=cmp?'':(stream.events||[]).slice(-4).reverse().map(x=>'0'+x.agent+'  '+x.reason+' · '+x.reward).join('\n')
 $('trend').hidden=cmp
 $('resources').textContent=(meta.sps||0)+' steps/s | '+(meta.ram||0)+' MB | '+(meta.cpu||0)+'% CPU / local only · '+(meta.saved?'Saved '+meta.saved:'No local update yet')
 if(tab==='net')brain()
 if(performance.now()-chartTime>500){
    chartTime=performance.now()
    const h=stream.history||[]
    chart($('trend'),'Episode return',h.map(e=>e.reward))
    if(tab==='analytics'){
     const values=h.map((e,i)=>h.slice(Math.max(0,i-9),i+1))
     const plots=[['Episode return',h.map(e=>e.reward)],['Survival % · last 10',values.map(v=>100*v.filter(e=>e.success).length/v.length)],
       ['Route completion % / last 10',values.map(v=>100*v.filter(e=>e.complete).length/v.length)],['Return · last 10',values.map(v=>v.reduce((a,b)=>a+b.reward,0)/v.length)]]
     plots.forEach(([name,arr],i)=>chart($('graphs').children[i],name,arr,colors[i]))
     $('terms').textContent=Object.entries(stream.frame?.components||{}).map(([k,v])=>k+'  '+v.toFixed(3)).join('\n')
    }
 }
}
for(let i=0;i<4;i++)$('graphs').append(document.createElement('canvas'))
function switchPage(id){
 tab=id
 if(id==='compare')$('chase').textContent='Chase'
 for(const b of $('tabs').children)b.classList.toggle('active',b.dataset.page===id)
 $('stage').hidden=!['live','compare'].includes(id)
 $('toolbar').hidden=['studio','compare'].includes(id)
 $('studio').hidden=$('tools').hidden=id!=='studio'
 $('network').hidden=id!=='net';$('analytics').hidden=id!=='analytics'
 $('sidebar').hidden=id==='studio';$('match').hidden=id!=='compare'
 if(id==='compare'){reset(match.line);update(match.states)}
 else if(id==='live'){reset(stream.line);update(stream.frame?.states)}
 syncFocus()
 hud()
}
for(const b of $('tabs').children)b.onclick=()=>switchPage(b.dataset.page)
function options(){
 const choices={agile:'Agile · experimental',baseline:'Bundled baseline',last:'Last saved',current:'Current training',feedback:'Feedback controller'}
 for(const [j,id] of ['model','m0','m1','m2'].entries()){
   const node=$(id),key=node.value||['agile','feedback','baseline','agile'][j]
   node.replaceChildren()
   for(const [k,v] of Object.entries({...choices,...Object.fromEntries(Object.keys(models).filter(x=>!choices[x]).map(x=>[x,x]))})){
    const o=new Option(v,k)
    o.disabled=k==='current'?!meta.workers:k!=='feedback'&&!models[k]
    node.add(o)
   }
   if(id==='m2')node.add(new Option('Skip third flight','skip'))
   node.value=node.querySelector('[value="'+key+'"]')?key:'last'
 }
 source()
}
function source(){
 const k=$('model').value,m=k==='current'?meta:models[k]
 $('source').textContent=m?[(m.steps||0)+' steps',m.stage||m.passed?.at(-1)||'Pilot',m.validation||'Experimental'].join(' · '):'Feedback'
 $('studio').contentWindow.postMessage({model:k,ias:+$('ias').value},location.origin)
}
$('studio').onload=source
$('model').onchange=$('ias').onchange=source
$('refresh').onclick=()=>{send('models');source()}
window.addEventListener('message',e=>{if(e.origin===location.origin&&e.data?.mission)custom=e.data.mission})
$('race').onclick=()=>{
 comparison?.close();comparison=$ws('/stream')
 comparison.onopen=()=>comparison.send(JSON.stringify({op:'compare',data:custom,models:['m0','m1','m2'].map(id=>$(id).value).filter(x=>x!=='skip'),ias:+$('ias').value}))
 comparison.onmessage=e=>{
  const m=JSON.parse(e.data)
  if(m.error){$('cmpstatus').textContent=m.error;return}
  if(m.line){match={};if(tab==='compare')reset(m.line)}
  Object.assign(match,m)
  if(m.states&&tab==='compare'){update(m.states);hud()}
  $('cmpstatus').textContent=m.metrics?.every(x=>x[0]!=='Flying')?'Finished':'Simulating'
 }
}
$('begin').onclick=()=>{
 pinned=null;liveMode='chase';old='';sentFocus=-1
 send('start',{workers:+$('workers').value,mode:$('course').value})
}
$('save').onclick=()=>{const name=prompt('Save name (optional)','');if(name!==null)send('save',{name})}
$('importBtn').onclick=()=>$('actor').click()
$('actor').onchange=async()=>{
 try{const file=$('actor').files[0];if(file.size>700000)throw Error('Actor file too large')
 send('import',{packet:JSON.parse(await file.text())})}catch(e){$('note').textContent=e.message}
}
for(const id of ['pause','stop'])$(id).onclick=()=>send(id)
$('pace').onchange=()=>send('speed',{value:+$('pace').value})
$('fullscreen').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()
function connect(){
 ws=$ws('/stream')
 ws.onmessage=e=>{
   const m=JSON.parse(e.data)
   if(m.error){$('note').textContent=m.error;return}
   Object.assign(stream,m);meta=m.meta
   if(m.options){models=m.options;options()}
   if(tab==='live'){
    const key=meta.course+' '+meta.round+' '+meta.stage
    if(key!==old){reset(stream.line);old=key}
    update(m.frame.states)
   }
   syncFocus()
   hud()
 }
 ws.onclose=()=>{$('status').textContent='Reconnecting…';setTimeout(connect,2000)}
}
connect()
