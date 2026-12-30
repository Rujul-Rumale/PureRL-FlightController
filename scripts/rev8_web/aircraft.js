import * as T from 'three'

// OpenVSP aft/right/up to scene east/up/south at heading zero, pivot at CG.
const point=(x,y,z)=>[y,z-.005,x-.303]
export async function aircraft(){
  const body=new T.Group(), controls=[], props=[]
  const hinges=await (await fetch('/hinges.json')).json()
  function part(vertices,color,pivot=[0,0,0]){
    const geometry=new T.BufferGeometry()
    geometry.setAttribute('position',new T.Float32BufferAttribute(vertices,3))
    geometry.translate(...pivot.map(v=>-v))
    geometry.computeVertexNormals()
    const mesh=new T.Mesh(geometry,new T.MeshStandardMaterial({color,roughness:.57,metalness:.12}))
    mesh.position.set(...pivot)
    body.add(mesh)
    return mesh
  }
  await Promise.all(['airframe','wing','tail_left','tail_right',...Object.keys(hinges)].map(async name=>{
    const data=new DataView(await (await fetch('/'+name+'.stl')).arrayBuffer())
    const solid=[], left=[], right=[], pods=[]
    for(let j=0;j<data.getUint32(80,true);j++){
      const verts=[]
      for(let k=0;k<9;k++)verts.push(data.getFloat32(96+j*50+k*4,true))
      const [x,y]=verts
      const dest=name!=='airframe'||Math.abs(y)<.1?solid:
        Math.abs(Math.abs(y)-.35)>.024 && x<.201?(y<0?left:right):pods
      for(let k=0;k<9;k+=3)dest.push(...point(...verts.slice(k,k+3)))
    }
    if(name==='airframe'){
      props[0]=part(left,0xffb337,point(.196014,-.35,-.022))
      props[1]=part(right,0xffb337,point(.196014,.35,-.022))
      part(pods,0x418cc4)
    }
    const hinge=hinges[name]
    if(!hinge){part(solid,0xd2e5ef);return}
    const [a,b,c]=hinge.axis
    const mesh=part(solid,name.startsWith('aileron')?0x00e3bc:0xff714c,point(...hinge.origin_mm.map(v=>v/1000)))
    controls[Object.keys(hinges).indexOf(name)]={mesh,axis:new T.Vector3(b,c,a)}
  }))
  return {body,animate(angles,motors,dt){
    controls.forEach(({mesh,axis},i)=>mesh.quaternion.setFromAxisAngle(axis,T.MathUtils.degToRad(angles[i])))
    // Illustrative slow rotation. JSBSim supplies throttle, not shaft RPM.
    props.forEach((mesh,i)=>mesh.rotation.z+=(i?1:-1)*dt*22*motors[i])
  }}
}
