import * as THREE from 'three';
import {GLTFLoader} from './vendor/GLTFLoader.js';
import {OrbitControls} from './vendor/OrbitControls.js';
import {TransformControls} from './vendor/TransformControls.js';
import {installVideoControls} from './video-controls.js?v=20261203-lingbot-map2';

const $=id=>document.getElementById(id),clone=v=>JSON.parse(JSON.stringify(v));
const viewport=$('viewport'),renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));renderer.setClearColor('#101820');viewport.append(renderer.domElement);
const world=new THREE.Scene(),camera=new THREE.PerspectiveCamera(45,1,.005,10000);camera.up.set(0,0,1);
const orbit=new OrbitControls(camera,renderer.domElement);orbit.enableDamping=true;orbit.dampingFactor=.12;
const gizmo=new TransformControls(camera,renderer.domElement);gizmo.setSize(.85);world.add(gizmo);
const sceneFrame=new THREE.Group();world.add(sceneFrame);
const boxLayer=new THREE.Group(),floorLayer=new THREE.Group(),trajectoryLayer=new THREE.Group(),sequenceLayer=new THREE.Group();sceneFrame.add(boxLayer,floorLayer,trajectoryLayer,sequenceLayer);
let manifest,current,cloud,selected=null,groups=new Map(),photo=new Image(),loadingToken=0,mode='translate',dragStart=null;
let videoControls,activeCameraMarker;
const cache=new Map(),corners=[];
for(const x of [-.5,.5])for(const y of [-.5,.5])for(const z of [-.5,.5])corners.push(new THREE.Vector3(x,y,z));
const edges=[];for(let i=0;i<8;i++)for(let j=i+1;j<8;j++)if(corners[i].toArray().filter((n,k)=>n!==corners[j].getComponent(k)).length===1)edges.push([i,j]);
const uniforms={pointSize:{value:2},foregroundOnly:{value:true},isolate:{value:false},boxCenter:{value:new THREE.Vector3()},boxHalf:{value:new THREE.Vector3(1,1,1)},worldToBox:{value:new THREE.Matrix3()}};
const pointMaterial=new THREE.ShaderMaterial({uniforms,vertexColors:true,vertexShader:`
 attribute float foreground; varying vec3 rgb; varying float keep;
 uniform float pointSize; uniform bool foregroundOnly; uniform bool isolate;
 uniform vec3 boxCenter; uniform vec3 boxHalf; uniform mat3 worldToBox;
 void main(){rgb=color;keep=1.;if(foregroundOnly&&foreground<.5)keep=0.;
 vec3 local=worldToBox*(position-boxCenter);if(isolate&&any(greaterThan(abs(local),boxHalf)))keep=0.;
 gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);gl_PointSize=pointSize;}
 `,fragmentShader:`varying vec3 rgb;varying float keep;void main(){if(keep<.5||length(gl_PointCoord-vec2(.5))>.5)discard;gl_FragColor=vec4(rgb,1.);}`});

function notify(text,error=false){$('message').textContent=text;$('message').style.color=error?'#ff9e9e':'#72dfcf';}
function key(){return 'genrecon-demo-boxes-v1:'+current.data.id;}
function selectedBox(){return current?.boxes.find(b=>String(b.node_id)===selected);}
function activeView(){return current.data.views?.[current.viewIndex] || current.data;}
function snapshot(){return clone(current.boxes);}
function hasEdits(){return JSON.stringify(current.boxes)!==JSON.stringify(current.original)||current.cropScale!==current.data.default_crop_scale;}
function persist(){
 const value={objects:current.boxes,crop_scale:current.cropScale};
 try{localStorage.setItem(key(),JSON.stringify(value));}catch(e){notify('Browser storage is full. Download or save a revision.',true);}
 $('saveState').textContent=hasEdits()?'Unsaved revision':'Original boxes';$('saveState').classList.toggle('dirty',hasEdits());
}
function commit(before){if(JSON.stringify(before)===JSON.stringify(current.boxes))return;current.undo.push(before);if(current.undo.length>60)current.undo.shift();current.redo=[];persist();syncFields();}
function matrixOf(r){return new THREE.Matrix4().set(r[0][0],r[0][1],r[0][2],0,r[1][0],r[1][1],r[1][2],0,r[2][0],r[2][1],r[2][2],0,0,0,0,1);}
function rowsOf(q){const e=new THREE.Matrix4().makeRotationFromQuaternion(q).elements;return [[e[0],e[4],e[8]],[e[1],e[5],e[9]],[e[2],e[6],e[10]]];}
function eulerOf(b){return new THREE.Euler().setFromRotationMatrix(matrixOf(b.perturbed_rotation_matrix_local_to_world),'XYZ');}
function toDisplay(v){sceneFrame.updateMatrix();return v.applyMatrix4(sceneFrame.matrix);}
function toSource(v){sceneFrame.updateMatrix();return v.applyMatrix4(sceneFrame.matrix.clone().invert());}
function cleanBox(b){
 const out=clone(b),s=out.perturbed_size_local_xyz_m,r=out.perturbed_rotation_matrix_local_to_world,c=out.perturbed_center_xyz_m,side=Math.max(...s);
 out.cube_center_xyz_m=clone(c);out.cube_side_m=side;out.cube_rotation_matrix_local_to_world=clone(r);
 out.cube_corners_xyz_m=corners.map(p=>[0,1,2].map(i=>c[i]+side*(r[i][0]*p.x+r[i][1]*p.y+r[i][2]*p.z)));
 out.coordinate_convention='oriented_box_local_xyz_to_original_inference_world';out.source='reviewed in point-cloud editor';return out;
}
function exportScene(){return {...clone(current.data.boxes),objects:current.boxes.map(cleanBox),
 camera_sequence:cameraSequence(),
 viewer_edit:{scene:current.data.id,coordinate_frame:current.data.coordinate_frame,normalization_scale:current.data.normalization_scale,
 floor:clone(current.data.floor),display_floor_leveled:$('levelFloor').checked,object_crop_scale:current.cropScale,cube_policy:'source cube is unexpanded; apply object_crop_scale exactly once during inference',saved_at:new Date().toISOString()}};}
function finiteVector(value,count){return Array.isArray(value)&&value.length===count&&value.every(item=>typeof item==='number'&&Number.isFinite(item));}
function normalizeCameras(list){
 const used=new Set(),frames=[];
 for(const frame of Array.isArray(list)?list:[]){
  if(!finiteVector(frame?.position,3)||!finiteVector(frame?.target,3)||!Number.isFinite(Number(frame.fov))||!(frame.fov>0&&frame.fov<180))continue;
  let id=Number(frame.id);
  if(!Number.isInteger(id)||id<=0||used.has(id))id=frames.length+1;
  while(used.has(id))id+=1;
  used.add(id);
  frames.push({id,label:frame.label||`Keyframe ${frames.length+1}`,fov:Number(frame.fov),near:Number.isFinite(Number(frame.near))?Number(frame.near):.005,far:Number.isFinite(Number(frame.far))?Number(frame.far):10000,
   position:frame.position.map(Number),target:frame.target.map(Number),
   quaternion:finiteVector(frame.quaternion,4)?frame.quaternion.map(Number):[0,0,0,1],
   up:finiteVector(frame.up,3)?frame.up.map(Number):[0,0,1],saved_at:frame.saved_at||null});
 }
 frames.forEach((frame,index)=>{frame.label=`Keyframe ${index+1}`;});
 return frames;
}
function cameraSequence(){return {coordinate_frame:current.data.coordinate_frame,projection:'perspective',fov_axis:'vertical',aspect:'viewport',keyframes:clone(current.cameras||[])};}
function cameraKey(){return 'genrecon-demo-cameras-v1:'+current.data.id;}
function captureCameraFrame(){
 sceneFrame.updateMatrix();
 const frameQuat=new THREE.Quaternion().setFromRotationMatrix(sceneFrame.matrix);
 const position=toSource(camera.position.clone()),target=toSource(orbit.target.clone());
 const quaternion=frameQuat.clone().invert().multiply(camera.quaternion);
 const up=new THREE.Vector3(0,0,1).applyQuaternion(frameQuat.clone().invert());
 if(position.distanceTo(target)<1e-4)target.copy(position).add(new THREE.Vector3(0,0,-1).applyQuaternion(camera.quaternion).applyQuaternion(frameQuat.clone().invert()));
 return {fov:camera.fov,near:camera.near,far:camera.far,position:position.toArray(),target:target.toArray(),quaternion:quaternion.toArray(),up:up.toArray()};
}
function applyCameraFrame(frame){
 const damping=orbit.enableDamping;orbit.enableDamping=false;orbit.update();
 sceneFrame.updateMatrix();
 camera.fov=Number(frame.fov);camera.near=frame.near??camera.near;camera.far=frame.far??camera.far;camera.updateProjectionMatrix();camera.up.set(0,0,1);
 camera.position.fromArray(frame.position);toDisplay(camera.position);
 orbit.target.fromArray(frame.target);toDisplay(orbit.target);
 if(finiteVector(frame.quaternion,4))camera.quaternion.copy(new THREE.Quaternion().setFromRotationMatrix(sceneFrame.matrix)).multiply(new THREE.Quaternion().fromArray(frame.quaternion));
 orbit.update();orbit.enableDamping=damping;
}
function numberSprite(text,color){
 const canvas=document.createElement('canvas');canvas.width=128;canvas.height=64;const ctx=canvas.getContext('2d');
 ctx.fillStyle=color;ctx.beginPath();ctx.arc(32,32,28,0,Math.PI*2);ctx.fill();ctx.fillStyle='#102018';ctx.font='bold 32px sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(text,32,34);
 const sprite=new THREE.Sprite(new THREE.SpriteMaterial({map:new THREE.CanvasTexture(canvas),depthTest:false,transparent:true}));sprite.renderOrder=6;return sprite;
}
function cameraPathOn(){return $('trajectoryToggle').hidden||$('showTrajectory').checked;}
function clearKeyframeMarkers(){for(const child of [...sequenceLayer.children]){sequenceLayer.remove(child);disposeGroup(child);}}
function syncCameraOverlays(){
 const pathOn=cameraPathOn();
 trajectoryLayer.visible=!$('trajectoryToggle').hidden&&$('showTrajectory').checked;
 const showMarks=$('showCameraPath').checked&&pathOn;
 if(!showMarks)clearKeyframeMarkers();
 sequenceLayer.visible=showMarks;
 if(showMarks&&!sequenceLayer.children.length&&current?.cameras?.length)drawCameraPath();
}
function drawCameraPath(){
 clearKeyframeMarkers();
 if(!cameraPathOn()||!$('showCameraPath').checked){sequenceLayer.visible=false;trajectoryLayer.visible=!$('trajectoryToggle').hidden&&$('showTrajectory').checked;return;}
 const frames=current?.cameras||[];if(!frames.length||!current?.data){sequenceLayer.visible=false;return;}
 const radius=boundsFocus(current.data.focus_bounds).radius,positions=frames.map(frame=>new THREE.Vector3().fromArray(frame.position));
 if(positions.length>1){const line=new THREE.Line(new THREE.BufferGeometry().setFromPoints(positions),new THREE.LineBasicMaterial({color:'#f2ba5f',depthTest:false}));line.renderOrder=5;sequenceLayer.add(line);}
 frames.forEach((frame,index)=>{const sprite=numberSprite(String(index+1),frame.id===current.cameraSelected?'#ffffff':'#f2ba5f');sprite.position.copy(positions[index]);sprite.visible=true;const size=radius*.08;sprite.scale.set(size*2,size,1);sequenceLayer.add(sprite);});
 sequenceLayer.visible=true;
 trajectoryLayer.visible=!$('trajectoryToggle').hidden&&$('showTrajectory').checked;
}
function renderCameraList(){
 const frames=current?.cameras||[],list=$('cameraKeys');list.replaceChildren();$('cameraCount').textContent=frames.length?String(frames.length):'';
 frames.forEach((frame,index)=>{
  const button=document.createElement('button');button.type='button';button.className='cameraKey'+(frame.id===current.cameraSelected?' selected':'');
  const name=document.createElement('span');name.textContent=`${index+1}  ${frame.label}`;const meta=document.createElement('small');meta.textContent=`${frame.fov.toFixed(0)}°`;
  button.append(name,meta);button.onclick=()=>{current.cameraSelected=frame.id;applyCameraFrame(frame);renderCameraList();drawCameraPath();};list.append(button);
 });
 const index=frames.findIndex(frame=>frame.id===current?.cameraSelected);
 $('addCamera').disabled=$('addCameraSide').disabled=!current;
 $('updateCamera').disabled=$('removeCamera').disabled=!current||index<0;
 $('cameraUp').disabled=!current||index<=0;$('cameraDown').disabled=!current||index<0||index>=frames.length-1;
}
function storeCamerasLocal(){
 try{localStorage.setItem(cameraKey(),JSON.stringify({...cameraSequence(),nextId:current.cameraNext}));}
 catch(error){notify('Browser storage is full. The keyframes still save with the scene revision.',true);}
}
let cameraSavePending=false,cameraSaveQueued=false;
async function saveCamerasToServer(){
 if(!current)return;
 if(cameraSavePending){cameraSaveQueued=true;return;}
 cameraSavePending=true;
 const id=current.data.id,payload=exportScene(),stamp=JSON.stringify([current.boxes,current.cropScale,current.cameras]);
 try{
  const response=await fetch('api/boxes/'+id,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const value=await response.json();
  if(!response.ok)throw Error(value.detail||value.error||response.statusText);
  if(current?.data.id===id&&JSON.stringify([current.boxes,current.cropScale,current.cameras])===stamp){$('saveState').textContent='Scene saved';$('saveState').classList.remove('dirty');}
 }catch(error){notify('Camera keyframes stay in this browser. Server save failed: '+error.message,true);}
 finally{cameraSavePending=false;if(cameraSaveQueued){cameraSaveQueued=false;saveCamerasToServer();}}
}
function touchCameras(){
 current.cameras.forEach((frame,index)=>{frame.label=`Keyframe ${index+1}`;});
 storeCamerasLocal();renderCameraList();drawCameraPath();saveCamerasToServer();
}
function addCameraKeyframe(){
 if(!current)return;
 const frame={id:current.cameraNext++,saved_at:new Date().toISOString(),...captureCameraFrame()};
 current.cameras.push(frame);current.cameraSelected=frame.id;touchCameras();
 notify(`Keyframe ${current.cameras.length} saved.`);
}
function updateCameraKeyframe(){
 const frame=current?.cameras.find(item=>item.id===current.cameraSelected);if(!frame)return;
 Object.assign(frame,{saved_at:new Date().toISOString(),...captureCameraFrame()});touchCameras();notify(`${frame.label} updated.`);
}
function moveCameraKeyframe(direction){
 const index=current?.cameras.findIndex(frame=>frame.id===current.cameraSelected)??-1,next=index+direction;
 if(index<0||next<0||next>=current.cameras.length)return;
 const [frame]=current.cameras.splice(index,1);current.cameras.splice(next,0,frame);touchCameras();
}
function removeCameraKeyframe(){
 if(!current?.cameras.some(frame=>frame.id===current.cameraSelected))return;
 current.cameras=current.cameras.filter(frame=>frame.id!==current.cameraSelected);
 current.cameraSelected=current.cameras.at(-1)?.id??null;touchCameras();notify('Keyframe removed.');
}
function disposeGroup(group){group.traverse(o=>{o.geometry?.dispose();for(const material of [].concat(o.material||[])){if(!material)continue;for(const map of ['map','metalnessMap','roughnessMap','normalMap','aoMap','emissiveMap'])material[map]?.dispose();material.dispose();}});}
function rebuild(){
 gizmo.detach();for(const group of groups.values()){boxLayer.remove(group);disposeGroup(group);}groups.clear();
 const list=$('objects');list.replaceChildren();
 for(const b of current.boxes){
  const id=String(b.node_id),group=new THREE.Group();group.userData.id=id;
  group.position.fromArray(b.perturbed_center_xyz_m);group.quaternion.setFromRotationMatrix(matrixOf(b.perturbed_rotation_matrix_local_to_world));group.scale.fromArray(b.perturbed_size_local_xyz_m);
  const geometry=new THREE.BoxGeometry(1,1,1),line=new THREE.LineSegments(new THREE.EdgesGeometry(geometry),new THREE.LineBasicMaterial({color:b.color||'#70dcce',depthTest:false,transparent:true,opacity:.85}));
  line.renderOrder=3;group.add(line);group.userData.line=line;
  const hit=new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({color:b.color||'#70dcce',transparent:true,opacity:.012,depthWrite:false,side:THREE.DoubleSide}));hit.userData.id=id;group.add(hit);group.userData.hit=hit;
  const dashed=new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(1,1,1)),new THREE.LineDashedMaterial({color:b.color||'#70dcce',dashSize:.05,gapSize:.035,depthTest:false,transparent:true,opacity:.6}));
  dashed.computeLineDistances();dashed.renderOrder=4;group.add(dashed);group.userData.cube=dashed;
  boxLayer.add(group);groups.set(id,group);
  const button=document.createElement('button');button.className='object';button.dataset.id=id;
  const swatch=document.createElement('span');swatch.className='swatch';swatch.style.background=b.color||'#70dcce';
  const text=document.createElement('span');text.textContent=b.label||'Object';const tag=document.createElement('small');tag.textContent=id;
  button.append(swatch,text,tag);button.onclick=()=>select(id);list.append(button);
 }
 markObjectSources();
 $('objectCount').textContent=current.boxes.length;boxLayer.visible=$('showBoxes').checked;
 if(!groups.has(selected))selected=current.boxes.length?String(current.boxes[0].node_id):null;
 select(selected);updateCubes();
}
function modelKind(id){
 const source=current?.meshSources?.[String(Number(id))];
 if(source==='triverse')return 'triverse';
 if(source==='generated')return 'trellis';
 return '';
}
function markObjectSources(){
 if(!$('objects'))return;
 for(const button of $('objects').children){
  const kind=modelKind(button.dataset.id);
  let badge=button.querySelector('.origin');
  if(!kind){badge?.remove();continue;}
  if(!badge){badge=document.createElement('span');badge.className='origin';const id=button.querySelector('small');button.insertBefore(badge,id);}
  badge.className='origin '+kind;badge.textContent=kind==='triverse'?'Triverse':'Trellis';
 }
}
function updateCubes(){for(const b of current.boxes){const group=groups.get(String(b.node_id)),size=b.perturbed_size_local_xyz_m,side=Math.max(...size)*current.cropScale;group.userData.cube.scale.set(side/size[0],side/size[1],side/size[2]);group.userData.cube.visible=$('cube').checked;}}
function renderTextureViews(){
 const panel=$('textureViews'),list=$('textureViewList');if(!panel||!list)return;
 const views=current?.textureViews?.[String(Number(selected))]||[];
 panel.hidden=!views.length;list.replaceChildren();
 for(const view of views){
  const button=document.createElement('button');button.type='button';button.className='textureView';button.title=view.role;
  const img=document.createElement('img');img.src=view.image;img.alt=view.role;const caption=document.createElement('span');caption.textContent=view.role;
  button.append(img,caption);button.onclick=()=>{$('textureViewImage').src=view.image;$('textureViewCaption').textContent=view.role;$('textureViewDialog').showModal();};
  list.append(button);
 }
}
function select(id){
 selected=id;for(const [identity,g] of groups){g.userData.line.material.color.set(identity===id?'#ffffff':current.boxes.find(b=>String(b.node_id)===identity).color||'#70dcce');g.userData.line.material.opacity=identity===id?1:.65;}
 for(const button of $('objects').children)button.classList.toggle('selected',button.dataset.id===id);
 if(id&&groups.has(id)&&$('showBoxes').checked){gizmo.attach(groups.get(id));setMode(mode);}else gizmo.detach();
 syncFields();syncIsolate();drawPhoto();renderTextureViews();
}
function setMode(value){mode=value;gizmo.setMode(value);gizmo.setSpace('local');gizmo.showX=true;gizmo.showY=true;gizmo.showZ=true;for(const el of document.querySelectorAll('[data-mode]'))el.classList.toggle('active',el.dataset.mode===value);}
function syncFields(){
 const b=selectedBox();for(const el of document.querySelectorAll('#centerFields input,#sizeFields input,#rotationFields input,#label'))el.disabled=!b;
 if(!b){$('label').value='';$('selectionInfo').textContent='No object selected';return;}
 $('label').value=b.label||'';
 for(const [name,field] of [['center','perturbed_center_xyz_m'],['size','perturbed_size_local_xyz_m']])for(let i=0;i<3;i++)$(name+i).value=Number(b[field][i].toFixed(5));
 const angles=eulerOf(b);for(let i=0;i<3;i++)$('rotation'+i).value=Number((angles.toArray()[i]*180/Math.PI).toFixed(3));$('selectionInfo').textContent=`Box ${b.node_id} · ${b.label}`;
 $('undo').disabled=!current.undo.length;$('redo').disabled=!current.redo.length;
}
function syncIsolate(){const b=selectedBox();uniforms.isolate.value=$('isolate').checked&&!!b;if(!b)return;uniforms.boxCenter.value.fromArray(b.perturbed_center_xyz_m);uniforms.boxHalf.value.fromArray(b.perturbed_size_local_xyz_m).multiplyScalar(.5);const r=b.perturbed_rotation_matrix_local_to_world;uniforms.worldToBox.value.set(...r.flat()).transpose();}
function updateFromGroup(){
 const b=selectedBox(),group=groups.get(selected);if(!b||!group)return;
 b.perturbed_center_xyz_m=group.position.toArray();b.perturbed_size_local_xyz_m=group.scale.toArray().map(v=>Math.max(.0001,Math.abs(v)));group.scale.fromArray(b.perturbed_size_local_xyz_m);
 b.perturbed_rotation_matrix_local_to_world=rowsOf(group.quaternion.normalize());
 syncFields();updateCubes();syncIsolate();drawPhoto();
}
gizmo.addEventListener('dragging-changed',e=>{orbit.enabled=!e.value;});
gizmo.addEventListener('mouseDown',()=>{dragStart=snapshot();});
gizmo.addEventListener('objectChange',updateFromGroup);
gizmo.addEventListener('mouseUp',()=>{if(dragStart)commit(dragStart);dragStart=null;});
for(const name of ['center','size'])for(let i=0;i<3;i++){
 const field=document.createElement('input');field.type='number';field.id=name+i;field.step='.01';field.setAttribute('aria-label',name+' '+'XYZ'[i]);if(name==='size')field.min='.0001';
 field.onchange=()=>{const b=selectedBox(),v=Number(field.value);if(!b||!Number.isFinite(v)||(name==='size'&&v<=0)){syncFields();return;}const before=snapshot();b[name==='center'?'perturbed_center_xyz_m':'perturbed_size_local_xyz_m'][i]=v;commit(before);rebuild();};$(name+'Fields').append(field);
}
for(let i=0;i<3;i++){
 const field=document.createElement('input');field.type='number';field.id='rotation'+i;field.step='1';field.setAttribute('aria-label','Rotation '+'XYZ'[i]+' degrees');
 field.onchange=()=>{const b=selectedBox(),v=Number(field.value);if(!b||!Number.isFinite(v)){syncFields();return;}const before=snapshot(),e=eulerOf(b);e['xyz'[i]]=v*Math.PI/180;b.perturbed_rotation_matrix_local_to_world=rowsOf(new THREE.Quaternion().setFromEuler(e));commit(before);rebuild();};$('rotationFields').append(field);
}
$('alignFloor').onclick=()=>{const b=selectedBox();if(!b)return;const before=snapshot(),n=new THREE.Vector3().fromArray(current.data.floor.plane_original_world.normal),r=b.perturbed_rotation_matrix_local_to_world;
 let x=new THREE.Vector3(r[0][0],r[1][0],r[2][0]);x.addScaledVector(n,-x.dot(n));if(x.length()<1e-6)x.set(1,0,0).addScaledVector(n,-n.x);x.normalize();const y=new THREE.Vector3().crossVectors(n,x);b.perturbed_rotation_matrix_local_to_world=[[x.x,y.x,n.x],[x.y,y.y,n.y],[x.z,y.z,n.z]];commit(before);rebuild();};
$('restFloor').onclick=()=>{const b=selectedBox();if(!b)return;const before=snapshot(),floor=current.data.floor.plane_original_world,r=b.perturbed_rotation_matrix_local_to_world,n=floor.normal,c=b.perturbed_center_xyz_m,s=b.perturbed_size_local_xyz_m;
 const half=s.reduce((v,size,j)=>v+size*.5*Math.abs(n.reduce((a,k,i)=>a+k*r[i][j],0)),0),height=n.reduce((v,k,i)=>v+k*c[i],floor.offset)-half;b.perturbed_center_xyz_m=c.map((v,i)=>v-height*n[i]);commit(before);rebuild();};
$('label').onchange=()=>{const b=selectedBox();if(!b)return;const before=snapshot();b.label=$('label').value.trim()||'Object';commit(before);rebuild();};
function projection(b,size=b.perturbed_size_local_xyz_m){
 const rec=activeView().camera,e=rec.world_to_camera,k=rec.intrinsics_rgb_pixels,r=b.perturbed_rotation_matrix_local_to_world,c=b.perturbed_center_xyz_m;
 return corners.map(p=>{const v=[0,1,2].map(i=>c[i]+r[i][0]*p.x*size[0]+r[i][1]*p.y*size[1]+r[i][2]*p.z*size[2]);const q=[0,1,2].map(i=>e[i][0]*v[0]+e[i][1]*v[1]+e[i][2]*v[2]+e[i][3]);return [(k[0][0]*q[0]+k[0][1]*q[1])/q[2]+k[0][2],k[1][1]*q[1]/q[2]+k[1][2],q[2]];});
}
function drawPhoto(){
 if(!current||!photo.complete||!photo.naturalWidth)return;const canvas=$('photo'),ctx=canvas.getContext('2d'),view=activeView();canvas.width=view.width;canvas.height=view.height;ctx.drawImage(photo,0,0,canvas.width,canvas.height);
 const floor=current.data.floor;
 if($('floorRegions').checked&&(!current.data.views||floor.regions_view_index===current.viewIndex)){ctx.fillStyle='#21d9aa44';ctx.strokeStyle='#55ffc9';ctx.lineWidth=3;for(const polygon of floor.regions_pixels){ctx.beginPath();polygon.forEach((p,i)=>i?ctx.lineTo(...p):ctx.moveTo(...p));ctx.closePath();ctx.fill();ctx.stroke();}}
 if(!$('showBoxes').checked)return;
 for(const b of current.boxes){const active=String(b.node_id)===selected;ctx.strokeStyle=b.color||'#70dcce';ctx.lineWidth=active?4:2;
  const draw=(uv,dashed)=>{ctx.setLineDash(dashed?[10,7]:[]);for(const [a,z] of edges){if(uv[a][2]<=0||uv[z][2]<=0)continue;ctx.beginPath();ctx.moveTo(uv[a][0],uv[a][1]);ctx.lineTo(uv[z][0],uv[z][1]);ctx.stroke();}};
  const uv=projection(b);draw(uv,false);
  if($('cube').checked){const side=Math.max(...b.perturbed_size_local_xyz_m)*current.cropScale;draw(projection(b,[side,side,side]),true);}
  ctx.setLineDash([]);const visible=uv.filter(p=>p[2]>0&&p[0]>=0&&p[0]<canvas.width&&p[1]>=0&&p[1]<canvas.height);if(!visible.length)continue;const x=Math.max(0,Math.min(canvas.width-35,visible.reduce((s,p)=>s+p[0],0)/visible.length)),y=Math.max(20,Math.min(canvas.height-4,visible.reduce((s,p)=>s+p[1],0)/visible.length));
  ctx.fillStyle=b.color||'#70dcce';ctx.fillRect(x-3,y-20,30,25);ctx.fillStyle='white';ctx.font='bold 19px sans-serif';ctx.fillText(String(b.node_id),x,y);
 }
}
$('photo').onclick=event=>{if(floorPicking){addFloorPoint(event);return;}const rect=$('photo').getBoundingClientRect(),view=activeView(),x=(event.clientX-rect.left)/rect.width*view.width,y=(event.clientY-rect.top)/rect.height*view.height;const hits=current.boxes.map(b=>{const p=projection(b).filter(q=>q[2]>0);if(!p.length)return null;const xs=p.map(q=>q[0]),ys=p.map(q=>q[1]);return {b,lo:[Math.min(...xs),Math.min(...ys)],hi:[Math.max(...xs),Math.max(...ys)]};}).filter(v=>v&&x>=v.lo[0]&&x<=v.hi[0]&&y>=v.lo[1]&&y<=v.hi[1]).sort((a,b)=>(a.hi[0]-a.lo[0])*(a.hi[1]-a.lo[1])-(b.hi[0]-b.lo[0])*(b.hi[1]-b.lo[1]));if(hits.length)select(String(hits[0].b.node_id));};
let pointerStart=null;
renderer.domElement.addEventListener('pointerdown',e=>{pointerStart={x:e.clientX,y:e.clientY,gizmo:!!gizmo.axis};});
renderer.domElement.addEventListener('pointerup',e=>{if(!pointerStart||pointerStart.gizmo||gizmo.dragging||Math.hypot(e.clientX-pointerStart.x,e.clientY-pointerStart.y)>4)return;const rect=renderer.domElement.getBoundingClientRect(),mouse=new THREE.Vector2((e.clientX-rect.left)/rect.width*2-1,-(e.clientY-rect.top)/rect.height*2+1),ray=new THREE.Raycaster();ray.setFromCamera(mouse,camera);const hits=ray.intersectObjects([...groups.values()].map(g=>g.userData.hit));if(hits.length)select(hits[0].object.userData.id);});
function boundsFocus(bounds){const min=new THREE.Vector3().fromArray(bounds[0]),max=new THREE.Vector3().fromArray(bounds[1]);return {center:min.add(max).multiplyScalar(.5),radius:Math.max(.1,new THREE.Vector3().fromArray(bounds[1]).sub(new THREE.Vector3().fromArray(bounds[0])).length()/2)};}
function overview(){const {center,radius}=boundsFocus(current.data.focus_bounds);toDisplay(center);const direction=new THREE.Vector3().subVectors(camera.position,orbit.target);if(direction.length()<.01)direction.set(1,-1,.7);const up=$('levelFloor').checked?new THREE.Vector3(0,0,1):new THREE.Vector3().fromArray(current.data.floor.plane_original_world.normal);direction.addScaledVector(up,Math.max(0,direction.length()*.5-direction.dot(up)));direction.normalize();orbit.target.copy(center);camera.position.copy(center).addScaledVector(direction,radius/Math.sin(THREE.MathUtils.degToRad(camera.fov/2))*1.15);orbit.update();}
function inputView(){
 const view=activeView(),rec=view.camera,m=new THREE.Matrix4().set(...rec.camera_to_world.flat()).multiply(new THREE.Matrix4().makeScale(1,-1,-1));sceneFrame.updateMatrix();m.premultiply(sceneFrame.matrix);camera.position.setFromMatrixPosition(m);camera.quaternion.setFromRotationMatrix(m);
 camera.fov=THREE.MathUtils.radToDeg(2*Math.atan(view.height/(2*rec.intrinsics_rgb_pixels[1][1])));camera.updateProjectionMatrix();
 const direction=new THREE.Vector3(0,0,-1).applyQuaternion(camera.quaternion);const center=toDisplay(boundsFocus(current.data.focus_bounds).center);const distance=Math.max(.1,new THREE.Vector3().subVectors(center,camera.position).dot(direction));orbit.target.copy(camera.position).addScaledVector(direction,distance);orbit.update();
}
function focus(){const b=selectedBox();if(!b)return;const center=toDisplay(new THREE.Vector3().fromArray(b.perturbed_center_xyz_m)),radius=new THREE.Vector3().fromArray(b.perturbed_size_local_xyz_m).length()/2;const dir=new THREE.Vector3().subVectors(camera.position,orbit.target).normalize();orbit.target.copy(center);camera.position.copy(center).addScaledVector(dir,radius/Math.sin(THREE.MathUtils.degToRad(camera.fov/2))*1.25);orbit.update();}
function undo(){if(!current.undo.length)return;current.redo.push(snapshot());current.boxes=current.undo.pop();persist();rebuild();}
function redo(){if(!current.redo.length)return;current.undo.push(snapshot());current.boxes=current.redo.pop();persist();rebuild();}
for(const el of document.querySelectorAll('[data-mode]'))el.onclick=()=>setMode(el.dataset.mode);
$('undo').onclick=undo;$('redo').onclick=redo;$('focus').onclick=focus;$('overview').onclick=overview;$('inputView').onclick=inputView;
$('addCamera').onclick=$('addCameraSide').onclick=addCameraKeyframe;$('updateCamera').onclick=updateCameraKeyframe;$('removeCamera').onclick=removeCameraKeyframe;
$('cameraUp').onclick=()=>moveCameraKeyframe(-1);$('cameraDown').onclick=()=>moveCameraKeyframe(1);
$('showCameraPath').onchange=syncCameraOverlays;
renderCameraList();
$('foreground').onchange=()=>{uniforms.foregroundOnly.value=$('foreground').checked;updatePointCount();};
$('isolate').onchange=syncIsolate;$('pointSize').oninput=()=>{uniforms.pointSize.value=Number($('pointSize').value)*Math.min(devicePixelRatio,1.5);};
$('showBoxes').onchange=()=>{boxLayer.visible=$('showBoxes').checked;select(selected);};$('cube').onchange=()=>{updateCubes();drawPhoto();};
$('cropScale').onchange=()=>{const v=Number($('cropScale').value);if(!Number.isFinite(v)||v<1||v>3){$('cropScale').value=current.cropScale;return;}current.cropScale=v;persist();updateCubes();drawPhoto();};
$('resetBox').onclick=()=>{const b=selectedBox(),original=current.original.find(o=>String(o.node_id)===selected);if(!b||!original)return;const before=snapshot();current.boxes[current.boxes.indexOf(b)]=clone(original);commit(before);rebuild();};
$('resetScene').onclick=()=>{const before=snapshot();current.boxes=clone(current.original);current.cropScale=current.data.default_crop_scale;$('cropScale').value=current.cropScale;commit(before);rebuild();};
$('add').onclick=()=>{const before=snapshot(),id=1+Math.max(0,...current.boxes.map(b=>Number(b.node_id))),s=boundsFocus(current.data.focus_bounds).radius*.2;current.boxes.push({node_id:String(id),object_index:id,label:'New object '+id,color:'#f2ba5f',perturbed_center_xyz_m:toSource(orbit.target.clone()).toArray(),perturbed_size_local_xyz_m:[s,s,s],perturbed_rotation_matrix_local_to_world:rowsOf(new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().set(...current.data.floor.floor_to_original_world.flat()))),coordinate_convention:'oriented_box_local_xyz_to_original_inference_world'});selected=String(id);commit(before);rebuild();};
$('duplicate').onclick=()=>{const source=selectedBox();if(!source)return;const before=snapshot(),id=1+Math.max(0,...current.boxes.map(b=>Number(b.node_id))),copy=clone(source),rotation=source.perturbed_rotation_matrix_local_to_world,shift=source.perturbed_size_local_xyz_m[0];delete copy.texture_views;delete copy.score;delete copy.source;copy.node_id=String(id);copy.object_index=id;copy.label=(source.label||'Object')+' copy';copy.perturbed_center_xyz_m=source.perturbed_center_xyz_m.map((value,index)=>value+rotation[index][0]*shift);current.boxes.push(copy);selected=String(id);commit(before);rebuild();};
$('remove').onclick=()=>{if(!selectedBox())return;const before=snapshot();current.boxes=current.boxes.filter(b=>String(b.node_id)!==selected);selected=null;commit(before);rebuild();};
function download(value,name){const url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)+'\n'],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$('download').onclick=()=>{download(exportScene(),current.data.id+'_reviewed_boxes.json');notify('Downloaded boxes in the same world frame used by inference.');};
$('save').onclick=async()=>{try{const result=await fetch('api/boxes/'+current.data.id,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(exportScene())});const value=await result.json();if(!result.ok)throw Error(value.error||result.statusText);$('saveState').textContent='Revision saved';$('saveState').classList.remove('dirty');notify('Saved '+value.file);}catch(e){notify('Save failed: '+e.message+'. Use Download boxes to keep your edits.',true);}};
function validateImport(value){const boxes=value.objects;if(!Array.isArray(boxes))throw Error('Expected a reviewed-box JSON with an objects array.');const ids=new Set();for(const b of boxes){if(ids.has(String(b.node_id)))throw Error('Duplicate object ID.');ids.add(String(b.node_id));for(const name of ['perturbed_center_xyz_m','perturbed_size_local_xyz_m'])if(!Array.isArray(b[name])||b[name].length!==3||!b[name].every(Number.isFinite))throw Error('Invalid '+name);if(b.perturbed_size_local_xyz_m.some(n=>n<=0))throw Error('Sizes must be positive.');const r=b.perturbed_rotation_matrix_local_to_world;if(!Array.isArray(r)||r.length!==3||r.some(row=>!Array.isArray(row)||row.length!==3||!row.every(Number.isFinite)))throw Error('Invalid rotation.');const orthogonal=r.every((row,i)=>r.every((other,j)=>Math.abs(row.reduce((sum,v,k)=>sum+v*other[k],0)-(i===j?1:0))<1e-5));if(!orthogonal||Math.abs(matrixOf(r).determinant()-1)>1e-5)throw Error('Rotation must be orthonormal and right-handed.');}if(value.scene&&value.scene!==current.data.boxes.scene)throw Error('This JSON belongs to a different scene.');return clone(boxes);}
$('import').onclick=()=>$('importFile').click();$('importFile').onchange=async()=>{try{const f=$('importFile').files[0];if(!f)return;const value=JSON.parse(await f.text()),boxes=validateImport(value),before=snapshot();current.boxes=boxes;if(Number.isFinite(value.viewer_edit?.object_crop_scale)&&value.viewer_edit.object_crop_scale>=1&&value.viewer_edit.object_crop_scale<=3)current.cropScale=value.viewer_edit.object_crop_scale;$('cropScale').value=current.cropScale;commit(before);rebuild();if(value.camera_sequence){const frames=normalizeCameras(value.camera_sequence.keyframes);current.cameras=frames;current.cameraNext=Math.max(Number(value.camera_sequence.nextId)||1,1+Math.max(0,...frames.map(frame=>frame.id)));current.cameraSelected=frames.at(-1)?.id??null;touchCameras();}notify('Imported '+f.name);}catch(e){notify(e.message,true);}finally{$('importFile').value='';}};
window.addEventListener('keydown',e=>{if(e.target.matches('input,select,textarea')||!current)return;if(e.ctrlKey||e.metaKey){if(e.key.toLowerCase()==='z'){e.preventDefault();e.shiftKey?redo():undo();}return;}const k=e.key.toLowerCase();if(k==='w')setMode('translate');if(k==='e')setMode('rotate');if(k==='r')setMode('scale');if(k==='f')focus();if(k==='escape')gizmo.detach();});
function updatePointCount(){if(!current)return;$('pointCount').textContent=($('foreground').checked?current.data.foreground_count:current.data.point_count).toLocaleString()+' depth points'+($('isolate').checked?' · box crop':'');}
function showPhoto(){
 const view=activeView(),image=new Image(),canvas=$('photo');
 canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
 photo=image;
 image.onload=()=>{if(photo===image)drawPhoto();};
 image.onerror=()=>{if(photo===image)notify('Unable to load this frame.',true);};
 const depth=$('frameDisplay').value==='depth'&&view.depth_preview;
 image.src=new URL(depth||view.image,current.base).href;
}
function updateViewDetails(){
 const view=activeView(),details=$('frameDetails');
 const depth=!!view.depth_preview;
 $('videoFrameTools').hidden=!depth;
 if(depth)$('downloadDepth').href=new URL(view.depth_file,current.base).href;
 details.hidden=!current.data.views;
 if(!current.data.views)return;
 const {camera_to_world:pose,intrinsics_rgb_pixels:k}=view.camera;
 const position=pose.slice(0,3).map(row=>row[3].toFixed(2)).join(', ');
 const lines=[(view.detection_frame?'BoxFusion detection frame · ':'')+'Camera XYZ ('+position+')',
  'Focal length '+k[0][0].toFixed(1)+' × '+k[1][1].toFixed(1)+' px'];
 if(view.valid_depth_fraction!=null)lines.push((100*view.valid_depth_fraction).toFixed(1)+'% valid depth');
 const range=current.data.depth_preview_range;
 if(depth&&$('frameDisplay').value==='depth'&&Array.isArray(range))lines.push('Depth scale '+range.map(n=>Number(n).toFixed(2)).join(' – '));
 details.textContent=lines.join(' · ');
}
function updateCameraMarker(){
 if(!activeCameraMarker)return;
 const rec=activeView().camera;
 const matrix=new THREE.Matrix4().set(...rec.camera_to_world.flat());
 activeCameraMarker.position.setFromMatrixPosition(matrix);
 activeCameraMarker.quaternion.setFromRotationMatrix(matrix);
}
function buildTrajectory(views){
 for(const child of [...trajectoryLayer.children]){trajectoryLayer.remove(child);disposeGroup(child);}
 activeCameraMarker=null;
 if(!views)return;
 const positions=views.map(view=>new THREE.Vector3(...view.camera.camera_to_world.slice(0,3).map(row=>row[3])));
 const line=new THREE.Line(new THREE.BufferGeometry().setFromPoints(positions),new THREE.LineBasicMaterial({color:'#60dbf0',depthTest:false}));
 const markers=new THREE.Points(new THREE.BufferGeometry().setFromPoints(positions),new THREE.PointsMaterial({color:'#60dbf0',size:4,sizeAttenuation:false,depthTest:false}));
 const tip=new THREE.Vector3(),corners=[[-.7,-.42],[.7,-.42],[.7,.42],[-.7,.42]].map(([x,y])=>new THREE.Vector3(x,y,1));
 const edges=corners.flatMap((corner,index)=>[tip,corner,corner,corners[(index+1)%4]]);
 activeCameraMarker=new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(edges),new THREE.LineBasicMaterial({color:'#f7bf65',depthTest:false}));
 activeCameraMarker.scale.setScalar(boundsFocus(current.data.focus_bounds).radius*.09);
 for(const layer of [line,markers,activeCameraMarker]){layer.renderOrder=2;trajectoryLayer.add(layer);}
 syncCameraOverlays();
 updateCameraMarker();
}
function configureViews(){
 const views=current.data.views,chooser=$('keyframe');
 chooser.hidden=!views;$('trajectoryToggle').hidden=!views;$('videoSummary').hidden=!views;
 chooser.replaceChildren();$('frameDisplay').value='rgb';
 if(views){
  for(const [index,view] of views.entries())chooser.append(new Option(view.label||`Keyframe ${index+1}`,index));
  chooser.value=current.viewIndex;
  $('downloadCloud').href=new URL('point-cloud.ply',current.base).href;
  $('downloadCameras').href=new URL('cameras.json',current.base).href;
  videoControls?.summarize(current.data);
 }
 buildTrajectory(views);
 updateViewDetails();
}
$('keyframe').onchange=()=>{
 current.viewIndex=Number($('keyframe').value);
 if(!activeView().depth_preview)$('frameDisplay').value='rgb';
 stopFloor();
 updateViewDetails();
 updateCameraMarker();
 showPhoto();
};
$('frameDisplay').onchange=()=>{updateViewDetails();showPhoto();};
$('showTrajectory').onchange=syncCameraOverlays;
async function loadScene(id){
 if(id===MULTIVIEW_TEXTURE_FAILED){
  showMultiviewFailed();
  if(!current){
   const fallback=manifest.scenes.find(entry=>entry.id==='a6001250e003')||manifest.scenes.find(entry=>entry.id!==MULTIVIEW_TEXTURE_FAILED);
   if(fallback)return loadScene(fallback.id);
  }
  return;
 }
 const token=++loadingToken;$('loading').hidden=false;$('loading').textContent='Loading depth points…';gizmo.detach();
 try{
  const entry=manifest.scenes.find(s=>s.id===id),base=new URL(entry.file,location.href),data=cache.has(id)?cache.get(id).data:await (await fetch(base)).json();
  const buffer=await (await fetch(new URL(data.cloud,base))).arrayBuffer();if(token!==loadingToken)return;
  const header=new DataView(buffer);if(header.getUint32(0,true)!==0x31435044)throw Error('Invalid depth-cloud file.');const n=header.getUint32(4,true);if(buffer.byteLength!==16+16*n)throw Error('Incomplete depth cloud.');
  if(cloud){sceneFrame.remove(cloud);cloud.geometry.dispose();}
  const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(new Float32Array(buffer,16,n*3),3));geometry.setAttribute('color',new THREE.BufferAttribute(new Uint8Array(buffer,16+12*n,n*3),3,true));geometry.setAttribute('foreground',new THREE.BufferAttribute(new Uint8Array(buffer,16+15*n,n),1));
  cloud=new THREE.Points(geometry,pointMaterial);cloud.frustumCulled=false;sceneFrame.add(cloud);
  if(!cache.has(id)){
   const state={data,base,viewIndex:data.primary_view_index??0,original:clone(data.boxes.objects),boxes:clone(data.boxes.objects),undo:[],redo:[],cropScale:data.default_crop_scale,cameras:[],cameraNext:1,cameraSelected:null};
   let saved=null;try{saved=JSON.parse(localStorage.getItem('genrecon-demo-boxes-v1:'+id));}catch{}
   let cameraStore=null;try{cameraStore=JSON.parse(localStorage.getItem('genrecon-demo-cameras-v1:'+id));}catch{}
   try{const result=await fetch('api/boxes/'+id);if(result.ok){const value=await result.json();if(!saved&&value.objects)saved={objects:value.objects,crop_scale:value.viewer_edit?.object_crop_scale};else if(saved?.objects&&value.objects){const byId=new Map(value.objects.map(o=>[String(o.node_id),o]));for(const box of saved.objects){const server=byId.get(String(box.node_id));if(!server)continue;if(server.label&&String(server.label).startsWith('Triverse'))box.label=server.label;if(server.texture_views?.length)box.texture_views=server.texture_views;}}if(!cameraStore&&value.camera_sequence)cameraStore=value.camera_sequence;}}catch{}
   if(saved&&Array.isArray(saved.objects)){state.boxes=clone(saved.objects);state.cropScale=saved.crop_scale||data.default_crop_scale;state.textureViews={};for(const box of state.boxes)if(box.texture_views?.length)state.textureViews[String(Number(box.node_id))]=box.texture_views;}
   const frames=normalizeCameras(cameraStore?.keyframes);
   state.cameras=frames;state.cameraNext=Math.max(Number(cameraStore?.nextId)||1,1+Math.max(0,...frames.map(frame=>frame.id)));state.cameraSelected=frames.at(-1)?.id??null;
   cache.set(id,state);
  }
  current=cache.get(id);selected=String(current.boxes[0]?.node_id||'');$('scene').value=id;$('cropScale').value=current.cropScale;
  stopFloor();configureViews();showPhoto();
  $('isolate').checked=false;uniforms.isolate.value=false;buildFloor();applyFloorFrame(false);rebuild();
  inputView();if(data.views)overview();
  updatePointCount();persist();renderCameraList();drawCameraPath();
  $('loading').hidden=true;notify('Select a box to adjust it. Changes stay with this scene.');window.editorAPI.ready=true;document.querySelector('main').inert=false;watchJob(id);const keptViews=current.textureViews;clearResult();
  if(data.initial_view_mode === 'cloud'){
   $('viewMode').value='cloud';
   setViewMode();
  }
  if(keptViews&&Object.keys(keptViews).length){current.textureViews=keptViews;renderTextureViews();}
 }catch(e){$('loading').textContent='Unable to load: '+e.message;notify(e.message,true);throw e;}
}
function buildFloor(){
 for(const child of [...floorLayer.children]){floorLayer.remove(child);disposeGroup(child);}
 const floor=current.data.floor,transform=new THREE.Matrix4().set(...floor.original_world_to_floor.flat());
 floorLayer.matrixAutoUpdate=false;floorLayer.matrix.set(...floor.floor_to_original_world.flat());
 const box=new THREE.Box3();for(const p of corners){const lo=current.data.focus_bounds[0],hi=current.data.focus_bounds[1];box.expandByPoint(new THREE.Vector3(...[0,1,2].map((j)=>p.getComponent(j)<0?lo[j]:hi[j])).applyMatrix4(transform));}
 const span=new THREE.Vector3().subVectors(box.max,box.min),pad=Math.max(span.x,span.y)*.06;box.min.addScalar(-pad);box.max.addScalar(pad);
 const center=new THREE.Vector3().addVectors(box.min,box.max).multiplyScalar(.5),sx=box.max.x-box.min.x,sy=box.max.y-box.min.y;
 const plane=new THREE.Mesh(new THREE.PlaneGeometry(sx,sy),new THREE.MeshBasicMaterial({color:'#5fe5c0',transparent:true,opacity:.07,side:THREE.DoubleSide,depthWrite:false}));plane.position.set(center.x,center.y,0);floorLayer.add(plane);
 const vertices=[],step=Math.max(sx,sy)/16;for(let x=Math.ceil(box.min.x/step)*step;x<box.max.x;x+=step)vertices.push(x,box.min.y,0,x,box.max.y,0);for(let y=Math.ceil(box.min.y/step)*step;y<box.max.y;y+=step)vertices.push(box.min.x,y,0,box.max.x,y,0);
 const grid=new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position',new THREE.Float32BufferAttribute(vertices,3)),new THREE.LineBasicMaterial({color:'#5fe5c0',transparent:true,opacity:.5,depthWrite:false}));floorLayer.add(grid);floorLayer.visible=$('showFloor').checked;
 $('floorInfo').textContent=(floor.note||floor.surface)+(floor.sample_count?' · Tilt '+floor.correction_degrees.toFixed(2)+'° · '+(100*floor.inlier_count/floor.sample_count).toFixed(1)+'% inliers · RMS '+floor.inlier_rmse.toFixed(4):'');
}
function applyFloorFrame(preserveView=true){
 const old=sceneFrame.matrix.clone();sceneFrame.matrix.identity();if($('levelFloor').checked)sceneFrame.matrix.set(...current.data.floor.original_world_to_floor.flat());
 sceneFrame.matrix.decompose(sceneFrame.position,sceneFrame.quaternion,sceneFrame.scale);sceneFrame.updateMatrixWorld(true);
 if(preserveView){const delta=sceneFrame.matrix.clone().multiply(old.invert());camera.position.applyMatrix4(delta);orbit.target.applyMatrix4(delta);orbit.update();}
 $('frameInfo').textContent=$('levelFloor').checked?'Fitted floor · Z = 0':'Original inference frame';
}
$('showFloor').onchange=()=>{floorLayer.visible=$('showFloor').checked;};$('levelFloor').onchange=()=>applyFloorFrame();$('floorRegions').onchange=drawPhoto;
const resize=new ResizeObserver(()=>{const w=viewport.clientWidth,h=viewport.clientHeight;renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();});resize.observe(viewport);
function animate(){requestAnimationFrame(animate);orbit.update();renderer.render(world,camera);}animate();
window.editorAPI={ready:false,loadScene,select,exportScene,snapshot:()=>({scene:current.data.id,boxes:snapshot(),points:current.data.point_count,foreground:current.data.foreground_count,selected,mode,camera_position:camera.position.toArray(),camera_sequence:cameraSequence(),floor:current.data.floor,display_matrix:sceneFrame.matrix.toArray(),gizmo_axes:[gizmo.showX,gizmo.showY,gizmo.showZ]}),addCameraKeyframe,applyCameraFrame,projection:(id)=>projection(current.boxes.find(b=>String(b.node_id)===String(id))),
 gizmoAxis:()=>gizmo.axis,
 gizmoRingPoints:()=>{world.updateMatrixWorld(true);const rect=renderer.domElement.getBoundingClientRect(),out=[];gizmo._gizmo.gizmo.rotate.traverse(o=>{if(o.isMesh&&o.visible&&['X','Y','Z'].includes(o.name)){const a=o.geometry.attributes.position;for(let i=0;i<a.count;i+=Math.max(1,Math.floor(a.count/70))){const p=new THREE.Vector3().fromBufferAttribute(a,i).applyMatrix4(o.matrixWorld).project(camera);out.push({axis:o.name,x:rect.left+(p.x+1)*rect.width/2,y:rect.top+(1-p.y)*rect.height/2});}}});return out;},
 gizmoHandles:()=>{world.updateMatrixWorld(true);const rect=renderer.domElement.getBoundingClientRect(),out=[];gizmo._gizmo.gizmo[mode].traverse(o=>{if(o.isMesh&&o.visible&&o.name){o.geometry.computeBoundingBox();const p=o.geometry.boundingBox.getCenter(new THREE.Vector3()).applyMatrix4(o.matrixWorld).project(camera);out.push({axis:o.name,x:rect.left+(p.x+1)*rect.width/2,y:rect.top+(1-p.y)*rect.height/2});}});return out;}};
// Browser workflow and compact mesh preview.
const resultLayer=new THREE.Group();sceneFrame.add(resultLayer);
world.add(new THREE.HemisphereLight(0xffffff,0x3a4354,2.4));
const sunlight=new THREE.DirectionalLight(0xffffff,2.5);sunlight.position.set(3,-5,8);world.add(sunlight);
let watchedJob=null,pollVersion=0,loadedResult=null,floorPicking=false,floorPolygon=[];
function clearResult(){for(const child of [...resultLayer.children]){resultLayer.remove(child);disposeGroup(child);}loadedResult=null;if(current)current.textureViews={};renderTextureViews();$('downloads').replaceChildren();$('viewMode').value='texture';setViewMode();}
function setViewMode(){const view=$('viewMode').value;const full=$('fullMesh')?.checked;if(cloud)cloud.visible=view==='cloud';resultLayer.visible=view!=='cloud';resultLayer.traverse(child=>{if(!child.isMesh)return;for(const material of [].concat(child.material||[])){if(!material||!child.geometry?.getAttribute('color'))continue;material.vertexColors=view==='texture';material.color.set(view==='semantic'?child.userData.semantic:view==='plain'?'#bec7d1':'#ffffff');material.needsUpdate=true;}});$('viewHint').textContent=view==='cloud'?(current?.data.views?'Point cloud · BoxFusion boxes':'MoGe3 depth · edit boxes'):full?'Original resolution mesh':'Simplified '+view+' mesh';}
$('viewMode').onchange=setViewMode;
async function api(url,body){const response=await fetch(url,body===undefined?{cache:'no-store'}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),cache:'no-store'});const value=await response.json();if(!response.ok)throw Error(value.detail||value.error||response.statusText);return value;}
async function refreshManifest(){
 manifest=await api('manifest.json');$('scene').replaceChildren();
 for(const entry of manifest.scenes){
  let title=entry.title;
  try{title=decodeURIComponent(title);}catch{}
  $('scene').append(new Option([title,entry.route,entry.id].filter(Boolean).join(' · '),entry.id));
 }
 if(current)$('scene').value=current.data.id;
}
const MULTIVIEW_TEXTURE_FAILED='a6001250b648';
function showMultiviewFailed(){
 const dialog=$('multiviewFailedDialog');
 if(dialog&&!dialog.open)dialog.showModal();
 if(current)$('scene').value=current.data.id;
}
$('dismissMultiviewFailed').onclick=()=>$('multiviewFailedDialog').close();
$('scene').onchange=()=>loadScene($('scene').value);
function bindUpload(button,field,endpoint,limit,label){
 $(button).onclick=()=>$(field).click();
 $(field).onchange=async()=>{
  const file=$(field).files[0];
  if(!file)return;
  try{
   if(file.size>limit)throw Error(`${label} files must be ${limit/1024**2} MB or smaller.`);
   $(button).disabled=true;
   const response=await fetch(endpoint,{method:'POST',headers:{'Content-Type':'application/octet-stream','X-File-Name':encodeURIComponent(file.name)},body:file});
   const value=await response.json();
   if(!response.ok)throw Error(value.detail||response.statusText);
   watchJob(value.id);
  }catch(error){
   $('jobStatus').textContent=error.message;
   notify(error.message,true);
  }finally{
   $(button).disabled=false;
   $(field).value='';
  }
 };
}
bindUpload('uploadButton','imageFile','api/upload',20*1024**2,'Image');
const stageNames={analyze:'Waiting for GPU',choose_sampling:'Choose a frame range',video:'Waiting for GPU',video_pipeline:'Reconstructing video with Glob3R and BoxFusion',video_scene:'Preparing point cloud and keyframes',reconstruct:'Waiting for GPU',depth:'Estimating MoGe3 depth',detect:'Proposing boxes with CuTR',inputs:'Preparing reviewed boxes and cameras',prepare:'Fusing depth and image features',chunks:'Generating room sparse structure',object_conditions:'Building chunk guidance',objects:'Generating object sparse structure',shape_conditions:'Building shape guidance',generate:'Generating shape and trained texture',triverse:'Texturing each object with Triverse',export:'Exporting full meshes and simplified previews',edit_boxes:'Ready to review boxes and generate',complete:'Reconstruction complete'};
function watchJob(id){
 if(watchedJob===id)return;
 watchedJob=id;
 const url=new URL(location.href);
 url.searchParams.set('job',id);
 history.replaceState(null,'',url);
 pollJob(id,++pollVersion);
}
async function pollJob(id,version){
 try{
  const state=await api('api/jobs/'+id);
  if(version!==pollVersion)return;
  videoControls?.status(state);
  const busy=['queued','running'].includes(state.state);
  $('jobProgress').hidden=!busy;
  $('jobStatus').textContent=(stageNames[state.stage]||state.stage)+(state.error?' · '+state.error:'');
  $('reconstruct').disabled=busy||!current||current.data.id!==id;
  $('save').disabled=busy;
  $('fitFloor').disabled=busy||floorPolygon.length<3;
  $('retryAnalyze').hidden=state.state!=='error'||(state.input_kind==='video'&&!!state.current_run);
  if(['ready','complete'].includes(state.state)&&current?.data.id!==id){
   await refreshManifest();
   if(version!==pollVersion)return;
   if(manifest.scenes.some(entry=>entry.id===id))await loadScene(id);
  }
  if(state.result_run&&loadedResult!==state.result_run&&current?.data.id===id)await loadResult(id,state.result_run);
  if(!$('jobLog').hidden){
   const log=await api('api/jobs/'+id+'/log');
   if(version===pollVersion)$('jobLog').textContent=log.log;
  }
 }catch(error){
  if(version===pollVersion)$('jobStatus').textContent=error.message;
 }
 if(version===pollVersion)setTimeout(()=>pollJob(id,version),2000);
}
$('showLog').onclick=()=>{$('jobLog').hidden=!$('jobLog').hidden;};
$('retryAnalyze').onclick=async()=>{try{const id=watchedJob;await api('api/jobs/'+id+'/analyze',{});cache.delete(id);watchedJob=null;watchJob(id);}catch(error){notify(error.message,true);}};
$('reconstruct').onclick=async()=>{if(!current)return;try{$('reconstruct').disabled=true;const value=await api('api/jobs/'+current.data.id+'/reconstruct',{boxes:exportScene(),include_room:$('includeRoom').checked});notify('Reconstruction revision '+value.run+' queued.');}catch(error){notify(error.message,true);$('reconstruct').disabled=false;}};
const gltfLoader=new GLTFLoader();
function addTrellisPreview(buffer,item){const header=new DataView(buffer);if(header.getUint32(0,true)!==0x3148534d)throw Error('Invalid mesh preview.');const n=header.getUint32(4,true),f=header.getUint32(8,true);if(buffer.byteLength!==16+15*n+12*f)throw Error('Incomplete mesh preview.');const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(new Float32Array(buffer,16,n*3),3));geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(buffer,16+n*12,f*3),1));geometry.setAttribute('color',new THREE.BufferAttribute(Float32Array.from(new Uint8Array(buffer,16+n*12+f*12,n*3),value=>{const s=value/255;return s<=.04045?s/12.92:Math.pow((s+.055)/1.055,2.4);}),3));geometry.computeVertexNormals();const mesh=new THREE.Mesh(geometry,new THREE.MeshStandardMaterial({vertexColors:true,roughness:.8,metalness:0,side:THREE.DoubleSide}));mesh.userData.semantic=item.color;mesh.name=item.label;resultLayer.add(mesh);}
async function addTriverseModel(base,object){const gltf=await gltfLoader.loadAsync(base+encodeURIComponent(object.sample_id)+'_pbr.glb?v=20261130-frontbox');const scale=current?.data?.normalization_scale||1;gltf.scene.scale.multiplyScalar(scale);gltf.scene.name=object.label||object.sample_id;gltf.scene.traverse(node=>{if(!node.isMesh)return;for(const material of [].concat(node.material||[])){if(!material)continue;material.side=THREE.DoubleSide;}});resultLayer.add(gltf.scene);}
let resultToken=0;
async function showResultMeshes(){
 const token=++resultToken;
 const base=current?.resultBase,result=current?.resultManifest;
 if(!base||!result)return;
 const full=$('fullMesh')?.checked;
 for(const child of [...resultLayer.children]){resultLayer.remove(child);disposeGroup(child);}
 $('loading').hidden=false;
 $('loading').textContent=full?'Loading original meshes…':'Loading preview meshes…';
 let preview=0;
 try{
  for(const object of result.objects||[]){
   if(object.empty)continue;
   if(token!==resultToken)return;
   if(object.texture_source==='triverse'||full)await addTriverseModel(base,object);
   else{
    const item=result.previews[preview];
    const response=await fetch(base+item.file,{cache:'no-store'});
    if(!response.ok)throw Error('Preview download failed.');
    addTrellisPreview(await response.arrayBuffer(),item);
   }
   preview++;
  }
 }catch(error){
  if(token===resultToken)notify(error.message,true);
 }
 if(token!==resultToken)return;
 $('loading').hidden=true;
 setViewMode();
}
$('fullMesh').onchange=()=>showResultMeshes();
async function loadResult(id,run){const base='api/results/'+id+'/'+run+'/',result=await api(base+'manifest.json?v=20261129-sr2');if(current?.data.id!==id||watchedJob!==id)return;clearResult();current.meshSources={};current.textureViews={};for(const object of result.objects||[]){const match=String(object.sample_id||'').match(/(\d+)$/);if(!match)continue;const id=String(Number(match[1]));if(object.texture_source)current.meshSources[id]=object.texture_source;let views=object.texture_views||[];if(String(object.label||'').startsWith('Triverse Single')||String(object.label||'').startsWith('Triverse Texture Single')||object.texture_source!=='triverse')views=views.filter(view=>view.role==='front'||view.role==='裁剪'||view.role==='超分');if(views.length)current.textureViews[id]=views;}markObjectSources();renderTextureViews();current.resultBase=base;current.resultManifest=result;await showResultMeshes();if(current?.data.id!==id||watchedJob!==id)return;loadedResult=run;$('viewMode').value='texture';setViewMode();for(const file of result.downloads){const link=document.createElement('a');link.href=base+file;link.download=file;link.textContent=file==='full_resolution.zip'?'Download all full-resolution assets':file.replaceAll('_',' ');$('downloads').append(link);}notify('Ready: '+result.objects.filter(o=>!o.empty).length+' components. Triverse uses its PBR glTF; Trellis uses the generated vertex-color preview.');}
$('applyProposals').onclick=async()=>{if(!current)return;try{const value=await api('api/jobs/'+current.data.id+'/proposals',{threshold:Number($('proposalThreshold').value)}),before=snapshot();current.boxes=value.objects;commit(before);rebuild();notify(value.objects.length+' boxes proposed. Undo restores previous boxes.');}catch(error){notify(error.message,true);}};
function stopFloor(){floorPicking=false;floorPolygon=[];$('markFloor').classList.remove('active');$('cancelFloor').hidden=true;$('fitFloor').disabled=true;drawPhoto();}
$('markFloor').onclick=()=>{floorPicking=true;floorPolygon=[];$('markFloor').classList.add('active');$('cancelFloor').hidden=false;notify('Click at least three corners of a visible floor patch on the photo, then Fit patch.');};
$('cancelFloor').onclick=stopFloor;
function addFloorPoint(event){const rect=$('photo').getBoundingClientRect(),view=activeView();floorPolygon.push([(event.clientX-rect.left)*view.width/rect.width,(event.clientY-rect.top)*view.height/rect.height]);drawPhoto();const ctx=$('photo').getContext('2d');ctx.strokeStyle='#55ffbd';ctx.fillStyle='#55ffbd55';ctx.lineWidth=3;ctx.beginPath();floorPolygon.forEach((p,i)=>i?ctx.lineTo(...p):ctx.moveTo(...p));if(floorPolygon.length>2)ctx.closePath();ctx.stroke();ctx.fill();$('fitFloor').disabled=floorPolygon.length<3;}
$('fitFloor').onclick=async()=>{try{const state=current;const floor=await api('api/jobs/'+state.data.id+'/floor',{polygons:[floorPolygon],view_index:state.viewIndex});state.data.floor=floor;if(current!==state)return;buildFloor();applyFloorFrame();stopFloor();persist();notify('Floor updated. Use Align up and Rest on floor on the selected boxes.');}catch(error){notify(error.message,true);}};
(async()=>{
 const health=await api('api/health');
 if(health.video_input){
  videoControls=installVideoControls({catalog:await api('api/video/options'),limit:health.max_video_upload_bytes,api,watch:watchJob});
 }
 await refreshManifest();
 const job=new URL(location.href).searchParams.get('job');
 if(job&&manifest.scenes.some(entry=>entry.id===job))await loadScene(job);
 else if(job&&/^[a-f0-9]{12}$/.test(job))watchJob(job);
 else if(manifest.scenes.length)await loadScene(manifest.scenes[0].id);
 else{
  const prompt=health.video_input?'Upload an image or video to begin.':'Upload an image to begin.';
  $('loading').textContent=prompt;
  $('jobStatus').textContent=prompt;
 }
})().catch(error=>notify(error.message,true));
