'use strict';
const laboratory={key:null,geometry:null,geometryToken:null,group:null,tasks:{},drag:null};
if(window.parent!==window){document.querySelector('header').hidden=true;const resize=()=>window.parent.postMessage({type:'lab-height',height:document.documentElement.scrollHeight},location.origin);new ResizeObserver(resize).observe(document.body);window.addEventListener('load',resize);}
window.labBeforeControls=()=>{if(state.image&&state.maskPixels)state.reviewRequired=true;};
window.labControls=()=>{
  const key=state.image?state.image.image_id+':'+state.revision:null;
  if(key!==laboratory.key){laboratory.key=key;laboratory.geometry=null;laboratory.geometryToken=null;laboratory.group=null;$('geometry-reviewed').checked=false;$('geometry-json').value='';$('geometry-controls').replaceChildren();$('geometry-labels').textContent='';$('variant-candidates').replaceChildren();$('variant-package').replaceChildren();$('variant-json').textContent='Noch keine Gruppe.';$('hairline-audit').hidden=$('protected-audit').hidden=true;drawGeometry();}
  for(const id of ['lab-feature','lab-task'])$(id).disabled=state.busy;
  $('geometry-prepare').disabled=$('lab-mask').disabled=state.busy||!state.image;
  for(const id of ['geometry-reviewed','geometry-json','geometry-update','geometry-neutral','geometry-side'])$(id).disabled=state.busy||!laboratory.geometry;
  $('geometry-apply').disabled=state.busy||!laboratory.geometryToken;
  const ready=!!state.image&&!!state.maskPixels&&!!state.reviewToken&&!state.busy;
  $('variants-export').disabled=!ready;
  $('variants-generate').disabled=!ready||!state.gpu?.connected;
  $('variants-import').disabled=!ready||!laboratory.group||!!laboratory.group.candidates.length;
  document.querySelectorAll('.candidate button').forEach(button=>button.disabled=state.busy);
  if(window.parent!==window)window.parent.postMessage({type:'lab-busy',busy:state.busy},location.origin);
};
function geoRegions(){return JSON.parse($('geometry-json').value);}
function geometryChanged(){laboratory.geometryToken=null;$('geometry-reviewed').checked=false;controls();}
function drawGeometry(){
  const canvas=$('geometry-canvas'),context=canvas.getContext('2d');
  if(!state.base){canvas.width=640;canvas.height=160;return;}
  canvas.width=state.base.width;canvas.height=state.base.height;context.drawImage(state.base,0,0);
  if(!laboratory.geometry)return;
  let regions;try{regions=geoRegions();}catch{return;}
  const radius=Math.max(3,canvas.width/150);context.lineWidth=Math.max(1,canvas.width/500);context.font=`${Math.max(11,canvas.width/65)}px sans-serif`;
  for(const [name,region] of Object.entries(regions)){
    context.strokeStyle='#73edc4';context.beginPath();region.points.forEach(([x,y],index)=>index?context.lineTo(x,y):context.moveTo(x,y));context.closePath();context.stroke();
    region.points.forEach(([x,y],index)=>{context.fillStyle='#153e34';context.beginPath();context.arc(x,y,radius,0,Math.PI*2);context.fill();context.strokeStyle='white';context.stroke();context.fillStyle='white';context.fillText(String(index+1),x+radius+2,y-radius);});
  }
}
function showGeometry(outcome){
  laboratory.geometry=outcome;laboratory.geometryToken=null;$('geometry-reviewed').checked=false;
  $('geometry-json').value=JSON.stringify(Object.fromEntries(Object.entries(outcome.regions).map(([name,value])=>[name,{points:value.points}])),null,2);
  $('geometry-note').textContent=outcome.message+'\n'+outcome.metadata.notes.join('\n');
  $('hairline-audit').hidden=!outcome.metadata.hairline_segmented;if(outcome.metadata.hairline_segmented)$('hairline-preview').src=path('hairline.png')+'?v='+Date.now();
  $('geometry-labels').textContent=outcome.labels.map((label,index)=>(index+1)+': '+label).join(' · ');
  $('geometry-side').replaceChildren(new Option('Alle erkannten Bereiche','all'));
  if(outcome.feature==='ears')for(const name of Object.keys(outcome.regions))$('geometry-side').append(new Option(name==='image-left'?'Bildlinks':'Bildrechts',name));
  $('geometry-controls').replaceChildren();for(const control of outcome.controls){const label=document.createElement('label'),input=document.createElement('input'),output=document.createElement('output');label.textContent=control.label+' ';input.type='range';input.min=control.low;input.max=control.high;input.step=(control.high-control.low)/100;input.value=control.neutral;input.dataset.parameter=control.name;input.dataset.neutral=control.neutral;output.textContent=Number(input.value).toFixed(3);input.oninput=()=>output.textContent=Number(input.value).toFixed(3);label.append(output,input);$('geometry-controls').append(label);}
  drawGeometry();controls();
}
async function laboratoryJob(action,extra={},complete=null){
  if(state.busy)throw Error('Laufenden Auftrag abwarten.');if(!state.image)throw Error('Zuerst ein Bild laden.');
  state.busy=true;controls();try{
    const task=await api('lab/jobs',{image_id:state.image.image_id,revision:state.revision,review_token:state.reviewToken,action,...extra});
    for(;;){const info=await api('jobs/'+task.id);if(info.status==='error')throw Error(info.error);if(info.status==='done'){if(complete)await complete(info.outcome);return info.outcome;}status(`${info.phase} · ${info.elapsed} s`);$('variants-status').textContent=`${info.phase} · ${info.elapsed} s`;await new Promise(resolve=>setTimeout(resolve,500));}
  }catch(error){status(error.message,true);throw error;}finally{state.busy=false;controls();}
}
$('geometry-prepare').onclick=async()=>{try{laboratory.geometryToken=null;await laboratoryJob('geometry_prepare',{feature:$('lab-feature').value},showGeometry);}catch(error){$('geometry-note').textContent=error.message;}};
$('lab-feature').onchange=()=>{laboratory.geometry=null;$('geometry-controls').replaceChildren();$('geometry-labels').textContent='';$('geometry-json').value='';geometryChanged();$('geometry-note').textContent='Neuen Konturvorschlag erstellen.';drawGeometry();};
$('geometry-json').oninput=geometryChanged;
$('geometry-update').onclick=()=>{try{const regions=geoRegions();for(const value of Object.values(regions)){if(!Array.isArray(value.points)||value.points.some(p=>!Array.isArray(p)||p.length!==2||p.some(x=>!Number.isFinite(x))))throw Error('Endliche [x,y]-Punkte erforderlich.');}geometryChanged();drawGeometry();}catch(error){$('geometry-note').textContent=error.message;}};
$('geometry-reviewed').onchange=async event=>{laboratory.geometryToken=null;if(!event.target.checked){controls();return;}state.busy=true;controls();try{const result=await api('lab/geometry/review',{image_id:state.image.image_id,revision:state.revision,regions:geoRegions(),confirmed:true});laboratory.geometryToken=result.review_token;$('geometry-note').textContent=result.message;}catch(error){$('geometry-reviewed').checked=false;$('geometry-note').textContent=error.message;}finally{state.busy=false;controls();}};
$('geometry-neutral').onclick=()=>document.querySelectorAll('#geometry-controls input').forEach(input=>{input.value=input.dataset.neutral;input.oninput();});
$('geometry-apply').onclick=async()=>{try{const parameters=Object.fromEntries([...document.querySelectorAll('#geometry-controls input')].map(input=>[input.dataset.parameter,Number(input.value)]));await laboratoryJob('geometry_apply',{regions:geoRegions(),parameters,side:$('geometry-side').value,review_token:laboratory.geometryToken},showResult);}catch(error){$('geometry-note').textContent=error.message;}};
const geometryCanvas=$('geometry-canvas');
function geoPoint(event){const rect=geometryCanvas.getBoundingClientRect();return [(event.clientX-rect.left)*geometryCanvas.width/rect.width,(event.clientY-rect.top)*geometryCanvas.height/rect.height];}
geometryCanvas.onpointerdown=event=>{if(state.busy||!laboratory.geometry)return;try{const regions=geoRegions(),p=geoPoint(event);let found=null,distance=geometryCanvas.width*.025;for(const [name,region] of Object.entries(regions))region.points.forEach((point,index)=>{const d=Math.hypot(point[0]-p[0],point[1]-p[1]);if(d<distance){found={name,index};distance=d;}});laboratory.drag=found;if(found){geometryCanvas.setPointerCapture(event.pointerId);geometryChanged();}}catch{}};
geometryCanvas.onpointermove=event=>{if(!laboratory.drag||state.busy)return;const regions=geoRegions(),p=geoPoint(event);regions[laboratory.drag.name].points[laboratory.drag.index]=[Math.max(0,Math.min(geometryCanvas.width-1,p[0])),Math.max(0,Math.min(geometryCanvas.height-1,p[1]))];$('geometry-json').value=JSON.stringify(regions,null,2);drawGeometry();};
geometryCanvas.onpointerup=geometryCanvas.onpointercancel=()=>laboratory.drag=null;
function taskChanged(){const task=laboratory.tasks[$('lab-task').value];if(!task)return;$('region').value=task.region;$('inpaint-operation').value=task.operation;$('inpaint-prompt').value=task.prompt;$('lab-reach').closest('label').hidden=!task.mask.startsWith('extend-');$('lab-mask-side').closest('label').hidden=task.mask!=='extend-brows';$('lab-task-note').textContent=task.note||(task.mask==='manual'?'Zuerst „Passende Maske vorbereiten“, dann den Ort mit dem Pinsel zeichnen.':'Automatischer Vorschlag bleibt experimentell. Vor Anwendung prüfen und bei Bedarf korrigieren.');controls();}
api('lab/catalog').then(data=>{laboratory.tasks=data.tasks;$('lab-task').replaceChildren();for(const [key,value] of Object.entries(data.tasks))$('lab-task').append(new Option(value.label,key));taskChanged();}).catch(error=>status(error.message,true));
$('lab-task').onchange=()=>{clearMask();taskChanged();};
$('lab-mask').onclick=async()=>{try{clearMask();await laboratoryJob('lab_mask',{task:$('lab-task').value,reach:Number($('lab-reach').value),side:$('lab-mask-side').value},async outcome=>{state.maskMeta=outcome.mask;state.reviewRequired=true;receiveMask(await api(`images/${state.image.image_id}/mask-data`));$('protected-audit').hidden=!outcome.mask.protected_pixels;if(outcome.mask.protected_pixels)$('protected-preview').src=path('protected.png')+'?v='+Date.now();$('mask-info').textContent=outcome.message;$('request').textContent=JSON.stringify(outcome.mask,null,2);$('mask-editor').scrollIntoView({behavior:'smooth',block:'center'});status(outcome.message);});}catch(error){$('variants-status').textContent=error.message;}};
function groupUrl(name){return apiPrefix+`lab/groups/${state.image.image_id}/${laboratory.group.group_id}/${name}`;}
function showVariants(outcome){
  laboratory.group=outcome.group;$('variants-status').textContent=outcome.message;$('variant-json').textContent=JSON.stringify(outcome.group,null,2);$('variant-candidates').replaceChildren();$('variant-package').replaceChildren();
  for(const [name,label] of [['seed-requests.zip','Drei Testpakete herunterladen'],['group.json','Gruppe und Parameter herunterladen']]){const link=document.createElement('a');link.href=groupUrl(name);link.download=name;link.textContent=label;$('variant-package').append(link);}
  const notebook=document.createElement('a');notebook.href='/lab/appearance_inpainting.ipynb';notebook.download='appearance_inpainting.ipynb';notebook.textContent='Colab-Notebook für Einzel- und Dreierpakete';$('variant-package').append(notebook);
  for(const candidate of outcome.group.candidates){
    const article=document.createElement('article');article.className='candidate'+(outcome.group.selected===candidate.run_id?' selected':'');
    const title=document.createElement('h3');title.textContent='Seed '+candidate.seed;
    const previews=document.createElement('div');previews.className='candidate-comparison';
    const views=candidate.diagnostics?.available?[['raw_candidate.png','Modellvorschlag'],['result.png','Endergebnis']]:[['result.png','Endergebnis']];
    for(const [file,label] of views){const figure=document.createElement('figure'),caption=document.createElement('figcaption'),preview=document.createElement('img');caption.textContent=label;preview.src=path(file,candidate.run_id);preview.alt=label+' mit Seed '+candidate.seed;figure.append(caption,preview);previews.append(figure);}
    const difference=document.createElement('a');difference.href=path('comparison.png',candidate.run_id);difference.target='_blank';difference.rel='noopener';difference.textContent='Vergleich und Differenz öffnen';
    const metrics=document.createElement('p');metrics.textContent=candidate.metrics.changed_pixels+' veränderte Pixel. Gewünschten Inhalt bitte prüfen.';
    const choose=document.createElement('button');choose.textContent='Diese Variante auswählen';
    choose.onclick=async()=>{try{await laboratoryJob('variant_select',{group_id:laboratory.group.group_id,run_id:candidate.run_id},showResult);laboratory.group.selected=candidate.run_id;showVariants({group:laboratory.group,message:'Variante ausgewählt. Oben „Ergebnis als Arbeitsbild übernehmen“ verwenden, um darauf weiterzuarbeiten.'});}catch(error){$('variants-status').textContent=error.message;}};
    article.append(title,previews,difference,metrics,choose);$('variant-candidates').append(article);
  }
  if(outcome.group.errors.length)$('variants-status').textContent+='\n'+outcome.group.errors.map(item=>'Seed '+item.seed+': '+item.error).join('\n');controls();
}
for(const [id,action] of [['variants-generate','variants'],['variants-export','variants_export']])$(id).onclick=async()=>{try{await laboratoryJob(action,{region:$('region').value,...inpaintPayload()},showVariants);}catch(error){$('variants-status').textContent=error.message;}};
$('variants-import').onchange=async event=>{const file=event.target.files[0];if(!file)return;try{if(file.size>64_000_000)throw Error('Ergebnispaket maximal 64 MB.');await laboratoryJob('variants_import',{group_id:laboratory.group.group_id,content:(await encode(file)).split(',')[1]},showVariants);}catch(error){$('variants-status').textContent=error.message;}finally{event.target.value='';}};
const sourceQuery=new URLSearchParams(location.search);
if(sourceQuery.has('source_image')){state.busy=true;controls();api('lab/source?'+sourceQuery).then(data=>loadUploadedImage(data.content,data.filename)).then(()=>{history.replaceState({},'','/lab');status('Bildstand als unabhängige Laborreferenz kopiert. Der Textdialog bleibt unverändert.');}).catch(error=>status(error.message,true)).finally(()=>{state.busy=false;controls();});}
controls();
