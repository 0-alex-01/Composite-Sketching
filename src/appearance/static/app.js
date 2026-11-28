'use strict';
const $=id=>document.getElementById(id);
const state={image:null,revision:0,busy:false,base:null,run:null,maskMeta:null};
const mask=document.createElement('canvas'), ink=mask.getContext('2d',{willReadFrequently:true});
const editor=$('mask-editor'), ctx=editor.getContext('2d');
let drawing=false,last=null;
function status(text,error=false){$('status').textContent=text;$('status').classList.toggle('error',error);}
function controls(){
  document.querySelectorAll('button,input,select,textarea').forEach(el=>el.disabled=state.busy||(el.id!=='upload'&&!state.image));
  $('auto-mask').disabled=state.busy||!state.image||!['iris','skin','hair'].includes($('region').value);
  $('adopt').disabled=state.busy||!state.run;
  $('side-label').hidden=$('pupil-label').hidden=$('region').value!=='iris';
}
async function api(path,body){const response=await fetch('/api/'+path,body?{method:'POST',headers:{'Content-Type':'application/json','X-Appearance':'1'},body:JSON.stringify(body)}:{});const data=await response.json();if(!response.ok)throw Error(data.error||'Anfrage fehlgeschlagen.');return data;}
function path(name,run=null){return `/api/images/${state.image.image_id}/${run?'runs/'+run+'/':''}${name}`;}
function encode(file){return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=()=>reject(Error('Datei konnte nicht gelesen werden.'));reader.readAsDataURL(file);});}
function image(url){return new Promise((resolve,reject)=>{const img=new Image();img.onload=()=>resolve(img);img.onerror=()=>reject(Error('Bild konnte nicht geladen werden.'));img.src=url;});}
function draw(){
  if(!state.base)return;
  if($('request-download'))$('request-download').hidden=true;
  ctx.clearRect(0,0,editor.width,editor.height);ctx.drawImage(state.base,0,0);
  if($('show-mask').checked){const pixels=ink.getImageData(0,0,mask.width,mask.height);for(let i=0;i<pixels.data.length;i+=4){const a=pixels.data[i];pixels.data[i]=240;pixels.data[i+1]=65;pixels.data[i+2]=85;pixels.data[i+3]=Math.round(a*.48);}const overlay=document.createElement('canvas');overlay.width=mask.width;overlay.height=mask.height;overlay.getContext('2d').putImageData(pixels,0,0);ctx.drawImage(overlay,0,0);}
  $('mask-download').hidden=false;$('mask-download').href=mask.toDataURL('image/png');
}
function clearMask(){ink.fillStyle='black';ink.fillRect(0,0,mask.width,mask.height);state.maskMeta=null;draw();}
async function refreshBase(){state.base=await image(path('base.png')+'?v='+Date.now());editor.width=mask.width=state.base.width;editor.height=mask.height=state.base.height;clearMask();}
async function job(action,extra={}){
  if(state.busy)throw Error('Bitte den laufenden Auftrag abwarten.');
  if(!state.image)throw Error('Zuerst ein Bild auswählen.');
  state.busy=true;controls();status('Auftrag wird vorbereitet …');
  try{const task=await api('jobs',{image_id:state.image.image_id,revision:state.revision,region:$('region').value,action,...extra});
    for(;;){const info=await api('jobs/'+task.id);if(info.status==='error')throw Error(info.error);if(info.status==='done')return info.outcome;status(`${info.phase} · ${info.elapsed} s`);await new Promise(resolve=>setTimeout(resolve,400));}
  }finally{state.busy=false;controls();}
}
async function showResult(outcome){
  state.run=outcome.run_id;
  for(const id of ['result','difference']){$(id).src=path(id+'.png',state.run);$(id).hidden=false;}
  $('metrics').textContent=JSON.stringify(outcome.metrics,null,2);$('request').textContent=JSON.stringify(outcome.request,null,2);
  $('downloads').replaceChildren();for(const [file,title] of [['result.png','Ergebnis'],['difference.png','Differenz'],['comparison.png','Vergleich'],['bundle.zip','Alles als ZIP']]){const link=document.createElement('a');link.href=path(file,state.run);link.download=file;link.textContent=title;$('downloads').append(link);}controls();status(outcome.message);
}
$('upload').onchange=async event=>{
  const file=event.target.files[0];if(!file)return;
  try{if(file.size>20_000_000)throw Error('Maximal 20 MB pro Bild.');state.busy=true;controls();status('Bild wird geladen …');
    const uploaded=await api('images',{filename:file.name,content:(await encode(file)).split(',')[1]});state.image=uploaded;state.revision=0;state.run=null;
    $('original').src=path('original.png');$('original').hidden=false;$('result').hidden=$('difference').hidden=true;$('downloads').replaceChildren();$('metrics').textContent='Noch keine Bearbeitung.';$('request').textContent='Noch kein Auftrag.';
    $('image-info').textContent=`${uploaded.filename} · ${uploaded.size.join(' × ')} px`;await refreshBase();status('Bild geladen. Maske automatisch bestimmen oder direkt einzeichnen.');
  }catch(error){status(error.message,true);}finally{state.busy=false;controls();event.target.value='';}
};
$('auto-mask').onclick=async()=>{try{const outcome=await job('mask',{side:$('side').value,pupil_fraction:Number($('pupil').value)});const bitmap=await image(path('mask.png')+'?v='+Date.now());ink.drawImage(bitmap,0,0);state.maskMeta=outcome.mask;draw();$('mask-info').textContent=outcome.mask.note;status(outcome.message);}catch(error){status(error.message,true);}};
$('clear-mask').onclick=clearMask;
$('region').onchange=()=>{clearMask();controls();$('mask-info').textContent=['beard','custom'].includes($('region').value)?'Diesen Bereich bitte einzeichnen oder eine Maske importieren.':'Automatische Maske bestimmen und visuell prüfen.';};
for(const id of ['side','pupil'])$(id).onchange=()=>{clearMask();status('Auswahl geändert. Iris-Maske bitte erneut bestimmen.');};
$('pupil').oninput=()=>$('pupil-value').textContent=Math.round(Number($('pupil').value)*100)+' % des Irisradius';
$('show-mask').onchange=draw;
for(const id of ['amount','brightness','saturation'])$(id).oninput=()=>$(id+'-value').textContent=id==='amount'?Math.round(Number($(id).value)*100)+' %':$(id).value;
$('mask-import').onchange=async event=>{const file=event.target.files[0];if(!file)return;try{const bitmap=await image(await encode(file));if(bitmap.width!==mask.width||bitmap.height!==mask.height)throw Error('Maske und Bild müssen dieselbe Größe haben.');ink.fillStyle='black';ink.fillRect(0,0,mask.width,mask.height);ink.drawImage(bitmap,0,0);state.maskMeta=null;draw();status('Maske importiert. Bitte prüfen.');}catch(error){status(error.message,true);}finally{event.target.value='';}};
function point(event){const rect=editor.getBoundingClientRect();return {x:(event.clientX-rect.left)*mask.width/rect.width,y:(event.clientY-rect.top)*mask.height/rect.height};}
function stroke(a,b){ink.strokeStyle=$('erase').checked?'black':'white';ink.lineWidth=Number($('brush').value);ink.lineCap='round';ink.beginPath();ink.moveTo(a.x,a.y);ink.lineTo(b.x+.001,b.y+.001);ink.stroke();draw();}
editor.onpointerdown=event=>{if(state.busy||!state.image)return;drawing=true;last=point(event);editor.setPointerCapture(event.pointerId);stroke(last,last);};
editor.onpointermove=event=>{if(!drawing)return;const next=point(event);stroke(last,next);last=next;};
editor.onpointerup=editor.onpointercancel=()=>{drawing=false;last=null;};
$('apply').onclick=async()=>{try{const outcome=await job('color',{mask:mask.toDataURL('image/png'),parameters:{color:$('color').value,amount:Number($('amount').value),brightness:Number($('brightness').value),saturation:Number($('saturation').value),preserve_luminance:$('preserve').checked}});await showResult(outcome);}catch(error){status(error.message,true);}};
for(const action of ['adopt','reset'])$(action).onclick=async()=>{try{const outcome=await job(action);state.revision=outcome.revision;await refreshBase();if(action==='reset'){state.run=null;$('result').hidden=$('difference').hidden=true;$('downloads').replaceChildren();$('metrics').textContent='Auf Original zurückgesetzt.';$('request').textContent='Noch kein Auftrag.';}status(outcome.message);controls();}catch(error){status(error.message,true);}};
controls();

const prompts={remove_beard:'A clean-shaven face with natural skin texture. Preserve the same jaw shape, lips, facial features, lighting and photographic style.',add_beard:'A short neatly trimmed beard, realistic individual facial hairs. Preserve the same facial features, jaw shape and lighting.',hairstyle:'Short naturally textured brown hair, realistic individual strands. Preserve the face, forehead shape, lighting and photographic style.',custom:''};
$('inpaint-operation').onchange=()=>{
  const operation=$('inpaint-operation').value;$('inpaint-prompt').value=prompts[operation];
  if(operation!=='custom'){$('region').value=operation==='hairstyle'?'hair':'beard';$('region').onchange();status('Aufgabe ausgewählt. Die Maske für diesen Bereich bestimmen oder einzeichnen.');}
  $('request-download').hidden=true;
};
$('export-inpaint').onclick=async()=>{try{
  const outcome=await job('export_inpaint',{mask:mask.toDataURL('image/png'),operation:$('inpaint-operation').value,prompt:$('inpaint-prompt').value,
    negative_prompt:'different person, changed facial features, distorted face, blurry, waxy skin, artifacts',parameters:{seed:Number($('seed').value),steps:Number($('steps').value),max_side:Number($('max-side').value),strength:Number($('strength').value),guidance:Number($('guidance').value)}});
  const link=$('request-download');link.href=path('request.zip',outcome.run_id);link.hidden=false;
  $('request').textContent=JSON.stringify(outcome.request,null,2);status(outcome.message);link.click();
}catch(error){status(error.message,true);}};
$('import-inpaint').onchange=async event=>{const file=event.target.files[0];if(!file)return;try{
  if(file.size>20_000_000)throw Error('Ergebnis-ZIP maximal 20 MB; gegebenenfalls mit einem kleineren Bild testen.');
  const outcome=await job('import_inpaint',{content:(await encode(file)).split(',')[1]});await showResult(outcome);
}catch(error){status(error.message,true);}finally{event.target.value='';}};
