'use strict';
const $=id=>document.getElementById(id);
const state={image:null,revision:0,busy:false,base:null,run:null,maskMeta:null,maskPixels:0,gpu:null};
// The authoritative mask has one byte per pixel. Canvas is display-only:
// color management or fingerprinting protection must never modify edit masks.
const mask={width:0,height:0,pixels:new Uint8Array(0)};
const editor=$('mask-editor'), ctx=editor.getContext('2d');
let drawing=false,last=null;
function status(text,error=false){for(const id of ['status','apply-status','inpaint-status']){$(id).textContent=text;$(id).classList.toggle('error',error);}}
function controls(){
  document.querySelectorAll('button,input,select,textarea').forEach(el=>el.disabled=state.busy||(el.id!=='upload'&&!state.image));
  for(const id of ['gpu-url','gpu-token','gpu-connect'])$(id).disabled=state.busy;
  $('gpu-disconnect').disabled=state.busy||!state.gpu?.connected;
  $('run-inpaint').disabled=state.busy||!state.image||!state.maskPixels||!state.gpu?.connected;
  $('run-inpaint').textContent=state.busy?'Wird verarbeitet …':'Bearbeitung starten';
  $('run-inpaint').title=!state.gpu?.connected?'Zuerst GPU-Dienst verbinden.':!state.maskPixels?'Zuerst eine Maske bestimmen oder zeichnen.':'';
  $('export-inpaint').disabled=state.busy||!state.image||!state.maskPixels;
  $('auto-mask').disabled=state.busy||!state.image||!['iris','skin','hair','beard'].includes($('region').value);
  $('adopt').disabled=state.busy||!state.run;
  $('apply').disabled=state.busy||!state.image||state.maskPixels===0;
  $('apply').textContent=state.busy?'Wird verarbeitet …':'Farbe anwenden';
  $('mask-state').textContent=state.maskPixels?(state.maskMeta?.purpose==='create'?`Bearbeitungsfläche bereit: ${state.maskPixels.toLocaleString('de-DE')} Pixel. Für neue Haare unten „Bearbeitung starten“ verwenden.`:`Maske bereit: ${state.maskPixels.toLocaleString('de-DE')} Pixel. „Farbe anwenden“ verwendet sie direkt; Herunterladen ist optional.`):'Noch keine Maske. Bereich automatisch bestimmen oder einzeichnen. Ein Download ist nicht nötig.';
  $('side-label').hidden=$('pupil-label').hidden=$('region').value!=='iris';
  $('beard-options').hidden=$('region').value!=='beard';
  const creating=$('beard-mode').value==='create';
  $('beard-confidence-label').hidden=creating;$('beard-scale-label').hidden=!creating;
  $('auto-mask').textContent=$('region').value==='beard'&&creating?'Bearbeitungsfläche erstellen':'Maske automatisch bestimmen';
  $('beard-help').textContent=creating?'Erstellt anhand von Nase, Mund und Kiefer eine runde Fläche für neue Haare, auch auf bartloser Haut. Dafür ist kein Bartmodell nötig. Fläche und Randzugabe prüfen; für Colab-Inpainting gedacht, Farbkorrektur würde Haut färben.':'YOLO erkennt vorhandenes Barthaar lokal auf CPU. Erster Aufruf: ggf. 92 MB Download. Die Schwelle verwirft unsichere Erkennungen. Randzugabe erweitert die erkannte Fläche, etwa für Haarspitzen beim Entfernen.';
}
async function api(path,body,binary=false){
  const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),20000);
  try{const response=await fetch('/api/'+path,{signal:controller.signal,...(body?{method:'POST',headers:{'Content-Type':'application/json','X-Appearance':'1'},body:JSON.stringify(body)}:{})});
    if(binary&&response.ok)return await response.blob();
    const data=await response.json();if(!response.ok)throw Error(data.error||'Anfrage fehlgeschlagen.');return data;
  }catch(error){if(error.name==='AbortError')throw Error('Der lokale Server antwortet nicht. Server und Verbindung prüfen.');throw error;}
  finally{clearTimeout(timer);}
}
function path(name,run=null){return `/api/images/${state.image.image_id}/${run?'runs/'+run+'/':''}${name}`;}
function encode(file){return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=()=>reject(Error('Datei konnte nicht gelesen werden.'));reader.readAsDataURL(file);});}
function image(url){return new Promise((resolve,reject)=>{const img=new Image();img.onload=()=>resolve(img);img.onerror=()=>reject(Error('Bild konnte nicht geladen werden.'));img.src=url;});}
function maskPayload(){
  const chunks=[];for(let start=0;start<mask.pixels.length;start+=32768)chunks.push(String.fromCharCode(...mask.pixels.subarray(start,start+32768)));
  return {encoding:'gray8',width:mask.width,height:mask.height,data:btoa(chunks.join(''))};
}
function receiveMask(data){
  if(data.encoding!=='gray8'||data.width!==mask.width||data.height!==mask.height)throw Error('Maske und Arbeitsbild passen nicht zusammen.');
  const bytes=atob(data.data);if(bytes.length!==mask.width*mask.height)throw Error('Unvollständige Maskenübertragung.');
  mask.pixels=Uint8Array.from(bytes,value=>value.charCodeAt(0));draw();
}
function draw(){
  if(!state.base)return;
  if($('request-download'))$('request-download').hidden=true;
  ctx.clearRect(0,0,editor.width,editor.height);ctx.drawImage(state.base,0,0);
  state.maskPixels=0;const pixels=ctx.createImageData(mask.width,mask.height);
  for(let index=0;index<mask.pixels.length;index++){const a=mask.pixels[index];if(a)state.maskPixels++;const offset=index*4;pixels.data[offset]=240;pixels.data[offset+1]=65;pixels.data[offset+2]=85;pixels.data[offset+3]=Math.round(a*.48);}
  if($('show-mask').checked){const overlay=document.createElement('canvas');overlay.width=mask.width;overlay.height=mask.height;overlay.getContext('2d').putImageData(pixels,0,0);ctx.drawImage(overlay,0,0);}
  $('mask-download').hidden=state.maskPixels===0;controls();
}
function clearMask(){mask.pixels=new Uint8Array(mask.width*mask.height);state.maskMeta=null;draw();}
async function refreshBase(){state.base=await image(path('base.png')+'?v='+Date.now());editor.width=mask.width=state.base.width;editor.height=mask.height=state.base.height;clearMask();}
async function job(action,extra={},complete=null){
  if(state.busy)throw Error('Bitte den laufenden Auftrag abwarten.');
  if(!state.image)throw Error('Zuerst ein Bild auswählen.');
  state.busy=true;controls();status('Auftrag wird vorbereitet …');
  try{const task=await api('jobs',{image_id:state.image.image_id,revision:state.revision,region:$('region').value,action,...extra});
    for(;;){const info=await api('jobs/'+task.id);if(info.status==='error')throw Error(info.error);if(info.status==='done'){if(complete)await complete(info.outcome);return info.outcome;}status(`${info.phase} · ${info.elapsed} s`);await new Promise(resolve=>setTimeout(resolve,400));}
  }finally{state.busy=false;controls();}
}
async function showResult(outcome){
  state.run=outcome.run_id;
  for(const id of ['result','difference']){$(id).src=path(id+'.png',state.run);$(id).hidden=false;}
  $('metrics').textContent=JSON.stringify(outcome.metrics,null,2);$('request').textContent=JSON.stringify(outcome.request,null,2);
  $('downloads').replaceChildren();for(const [file,title] of [['result.png','Ergebnis'],['difference.png','Differenz'],['comparison.png','Vergleich'],['bundle.zip','Alles als ZIP']]){const link=document.createElement('a');link.href=path(file,state.run);link.download=file;link.textContent=title;$('downloads').append(link);}controls();status(outcome.message);$('result').scrollIntoView({behavior:'smooth',block:'center'});
}
$('upload').onchange=async event=>{
  const file=event.target.files[0];if(!file)return;
  try{if(file.size>20_000_000)throw Error('Maximal 20 MB pro Bild.');state.busy=true;controls();status('Bild wird geladen …');
    const uploaded=await api('images',{filename:file.name,content:(await encode(file)).split(',')[1]});state.image=uploaded;state.revision=0;state.run=null;
    $('original').src=path('original.png');$('original').hidden=false;$('result').hidden=$('difference').hidden=true;$('downloads').replaceChildren();$('metrics').textContent='Noch keine Bearbeitung.';$('request').textContent='Noch kein Auftrag.';
    $('image-info').textContent=`${uploaded.filename} · ${uploaded.size.join(' × ')} px`;await refreshBase();status('Bild geladen. Maske automatisch bestimmen oder direkt einzeichnen.');
  }catch(error){status(error.message,true);}finally{state.busy=false;controls();event.target.value='';}
};
$('auto-mask').onclick=async()=>{try{clearMask();await job('mask',{side:$('side').value,pupil_fraction:Number($('pupil').value),beard_part:$('beard-part').value,beard_confidence:Number($('beard-confidence').value),beard_mode:$('beard-mode').value,beard_scale:Number($('beard-scale').value),beard_padding:Number($('beard-padding').value)},async outcome=>{receiveMask(await api(`images/${state.image.image_id}/mask-data`));state.maskMeta=outcome.mask;$('mask-info').textContent=outcome.mask.note;$('request').textContent=JSON.stringify(outcome.mask,null,2);status(outcome.mask.purpose==='create'?'Bearbeitungsfläche erstellt. Prüfen und unten die Inpainting-Bearbeitung starten.':outcome.message+' Du kannst die Farbe jetzt direkt anwenden.');});}catch(error){status(error.message,true);}};
$('clear-mask').onclick=clearMask;
$('region').onchange=()=>{clearMask();syncBeardTask();controls();$('mask-info').textContent=$('region').value==='custom'?'Diesen Bereich bitte einzeichnen oder eine Maske importieren.':'Automatische Maske bestimmen und visuell prüfen.';};
for(const id of ['beard-part','beard-confidence','beard-mode','beard-scale','beard-padding'])$(id).onchange=()=>{clearMask();if(id==='beard-part'||id==='beard-mode')syncBeardTask();controls();status('Bartauswahl geändert. Maske bitte erneut bestimmen.');};
$('beard-scale').oninput=()=>$('beard-scale-value').textContent=Math.round(Number($('beard-scale').value)*100)+' %';
for(const id of ['side','pupil'])$(id).onchange=()=>{clearMask();status('Auswahl geändert. Iris-Maske bitte erneut bestimmen.');};
$('pupil').oninput=()=>$('pupil-value').textContent=Math.round(Number($('pupil').value)*100)+' % des Irisradius';
$('show-mask').onchange=draw;
for(const id of ['amount','brightness','saturation'])$(id).oninput=()=>$(id+'-value').textContent=id==='amount'?Math.round(Number($(id).value)*100)+' %':$(id).value;
$('mask-import').onchange=async event=>{const file=event.target.files[0];if(!file)return;try{state.busy=true;controls();receiveMask(await api('masks/decode',{image_id:state.image.image_id,mask:(await encode(file)).split(',')[1]}));state.maskMeta=null;status('Maske importiert. Bitte prüfen.');}catch(error){status(error.message,true);}finally{state.busy=false;controls();event.target.value='';}};
$('mask-download').onclick=async event=>{event.preventDefault();try{state.busy=true;controls();const blob=await api('masks/png',{image_id:state.image.image_id,mask:maskPayload()},true);const url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='mask.png';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(error){status(error.message,true);}finally{state.busy=false;controls();}};
function point(event){const rect=editor.getBoundingClientRect();return {x:(event.clientX-rect.left)*mask.width/rect.width,y:(event.clientY-rect.top)*mask.height/rect.height};}
function stroke(a,b){
  const radius=Number($('brush').value)/2,dx=b.x-a.x,dy=b.y-a.y,length=dx*dx+dy*dy;
  const left=Math.max(0,Math.floor(Math.min(a.x,b.x)-radius-1)),right=Math.min(mask.width-1,Math.ceil(Math.max(a.x,b.x)+radius+1));
  const top=Math.max(0,Math.floor(Math.min(a.y,b.y)-radius-1)),bottom=Math.min(mask.height-1,Math.ceil(Math.max(a.y,b.y)+radius+1));
  for(let y=top;y<=bottom;y++)for(let x=left;x<=right;x++){const t=length?Math.max(0,Math.min(1,((x+.5-a.x)*dx+(y+.5-a.y)*dy)/length)):0;
    const coverage=Math.max(0,Math.min(1,radius+.5-Math.hypot(x+.5-a.x-t*dx,y+.5-a.y-t*dy))),index=y*mask.width+x;
    if(coverage)mask.pixels[index]=Math.round(mask.pixels[index]*(1-coverage)+($('erase').checked?0:255)*coverage);
  }draw();
}
editor.onpointerdown=event=>{if(state.busy||!state.image)return;drawing=true;last=point(event);editor.setPointerCapture(event.pointerId);stroke(last,last);};
editor.onpointermove=event=>{if(!drawing)return;const next=point(event);stroke(last,next);last=next;};
editor.onpointerup=editor.onpointercancel=()=>{drawing=false;last=null;};
$('apply').onclick=async()=>{try{await job('color',{mask:maskPayload(),parameters:{color:$('color').value,amount:Number($('amount').value),brightness:Number($('brightness').value),saturation:Number($('saturation').value),preserve_luminance:$('preserve').checked}},showResult);}catch(error){status(error.message,true);}};
for(const action of ['adopt','reset'])$(action).onclick=async()=>{try{const outcome=await job(action);state.revision=outcome.revision;await refreshBase();if(action==='reset'){state.run=null;$('result').hidden=$('difference').hidden=true;$('downloads').replaceChildren();$('metrics').textContent='Auf Original zurückgesetzt.';$('request').textContent='Noch kein Auftrag.';}status(outcome.message);controls();}catch(error){status(error.message,true);}};
controls();

const prompts={remove_beard:'A clean-shaven face with natural skin texture. Preserve the same jaw shape, lips, facial features, lighting and photographic style.',add_beard:'A short neatly trimmed beard, realistic individual facial hairs. Preserve the same facial features, jaw shape and lighting.',add_moustache:'A natural realistic moustache above the upper lip, individual facial hairs. Keep the chin and cheeks clean-shaven. Preserve the lips, nose, facial features, lighting and photographic style.',hairstyle:'Short naturally textured brown hair, realistic individual strands. Preserve the face, forehead shape, lighting and photographic style.',custom:''};
function syncBeardTask(){
  const current=$('inpaint-operation').value;
  if($('region').value!=='beard'||current==='custom')return;
  const next=$('beard-mode').value==='detect'?'remove_beard':$('beard-part').value==='moustache'?'add_moustache':'add_beard';
  if(next!==current){$('inpaint-operation').value=next;$('inpaint-prompt').value=prompts[next];}
}
$('inpaint-operation').onchange=()=>{
  const operation=$('inpaint-operation').value;$('inpaint-prompt').value=prompts[operation];
  if(operation!=='custom'){$('region').value=operation==='hairstyle'?'hair':'beard';
    if(operation!=='hairstyle'){$('beard-mode').value=['add_beard','add_moustache'].includes(operation)?'create':'detect';$('beard-part').value=operation==='add_moustache'?'moustache':'all';}
    $('region').onchange();status('Aufgabe ausgewählt. Die Maske für diesen Bereich bestimmen oder einzeichnen.');}
  $('request-download').hidden=true;
};
function inpaintPayload(){return {mask:maskPayload(),operation:$('inpaint-operation').value,prompt:$('inpaint-prompt').value,
    negative_prompt:$('inpaint-negative').value,parameters:{seed:Number($('seed').value),steps:Number($('steps').value),max_side:Number($('max-side').value),strength:Number($('strength').value),guidance:Number($('guidance').value)}};}
$('export-inpaint').onclick=async()=>{try{
  const outcome=await job('export_inpaint',inpaintPayload());
  const link=$('request-download');link.href=path('request.zip',outcome.run_id);link.hidden=false;
  $('request').textContent=JSON.stringify(outcome.request,null,2);status(outcome.message);link.click();
}catch(error){status(error.message,true);}};
$('run-inpaint').onclick=async()=>{try{await job('inpaint',inpaintPayload(),showResult);}catch(error){status(error.message,true);}};
function connectionStatus(data){
  state.gpu=data;
  $('gpu-connection-status').classList.remove('error');
  $('gpu-connection-status').textContent=data.connected?`Verbindung eingerichtet: ${data.model.model_id}. ${data.model.loaded?'Modell ist geladen.':'Modell wird beim ersten Auftrag geladen.'}`:'Nicht verbunden. Farbe und Masken funktionieren weiterhin lokal.';
  if(data.url)$('gpu-url').value=data.url;
  controls();
}
async function configureGpu(disconnect=false){
  state.busy=true;controls();$('gpu-connection-status').textContent='Verbindung wird geprüft …';
  try{const data=await api('inpainting/connection',disconnect?{disconnect:true}:{url:$('gpu-url').value.trim(),token:$('gpu-token').value.trim()});connectionStatus(data);$('gpu-token').value='';}
  catch(error){$('gpu-connection-status').textContent=error.message;$('gpu-connection-status').classList.add('error');}
  finally{state.busy=false;controls();}
}
$('gpu-connect').onclick=()=>configureGpu();$('gpu-disconnect').onclick=()=>configureGpu(true);
api('inpainting/connection').then(connectionStatus).catch(error=>{$('gpu-connection-status').textContent=error.message;});
$('import-inpaint').onchange=async event=>{const file=event.target.files[0];if(!file)return;try{
  if(file.size>20_000_000)throw Error('Ergebnis-ZIP maximal 20 MB; gegebenenfalls mit einem kleineren Bild testen.');
  const outcome=await job('import_inpaint',{content:(await encode(file)).split(',')[1]});await showResult(outcome);
}catch(error){status(error.message,true);}finally{event.target.value='';}};
