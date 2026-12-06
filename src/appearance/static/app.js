'use strict';
const $=id=>document.getElementById(id);
const state={image:null,revision:0,busy:false,base:null,run:null,resultMask:null,gpu:null,maskMeta:null,maskPixels:0,reviewRequired:false,reviewToken:null,actions:null,actionPlan:null,actionPrepared:false};
const actionCases=[];
const apiPrefix=location.pathname.startsWith('/lab')?'/lab/api/':'/api/';
// The authoritative mask has one byte per pixel. Canvas is display-only:
// color management or fingerprinting protection must never modify edit masks.
const mask={width:0,height:0,pixels:new Uint8Array(0)};
const editor=$('mask-editor'), ctx=editor.getContext('2d');
let drawing=false,last=null;
function status(text,error=false){for(const id of ['status','apply-status','inpaint-status']){$(id).textContent=text;$(id).classList.toggle('error',error);}}
function controls(){
  window.labBeforeControls?.();
  const needsReview=state.reviewRequired&&!state.reviewToken;
  document.querySelectorAll('button,input,select,textarea').forEach(el=>el.disabled=state.busy||(el.id!=='upload'&&!state.image));
  for(const id of ['gpu-url','gpu-token','gpu-connect'])$(id).disabled=state.busy;
  for(const id of ['action-url','action-token','action-connect','action-text','action-json','action-validate','action-download','action-case'])$(id).disabled=state.busy;
  for(const id of ['action-case-text','action-case-reference'])$(id).disabled=state.busy||!selectedCase();
  $('action-disconnect').disabled=state.busy||!state.actions?.connected;
  $('action-interpret').disabled=state.busy||!state.actions?.connected;
  const canPrepare=state.actionPlan?.executable&&state.actionPlan?.tool!=='warp';
  $('action-prepare').disabled=state.busy||!state.image||!canPrepare;
  $('action-apply').disabled=state.busy||!state.actionPrepared||!state.maskPixels||needsReview||
    (state.actionPlan?.tool==='inpaint'&&!state.gpu?.connected);
  $('gpu-disconnect').disabled=state.busy||!state.gpu?.connected;
  $('run-inpaint').disabled=state.busy||!state.image||!state.maskPixels||!state.gpu?.connected||needsReview;
  $('run-inpaint').textContent=state.busy?'Wird verarbeitet …':'Bearbeitung starten';
  $('run-inpaint').title=!state.gpu?.connected?'Zuerst GPU-Dienst verbinden.':!state.maskPixels?'Zuerst eine Maske bestimmen oder zeichnen.':'';
  $('export-inpaint').disabled=state.busy||!state.image||!state.maskPixels||needsReview;
  $('auto-mask').disabled=state.busy||!state.image||!['iris','skin','hair','beard'].includes($('region').value);
  $('adopt').disabled=state.busy||!state.run;
  $('apply').disabled=state.busy||!state.image||state.maskPixels===0||needsReview;
  $('mask-review-label').hidden=!state.reviewRequired||!state.maskPixels;
  $('mask-review-info').textContent=needsReview&&state.maskPixels?'Automatischer Vorschlag: zuerst Haaransatz, Lippen, Haut und Hintergrund prüfen. Bei einem falschen Treffer nicht bestätigen.':state.reviewToken?'Genau diese Maske ist bestätigt. Änderungen erfordern eine neue Prüfung.':'';
  $('apply').textContent=state.busy?'Wird verarbeitet …':'Farbe anwenden';
  $('mask-state').textContent=state.maskPixels?(state.maskMeta?.purpose==='create'?`Bearbeitungsfläche bereit: ${state.maskPixels.toLocaleString('de-DE')} Pixel. Für neue Haare unten „Bearbeitung starten“ verwenden.`:`Maske bereit: ${state.maskPixels.toLocaleString('de-DE')} Pixel. „Farbe anwenden“ verwendet sie direkt; Herunterladen ist optional.`):'Noch keine Maske. Bereich automatisch bestimmen oder einzeichnen. Ein Download ist nicht nötig.';
  $('side-label').hidden=$('pupil-label').hidden=$('region').value!=='iris';
  $('beard-options').hidden=$('region').value!=='beard';
  const creating=$('beard-mode').value==='create';
  $('beard-confidence-label').hidden=creating;$('beard-scale-label').hidden=!creating;
  $('auto-mask').textContent=$('region').value==='beard'&&creating?'Bearbeitungsfläche erstellen':'Maske automatisch bestimmen';
  $('beard-help').textContent=creating?'Erstellt Platz für neue Haare auf Wangen, Kinn und Kiefer; Lippen bleiben geschützt. Für einen Vollbart „Gesamter Bart inkl. Schnurrbart“ wählen. Die rote Fläche muss den ganzen gewünschten Bart abdecken: Außerhalb entstehen keine neuen Haare. Farbkorrektur würde hier nur Haut färben.':'YOLO erkennt vorhandenes Barthaar lokal auf CPU. Erster Aufruf: ggf. 92 MB Download. Die Schwelle verwirft unsichere Erkennungen. Randzugabe erweitert die erkannte Fläche, etwa für Haarspitzen beim Entfernen.';
  const parts={all:'Gesamter Bart inkl. Schnurrbart',moustache:'Nur Schnurrbart','beard-only':'Bart ohne Schnurrbart'};
  $('inpaint-mask-summary').textContent=!state.maskPixels?'Noch keine Bearbeitungsmaske. Oben eine Fläche bestimmen oder zeichnen.':
    `Aktuelle Maske: ${state.maskPixels.toLocaleString('de-DE')} Pixel${state.maskMeta?.part?' · Vorschlag: '+parts[state.maskMeta.part]:''}. Nur die rot markierte Fläche darf verändert werden. Der Prompt vergrößert diese Fläche nicht.`;
  window.labControls?.();
}
async function api(path,body,binary=false){
  const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),20000);
  try{const response=await fetch(apiPrefix+path,{signal:controller.signal,...(body?{method:'POST',headers:{'Content-Type':'application/json','X-Appearance':'1'},body:JSON.stringify(body)}:{})});
    if(binary&&response.ok)return await response.blob();
    const data=await response.json();if(!response.ok)throw Error(data.error||'Anfrage fehlgeschlagen.');return data;
  }catch(error){if(error.name==='AbortError')throw Error('Der lokale Server antwortet nicht. Server und Verbindung prüfen.');throw error;}
  finally{clearTimeout(timer);}
}
function path(name,run=null){return `${apiPrefix}images/${state.image.image_id}/${run?'runs/'+run+'/':''}${name}`;}
function encode(file){return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=()=>reject(Error('Datei konnte nicht gelesen werden.'));reader.readAsDataURL(file);});}
function image(url){return new Promise((resolve,reject)=>{const img=new Image();img.onload=()=>resolve(img);img.onerror=()=>reject(Error('Bild konnte nicht geladen werden.'));img.src=url;});}
function maskPayload(){
  const chunks=[];for(let start=0;start<mask.pixels.length;start+=32768)chunks.push(String.fromCharCode(...mask.pixels.subarray(start,start+32768)));
  return {encoding:'gray8',width:mask.width,height:mask.height,data:btoa(chunks.join(''))};
}
function receiveMask(data){
  clearReview();
  if(data.encoding!=='gray8'||data.width!==mask.width||data.height!==mask.height)throw Error('Maske und Arbeitsbild passen nicht zusammen.');
  const bytes=atob(data.data);if(bytes.length!==mask.width*mask.height)throw Error('Unvollständige Maskenübertragung.');
  mask.pixels=Uint8Array.from(bytes,value=>value.charCodeAt(0));draw();
}
function draw(){
  if(!state.base)return;
  if($('request-download'))$('request-download').hidden=true;
  ctx.clearRect(0,0,editor.width,editor.height);ctx.drawImage(state.base,0,0);
  state.maskPixels=0;const pixels=ctx.createImageData(mask.width,mask.height);
  let changed=!!state.resultMask&&(state.resultMask.width!==mask.width||state.resultMask.height!==mask.height);
  for(let index=0;index<mask.pixels.length;index++){const a=mask.pixels[index];if(a)state.maskPixels++;if(state.resultMask&&!changed&&state.resultMask.pixels[index]!==a)changed=true;const offset=index*4;pixels.data[offset]=240;pixels.data[offset+1]=65;pixels.data[offset+2]=85;pixels.data[offset+3]=Math.round(a*.48);}
  const overlay=document.createElement('canvas');overlay.width=mask.width;overlay.height=mask.height;overlay.getContext('2d').putImageData(pixels,0,0);
  if($('show-mask').checked)ctx.drawImage(overlay,0,0);
  const preview=$('mask-preview'),previewContext=preview.getContext('2d');
  if(preview.width!==mask.width||preview.height!==mask.height){preview.width=mask.width;preview.height=mask.height;}
  preview.hidden=false;previewContext.clearRect(0,0,preview.width,preview.height);
  if($('mask-preview-gray').checked){const gray=previewContext.createImageData(mask.width,mask.height);for(let i=0;i<mask.pixels.length;i++){const j=i*4;gray.data[j]=gray.data[j+1]=gray.data[j+2]=mask.pixels[i];gray.data[j+3]=255;}previewContext.putImageData(gray,0,0);}
  else{previewContext.drawImage(state.base,0,0);previewContext.drawImage(overlay,0,0);}
  $('mask-preview-note').textContent=(state.maskPixels?`${state.maskPixels.toLocaleString('de-DE')} freigegebene Pixel auf dem aktuellen Arbeitsbild.`:'Aktuell keine Bearbeitungsfläche freigegeben.')+(changed?' Die aktuelle Maske unterscheidet sich von der Ergebnismaske. Diese findest du unter „Verwendete Maske und Arbeitsbild“.':'');
  $('mask-download').hidden=state.maskPixels===0;controls();
}
function clearReview(){state.reviewToken=null;$('mask-reviewed').checked=false;}
function clearMask(){clearReview();state.actionPrepared=false;mask.pixels=new Uint8Array(mask.width*mask.height);state.maskMeta=null;draw();}
async function refreshBase(){state.reviewRequired=false;state.base=await image(path('base.png')+'?v='+Date.now());editor.width=mask.width=state.base.width;editor.height=mask.height=state.base.height;clearMask();}
async function job(action,extra={},complete=null){
  if(state.busy)throw Error('Bitte den laufenden Auftrag abwarten.');
  if(!state.image)throw Error('Zuerst ein Bild auswählen.');
  state.busy=true;controls();status('Auftrag wird vorbereitet …');
  try{const task=await api('jobs',{image_id:state.image.image_id,revision:state.revision,region:$('region').value,review_token:state.reviewToken,action,...extra});
    for(;;){const info=await api('jobs/'+task.id);if(info.status==='error')throw Error(info.error);if(info.status==='done'){if(complete)await complete(info.outcome);return info.outcome;}status(`${info.phase} · ${info.elapsed} s`);await new Promise(resolve=>setTimeout(resolve,400));}
  }finally{state.busy=false;controls();}
}
async function showResult(outcome){
  state.run=outcome.run_id;
  for(const id of ['result','difference']){$(id).src=path(id+'.png',state.run);$(id).hidden=false;}
  $('metrics').textContent=JSON.stringify(outcome.metrics,null,2);$('request').textContent=JSON.stringify(outcome.request,null,2);
  $('step-inspection').hidden=false;
  for(const [id,file] of [['step-base','base.png'],['step-mask','overlay.png'],['step-difference','step_difference.png']])$(id).src=path(file,state.run);
  const usedMask=await api(`images/${state.image.image_id}/runs/${state.run}/mask-data`);state.resultMask={width:usedMask.width,height:usedMask.height,pixels:Uint8Array.from(atob(usedMask.data),value=>value.charCodeAt(0))};
  const diagnostic=outcome.diagnostics||outcome.metrics?.diagnostics;
  $('raw-candidate').hidden=$('model-inspection').hidden=!diagnostic?.available;
  if(diagnostic?.available){$('raw-candidate').src=path('raw_candidate.png',state.run);$('raw-note').textContent='Modellvorschlag vor der Maskenüberblendung. Änderungen außerhalb der Maske werden erst im Endergebnis zurückgenommen.';
    for(const [id,file] of [['inference-image','inference_image.png'],['inference-mask','inference_mask.png'],['model-output','model_output.png']])$(id).src=path(file,state.run);
    $('model-inspection-info').textContent=`Rohbild: ${diagnostic.raw_changed_pixels.toLocaleString('de-DE')} veränderte Pixel, davon ${diagnostic.raw_changed_outside_mask.toLocaleString('de-DE')} außerhalb der Maske.\nMaskenüberblendung hat ${diagnostic.compositing_changed_pixels.toLocaleString('de-DE')} Pixel des Modellvorschlags verändert. ${diagnostic.soft_mask_pixels.toLocaleString('de-DE')} Maskenpixel sind teiltransparent. Das sind Pixelmessungen, keine Bestätigung des gewünschten Inhalts.`;
  }else{$('raw-candidate').removeAttribute('src');$('raw-note').textContent=outcome.request?.backend==='sdxl-inpaint'?'Dieses Ergebnis enthält kein gespeichertes Rohbild. Für neue Aufträge das aktuelle SDXL-Notebook verwenden. Alte Rohbilder lassen sich nicht nachträglich rekonstruieren.':'Bei Warping und Farbkorrektur gibt es keine SDXL-Rohbild-Ausgabe.';}
  const downloads=[['result.png','Endergebnis'],['mask.png','Verwendete Maske'],['overlay.png','Maskenüberlagerung'],['difference.png','Differenz zum Original'],['step_difference.png','Differenz dieses Schritts'],['comparison.png','Vergleich'],['bundle.zip','Alles als ZIP']];
  if(diagnostic?.available)downloads.splice(1,0,['raw_candidate.png','Modellvorschlag'],['model_output.png','Rohe Modell-Ausgabe'],['inference_image.png','Modelleingabe'],['inference_mask.png','Modellmaske']);
  $('downloads').replaceChildren();for(const [file,title] of downloads){const link=document.createElement('a');link.href=path(file,state.run);link.download=file;link.textContent=title;$('downloads').append(link);}draw();controls();status(outcome.message);$('result').scrollIntoView({behavior:'smooth',block:'center'});
}
function clearResultInspection(){state.resultMask=null;$('raw-candidate').hidden=$('step-inspection').hidden=$('model-inspection').hidden=true;$('raw-candidate').removeAttribute('src');$('raw-note').textContent='Nach einer neuen Inpainting-Generierung erscheint hier das Rohbild vor der Maskenüberblendung.';}
async function loadUploadedImage(content,filename){
    const uploaded=await api('images',{filename,content});state.image=uploaded;state.revision=0;state.run=null;
    clearResultInspection();
    $('original').src=path('original.png');$('original').hidden=false;$('result').hidden=$('difference').hidden=true;$('downloads').replaceChildren();$('metrics').textContent='Noch keine Bearbeitung.';$('request').textContent='Noch kein Auftrag.';
    $('image-info').textContent=`${uploaded.filename} · ${uploaded.size.join(' × ')} px`;await refreshBase();status('Bild geladen. Maske automatisch bestimmen oder direkt einzeichnen.');
}
$('upload').onchange=async event=>{
  const file=event.target.files[0];if(!file)return;
  try{if(file.size>20_000_000)throw Error('Maximal 20 MB pro Bild.');state.busy=true;controls();status('Bild wird geladen …');
    await loadUploadedImage((await encode(file)).split(',')[1],file.name);
  }catch(error){status(error.message,true);}finally{state.busy=false;controls();event.target.value='';}
};
$('auto-mask').onclick=async()=>{try{clearMask();await job('mask',{side:$('side').value,pupil_fraction:Number($('pupil').value),beard_part:$('beard-part').value,beard_confidence:Number($('beard-confidence').value),beard_mode:$('beard-mode').value,beard_scale:Number($('beard-scale').value),beard_padding:Number($('beard-padding').value)},async outcome=>{state.reviewRequired=outcome.mask.review_required===true;receiveMask(await api(`images/${state.image.image_id}/mask-data`));state.maskMeta=outcome.mask;$('mask-info').textContent=outcome.mask.note;$('request').textContent=JSON.stringify(outcome.mask,null,2);status(outcome.mask.purpose==='create'?'Bearbeitungsfläche erstellt. Prüfen und unten die Inpainting-Bearbeitung starten.':outcome.mask.review_required?'Automatischer Vorschlag bereit. Maske prüfen und ausdrücklich bestätigen.':outcome.message);});}catch(error){status(error.message,true);}};
$('mask-reviewed').onchange=async event=>{const checked=event.target.checked;clearReview();if(!checked){controls();return;}
  $('mask-reviewed').checked=true;
  state.busy=true;controls();try{const result=await api('masks/review',{image_id:state.image.image_id,
    revision:state.revision,mask:maskPayload(),confirmed:true});state.reviewToken=result.review_token;
    $('mask-reviewed').checked=true;status(result.message);
  }catch(error){$('mask-reviewed').checked=false;status(error.message,true);}finally{state.busy=false;controls();}};
$('clear-mask').onclick=clearMask;
$('region').onchange=()=>{clearMask();syncBeardTask();controls();$('mask-info').textContent=$('region').value==='custom'?'Diesen Bereich bitte einzeichnen oder eine Maske importieren.':'Automatische Maske bestimmen und visuell prüfen.';};
for(const id of ['beard-part','beard-confidence','beard-mode','beard-scale','beard-padding'])$(id).onchange=()=>{clearMask();if(id==='beard-part'||id==='beard-mode')syncBeardTask();controls();status('Bartauswahl geändert. Maske bitte erneut bestimmen.');};
$('beard-scale').oninput=()=>$('beard-scale-value').textContent=Math.round(Number($('beard-scale').value)*100)+' %';
for(const id of ['side','pupil'])$(id).onchange=()=>{clearMask();status('Auswahl geändert. Iris-Maske bitte erneut bestimmen.');};
$('pupil').oninput=()=>$('pupil-value').textContent=Math.round(Number($('pupil').value)*100)+' % des Irisradius';
$('show-mask').onchange=draw;
$('mask-preview-gray').onchange=draw;
for(const id of ['amount','brightness','saturation'])$(id).oninput=()=>$(id+'-value').textContent=id==='amount'?Math.round(Number($(id).value)*100)+' %':$(id).value;
$('mask-import').onchange=async event=>{const file=event.target.files[0];if(!file)return;try{state.busy=true;controls();receiveMask(await api('masks/decode',{image_id:state.image.image_id,mask:(await encode(file)).split(',')[1]}));state.maskMeta=null;status('Maske importiert. Bitte prüfen.');}catch(error){status(error.message,true);}finally{state.busy=false;controls();event.target.value='';}};
$('mask-download').onclick=async event=>{event.preventDefault();try{state.busy=true;controls();const blob=await api('masks/png',{image_id:state.image.image_id,mask:maskPayload()},true);const url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='mask.png';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(error){status(error.message,true);}finally{state.busy=false;controls();}};
function point(event){const rect=editor.getBoundingClientRect();return {x:(event.clientX-rect.left)*mask.width/rect.width,y:(event.clientY-rect.top)*mask.height/rect.height};}
function stroke(a,b){
  clearReview();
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
for(const action of ['adopt','reset'])$(action).onclick=async()=>{try{const outcome=await job(action);state.revision=outcome.revision;if(action==='reset')clearResultInspection();await refreshBase();if(action==='reset'){state.run=null;$('result').hidden=$('difference').hidden=true;$('downloads').replaceChildren();$('metrics').textContent='Auf Original zurückgesetzt.';$('request').textContent='Noch kein Auftrag.';}status(outcome.message);controls();}catch(error){status(error.message,true);}};
controls();

const prompts={remove_beard:'A clean-shaven face with natural skin texture. Preserve the same jaw shape, lips, facial features, lighting and photographic style.',add_beard:'A dense full beard covering both cheeks, the chin and jaw, connected to a natural moustache. Visible realistic individual facial hairs, natural beard texture. Preserve the same person, facial features, lips, jaw shape, lighting and photographic style.',add_moustache:'A natural realistic moustache above the upper lip, individual facial hairs. Keep the chin and cheeks clean-shaven. Preserve the lips, nose, facial features, lighting and photographic style.',hairstyle:'Short naturally textured brown hair, realistic individual strands. Preserve the face, forehead shape, lighting and photographic style.',custom:''};
const beardOnlyPrompt='A dense beard covering both cheeks, the chin and jaw, realistic individual facial hairs. Keep the upper lip clean-shaven, no moustache. Preserve the same person, facial features, lips, jaw shape, lighting and photographic style.';
prompts.add_glasses='Realistic visible eyeglasses with two complete frames, a nose bridge and temple arms. Preserve the original eyes, gaze, identity and lighting.';
prompts.remove_glasses='The same face without eyeglasses. Natural eyes and skin, preserve identity and lighting.';
function syncBeardTask(){
  const current=$('inpaint-operation').value;
  if($('region').value!=='beard'||current==='custom')return;
  const next=$('beard-mode').value==='detect'?'remove_beard':$('beard-part').value==='moustache'?'add_moustache':'add_beard';
  const prompt=next==='add_beard'&&$('beard-part').value==='beard-only'?beardOnlyPrompt:prompts[next];
  if(next!==current){$('inpaint-operation').value=next;$('inpaint-prompt').value=prompt;}
  else if(next==='add_beard'&&[prompts.add_beard,beardOnlyPrompt].includes($('inpaint-prompt').value))$('inpaint-prompt').value=prompt;
}
$('inpaint-operation').onchange=()=>{
  const operation=$('inpaint-operation').value;$('inpaint-prompt').value=prompts[operation];
  if(operation!=='custom'){$('region').value=operation.includes('glasses')?'custom':operation==='hairstyle'?'hair':'beard';
    if(operation.includes('beard')||operation==='add_moustache'){$('beard-mode').value=['add_beard','add_moustache'].includes(operation)?'create':'detect';$('beard-part').value=operation==='add_moustache'?'moustache':'all';}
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
  if(data.connected)$('gpu-connection-status').textContent+=data.model.diagnostics_version===1?' Rohbildvergleich ist verfügbar.':' Dieser ältere Dienst liefert noch keine Rohbilder. Für den Vergleich das aktuelle SDXL-Notebook ausführen.';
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

function selectedCase(){return actionCases.find(item=>item.id===$('action-case').value);}
function describeCase(){const item=selectedCase();$('action-case-result').textContent=item?item.text+'\nErwartet: '+JSON.stringify(item.expected,null,2):'Noch kein Testfall ausgewählt.';controls();}
api('actions/cases').then(data=>{actionCases.push(...data.cases);$('action-case').replaceChildren();for(const item of actionCases){const option=document.createElement('option');option.value=item.id;option.textContent=item.id+' · '+item.text;$('action-case').append(option);}describeCase();}).catch(error=>{$('action-case-result').textContent=error.message;});
$('action-case').onchange=describeCase;
$('action-case-text').onclick=()=>{const item=selectedCase();if(!item)return;$('action-text').value=item.text;$('action-case-result').textContent='Testtext übernommen. Noch keine Modellanfrage und keine Bildänderung.\nErwartet: '+JSON.stringify(item.expected,null,2);};
$('action-case-reference').onclick=async()=>{const item=selectedCase();if(!item)return;
  const expected=item.expected, value=Array.isArray(expected)?{schema_version:1,status:expected[0],action:null,reason:expected[1],question:expected[0]==='clarify'?'Welche konkrete Änderung meinst du?':null}:{schema_version:1,status:'edit',action:expected,reason:null,question:null};
  state.actionPrepared=false;state.actionPlan=null;$('action-text').value=item.text;$('action-json').value=JSON.stringify(value,null,2);$('action-raw').textContent='Referenz aus dem Testkatalog. Keine Qwen-Antwort. Rückfragetext ist nur ein Platzhalter.';
  try{await validatedPlan();$('action-case-result').textContent='Referenz geladen und validiert. Kein Modelltest, kein Bild verändert.\n'+JSON.stringify(item.expected,null,2);}catch(error){$('action-status').textContent=error.message;controls();}
};
function compareSelectedCase(value){const item=selectedCase();if(!item||$('action-text').value.trim()!==item.text)return;
  const actual=value.status==='edit'?value.action:[value.status,value.reason], expected=item.expected;
  const keys=[...new Set([...Object.keys(expected),...Object.keys(actual)])];
  const display=value=>value===undefined?'fehlt':JSON.stringify(value);
  const changes=keys.filter(key=>expected[key]!==actual[key]).map(key=>key+': erwartet '+display(expected[key])+'; erhalten '+display(actual[key]));
  $('action-case-result').textContent=changes.length?'Qwen-Abweichung:\n'+changes.join('\n'):'Qwen stimmt für diesen Fall mit der erwarteten Struktur überein. Bildwirkung separat prüfen.';
}
function actionConnection(data){state.actions=data;$('action-connection-status').textContent=data.connected?'Qwen-Auftragsdienst verbunden. Interpretation allein verändert kein Bild.':'Nicht verbunden. JSON-Tests funktionieren ohne LLM.';if(data.url)$('action-url').value=data.url;controls();}
async function configureActions(disconnect=false){state.busy=true;controls();try{
  actionConnection(await api('actions/connection',disconnect?{disconnect:true}:{url:$('action-url').value.trim(),token:$('action-token').value.trim()}));$('action-token').value='';
}catch(error){$('action-connection-status').textContent=error.message;}finally{state.busy=false;controls();}}
$('action-connect').onclick=()=>configureActions();$('action-disconnect').onclick=()=>configureActions(true);
api('actions/connection').then(actionConnection).catch(error=>{$('action-connection-status').textContent=error.message;});
$('action-json').oninput=()=>{state.actionPlan=null;state.actionPrepared=false;$('action-plan').textContent='JSON geändert: erneut prüfen.';controls();};
function renderPlan(plan){state.actionPlan=plan;$('action-plan').textContent=JSON.stringify(plan,null,2);const value=plan.decision;
  $('action-status').textContent=value.status==='clarify'?value.question:value.status==='noop'?'Keine Änderung vorgesehen.':value.status==='help'?
    'Verfügbar: geometrisches Warping in der bestehenden Anwendung; Haar-, Iris- und Bartfarbe; Helligkeit; Vollbart, Schnurrbart, Kinnbart und Dreitagebart ergänzen oder Bart entfernen.':
    plan.tool==='warp'?'Gültiger Warping-Auftrag. Herunterladen und in der bestehenden Warping-Anwendung testen.':'Auftrag gültig. Werkzeugparameter prüfen, dann Maske vorbereiten und bestätigen.';controls();}
async function validatedPlan(){const plan=await api('actions/plan',{decision:$('action-json').value});renderPlan(plan);return plan;}
$('action-validate').onclick=async()=>{try{await validatedPlan();}catch(error){state.actionPlan=null;state.actionPrepared=false;$('action-status').textContent=error.message;controls();}};
async function actionJob(endpoint,payload,complete){if(state.busy)throw Error('Laufenden Auftrag abwarten.');state.busy=true;controls();try{
  const task=await api(endpoint,payload);for(;;){const info=await api('jobs/'+task.id);if(info.status==='error')throw Error(info.error);
    if(info.status==='done'){await complete(info.outcome);return;} $('action-status').textContent=`${info.phase} · ${info.elapsed} s`;await new Promise(resolve=>setTimeout(resolve,400));}
}finally{state.busy=false;controls();}}
$('action-interpret').onclick=async()=>{try{state.actionPrepared=false;await actionJob('actions/interpret',{text:$('action-text').value},async outcome=>{
  $('action-json').value=JSON.stringify(outcome.decision,null,2);$('action-raw').textContent=JSON.stringify(outcome.details,null,2);renderPlan(outcome.plan);compareSelectedCase(outcome.decision);
});}catch(error){state.actionPlan=null;$('action-status').textContent=error.message;controls();}};
$('action-download').onclick=async()=>{try{const plan=await validatedPlan();const value=plan.tool==='warp'?plan.warping_decision:plan.decision;
  const url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));const link=document.createElement('a');link.href=url;link.download=plan.tool==='warp'?'warping_instruction.json':'face_action.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}catch(error){$('action-status').textContent=error.message;}};
$('action-prepare').onclick=async()=>{try{const plan=await validatedPlan();clearMask();
  await actionJob('actions/prepare',{image_id:state.image.image_id,revision:state.revision,decision:$('action-json').value},async outcome=>{
    $('region').value=plan.mask.region;if(plan.mask.side)$('side').value=plan.mask.side;
    if(plan.mask.beard_mode)$('beard-mode').value=plan.mask.beard_mode;if(plan.mask.beard_part)$('beard-part').value=plan.mask.beard_part;
    state.reviewRequired=outcome.mask.review_required===true;receiveMask(await api(`images/${state.image.image_id}/mask-data`));state.maskMeta=outcome.mask;state.actionPrepared=true;
    $('mask-info').textContent=outcome.mask.note;$('request').textContent=JSON.stringify(outcome.mask,null,2);$('action-status').textContent='Maske für diesen Auftrag erstellt. Oben prüfen, bei Bedarf korrigieren und „Maske geprüft“ bestätigen.';$('mask-editor').scrollIntoView({behavior:'smooth',block:'center'});
  });
}catch(error){state.actionPrepared=false;$('action-status').textContent=error.message;controls();}};
$('action-apply').onclick=async()=>{try{await actionJob('actions/apply',{image_id:state.image.image_id,revision:state.revision,
  decision:$('action-json').value,mask:maskPayload(),review_token:state.reviewToken},async outcome=>{await showResult(outcome);$('action-status').textContent=outcome.message;});
}catch(error){$('action-status').textContent=error.message;}};
