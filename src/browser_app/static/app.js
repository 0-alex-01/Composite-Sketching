'use strict';
const $ = id => document.getElementById(id);
const state = {mode:location.pathname==='/manual'?'manual':'text', image:null, busy:false,
  connected:false, catalog:[], params:{}, results:{text:null,manual:null}, responses:{text:null,manual:null}, history:[], source:null,
  view:{zoom:1,x:.5,y:.5}, pictures:{}, loadVersion:0, dialogueStatus:null, currentText:null, currentResponse:null, viewingPast:false};
let laboratoryBusy=false;
function laboratorySource(){const query=new URLSearchParams({embedded:'1'});if(state.image){query.set('source_image',state.image.image_id);const current=state.results[state.mode];if(current?.result_id)query.set('source_result',current.result_id);}return '/lab?'+query;}
function showLaboratory(push=true){if(state.busy)return;clearTimeout(autoTimer);if(push)history.pushState({},'','/lab');document.querySelector('.workspace').hidden=true;$('lab-container').hidden=false;for(const mode of ['text','manual'])$('nav-'+mode).classList.remove('active');$('nav-lab').classList.add('active');$('title').textContent='Experimentierwerkstatt';$('subtitle').textContent='Neue Merkmale, Konturen und Bildvarianten unabhängig vom Dialog testen.';document.querySelector('header .local').textContent='Lokale Werkstatt · GPU-Dienst optional';$('lab-copy-source').disabled=!state.image||laboratoryBusy;if(!$('lab-frame').getAttribute('src'))$('lab-frame').src=laboratorySource();}
$('nav-lab').onclick=event=>{event.preventDefault();showLaboratory();};
$('lab-copy-source').onclick=()=>{if(!state.busy&&!laboratoryBusy&&state.image)$('lab-frame').src=laboratorySource();};
window.addEventListener('message',event=>{if(event.origin!==location.origin||event.source!==$('lab-frame').contentWindow)return;if(event.data?.type==='lab-busy'){laboratoryBusy=event.data.busy===true;$('lab-copy-source').disabled=laboratoryBusy||!state.image;}if(event.data?.type==='lab-height'){const height=event.data.height;if(Number.isFinite(height)&&height>=100&&height<=50000)$('lab-frame').style.height=Math.ceil(height)+'px';}});
const json = value => JSON.stringify(value,null,2);
const esc = value => String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = value => typeof value==='number'?Number(value.toFixed(5)).toString():String(value);
let autoTimer;

async function api(path, payload) {
  const response = await fetch('/api/'+path,payload===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-Workbench':'1'},body:JSON.stringify(payload)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error||`HTTP ${response.status}`);
  return data;
}
function message(text, error=false, progress='') {
  $('message').textContent=text; $('progress').textContent=progress;
  document.querySelector('.status-box').classList.toggle('error',error);
  $('status-icon').textContent=error?'!':state.busy?'◌':'○';
}
function buttons() {
  $('text-apply').disabled=state.busy||!state.image||!state.connected||state.viewingPast;
  $('help-capabilities').disabled=state.busy||state.viewingPast;
  $('show-current').hidden=!state.viewingPast;
  $('show-current').disabled=state.busy;
  $('upload').disabled=state.busy; $('recipe-upload').disabled=state.busy||!state.image;
  $('manual-apply').disabled=state.busy||!currentFeature()?.available;
  $('reset').disabled=state.busy||!currentFeature()?.available;
  $('feature').disabled=state.busy; $('side').disabled=state.busy;
  $('connect').disabled=state.busy;
  $('transfer').disabled=state.busy||!state.results[state.mode]?.details?.resolved_parameters;
  $('undo').disabled=state.busy||!state.dialogueStatus?.can_undo;
  $('reset-image').disabled=state.busy||!state.image;
  $('cancel-question').disabled=state.busy||!state.dialogueStatus?.dialogue?.pending?.length;
  document.querySelectorAll('#reply-options button').forEach(el=>el.disabled=state.busy||!state.connected||state.viewingPast);
  document.querySelectorAll('#sliders input,#sliders select').forEach(el=>el.disabled=state.busy);
  document.querySelector('.status-box').classList.toggle('busy',state.busy);
}
async function connectionStatus() {
  const info = await api('status'); setConnection(info);
  if (!info.landmark_model_present) message('Landmarkenmodell fehlt. Bitte zuerst python -m src.landmarks.setup ausführen.',true);
}
function setConnection(info) {
  state.connected=info.connected;
  $('connection-dot').classList.toggle('connected',info.connected);
  $('connection-status').textContent=info.connected?`Verbunden · ${info.model.model}`:'Noch nicht verbunden.';
  $('model-label').textContent=info.connected?`Textmodell: ${info.model.model}`:'Manuelles Warping funktioniert ohne LLM.';
  buttons();
}
$('connect').onclick=async()=>{
  $('connect').disabled=true; $('connection-status').textContent='Verbindung wird geprüft …';
  try {
    const info=await api('connect',{url:$('service-url').value.trim(),token:$('service-token').value.trim()});
    setConnection(info); $('service-token').value=''; $('connection-details').open=false;
    message('Colab ist verbunden. Du kannst jetzt Textwünsche testen.');
  } catch(error) { $('connection-status').textContent=error.message; message(error.message,true); }
  finally { buttons(); }
};

function setMode(mode, push=true) {
  clearTimeout(autoTimer); state.mode=mode;
  document.querySelector('.workspace').hidden=false;$('lab-container').hidden=true;$('nav-lab').classList.remove('active');document.querySelector('header .local').textContent='● Bilder bleiben lokal';
  if(push) history.pushState({},'',mode==='manual'?'/manual':'/text');
  $('nav-text').classList.toggle('active',mode==='text'); $('nav-manual').classList.toggle('active',mode==='manual');
  $('text-panel').hidden=mode!=='text'; $('manual-panel').hidden=mode!=='manual';
  $('connection-card').hidden=mode!=='text';
  $('reference-note').textContent=mode==='text'?'Textwünsche verändern das aktuelle Ergebnis schrittweise. Links und rechts meinen die Bildansicht.':'Manuelle Regler beziehen sich auf das ausgewählte Referenzbild. Der Textdialog bleibt dabei unverändert.';
  $('diagnostics').href=state.image?`/api/images/${state.image.image_id}/${mode==='manual'?'manual-':''}diagnostics.zip`:'';
  $('title').textContent=mode==='text'?'Gesichter per Text bearbeiten':'Warping mit manuellen Reglern';
  $('subtitle').textContent=mode==='text'?'Beschreibe eine Änderung und verfolge den Weg vom Wunsch bis zum Bild.':'Untersuche die Wirkung einzelner Regler am unveränderten Original.';
  renderOutcome(); buttons();
}
for(const mode of ['text','manual']) $('nav-'+mode).onclick=event=>{event.preventDefault();setMode(mode);};
window.onpopstate=()=>location.pathname==='/lab'?showLaboratory(false):setMode(location.pathname==='/manual'?'manual':'text',false);

function readFile(file) {
  return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=()=>reject(new Error('Datei konnte nicht gelesen werden.'));reader.readAsDataURL(file);});
}
$('upload').onchange=async event=>{
  const file=event.target.files[0]; if(!file)return;
  if(file.size>20_000_000){message('Bitte ein Bild bis 20 MB wählen.',true);return;}
  try {
    state.busy=true; buttons(); message('Bild wird lokal geladen …');
    state.image=await api('images',{filename:file.name,content:(await readFile(file)).split(',')[1]});
    state.results={text:null,manual:null};state.responses={text:null,manual:null};state.params={};state.source=null;state.history=[];state.dialogueStatus=null;state.currentText=null;state.currentResponse=null;state.viewingPast=false;renderDialogue();
    $('history').innerHTML='<p class="muted">Deine Tests erscheinen hier.</p>';
    $('manual-source').textContent='';state.catalog=[];
    $('image-info').textContent=`${file.name} · ${state.image.size.join(' × ')} px`;
    $('diagnostics').hidden=false;$('diagnostics').href=`/api/images/${state.image.image_id}/diagnostics.zip`;
    resetView();renderOutcome();
    state.busy=false;await runJob('prepare',{});
    await refreshCatalog();message('Bild geladen. Du kannst jetzt Änderungen vergleichen.');
  } catch(error){message(error.message,true);}
  finally{state.busy=false;buttons();event.target.value='';}
};
const phaseLabels={llm:'Textverständnis / LLM',validate:'JSON prüfen',landmarks_start:'Gesichtserkennung vorbereiten',landmarks_detect:'Gesichtsmerkmale erkennen',landmarks_map:'Reglergeometrie vorbereiten',warp:'Bild bearbeiten und speichern',save:'Protokoll speichern',done:'Abgeschlossen',error:'Fehler'};
async function runJob(kind,payload) {
  if(!state.image)throw new Error('Zuerst ein Bild auswählen.');
  if(state.busy)throw new Error('Bitte die laufende Bearbeitung abwarten.');
  const imageId=state.image.image_id;
  state.busy=true;buttons();message('Bearbeitung startet …');
  try {
    const job=await api('jobs',{...payload,image_id:imageId,kind});
    for(;;){
      const current=await api('jobs/'+job.id);
      if(current.status==='error'){
        if(state.image?.image_id===imageId&&kind==='text'){
          if(current.dialogue_status){state.dialogueStatus=current.dialogue_status;renderDialogue();}
          state.responses.text={status:'error',message:current.error,interpretation:current.interpretation||
            {source:'llm',decision:null,details:{error:current.error}}};
          state.currentResponse=state.responses.text;renderOutcome();
        }
        $('full-json').textContent=json(current);throw new Error(current.error);
      }
      if(current.status==='done'){
        if(state.image?.image_id!==imageId)return null;
        const outcome=current.outcome;
        const mode=['manual','manual_reference'].includes(kind)?'manual':'text';
        if(kind!=='prepare')state.responses[mode]=outcome;
        if(outcome.dialogue){state.dialogueStatus=outcome;renderDialogue();}
        if(outcome.status==='control')state.results.text=outcome.action==='cancel'?state.currentText:(outcome.restored||null);
        if(outcome.status==='edited'){
          state.results[mode]=outcome;
          state.history.unshift({mode,outcome});state.history=state.history.slice(0,12);renderHistory();
        }
        if(mode==='text'&&kind!=='prepare'){
          state.currentText=state.results.text;state.currentResponse=outcome;state.viewingPast=false;
        }
        renderOutcome();
        message(outcome.message,false,outcome.timings?`Gesamt: ${outcome.timings.total_seconds}s · LLM: ${outcome.timings.llm_seconds??'–'}s · Warping: ${outcome.timings.warp_seconds??'–'}s`:'');
        return outcome;
      }
      message('Deine Änderung wird verarbeitet …',false,`${phaseLabels[current.progress.phase]||'Vorbereitung'} · ${current.elapsed}s`);
      await new Promise(resolve=>setTimeout(resolve,400));
    }
  } finally {state.busy=false;buttons();}
}
$('text-apply').onclick=async()=>{
  const text=$('prompt').value.trim();if(!text){message('Bitte einen Änderungswunsch eingeben.',true);return;}
  try{await runJob('text',{text});$('prompt').value='';$('prompt').focus();await refreshCatalog();}catch(error){message(error.message,true);}
};
$('help-capabilities').onclick=async()=>{
  try{
    if(state.image){await runJob('text',{text:'/help'});return;}
    state.busy=true;buttons();
    const help=await api('help');
    const turns=state.dialogueStatus?.dialogue?.messages||[];
    turns.push({role:'user',text:'Was kann ich ändern?'},{role:'assistant',text:help.message});
    state.dialogueStatus={revision:0,can_undo:false,dialogue:{pending:[],last_edit:null,messages:turns.slice(-100)}};
    renderDialogue();message('Bearbeitungsmöglichkeiten angezeigt. Du kannst jetzt ein Bild auswählen.');
  }catch(error){message(error.message,true);}
  finally{state.busy=false;buttons();}
};
for(const [id,kind] of [['undo','undo'],['reset-image','reset'],['cancel-question','cancel']])$(id).onclick=async()=>{
  try{await runJob(kind,{});}catch(error){message(error.message,true);}
};
function renderDialogue(){
  const dialogue=state.dialogueStatus?.dialogue, turns=dialogue?.messages||[];
  $('conversation').innerHTML=turns.length?turns.map(turn=>`<div class="dialogue-turn ${turn.role==='user'?'user':'assistant'}"><small>${turn.role==='user'?'Du':'Assistent'}</small><p>${esc(turn.text)}</p></div>`).join(''):'<p class="muted">Starte mit einer Änderung. Danach kannst du „noch etwas mehr“ schreiben oder eine Rückfrage beantworten.</p>';
  $('conversation').scrollTop=$('conversation').scrollHeight;
  $('revision').textContent=state.dialogueStatus?`Bildstand ${state.dialogueStatus.revision}`:'Noch keine Änderung';
  $('reply-options').innerHTML='';
  const question=dialogue?.pending?.at(-1)?.question;
  const options=question==='side'?['Bildlinks','Bildrechts']:question==='axis'?['Horizontal','Vertikal']:[];
  for(const option of options){const button=document.createElement('button');button.className='secondary';button.textContent=option;button.onclick=()=>{$('prompt').value=option;$('text-apply').click();};$('reply-options').append(button);}
}
$('show-current').onclick=()=>{state.results.text=state.currentText;state.responses.text=state.currentResponse;state.viewingPast=false;renderOutcome();message('Aktueller Bildstand wieder angezeigt.');};
$('prompt').onkeydown=event=>{if(event.ctrlKey&&event.key==='Enter'&&!$('text-apply').disabled)$('text-apply').click();};

async function refreshCatalog() {
  if(!state.image)return;
  const previous=$('feature').value;
  const data=await api(`images/${state.image.image_id}/catalog`);state.catalog=data.features;
  $('feature').innerHTML=state.catalog.map(f=>`<option value="${esc(f.name)}">${esc(f.title)}${f.available?'':' · Annotation nötig'}</option>`).join('');
  if(state.catalog.some(f=>f.name===previous))$('feature').value=previous;
  renderSides();buttons();
}
function currentFeature(){return state.catalog.find(f=>f.name===$('feature').value);}
function neutralParams(feature) {
  return Object.fromEntries(Object.entries(feature.sides).map(([side,controls])=>[side,Object.fromEntries(controls.map(c=>[c.name,c.neutral]))]));
}
function renderSides() {
  const feature=currentFeature();const previous=$('side').value;
  $('side').innerHTML='<option value="all">Alle verfügbaren Seiten</option>'+Object.keys(feature?.sides||{}).map(side=>`<option value="${esc(side)}">${side==='image-left'?'Bildlinks':side==='image-right'?'Bildrechts':esc(feature.title)}</option>`).join('');
  if([...$('side').options].some(o=>o.value===previous))$('side').value=previous;
  if(feature?.available&&!state.params[feature.name])state.params[feature.name]=neutralParams(feature);
  renderSliders();
}
function selectedSides(){const f=currentFeature();return Object.keys(f?.sides||{}).filter(s=>$('side').value==='all'||$('side').value===s);}
function renderSliders() {
  const feature=currentFeature();
  if(!feature?.available){$('sliders').innerHTML='<p class="muted">Keine gültige Annotation verfügbar. Für diesen Bereich eine passende edit.json importieren oder ein anderes Bild versuchen.</p>';buttons();return;}
  const sides=selectedSides(), controls=feature.sides[sides[0]];
  $('sliders').innerHTML='';
  for(const control of controls){
    const bounds=sides.map(side=>feature.sides[side].find(c=>c.name===control.name));
    const low=Math.max(...bounds.map(c=>c.low)),high=Math.min(...bounds.map(c=>c.high));
    const values=sides.map(side=>state.params[feature.name][side][control.name]??control.neutral);
    const mixed=values.some(v=>v!==values[0]);
    const step=control.unit==='px'?.01:control.name==='tilt_deg'?.1:.001;
    const row=document.createElement('div');row.className='slider-row';
    row.innerHTML=`<label><span>${esc(control.label)}${mixed?' (verschieden)':''}</span><input type="number" aria-label="${esc(control.label)} als Zahl" min="${low}" max="${high}" step="${step}" value="${values[0]}"></label><input aria-label="${esc(control.label)}" type="range" min="${low}" max="${high}" step="${step}" value="${values[0]}"><div class="range-label"><span>${fmt(low)}</span><span>Neutral ${fmt(control.neutral)} · ${esc(control.unit)}</span><span>${fmt(high)}</span></div>`;
    const number=row.querySelector('[type=number]'),slider=row.querySelector('[type=range]');
    function update(source){
      const value=Number(source.value);if(!Number.isFinite(value)||value<low||value>high)return false;
      number.value=slider.value=value;
      for(const side of sides)state.params[feature.name][side][control.name]=value;
      return true;
    }
    slider.oninput=()=>update(slider);number.oninput=()=>update(number);
    slider.onchange=()=>{if(update(slider))autoApply();};number.onchange=()=>{if(update(number))autoApply();};
    $('sliders').append(row);
  }
  if(feature.name==='eyes'){
    const row=document.createElement('div');row.innerHTML='<label>Iris-Verhalten<select aria-label="Iris-Verhalten"><option value="follow">Mitführen</option><option value="fixed">Fixieren</option><option value="free">Frei</option></select></label>';
    const select=row.querySelector('select');select.value=state.params[feature.name][sides[0]].iris_mode||'follow';
    select.onchange=()=>{for(const side of sides)state.params[feature.name][side].iris_mode=select.value;autoApply();};$('sliders').append(row);
  }
  buttons();
}
$('feature').onchange=()=>{clearTimeout(autoTimer);renderSides();};$('side').onchange=()=>{clearTimeout(autoTimer);renderSliders();};
function autoApply(){clearTimeout(autoTimer);if($('auto-apply').checked)autoTimer=setTimeout(()=>applyManual(),250);}
async function applyManual(){
  clearTimeout(autoTimer);if(state.busy)return;
  const feature=currentFeature();if(!feature?.available)return;
  const parameters=Object.fromEntries(selectedSides().map(side=>[side,{...state.params[feature.name][side]}]));
  try{await runJob('manual',{feature:feature.name,parameters,source_result:state.source});}catch(error){message(error.message,true);}
}
$('manual-apply').onclick=applyManual;
$('reset').onclick=()=>{const feature=currentFeature();state.params[feature.name]=neutralParams(feature);state.source=null;$('manual-source').textContent='';renderSliders();autoApply();};
$('recipe-upload').onchange=async event=>{
  const file=event.target.files[0];if(!file||!state.image)return;
  try{
    if(file.size>2_000_000)throw new Error('Annotation ist zu groß.');
    const response=await api('annotations',{image_id:state.image.image_id,recipe:JSON.parse(await file.text())});
    state.params[response.feature]=null;await refreshCatalog();$('feature').value=response.feature;renderSides();message(response.message);
  }catch(error){message(error.message,true);}finally{event.target.value='';}
};
$('transfer').onclick=async()=>{
  const outcome=state.results[state.mode];if(!outcome?.details?.resolved_parameters)return;
  try{await runJob('manual_reference',{source_result:outcome.result_id});}catch(error){message(error.message,true);return;}
  state.params={};await refreshCatalog();
  const feature=outcome.decision?.instruction?.region||outcome.details.instruction.feature;
  const definition=state.catalog.find(f=>f.name===feature);
  state.params[feature]={...neutralParams(definition),...structuredClone(outcome.details.resolved_parameters)};state.source=outcome.result_id;
  $('feature').value=feature;renderSides();
  const names=Object.keys(outcome.details.resolved_parameters);$('side').value=names.length===1?names[0]:'all';renderSliders();
  state.results.manual=outcome;state.responses.manual=outcome;setMode('manual');
  $('manual-source').textContent='Eingabebild und Werte dieses Schritts übernommen. Manuelle Tests verändern den Textdialog nicht.';
  message('Reglerwerte übernommen. Du kannst ihre Wirkung jetzt einzeln untersuchen.');
};

function renderHistory(){
  $('history').innerHTML='';state.history.forEach(({mode,outcome})=>{
    const button=document.createElement('button');button.textContent=`${mode==='text'?'Text':'Manuell'} · ${outcome.text||outcome.message}`;
    button.onclick=()=>{state.results[mode]=outcome;state.responses[mode]=outcome;if(mode==='text')state.viewingPast=outcome.result_id!==state.currentText?.result_id;setMode(mode);message(state.viewingPast&&mode==='text'?'Du betrachtest einen früheren Schritt. Zum Weiterbearbeiten den aktuellen Bildstand anzeigen.':outcome.message);};$('history').append(button);
  });
}
function renderOutcome(){
  const outcome=state.results[state.mode];const details=outcome?.details;
  const difference=state.mode==='manual'?(details?.step_difference||details?.difference):details?.difference;
  const latest=state.responses[state.mode]||outcome;
  $('original-reference').textContent=state.mode==='text'?'Upload-Original':state.source?'Eingabe des untersuchten Schritts':'Manuelles Referenzbild';
  loadPictures(outcome);
  $('result-label').textContent=outcome?(state.mode==='text'?'Textbearbeitung':'Manuelles Warping'):'Noch kein Ergebnis';
  $('focus').disabled=!difference?.bbox;
  $('difference-info').textContent=details?`${fmt(difference.percent)} % der Pixel verändert · ${difference.changed_pixels.toLocaleString('de-DE')} Pixel · ${state.mode==='text'?'zum Upload-Original':'zum Eingabebild dieses Schritts'}`:'Gemeinsamer Zoom · zum Verschieben im Bild ziehen';
  $('full-json').textContent=latest?json(latest):'Noch keine Bearbeitung.';
  $('llm-json').textContent=latest?.interpretation?json(latest.interpretation):details?.llm?json({raw:details.llm.raw,decision:details.llm.decision}):state.mode==='manual'?'Manuelle Bearbeitung ohne LLM.':'Noch keine Textanfrage.';
  const source=latest?.interpretation?.source||details?.llm?.resolution_source;
  $('interpretation-origin').textContent=source==='capability_help'?'Hilfe aus den verfügbaren Reglern · keine Bildänderung, kein LLM-Aufruf.':source==='dialogue_repeat'?'Fortsetzung der letzten erfolgreichen Änderung · kein erneuter LLM-Aufruf.':source==='llm'?'Vom LLM erzeugt; Entscheidung und Rohantwort stehen unten.':'';
  $('geometry-json').textContent=details?json(details.metrics):'Noch keine Geometriedaten.';
  $('geometry').innerHTML=details?`<p class="muted">Bewegungsfaktor: ${fmt(details.metrics.motion_scale)} · Außerhalb der Maske unverändert: ${details.metrics.outside_edit_mask_identical?'ja':'nein'}. Effektive Geometrie wird unten vollständig ausgegeben. Begrenzungen verändern Zielpunkte; daraus folgt kein einzelner neuer Reglerwert.</p>`:'';
  $('bridge').innerHTML=details?bridgeTable(outcome):'<p class="muted">Die angeforderten Werte und ihre Neutralstellungen erscheinen hier.</p>';
  const downloads=$('download-links');downloads.innerHTML='';
  if(outcome){for(const [file,label] of [['result.png','Ergebnis PNG'],['comparison.png','Vergleich'],[state.mode==='manual'?'step_difference.png':'difference.png','Differenz'],['bundle.zip','Alles als ZIP']]){
    const link=document.createElement('a');link.href=`/api/results/${outcome.result_id}/${file}`;link.download=file;link.textContent=label;downloads.append(link);
  }}else downloads.innerHTML='<span class="muted">Nach der ersten Bearbeitung verfügbar.</span>';
  buttons();
}
function bridgeTable(outcome){
  const details=outcome.details, feature=outcome.decision?.instruction?.region||details.instruction.feature;
  const definition=state.catalog.find(f=>f.name===feature);
  let rows='';
  for(const [side,params] of Object.entries(details.resolved_parameters||{})){
    for(const [key,value] of Object.entries(params)){
      const control=definition?.sides[side]?.find(c=>c.name===key);
      const neutral=control?.neutral??(key==='iris_mode'?'follow':null),changed=neutral!==null&&value!==neutral;
      rows+=`<tr class="${changed?'changed':''}"><td>${esc(side)}</td><td>${esc(control?.label||key)}<br><small>${esc(key)}</small></td><td>${esc(neutral===null?'–':fmt(neutral))}</td><td class="${changed?'changed':''}">${esc(fmt(value))}</td><td>${changed?'geändert':'neutral'}</td></tr>`;
    }
  }
  const intent=outcome.decision?.instruction;
  const mapping=details.mapping;
  return (intent?`<p class="muted">${esc(intent.region)} · ${esc(intent.operation)} · ${esc(intent.direction)} · ${esc(intent.intensity)}</p>`:'<p class="muted">Explizite manuelle Parameter, ohne Sprachinterpretation.</p>')+
    (mapping?`<p class="muted">Leicht ${fmt(mapping.levels.small)} · Mittel ${fmt(mapping.levels.medium)} · Stark ${fmt(mapping.levels.strong)}<br>Gewählt: ${fmt(mapping.selected)} · ${esc(mapping.conversion)}. Die endgültigen Reglerwerte stehen unten.</p>`:'')+
    `<div class="table-scroll"><table><thead><tr><th>Region</th><th>Regler</th><th>Neutral</th><th>Angefordert</th><th>Status</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

async function loadPictures(outcome){
  const version=++state.loadVersion;
  const reference=state.mode==='manual'?(outcome?`/api/results/${outcome.result_id}/original.png`:`/api/images/${state.image?.image_id}/manual.png`):`/api/images/${state.image?.image_id}/original.png`;
  const paths={original:state.image?reference:null,result:outcome?`/api/results/${outcome.result_id}/result.png`:null,difference:outcome?`/api/results/${outcome.result_id}/${state.mode==='manual'?'step_difference':'difference'}.png`:null};
  await Promise.all(Object.entries(paths).map(async([key,path])=>{
    if(!path){state.pictures[key]=null;return;}
    try{const image=new Image();image.src=path;await image.decode();if(version===state.loadVersion)state.pictures[key]=image;}
    catch(error){if(version===state.loadVersion){state.pictures[key]=null;message(`Bildanzeige konnte ${key} nicht laden. Die Dateien sind über die Download-Buttons erreichbar.`,true);}}
  }));
  if(version===state.loadVersion)drawAll();
}
function drawAll(){
  for(const key of ['original','result','difference']){
    const canvas=$(key), image=state.pictures[key], rect=canvas.getBoundingClientRect(),dpr=window.devicePixelRatio||1;
    canvas.width=Math.round(rect.width*dpr);canvas.height=Math.round(rect.height*dpr);
    canvas.parentElement.classList.toggle('has-image',!!image);
    if(!image)continue;
    const ctx=canvas.getContext('2d'),v=state.view,scale=Math.min(canvas.width/image.width,canvas.height/image.height)*v.zoom;
    ctx.filter=key==='difference'?`brightness(${Number($('gain').value)/4})`:'none';
    ctx.drawImage(image,canvas.width/2-v.x*image.width*scale,canvas.height/2-v.y*image.height*scale,image.width*scale,image.height*scale);
  }
}
function resetView(){state.view={zoom:1,x:.5,y:.5};$('zoom').value=1;drawAll();}
$('zoom').oninput=()=>{state.view.zoom=Number($('zoom').value);drawAll();};$('fit').onclick=resetView;
$('gain').oninput=()=>{$('gain-value').textContent=$('gain').value;drawAll();};
$('focus').onclick=()=>{
  const details=state.results[state.mode]?.details;
  const bbox=(state.mode==='manual'?details?.step_difference:details?.difference)?.bbox;if(!bbox||!state.image)return;
  const [w,h]=state.image.size;state.view.x=(bbox[0]+bbox[2])/(2*w);state.view.y=(bbox[1]+bbox[3])/(2*h);
  state.view.zoom=Math.min(8,Math.max(1,Math.min(w/(bbox[2]-bbox[0]+30),h/(bbox[3]-bbox[1]+30))*.8));
  $('zoom').value=state.view.zoom;drawAll();
};
for(const key of ['original','result','difference']){
  const canvas=$(key);let drag=null;
  canvas.onpointerdown=event=>{if(!state.pictures[key])return;canvas.setPointerCapture(event.pointerId);drag={x:event.clientX,y:event.clientY,v:{...state.view}};};
  canvas.onpointermove=event=>{if(!drag)return;const image=state.pictures[key],rect=canvas.getBoundingClientRect(),scale=Math.min(rect.width/image.width,rect.height/image.height)*state.view.zoom;
    state.view.x=Math.min(1,Math.max(0,drag.v.x-(event.clientX-drag.x)/(image.width*scale)));state.view.y=Math.min(1,Math.max(0,drag.v.y-(event.clientY-drag.y)/(image.height*scale)));drawAll();};
  canvas.onpointerup=canvas.onpointercancel=()=>drag=null;
}
new ResizeObserver(drawAll).observe(document.querySelector('.image-grid'));
setMode(state.mode,false);connectionStatus().catch(error=>message(error.message,true));
