"use strict";
const $ = id => document.getElementById(id);
let state = null, catalog = null, difference = false, rendering = "", active = false;
const names = {ears:"Ohren",nose:"Nase",eyes:"Augen",eyebrows:"Augenbrauen",lips:"Lippen",upper_lip:"Oberlippe",lower_lip:"Unterlippe",mouth:"Mund",hair:"Haare",beard:"Bart",iris:"Iris",skin:"Haut"};
const colors = {black:"Schwarz",dark_brown:"Dunkelbraun",brown:"Braun",blond:"Blond",red:"Rot",gray:"Grau",white:"Weiß",blue:"Blau",green:"Grün",hazel:"Haselnuss",current:"Passend zum Bild"};
const styles = {full_beard:"Vollbart",moustache:"Schnurrbart",goatee:"Kinnbart",stubble:"Dreitagebart",beard_only:"Bart ohne Schnurrbart",short:"Kurz",long:"Lang",straight:"Glatt",curly:"Lockig",wavy:"Wellig"};
async function api(url, payload) {
  const response = await fetch(url, payload === undefined ? {cache:"no-store"} : {method:"POST", headers:{"Content-Type":"application/json","X-Workbench":"1"}, body:JSON.stringify(payload)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Die Anfrage konnte nicht abgeschlossen werden.");
  return data;
}
function showError(error) { $("error").hidden=false; $("error").textContent=error.message; $("message").textContent="Bitte prüfe deinen Auftrag."; $("connection-message").textContent=error.message; }
async function action(kind, payload={}) {
  if(kind==="cancel" && (active || state?.busy)) {try{await api("/api/action",{kind,revision:state.revision});}catch(error){showError(error);}return;}
  if (active || state?.busy) return;
  active=true; disable(true);
  try { await api("/api/action", {kind, revision:state?.revision, pending_id:state?.pending_id, ...payload}); await poll(); while(state?.busy) {await new Promise(resolve=>setTimeout(resolve,500));await poll();} }
  catch(error) { showError(error); }
  finally { active=false; if (state) disable(state.busy); }
}
function disable(busy) {
  document.querySelectorAll("button:not(.close),#upload").forEach(button => button.disabled=busy);
  if (!state) return;
  if (busy) {if(state.pending?.tool==="inpaint"){$("cancel").disabled=false;$("discard-variants").disabled=false;}return;}
  $("send").disabled=!state.loaded || !state.text_available || !$("prompt").value.trim();
  $("direct-apply").disabled=!state.loaded;
  $("undo").disabled=!state.loaded || state.cursor===0;
  $("redo").disabled=!state.loaded || state.cursor+1>=state.total;
  $("reset").disabled=!state.loaded || state.cursor===0;
  $("apply").disabled=!state.pending || !$("reviewed").checked;
  $("more-start").disabled=!state.retrieval || state.retrieval.offset+5>=state.retrieval.total;
}
function option(select, value, label) { const item=document.createElement("option"); item.value=value; item.textContent=label; select.append(item); }
function fill(select, entries) { select.replaceChildren(); entries.forEach(([value,label])=>option(select,value,label)); }
function buildRegions() {
  const tool=$("tool").value;
  fill($("region"), tool==="warp" ? Object.entries(catalog.regions) : tool==="color" ? ["hair","beard","iris","skin"].map(key=>[key,names[key]]) : [["beard","Bart"],["hair","Frisur"]]);
  buildOperations();
}
function buildOperations() {
  const tool=$("tool").value, region=$("region").value;
  fill($("operation"), tool==="warp" ? catalog.controls.filter(item=>item.region===region).map(item=>[item.operation,item.label]) : tool==="color" ? [...(region!=="skin" ? [["recolor","Umfärben"]] : []),["brightness","Heller / dunkler"]] : region==="hair" ? [["restyle","Frisur verändern"]] : [["add","Hinzufügen"],["remove","Entfernen"]]);
  buildOptions();
}
function buildOptions() {
  const tool=$("tool").value, region=$("region").value, operation=$("operation").value;
  $("direction-label").hidden=!(tool==="warp" || operation==="brightness");
  $("color-label").hidden=!(operation==="recolor" || tool==="inpaint" && ["add","restyle"].includes(operation));
  $("style-label").hidden=tool!=="inpaint";
  $("side-label").hidden=!["eyes","eyebrows","iris","ears"].includes(region);
  fill($("color"), (tool==="inpaint" ? ["current",...catalog.palettes.beard] : catalog.palettes[region] || []).map(key=>[key,colors[key]]));
  fill($("style"), (region==="hair" ? catalog.hairstyles : operation==="remove" ? ["full_beard","moustache","beard_only"] : catalog.styles).map(key=>[key,styles[key]]));
}
function directDecision() {
  const tool=$("tool").value, region=$("region").value, operation=$("operation").value;
  const action={tool,region,operation,intensity:$("intensity").value,reference:"current",selection:$("side-label").hidden ? "all" : $("side").value};
  if (tool==="warp" || operation==="brightness") action.direction=$("direction").value;
  if (operation==="recolor") action.color=$("color").value;
  if (tool==="inpaint") {action.style=$("style").value; action.color=operation==="remove" ? "current" : $("color").value;}
  return {schema_version:1,status:"edit",action,reason:null,question:null};
}
function render(next) {
  names.face="Gesicht";
  const previous=state; state=next;
  document.querySelector("header .local").textContent=state.execution_location==="colab" ? "● In deiner Colab-Laufzeit" : "● Lokal auf deinem Rechner";
  document.querySelector("footer").textContent=state.execution_location==="colab"
    ? "Gesichter Studio · Bilder werden in deiner Colab-Laufzeit verarbeitet. Vor dem Beenden die Sitzung exportieren."
    : "Gesichter Studio · Geometrie und Farbe bleiben lokal. Für generative Änderungen werden Bild und Maske an deinen verbundenen Colab-Dienst übertragen.";
  $("message").textContent=state.message; $("error").hidden=!state.error; $("error").textContent=state.error || "";
  $("status").classList.toggle("busy",state.busy); $("status-icon").textContent=state.busy ? "◌" : state.error ? "!" : "○";
  $("connection-message").textContent=state.error || state.message;
  ["qwen","sdxl","retrieval"].forEach(backend=>$(backend+"-state").textContent=(backend==="retrieval" ? state.retrieval_connected : state[backend]) ? "Verbunden" : "Nicht verbunden");
  $("connection-indicator").textContent=state.qwen ? "●" : "○";
  $("text-hint").textContent=state.qwen ? "Textmodell verbunden · Strg + Enter zum Senden" : "Lokale deutsche Steuerung · Strg + Enter zum Senden";
  if (previous?.revision!==state.revision || !previous || previous.pending_id!==state.pending_id) {
    if (state.loaded) {
      $("original").src="/images/original.png?r="+state.revision;
      $("current").src="/images/"+(difference ? "difference" : "current")+".png?r="+state.revision;
      $("original").hidden=$("current").hidden=false;
      $("original-empty").hidden=$("current-empty").hidden=true;
    }
    $("reviewed").checked=false;
  }
  $("review-panel").hidden=!state.needs_review || !!state.variants;
  $("variant-count-label").hidden=state.pending?.tool!=="inpaint";
  $("apply").textContent=state.pending?.tool==="inpaint" ? "Varianten erzeugen" : "Änderung anwenden";
  $("review-description").textContent=state.geometry_review
    ? "Prüfe die violetten Ohrkonturen und Punkte. Es sind Schätzungen aus der Segmentierung. Verdeckte Ohren werden nicht ergänzt. Bei falscher Kontur bitte abbrechen; auch die Umgebung des Ohrs kann sich beim Warping bewegen."
    : "Nur die violett markierte Fläche darf verändert werden. Wenn die Auswahl nicht passt, brich den Auftrag ab.";
  if (state.needs_review && !state.busy) $("mask").src="/images/mask.png?r="+state.revision+"&t="+Date.now();
  $("download").classList.toggle("disabled",!state.loaded || state.busy);
  $("download").setAttribute("aria-disabled",String(!state.loaded || state.busy));
  $("revision").textContent=state.cursor ? state.cursor+" Änderung"+(state.cursor===1 ? "" : "en") : "Ausgangsbild";
  const signature=JSON.stringify([state.dialogue,state.transformations]);
  if (signature!==rendering) {
    rendering=signature;
    const conversation=$("conversation"); conversation.replaceChildren();
    if (!state.dialogue.length) { const hint=document.createElement("p");hint.className="muted";hint.textContent="Beschreibe eine Änderung oder nutze die direkte Auswahl darunter.";conversation.append(hint); }
    state.dialogue.forEach(item=>{const bubble=document.createElement("div");bubble.className="bubble "+item.role;const label=document.createElement("small");label.textContent=item.role==="user" ? "Du" : "Gesichter";bubble.append(label,document.createTextNode(item.content));conversation.append(bubble);});
    conversation.scrollTop=conversation.scrollHeight;
    $("steps").replaceChildren(); state.transformations.forEach(item=>{const li=document.createElement("li"),a=item.action;li.textContent=(names[a.region] || a.region)+" · "+({warp:"Form angepasst",color:"Farbe angepasst",inpaint:"Bild ergänzt"}[a.tool] || a.tool);$("steps").append(li);});
    $("steps-empty").hidden=state.transformations.length>0;
  }
  $("diagnostics").textContent=JSON.stringify({pending:state.pending,interpretation:state.details,transformations:state.transformations},null,2);
  renderCandidates(previous);
  disable(state.busy);
}
async function poll() {
  try { render(await api("/api/state")); } catch(error) { showError(error); }
}
async function upload(file) {
  if (!file) return;
  if (file.size>20000000) return showError(new Error("Bitte ein Bild mit maximal 20 MB auswählen."));
  const reader=new FileReader();reader.onload=async()=>{await action("upload",{content:reader.result.split(",")[1]}); if (!state.error) $("filename").textContent=file.name;};reader.onerror=()=>showError(new Error("Die Datei konnte nicht gelesen werden."));reader.readAsDataURL(file);
}
function zoom(src) {$("enlarged-image").src=src;$("enlarge").showModal();}
function card(item,src,label,choose) {
  const figure=document.createElement("figure"),img=document.createElement("img"),button=document.createElement("button");
  img.src=src;img.alt=label;img.tabIndex=0;img.onclick=()=>zoom(src);img.onkeydown=e=>{if(e.key==="Enter")zoom(src);};
  button.className="secondary";button.textContent=label;button.onclick=choose;figure.append(img,button);return figure;
}
function renderCandidates(previous) {
  const result=state.retrieval;
  if(result && result.ticket!==previous?.retrieval?.ticket) {
    $("start-results").replaceChildren();$("search-label").textContent=result.label+" · "+result.total+" Bilder";
    result.results.forEach(item=>$("start-results").append(card(item,"/images/start-"+item.id+".png?t="+result.ticket,"Als Startbild wählen",()=>action("select-start",{id:item.id,ticket:result.ticket}))));
  }
  $("variant-panel").hidden=!state.variants;
  if(state.variants?.id!==previous?.variants?.id) {
    $("variant-results").replaceChildren();
    if(state.variants)state.variants.candidates.forEach((item,i)=>$("variant-results").append(card(item,"/images/variant-"+item.id+".png","Variante "+(i+1)+" übernehmen",()=>action("select-variant",{id:item.id,group:state.variants.id}))));
    $("variant-errors").textContent=state.variants?.errors.length ? state.variants.errors.length+" Varianten konnten nicht erzeugt werden. Der bestätigte Bildstand ist erhalten." : "";
  }
}
$("search-start").onclick=()=>action("search",{text:$("description").value});
$("browse-start").onclick=()=>action("search",{browse:true});
$("more-start").onclick=()=>action("search",{text:state.retrieval.query,offset:state.retrieval.offset+5,browse:state.retrieval.mode==="browse"});
$("discard-variants").onclick=()=>action("cancel");
$("regenerate").onclick=()=>action("apply",{reviewed:true,count:Number($("variant-count").value)});
$("upload").addEventListener("change",event=>upload(event.target.files[0]));
const drop=document.querySelector(".upload");["dragover","dragleave","drop"].forEach(name=>drop.addEventListener(name,event=>{event.preventDefault();drop.classList.toggle("drag",name==="dragover");if(name==="drop") upload(event.dataTransfer.files[0]);}));
$("prompt").addEventListener("input",()=>disable(state?.busy));
$("prompt").addEventListener("keydown",event=>{if(event.key==="Enter"&&(event.ctrlKey||event.metaKey)&&!$("send").disabled){event.preventDefault();$("send").click();}});
$("send").onclick=async()=>{const text=$("prompt").value;await action("text",{text});if(!state.error) $("prompt").value="";disable(state.busy);};
document.querySelectorAll("[data-prompt]").forEach(button=>button.onclick=()=>{$("prompt").value=button.dataset.prompt;$("prompt").focus();disable(state.busy);});
$("tool").onchange=buildRegions;$("region").onchange=buildOperations;$("operation").onchange=buildOptions;
$("direct-apply").onclick=()=>action("prepare",{decision:directDecision()});
$("reviewed").onchange=()=>disable(state.busy);$("apply").onclick=()=>action("apply",{reviewed:$("reviewed").checked,count:Number($("variant-count").value)});$("cancel").onclick=()=>action("cancel");
["undo","redo","reset"].forEach(name=>$(name).onclick=()=>{if(name!=="reset"||confirm("Zum Original zurückkehren? Deine Schritte bleiben über Wiederholen erreichbar."))action("control",{action:name});});
$("difference-toggle").onclick=()=>{difference=!difference;$("difference-toggle").setAttribute("aria-pressed",String(difference));$("difference-toggle").textContent=difference ? "Ergebnis anzeigen" : "Differenz anzeigen";if(state.loaded)$("current").src="/images/"+(difference ? "difference" : "current")+".png?r="+state.revision;};
$("open-connections").onclick=()=>$("connections").showModal();
["qwen","sdxl","retrieval"].forEach(backend=>{$("connect-"+backend).onclick=async()=>{await action("connect",{backend,url:$(backend+"-url").value,token:$(backend+"-token").value});if(!state.error)$(backend+"-token").value="";};$("disconnect-"+backend).onclick=()=>action("disconnect",{backend});});
(async()=>{try{catalog=await api("/api/catalog");buildRegions();await poll();}catch(error){showError(error);}setInterval(()=>{if(!active)poll();},1000);})();
