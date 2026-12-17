"use strict";
const $ = id => document.getElementById(id);
const state = {assets: [], jobs: [], selected: null, gates: [], draw: null, point: null,
               seen: new Set(), after: -1, view: 0, uploadCount: 0, submission: null};
const colors = ["#f8bd70", "#9bd6ef", "#8ae0b3", "#f7a7ad"];
const directionName = d => d === "negative_to_positive" ? "Negative → positive" : "Positive → negative";
const categoryName = c => ({0:"Person",1:"Bicycle",2:"Car",3:"Motorcycle",5:"Bus",7:"Truck",
                           80:"Enclosed vehicle",[-1]:"Motion"})[c] || "Object";

function element(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (response.ok) return response.json();
  const data = await response.json().catch(() => ({}));
  const detail = Array.isArray(data.detail) ? data.detail.map(item => item.msg).join(". ") : data.detail;
  throw new Error(detail || `Request failed (${response.status})`);
}

function post(path, data) {
  return api(path, {method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(data)});
}

function notify(message, error = false) {
  $("notice").textContent = message;
  $("notice").className = error ? "notice error" : "notice";
  $("notice").hidden = !message;
}

function action(id, event, callback) {
  $(id).addEventListener(event, async value => {
    value.preventDefault();
    try {
      await callback(value);
    } catch (error) {
      notify(error.message, true);
    }
  });
}

function asset() {
  return state.assets.find(item => item.id === $("source").value);
}

function appendOptions(select, rows, selected, placeholder) {
  select.replaceChildren(new Option(placeholder, ""));
  for (const item of rows) select.add(new Option(item.name, item.id));
  if (rows.some(row => row.id === selected)) select.value = selected;
}

async function loadAssets(newAsset = null) {
  const rows = await api("/api/v1/assets?limit=200");
  state.assets = rows;
  appendOptions($("source"), rows.filter(row => row.kind === "video"),
                newAsset?.kind === "video" ? newAsset.id : $("source").value, "Select a recording");
  appendOptions($("cache"), rows.filter(row => row.kind === "cache"),
                newAsset?.kind === "cache" ? newAsset.id : $("cache").value, "Use configured model");
}

function sourceChanged(config = null) {
  const item = asset();
  $("empty-source").hidden = Boolean(item);
  $("preview").hidden = !item;
  $("add-gate").disabled = !item;
  state.draw = null;
  state.point = null;
  state.gates = [];
  state.expectedFrames = null;
  if (item) {
    const {width, height, fps} = item.metadata;
    $("poster").src = `/api/v1/assets/${item.id}/poster`;
    $("source-meta").textContent = `${width} × ${height}${fps ? ` · ${fps.toFixed(2)} fps` : ""}`;
    $("camera").value = config?.camera || item.name.replace(/\.[^.]+$/, "").slice(0, 100);
    $("fps").value = config?.fps || fps || 20;
    state.expectedFrames = config?.expected_frames || item.metadata.frames || null;
    state.gates = config?.gates?.map(g => ({deadband:2, entry:null, ...g})) || [];
  } else {
    $("source-meta").textContent = "";
  }
  renderGates();
}

function drawGates() {
  const source = asset();
  if (!source) return;
  const canvas = $("gate-canvas");
  const {width, height} = source.metadata;
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const scale = Math.max(1, width/600);
  state.gates.forEach((gate, index) => {
    ctx.strokeStyle = ctx.fillStyle = colors[index%colors.length];
    ctx.lineWidth = 2.5*scale;
    ctx.beginPath(); ctx.moveTo(...gate.start); ctx.lineTo(...gate.end); ctx.stroke();
    for (const [x,y] of [gate.start,gate.end]) {
      ctx.beginPath(); ctx.arc(x,y,4*scale,0,Math.PI*2); ctx.fill();
    }
    ctx.font = `bold ${13*scale}px system-ui`;
    ctx.fillText(gate.name, Math.min(gate.start[0]+8, width-70), Math.max(gate.start[1]-9,16));
  });
  if (state.point) {
    ctx.fillStyle = colors[state.draw%colors.length];
    ctx.beginPath(); ctx.arc(...state.point, 5*scale, 0, Math.PI*2); ctx.fill();
  }
  $("drawing-hint").textContent = state.draw !== null
    ? state.point ? "Click the gate end." : "Click the gate start."
    : "Use the preview or pixel coordinates to place each gate.";
}

function renderGates() {
  $("gate-list").replaceChildren();
  state.gates.forEach((gate, index) => {
    const row = element("div", "", "gate-row");
    const head = element("div", "", "gate-head");
    const name = element("input");
    name.value = gate.name; name.maxLength = 100;
    name.setAttribute("aria-label", `Gate ${index+1} name`);
    name.oninput = () => { gate.name = name.value; drawGates(); };
    const remove = element("button", "Remove", "quiet");
    remove.type = "button";
    remove.onclick = () => { state.gates.splice(index,1); state.draw=null; state.point=null; renderGates(); };
    head.append(name, remove);
    const geometry = element("div", "", "gate-geometry");
    for (const [caption, point, axis] of [["Start x","start",0],["Start y","start",1],
                                           ["End x","end",0],["End y","end",1],["Deadband",null,0]]) {
      const label = element("label", caption);
      const input = element("input");
      input.type = "number"; input.min = "0"; input.step = "any";
      input.value = point ? gate[point][axis] : gate.deadband;
      input.oninput = () => {
        if (input.value === "") return;
        if (point) gate[point][axis] = input.valueAsNumber;
        else gate.deadband = input.valueAsNumber;
        drawGates();
      };
      label.append(input); geometry.append(label);
    }
    const entry = element("label", "Occupancy entry direction");
    const picker = element("select");
    picker.add(new Option("Unassigned", ""));
    for (const direction of ["negative_to_positive","positive_to_negative"])
      picker.add(new Option(directionName(direction),direction));
    picker.value = gate.entry || "";
    picker.onchange = () => { gate.entry = picker.value || null; };
    entry.append(picker);
    row.append(head, geometry, entry); $("gate-list").append(row);
  });
  drawGates();
}

function addGate() {
  const source = asset();
  if (!source || state.gates.length >= 32) return;
  const {width,height} = source.metadata;
  const index = state.gates.length;
  state.gates.push({name:`Gate ${index+1}`, start:[Math.floor(width/2),Math.floor(height*.18)],
                   end:[Math.floor(width/2),Math.floor(height*.82)], deadband:2, entry:null});
  state.draw = index; state.point = null; renderGates();
}

function installGate(event) {
  if (!asset()) return;
  if (!state.gates.length) addGate();
  if (state.draw === null) state.draw = state.gates.length-1;
  const rect = event.currentTarget.getBoundingClientRect();
  const {width,height} = asset().metadata;
  const point = [Math.min(width-1,Math.max(0,Math.round((event.clientX-rect.left)*width/rect.width))),
                 Math.min(height-1,Math.max(0,Math.round((event.clientY-rect.top)*height/rect.height)))];
  if (!state.point) {
    state.point = point; drawGates();
  } else {
    const gate = state.gates[state.draw]; gate.start = state.point; gate.end = point;
    state.draw=null; state.point=null; renderGates();
  }
}

function activeEditor() {
  state.view++;
  state.selected=null;
  history.replaceState(null,"",location.pathname);
  $("detail").hidden=true; $("editor").hidden=false;
  $("playback").pause(); notify("");
  renderRuns();
}

function makeRunButton(job) {
  const button = element("button", "", "run-row"+(state.selected===job.id?" active":""));
  button.type = "button";
  button.append(element("span",job.config.camera),element("span","",`dot ${job.status}`));
  button.title = `${job.config.camera} · ${job.status}`;
  button.onclick = () => showJob(job.id).catch(error => notify(error.message,true));
  return button;
}

function renderRuns() {
  $("run-total").textContent = state.jobs.length;
  $("run-list").replaceChildren(...state.jobs.map(makeRunButton));
  if (!state.jobs.length) $("run-list").append(element("p","Runs will appear here.","empty-list"));
  $("older-runs").hidden = !state.hasOlder;
}

async function loadRuns(older = false) {
  const before = state.jobs.map(row=>`${row.id}:${row.status}`).join(",");
  const more = state.hasOlder;
  const cursor = older ? state.jobs.at(-1)?.id : null;
  const rows = await api(`/api/v1/jobs?limit=25${cursor ? `&before=${cursor}` : ""}`);
  if (older) {
    state.jobs = [...state.jobs,...rows];
    state.hasOlder = rows.length === 25;
  } else {
    const known = new Set(rows.map(row=>row.id));
    const tail = state.jobs.slice(25).filter(row=>!known.has(row.id));
    state.jobs = [...rows,...tail];
    if (!tail.length) state.hasOlder = rows.length === 25;
  }
  if(more!==state.hasOlder || before!==state.jobs.map(row=>`${row.id}:${row.status}`).join(","))renderRuns();
}

function showMetric(label, value) {
  const metric = element("div","","metric");
  metric.append(element("span",label),element("strong",String(value)));
  $("metrics").append(metric);
}

function showDownloads(job) {
  const links = [["events.jsonl","JSONL"],["events.csv","CSV"],["manifest.json","Manifest"],
                 ["profile.jsonl","Profile"],["annotated.mp4","Video"]];
  const review=element("a","Reviews");
  review.href=`/api/v1/jobs/${job.id}/reviews.jsonl`;
  review.download="reviews.jsonl";
  $("downloads").replaceChildren(...links.map(([path,label])=>{
    const link = element("a",label);
    link.href=`/api/v1/jobs/${job.id}/artifacts/${path}`; link.download=path;
    return link;
  }), review);
}

function renderJob(job) {
  $("job-title").textContent = job.config.camera;
  $("job-method").textContent = {motion:"BACKGROUND MOTION",sort:"YOLOX + SORT",bytetrack:"YOLOX + BYTETRACK"}[job.config.method];
  $("job-status").textContent = job.cancel && job.status === "running" ? "Canceling" : job.status;
  $("job-status").className = `status ${job.status}`;
  $("metrics").replaceChildren();
  showMetric("Frames",job.summary?.frames ?? job.progress?.frames ?? "—");
  showMetric("Crossings",job.summary?.events_count ?? job.progress?.events ?? "—");
  showMetric("Occupancy",job.summary?.occupancy ?? "Unknown");
  showMetric("Analysis fps",job.summary?.core_fps?.toFixed(1) ?? "—");
  $("job-progress").hidden = job.status === "succeeded";
  $("results").hidden = job.status !== "succeeded";
  if (job.status !== "succeeded") {
    const titles={queued:"Waiting for worker",running:"Analyzing recording",failed:"Run failed",canceled:"Run canceled"};
    $("progress-title").textContent = titles[job.status];
    $("progress-text").textContent = job.error || (job.cancel ? "Cancellation requested."
      : job.progress?.phase === "finalizing" ? "Finalizing output artifacts." : "Run state is saved in the workspace.");
    const button = $("job-action");
    button.hidden = job.cancel && job.status === "running";
    const retry = ["failed","canceled"].includes(job.status);
    button.textContent = retry ? "Retry run" : "Cancel run";
    button.onclick = async () => {
      button.disabled=true;
      try {
        const updated=await post(`/api/v1/jobs/${job.id}/${retry?"retry":"cancel"}`,{});
        await loadRuns();
        await showJob(updated.id);
      } catch(error) { notify(error.message,true); }
      finally { button.disabled=false; }
    };
    return;
  }
  const url=`/api/v1/jobs/${job.id}/artifacts/annotated.mp4`;
  if ($("playback").getAttribute("src") !== url) $("playback").src=url;
  showDownloads(job);
  const comparing=$("comparison").value;
  const candidates=state.jobs.filter(row=>row.id!==job.id && row.video_id===job.video_id && row.status==="succeeded");
  $("comparison").replaceChildren(new Option("Choose a completed run",""));
  candidates.forEach(row=>$("comparison").add(new Option(`${row.config.camera} · ${row.config.method} · ${row.id.slice(0,6)}`,row.id)));
  if(candidates.some(row=>row.id===comparing))$("comparison").value=comparing;
  else $("comparison-result").replaceChildren();
  $("event-count").textContent = `${job.summary.events_count} total`;
  const totals = job.summary.counts.map(row=>{
    const node=element("div","","counts-row");
    node.append(element("span",`${row.gate} · ${categoryName(row.category)} · ${directionName(row.direction)}`),
                element("strong",String(row.count)));
    return node;
  });
  $("counts").replaceChildren(...(totals.length ? totals : [element("p","No crossings recorded.","counts-row muted")]));
}

function seek(time) {
  $("playback").currentTime=time;
  $("playback").pause();
}

function addEvent(job, row) {
  const event=row.event;
  const node=element("article","","event-row");
  const heading=element("div","","event-head");
  const jump=element("button",`${event.time.toFixed(2)} s`,"quiet");
  const playbackTime=event.frame/job.config.fps;
  jump.type="button"; jump.onclick=()=>seek(playbackTime);
  heading.append(jump,element("span",categoryName(event.category),"muted"));
  node.append(heading,element("p",`${event.line} · ${directionName(event.direction)}`));
  const note=element("input","","event-note");
  note.value=row.review.note; note.maxLength=2000; note.placeholder="Optional review note";
  note.setAttribute("aria-label",`Review note for crossing ${row.sequence+1}`);
  const buttons=element("div","","review-actions");
  const controls=[];
  for (const [decision,label] of [["accepted","Accept"],["rejected","Reject"],["open","Reopen"]]) {
    const button=element("button",label,"secondary");
    button.type="button"; button.setAttribute("aria-pressed",String(decision===row.review.decision));
    controls.push(button);
    button.onclick=async()=>{
      controls.forEach(control=>{control.disabled=true;});
      try {
        row.review=await api(`/api/v1/jobs/${job.id}/events/${row.sequence}/review`,
          {method:"PUT",headers:{"Content-Type":"application/json"},
           body:JSON.stringify({decision,note:note.value,revision:row.review.revision})});
        controls.forEach((control,index)=>control.setAttribute("aria-pressed",String(
          ["accepted","rejected","open"][index]===row.review.decision)));
        notify("Review saved.");
      } catch(error){notify(error.message,true);}
      finally {controls.forEach(control=>{control.disabled=false;});}
    };
    buttons.append(button);
  }
  node.append(note,buttons); $("event-list").append(node);
  if ($("timeline").childElementCount < 200) {
    const marker=element("button");
    marker.type="button";
    marker.setAttribute("aria-label",`Jump to crossing at ${event.time.toFixed(2)} seconds`);
    marker.title=`${event.time.toFixed(2)} s · ${event.line}`;
    const fraction=event.frame/job.summary.frames;
    marker.style.left=`${Math.min(98,Math.max(2,fraction*100))}%`;
    marker.onclick=()=>seek(playbackTime);
    $("timeline").append(marker);
  }
}

async function loadEvents(job, reset=false) {
  const token=state.view;
  if(reset) {
    state.after=-1; state.seen.clear();
    $("event-list").replaceChildren(); $("timeline").replaceChildren();
  }
  const direction=$("direction").value;
  const rows=await api(`/api/v1/jobs/${job.id}/events?limit=35&after=${state.after}${direction?`&direction=${direction}`:""}`);
  if(token!==state.view || state.selected!==job.id || direction!==$("direction").value) return;
  for (const row of rows) {
    if(state.seen.has(row.sequence)) continue;
    state.seen.add(row.sequence);
    addEvent(job,row); state.after=row.sequence;
  }
  $("more-events").hidden=rows.length<35;
  if(!rows.length && state.after<0) $("event-list").append(element("p","No events for this view.","counts-row muted"));
}

async function showJob(id) {
  const changed=state.selected!==id;
  const token=++state.view;
  state.selected=id;
  history.replaceState(null,"",`?run=${encodeURIComponent(id)}`);
  $("editor").hidden=true; $("detail").hidden=false; notify(""); renderRuns();
  if(changed){ $("playback").pause(); $("direction").value=""; }
  const job=await api(`/api/v1/jobs/${id}`);
  if(token!==state.view) return;
  renderJob(job);
  if(job.status==="succeeded") await loadEvents(job,true);
}

$("gate-canvas").addEventListener("click",installGate);
$("poster").addEventListener("load",drawGates);
action("source","change",()=>sourceChanged());
action("add-gate","click",()=>addGate());
action("new-run","click",()=>activeEditor());
action("older-runs","click",()=>loadRuns(true));
action("method","change",()=>{$("model-options").hidden=$("method").value==="motion";});
action("sample","click",async()=>{
  $("sample").disabled=true;
  try {
    const sample=await post("/api/v1/sample",{});
    await loadAssets(sample.asset); sourceChanged(sample.config);
    notify("Sample loaded. Review the gate and queue an analysis.");
  } finally {$("sample").disabled=false;}
});
for(const kind of ["video","cache"]){
  action(`${kind}-file`,"change",async(event)=>{
    const input=event.currentTarget, file=input.files[0];
    if(!file)return;
    input.disabled=true; state.uploadCount++;
    try {
      notify(`Uploading ${file.name}…`);
      const record=await api(`/api/v1/assets/${kind}`,{method:"POST",headers:{"X-Filename":encodeURIComponent(file.name)},body:file});
      await loadAssets(record);
      if(kind==="video")sourceChanged();
      notify(`Added ${record.name}.`);
    } finally {input.disabled=false; input.value=""; state.uploadCount--;}
  });
}
action("run-form","submit",async()=>{
  if(!asset() || !state.gates.length) throw new Error("Select a recording and add at least one gate.");
  if(state.uploadCount)throw new Error("Wait for uploads to finish.");
  const method=$("method").value;
  const camera=$("camera").value.trim();
  const input={video_id:asset().id,cache_id:method==="motion"?null:$("cache").value||null,
               config:{camera,method,fps:$("fps").valueAsNumber,gates:state.gates,
                       confirm_crossing:Number($("confirm").value),detect_every:method==="motion"?1:$("stride").valueAsNumber,group_enclosed_vehicles:method!=="motion"&&$("group-vehicles").checked,
                       expected_frames:state.expectedFrames,
                       initial_occupancy:$("occupancy").value===""?null:$("occupancy").valueAsNumber}};
  const serialized=JSON.stringify(input);
  if(state.submission?.body!==serialized) state.submission={body:serialized,id:crypto.randomUUID().replaceAll("-","")};
  $("submit").disabled=true;
  try {
    const job=await post("/api/v1/jobs",{...input,request_id:state.submission.id});
    state.submission=null; await loadRuns(); await showJob(job.id);
  } finally {$("submit").disabled=false;}
});
action("comparison","change",async()=>{
  const key=state.selected, baseline=$("comparison").value, target=$("comparison-result");
  target.replaceChildren();
  if(!baseline || !key)return;
  const results=await api(`/api/v1/compare?baseline=${baseline}&candidate=${key}`);
  if(state.selected!==key || $("comparison").value!==baseline)return;
  const summary=element("p",results.same_cache?"Shared detection cache":"Independent detector inputs","counts-row muted");
  const rows=results.counts.map(row=>{
    const item=element("div","","counts-row");
    item.append(element("span",`${row.gate} · ${directionName(row.direction)}`),
                element("strong",`${row.baseline} → ${row.candidate}`));
    return item;
  });
  target.replaceChildren(summary,...rows);
});
action("direction","change",async()=>{
  if(state.selected)await loadEvents(await api(`/api/v1/jobs/${state.selected}`),true);
});
action("more-events","click",async()=>{
  $("more-events").disabled=true;
  try {if(state.selected)await loadEvents(await api(`/api/v1/jobs/${state.selected}`));}
  finally {$("more-events").disabled=false;}
});

async function poll() {
  try {
    await loadRuns();
    const id=state.selected;
    const job=state.jobs.find(row=>row.id===id);
    if(job) {
      const wasFinished=!$("results").hidden;
      if(job.status!=="succeeded")renderJob(job);
      else if(!wasFinished)await showJob(id);
    }
  } catch(error){console.warn(error.message);}
  finally {setTimeout(poll,1500);}
}
Promise.all([loadAssets(), loadRuns()]).then(async()=>{
  const id=new URLSearchParams(location.search).get("run");
  if(id && /^[0-9a-f]{32}$/.test(id))await showJob(id);
}).catch(error=>notify(error.message,true)).finally(poll);
