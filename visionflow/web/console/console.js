import {editor} from "/editor.js";
import {searchPage, trendsTab} from "/search.js";
import {labeller, reportView} from "/accuracy.js";
import {$, api, arrow, classes, clock, confirmBox, h, plate, say, send, session, svg, whenText} from "/lib.js";

const view = $("view");
const shift = -60*new Date().getTimezoneOffset();  // so hours and days follow local time
let turn = 0;                              // pages stop refreshing once this moves on

const pages = [["cameras", "Cameras"], ["alerts", "Alerts"], ["search", "Search"], ["accuracy", "Accuracy"], ["settings", "Settings"]];
const states = {online: ["good", "Live"], starting: ["warn", "Starting"], connecting: ["warn", "Connecting"],
  reconnecting: ["bad", "No signal, reconnecting"], restarting: ["bad", "Restarting"], error: ["bad", "Stopped by an error"],
  off: ["", "Off"], stopped: ["", "Off"], "needs setup": ["warn", "Needs a line or area"]};
const kinds = {restricted_area: "Restricted area", loitering: "Staying too long", wrong_way: "Wrong way",
  stopped: "Stopped object", occupancy_limit: "Too many inside"};
// These kinds failed the frozen test in qualification/PLATFORM-EVAL.md, so new ones start paused.
const unproven = {restricted_area: "It caught nearly every intrusion in testing but also raised many false alerts.",
  wrong_way: "It caught most crossings in testing but also raised many false alerts.",
  stopped: "It missed about one in five stopped objects in testing."};
export const admin = () => session.role === "admin";

function stateTag(status) {
  const stale = status.state === "online" && Date.now()/1000-status.heartbeat > 12;
  const [tone, text] = stale ? ["bad", "Not responding"] : states[status.state] || ["warn", status.state];
  return h("span", {class: `state ${tone}`}, text);
}

/** Call `task` now and then every `ms`, never overlapping, until the page changes. */
function repeat(task, ms, mine) {
  const loop = async () => {
    if (mine !== turn) return;
    if (!document.hidden) { try { await task(); } catch (error) { console.warn(error.message); } }
    if (mine === turn) setTimeout(loop, ms);
  };
  return loop();
}

function livePicture(camera, ms, mine) {
  const image = h("img", {alt: `Live picture from ${camera.name}`, src: `/api/v1/cameras/${camera.id}/snapshot.jpg`});
  const box = h("div", {class: "picture"}, image);
  if (camera.enabled) repeat(async () => {
    const response = await fetch(`/api/v1/cameras/${camera.id}/frame.jpg`);
    if (!response.ok) return;
    const url = URL.createObjectURL(await response.blob());
    const old = image.src;
    image.src = url;
    await image.decode().catch(() => {});
    if (old.startsWith("blob:")) URL.revokeObjectURL(old);
  }, ms, mine);
  return box;
}

function today(counts) {
  const start = new Date().setHours(0, 0, 0, 0)/1000, total = {};
  for (const row of counts) if (row.bucket >= start) {
    const key = `${row.line}|${row.direction}`;
    total[key] = (total[key] || 0)+row.count;
  }
  return total;
}

function plates(camera, counts) {
  const total = today(counts), nodes = [];
  for (const gate of camera.config?.gates || []) for (const direction of ["negative_to_positive", "positive_to_negative"])
    nodes.push(plate(gate, direction, total[`${gate.name}|${direction}`] || 0));
  for (const zone of camera.config?.zones || []) {
    const inside = camera.status.inside?.[zone.name];
    nodes.push(h("div", {class: "plate area"}, h("b", {}, inside ?? "–"), h("span", {}, `${zone.name}, visible now`)));
  }
  return nodes;
}

async function camerasPage(mine) {
  const list = await api("cameras");
  if (mine !== turn) return;
  const add = admin() && h("button", {class: "button main", onclick: addCamera}, "Add camera");
  if (!list.length) return view.replaceChildren(h("div", {class: "empty"}, h("h1", {}, "Add your first camera"),
    h("p", {}, session.camera_hosts.length
      ? "You need its RTSP address. VisionFlow checks the connection, then you draw a counting line on its picture."
      : "The service was started without permission to read any camera. Restart it with --camera-host and the camera's address."),
    session.camera_hosts.length ? add : null));
  const wall = h("div", {class: "wall"});
  view.replaceChildren(h("div", {class: "head"}, h("h1", {}, "Cameras"), h("div", {class: "push"}, add)), wall);
  for (const camera of list) {
    const tally = h("div", {class: "plates"}), tag = h("span"), note = h("div", {class: "quiet"});
    const show = (row, counts) => {
      tally.replaceChildren(...plates(row, counts));
      tag.replaceChildren(stateTag(row.status));
      note.textContent = row.status.warnings?.length ? "Setup needs attention" : "";
      note.hidden = !note.textContent;
    };
    show(camera, []);
    wall.append(h("article", {class: "camera"}, h("a", {href: `#/camera/${camera.id}`}, livePicture(camera, 1000, mine)),
      h("div", {class: "body"}, h("div", {class: "title"},
        h("strong", {}, h("a", {href: `#/camera/${camera.id}`}, camera.name)), tag), tally, note)));
    if (camera.config) repeat(async () => show(await api(`cameras/${camera.id}`), await api(`cameras/${camera.id}/counts?hours=24&shift=${shift}`)),
      4000, mine);
  }
}

function addCamera() {
  const name = h("input", {required: true, maxlength: 100, placeholder: "Site entrance"});
  const url = h("input", {required: true, maxlength: 500, placeholder: "rtsp://user:password@192.168.1.20:554/stream", autocomplete: "off", spellcheck: "false"});
  const go = h("button", {class: "button main"}, "Connect");
  const box = h("dialog", {}, h("form", {onsubmit: async event => {
    event.preventDefault();
    go.disabled = true; go.textContent = "Connecting…";
    try {
      const camera = await send("POST", "cameras", {name: name.value, url: url.value.trim()});
      box.close(); location.hash = `#/camera/${camera.id}/setup`;
    } catch (error) { say(error.message, true); }
    finally { go.disabled = false; go.textContent = "Connect"; }
  }}, h("h2", {}, "Add camera"), h("label", {}, "Name", name), h("label", {}, "RTSP address", url,
    h("small", {}, `Allowed addresses: ${session.camera_hosts.join(", ")}. Sign-in details are stored on the server and never shown again.`)),
    h("div", {class: "actions"}, go, h("button", {type: "button", class: "button", onclick: () => box.close()}, "Cancel"))));
  document.body.append(box); box.onclose = () => box.remove(); box.showModal();
}

function trend(rows, gates) {
  /** Hourly crossings for one line: one direction up, the other down. */
  const pick = h("select", {"aria-label": "Counting line"}, ...gates.map(g => h("option", {}, g.name)));
  const chart = h("div", {class: "chart"}), legend = h("div", {class: "legend"}), body = h("tbody");
  const draw = () => {
    const gate = gates.find(g => g.name === pick.value) || gates[0];
    const now = Math.floor((Date.now()/1000+shift)/3600)*3600-shift, hours = Array.from({length: 24}, (_, i) => now-(23-i)*3600);
    const value = (hour, direction) => rows.filter(r => r.line === gate.name && r.direction === direction && r.bucket === hour)
      .reduce((sum, r) => sum+r.count, 0);
    const data = hours.map(hour => [hour, value(hour, "negative_to_positive"), value(hour, "positive_to_negative")]);
    const top = Math.max(1, ...data.flatMap(d => [d[1], d[2]])), W = 720, H = 220, mid = 98, unit = 84/top, step = (W-40)/24;
    const label = d => arrow(gate, d).word;
    legend.replaceChildren(h("span", {class: "one"}, `Moving ${label("negative_to_positive")}`),
      h("span", {class: "two"}, `Moving ${label("positive_to_negative")}`));
    const tip = h("div", {class: "tip", hidden: true});
    const bar = (x, amount, up, fill) => amount ? svg("path", {fill, d: (() => {
      const height = Math.max(2, amount*unit), r = Math.min(4, height), w = step-6, y = up ? mid-1 : mid+1, s = up ? -1 : 1;
      return `M${x} ${y}v${s*(height-r)}q0 ${s*r} ${r} ${s*r}h${w-2*r}q${r} 0 ${r} ${-s*r}v${-s*(height-r)}z`;
    })()}) : null;
    const picture = svg("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Crossings per hour at ${gate.name}; the table below has the values`},
      svg("line", {x1: 34, x2: W, y1: mid, y2: mid, stroke: "#89949a"}),
      svg("text", {x: 28, y: 18, "text-anchor": "end"}, String(top)), svg("text", {x: 28, y: mid+5, "text-anchor": "end"}, "0"),
      svg("text", {x: 28, y: 188, "text-anchor": "end"}, String(top)));
    data.forEach(([hour, a, b], i) => {
      const x = 38+i*step, time = new Date(hour*1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"});
      picture.append(...[bar(x, a, true, "var(--one)"), bar(x, b, false, "var(--two)")].filter(Boolean));
      if (i % 4 === 3) picture.append(svg("text", {x: i === 23 ? W-2 : x+step/2, y: 212, "text-anchor": i === 23 ? "end" : "middle"}, time));
      const hit = svg("rect", {x: x-3, y: 0, width: step, height: 194, fill: "transparent"});
      hit.onpointerenter = () => {
        tip.textContent = `${time}: ${a} ${label("negative_to_positive")}, ${b} ${label("positive_to_negative")}`;
        tip.style.left = `${Math.min(80, Math.max(20, (x+step/2)/W*100))}%`; tip.hidden = false;
      };
      hit.onpointerleave = () => { tip.hidden = true; };
      picture.append(hit);
    });
    chart.replaceChildren(picture, tip); requestAnimationFrame(() => { chart.scrollLeft = chart.scrollWidth; });
    body.replaceChildren(...data.filter(d => d[1]+d[2]).map(([hour, a, b]) => h("tr", {}, h("td", {}, whenText(hour)),
      h("td", {class: "num"}, a), h("td", {class: "num"}, b))));
  };
  pick.onchange = draw; draw();
  return h("section", {class: "sheet"}, h("div", {class: "title"}, h("h2", {}, "Last 24 hours"), gates.length > 1 ? h("div", {}, pick) : null),
    legend, chart, h("details", {}, h("summary", {}, "Show as a table"), h("table", {}, h("thead", {}, h("tr", {},
      h("th", {}, "Hour"), h("th", {class: "num"}, "Up in chart"), h("th", {class: "num"}, "Down in chart"))), body)));
}

export function playClip(clip, title) {
  const video = h("video", {src: `/api/v1/clips/${clip.id}.mp4`, controls: true, autoplay: true, muted: true});
  video.onloadedmetadata = () => { video.currentTime = Math.max(0, clip.offset-2); };
  video.onerror = () => say("This clip isn't ready yet. Try again in a few seconds.", true);
  const box = h("dialog", {}, h("h2", {}, title), video, h("div", {class: "actions"},
    h("button", {class: "button", onclick: () => { video.currentTime = clip.offset; video.pause(); }}, "Go to the moment"),
    h("button", {class: "button", onclick: () => box.close()}, "Close")));
  document.body.append(box); box.onclose = () => box.remove(); box.showModal();
}

function eventText(event, camera) {
  if (event.line) {
    const gate = camera.config.gates.find(g => g.name === event.line);
    return `${classes[event.category] || "Object"} crossed ${event.line}${gate ? ` moving ${arrow(gate, event.direction).word}` : ""}`;
  }
  const act = {enter: "entered", exit: "left", censored: "was lost in"}[event.kind];
  return `Object ${event.track} ${act} ${event.zone}${event.dwell_s ? ` after ${event.dwell_s.toFixed(1)} s` : ""}`;
}

async function cameraPage(mine, id, tab = "now") {
  let camera = await api(`cameras/${id}`);
  if (mine !== turn) return;
  if (!camera.config && tab === "now") tab = "setup";
  const tag = h("span", {}, stateTag(camera.status));
  const power = admin() && camera.config && h("button", {class: "button", onclick: async () => {
    camera = await send("PATCH", `cameras/${id}`, {revision: camera.revision, enabled: !camera.enabled}); route();
  }}, camera.enabled ? "Turn off" : "Turn on");
  const tabs = [["now", "Now"], ["trends", "Trends"], ...(admin() ? [["setup", "Lines and areas"], ["rules", "Alert rules"], ["options", "Options"]] : [])];
  const body = h("div");
  view.replaceChildren(h("div", {class: "head"}, h("h1", {}, camera.name), tag, h("div", {class: "push"}, power)),
    h("div", {class: "tabs"}, ...tabs.map(([key, text]) => h("a", {href: `#/camera/${id}/${key}`, ...(key === tab ? {"aria-current": "page"} : {})}, text))), body);
  if (tab === "setup") return editor(body, camera);
  if (tab === "rules") return rulesTab(body, camera);
  if (tab === "trends") return trendsTab(body, camera, shift);
  if (tab === "options") return optionsTab(body, camera);
  const tally = h("div", {class: "plates"}), health = h("dl"), warnings = h("div"), chart = h("div"), events = h("div");
  body.append(warnings, h("div", {class: "split"}, h("div", {}, h("div", {class: "camera"}, livePicture(camera, 220, mine)),
    h("div", {class: "sheet"}, tally), chart), h("div", {}, h("section", {class: "sheet"}, h("h2", {}, "Latest events"), events),
    h("section", {class: "sheet"}, h("h2", {}, "Health"), health))));
  let last = "", counted = "";
  repeat(async () => {
    const [row, counts, recent] = await Promise.all([api(`cameras/${id}`), api(`cameras/${id}/counts?hours=24&shift=${shift}`), api(`cameras/${id}/events?limit=12`)]);
    if (mine !== turn) return;
    camera = {...row, config: row.config};
    const s = row.status, dash = "–";
    tag.replaceChildren(stateTag(s));
    tally.replaceChildren(...plates(row, counts));
    warnings.replaceChildren(...(s.warnings || []).map(w => h("div", {class: `notice ${w.severity === "high" ? "bad" : ""}`}, w.message)),
      ...(s.message ? [h("div", {class: "notice"}, s.message)] : []));
    const facts = [["Frames per second", s.fps ?? dash], ["Frames analyzed", s.processed != null ? `${(s.processed*100).toFixed(1)}%` : dash],
      ["Delay to saved event", s.commit_p95_ms != null ? `${Math.round(s.commit_p95_ms)} ms` : dash], ["Reconnects", s.reconnects ?? dash],
      ["Runs on", {"ort-cuda-graph": "Graphics card", "ort-cuda": "Graphics card", motion: "Processor, motion only"}[s.runtime] || (s.runtime ? "Processor" : dash)]];
    health.replaceChildren(...facts.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {class: "num"}, v)]));
    const key = JSON.stringify(counts);
    if (row.config?.gates.length && key !== counted) { counted = key; chart.replaceChildren(trend(counts, row.config.gates)); }
    const mark = JSON.stringify(recent.map(r => [r.cursor, r.clip?.state]));
    if (mark !== last) {
      last = mark;
      events.replaceChildren(...recent.map(r => h("div", {class: "item"}, h("div", {}, eventText(r.event, row)),
        h("div", {class: "title"}, h("span", {class: "quiet"}, clock(r.wall)), r.clip
          ? h("button", {class: "button small", onclick: () => playClip(r.clip, eventText(r.event, row))}, "Show evidence") : null))));
      if (!recent.length) events.append(h("p", {class: "quiet"}, camera.enabled ? "Nothing has crossed yet." : "Turn the camera on to start counting."));
    }
  }, 2500, mine);
}

function rulesTab(body, camera) {
  if (!camera.config) return body.append(h("p", {}, "Draw a line or area first. Rules refer to them."));
  const list = h("div");
  const save = async (rules, text) => {
    Object.assign(camera, await send("PATCH", `cameras/${camera.id}`, {revision: camera.revision, rules}));
    say(text); render();
  };
  const place = rule => rule.zone || `${rule.gate}, ${arrow(camera.config.gates.find(g => g.name === rule.gate) || {start: [0, 0], end: [0, 1]}, rule.direction).word}`;
  const render = () => list.replaceChildren(...(camera.rules.length ? camera.rules.map((rule, i) => h("div", {class: "item"},
    h("div", {class: "title"}, h("strong", {}, rule.name), h("div", {class: "actions"},
      h("button", {class: "button small", onclick: () => save(camera.rules.map((r, j) => j === i ? {...r, enabled: !r.enabled} : r), rule.enabled ? "Rule paused" : "Rule resumed")}, rule.enabled ? "Pause" : "Resume"),
      h("button", {class: "button small danger", onclick: () => save(camera.rules.filter((_, j) => j !== i), "Rule deleted")}, "Delete"))),
    h("div", {class: "quiet"}, `${kinds[rule.kind]} at ${place(rule)}${rule.seconds != null ? `, ${rule.seconds} s` : ""}${rule.limit != null ? `, more than ${rule.limit}` : ""}${rule.schedule ? `, ${rule.schedule.start} to ${rule.schedule.end}` : ""}${rule.enabled ? "" : ", paused"}`)))
    : [h("p", {class: "quiet"}, "No rules yet. Without rules this camera counts but never alerts.")]));
  const {gates, zones} = camera.config;
  const allowed = Object.entries(kinds).filter(([k]) => (k === "wrong_way" ? gates.length : zones.length) && !(k === "stopped" && camera.config.method === "motion"));
  const name = h("input", {required: true, maxlength: 100, placeholder: "Nobody behind the gate at night"});
  const kind = h("select", {}, ...allowed.map(([k, text]) => h("option", {value: k}, text)));
  const zone = h("select", {}, ...zones.map(z => h("option", {}, z.name)));
  const way = h("select", {}, ...gates.flatMap(g => ["negative_to_positive", "positive_to_negative"].map(d => h("option", {value: JSON.stringify([g.name, d])}, `${g.name}, moving ${arrow(g, d).word}`))));
  const seconds = h("input", {type: "number", min: 1, max: 86400, value: 30}), limit = h("input", {type: "number", min: 0, value: 10});
  const cool = h("input", {type: "number", min: 0, value: 30}), timed = h("input", {type: "checkbox"});
  const from = h("input", {type: "time", value: "20:00"}), to = h("input", {type: "time", value: "06:00"});
  const days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].map((d, i) => { const box = h("input", {type: "checkbox", value: i}); box.checked = true; return h("label", {class: "check"}, box, d); });
  const rows = {zone: h("label", {}, "Area", zone), way: h("label", {}, "Direction that should alert", way),
    seconds: h("label", {}, "Seconds before alerting", seconds), limit: h("label", {}, "Alert above this many", limit),
    times: h("div", {class: "form"}, h("div", {class: "pair"}, h("label", {}, "From", from), h("label", {}, "To", to)), h("div", {class: "days"}, ...days))};
  const caution = h("div", {class: "notice"});
  const adjust = () => {
    caution.hidden = !unproven[kind.value];
    caution.textContent = `${unproven[kind.value]} It will be added paused. Resume it when you're ready to check its alerts.`;
    rows.zone.hidden = kind.value === "wrong_way"; rows.way.hidden = kind.value !== "wrong_way";
    rows.seconds.hidden = !["loitering", "stopped", "occupancy_limit"].includes(kind.value);
    rows.limit.hidden = kind.value !== "occupancy_limit"; rows.times.hidden = !timed.checked;
  };
  kind.onchange = timed.onchange = adjust; adjust(); render();
  const form = h("form", {class: "sheet", onsubmit: async event => {
    event.preventDefault();
    const rule = {id: crypto.randomUUID().replaceAll("-", ""), name: name.value.trim(), kind: kind.value, cooldown_s: cool.valueAsNumber, enabled: !unproven[kind.value]};
    if (kind.value === "wrong_way") [rule.gate, rule.direction] = JSON.parse(way.value); else rule.zone = zone.value;
    if (!rows.seconds.hidden) rule.seconds = seconds.valueAsNumber;
    if (!rows.limit.hidden) rule.limit = limit.valueAsNumber;
    if (timed.checked) rule.schedule = {start: from.value, end: to.value, timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
      days: days.map(d => d.firstChild).filter(b => b.checked).map(b => Number(b.value))};
    try { await save([...camera.rules, rule], rule.enabled ? "Rule added" : "Rule added, paused"); name.value = ""; } catch (error) { say(error.message, true); }
  }}, h("h2", {}, "Add a rule"), h("label", {}, "Name", name), h("label", {}, "Alert on", kind), caution, rows.zone, rows.way, rows.limit, rows.seconds,
    h("label", {class: "check"}, timed, "Only at certain times"), rows.times,
    h("label", {}, "Quiet time after an alert, in seconds", cool, h("small", {}, "Further alerts in this time are counted, not sent.")),
    h("div", {}, h("button", {class: "button main"}, "Add rule")));
  body.append(h("div", {class: "split"}, h("section", {class: "sheet"}, h("h2", {}, "Rules on this camera"), list), form));
}

function optionsTab(body, camera) {
  const events = h("input", {type: "number", min: 1, max: 3650, value: camera.event_days}), clips = h("input", {type: "number", min: 1, max: 365, value: camera.evidence_days});
  body.append(h("div", {class: "split"}, h("form", {class: "sheet", onsubmit: async event => {
    event.preventDefault();
    try { Object.assign(camera, await send("PATCH", `cameras/${camera.id}`, {revision: camera.revision, event_days: events.valueAsNumber, evidence_days: clips.valueAsNumber})); say("Saved"); }
    catch (error) { say(error.message, true); }
  }}, h("h2", {}, "How long to keep things"), h("label", {}, "Events and alerts, in days", events), h("label", {}, "Evidence clips, in days", clips),
    h("div", {}, h("button", {class: "button main"}, "Save"))),
    h("section", {class: "sheet"}, h("h2", {}, "Camera"), h("dl", {}, h("dt", {}, "Source"), h("dd", {}, camera.source), h("dt", {}, "Picture"),
      h("dd", {}, `${camera.width} × ${camera.height}, ${camera.fps} per second`)), h("p"), h("button", {class: "button danger", onclick: async () => {
      if (!await confirmBox(`Delete ${camera.name}?`, "This removes the camera with all its events, alerts and evidence clips. It can't be undone.", "Delete camera")) return;
      try { await send("DELETE", `cameras/${camera.id}`); say("Camera deleted"); location.hash = "#/cameras"; } catch (error) { say(error.message, true); }
    }}, "Delete camera"))));
}

async function alertsPage(mine, _id) {
  const filter = h("select", {"aria-label": "Show"}, h("option", {value: "open"}, "Waiting for review"), h("option", {value: "confirmed"}, "Confirmed"),
    h("option", {value: "false_alarm"}, "False alarms"), h("option", {value: ""}, "All"));
  const list = h("section", {class: "sheet"});
  let shown = "";
  const load = async (force = false) => {
    const rows = await api(`alerts?limit=100${filter.value ? `&state=${filter.value}` : ""}`);
    const mark = filter.value+rows.map(r => r.id+r.state+r.clip?.state).join();
    if (mine !== turn || (!force && (mark === shown || list.contains(document.activeElement)))) return;
    shown = mark;
    list.replaceChildren(...(rows.length ? rows.map(row => {
      const note = h("input", {value: row.note, maxlength: 2000, placeholder: "Note (optional)", "aria-label": "Note"}); note.disabled = !admin();
      const review = (state, text) => h("button", {class: "button small", "aria-pressed": String(row.state === state), onclick: async () => {
        try { await send("PUT", `alerts/${row.id}`, {state: row.state === state ? "open" : state, note: note.value}); await load(true); badge(); }
        catch (error) { say(error.message, true); }
      }}, text);
      const who = classes[row.payload.category] || "Object";
      const seconds = ["loitering", "stopped"].includes(row.kind) ? row.payload.detail.stopped_s ?? row.payload.detail.dwell_s : null;
      return h("div", {class: "item"}, h("div", {class: "title"}, h("strong", {}, row.rule), h("span", {class: "quiet"}, clock(row.wall))),
        h("div", {}, `${kinds[row.kind]} at ${row.payload.place}, ${row.camera_name}. ${row.kind === "occupancy_limit" ? `${row.payload.detail.count ?? "Too many"} inside.` : `${who}${typeof seconds === "number" ? `, ${seconds.toFixed(0)} s` : ""}.`}`),
        h("div", {class: "actions"}, row.clip ? h("button", {class: "button small main", onclick: () => playClip(row.clip, row.rule)}, "Show evidence") : h("span", {class: "quiet"}, "Clip expired"),
          ...(admin() ? [review("confirmed", "Real"), review("false_alarm", "False alarm")] : [])), note);
    }) : [h("p", {class: "quiet"}, filter.value === "open" ? "Nothing to review." : "No alerts here.")]));
  };
  filter.onchange = () => load(true);
  view.replaceChildren(h("div", {class: "head"}, h("h1", {}, "Alerts"), h("div", {class: "push"}, filter)), list);
  repeat(load, 3000, mine);
}

async function accuracyPage(mine, id, action) {
  if (id === "label") return labeller(view, action);
  if (id === "report") return reportView(view, action);
  const [reports, jobs, cameras] = await Promise.all([api("assessments"), api("jobs?limit=50"), api("cameras")]);
  if (mine !== turn) return;
  const ready = jobs.filter(j => j.config.gates.length), usable = cameras.filter(c => c.config?.gates.length);
  const pick = h("select", {}, ...usable.map(c => h("option", {value: c.id}, c.name))), seconds = h("select", {}, ...[[60, "1 minute"], [180, "3 minutes"], [300, "5 minutes"], [600, "10 minutes"]].map(([v, t]) => h("option", {value: v}, t)));
  seconds.value = "300";
  const go = h("button", {class: "button main"}, "Record sample");
  const words = {queued: "Waiting", running: "Analyzing", succeeded: "Ready to label", failed: "Failed", canceled: "Canceled"};
  view.replaceChildren(h("div", {class: "head"}, h("h1", {}, "How far can you trust the counts?")),
    h("p", {}, "Record a few minutes from a camera, mark each crossing yourself, and VisionFlow compares its own count with yours. You won't see its answers while you mark."),
    h("div", {class: "split"}, h("section", {class: "sheet"}, h("h2", {}, "Reports"), reports.length ? h("div", {class: "scroll"}, h("table", {}, h("thead", {}, h("tr", {}, ...["Camera", "Result", "Crossings marked", "Date"].map(t => h("th", {}, t)))),
      h("tbody", {}, ...reports.map(r => h("tr", {}, h("td", {}, h("a", {href: `#/accuracy/report/${r.id}`}, r.camera)), h("td", {}, r.report.verdict),
        h("td", {class: "num"}, r.report.overall.truth), h("td", {}, whenText(r.created))))))) : h("p", {class: "quiet"}, "No reports yet.")),
    h("div", {}, admin() && usable.length ? h("form", {class: "sheet", onsubmit: async event => {
      event.preventDefault(); go.disabled = true; go.textContent = "Recording…";
      try { await send("POST", `cameras/${pick.value}/samples`, {seconds: Number(seconds.value)}); say("Sample recorded. It's being analyzed now."); if (mine === turn) route(); }
      catch (error) { say(error.message, true); } finally { go.disabled = false; go.textContent = "Record sample"; }
    }}, h("h2", {}, "Record a sample"), h("label", {}, "Camera", pick), h("label", {}, "Length", seconds, h("small", {}, "Aim for at least 20 crossings. Fewer can't support a verdict.")), h("div", {}, go)) : null,
    h("section", {class: "sheet"}, h("h2", {}, "Recordings"), ...(ready.length ? ready.map(j => h("div", {class: "item"}, h("div", {class: "title"}, h("strong", {}, j.config.camera),
      j.status === "succeeded" && admin() ? h("a", {class: "button small", href: `#/accuracy/label/${j.id}`}, "Mark crossings") : h("span", {class: "quiet"}, words[j.status])),
      h("span", {class: "quiet"}, whenText(j.created)))) : [h("p", {class: "quiet"}, "Recorded samples appear here.")])))));
  if (ready.some(j => ["queued", "running"].includes(j.status))) setTimeout(() => { if (mine === turn) route(); }, 3000);
}

async function settingsPage(mine) {
  if (!admin()) return view.replaceChildren(h("p", {}, "Only an administrator can change settings."));
  const [places, log, sent] = await Promise.all([api("destinations"), api("audit?limit=30"), api("deliveries?limit=20")]);
  if (mine !== turn) return;
  const kind = h("select", {}, h("option", {value: "webhook"}, "Web address (webhook)"), h("option", {value: "mqtt"}, "MQTT broker"));
  const f = Object.fromEntries(["name", "url", "host", "port", "topic", "username"].map(k => [k, h("input", {autocomplete: "off"})]));
  f.port.type = "number"; f.port.value = 1883;
  const secret = h("input", {type: "password", autocomplete: "new-password"}), secretName = h("span");
  const web = h("label", {}, "Address", f.url), broker = h("div", {class: "form"}, h("div", {class: "pair"}, h("label", {}, "Host", f.host), h("label", {}, "Port", f.port)), h("label", {}, "Topic", f.topic), h("label", {}, "User name (optional)", f.username));
  const adjust = () => { web.hidden = kind.value !== "webhook"; broker.hidden = !web.hidden; secretName.textContent = web.hidden ? "Password (optional)" : "Signing key (optional)"; };
  kind.onchange = adjust; adjust();
  view.replaceChildren(h("div", {class: "head"}, h("h1", {}, "Settings")), session.sign_in_required ? null : h("div", {class: "notice"},
    "Anyone using this computer can open this console. To require sign-in, run: visionflow user NAME"),
    h("div", {class: "split"}, h("div", {}, h("section", {class: "sheet"}, h("h2", {}, "Where alerts are sent"), ...(places.length ? places.map(p => h("div", {class: "item"}, h("div", {class: "title"},
      h("strong", {}, p.name), h("button", {class: "button small danger", onclick: async () => { try { await send("DELETE", `destinations/${p.id}`); route(); } catch (error) { say(error.message, true); } }}, "Remove")),
      h("span", {class: "quiet"}, `${p.target}${p.signed ? ", protected with a key" : ""}`))) : [h("p", {class: "quiet"}, "Alerts are only shown in this console.")]),
      sent.length ? h("p", {class: "quiet"}, `Last 20 messages: ${sent.filter(d => /deliver|sent|done|success/.test(d.state)).length} delivered.`) : null),
    h("section", {class: "sheet"}, h("h2", {}, "Recent changes"), h("div", {class: "scroll"}, h("table", {}, h("tbody", {}, ...log.map(r => h("tr", {}, h("td", {}, clock(r.wall)), h("td", {}, r.user), h("td", {}, `${r.action} ${r.target.replace("/api/v1/", "").replace(/[0-9a-f]{26}(?=[/.]|$)/g, "…")}`)))))))),
    h("form", {class: "sheet", onsubmit: async event => {
      event.preventDefault();
      const data = {name: f.name.value.trim(), kind: kind.value};
      if (kind.value === "webhook") data.url = f.url.value.trim();
      else Object.assign(data, {host: f.host.value.trim(), port: f.port.valueAsNumber, topic: f.topic.value.trim()}, f.username.value ? {username: f.username.value} : {});
      if (secret.value) data.secret = secret.value;
      try { await send("POST", "destinations", data); say("Destination added"); route(); } catch (error) { say(error.message, true); }
    }}, h("h2", {}, "Send alerts somewhere"), h("label", {}, "Name", f.name), h("label", {}, "Type", kind), web, broker, h("label", {}, secretName, secret),
      h("p", {class: "hint"}, "The service only sends to addresses it was started with, using --alert-host."), h("div", {}, h("button", {class: "button main"}, "Add destination")))));
}

function signIn() {
  $("bar").hidden = true;
  const name = h("input", {required: true, autocomplete: "username"}), password = h("input", {type: "password", required: true, autocomplete: "current-password"});
  view.replaceChildren(h("div", {class: "gate"}, h("form", {onsubmit: async event => {
    event.preventDefault();
    try { await send("POST", "session", {name: name.value, password: password.value}); await start(); } catch (error) { say(error.message, true); password.value = ""; }
  }}, h("h1", {}, "VisionFlow"), h("label", {}, "Name", name), h("label", {}, "Password", password), h("button", {class: "button main"}, "Sign in"))));
  name.focus();
}

async function badge() {
  const rows = await api("alerts?state=open&limit=100").catch(() => []);
  const node = document.querySelector("#nav .badge");
  if (node) { node.textContent = rows.length === 100 ? "99+" : rows.length; node.hidden = !rows.length; }
}

export async function route() {
  const mine = ++turn;
  for (const box of document.querySelectorAll("dialog[open]")) box.close();
  const [, page = "cameras", id, action] = location.hash.split("/");
  const current = page === "camera" ? "cameras" : page;
  $("nav").replaceChildren(...pages.map(([key, text]) => h("a", {href: `#/${key}`, ...(key === current ? {"aria-current": "page"} : {})}, text,
    key === "alerts" ? h("span", {class: "badge", hidden: true}) : null)));
  badge();
  try {
    await ({cameras: camerasPage, camera: cameraPage, alerts: alertsPage, search: () => searchPage(view), accuracy: accuracyPage, settings: settingsPage}[page] || camerasPage)(mine, id, action);
  } catch (error) {
    if (error.status === 401) return signIn();
    if (mine === turn) view.replaceChildren(h("div", {class: "empty"}, h("h1", {}, "This page couldn't load"), h("p", {}, error.message),
      h("button", {class: "button", onclick: route}, "Try again")));
  }
}

async function start() {
  try { Object.assign(session, await api("session")); }
  catch (error) { return view.replaceChildren(h("div", {class: "empty"}, h("h1", {}, "The service isn't running"), h("p", {}, `${error.message}. Start it with: visionflow serve`),
    h("button", {class: "button", onclick: start}, "Try again"))); }
  if (session.sign_in_required && !session.user) return signIn();
  $("bar").hidden = false;
  $("who").replaceChildren(...(session.user ? [h("span", {}, session.user.name), h("button", {onclick: async () => { await send("DELETE", "session"); start(); }}, "Sign out")] : []));
  route();
}

// Until a start succeeds (service down, signed out) there is nothing to route to.
addEventListener("hashchange", () => { if ($("bar").hidden) start(); else route(); view.focus({preventScroll: true}); });
setInterval(badge, 10000);
start();
