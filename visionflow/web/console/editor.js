import {arrow, h, say, send, session, svg} from "/lib.js";
import {route} from "/console.js";

/** Draw counting lines and areas directly on the camera's own picture. */
export function editor(body, camera) {
  const W = camera.width, H = camera.height, r = W/110;
  const saved = camera.config || {gates: [], zones: []};
  const gates = structuredClone(saved.gates), zones = structuredClone(saved.zones);
  let mode = null, points = [], drag = null;
  const layer = svg("svg", {viewBox: `0 0 ${W} ${H}`});
  const stage = h("div", {class: "stage"}, h("img", {src: `/api/v1/cameras/${camera.id}/snapshot.jpg?${Date.now()}`, alt: `Still picture from ${camera.name}`}), layer);
  const hint = h("p", {class: "quiet"}), list = h("div");
  const at = event => {
    const box = layer.getBoundingClientRect();
    return [Math.min(W, Math.max(0, Math.round((event.clientX-box.left)*W/box.width))), Math.min(H, Math.max(0, Math.round((event.clientY-box.top)*H/box.height)))];
  };
  const free = (prefix, items) => { let n = 1; while (items.some(i => i.name === `${prefix} ${n}`)) n++; return `${prefix} ${n}`; };
  const handle = (point, set) => {
    const dot = svg("circle", {cx: point[0], cy: point[1], r, fill: "#fff", stroke: "#1b2022", "stroke-width": r/3, class: "handle"});
    dot.onpointerdown = event => { if (mode) return; event.stopPropagation(); layer.setPointerCapture(event.pointerId); drag = set; };
    return dot;
  };
  const text = (value, x, y) => svg("text", {x, y, fill: "#fff", stroke: "#1b2022", "stroke-width": r/2, "paint-order": "stroke", "font-size": W/38, "font-weight": 600}, value);
  function paint() {
    layer.replaceChildren();
    for (const zone of zones) {
      layer.append(svg("polygon", {points: zone.vertices.join(" "), fill: "#4db3e6", "fill-opacity": .22, stroke: "#4db3e6", "stroke-width": r/2}),
        text(zone.name, zone.vertices[0][0]+r*1.4, zone.vertices[0][1]+W/30), ...zone.vertices.map((p, i) => handle(p, q => { zone.vertices[i] = q; })));
    }
    for (const gate of gates) {
      const {angle} = arrow(gate, "negative_to_positive"), x = (gate.start[0]+gate.end[0])/2, y = (gate.start[1]+gate.end[1])/2;
      layer.append(svg("line", {x1: gate.start[0], y1: gate.start[1], x2: gate.end[0], y2: gate.end[1], stroke: "#f5bd16", "stroke-width": r*.8}),
        svg("path", {d: `M${-r*4} 0H${r*4}M${r*2.4} ${-r*1.6}L${r*4} 0L${r*2.4} ${r*1.6}M${-r*2.4} ${-r*1.6}L${-r*4} 0L${-r*2.4} ${r*1.6}`, fill: "none", stroke: "#f5bd16", "stroke-width": r/2, transform: `translate(${x} ${y}) rotate(${angle})`}),
        text(gate.name, Math.min(gate.start[0]+r*1.4, W*.8), Math.max(gate.start[1]+r*3, W/30)), handle(gate.start, q => { gate.start = q; }), handle(gate.end, q => { gate.end = q; }));
    }
    if (points.length) layer.append(svg("polyline", {points: points.join(" "), fill: "none", stroke: "#fff", "stroke-width": r/2}),
      ...points.map(p => svg("circle", {cx: p[0], cy: p[1], r, fill: "#fff"})));
    stage.classList.toggle("drawing", Boolean(mode));
    hint.textContent = mode === "line" ? (points.length ? "Click where the line ends." : "Click where the line starts. Place it where objects are fully visible on both sides.")
      : mode === "area" ? (points.length < 3 ? "Click each corner of the area." : "Click more corners, or choose Finish area.") : "Drag the round handles to adjust.";
    finish.hidden = mode !== "area"; finish.disabled = points.length < 3;
    for (const [button, key] of [[line, "line"], [area, "area"]]) button.setAttribute("aria-pressed", String(mode === key));
  }
  function names() {
    const row = (item, items, kind) => {
      const input = h("input", {value: item.name, maxlength: 100, "aria-label": `${kind} name`, oninput: () => { item.name = input.value; paint(); }});
      return h("div", {class: "actions"}, h("div", {}, input), h("button", {type: "button", class: "button small", onclick: () => { items.splice(items.indexOf(item), 1); names(); paint(); }}, `Remove ${kind}`));
    };
    list.replaceChildren(...gates.map(g => row(g, gates, "line")), ...zones.map(z => row(z, zones, "area")));
  }
  const begin = next => { mode = mode === next ? null : next; points = []; paint(); };
  const line = h("button", {type: "button", class: "button", onclick: () => begin("line")}, "Draw line");
  const area = h("button", {type: "button", class: "button", onclick: () => begin("area")}, "Draw area");
  const finish = h("button", {type: "button", class: "button main", onclick: () => { zones.push({name: free("Area", zones), vertices: points}); mode = null; points = []; names(); paint(); }}, "Finish area");
  layer.onpointerdown = event => {
    if (!mode) return;
    points.push(at(event));
    if (mode === "line" && points.length === 2) { gates.push({name: free("Line", gates), start: points[0], end: points[1]}); mode = null; points = []; names(); }
    paint();
  };
  layer.onpointermove = event => { if (drag) { drag(at(event)); paint(); } };
  layer.onpointerup = layer.onpointercancel = () => { drag = null; };

  const smart = session.detector, current = camera.config;
  const groups = {people: [0], vehicles: [2, 5, 7], cycles: [1, 3]};
  const count = Object.fromEntries(Object.entries({people: "People", vehicles: "Cars, buses and trucks", cycles: "Bicycles and motorcycles"}).map(([key, label]) => {
    const box = h("input", {type: "checkbox"}); box.checked = !current?.classes || groups[key].some(c => current.classes.includes(c));
    return [key, h("label", {class: "check"}, box, label)];
  }));
  const steady = h("input", {type: "checkbox"}); steady.checked = Boolean(current?.relink);
  const save = h("button", {class: "button main"}, current ? "Save" : "Save and turn on");
  const form = h("form", {class: "sheet", onsubmit: async event => {
    event.preventDefault();
    const picked = Object.entries(groups).filter(([key]) => count[key].firstChild.checked).flatMap(([, ids]) => ids);
    if (!gates.length && !zones.length) return say("Draw at least one line or area.", true);
    if (smart && !picked.length) return say("Choose at least one thing to count.", true);
    const config = smart ? {method: "bytetrack", anchor: "bottom", confirm_crossing: 3, classes: picked, group_enclosed_vehicles: picked.includes(2), relink: steady.checked} : {method: "motion"};
    const kept = current?.method === config.method ? current : {};
    try {
      await send("PATCH", `cameras/${camera.id}`, {revision: camera.revision, config: {...kept, ...config, camera: camera.name, fps: camera.fps, gates, zones}, ...(current ? {} : {enabled: true})});
      say("Saved"); if (current) route(); else location.hash = `#/camera/${camera.id}`;
    } catch (error) { say(error.message, true); }
  }}, h("h2", {}, "Lines and areas"), list, ...(smart ? [h("h2", {}, "Count"), ...Object.values(count), h("label", {class: "check"}, steady, "Keep identities when people are briefly hidden")]
    : [h("p", {class: "hint"}, "This service runs without a detection model, so it counts anything that moves. Start it with --weights to tell people and vehicles apart.")]), h("div", {}, save));
  names(); paint();
  body.append(h("div", {class: "split"}, h("div", {}, h("div", {class: "actions"}, line, area, finish), h("p"), stage, hint), form));
}
