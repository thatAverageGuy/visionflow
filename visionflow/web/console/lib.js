export const $ = id => document.getElementById(id);
export const session = {};
export const classes = {0: "Person", 1: "Bicycle", 2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck", 80: "Vehicle", [-1]: "Object"};

function build(node, attributes, children) {
  for (const [key, value] of Object.entries(attributes)) {
    if (value === false || value == null) continue;
    if (key.startsWith("on")) node[key] = value;
    else if (key === "value" || key === "muted") node[key] = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat().filter(c => c !== null && c !== undefined && c !== false));
  return node;
}
/** Text always goes in as text nodes, so camera and rule names can't inject markup. */
export const h = (tag, attributes = {}, ...children) => build(document.createElement(tag), attributes, children);
export const svg = (tag, attributes = {}, ...children) => build(document.createElementNS("http://www.w3.org/2000/svg", tag), attributes, children);

export async function api(path, options = {}) {
  const response = await fetch(`/api/v1/${path}`, options);
  if (response.ok) return response.json();
  const data = await response.json().catch(() => ({}));
  const detail = Array.isArray(data.detail) ? data.detail.map(d => d.msg.replace(/^Value error, /, "")).join(". ") : data.detail;
  throw Object.assign(new Error(detail || `Request failed (${response.status})`), {status: response.status});
}
export const send = (method, path, data) => api(path, {method, ...(data ? {headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)} : {})});

let hide;
export function say(message, bad = false) {
  const toast = $("toast");
  toast.textContent = message; toast.className = bad ? "bad" : ""; toast.hidden = false;
  // A modal dialog covers the page, so show the message inside it.
  (document.querySelector("dialog[open]") || document.body).append(toast);
  clearTimeout(hide); hide = setTimeout(() => { toast.hidden = true; }, bad ? 7000 : 3000);
}

export function confirmBox(title, text, action) {
  return new Promise(resolve => {
    const box = h("dialog", {}, h("h2", {}, title), h("p", {}, text), h("div", {class: "actions"},
      h("button", {class: "button danger", onclick: () => { box.returnValue = "yes"; box.close("yes"); }}, action),
      h("button", {class: "button", onclick: () => box.close("no")}, "Cancel")));
    box.onclose = () => { box.remove(); resolve(box.returnValue === "yes"); };
    document.body.append(box); box.showModal();
  });
}

const words = ["right", "down and right", "down", "down and left", "left", "up and left", "up", "up and right"];
/** On-screen travel for a crossing. The engine's positive side lies along (-dy, dx). */
export function arrow(gate, direction) {
  const dx = gate.end[0]-gate.start[0], dy = gate.end[1]-gate.start[1], sign = direction === "negative_to_positive" ? 1 : -1;
  const angle = Math.atan2(sign*dx, -sign*dy)*180/Math.PI;
  return {angle, word: words[(Math.round(angle/45)+8) % 8]};
}
export const arrowIcon = (angle, color = "currentColor") => svg("svg", {viewBox: "0 0 24 24", "aria-hidden": "true"},
  svg("path", {d: "M3 12h15M12 5l7 7-7 7", fill: "none", stroke: color, "stroke-width": 3, transform: `rotate(${angle} 12 12)`}));
export function plate(gate, direction, count) {
  const {angle, word} = arrow(gate, direction);
  return h("div", {class: "plate"}, arrowIcon(angle), h("b", {}, count), h("span", {}, `${gate.name}, ${word}`));
}

export const clock = seconds => {
  const date = new Date(seconds*1000), same = date.toDateString() === new Date().toDateString();
  return date.toLocaleString([], same ? {hour: "2-digit", minute: "2-digit", second: "2-digit"} : {day: "numeric", month: "short", hour: "2-digit", minute: "2-digit"});
};
export const whenText = seconds => new Date(seconds*1000).toLocaleString([], {day: "numeric", month: "short", hour: "2-digit", minute: "2-digit"});
