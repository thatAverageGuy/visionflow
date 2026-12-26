import {api, classes, clock, h, say, session, svg} from "/lib.js";
import {playClip} from "/console.js";

const groups = [["", "Anything"], ["0", "People"], ["80,2,5,7", "Vehicles"], ["3", "Motorcycles"], ["1", "Bicycles"]];
const moment = input => input.value ? new Date(input.value).getTime()/1000 : null;

function query(fields) {
  const params = new URLSearchParams();
  for (const [key, value] of fields) if (value !== null && value !== "") params.append(key, value);
  return params.toString();
}

function card(row, cameras) {
  const name = classes[row.category] || "Object";
  const picture = row.thumb
    ? h("img", {src: `/api/v1/objects/${row.id}.jpg`, alt: `${name} seen by ${cameras.get(row.camera)?.name}`, loading: "lazy"})
    : h("div", {class: "blank"}, "Picture expired");
  return h("article", {class: "found"}, h("div", {class: "picture"}, picture),
    h("strong", {}, name), h("span", {class: "quiet"}, `${cameras.get(row.camera)?.name || "Removed camera"}, ${clock(row.first_wall)}`),
    h("span", {class: "quiet"}, row.places.join(", ")),
    row.clip && row.clip.state !== "interrupted"
      ? h("button", {class: "button small", onclick: () => playClip(row.clip, `${name}, ${clock(row.first_wall)}`)}, "Play")
      : h("span", {class: "quiet"}, "No clip"));
}

export async function searchPage(view) {
  const cameras = new Map((await api("cameras")).map(camera => [camera.id, camera]));
  const where = h("select", {}, h("option", {value: ""}, "All cameras"),
    ...[...cameras.values()].map(camera => h("option", {value: camera.id}, camera.name)));
  const what = h("select", {}, ...groups.map(([value, text]) => h("option", {value}, text)));
  const place = h("select", {}, h("option", {value: ""}, "Anywhere"));
  const places = () => {
    const chosen = where.value ? [cameras.get(where.value)] : [...cameras.values()];
    const names = new Set(chosen.flatMap(c => [...(c.config?.gates || []), ...(c.config?.zones || [])].map(p => p.name)));
    place.replaceChildren(h("option", {value: ""}, "Anywhere"), ...[...names].sort().map(n => h("option", {value: n}, n)));
  };
  where.onchange = places; places();
  const from = h("input", {type: "datetime-local"}), to = h("input", {type: "datetime-local"});
  const words = h("input", {maxlength: 200, placeholder: "a red car"});
  const results = h("div", {class: "results"}), note = h("p", {class: "quiet"});
  const more = h("button", {type: "button", class: "button", hidden: true}, "Show more");
  let before = null;

  const load = async fresh => {
    const described = words.value.trim();
    const kind = what.value ? what.value.split(",") : [];
    const fields = [["camera", where.value], ["place", place.value], ["since", moment(from)], ["until", moment(to)]];
    if (described) fields.push(["q", described], ["limit", 48]);
    else fields.push(["limit", 48], ["before", fresh ? null : before], ...kind.map(c => ["category", c]));
    let rows = await api(`search/${described ? "text" : "objects"}?${query(fields)}`);
    if (!described && rows.length) before = rows[rows.length-1].cursor;
    more.hidden = !!described || rows.length < 48;
    if (described && kind.length) rows = rows.filter(row => kind.includes(String(row.category)));
    const cards = rows.map(row => card(row, cameras));
    if (fresh) results.replaceChildren(...cards); else results.append(...cards);
    note.textContent = !results.children.length ? "Nothing matches these choices."
      : described ? "Closest matches first. There is always a list, even when nothing really matches." : "Newest first.";
  };
  const run = fresh => load(fresh).catch(error => say(error.message, true));
  more.onclick = () => run(false);
  view.replaceChildren(h("div", {class: "head"}, h("h1", {}, "Search")),
    h("form", {class: "sheet", onsubmit: event => { event.preventDefault(); before = null; run(true); }},
      h("div", {class: "pair filters"}, h("label", {}, "Camera", where), h("label", {}, "What", what), h("label", {}, "Line or area", place),
        h("label", {}, "From", from), h("label", {}, "To", to)),
      session.text_search ? h("label", {}, "Description (optional)", words) : null,
      h("div", {class: "actions"}, h("button", {class: "button main"}, "Search"))), note, results, more);
  await load(true);
}

/** Objects per hour of the day, and where on the picture they were. */
export async function trendsTab(body, camera, shift) {
  const [rows, heat] = await Promise.all([api(`cameras/${camera.id}/trends?days=7&shift=${shift}`),
    api(`cameras/${camera.id}/heatmap?hours=168`)]);
  const hours = Array(24).fill(0), days = new Set(rows.map(r => r.day));
  for (const row of rows) hours[row.hour] += row.count;
  const top = Math.max(1, ...hours), total = hours.reduce((a, b) => a+b, 0);
  const chart = svg("svg", {viewBox: "0 0 720 200", role: "img", "aria-label": "Objects by hour of day; the table below has the values"},
    ...hours.map((count, hour) => svg("rect", {x: 8+hour*29.5, y: 170-150*count/top, width: 23, height: 150*count/top, rx: 3, fill: "var(--one)"},
      svg("title", {}, `${hour}:00, ${count}`))),
    ...[0, 4, 8, 12, 16, 20].map(hour => svg("text", {x: 8+hour*29.5, y: 190}, `${hour}:00`)),
    svg("text", {x: 8, y: 14}, String(top)));
  const overlay = svg("svg", {viewBox: `0 0 ${heat.width} ${heat.height}`, preserveAspectRatio: "none", "aria-hidden": "true"},
    ...heat.cells.flatMap((row, y) => row.map((value, x) => value
      ? svg("rect", {x, y, width: 1, height: 1, fill: "#ff6a00", "fill-opacity": .15+.65*Math.sqrt(value/heat.peak)}) : null)));
  body.append(h("section", {class: "sheet"}, h("h2", {}, "Busiest hours, last 7 days"),
      total ? h("p", {class: "quiet"}, `${total} objects seen on ${days.size} day${days.size === 1 ? "" : "s"}. An object lost and found again counts twice.`)
        : h("p", {class: "quiet"}, "Nothing has been seen yet."),
      h("div", {class: "chart"}, chart),
      h("details", {}, h("summary", {}, "Table"), h("table", {}, h("tbody", {}, ...hours.map((count, hour) =>
        h("tr", {}, h("td", {}, `${hour}:00`), h("td", {class: "num"}, count))))))),
    h("section", {class: "sheet"}, h("h2", {}, "Where objects stood"),
      h("div", {class: "stage"}, h("img", {src: `/api/v1/cameras/${camera.id}/snapshot.jpg`, alt: `View from ${camera.name}`}), overlay)));
}
