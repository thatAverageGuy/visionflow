import {api, arrow, arrowIcon, h, say, send, svg, whenText} from "/lib.js";

const percent = value => value == null ? "–" : `${Math.round(value*100)}%`;

/** Blind labelling: the video has no overlays, and the system's count is never shown here. */
export async function labeller(view, id) {
  const job = await api(`jobs/${id}`);
  const video = h("video", {src: `/api/v1/assets/${job.video_id}/review.mp4`, controls: true, preload: "auto", tabindex: 0});
  const actions = job.config.gates.flatMap(gate => ["negative_to_positive", "positive_to_negative"].map(direction => ({gate, direction, ...arrow(gate, direction)})));
  const labels = [], list = h("div"), total = h("strong", {class: "num"}, "0");
  const reviewer = h("select", {}, h("option", {value: "person"}, "A person"), h("option", {value: "ai"}, "An AI"));
  const mark = action => {
    labels.push({line: action.gate.name, direction: action.direction, time: Math.round(video.currentTime*1000)/1000, word: action.word});
    labels.sort((a, b) => a.time-b.time); show();
    video.focus({preventScroll: true});  // otherwise Space would press the button again
  };
  const show = () => {
    total.textContent = labels.length;
    list.replaceChildren(...labels.map(label => h("div", {class: "title"}, h("button", {class: "button small", onclick: () => { video.currentTime = label.time; video.pause(); }}, `${label.time.toFixed(2)} s`),
      h("span", {}, `${label.line}, ${label.word}`), h("button", {class: "button small", "aria-label": `Remove mark at ${label.time.toFixed(2)} seconds`, onclick: () => { labels.splice(labels.indexOf(label), 1); show(); }}, "Remove"))));
  };
  const picture = h("div", {class: "stage"}, video);
  const source = (await api("assets?limit=200")).find(a => a.id === job.video_id);
  // Lines are stored in source pixels, so the overlay uses the source size.
  const {width, height} = source.metadata;
  const layer = svg("svg", {viewBox: `0 0 ${width} ${height}`, "aria-hidden": "true"}, ...job.config.gates.map(g => svg("line", {
    x1: g.start[0], y1: g.start[1], x2: g.end[0], y2: g.end[1], stroke: "#f5bd16", "stroke-width": width/240})));
  layer.style.pointerEvents = "none";
  video.style.aspectRatio = `${width} / ${height}`;
  video.onerror = () => say("The recording couldn't be loaded. Reload the page to try again.", true);
  picture.append(layer);
  const onkey = event => {
    if (!video.isConnected) return removeEventListener("keydown", onkey);
    if (/INPUT|SELECT|TEXTAREA/.test(event.target.tagName)) return;
    const action = actions[Number(event.key)-1];
    if (action) { event.preventDefault(); mark(action); }
    else if (event.key === " " && !event.target.closest("button, a, summary")) { event.preventDefault(); if (video.paused) video.play(); else video.pause(); }
    else if (event.key === "ArrowLeft" || event.key === "ArrowRight") { event.preventDefault(); video.pause(); video.currentTime += event.key === "ArrowLeft" ? -.2 : .2; }
  };
  addEventListener("keydown", onkey);
  const speed = h("select", {onchange: () => { video.playbackRate = Number(speed.value); }}, ...[[.5, "Half speed"], [1, "Normal"], [2, "Double speed"]].map(([v, t]) => h("option", {value: v}, t)));
  speed.value = "1";
  view.replaceChildren(h("div", {class: "head"}, h("h1", {}, `Mark crossings: ${job.config.camera}`)),
    h("p", {}, "Press the matching key at the moment something crosses the yellow line. Mark every crossing, up to the point where you stop watching."),
    h("div", {class: "split"}, h("div", {}, picture, h("p"), h("div", {class: "pair"}, h("label", {}, "Playback", speed), h("label", {}, "Who is marking", reviewer))),
      h("div", {}, h("section", {class: "sheet"}, h("div", {class: "keys"}, ...actions.map((a, i) => h("button", {class: "button key", onclick: () => mark(a)}, h("kbd", {}, i+1), arrowIcon(a.angle), `${a.gate.name}, ${a.word}`))),
        h("p"), h("p", {class: "hint"}, "Space plays and pauses. Left and right arrows step back and forward.")),
        h("section", {class: "sheet"}, h("div", {class: "title"}, h("h2", {}, "Marked"), total), list, h("p"), h("button", {class: "button main", onclick: async () => {
          const end = Math.max(video.currentTime, ...labels.map(l => l.time));
          if (!(end > 0)) return say("Watch some of the recording first.", true);
          try {
            const result = await send("POST", `jobs/${id}/assessments`, {reviewer: reviewer.value, end, labels: labels.map(({line, direction, time}) => ({line, direction, time}))});
            location.hash = `#/accuracy/report/${result.id}`;
          } catch (error) { say(error.message, true); }
        }}, "Compare up to here")))));
}

function bar(rate) {
  if (rate.value == null) return h("span", {class: "quiet"}, "no data");
  const range = h("i"), dot = h("b");
  range.style.left = `${rate.low*100}%`; range.style.width = `${(rate.high-rate.low)*100}%`; dot.style.left = `${rate.value*100}%`;
  return h("div", {}, h("span", {class: "num"}, `${percent(rate.value)}, likely ${percent(rate.low)} to ${percent(rate.high)}`), h("div", {class: "range", "aria-hidden": "true"}, range, dot));
}

export async function reportView(view, id) {
  const row = (await api("assessments")).find(r => r.id === id);
  if (!row) throw new Error("This report doesn't exist.");
  const job = await api(`jobs/${row.job}`), {report} = row, clip = h("video", {src: `/api/v1/assets/${job.video_id}/review.mp4`, controls: true, preload: "metadata"});
  const word = (line, direction) => { const gate = job.config.gates.find(g => g.name === line); return gate ? arrow(gate, direction).word : ""; };
  const miss = (items, title, none) => h("section", {class: "sheet"}, h("h2", {}, `${title} (${items.length})`), items.length ? h("div", {class: "actions"}, ...items.slice(0, 60).map(e => h("button", {class: "button small", onclick: () => {
    clip.currentTime = Math.max(0, e.time-1.5); clip.play(); clip.scrollIntoView({block: "center"});
  }}, `${e.time.toFixed(1)} s, ${e.line}, ${word(e.line, e.direction)}`))) : h("p", {class: "quiet"}, none));
  view.replaceChildren(h("div", {class: "head"}, h("h1", {}, `Accuracy of ${row.camera}`)),
    h("section", {class: "sheet"}, h("p", {class: "verdict"}, report.verdict[0].toUpperCase()+report.verdict.slice(1)), h("p", {}, report.summary),
      h("p", {class: "quiet"}, `Marked by ${report.reviewer === "ai" ? "an AI, not checked by a person" : "a person"}, ${whenText(row.created)}, over ${Math.round(report.reviewed_seconds)} seconds of video.`)),
    ...(report.setup || []).map(w => h("div", {class: `notice ${w.severity === "high" ? "bad" : ""}`}, w.message)),
    h("section", {class: "sheet scroll"}, h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Line"), h("th", {class: "num"}, "You marked"), h("th", {class: "num"}, "VisionFlow counted"), h("th", {}, "Real crossings it found"), h("th", {}, "Its counts that were real"))),
      h("tbody", {}, ...[...report.by_line_and_direction, {...report.overall, line: "All lines"}].map(r => h("tr", {}, h("td", {}, r.direction ? `${r.line}, ${word(r.line, r.direction)}` : h("strong", {}, r.line)),
        h("td", {class: "num"}, r.truth), h("td", {class: "num"}, r.predicted), h("td", {}, bar(r.recall)), h("td", {}, bar(r.precision))))))),
    h("div", {class: "split"}, h("div", {}, clip), h("div", {}, miss(report.missed, "Missed", "It missed nothing you marked."), miss(report.extra, "Counted but not marked", "No extra counts."))));
}
