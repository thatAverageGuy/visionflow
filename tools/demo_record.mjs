// Record the running console (tools/demo_live.py) as timestamped frames, one folder per scene.
// Usage: PLAYWRIGHT=/path/to/node_modules/playwright node tools/demo_record.mjs [scene ...]
import {createRequire} from "node:module";
import {mkdirSync, rmSync, writeFileSync} from "node:fs";
const {chromium} = createRequire(import.meta.url)(process.env.PLAYWRIGHT || "playwright");
const base = process.env.CONSOLE || "http://127.0.0.1:8791", root = "local/demo-video/console";
const wanted = process.argv.slice(2);

const browser = await chromium.launch({executablePath: process.env.CHROME || undefined});
const page = await browser.newPage({viewport: {width: 1920, height: 1080}});
// The page is enlarged for legibility, and a drawn pointer stands in for the mouse. Nothing else is altered.
await page.addInitScript(() => addEventListener("DOMContentLoaded", () => {
  let zoom;
  const size = () => { zoom = location.hash === "#/cameras" ? 1.7 : 1.4; document.documentElement.style.zoom = zoom; };
  size(); addEventListener("hashchange", size);
  const dot = document.createElement("div");
  dot.popover = "manual";
  dot.style.cssText = "position:fixed;inset:auto;margin:0;border:0;padding:0;background:none;overflow:visible;pointer-events:none;width:26px;height:26px";
  dot.innerHTML = '<svg width="26" height="26" viewBox="0 0 24 24"><path d="M4 2l15 11-7 1-4 7z" fill="#111" stroke="#fff" stroke-width="1.6"/></svg>';
  document.body.append(dot); dot.showPopover();
  addEventListener("mousemove", e => { dot.style.left = `${e.clientX/zoom}px`; dot.style.top = `${e.clientY/zoom}px`; }, true);
  // Dialogs open above everything, so lift the pointer again.
  new MutationObserver(() => { dot.hidePopover(); dot.showPopover(); }).observe(document.body, {subtree: true, attributeFilter: ["open"]});
}));
const cdp = await page.context().newCDPSession(page);
let frames = null, folder = "";
cdp.on("Page.screencastFrame", ({data, metadata, sessionId}) => {
  cdp.send("Page.screencastFrameAck", {sessionId}).catch(() => {});
  if (!frames) return;
  const name = `${String(frames.length).padStart(5, "0")}.jpg`;
  writeFileSync(`${folder}/${name}`, Buffer.from(data, "base64"));
  frames.push([name, metadata.timestamp]);
});
await cdp.send("Page.startScreencast", {format: "jpeg", quality: 95, maxWidth: 1920, maxHeight: 1080});

const rest = ms => page.waitForTimeout(ms);
async function click(target) {
  const box = await target.boundingBox();
  await page.mouse.move(box.x+box.width/2, box.y+box.height/2, {steps: 30});
  await rest(250);
  await target.click();
}
/** Start the take as a vehicle pulls up at the signal, so the area count has something to show. */
async function vehicleWaiting() {
  let empty = 0;
  for (let i = 0; i < 90; i++) {
    const rows = await (await fetch(`${base}/api/v1/cameras`)).json();
    const inside = rows.find(c => c.name === "Riverside road").status.inside?.["Signal queue"];
    if (inside && empty >= 8) return;
    empty = inside ? 0 : empty+1;
    await rest(500);
  }
}
const scenes = {
  wall: ["#/cameras", async () => { await rest(6500); }, vehicleWaiting],
  camera: ["#/cameras", async () => {
    await rest(800); await click(page.getByRole("link", {name: "Riverside road"}).last()); await rest(6500);
  }, vehicleWaiting],
  evidence: ["#/cameras", async () => {
    await page.getByRole("link", {name: "Riverside road"}).last().click();
    await page.getByRole("button", {name: "Show evidence"}).nth(3).waitFor(); await rest(800);
    await click(page.getByRole("button", {name: "Show evidence"}).nth(3)); await rest(6000);
  }],
  alerts: ["#/alerts", async () => {
    await rest(1500); await click(page.getByRole("button", {name: "Show evidence"}).last()); await rest(4500);
  }],
  search: ["#/search", async () => {
    await rest(700);
    const words = page.getByPlaceholder("a red car");
    await click(words); await words.pressSequentially("a red car", {delay: 90});
    await click(page.getByRole("button", {name: "Search", exact: true})); await rest(1200);
    await page.mouse.move(1000, 800, {steps: 20});
    for (let i = 0; i < 20; i++) { await page.mouse.wheel(0, 14); await rest(30); }
    await rest(5000);
  }],
};
for (const [name, [hash, act, ready]] of Object.entries(scenes)) {
  if (wanted.length && !wanted.includes(name)) continue;
  await page.goto(`${base}/${hash}`); await page.reload(); await page.mouse.move(1500, 900); await rest(1800);
  await ready?.();
  folder = `${root}/${name}`; rmSync(folder, {recursive: true, force: true}); mkdirSync(folder, {recursive: true});
  frames = [];
  const started = Date.now()/1000;
  await page.mouse.move(1490, 890);
  await act();
  const ended = Date.now()/1000, kept = frames; frames = null;
  writeFileSync(`${folder}/frames.txt`, "ffconcat version 1.0\n"+kept.map(([file, at], i) =>
    `file ${file}\nduration ${Math.max(.001, (i+1 < kept.length ? kept[i+1][1] : ended)-(i ? at : Math.min(at, started))).toFixed(4)}`).join("\n")+"\n");
  console.log(name, kept.length, "frames", (ended-started).toFixed(1), "s");
}
await browser.close();
