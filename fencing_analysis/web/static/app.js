import { LOOKS, SCORED, clock, html, lineChart, marker, measureName, shareChart, svg, timeline, touchChart } from "./charts.js";

const page = document.getElementById("page");
const SCORERS = { left: "Left scored", right: "Right scored", both: "Both (double)", unknown: "Don't know" };
const SECONDS_BEFORE = 2;

async function api(path, options) {
  let response;
  try {
    response = await fetch(`/api/analyses${path}`, options);
  } catch {
    throw new Error("The website isn't answering. Check that its terminal window is still open.");
  }
  if (response.status === 204) return null;
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || "Something went wrong. Check the terminal window.");
  return body;
}

const send = (key, body) => api(`/${key}/run`, {
  method: "POST",
  ...(body && { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
});

function problem(error) {
  return html("div", { class: "card error", role: "alert" }, error.message);
}

// ---------------------------------------------------------------- Home

async function home() {
  const { analyses, example } = await api("");
  const message = html("div");
  const chooser = html("input", { type: "file", accept: "video/*,.mkv,.avi,.mts" });
  const drop = html("label", { class: "drop" }, chooser,
    html("h2", {}, "Drop a fencing video here"),
    html("span", { class: "button" }, "Choose a video"),
    html("p", { class: "muted small" }, "It works best when both fencers are filmed from the side. Videos stay on this computer."));
  const how = html("select", {},
    html("option", { value: "auto" }, "Find them for me, from the lights or the buzzer"),
    html("option", { value: "mark" }, "I'll mark them myself while watching"));
  const model = html("select", {},
    html("option", { value: "pose" }, "General body model (works on most videos)"),
    html("option", { value: "trained" }, "Model trained for the EPQ (broadcast footage)"));
  const delay = html("input", { type: "number", min: 0, max: 5, step: 0.05, value: 0 });
  const options = html("details", {}, html("summary", {}, "Options"),
    html("div", { class: "options" },
      html("label", {}, "Touches", how),
      html("label", {}, "Tracking model", model),
      html("label", {}, "Light delay in seconds", delay,
        html("span", { class: "muted small" }, "Broadcasters often show the on-screen lights slightly after the lamp by the piste. In the Bern match it was 0.2."))));
  const form = html("div", { class: "stack" }, drop, options, message);

  function upload(file) {
    const fill = html("i");
    const words = html("p", {}, "");
    const request = new XMLHttpRequest();
    const cancel = html("button", { type: "button", onclick: () => request.abort() }, "Cancel");
    const card = html("div", { class: "card stack" }, html("h2", {}, file.name), html("div", { class: "bar" }, fill),
      html("div", { class: "row between" }, words, cancel));
    form.replaceWith(card);
    const giveUp = (text) => {
      card.replaceWith(form);
      message.replaceChildren(...(text ? [problem(new Error(text))] : []));
      chooser.value = "";
    };
    request.upload.onprogress = ({ loaded, total }) => {
      fill.style.width = `${(100 * loaded) / total}%`;
      words.textContent = loaded < total ? `Adding the video: ${Math.floor((100 * loaded) / total)}%` : "Checking the video";
    };
    request.onload = () => {
      let body = {};
      try { body = JSON.parse(request.responseText); } catch { /* not from this website */ }
      if (request.status === 201) location.href = `/a/${body.id}`;
      else giveUp(body.error || "The video couldn't be added. Check the terminal window.");
    };
    request.onerror = () => giveUp("The video couldn't be added. Check that the terminal window is still open.");
    request.onabort = () => giveUp("");
    const query = new URLSearchParams({ name: file.name, touches: how.value, detector: model.value, light_delay: delay.value || 0 });
    request.open("POST", `/api/analyses?${query}`);
    request.setRequestHeader("Content-Type", "application/octet-stream");
    request.send(file);
  }
  chooser.addEventListener("change", () => chooser.files[0] && upload(chooser.files[0]));
  for (const kind of ["dragover", "dragleave", "drop"]) {
    drop.addEventListener(kind, (event) => {
      event.preventDefault();
      drop.classList.toggle("over", kind === "dragover");
      if (kind === "drop" && event.dataTransfer.files[0]) upload(event.dataTransfer.files[0]);
    });
  }

  const states = { queued: "Waiting to start", running: "Being analysed", done: "Ready", needs_touches: "Needs you to mark the touches", failed: "Didn't work", stopped: "Stopped" };
  const entries = analyses.map((item) => html("div", {},
    html("div", {}, html("a", { href: `/a/${item.id}` }, item.name),
      html("div", { class: "muted small" }, `${clock(item.duration)} long, added ${new Date(item.created * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" })}`)),
    html("div", { class: "row" }, html("span", { class: "muted small" }, states[item.state]), deleteButton(item, home))));
  if (example) {
    entries.push(html("div", {}, html("div", {}, html("a", { href: "/a/example" }, "World Cup semi-final, Bern 2024"),
      html("div", { class: "muted small" }, "An example you can look at now")), html("span", { class: "muted small" }, "Ready")));
  }
  page.replaceChildren(
    html("div", { class: "stack" }, html("h1", {}, "See how both fencers moved before every touch"),
      html("p", { class: "muted" }, "Add a match video. You get each touch as a slow-motion clip, with hand speed, foot speed and distance for the two seconds before it.")),
    form, html("section", { class: "card" }, html("h2", {}, "Your videos"), html("div", { class: "list" }, entries)));
}

function deleteButton(item, after) {
  // The second click confirms, so nothing is lost by accident.
  const button = html("button", { class: "quiet", type: "button", "aria-label": `Delete ${item.name}` }, "Delete");
  let armed = false;
  button.addEventListener("click", async () => {
    if (!armed) {
      armed = true;
      button.textContent = "Delete video and results?";
      setTimeout(() => { armed = false; button.textContent = "Delete"; }, 4000);
      return;
    }
    await api(`/${item.id}`, { method: "DELETE" });
    after();
  });
  return button;
}

// ---------------------------------------------------------------- One video

async function analysis(key) {
  const state = await api(`/${key}`);
  document.title = `${state.name} · Fencing video analysis`;
  if (location.pathname.endsWith("/touches") && !["queued", "running"].includes(state.state)) return editor(state);
  if (state.state === "done") return results(state, await api(`/${key}/results`));
  if (state.state === "needs_touches") return editor(state);
  if (state.state === "failed" || state.state === "stopped") return failed(state);
  return waiting(state);
}

function waiting(state) {
  const fill = html("i"), bar = html("div", { class: "bar" }, fill), step = html("h2", { role: "status" }), share = html("span", { class: "muted" });
  page.replaceChildren(html("h1", {}, state.name),
    html("div", { class: "card stack" }, html("div", { class: "row between" }, step, share), bar,
      html("p", { class: "muted small" }, "A 17-minute match took about 6 minutes on a 4-core computer. You can leave this page and come back, but keep the terminal window open."),
      html("div", {}, deleteButton(state, () => { location.href = "/"; }))));
  function show(now) {
    step.textContent = now.step || "Starting";
    const known = now.progress > 0;
    bar.classList.toggle("unknown", !known);
    fill.style.width = known ? `${100 * now.progress}%` : "";
    share.textContent = known ? `${Math.floor(100 * now.progress)}%` : "";
  }
  show(state);
  const timer = setInterval(async () => {
    try {
      const now = await api(`/${state.id}`);
      if (["queued", "running"].includes(now.state)) return show(now);
      clearInterval(timer);
      if (location.pathname.endsWith("/touches")) history.replaceState(null, "", `/a/${state.id}`);
      analysis(state.id);
    } catch (error) {
      clearInterval(timer);
      page.append(problem(error));
    }
  }, 1000);
}

function failed(state) {
  const again = html("button", { class: "main", type: "button", onclick: async () => { await send(state.id); analysis(state.id); } }, "Try again");
  page.replaceChildren(html("h1", {}, state.name),
    html("div", { class: "card error stack" }, html("h2", {}, state.state === "stopped" ? "The analysis was interrupted" : "The analysis didn't work"),
      html("p", {}, state.message),
      html("div", { class: "row" }, again, html("a", { class: "button", href: `/a/${state.id}/touches` }, "Mark the touches myself"),
        deleteButton(state, () => { location.href = "/"; }))));
}

// ---------------------------------------------------------------- Results

const has = (value) => value != null;
const Side = { left: "Left", right: "Right" };

function describe(row) {
  const facts = [];
  if (row.moved_first === "together") facts.push("Both fencers started their main action at about the same time.");
  else if (row.moved_first === "neither") facts.push("Neither fencer made a fast attacking movement in the last second.");
  else if (Side[row.moved_first]) {
    facts.push(has(row.head_start)
      ? `${Side[row.moved_first]} moved first, ${row.head_start.toFixed(2)} s before the opponent.`
      : `${Side[row.moved_first]} attacked, and the opponent made no fast movement forward.`);
  } else facts.push("It isn't clear who moved first.");
  if (has(row.distance_1s_before) && has(row.distance_at_touch)) {
    facts.push(`They were ${row.distance_1s_before.toFixed(1)} body heights apart one second before, and ${row.distance_at_touch.toFixed(1)} at the touch.`);
  }
  if (Side[row.advancing]) facts.push(`Overall, play was moving forward for the ${row.advancing} fencer.`);
  return facts;
}

function results(state, data) {
  const { touches, summary, tracks } = data;
  const rows = Object.fromEntries(summary.map((row) => [row.touch, row]));
  const count = (...kinds) => touches.filter((touch) => kinds.includes(touch.scorer)).length;
  const unknown = count("unknown"), example = state.id === "example";
  const duration = state.duration ?? touches.at(-1).seconds * 1.03;
  const known = unknown < touches.length;

  const lamps = { left: html("i"), right: html("i") };
  const line = timeline({ touches, duration, onChoose: choose });
  const doubles = count("both");
  const board = html("section", { class: "box", "aria-label": "Score" },
    html("div", { class: "score" },
      html("div", { class: "side left" }, lamps.left, html("span", { class: "digits" }, known ? count("left", "both") : "–")),
      html("div", { class: "middle" }, html("div", {}, `${touches.length} ${touches.length === 1 ? "touch" : "touches"} found`),
        html("div", {}, known ? `${doubles} ${doubles === 1 ? "double" : "doubles"}${unknown ? `, ${unknown} with no known scorer` : ""}` : "scorers unknown")),
      html("div", { class: "side right" }, html("span", { class: "digits" }, known ? count("right", "both") : "–"), lamps.right)),
    line.node);

  const notes = [];
  if (!example && state.touch_source === "found") {
    notes.push(html("div", { class: "note row between" },
      html("span", {}, unknown === touches.length
        ? "Check the touches: some may be missing or wrong. It also can't tell who scored in this video, so add that to compare the fencers."
        : "Check the touches against the real score, because some may be missing or wrong."),
      html("a", { class: "button", href: `/a/${state.id}/touches` }, "Check touches")));
  }

  const detail = html("section", { class: "card stack", id: "touch" });
  let current = null;
  function choose(number, scroll = true) {
    const touch = touches.find((item) => item.touch === number) ?? touches[0];
    current = touch.touch;
    line.choose(current);
    for (const side of ["left", "right"]) lamps[side].classList.toggle("on", [side, "both"].includes(touch.scorer));
    history.replaceState(null, "", `#touch-${current}`);
    for (const row of page.querySelectorAll("tr[data-touch]")) row.classList.toggle("chosen", Number(row.dataset.touch) === current);
    detail.replaceChildren(...touchDetail(touch, rows[current], tracks[current], data, example, (step) => {
      const next = touches[touches.indexOf(touch) + step];
      return next && (() => choose(next.touch, false));
    }));
    if (scroll) detail.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  const perTouch = (part) => summary.map((row) => ({ touch: row.touch, scorer: row.scorer, left: row[`left_${part}_mean_speed`], right: row[`right_${part}_mean_speed`] }));
  const markers = (side, words) => html("span", { class: "key" }, svg("svg", { viewBox: "0 0 22 12" }, marker(side, 11, 6, true)), words);
  const sections = [board, ...notes, detail];
  if (touches.length > 1) {
    sections.push(html("section", { class: "card stack" }, html("h2", {}, "Average speed in every touch"),
      html("div", { class: "row small muted" }, markers("left", "Left fencer"), markers("right", "Right fencer"), html("span", {}, known ? "Filled markers scored. Speeds are in body heights per second." : "Speeds are in body heights per second.")),
      html("div", { class: "two" }, touchChart({ title: "Hand", rows: perTouch("hand"), onChoose: choose }), touchChart({ title: "Front foot", rows: perTouch("foot"), onChoose: choose }))));
  }
  sections.push(...patterns(data), everyMeasure(summary, touches, choose));
  page.replaceChildren(
    html("div", { class: "row between" }, html("h1", {}, state.name),
      html("div", { class: "row" }, !example && html("a", { class: "button", href: `/a/${state.id}/touches` }, "Correct touches"),
        html("a", { class: "button", href: `/api/analyses/${state.id}/download` }, "Download results"))),
    ...sections);
  choose(Number(location.hash.replace("#touch-", "")) || touches[0].touch, false);
}

function touchDetail(touch, row, track, data, example, go) {
  const title = `Touch ${touch.touch}: ${SCORED[touch.scorer]}`;
  const step = (words, move) => html("button", { type: "button", disabled: !move, onclick: move || (() => {}) }, words);
  const head = html("div", { class: "row between" },
    html("div", {}, html("h2", {}, title), html("span", { class: "muted small" }, `At ${touch.time} in the video`)),
    html("div", { class: "row" }, step("Previous", go(-1)), step("Next", go(1))));
  if (!track) return [head, html("p", {}, "Nothing could be measured before this touch.")];

  // All three charts and the clip share one moment in time.
  let charts = [], clip = null;
  const point = (seconds, from) => {
    for (const chart of charts) chart.point(seconds);
    if (clip && from !== clip && clip.readyState) {
      clip.pause();
      clip.currentTime = Math.min(clip.duration, Math.max(0, (seconds - track.times[0]) * 2));
    }
  };
  const pair = (part) => ["left", "right"].map((side) => ({ look: LOOKS[side], values: track[`${side}_${part}`] }));
  // The same scale for every touch, so that they can be compared.
  const highest = (...names) => Math.max(1, ...Object.values(data.tracks).flatMap((one) => names.flatMap((name) => (one[name] ?? []).filter(has)))) * 1.03;
  const starts = ["left", "right"].filter((side) => has(row[`${side}_start`])).map((side) => ({ look: LOOKS[side], time: row[`${side}_start`] }));
  const chart = (name, series, top) => lineChart({ title: name, times: track.times, series, top, starts, onPoint: point });
  charts = [
    chart("Hand speed (body heights per second)", pair("hand"), highest("left_hand", "right_hand")),
    chart("Front foot speed (body heights per second)", pair("foot"), highest("left_foot", "right_foot")),
    chart("Distance between the fencers (body heights)", [{ look: LOOKS.gap, values: track.distance }], highest("distance")),
  ];
  if (touch.clip) {
    clip = html("video", { src: touch.clip, controls: true, muted: true, playsinline: true, preload: "auto", "aria-label": `Half-speed clip of touch ${touch.touch}` });
    const follow = () => {
      point(track.times[0] + clip.currentTime / 2, clip);
      if (!clip.paused && !clip.ended) requestAnimationFrame(follow);
    };
    clip.addEventListener("play", follow);
    clip.addEventListener("ended", () => point(0, clip));
  }
  const cell = (value) => html("td", {}, has(value) ? value.toFixed(2) : "–");
  const measure = (name, field) => html("tr", {}, html("td", {}, name), cell(row[`left_${field}`]), cell(row[`right_${field}`]));
  const numbers = html("div", { class: "scroll" }, html("table", {},
    html("thead", {}, html("tr", {}, html("th", {}, ""), html("th", {}, "Left"), html("th", {}, "Right"))),
    html("tbody", {}, measure("Hand, average speed", "hand_mean_speed"), measure("Hand, fastest forward", "hand_peak_forward_speed"),
      measure("Foot, average speed", "foot_mean_speed"), measure("Foot, fastest forward", "foot_peak_forward_speed"))));
  const words = html("div", { class: "stack" },
    clip, clip && html("p", { class: "muted small" }, "Half speed. Move along a graph to step through the clip."),
    example && html("p", { class: "muted small" }, "The example has no clips, because the match is broadcast footage. Your own videos will."),
    data.poorly_seen.includes(touch.touch) && html("p", { class: "note small" }, "A fencer was out of view or hard to follow here, so treat these numbers with care."),
    html("ul", { class: "facts" }, describe(row).map((fact) => html("li", {}, fact))), numbers);
  const graphs = html("div", { class: "stack" }, charts.map((one) => one.node),
    html("p", { class: "muted small" }, `${starts.length ? "Thin vertical lines show when each fencer's main action started. " : ""}Gaps mean it wasn't measured. For someone 1.80 m tall, 1 body height per second is 1.8 m/s.`));
  return [head, html("div", { class: "touch" }, words, graphs)];
}

function patterns(data) {
  const single = data.single_touches;
  if (!single) return [];
  const unlikely = data.comparison.filter((row) => row.touches && row.p_value < 0.05);
  const verdict = unlikely.length
    ? `${unlikely.map((row) => measureName(row.measure)).join(", ")}: further from 50% than chance usually gives. With eight measures compared, one can still look important by luck.`
    : "Nothing here stands out from chance. One match is usually too few touches to show a clear link.";
  const out = [html("section", { class: "card stack" }, html("h2", {}, "Did the faster fencer score?"), html("p", {}, verdict),
    shareChart(data.comparison),
    html("p", { class: "muted small" }, "For each measure, how often the fencer who was ahead got the touch. Double touches are left out. Bars show the 95% range: if one crosses 50%, it could just be chance."))];
  if (data.average.length) {
    const times = [...new Set(data.average.map((row) => row.moment))].sort((a, b) => a - b);
    const top = Math.max(1, ...data.average.map((row) => row.median ?? 0)) * 1.05;
    const charts = ["hand", "foot"].map((part) => lineChart({
      title: part === "hand" ? "Hand" : "Front foot", times, top, onPoint: (seconds) => charts.forEach((one) => one.point(seconds)),
      series: ["scorer", "opponent"].map((role) => {
        const found = new Map(data.average.filter((row) => row.part === part && row.role === role).map((row) => [row.moment, row.median]));
        return { look: LOOKS[role], values: times.map((time) => found.get(time) ?? null) };
      }),
    }));
    out.push(html("section", { class: "card stack" }, html("h2", {}, "Usual speed before a touch"),
      html("p", { class: "muted small" }, `The middle speed of ${single} single touches at each moment, in body heights per second.`),
      html("div", { class: "two" }, charts.map((one) => one.node))));
  }
  return out;
}

function everyMeasure(summary, touches, choose) {
  const columns = [["Left hand", "left_hand_mean_speed"], ["Right hand", "right_hand_mean_speed"], ["Left foot", "left_foot_mean_speed"], ["Right foot", "right_foot_mean_speed"],
    ["Distance 1 s before", "distance_1s_before"], ["Distance at touch", "distance_at_touch"], ["Fastest closing", "peak_closing_speed"]];
  const body = summary.map((row, i) => html("tr", { "data-touch": row.touch },
    html("td", {}, html("a", { href: `#touch-${row.touch}`, onclick: (event) => { event.preventDefault(); choose(row.touch); } }, `${row.touch}, at ${clock(touches[i].seconds)}`)),
    html("td", {}, row.scorer), html("td", {}, row.moved_first), columns.map(([, field]) => html("td", {}, has(row[field]) ? row[field].toFixed(2) : "–"))));
  return html("details", { class: "card" }, html("summary", {}, "Table of every touch"),
    html("div", { class: "scroll" }, html("table", {}, html("thead", {}, html("tr", {}, ["Touch", "Scorer", "Moved first", ...columns.map(([name]) => name)].map((name) => html("th", {}, name)))),
      html("tbody", {}, body))),
    html("p", { class: "muted small" }, "Hand and foot are average speeds in body heights per second. The download has more measures."));
}

// ---------------------------------------------------------------- Marking and correcting touches

function readTime(text) {
  const parts = text.trim().split(":");
  if (!parts.every((part, i) => (i === parts.length - 1 ? /^\d+(\.\d+)?$/ : /^\d+$/).test(part)) || parts.length > 3) return null;
  return parts.reduce((sum, part) => sum * 60 + Number(part), 0);
}

function editor(state) {
  let touches = state.touches.map(({ seconds, scorer }) => ({ seconds, scorer }));
  const first = !state.has_results;
  const player = html("video", { src: `/api/analyses/${state.id}/video`, controls: true, playsinline: true, preload: "auto" });
  const unplayable = html("p", { class: "note small", hidden: true }, "This browser can't play this type of video, but it can still be analysed. Watch it in another app and type the times here.");
  player.addEventListener("error", () => {
    unplayable.hidden = false;
    player.hidden = nudges.hidden = true;
    addButton.textContent = "Add a touch";
  });
  const nudge = (seconds, words) => html("button", { type: "button", onclick: () => { player.pause(); player.currentTime = Math.max(0, player.currentTime + seconds); } }, words);
  const nudges = html("div", { class: "row" }, nudge(-1, "Back 1 s"), nudge(-0.04, "Back a little"), nudge(0.04, "Forward a little"));
  const addButton = html("button", { class: "main", type: "button", onclick: add }, "Add a touch here");
  const list = html("div"), message = html("div"), total = html("h2");
  const save = html("button", { class: "main", type: "button", onclick: submit }, first ? "Analyse these touches" : "Save and update results");

  function draw(added) {
    touches.sort((a, b) => a.seconds - b.seconds);
    total.textContent = `${touches.length} ${touches.length === 1 ? "touch" : "touches"}`;
    save.disabled = !touches.length;
    list.replaceChildren(...touches.map((touch, i) => {
      const time = html("input", { type: "text", value: clock(touch.seconds, 2), "aria-label": `Time of touch ${i + 1}` });
      time.addEventListener("change", () => {
        const seconds = readTime(time.value);
        const good = seconds != null && seconds >= 0.5 && seconds <= state.duration;
        time.classList.toggle("bad", !good);
        touch.bad = !good;
        if (good && Math.abs(seconds - touch.seconds) > 0.005) { touch.seconds = seconds; draw(); }
      });
      const scorer = html("select", { "aria-label": `Scorer of touch ${i + 1}`, onchange: () => { touch.scorer = scorer.value; } },
        Object.entries(SCORERS).map(([value, words]) => html("option", { value, selected: value === touch.scorer }, words)));
      const row = html("div", { class: "edit" },
        html("button", { type: "button", "aria-label": `Watch touch ${i + 1}`, onclick: () => { player.currentTime = Math.max(0, touch.seconds - SECONDS_BEFORE); player.play(); } }, "Watch"),
        time, scorer,
        html("button", { class: "quiet", type: "button", "aria-label": `Remove touch ${i + 1}`, onclick: () => { touches.splice(touches.indexOf(touch), 1); draw(); } }, "Remove"));
      if (touch === added) requestAnimationFrame(() => { row.scrollIntoView({ block: "nearest" }); (player.hidden ? time : scorer).focus(); });
      return row;
    }));
    if (!touches.length) list.append(html("p", { class: "muted" }, "None yet. Play the video, pause when a touch lands, and add it."));
  }
  function add() {
    player.pause();
    const seconds = Math.min(state.duration, Math.max(0.5, Math.round(player.currentTime * 1000) / 1000));
    const same = touches.find((touch) => Math.abs(touch.seconds - seconds) < 0.005);
    if (same) return draw(same);
    const touch = { seconds, scorer: "unknown" };
    touches.push(touch);
    draw(touch);
  }
  async function submit() {
    if (touches.some((touch) => touch.bad)) {
      return message.replaceChildren(problem(new Error("Fix the time outlined in red. Write it like 1:23.5, within the length of the video.")));
    }
    save.disabled = true;
    try {
      await send(state.id, { touches: touches.map(({ seconds, scorer }) => ({ seconds, scorer })) });
      location.href = `/a/${state.id}`;
    } catch (error) {
      save.disabled = false;
      message.replaceChildren(problem(error));
    }
  }
  const why = state.state !== "needs_touches" ? "Remove anything that wasn't a touch, add any that are missing, and say who scored. Only new touches have to be tracked again, so this is quick."
    : state.message === "marking" ? "Play the video and add each touch when it lands."
    : "No scoring lights or buzzer could be found in this video. Play it and add each touch when it lands.";
  page.replaceChildren(
    html("div", { class: "stack" }, html("h1", {}, first ? `Mark the touches in ${state.name}` : `Correct the touches in ${state.name}`), html("p", { class: "muted" }, why)),
    html("div", { class: "editor" },
      html("div", { class: "player stack" }, player, unplayable,
        html("div", { class: "row" }, addButton, nudges)),
      html("div", { class: "card stack" }, total, list, message,
        html("div", { class: "row" }, save, !first && html("a", { class: "button", href: `/a/${state.id}` }, "Cancel")))));
  draw();
}

const key = location.pathname.match(/^\/a\/([^/]+)/)?.[1];
(key ? analysis(key) : home()).catch((error) => page.replaceChildren(problem(error)));
