import { esc, sec, usd, num } from "./review.js"

const evidence = [
  ["单图实测", "One sheet", "observed"],
  ["离线验证", "Offline", "offline"],
  ["部分证据", "Partial", "incomplete"],
  ["缺少证据", "Missing", "missing"],
]
const label = new Map(evidence.map(([cn, name, code]) => [cn, { name, code }]))
const $ = (selector) => document.querySelector("#evals " + selector)
const fixed = (v, n = 4) => (v === null ? "—" : Number(v).toFixed(n))
function armTable(data) {
  const grade = (v, min) =>
    '<td class="' + (v === null ? "" : v + 1e-12 < min ? "below" : "within") + '">' + fixed(v) + "</td>"
  const lines = [...data.arms, data.followup].map((a, i) => {
    const q = i
      ? grade(a.iou, data.thresholds.iou) + grade(a.bf5, data.thresholds.bf5)
      : "<td>" + fixed(a.iou) + "</td><td>" + fixed(a.bf5) + "</td>"
    return (
      "<tr><td>" +
      esc(a.name) +
      "</td>" +
      q +
      "<td>" +
      esc(a.calls) +
      "</td><td>" +
      usd(a.usd) +
      "</td><td>" +
      sec(a.seconds) +
      (i ? "" : " *") +
      "</td></tr>"
    )
  })
  return (
    '<table aria-label="Matched draft comparison"><thead><tr><th>Version</th><th>Street IoU</th><th>BF1 · 5 px</th><th>Calls</th><th>API estimate</th><th>Time</th></tr></thead><tbody>' +
    lines.join("") +
    "</tbody></table>"
  )
}
function item(row) {
  const info = label.get(row.status)
  const head =
    '<span class="ev-name"><code>' +
    esc(row.id) +
    "</code><b>" +
    esc(row.metric) +
    '</b></span><span class="ev-mark ' +
    info.code +
    '">' +
    info.name +
    "</span>"
  const vals = row.readings
    .map(
      (v, i) => '<span class="ev-value" data-version="A0' + (i + 1) + '">' + esc(v ?? "—") + "</span>",
    )
    .join("")
  const details = [
    ["定义", row.definition_zh],
    ["适用样本", row.population],
    ["判读", row.decision_zh],
    ["本次证据", row.note],
    ["方法来源", "docs/industry.md  ·  " + row.source],
  ]
  return (
    '<details class="ev-row" data-code="' +
    esc(row.id) +
    '"><summary class="ev-grid">' +
    head +
    vals +
    '</summary><dl lang="zh-CN">' +
    details.map(([k, v]) => "<dt>" + k + "</dt><dd>" + esc(v) + "</dd>").join("") +
    "</dl></details>"
  )
}
function reviewSummary(data, locate) {
  const radius = $("#ev-radius")
  const meta = data.review
  radius.replaceChildren(...meta.radii_px.map((t) => new Option(t + " px", t)))
  radius.value = String(meta.default_px)
  const pct = (x) => (x == null ? "—" : (x * 100).toFixed(2) + "%")
  function update() {
    const links = $("#ev-targets")
    links.hidden = !locate
    links.replaceChildren()
    if (locate) {
      const caption = document.createElement("span")
      caption.textContent = "Locate on A03"
      links.append(caption)
      data.navigation.windows.forEach((window, i) => {
        const b = document.createElement("button")
        b.className = "bordered"
        b.textContent = "Area " + (i + 1) + " · " + num(window.pixels[radius.value]) + " px"
        b.title = "Fixed 15 px discovery window · area at the selected radius"
        b.onclick = () => locate(i)
        links.append(b)
      })
    }
    const arm = locate ? data.arms.at(-1) : data.followup
    const old = data.arms[0].review[radius.value]
    const current = arm.review[radius.value]
    const metric = (name, value, detail) =>
      "<div><span>" +
      esc(name) +
      "</span><strong>" +
      esc(value) +
      "</strong><p>" +
      esc(detail) +
      "</p></div>"
    $("#ev-review").innerHTML =
      '<div class="headline"><span>' +
      esc(arm.name) +
      " · First draft</span><span>" +
      usd(arm.usd) +
      " · " +
      sec(arm.seconds) +
      "</span></div>" +
      '<div class="review-kpis">' +
      metric(
        "Review candidates",
        num(current.patch_count) + " regions",
        num(current.patch_fp_count) + " extra · " + num(current.patch_fn_count) + " missing",
      ) +
      metric("Street IoU", pct(arm.iou), "Exact overlap") +
      metric("Boundary F1", pct(current.boundary_f1), "Within " + radius.value + " px") +
      '</div><p class="baseline">Archive · ' +
      num(old.patch_count) +
      " regions · " +
      pct(data.arms[0].iou) +
      " IoU · " +
      pct(old.boundary_f1) +
      " boundary F1</p>"
    $("#ev-outside").textContent =
      "Pixels beyond " +
      radius.value +
      " px from the opposite street mask · " +
      num(current.outside_px) +
      " total (" +
      num(current.outside_fp_px) +
      " extra, " +
      num(current.outside_fn_px) +
      " missing). Archive · " +
      num(old.outside_px) +
      "."
  }
  radius.onchange = update
  update()
}
function streetTable(rows, labels, hits) {
  const percent = (v) => fixed(v * 100, 3) + "%"
  return (
    '<table aria-label="Sol interior checks"><thead><tr><th>Draft</th>' +
    '<th>Missing</th><th>Extra</th><th>' + hits + '</th><th>API</th><th>Time</th>' +
    '</tr></thead><tbody>' +
    Object.entries(labels).map(([key, name]) => {
      const r = rows[key]
      const values = [
        name, percent(r.miss), percent(r.extra), r.hits + " / " + r.sites,
        usd(r.usd), fixed(r.seconds, 1) + " s",
      ]
      return "<tr>" + values.map((v) => "<td>" + esc(v) + "</td>").join("") + "</tr>"
    }).join("") + "</tbody></table>"
  )
}

export function showEvaluation(data, locate) {
  $("#street-results").innerHTML = streetTable(
    data.rules, {off: "No memory", rules: "Review rules"}, "Buildings"
  )
  const labels = {
    old: "A03.8.1",
    tiles: "Tiles only",
    blind: "Same views, no notes",
    memo: "A04 with notes",
  }
  $("#prior-results").innerHTML = streetTable(data.interior, labels, "At risk")
  reviewSummary(data, locate)
  const rows = data.metrics
  const dates = $("#ev-date")
  dates.textContent = "DEVELOPMENT   /   " + data.date
  $("#ev-total").textContent = usd(data.spend + data.followup.usd) + " across " + (data.versions.length + 1) + " runs"
  $("#ev-table").innerHTML = armTable(data)
  $("#ev-gate").textContent =
    "Original pilot at 5 px   ·   IoU ≥ " +
    fixed(data.thresholds.iou, 5) +
    "   /   BF1 ≥ " +
    fixed(data.thresholds.bf5, 5) +
    "   ·   Release blocked. Tolerance changes affect review only."
  const groups = [...new Set(rows.map((t) => t.dimension))].sort()
  const group = $("#ev-group")
  group.replaceChildren(new Option("All dimensions", ""), ...groups.map((x) => new Option(x, x)))
  const search = $("#ev-query")
  search.value = ""
  const bar = $("#ev-status")
  const list = $("#ev-rows")
  let status = ""
  function filter() {
    const key = search.value.trim().toLowerCase()
    const matching = rows.filter(
      (r) =>
        (!status || status === r.status) &&
        (!group.value || group.value === r.dimension) &&
        [r.id, r.metric, r.dimension, r.note, r.definition_zh, r.decision_zh, r.population, r.source]
          .join(" ")
          .toLowerCase()
          .includes(key),
    )
    $("#ev-result").textContent = matching.length + " of " + rows.length + " metrics"
    list.innerHTML =
      matching.map(item).join("") ||
      '<p class="soft empty-ev">No matching metrics. Clear your search or filters.</p>'
    for (const row of list.querySelectorAll("details")) {
      row.ontoggle = () => {
        if (!row.open || !row.isConnected) return
        const scroller = $("#ev-scroll")
        const parent = scroller.getBoundingClientRect()
        const box = row.getBoundingClientRect()
        const margin = $("#ev-labels").offsetHeight + 1
        if (box.bottom > parent.bottom || box.top < parent.top + margin)
          scroller.scrollTop += box.top - parent.top - margin
      }
    }
    bar
      .querySelectorAll("button")
      .forEach((el) => el.setAttribute("aria-pressed", String(el.dataset.value === status)))
    $("#ev-clear").disabled = !(status || group.value || key)
    $("#ev-scroll").scrollTop = 0
  }
  bar.replaceChildren()
  for (const [cn, caption] of [["", "All"], ...evidence]) {
    const button = document.createElement("button")
    button.dataset.value = cn
    button.textContent = caption + " " + rows.filter((t) => !cn || t.status === cn).length
    button.onclick = () => {
      status = cn
      filter()
    }
    bar.append(button)
  }
  $("#ev-labels").innerHTML =
    "<span>Metric</span><span>Evidence</span>" +
    data.versions.map((x) => "<span>" + esc(x) + "</span>").join("")
  $("#ev-clear").onclick = () => {
    search.value = ""
    status = ""
    group.value = ""
    filter()
  }
  search.oninput = group.onchange = filter
  filter()
}
