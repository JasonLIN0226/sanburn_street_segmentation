import { icon } from "./icons.js"
const $ = (s) => document.querySelector(s)
const $$ = (s) => document.querySelectorAll(s)
export const esc = (value) =>
  String(value).replace(
    /[<>&'"]/g,
    (c) => ({ "<": "&lt;", ">": "&gt;", "&": "&amp;", "'": "&#39;", '"': "&quot;" })[c],
  )
export const num = (n) => Number(n).toLocaleString("en-US")
export const usd = (x) => (x == null ? "—" : "$" + Number(x).toFixed(x > 0 && x < 1 ? 4 : 2))
export const sec = (x) => (x == null ? "—" : Number(x).toFixed(2) + " s")
export const pct = (x) => (x == null ? "—" : (100 * x).toFixed(1) + "%")
export const modeLabel = (x) => ({ replay: "Offline replay", initial: "Initial", max: "MAX" })[x] || x
export const stateLabel = (x) =>
  ({
    review: "In review",
    needs_check: "Check charge",
    running: "Running",
    queued: "Queued",
    failed: "Failed",
    approved: "Approved",
    rejected: "Rejected",
    cancelled: "Cancelled",
  })[x] || x
export const badge = (x) => '<span class="badge ' + esc(x) + '">' + esc(stateLabel(x)) + "</span>"
export const time = (x) => new Date(1000 * x).toLocaleTimeString("en-GB", { hour12: false })
export const dl = (rows) =>
  "<dl>" + rows.map(([k, v]) => "<dt>" + esc(k) + "</dt><dd>" + esc(v) + "</dd>").join("") + "</dl>"
export const fact = (k, v) => "<div><small>" + esc(k) + "</small>" + esc(v) + "</div>"
export const sheetName = (j) =>
  j.name === "Camden · 1885 · 16"
    ? "Camden, NJ · Sheet 16"
    : j.name === "NEW_YORK_2"
      ? "New York · Sheet 2"
      : j.name
export const routeLabel = (j) =>
  j.mode === "replay"
    ? "Offline replay"
    : modeLabel(j.mode) + " · " + (j.route === "compact" ? "joint" : "staged")

const risks = {
  junction: "Junction continuity",
  uncertain: "Unresolved feature",
  empty: "Empty street mask",
  ink: "Weak ink boundary",
  edited: "Human correction",
  extent: "Large street extent",
  exit: "Sheet exit",
  review: "Visual review",
  escalation: "Agent escalation",
}
const title = (a) => {
  if (a.kind === "junction") return risks.junction
  if (a.kind === "uncertain" && a.label)
    return human(a.label)
      .replace(/([a-z])(\d+)/gi, "$1 $2")
      .replace(/^(Block \d+) /, "$1 · ")
  return risks[a.kind] || a.kind
}
const human = (s) => s.replace(/[-_]+/g, " ").replace(/\b[a-z]/g, (c) => c.toUpperCase())
function description(item) {
  if (item.kind === "junction")
    return "Check the open space between " + human(item.description).split(" / ").join(" and ") + "."
  if (item.kind === "ink")
    return (
      "Inspect " +
      human(item.description).replace(/([a-z])(\d+)/gi, "$1 $2") +
      ". " +
      Math.round(item.unsupported * 100) +
      "% of the sampled edge has weak ink support."
    )
  if (item.kind === "uncertain" && item.description.length > 96) {
    const sentence = item.description.split(/[.;] /)[0]
    if (sentence.length > 96) return sentence.slice(0, 93).replace(/\s+\S*$/, "") + "…"
    if (sentence.length > 15) return sentence + "."
  }
  return item.description
}
export function renderInspector(job, tab, view, acks, canReview, changed) {
  const c = job.candidate
  const out = $("#contents")
  const frozen = job.state !== "review" || !canReview
  $("#nchecks").textContent = c?.alerts.length ?? ""
  $("#nroads").textContent = c?.roads.length ?? ""
  $$("[data-tab]").forEach((b) => {
    b.disabled = !c && b.dataset.tab !== "trace"
    b.classList.toggle("active", b.dataset.tab === tab)
    b.setAttribute("aria-pressed", String(b.dataset.tab === tab))
  })
  out.scrollTop = 0
  if (tab === "checks" && c) {
    out.innerHTML =
      '<div class="intro"><h3>Review checklist</h3><span id="tally"></span></div><div class="track"><div id="bar"></div></div>' +
      '<p class="helptext">' +
      (frozen
        ? "Checks associated with this version."
        : "Inspect each flagged area before signing off. Use the target icon to locate mapped checks.") +
      "</p>" +
      (c.alerts.length
        ? c.alerts
            .map((a, i) => {
              const detail = description(a) !== a.description && a.kind === "uncertain"
              return (
                '<article class="risk" id="risk' +
                i +
                '"><div class="row"><span class="number">' +
                (i + 1) +
                '</span><div class="name">' +
                esc(title(a)) +
                "</div>" +
                (a.box
                  ? '<button class="icon" data-focus="' +
                    i +
                    '" title="Locate on map" aria-label="Locate check ' +
                    (i + 1) +
                    '">' +
                    icon("focus") +
                    "</button>"
                  : "") +
                "</div><p>" +
                esc(description(a)) +
                "</p>" +
                (detail
                  ? "<details><summary>Source evidence</summary><p>" +
                    esc(a.description) +
                    "</p></details>"
                  : "") +
                '<label class="ack"><input type="checkbox" data-ack="' +
                i +
                '" ' +
                (frozen ? "disabled" : "") +
                ">Reviewed</label></article>"
              )
            })
            .join("")
        : '<p class="soft">No flags were raised. Verify the full sheet, including corners and exits, before approval.</p>')
    $$("[data-ack]").forEach(
      (el) =>
        (el.onchange = () => {
          const item = c.alerts[el.dataset.ack]
          if (el.checked) acks.add(item.id)
          else acks.delete(item.id)
          changed()
        }),
    )
    $$("[data-focus]").forEach((el) => (el.onclick = () => view.onFocus(c.alerts[el.dataset.focus])))
  } else if (tab === "roads" && c) {
    out.innerHTML =
      '<div class="intro"><h3>Road inventory</h3><span>' +
      c.roads.length +
      ' roads</span></div><p class="helptext">' +
      (job.revision > 1
        ? "Original evidence. The saved brush changes are in the mask."
        : "Select a road to inspect the source geometry, exits and continuity.") +
      "</p>" +
      c.roads
        .map(
          (r, i) =>
            '<div class="road"><button data-road="' +
            i +
            '">' +
            esc(r.name) +
            icon("focus") +
            "</button><p>" +
            esc(r.evidence) +
            "</p><p>" +
            esc(r.continuation) +
            "</p>" +
            (r.exits.length
              ? "<ul>" + r.exits.map((x) => "<li>" + esc(x.evidence) + "</li>").join("") + "</ul>"
              : "") +
            "</div>",
        )
        .join("")
    $$("[data-road]").forEach(
      (b) =>
        (b.onclick = () => {
          view.setTool("move")
          view.focus(c.roads[b.dataset.road].box)
        }),
    )
  } else {
    const m = job.metrics
    out.innerHTML =
      '<div class="intro"><h3>Execution trace</h3><span>' +
      job.events.length +
      ' events</span></div><p class="helptext">' +
      esc(job.model || "Archived tool output") +
      " · " +
      esc(routeLabel(job)) +
      "</p>" +
      dl([
        ["Time in queue", sec(m.queue_s)],
        ["Submission to draft", sec(m.to_draft_s)],
        ["Rendering", sec(m.render_s)],
        ["Model calls", job.requests],
        ["Model time", sec(m.api_s)],
        ["Input / output tokens", num(m.input_tokens) + " / " + num(m.output_tokens)],
        ["API estimate", usd(job.spent_usd)],
        ["Reserved", usd(job.pending_usd)],
        ["Workflow", job.workflow.slice(0, 12)],
        ["Source", job.source.slice(0, 12)],
      ]) +
      '<ol class="trace">' +
      job.events
        .map(
          (x) =>
            "<li><details><summary>" +
            esc(human(x.data.stage || x.kind)) +
            "<small>" +
            time(x.at) +
            "</small></summary><p>" +
            esc(x.who) +
            "</p><pre>" +
            esc(JSON.stringify(x.data, null, 2)) +
            "</pre></details></li>",
        )
        .join("") +
      "</ol>"
  }
  changed()
}

export function metricsPanel(stats) {
  const meta = stats.ledger
  const rows = Object.entries(stats.by_mode)
  const table = (heads, fn) =>
    "<table><thead><tr>" +
    heads.map((h) => "<th>" + h + "</th>").join("") +
    "</tr></thead><tbody>" +
    rows
      .map(
        ([k, m]) =>
          "<tr><td>" +
          modeLabel(k) +
          "</td>" +
          fn(m)
            .map((v) => "<td>" + esc(v) + "</td>")
            .join("") +
          "</tr>",
      )
      .join("") +
    "</tbody></table>"
  return (
    dl([
      ["Estimated API spend", usd(meta.spent_usd)],
      ["Held for requests", usd(meta.pending_usd)],
      ["Remaining budget", usd(meta.available_usd) + " of " + usd(meta.budget_usd)],
    ]) +
    '<div class="track"><div style="width:' +
    Math.min(100, (100 * (meta.spent_usd + meta.pending_usd)) / Math.max(0.000001, meta.budget_usd)) +
    '%"></div></div>' +
    "<h3>Delivery funnel</h3>" +
    table(["Workflow", "Total", "Drafts", "Review", "Approved"], (m) => [
      m.submitted,
      m.drafts,
      m.states.review || 0,
      m.approved,
    ]) +
    '<p class="helptext">All submissions, including failed and cancelled jobs. A draft has passed file checks and still needs human review.</p>' +
    "<h3>Quality of service</h3>" +
    table(["Workflow", "Draft rate", "First pass", "P95 draft", "API / sign-off"], (m) => [
      pct(m.completion),
      pct(m.first_pass_acceptance),
      sec(m.to_draft_s.p95),
      usd(m.api_per_accepted_usd),
    ]) +
    '<p class="helptext">Draft rate includes closed failures and cancellations. First pass means approved without edits among decided sheets. P95 needs 30 drafts. Unit cost needs a closed group with at least one approval. Amounts use token estimates.</p>' +
    '<h3>Version breakdown</h3><div class="version-table"><table><thead><tr><th>Workflow</th><th>Build</th><th>Drafts</th><th>API estimate</th></tr></thead><tbody>' +
    stats.by_version
      .map(
        (r) =>
          "<tr><td>" +
          esc(routeLabel(r)) +
          "</td><td>" +
          esc(r.workflow.slice(0, 8)) +
          "</td><td>" +
          r.drafts +
          " / " +
          r.submitted +
          "</td><td>" +
          usd(r.api_estimate_usd) +
          "</td></tr>",
      )
      .join("") +
    "</tbody></table></div>" +
    '<p class="soft">Mask agreement needs a separate, frozen human reference. Use <code>streetops evaluate</code> for IoU, boundary F1 and connectivity checks.</p>'
  )
}
