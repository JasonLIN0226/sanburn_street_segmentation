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
export const modeLabel = (x) => ({ replay: "Offline replay", initial: "Initial", max: "MAX", self_review: "Self-review" })[x] || x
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
      ? "New York · Sheet 2" + (j.trial_label ? " · " + j.trial_label : "")
      : j.name
export const routeLabel = (j) => {
  if (j.mode === "replay") return "Offline replay"
  if (j.mode === "self_review") return "Self-review"
  if (j.route === "source_v21") return "Initial · V2.1 survey geometry"
  if (j.route === "source_v2") return "Initial · V2.0 source draft"
  const flow = j.route !== "compact" ? "staged" : j.events?.some((e) => e.kind === "sheet_memory") ? "survey and trace" : "joint"
  return modeLabel(j.mode) + " · " + flow
}

const risks = {
  boundary: "Boundary convention",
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
  if (item.kind === "uncertain" && item.description.length > 180) {
    const sentence = item.description.split(/[.;] /)[0]
    if (sentence.length > 180) return sentence.slice(0, 177).replace(/\s+\S*$/, "") + "…"
    if (sentence.length > 15) return sentence + "."
  }
  return item.description
}
export function selectCheck(index, scroll = false) {
  $$(".risk").forEach((row, i) => {
    const open = i === index
    row.classList.toggle("focused", open)
    row.querySelector(".check-body").hidden = !open
    row.querySelector("[data-open]").setAttribute("aria-expanded", String(open))
    if (open && scroll && window.innerWidth > 760) row.scrollIntoView({ block: "nearest" })
  })
}
export function renderInspector(job, tab, view, acks, canReview, changed) {
  if (view.showInferences) {
    view.showInferences = false
    view.draw()
  }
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
      '<div class="intro"><h3>Review</h3><span id="tally" aria-live="polite"></span></div><div class="track"><div id="bar"></div></div>' +
      (c.alerts.length
        ? c.alerts
            .map((a, i) => {
              const detail = description(a) !== a.description && a.kind === "uncertain"
              return (
                '<article class="risk" id="risk' +
                i +
                '">' +
                '<button data-open="' +
                i +
                '" aria-controls="check-' +
                i +
                '"><span class="number">' +
                (i + 1) +
                '</span><span class="name">' +
                esc(title(a)) +
                '</span><span class="chevron"></span></button>' +
                '<div class="check-body" id="check-' +
                i +
                '" hidden><p>' +
                esc(description(a)) +
                "</p>" +
                (detail
                  ? "<details><summary>Full evidence</summary><p>" +
                    esc(a.description) +
                    "</p></details>"
                  : "") +
                '<div class="check-actions">' +
                (a.box
                  ? '<button class="locate" data-focus="' +
                    i +
                    '" aria-label="Locate check ' +
                    (i + 1) +
                    '">' +
                    icon("focus") +
                    "Locate</button>"
                  : "") +
                '<label class="ack"><input type="checkbox" data-ack="' +
                i +
                '" ' +
                (frozen ? "disabled" : "") +
                ">Reviewed</label></div></div></article>"
              )
            })
            .join("")
        : '<p class="soft">No flags. Check the street network, junctions and building edges before approval.</p>')
    const next = () => c.alerts.findIndex((item) => !acks.has(item.id))
    selectCheck(Math.max(0, next()))
    $$("[data-open]").forEach(
      (button) =>
        (button.onclick = () => {
          const i = Number(button.dataset.open)
          selectCheck(button.getAttribute("aria-expanded") === "true" ? -1 : i, true)
        }),
    )
    $$("[data-ack]").forEach(
      (el) =>
        (el.onchange = () => {
          const item = c.alerts[el.dataset.ack]
          if (el.checked) acks.add(item.id)
          else acks.delete(item.id)
          changed()
          if (!el.checked) return
          const i = next()
          selectCheck(i, true)
          if (i < 0) {
            $("#note").focus()
            return
          }
          const target = c.alerts[i]
          if (target.box) view.onFocus(target)
          else {
            view.setTool("move")
            view.fit()
          }
          $("#risk" + i + " [data-open]").focus({ preventScroll: true })
        }),
    )
    $$("[data-focus]").forEach((el) => (el.onclick = () => view.onFocus(c.alerts[el.dataset.focus])))
  } else if (tab === "roads" && c) {
    const canInspect = job.revision === 1 && c.roads.some((r) => r.inferences?.length)
    const names = { junction: "junction", width: "missing side", frame: "sheet exit" }
    out.innerHTML =
      '<div class="intro"><h3>Road inventory</h3><span>' +
      c.roads.length +
      ' roads</span></div><p class="helptext">' +
      (job.revision > 1
        ? "Original evidence. The saved brush changes are in the mask."
        : "Select a road to inspect the source geometry, exits and continuity.") +
      "</p>" +
      (canInspect
        ? '<label class="ack inferred"><input type="checkbox" id="inferred">Show inferred spans in overlay</label>'
        : "") +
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
            (r.inferences?.length
              ? "<p>Inferred · " + [...new Set(r.inferences.map((s) => names[s.via]))].join(", ") + "</p>"
              : "") +
            (r.exits.length
              ? "<ul>" + r.exits.map((x) => "<li>" + esc(x.evidence) + "</li>").join("") + "</ul>"
              : "") +
            "</div>",
        )
        .join("")
    if (canInspect) {
      $("#inferred").onchange = (event) => {
        view.showInferences = event.target.checked
        if (view.showInferences) {
          view.setTool("move")
          view.setMode("overlay")
        }
        view.draw()
      }
    }
    $$("[data-road]").forEach(
      (b) =>
        (b.onclick = () => {
          view.setTool("move")
          view.focus(c.roads[b.dataset.road].box)
        }),
    )
  } else {
    const m = job.metrics
    const memory = job.events.findLast((e) => e.kind === "sheet_memory")?.data
    const start = job.events.findLastIndex((e) => e.kind === "geometry_check")
    const checks = start < 0 ? [] : job.events.slice(start)
    const redraws = checks.filter((e) => e.kind === "geometry_decision").map((e) => e.data)
    const focus = checks.findLast((e) => e.kind === "focus")?.data
    const accepted = (items) => items.filter((q) => q.outcome === "accepted").length + " / " + items.length
    out.innerHTML =
      '<div class="intro"><h3>Execution trace</h3><span>' +
      job.events.length +
      ' events</span></div><p class="helptext">' +
      esc(job.model || "Archived tool output") +
      " · " +
      esc(routeLabel(job)) +
      "</p>" +
      dl([
        ["Submission to draft", sec(m.to_draft_s)],
        ["Model calls", job.requests],
        ...(memory ? [
          memory.mode === "rules" ? ["Review checks", memory.checks] :
            memory.mode === "off" ? ["Memory", "Off"] :
            memory.mode === "facts" ? ["Survey clues / anchors", memory.with_clue + " / " + memory.landmarks] :
            [["evidence", "atlas"].includes(memory.mode) ? "Evidence anchors" : "Map notes", memory.landmarks],
          ...(["lean", "evidence", "facts", "atlas"].includes(memory.mode)
            ? [["Survey", m.survey_reused ? "Reused · same scan" : "Fresh"]]
            : []),
          ["Native close-ups", memory.closeups],
        ] : []),
        ["API estimate", usd(job.spent_usd)],
        ...(job.pending_usd ? [["Reserved", usd(job.pending_usd)]] : []),
      ]) +
      '<details class="trace-extra"><summary>Timing, tokens and receipts</summary>' +
      dl([
        ["Time in queue", sec(m.queue_s)],
        ["Rendering", sec(m.render_s)],
        ...(redraws.length ? [["Redrawn / flagged", accepted(redraws)]] : []),
        ...(focus ? [
          ["Local edits / checks", focus.items.length ? accepted(focus.items) : "No targets"],
          ["Local check time", sec(focus.seconds)],
        ] : []),
        ["Model time", sec(m.api_s)],
        ...(m.transport
          ? [
              ["Requested transport", job.transport === "websocket" ? "WebSocket" : "HTTP"],
              ["Outgoing JSON", (m.transport.attempted_json_bytes / 1e6).toFixed(2) + " MB"],
              ["Count requests", m.transport.count_requests],
              ...(m.transport.shape_probes
                ? [
                    ["Source views sent", m.transport.source_views],
                    ["Blank count probes", m.transport.shape_probes],
                  ]
                : []),
              ["Continuations / fallbacks", m.transport.continuations + " / " + m.transport.fallbacks],
            ]
          : []),
        ...(job.street_policy
          ? [["Street evidence", job.street_policy === "evidence" ? "Supported gaps" : "Solid edges"]]
          : []),
        ...(job.trim_overlap ? [["Tile overlap", "192 px"]] : []),
        ["Input / output tokens", num(m.input_tokens) + " / " + num(m.output_tokens)],
        ...(job.mode === "replay"
          ? []
          : [
              ["Cached input", m.input_tokens ? pct(m.cached_tokens / m.input_tokens) : "—"],
              ["Cache writes", num(m.cache_write_tokens)],
              ["Rejected arguments", m.rejected_tool_arguments],
              ["Repeated signatures", m.diagnostics.repeated_valid_inputs],
              ["Repair requests", m.diagnostics.repair_attempts],
              [
                "Repair estimate",
                m.diagnostics.repair_api_usd === null ? "Pending" : usd(m.diagnostics.repair_api_usd),
              ],
              [
                "Boundary",
                job.candidate?.boundary_info?.removed_px
                  ? "Inner bank"
                  : job.revision > 1
                    ? "Reviewed revision"
                    : "Ink center",
              ],
            ]),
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
      "</ol></details>"
  }
  changed()
}

export function metricsPanel(stats) {
  const age = (s) =>
    s == null
      ? "—"
      : s >= 86400
        ? (s / 86400).toFixed(1) + " d"
        : s >= 3600
          ? (s / 3600).toFixed(1) + " h"
          : s >= 60
            ? (s / 60).toFixed(1) + " m"
            : s.toFixed(0) + " s"
  const meta = stats.ledger
  const q = stats.scheduler
  const queue = []
  if (q) {
    queue.push(["Live slots", q.live_running + " of " + q.live_slots + " in use"])
    queue.push(["Live queue", q.live_waiting + " waiting" + (q.delayed ? " · " + q.delayed + " deferred" : "")])
    if (q.replay_active) queue.push(["Offline replays", q.replay_active + " queued or running"])
    if (q.circuit !== "closed") {
      const status = {
        open: "Paused for " + q.cooldown_s + " s",
        half_open: "Ready for one probe",
        probing: "Checking availability",
      }
      queue.push(["Provider", status[q.circuit] || "Check availability"])
    }
    if (q.degraded_in_review) queue.push(["Drafts with skipped checks", q.degraded_in_review])
  }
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
    (queue.length ? '<div id="dispatch">' + dl(queue) + "</div>" : "") +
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
    "<h3>Backlog and review</h3>" +
    table(["Workflow", "Oldest queue", "Oldest review", "Active time", "Edited area"], (m) => [
      age(m.oldest_waiting_s),
      age(m.oldest_review_s),
      age(m.mean_recorded_active_s),
      pct(m.mean_approved_edit_fraction),
    ]) +
    '<p class="helptext">Oldest review starts at the first draft. Active time averages recorded sessions on decided sheets. Edited area is the mean share of changed pixels across approved masks. Missing observations stay blank.</p>' +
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
