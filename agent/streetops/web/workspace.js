import { showEvaluation } from "./evals.js"
import { icons, icon } from "./icons.js"
import { MapView } from "./map.js"
import {
  esc,
  usd,
  sec,
  pct,
  num,
  modeLabel,
  routeLabel,
  stateLabel,
  sheetName,
  badge,
  renderInspector,
  selectCheck,
  metricsPanel,
  fact,
} from "./review.js"

const $ = (s) => document.querySelector(s)
const $$ = (s) => document.querySelectorAll(s)
let token = "",
  me,
  stats,
  job,
  queue = [],
  tab = "checks",
  acks = new Set(),
  noteRequested = false
let busy = false,
  timer,
  toastTimer,
  epoch = 0,
  lastEvent = 0,
  elapsed = 0
const operator = () => ["admin", "operator"].includes(me?.role)
const reviewer = () => ["admin", "reviewer"].includes(me?.role)
const running = (state) => ["queued", "running"].includes(state)
const selected = () => location.hash.slice(1)
const jobUrl = () => "/api/jobs/" + job.id
const dirty = () =>
  (view.comparing && view.editable) || view.strokes.length || $("#note").value.trim().length
function notify(message) {
  const dialog = $("dialog[open]")
  if (dialog) {
    let toast = dialog.querySelector(".toast-inline")
    if (!toast) toast = dialog.appendChild(document.createElement("div"))
    toast.className = "toast-inline"
    toast.textContent = message
    return
  }
  const t = $("#toast")
  t.textContent = message
  t.hidden = false
  clearTimeout(toastTimer)
  toastTimer = setTimeout(() => (t.hidden = true), 4500)
}
function activity() {
  if (
    !job ||
    job.state !== "review" ||
    !reviewer() ||
    document.hidden ||
    document.querySelector("dialog[open]") ||
    busy
  ) {
    lastEvent = 0
    return
  }
  const now = performance.now()
  if (lastEvent && now - lastEvent < 30000) elapsed += now - lastEvent
  lastEvent = now
}
document.addEventListener("visibilitychange", () => (lastEvent = 0))
window.addEventListener("blur", () => (lastEvent = 0))
;["pointerdown", "input", "wheel", "keydown"].forEach((type) =>
  document.addEventListener(type, activity, { capture: true, passive: true }),
)
function modal(id) {
  const el = $(id)
  el.querySelector(".toast-inline")?.remove()
  if (!el.open) el.showModal()
  lastEvent = 0
}
function confirmAction(title, body, verb) {
  $("#confirm-title").textContent = title
  $("#confirm-body").textContent = body
  $("#confirm-yes").textContent = verb
  const d = $("#confirm-dialog")
  d.returnValue = ""
  modal("#confirm-dialog")
  return new Promise((resolve) => {
    d.onclose = () => resolve(d.returnValue === "yes")
    $("#confirm-no").onclick = () => d.close("no")
    $("#confirm-yes").onclick = () => d.close("yes")
  })
}
async function api(path, options = {}) {
  const method = options.method || "GET"
  const headers = new Headers(options.headers)
  if (token) headers.set("Authorization", "Bearer " + token)
  if (method !== "GET") headers.set("X-StreetOps", "1")
  if (options.json) {
    headers.set("Content-Type", "application/json")
    options.body = JSON.stringify(options.json)
    delete options.json
  }
  const r = await fetch(path, {
    ...options,
    method,
    headers,
    cache: "no-store",
    redirect: "error",
    credentials: "omit",
  })
  if (r.status === 401) {
    token = ""
    modal("#login")
    throw Error("A valid workspace token is required.")
  }
  if (!r.ok) {
    let msg = "Request failed (" + r.status + ")."
    try {
      msg = (await r.json()).detail || msg
    } catch {}
    throw Error(msg)
  }
  return options.binary ? r.blob() : r.json()
}
async function fetchBitmap(path, signal) {
  const blob = await api(path, { signal, binary: true })
  return createImageBitmap(blob)
}
const view = new MapView({ fetchBitmap, notify, changed, activity, focus })
function focus(a) {
  if (!job || !a.box) return
  if (tab !== "checks") {
    tab = "checks"
    panel()
  }
  view.setTool("move")
  view.setMode("overlay")
  view.focus(a.box, a.id)
  const i = job.candidate.alerts.indexOf(a)
  selectCheck(i, true)
  if (window.innerWidth <= 760) $("#board").scrollIntoView({ block: "center" })
}
function changed() {
  if (!job) return
  const c = job.candidate,
    edited = view.strokes.length > 0 || (view.comparing && view.editable)
  const prior = view.rev !== job.revision
  const note = $("#note").value.trim()
  const current = job.state === "review" && reviewer() && !prior
  $("#edit-toggle").hidden = !c || !current || !!view.comparing
  $("#edit-toggle").disabled = busy || !view.source || view.failed
  if (!c || !current || view.comparing) view.showTools(false)
  $("#self-review").hidden = !(operator() && me.live && job.mode === "initial" &&
    job.state === "review" && job.revision === 1 && c?.tiles <= 12)
  $("#self-review").disabled = busy || !!dirty() || acks.size > 0
  $("#review-parent").hidden = !c?.parent_job
  $("#review-parent").disabled = busy
  $("#undo").disabled = busy || !view.strokes.length
  $("#boundary").hidden = !c?.has_ink_center || job.revision !== 1
  $("#signoff").hidden = !current || !c
  $("#readOnly").hidden = !!(current && c) || !c
  if (!c) return
  const all = c.alerts.length === acks.size
  const showForm = all || edited || noteRequested || !!note
  $("#decision-form").hidden = !showForm
  $("#add-note").hidden = all || edited || !!note
  $("#add-note").setAttribute("aria-expanded", String(showForm))
  $("#add-note").textContent = showForm ? "Close note" : "Add a note or reject"
  const ready = !!view.source && !view.failed && !view.loading && !busy
  $("#boundary").textContent = view.comparing ? "Return to inner bank" : "Compare ink center"
  $("#boundary").setAttribute("aria-pressed", String(!!view.comparing))
  $("#boundary").disabled = !ready || !!view.strokes.length
  $("#approve").disabled = !(current && all && ready && note && !edited)
  $("#approve").title = !all
    ? "Acknowledge each check first"
    : !note
      ? "Enter a review note"
      : "Approve the current mask"
  $("#reject").disabled = !current || busy || !note || edited
  $("#reject").title = "Enter a note to reject this revision"
  $("#save").disabled = !(current && note && ready && view.native && edited)
  $("#actions").hidden = edited
  $("#editing").hidden = !edited
  $("#reason").textContent = view.comparing
    ? "Reason for choosing ink center"
    : edited
      ? "Reason for edit"
      : "Review note"
  $("#edits").hidden = !edited
  $("#edits").textContent = view.comparing
    ? "Viewing ink center · Save to adopt this boundary as a new revision."
    : view.strokes.length +
      " unsaved stroke" +
      (view.strokes.length === 1 ? "" : "s") +
      " · Save to review exact pixels."
  $("#version").hidden = job.revision < 2
  $("#version").disabled = !!edited || busy
  $("#version").textContent = prior
    ? "Viewing v1 · Return to v" + job.revision
    : "Viewing v" + job.revision + " · Compare v1"
  if ($("#tally")) {
    $("#tally").textContent = acks.size + " of " + c.alerts.length + " reviewed"
    $("#bar").style.width = (all ? 100 : (100 * acks.size) / c.alerts.length) + "%"
    $$("[data-ack]").forEach((b) => {
      const i = Number(b.dataset.ack)
      b.disabled = !current || busy || edited || !ready
      b.checked = acks.has(c.alerts[i].id)
      const risk = $("#risk" + i)
      risk.classList.toggle("done", b.checked)
      risk.querySelector(".number").innerHTML = b.checked ? icon("check") : String(i + 1)
    })
  }
  if (prior)
    $("#readOnly").textContent =
      "Viewing the original draft. Return to the latest revision to review or edit."
  else if (job.decision) {
    $("#readOnly").innerHTML =
      "<strong>" +
      esc(stateLabel(job.state)) +
      " · " +
      esc(job.decision.reviewer) +
      "</strong><p>" +
      esc(job.decision.note) +
      "</p>"
  } else $("#readOnly").textContent = "Only a reviewer can change or approve this draft."
}
function panel() {
  $("#sheet-details").open = false
  $("#back-checks").hidden = tab === "checks" || !job?.candidate
  renderInspector(job, tab, view, acks, reviewer(), changed)
}
function working() {
  const j = job
  const stage = {
    submitted: "Waiting for a worker",
    backoff: "Waiting to resume",
    validate: "Verifying source",
    observe: "Reading the map",
    plan: "Tracing roads",
    render: "Fitting road boundaries",
    visual_review: "Reviewing candidate",
    verify: "Checking outputs",
  }
  $("#progress").textContent = running(j.state)
    ? stage[j.stage] || stateLabel(j.state)
    : stateLabel(j.state)
  const wait = j.scheduling
  const pause = {
    rate_limit: "Rate limit",
    count_unavailable: "Token count unavailable",
    circuit: "Provider paused",
  }
  const reason = wait?.retry_in_s > 0
    ? (pause[wait.reason] || "Deferred") + " · eligible in " + wait.retry_in_s + "s"
    : wait?.reason === "circuit"
      ? "Checking provider availability"
      : wait?.reason === "capacity" ? "All live slots are busy" : ""
  $("#progress-body").textContent =
    j.error || reason ||
    (running(j.state)
      ? modeLabel(j.mode) + " · " + j.requests + " model requests"
      : "This job is closed.")
  const button = $("#control")
  button.hidden =
    !operator() || j.state === "needs_check" || (!running(j.state) && j.mode !== "replay" && !me.live)
  button.textContent = running(j.state) ? "Cancel job" : "Retry job"
  button.disabled = busy
}
async function display(data, change = true, preserve = false) {
  const before = job
  job = data
  $("#empty").hidden = true
  $("#workspace").hidden = false
  if (change) {
    $("#note").value = ""
    noteRequested = false
    acks = new Set(job.decision?.acknowledged || [])
    if (!preserve) {
      elapsed = 0
      lastEvent = 0
    }
  }
  $("#sheet").textContent = sheetName(job)
  $("#sheet").title = job.name
  $("#rev-label").textContent = job.candidate ? "v" + job.revision : ""
  $("#status").className = "badge " + job.state
  $("#status").textContent = stateLabel(job.state)
  document.title = sheetName(job) + " · StreetOps"
  $("#download").hidden = $("#download").disabled = job.state !== "approved"
  $("#download").title = job.state !== "approved" ? "Approval required" : "Download approved ZIP"
  $("#origin").textContent = routeLabel(job)
  $("#size").innerHTML = icon("grid") + num(job.width) + " × " + num(job.height) + " px"
  const c = job.candidate
  $("#facts").innerHTML = c
    ? fact("Revision", "v" + job.revision) +
      fact("Source tiles", c.tiles) +
      fact("Street area", pct(c.street_pixels / (job.width * job.height))) +
      fact("API estimate", usd(job.spent_usd))
    : ""
  if (c?.self_review) {
    $("#facts").innerHTML += fact("Added areas", c.self_review.accepted + " of " + c.self_review.proposals) +
      fact("Added pixels", num(c.self_review.added_px))
  }
  $("#machine").textContent = job.ready
    ? "Draft in " + sec(job.metrics.to_draft_s)
    : "Attempt " + job.attempt
  $("#working").hidden = !!c
  $("#version").hidden = !c || job.revision < 2
  $("#boundary").hidden = true
  if (c) {
    if (change || !before?.candidate) tab = "checks"
    panel()
    if (change || !before?.candidate || before.revision !== job.revision) {
      await view.show(job, job.state === "review" && reviewer(), job.revision, preserve)
    }
    changed()
  } else {
    view.clear()
    working()
    tab = "trace"
    panel()
  }
}
async function refreshList(all = false) {
  let page = await api("/api/jobs"),
    items = page.jobs
  while (all && page.more) {
    page = await api("/api/jobs?offset=" + items.length)
    items.push(...page.jobs)
  }
  queue = items
  $("#count").textContent = queue.length + (page.more ? "+" : "")
}
async function refreshStats() {
  stats = await api("/api/summary")
  $("#spent").textContent = usd(stats.ledger.spent_usd)
  $("#numbers").innerHTML = metricsPanel(stats)
}
function poll(id, generation) {
  clearTimeout(timer)
  if (!running(job.state)) return
  timer = setTimeout(async () => {
    if (epoch !== generation) return
    try {
      const data = await api("/api/jobs/" + id)
      if (epoch !== generation) return
      await display(data, false)
      await refreshStats()
      poll(id, generation)
    } catch (e) {
      notify(e.message)
      if (epoch === generation) timer = setTimeout(() => poll(id, generation), 3500)
    }
  }, 1350)
}
async function openJob(id, preserve = false) {
  if (!/^[0-9a-f]{32}$/.test(id)) throw Error("Unknown sheet")
  const gen = ++epoch
  clearTimeout(timer)
  const data = await api("/api/jobs/" + id)
  if (gen !== epoch) return
  history.replaceState(null, "", "#" + id)
  await display(data, true, preserve)
  if (gen === epoch) poll(id, gen)
}
async function moveTo(id) {
  if (busy) return
  if (
    dirty() &&
    !(await confirmAction(
      "Leave this sheet?",
      "Unsaved strokes and review notes will be discarded.",
      "Discard",
    ))
  )
    return
  $("#drawer").close()
  await openJob(id)
}
function list() {
  const q = $("#search").value.toLowerCase()
  $("#jobs").innerHTML =
    queue
      .filter((j) =>
        [j.name, sheetName(j), stateLabel(j.state), routeLabel(j), j.workflow]
          .join(" ")
          .toLowerCase()
          .includes(q),
      )
      .map(
        (j) =>
          '<button class="job ' +
          (job?.id === j.id ? "active" : "") +
          '" data-id="' +
          esc(j.id) +
          '"><div><strong>' +
          esc(sheetName(j)) +
          "</strong><small>" +
          esc(routeLabel(j)) +
          " · " +
          new Date(j.created * 1000).toLocaleString("en-US", {
            month: "short",
            day: "numeric",
            hour: "numeric",
            minute: "2-digit",
          }) +
          "</small></div>" +
          badge(j.state) +
          "</button>",
      )
      .join("") || '<p class="soft">No matching sheets</p>'
  $$("[data-id]").forEach((b) => (b.onclick = guarded(() => moveTo(b.dataset.id))))
}
function guarded(fn) {
  return async (e) => {
    try {
      await fn(e)
    } catch (err) {
      notify(err.message || "Request failed")
    }
  }
}
async function once(fn) {
  if (busy) return
  busy = true
  $("#board").inert = true
  $("#note").disabled = true
  changed()
  try {
    await fn()
  } finally {
    busy = false
    $("#board").inert = false
    $("#note").disabled = false
    changed()
  }
}
async function demo() {
  if (!operator() || busy) return
  if (
    dirty() &&
    !(await confirmAction(
      "Leave this sheet?",
      "Unsaved strokes and notes will be discarded.",
      "Discard",
    ))
  )
    return
  await once(async () => {
    const r = await api("/api/demo", {
      method: "POST",
      headers: { "Idempotency-Key": crypto.randomUUID() },
    })
    $("#drawer").close()
    await refreshList()
    await openJob(r.id)
  })
}
async function writeRevision(action) {
  if (busy || job?.state !== "review" || !reviewer()) return
  const save = action === "edit",
    approve = action === "approve"
  const verb = save ? "Save" : approve ? "Approve" : "Reject"
  const id = job.id,
    url = jobUrl()
  const revision = job.revision,
    mask_sha256 = job.candidate.mask_sha256
  const note = $("#note").value.trim()
  if (!note) return
  const message = save
    ? "The current draft stays in the history. Review the changed pixels before approval."
    : approve
      ? "This releases revision " +
        revision +
        " for export with your review note. The decision is final."
      : "This closes the job without a release. The decision is final."
  if (!(await confirmAction(verb + (save ? " a new revision?" : " this sheet?"), message, verb))) return
  if (id !== job.id || revision !== job.revision) return
  await once(async () => {
    const body = save
      ? view.comparing
        ? { use_ink_center: true, reason: note }
        : { strokes: view.strokes, reason: note }
      : {
          action,
          note,
          acknowledged: [...acks],
          active_seconds: elapsed >= 1000 ? Math.min(86400, Math.round(elapsed / 1000)) : null,
        }
    await api(url + (save ? "/corrections" : "/decisions"), {
      method: "POST",
      json: { revision, mask_sha256, ...body },
    })
    await openJob(id, true)
    await refreshStats()
    notify(
      save
        ? "Revision saved. Review the updated mask."
        : approve
          ? "Sheet approved. Export is ready."
          : "Sheet rejected.",
    )
  })
}
function workflow() {
  const f = $("#new-job").elements
  const live = f.mode.value !== "replay"
  $("#offline-fields").hidden = live
  $("#live-fields").hidden = !live
  f.replay.required = !live
  f.replay.disabled = live
  f.confirm.checked = false
  for (const field of [f.confirm, f.cap_usd]) {
    field.disabled = !live
    field.required = live
  }
  f.cap_usd.max = String(me.job_cap_usd)
  f.cap_usd.value = String(me.job_cap_usd)
}
async function submit(e) {
  e.preventDefault()
  const form = e.target
  if (busy || !operator()) return
  await once(async () => {
    const r = await api("/api/jobs", {
      method: "POST",
      body: new FormData(form),
      headers: { "Idempotency-Key": form.dataset.key },
    })
    $("#upload").close()
    await refreshList()
    await openJob(r.id)
    await refreshStats()
  })
}
async function boot() {
  try {
    me = await api("/api/session")
    $("#login").close()
    $("#submit").hidden = $("#demo").hidden = !operator()
    $("#budget").hidden = !me.live
    $("#role").textContent =
      "Signed in as " +
      me.actor +
      " · " +
      me.role +
      " · " +
      (me.live ? "Live inference enabled" : "Offline only") +
      " · workflow " +
      me.workflow.slice(0, 12)
    $$("#workflow option").forEach((el) => (el.disabled = el.value !== "replay" && !me.live))
    workflow()
    await Promise.all([refreshList(), refreshStats()])
    if (queue.length) {
      const id = selected()
      if (id && /^[0-9a-f]{32}$/.test(id)) {
        try {
          await openJob(id)
          return
        } catch {
          notify("Previous sheet unavailable. Opening the latest sheet.")
        }
      }
      await openJob(queue[0].id)
    } else {
      $("#welcome").textContent = "Review a historical map"
      $("#welcome-body").textContent = operator()
        ? "Trace, inspect and sign off street masks. Try a real archived sheet offline."
        : "Waiting for an operator to add a sheet."
      $("#welcome-demo").hidden = !operator()
    }
  } catch (e) {
    if (!$("#login").open || $("#credentials input").value) notify(e.message)
    $("#welcome").textContent = "Workspace unavailable"
    $("#welcome-body").textContent = "Check your connection and access token."
  }
}
icons()
$$("[data-close]").forEach((b) => (b.onclick = () => b.closest("dialog").close()))
$("#credentials").onsubmit = async (e) => {
  e.preventDefault()
  token = e.target.elements.token.value.trim()
  await boot()
  e.target.reset()
}
$("#login").oncancel = (e) => e.preventDefault()
$("#submit").onclick = guarded(async () => {
  if (
    dirty() &&
    !(await confirmAction(
      "Start another sheet?",
      "Submitting another sheet will discard unsaved changes.",
      "Continue",
    ))
  )
    return
  const form = $("#new-job")
  form.reset()
  form.dataset.key = crypto.randomUUID()
  workflow()
  modal("#upload")
})
$("#new-job").onsubmit = guarded(submit)
$("#workflow").onchange = workflow
function reportTab(key) {
  $$("[data-panel]").forEach((el) => (el.hidden = el.dataset.panel !== key))
  $("#report-view").value = key
  $("#evals").scrollTop = 0
}
async function reports(key) {
  await refreshStats()
  const snapshot = await api("/api/pilot")
  const nav = snapshot.navigation
  const sameDraft = (j) =>
    j?.source === nav.scan && j.revision === 1 && j.candidate?.mask_sha256 === nav.mask
  const canLocate = () =>
    sameDraft(job) &&
    view.rev === 1 &&
    !view.comparing &&
    !view.strokes.length &&
    !!view.source &&
    !view.failed &&
    !view.loading
  showEvaluation(
    snapshot,
    canLocate()
      ? guarded(async (index) => {
          if (!canLocate()) return
          const id = job.id
          const current = await api(jobUrl())
          if (!canLocate() || job.id !== id || !sameDraft(current)) {
            notify("Draft changed. Reopen the sheet to inspect the current revision.")
            return
          }
          $("#evals").close()
          view.showTools(false)
          view.setMode("overlay")
          view.focus(nav.windows[index].box)
          if (window.innerWidth <= 760) $("#board").scrollIntoView({ block: "center" })
          notify(
            "Pilot window " + (index + 1) + " · Compare with the scan. Review checks are unchanged.",
          )
        })
      : null,
  )
  $("#pilot-more").open = false
  reportTab(key)
  modal("#evals")
}
$("#ev-open").onclick = guarded(() => reports("interior"))
$("#budget").onclick = guarded(() => reports("usage"))
$("#report-view").onchange = (event) => reportTab(event.target.value)
$("#queue").onclick = guarded(async () => {
  await refreshList(true)
  $("#search").value = ""
  list()
  modal("#drawer")
})
$("#search").oninput = list
$("#demo").onclick = $("#welcome-demo").onclick = guarded(demo)
$("#help").onclick = () => modal("#guide")
$("#note").oninput = changed
$("#add-note").onclick = () => {
  noteRequested = !noteRequested
  changed()
  if (noteRequested) $("#note").focus()
}
$("#back-checks").onclick = () => {
  tab = "checks"
  panel()
}
const popups = [$("#sheet-details"), $("#layers")]
document.addEventListener("click", (event) => {
  for (const d of popups) if (d.open && !d.contains(event.target)) d.open = false
})
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape")
    for (const d of popups)
      if (d.open) {
        d.open = false
        d.querySelector("summary").focus()
      }
})
$$("[data-tab]").forEach(
  (b) =>
    (b.onclick = () => {
      tab = b.dataset.tab
      panel()
    }),
)
$("#boundary").onclick = guarded(async () => {
  if (busy || !job?.candidate?.has_ink_center || view.strokes.length) return
  await once(async () => {
    await view.compareCenter()
    $("#layers").open = false
  })
})
$("#discard").onclick = guarded(async () => {
  if (view.comparing) {
    await view.compareCenter()
    return
  }
  if (
    await confirmAction(
      "Discard brush changes?",
      "This removes all unsaved strokes on the current sheet.",
      "Discard",
    )
  ) {
    view.strokes = []
    view.setTool("move")
    changed()
  }
})
$("#version").onclick = guarded(async () => {
  const rev = view.rev === 1 ? job.revision : 1
  await view.show(job, reviewer() && job.state === "review", rev, true)
  changed()
})
$("#review-parent").onclick = guarded(async () => {
  $("#sheet-details").open = false
  await moveTo(job.candidate.parent_job)
})
$("#self-review").onclick = guarded(async () => {
  if (busy || !operator() || !me.live || job.mode !== "initial" || job.revision !== 1 ||
      job.state !== "review" || dirty() || acks.size) return
  const id = job.id, cap = Math.min(1, me.job_cap_usd)
  $("#sheet-details").open = false
  if (!(await confirmAction(
    "Check for missing streets?",
    "Send this scan and its overlay to the model. Create a separate draft and keep the original. Additional API limit " + usd(cap) + ".",
    "Run paid review",
  ))) return
  if (job.id !== id || dirty()) return
  await once(async () => {
    const body = new FormData()
    body.set("confirm", "true")
    body.set("cap_usd", String(cap))
    const r = await api(jobUrl() + "/self-review", {
      method: "POST", body,
      headers: { "Idempotency-Key": "check-" + id + "-" + me.workflow + "-" + cap },
    })
    await refreshList()
    await openJob(r.id)
    await refreshStats()
  })
})
$("#control").onclick = guarded(async () => {
  const action = running(job.state) ? "cancel" : "retry",
    id = job.id
  const msg =
    job.mode === "replay"
      ? "This replay is offline."
      : action === "retry"
        ? "A retry can start paid requests under the existing cap."
        : "In-flight model requests may still be billed."
  if (
    !(await confirmAction(
      action === "retry" ? "Retry this job?" : "Cancel this job?",
      msg,
      action === "retry" ? "Retry" : "Cancel job",
    ))
  )
    return
  await once(async () => {
    await api("/api/jobs/" + id + "/control/" + action, { method: "POST" })
    await openJob(id)
    await refreshStats()
  })
})
$("#save").onclick = guarded(() => writeRevision("edit"))
$("#approve").onclick = guarded(() => writeRevision("approve"))
$("#reject").onclick = guarded(() => writeRevision("reject"))
$("#download").onclick = guarded(async () => {
  const id = job.id,
    rev = job.revision
  const link = document.createElement("a")
  link.href = URL.createObjectURL(await api(jobUrl() + "/release", { binary: true }))
  link.download = "streetops-" + id.slice(0, 12) + "-v" + rev + ".zip"
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 30000)
})
window.addEventListener("beforeunload", (e) => {
  if (dirty()) {
    e.preventDefault()
    e.returnValue = true
  }
})
boot()
