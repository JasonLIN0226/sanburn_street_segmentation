// All annotation points are expressed in native scan pixels, independent of device scale.
const $ = (s) => document.querySelector(s)
const $$ = (s) => document.querySelectorAll(s)
const clamp = (x, lo, hi) => Math.min(hi, Math.max(x, lo))
const blue = "#0486ba"
const within = (e, c) => {
  const r = c.getBoundingClientRect()
  return [e.clientX - r.left, e.clientY - r.top]
}

export class MapView {
  constructor({ fetchBitmap, changed, focus, notify, activity }) {
    this.c = $("#map")
    this.ctx = this.c.getContext("2d")
    this.layer = document.createElement("canvas")
    this.notify = notify
    this.load = fetchBitmap
    this.changed = changed
    this.onFocus = focus
    this.activity = activity
    this.mode = "overlay"
    this.tool = "move"
    this.alpha = 0.48
    this.radius = 18
    this.pins = true
    this.split = 0.5
    this.zoom = 1
    this.strokes = []
    this.pointer = null
    this.key = false
    this.generation = 0
    this.w = 0
    this.h = 0
    this.job = null
    new ResizeObserver(() => this.resize()).observe(this.c)
    this.bind()
  }
  resize() {
    const r = this.c.getBoundingClientRect()
    if (!r.width || !r.height) return
    const oldFit = this.zoom === this.fitZoom
    this.w = r.width
    this.h = r.height
    this.dpr = Math.min(window.devicePixelRatio || 1, 2)
    this.c.width = this.layer.width = Math.round(r.width * this.dpr)
    this.c.height = this.layer.height = Math.round(r.height * this.dpr)
    if (this.job) {
      if (oldFit) this.fit()
      else {
        this.calcFit()
        this.draw()
      }
    }
  }
  clear() {
    this.generation++
    this.abort?.abort()
    this.abort = new AbortController()
    this.images?.forEach((i) => i.close())
    this.images = []
    this.source = null
    this.mask = null
    this.native = false
    this.comparing = false
    this.loading = false
    this.failed = false
    this.focused = null
    this.showInferences = false
    this.job = null
    this.strokes = []
    this.pointer = null
    this.key = false
    this.ctx.clearRect(0, 0, this.c.width, this.c.height)
    $("#mapState").textContent = ""
    $("#layers").open = false
    this.showTools(false)
    this.setTool("move")
  }
  async show(job, editable, revision = job.revision, preserve = false) {
    const view = this.job && this.job.id === job.id && preserve ? [this.cx, this.cy, this.zoom] : null
    this.clear()
    this.job = job
    this.rev = revision
    this.editable = editable && revision === job.revision
    this.width = job.width
    this.height = job.height
    this.url = "/api/jobs/" + job.id + "/revisions/" + revision
    this.resize()
    this.calcFit()
    if (view) [this.cx, this.cy, this.zoom] = view
    else this.fit()
    if (!preserve) this.setMode("overlay")
    this.setTool("move")
    this.changed()
    await this.fetchLevel(false)
  }
  async fetchLevel(native) {
    const g = this.generation
    this.loading = true
    $("#mapState").textContent = native ? "Loading native pixels…" : "Loading scan…"
    const paths = native
      ? ["/files/source.png", "/layer/mask.png"]
      : ["/files/preview.jpg", "/layer/preview-mask.png"]
    try {
      const loaded = await Promise.allSettled(
        paths.map((p) => this.load(this.url + p, this.abort.signal)),
      )
      const got = loaded.filter((x) => x.status === "fulfilled").map((x) => x.value)
      if (g !== this.generation || got.length !== 2) {
        got.forEach((i) => i.close())
        if (g !== this.generation) return
        throw loaded.find((x) => x.status === "rejected").reason
      }
      this.images.forEach((i) => i.close())
      this.images = got
      ;[this.source, this.mask] = got
      this.native = native
      this.loading = false
      $("#mapState").textContent = this.native ? "Native pixels" : "Preview"
      this.setTool(this.tool)
      this.changed()
      this.draw()
    } catch (err) {
      if (g !== this.generation) return
      this.loading = false
      this.failed = true
      $("#mapState").textContent = "Image unavailable"
      this.notify(err.message)
      this.changed()
    }
  }
  async compareCenter() {
    if (!this.job || this.strokes.length || this.loading || this.pointer) return
    const generation = this.generation
    this.setTool("move")
    if (this.mode === "source") this.setMode("overlay")
    if (!this.native) await this.fetchLevel(true)
    if (generation !== this.generation || !this.native || this.failed) return
    if (!this.images[2]) {
      this.loading = true
      this.changed()
      $("#mapState").textContent = "Loading alternate…"
      try {
        const alternate = await this.load(this.url + "/layer/ink-center.png", this.abort.signal)
        if (generation !== this.generation) {
          alternate.close()
          return
        }
        this.images[2] = alternate
      } finally {
        if (generation === this.generation) {
          this.loading = false
          $("#mapState").textContent = "Native pixels"
          this.changed()
        }
      }
    }
    if (this.strokes.length || this.pointer) return
    this.comparing = !this.comparing
    this.mask = this.images[this.comparing ? 2 : 1]
    this.setTool("move")
    $("#mapState").textContent = this.comparing
      ? "Ink center · Native pixels"
      : "Inner bank · Native pixels"
    this.changed()
  }
  calcFit() {
    if (!this.job) return
    // Keep all four corners visible, including when a wide sheet sits under the toolbar.
    const compact = this.w < 540
    const stacked = Math.min(
      (this.w - (compact ? 26 : 58)) / this.width,
      (this.h - (compact ? 120 : 142)) / this.height,
    )
    const alongside = Math.min((this.w - 470) / this.width, (this.h - 54) / this.height)
    this.fitZoom = Math.max(0.001, Math.min(1, Math.max(stacked, alongside)))
    this.inset = Math.max(0, Math.min(34, 270 - (this.w - this.fitZoom * this.width) / 2))
    if (stacked >= alongside) this.inset = 0
  }
  fit() {
    if (!this.job) return
    this.calcFit()
    this.zoom = this.fitZoom
    this.cx = this.width / 2 - this.inset / this.zoom
    this.cy = this.height / 2
    this.focused = null
    this.draw()
  }
  focus(box, id = null) {
    if (!this.job || !box) return
    const [x, y, x1, y1] = box
    this.cx = (x + x1) / 2
    this.cy = (y + y1) / 2
    this.zoom = clamp(
      Math.min((this.w - 86) / (x1 - x + 96), (this.h - 120) / (y1 - y + 96)),
      this.fitZoom,
      4,
    )
    this.focused = id
    this.pins = true
    this.updatePins()
    this.draw()
  }
  toNative(x, y, round = false) {
    const nx = this.cx + (x - this.w / 2) / this.zoom
    const ny = this.cy + (y - this.h / 2) / this.zoom
    return round ? [Math.floor(nx), Math.floor(ny)] : [nx, ny]
  }
  screen(x, y) {
    return [(x - this.cx) * this.zoom + this.w / 2, (y - this.cy) * this.zoom + this.h / 2]
  }
  changeZoom(factor, x = this.w / 2, y = this.h / 2) {
    if (!this.job) return
    const [u, v] = this.toNative(x, y)
    this.zoom = clamp(this.zoom * factor, this.fitZoom * 0.6, 10)
    this.cx = u - (x - this.w / 2) / this.zoom
    this.cy = v - (y - this.h / 2) / this.zoom
    this.draw()
  }
  showTools(open) {
    $("#tools").hidden = !open
    $("#edit-toggle").setAttribute("aria-expanded", String(open))
    $("#edit-toggle").classList.toggle("selected", open)
    $("#edit-toggle").lastChild.textContent = open ? "Done" : "Edit mask"
    if (!open && this.tool !== "move") this.setTool("move")
  }
  setTool(value) {
    if (value !== "move" && (!this.editable || this.comparing)) return
    if (value !== "move") this.showTools(true)
    this.tool = value
    this.c.classList.toggle("ink", value !== "move")
    if (value !== "move" && ["split", "source"].includes(this.mode)) this.setMode("overlay")
    if (value !== "move" && !this.native && !this.loading && this.job) this.fetchLevel(true)
    $("#brush").hidden = value === "move"
    $$("[data-tool]").forEach((b) => {
      b.classList.toggle("selected", b.dataset.tool === value)
      b.setAttribute("aria-pressed", String(b.dataset.tool === value))
      b.disabled = b.dataset.tool !== "move" && (!this.editable || this.comparing)
    })
    this.draw()
  }
  setMode(v) {
    this.mode = v
    $("#mode-label").textContent = $('[data-mode="' + v + '"]').textContent.trim()
    if (["split", "source"].includes(v) && this.tool !== "move") this.setTool("move")
    $$("[data-mode]").forEach((b) => {
      b.classList.toggle("selected", b.dataset.mode === v)
      b.setAttribute("aria-pressed", String(b.dataset.mode === v))
    })
    $("#opacity").hidden = ["source", "mask"].includes(v)
    this.draw()
  }
  updatePins() {
    $("#pins").classList.toggle("selected", this.pins)
    $("#pins").setAttribute("aria-pressed", String(this.pins))
    this.draw()
  }
  undo() {
    if (this.pointer || !this.strokes.length) return
    this.strokes.pop()
    this.changed()
    this.draw()
  }
  draw() {
    if (this.raf) return
    this.raf = requestAnimationFrame(() => {
      this.raf = null
      this.paint()
    })
  }
  paint() {
    if (!this.job || !this.source || !this.w) return
    const padX = (this.w / 2 - Math.min(48, this.width * this.zoom * 0.45)) / this.zoom
    this.cx = clamp(this.cx, -padX, this.width + padX)
    const padY = (this.h / 2 - Math.min(48, this.height * this.zoom * 0.45)) / this.zoom
    this.cy = clamp(this.cy, -padY, this.height + padY)
    if (
      !this.native &&
      !this.loading &&
      !this.failed &&
      (this.tool !== "move" || this.zoom * this.dpr > (1.14 * this.source.width) / this.width)
    )
      this.fetchLevel(true)
    const ctx = this.ctx,
      d = this.dpr,
      w = this.w,
      h = this.h,
      z = this.zoom
    const [x, y] = this.screen(0, 0),
      dw = z * this.width,
      dh = z * this.height
    const mode = this.key ? "source" : this.mode
    $("#scale").textContent = (z * 100).toFixed(z < 0.1 ? 1 : 0) + "%"
    ctx.setTransform(d, 0, 0, d, 0, 0)
    ctx.clearRect(0, 0, w, h)
    ctx.save()
    ctx.shadowColor = "#10261f35"
    ctx.shadowBlur = 16 * d
    ctx.shadowOffsetY = 4 * d
    ctx.fillStyle = mode === "mask" ? "#0f1816" : "#fffdf6"
    ctx.fillRect(x, y, dw, dh)
    ctx.restore()
    ctx.save()
    ctx.beginPath()
    ctx.rect(x, y, dw, dh)
    ctx.clip()
    if (mode !== "mask") {
      ctx.imageSmoothingEnabled = z < 2
      ctx.imageSmoothingQuality = "high"
      ctx.drawImage(this.source, x, y, dw, dh)
    }
    if (mode !== "source") {
      const layer = this.layer.getContext("2d")
      layer.setTransform(d, 0, 0, d, 0, 0)
      layer.clearRect(0, 0, w, h)
      layer.imageSmoothingEnabled = z < 0.55
      layer.imageSmoothingQuality = "medium"
      layer.drawImage(this.mask, x, y, dw, dh)
      layer.save()
      layer.translate(x, y)
      layer.scale(z, z)
      layer.lineCap = layer.lineJoin = "round"
      layer.strokeStyle = layer.fillStyle = blue
      for (const s of this.strokes) {
        layer.globalCompositeOperation = s.mode === "erase" ? "destination-out" : "source-over"
        layer.lineWidth = 2 * s.radius
        const [px, py] = s.points[0]
        layer.beginPath()
        if (s.points.length === 1) {
          layer.arc(px + 0.5, py + 0.5, s.radius, 0, 2 * Math.PI)
          layer.fill()
        } else {
          layer.moveTo(px + 0.5, py + 0.5)
          for (const p of s.points.slice(1)) layer.lineTo(p[0] + 0.5, p[1] + 0.5)
          layer.stroke()
        }
      }
      layer.restore()
      if (mode === "mask") {
        layer.globalCompositeOperation = "source-in"
        layer.fillStyle = "white"
        layer.fillRect(0, 0, w, h)
        layer.globalCompositeOperation = "source-over"
      }
      if (mode === "split") {
        ctx.beginPath()
        ctx.rect(this.split * w, 0, w, h)
        ctx.clip()
      }
      ctx.globalAlpha = mode === "mask" ? 1 : this.alpha
      ctx.drawImage(this.layer, 0, 0, w, h)
    }
    ctx.restore()
    this.markers = []
    const inspect = mode === "overlay" && this.tool === "move" && this.rev === this.job.revision
    if (inspect && this.showInferences && this.rev === 1 && !this.comparing && !this.strokes.length) {
      // Review annotation on the display only. Keep the mask layer and all exports unchanged.
      ctx.save()
      ctx.beginPath()
      for (const road of this.job.candidate.roads) {
        for (const span of road.inferences || []) {
          ctx.moveTo(...this.screen(...span.from))
          ctx.lineTo(...this.screen(...span.to))
        }
      }
      ctx.setLineDash([7, 5])
      ctx.lineWidth = 4
      ctx.strokeStyle = "#ffffff"
      ctx.stroke()
      ctx.lineWidth = 2
      ctx.strokeStyle = "#be185d"
      ctx.stroke()
      ctx.restore()
    } else if (inspect && this.pins) {
      this.job.candidate.alerts.forEach((a, i) => {
        if (!a.box) return
        const [a0, a1, a2, a3] = a.box
        const [l, t] = this.screen(a0, a1),
          [r, b] = this.screen(a2, a3)
        const active = this.focused === a.id
        // A held suggestion is a review annotation. It never enters the editable mask layer.
        if (active && a.suggestion?.length >= 3 && this.rev === 1 && !this.comparing && !this.strokes.length) {
          ctx.save()
          ctx.beginPath()
          for (const point of a.suggestion) ctx.lineTo(...this.screen(...point))
          ctx.closePath()
          ctx.setLineDash([8, 4])
          ctx.strokeStyle = "#fff"
          ctx.lineWidth = 5
          ctx.stroke()
          ctx.strokeStyle = "#dc4b13"
          ctx.lineWidth = 2.5
          ctx.stroke()
          ctx.restore()
        }
        let px = (l + r) / 2,
          py = (t + b) / 2
        if (active || r - l > 130 || b - t > 100) {
          ctx.save()
          ctx.setLineDash([5, 4])
          ctx.lineWidth = 2
          ctx.strokeStyle = "#cb6e0d"
          ctx.strokeRect(l, t, r - l, b - t)
          ctx.restore()
          px = l
          py = t
        }
        if (px < 0 || py < 0 || px > w || py > h) return
        this.markers.push({ x: px, y: py, item: a })
        ctx.save()
        ctx.shadowColor = "#31241250"
        ctx.shadowBlur = 7
        ctx.shadowOffsetY = 2
        ctx.fillStyle = "#fff"
        ctx.beginPath()
        ctx.arc(px, py, 13, 0, Math.PI * 2)
        ctx.fill()
        ctx.shadowColor = "transparent"
        ctx.fillStyle = active ? "#aa5105" : "#ec9828"
        ctx.beginPath()
        ctx.arc(px, py, 11, 0, 2 * Math.PI)
        ctx.fill()
        ctx.fillStyle = active ? "#fff" : "#482500"
        ctx.font = "bold 12px -apple-system, Arial"
        ctx.textAlign = "center"
        ctx.textBaseline = "middle"
        ctx.fillText(String(i + 1), px, py + 0.6)
        ctx.restore()
      })
    }
    if (mode === "split") {
      const a = this.split * w
      ctx.fillStyle = "white"
      ctx.fillRect(a - 1, 0, 2, h)
      ctx.beginPath()
      ctx.arc(a, h / 2, 16, 0, Math.PI * 2)
      ctx.fill()
      ctx.fillStyle = "#23433a"
      ctx.font = "bold 16px Arial"
      ctx.textAlign = "center"
      ctx.textBaseline = "middle"
      ctx.fillText("‹ ›", a, h / 2)
    }
    if (this.tool !== "move" && this.hover && !this.key) {
      ctx.beginPath()
      ctx.arc(...this.hover, this.radius * z, 0, Math.PI * 2)
      ctx.strokeStyle = "#ffffff"
      ctx.lineWidth = 3
      ctx.stroke()
      ctx.strokeStyle = this.tool === "paint" ? blue : "#c54025"
      ctx.lineWidth = 1.5
      ctx.stroke()
    }
  }
  inside(x, y) {
    return x >= 0 && y >= 0 && x < this.width && y < this.height
  }
  begin(e) {
    if (!this.job || !this.source || this.pointer || e.button !== 0) return
    this.activity()
    const [x, y] = within(e, this.c)
    const marker = this.markers?.find((p) => Math.hypot(p.x - x, p.y - y) < 17)
    if (marker && !this.key && this.tool === "move") {
      this.onFocus(marker.item)
      return
    }
    const split = this.mode === "split" && Math.abs(x - this.split * this.w) < 22
    let kind = split ? "split" : this.tool
    if (this.key) kind = "move"
    if (this.tool !== "move" && kind !== "move") {
      if (!this.native || this.failed) {
        this.notify("Wait for native pixels before painting.")
        return
      }
      if (this.strokes.length >= 128) {
        this.notify("Save this revision before adding more strokes.")
        return
      }
      const pt = this.toNative(x, y, true)
      if (!this.inside(...pt)) return
      this.strokes.push({ mode: this.tool, radius: this.radius, points: [pt] })
      this.changed()
    }
    this.c.setPointerCapture(e.pointerId)
    this.pointer = { id: e.pointerId, kind, x, y, cx: this.cx, cy: this.cy }
    this.draw()
  }
  move(e) {
    if (!this.job) return
    const [x, y] = within(e, this.c)
    this.hover = [x, y]
    const pt = this.toNative(x, y, true)
    $("#coord").textContent = this.inside(...pt) ? pt[0] + ", " + pt[1] + " px" : ""
    this.c.classList.toggle("swipe", this.mode === "split" && Math.abs(x - this.split * this.w) < 22)
    if (this.pointer?.id === e.pointerId) {
      this.activity()
      const p = this.pointer
      if (p.kind === "move") {
        this.cx = p.cx + (p.x - x) / this.zoom
        this.cy = p.cy + (p.y - y) / this.zoom
      } else if (p.kind === "split") this.split = clamp(x / this.w, 0.02, 0.98)
      else {
        const points = this.strokes.at(-1).points
        if (!this.inside(...pt)) {
          this.end(e)
          return
        }
        if (points.length < 4096 && String(points.at(-1)) !== String(pt)) points.push(pt)
      }
      this.draw()
    } else if (this.tool !== "move") this.draw()
  }
  end(e) {
    if (this.pointer?.id !== e.pointerId) return
    this.pointer = null
    if (this.c.hasPointerCapture(e.pointerId)) this.c.releasePointerCapture(e.pointerId)
    this.changed()
    this.draw()
  }
  bind() {
    const c = this.c
    c.addEventListener(
      "wheel",
      (e) => {
        if (!this.job) return
        e.preventDefault()
        this.activity()
        this.changeZoom(Math.exp(clamp(-e.deltaY * 0.003, -0.6, 0.6)), ...within(e, c))
      },
      { passive: false },
    )
    c.onpointerdown = (e) => this.begin(e)
    c.onpointermove = (e) => this.move(e)
    c.onpointerup = c.onpointercancel = c.onlostpointercapture = (e) => this.end(e)
    c.onpointerleave = () => {
      this.hover = null
      $("#coord").textContent = ""
      this.draw()
    }
    c.ondblclick = (e) => {
      if (this.tool === "move") this.changeZoom(1.8, ...within(e, c))
    }
    $("#alpha").oninput = (e) => {
      this.alpha = Number(e.target.value) / 100
      $("#alpha-value").value = e.target.value + "%"
      this.draw()
    }
    $("#radius").oninput = (e) => {
      this.radius = Number(e.target.value)
      $("#radius-value").value = this.radius + " px"
      this.draw()
    }
    $("#edit-toggle").onclick = () => this.showTools($("#tools").hidden)
    $$("[data-mode]").forEach(
      (b) =>
        (b.onclick = () => {
          this.setMode(b.dataset.mode)
          $("#layers").open = false
        }),
    )
    $$("[data-tool]").forEach((b) => (b.onclick = () => this.setTool(b.dataset.tool)))
    $("#fit").onclick = () => this.fit()
    $("#scale").onclick = () => this.changeZoom(1 / this.zoom)
    $("#in").onclick = () => this.changeZoom(1.5)
    $("#out").onclick = () => this.changeZoom(1 / 1.5)
    $("#undo").onclick = () => this.undo()
    $("#pins").onclick = () => {
      this.pins = !this.pins
      this.updatePins()
    }
    document.addEventListener("keydown", (e) => {
      if (
        !this.job ||
        document.querySelector("dialog[open]") ||
        e.target.matches("input,textarea,select,[contenteditable]")
      )
        return
      const k = e.key.toLowerCase()
      if (e.ctrlKey || e.metaKey) {
        if (k === "z") {
          e.preventDefault()
          this.undo()
        }
        return
      }
      const keys = { 1: "overlay", 2: "source", 3: "mask", 4: "split" }
      if (Object.hasOwn(keys, k)) this.setMode(keys[k])
      if (k === "escape" && !$("#layers").open && !$("#sheet-details").open) this.showTools(false)
      if (k === "v") this.setTool("move")
      if (k === "e") this.setTool("erase")
      if (k === "b") this.setTool("paint")
      if (k === "f") this.fit()
      if (k === "m") $("#pins").click()
      if (k === "+" || k === "=") this.changeZoom(1.5)
      if (k === "-") this.changeZoom(1 / 1.5)
      if (k === " " && !e.target.matches("button,summary")) {
        e.preventDefault()
        this.key = true
        this.draw()
      }
    })
    document.addEventListener("keyup", (e) => {
      if (e.key === " ") {
        this.key = false
        this.draw()
      }
    })
    window.addEventListener("blur", () => {
      this.key = false
      this.draw()
    })
  }
}
