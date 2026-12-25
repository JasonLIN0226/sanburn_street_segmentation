// Small, self-contained SVG paths. No external fonts or assets are loaded.
const paths = {
  stack: "M3 7 12 2 21 7 12 12 3 7ZM3 12l9 5 9-5M3 17l9 5 9-5",
  layers: "M3 7 12 2 21 7 12 12 3 7ZM3 12l9 5 9-5M3 17l9 5 9-5",
  chart: "M4 20h16M6 16v-4m6 4V4m6 12V8",
  plus: "M5 12h14m-7-7v14",
  minus: "M5 12h14",
  help: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0ZM9 9a3 3 0 0 1 6 0c0 2-3 2-3 4m0 3v.5",
  panel: "M4 4h16v16H4zM10 5v14",
  check: "m4 12 5 5L20 6",
  download: "M12 3v12M7 10l5 5 5-5M4 15v5h16v-5",
  split: "M9 5H4v14h5m6-14h5v14h-5M12 2v20",
  move: "M7 12V6a1.6 1.6 0 0 1 3.2 0v5-7a1.6 1.6 0 0 1 3.2 0v7-5a1.6 1.6 0 0 1 3.2 0v6-3a1.6 1.6 0 0 1 3.2 0v5a7.3 7.3 0 0 1-7 7c-3.5 0-5.2-1.7-7-4.5L3 12a1.7 1.7 0 0 1 2.8-1.8L7 12Z",
  paint: "M10 13 18 3a2 2 0 0 1 3 3l-10 9M12 16a4 4 0 0 1-4 4l-5 1 2-4c0-4 4-5 7-1Z",
  erase: "m3 14 11-11a2 2 0 0 1 3 0l4 4a2 2 0 0 1 0 3L11 20H8l-5-5v-1Zm4-4 8 7M10 20h11",
  undo: "M9 5 3 11l6 6m-6-6h11a6 6 0 0 1 6 6v2",
  pin: "M19 10c0 5-7 12-7 12S5 15 5 10a7 7 0 1 1 14 0Zm-4 0a3 3 0 1 1-6 0 3 3 0 1 1 6 0Z",
  fit: "M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5",
  scan: "M9 3H3v6m12-6h6v6M3 15v6h6m12-6v6h-6M4 12h16",
  grid: "M4 4h16v16H4zm8 0v16M4 12h16",
  save: "M5 3h11l5 5v13H3V3h2zm2 0v6h9V3M7 21v-8h10v8",
  close: "M6 6l12 12M18 6 6 18",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0Zm-2 5 6 6",
  play: "M6 4v16l14-8L6 4Z",
  focus:
    "M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0ZM12 2v4m0 12v4M2 12h4m12 0h4m-8 0a2 2 0 1 1-4 0 2 2 0 1 1 4 0Z",
  arrow: "M5 12h14M13 6l6 6-6 6",
}
export function icon(key) {
  return (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="' +
    paths[key] +
    '"/></svg>'
  )
}
export function icons() {
  document
    .querySelectorAll("[data-icon]")
    .forEach((e) => e.insertAdjacentHTML("afterbegin", icon(e.dataset.icon)))
}
