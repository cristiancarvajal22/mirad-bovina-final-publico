// Navegación de diapositivas. No necesita servidor ni conexión a internet.
const slides = [...document.querySelectorAll(".slide")];
const counter = document.querySelector("#contador");
const progress = document.querySelector("#progreso");
const notes = document.querySelector("#panel-notas");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
let current = 0;
let cyclePaused = false;
let trainingStep = 0;

function goTo(index) {
  current = Math.max(0, Math.min(slides.length - 1, index));
  slides.forEach((slide, i) => {
    slide.classList.toggle("is-active", i === current);
    slide.classList.toggle("is-previous", i < current);
    slide.setAttribute("aria-hidden", String(i !== current));
    slide.inert = i !== current;
  });
  const slide = slides[current];
  counter.textContent = `${String(current + 1).padStart(2, "0")} / ${slides.length}`;
  document.querySelector("#titulo-actual").textContent = slide.dataset.title;
  document.querySelector("#texto-notas").textContent = slide.dataset.notes;
  document.querySelector("#anterior").disabled = current === 0;
  document.querySelector("#siguiente").disabled = current === slides.length - 1;
  progress.style.transform = `scaleX(${(current + 1) / slides.length})`;
  document.title = `${slide.dataset.title} · Mirada Bovina`;
  try {
    history.replaceState(null, "", `#${slide.id}`);
  } catch (_) {
    /* Un archivo local puede restringir history. */
  }
  slide.scrollTop = 0;
  animateNumbers(slide);
  if (slide.id === "aprendizaje") showTrainingStep(0);
  document.dispatchEvent(
    new CustomEvent("slidechange", { detail: { id: slide.id } }),
  );
}

function goToHash() {
  const found = slides.findIndex((slide) => `#${slide.id}` === location.hash);
  goTo(found < 0 ? 0 : found);
}

function animateNumbers(slide) {
  slide.querySelectorAll("[data-number]").forEach((element) => {
    const target = Number(element.dataset.number);
    const format = (value) =>
      value.toLocaleString("es-ES", {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
      });
    if (reducedMotion.matches || document.body.classList.contains("capture")) {
      element.textContent = format(target);
      return;
    }
    const start = performance.now();
    function frame(now) {
      const fraction = Math.min(1, (now - start) / 950);
      element.textContent = format(target * (1 - Math.pow(1 - fraction, 3)));
      if (fraction < 1 && slide.classList.contains("is-active"))
        requestAnimationFrame(frame);
      else element.textContent = format(target);
    }
    requestAnimationFrame(frame);
  });
}

function showTrainingStep(number) {
  trainingStep = number;
  document
    .querySelectorAll("[data-step]")
    .forEach((element) =>
      element.classList.toggle(
        "current",
        Number(element.dataset.step) === number,
      ),
    );
  document
    .querySelectorAll("[data-code]")
    .forEach((element) =>
      element.classList.toggle(
        "current",
        Number(element.dataset.code) === number,
      ),
    );
}

setInterval(() => {
  if (
    slides[current].id === "aprendizaje" &&
    !cyclePaused &&
    !reducedMotion.matches &&
    !document.hidden
  )
    showTrainingStep((trainingStep + 1) % 4);
}, 1600);
document.querySelector("#ciclo").addEventListener("click", (event) => {
  cyclePaused = !cyclePaused;
  event.currentTarget.textContent = cyclePaused
    ? "Reanudar ciclo"
    : "Pausar ciclo";
});

function drawValidationCurve() {
  const rows = window.DATOS.historial;
  const width = 640,
    height = 340;
  const x = (epoch) => 62 + ((epoch - 1) / 20) * 550;
  const y = (loss) => 285 - (loss / 0.55) * 235;
  const points = rows
    .map((row) => `${x(row.epoch)},${y(row.val_loss)}`)
    .join(" ");
  const ticks = [1, 5, 10, 13, 17, 21]
    .map(
      (value) =>
        `<text x="${x(value)}" y="309" text-anchor="middle">${value}</text>`,
    )
    .join("");
  const grid = [0.1, 0.2, 0.3, 0.4, 0.5]
    .map(
      (value) =>
        `<line x1="62" x2="612" y1="${y(value)}" y2="${y(value)}" stroke="#d4ddd1"/><text x="48" y="${y(value) + 5}" text-anchor="end">${value.toFixed(1).replace(".", ",")}</text>`,
    )
    .join("");
  document.querySelector("#curva-validacion").innerHTML =
    `<svg viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="titulo-curva"><title id="titulo-curva">Pérdida de validación entre las épocas 1 y 21. El mínimo está en la época 13, con 0,2668.</title><g fill="#485b48" font-family="Manrope, sans-serif" font-size="15">${grid}<line x1="62" x2="612" y1="285" y2="285" stroke="#81977a"/>${ticks}<text x="337" y="335" text-anchor="middle">Época</text><text x="62" y="24">Pérdida de validación</text><line x1="${x(13)}" x2="${x(13)}" y1="43" y2="285" stroke="#a36e3e" stroke-dasharray="5 5"/><text x="${x(13) + 10}" y="52" fill="#946239">Mejor: 13</text><polyline class="chart-line" fill="none" stroke="#175c60" stroke-width="4" points="${points}"/><circle cx="${x(13)}" cy="${y(rows[12].val_loss)}" r="6" fill="#a36e3e"/></g></svg>`;
}

function showBoxes(tiled) {
  const list = tiled
    ? window.DATOS.localizacion.zonas
    : window.DATOS.localizacion.completa;
  const size = window.DATOS.localizacion.lado;
  const overlay = document.querySelector("#cajas");
  overlay.replaceChildren();
  list.forEach((box, index) => {
    const element = document.createElement("span");
    element.className = "lesion-box";
    element.style.left = `${(box[0] / size) * 100}%`;
    element.style.top = `${(box[1] / size) * 100}%`;
    element.style.width = `${((box[2] - box[0]) / size) * 100}%`;
    element.style.height = `${((box[3] - box[1]) / size) * 100}%`;
    element.style.setProperty("--delay", `${index * 90}ms`);
    overlay.append(element);
  });
  document
    .querySelector("#vista-completa")
    .setAttribute("aria-pressed", String(!tiled));
  document
    .querySelector("#vista-zonas")
    .setAttribute("aria-pressed", String(tiled));
}

document
  .querySelector("#vista-completa")
  .addEventListener("click", () => showBoxes(false));
document
  .querySelector("#vista-zonas")
  .addEventListener("click", () => showBoxes(true));
document
  .querySelector("#anterior")
  .addEventListener("click", () => goTo(current - 1));
document
  .querySelector("#siguiente")
  .addEventListener("click", () => goTo(current + 1));
document.querySelector("#notas").addEventListener("click", () => {
  notes.hidden = !notes.hidden;
});
document.querySelector("#cerrar-notas").addEventListener("click", () => {
  notes.hidden = true;
});

async function fullScreen() {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch (_) {
    document.querySelector("#pantalla").textContent = "Usa F11";
  }
}
document.querySelector("#pantalla").addEventListener("click", fullScreen);
document
  .querySelector("#abrir-indice")
  .addEventListener("click", () =>
    document.querySelector("#indice").showModal(),
  );
document
  .querySelector("#fuentes-final")
  .addEventListener("click", () =>
    document.querySelector("#fuentes").showModal(),
  );
document
  .querySelectorAll("[data-close]")
  .forEach((button) =>
    button.addEventListener("click", () =>
      document.getElementById(button.dataset.close).close(),
    ),
  );
const list = document.querySelector("#lista-indice");
slides.forEach((slide, index) => {
  slide.setAttribute("role", "group");
  slide.setAttribute("aria-roledescription", "diapositiva");
  slide.setAttribute(
    "aria-label",
    `${index + 1} de ${slides.length}: ${slide.dataset.title}`,
  );
  const button = document.createElement("button");
  const number = document.createElement("span");
  number.textContent = String(index + 1).padStart(2, "0");
  button.append(number, slide.dataset.title);
  button.addEventListener("click", () => {
    document.querySelector("#indice").close();
    goTo(index);
  });
  list.append(button);
});

document.addEventListener("keydown", (event) => {
  const target = event.target instanceof Element ? event.target : document.body;
  if (
    document.querySelector("dialog[open]") ||
    target.matches("input,textarea,select") ||
    event.ctrlKey ||
    event.metaKey ||
    event.altKey
  )
    return;
  if (
    [
      "ArrowRight",
      "PageDown",
      "ArrowLeft",
      "PageUp",
      "Home",
      "End",
      " ",
    ].includes(event.key)
  ) {
    if (target.matches("button,a") && event.key === " ") return;
    event.preventDefault();
    if (["ArrowRight", "PageDown", " "].includes(event.key)) goTo(current + 1);
    if (["ArrowLeft", "PageUp"].includes(event.key)) goTo(current - 1);
    if (event.key === "Home") goTo(0);
    if (event.key === "End") goTo(slides.length - 1);
  }
  if (event.key.toLowerCase() === "f") fullScreen();
  if (event.key.toLowerCase() === "n") notes.hidden = !notes.hidden;
  if (event.key === "Escape") notes.hidden = true;
});
let touchStart;
document.querySelector(".stage").addEventListener(
  "touchstart",
  (event) => {
    if (!event.target.closest("[data-no-swipe],button,a"))
      touchStart = [event.touches[0].clientX, event.touches[0].clientY];
  },
  { passive: true },
);
document.querySelector(".stage").addEventListener(
  "touchend",
  (event) => {
    if (!touchStart) return;
    const dx = event.changedTouches[0].clientX - touchStart[0];
    const dy = event.changedTouches[0].clientY - touchStart[1];
    if (Math.abs(dx) > 65 && Math.abs(dy) < 45)
      goTo(current + (dx < 0 ? 1 : -1));
    touchStart = null;
  },
  { passive: true },
);
window.addEventListener("hashchange", goToHash);
if (new URLSearchParams(location.search).has("capture")) {
  document.body.classList.add("capture");
  document.body.dataset.viewport = `${window.innerWidth}x${window.innerHeight}`;
}
drawValidationCurve();
showBoxes(true);
goToHash();
