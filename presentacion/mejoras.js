// Los diagramas 3D son conceptuales. Todos los gráficos numéricos usan el experimento real.
const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
const staticCapture = document.body.classList.contains("capture");
let appStage = 0;
let classStage = 0;
let appPlaying = false;
let classPlaying = false;
let matrixPercent = false;
let chosenCell = null;

const classExplanations = [
  [
    "Entrada RGB",
    "La fotografía se prepara a 224 × 224 y se normalizan sus canales de color.",
  ],
  [
    "Características visuales",
    "Las convoluciones detectan patrones como bordes y texturas a partir de los pesos aprendidos.",
  ],
  [
    "Características combinadas",
    "La red reúne la información visual para construir una representación de la imagen.",
  ],
  [
    "Cinco puntuaciones y una categoría",
    "La salida produce cinco puntuaciones. Se elige la mayor; una zona incorrecta se trata como imagen no válida.",
  ],
];

function setAppStage(stage, manual = false) {
  appStage = stage;
  if (manual) appPlaying = false;
  document.querySelector("#telefono-demo").dataset.step = String(stage);
  document
    .querySelectorAll("[data-app-step]")
    .forEach((button) =>
      button.setAttribute(
        "aria-pressed",
        String(Number(button.dataset.appStep) === stage),
      ),
    );
}

function setClassStage(stage, manual = false) {
  classStage = stage;
  if (manual) classPlaying = false;
  const [title, explanation] = classExplanations[stage];
  document.querySelector("#clasificador-etapa").textContent = title;
  document.querySelector("#clasificador-explicacion").textContent = explanation;
  document
    .querySelectorAll("[data-class-step]")
    .forEach((button) =>
      button.setAttribute(
        "aria-pressed",
        String(Number(button.dataset.classStep) === stage),
      ),
    );
  document
    .querySelectorAll("[data-plane]")
    .forEach((plane) =>
      plane.classList.toggle(
        "is-current",
        Number(plane.dataset.plane) === stage,
      ),
    );
  document
    .querySelector("#puntuaciones-ejemplo")
    .classList.toggle("not-ready", stage !== 3);
}

function buildClassScores() {
  const values = window.DATOS.ejemplo_clasificacion.scores;
  const names = window.DATOS.clasificador.labels;
  const winner = values.indexOf(Math.max(...values));
  const root = document.querySelector("#puntuaciones-ejemplo");
  values.forEach((value, index) => {
    const row = document.createElement("div");
    row.className = "score-row" + (index === winner ? " is-winner" : "");
    row.style.setProperty("--score", value);
    const label = document.createElement("span");
    label.textContent = names[index];
    const track = document.createElement("span");
    track.className = "score-track";
    track.append(document.createElement("i"));
    const number = document.createElement("span");
    number.className = "score-value";
    number.textContent =
      value * 100 < 0.1
        ? "< 0,1 %"
        : `${(value * 100).toLocaleString("es-ES", { maximumFractionDigits: 2 })} %`;
    row.setAttribute(
      "aria-label",
      `${names[index]}: ${(value * 100).toLocaleString("es-ES", { maximumFractionDigits: 4 })} por ciento`,
    );
    row.append(label, track, number);
    root.append(row);
  });
}

function setDetectionStage(stage) {
  const messages = [
    "La imagen de 640 × 640 entra al detector. La red obtiene características visuales en distintas posiciones.",
    "La salida propone cajas: centro horizontal, centro vertical, ancho y alto. Cada propuesta incluye una puntuación.",
    "Se descartan propuestas con poca puntuación y NMS retira cajas muy solapadas. Las restantes se dibujan en la foto.",
  ];
  document.querySelector("#detector-explicacion").textContent = messages[stage];
  document.querySelector("#plano-deteccion").dataset.step = String(stage);
  document
    .querySelectorAll("[data-detect-step]")
    .forEach((button) =>
      button.setAttribute(
        "aria-pressed",
        String(Number(button.dataset.detectStep) === stage),
      ),
    );
  document.querySelector("#coordenadas-caja").style.opacity =
    stage === 0 ? ".35" : "1";
}

function buildCoordinateDiagram() {
  const boxes = window.DATOS.localizacion.zonas;
  const chosen = boxes[Math.min(2, boxes.length - 1)];
  const [left, top, right, bottom] = chosen;
  const w = right - left,
    h = bottom - top;
  const sx = (value) => 50 + (value / 640) * 490;
  const sy = (value) => 45 + (value / 640) * 390;
  let grid = "";
  for (let value = 0; value <= 640; value += 80) {
    grid += `<line x1="${sx(value)}" x2="${sx(value)}" y1="45" y2="435" stroke="#41634f" stroke-width="1"/><line x1="50" x2="540" y1="${sy(value)}" y2="${sy(value)}" stroke="#41634f" stroke-width="1"/>`;
  }
  const other = boxes
    .filter((box) => box !== chosen)
    .map(
      (box) =>
        `<rect class="coordinate-box coordinate-secondary" x="${sx(box[0])}" y="${sy(box[1])}" width="${((box[2] - box[0]) / 640) * 490}" height="${((box[3] - box[1]) / 640) * 390}" fill="none" stroke="#bad09f" stroke-width="2"/>`,
    )
    .join("");
  document.querySelector("#diagrama-coordenadas").innerHTML =
    `<svg viewBox="0 0 590 490" role="img" aria-labelledby="titulo-coordenadas"><title id="titulo-coordenadas">Caja de una lesión: posición y tamaño sobre el plano de una imagen de 640 por 640.</title><g font-family="Manrope,sans-serif" font-size="14" fill="#c1cfb6">${grid}<text x="44" y="28">(0, 0)</text><text x="480" y="466">640 px →</text><text x="8" y="444">640</text>${other}<rect class="coordinate-box" x="${sx(left)}" y="${sy(top)}" width="${(w / 640) * 490}" height="${(h / 640) * 390}" fill="#e3a58022" stroke="#eea079" stroke-width="4"/><g class="coordinate-ruler" stroke="#eea079" stroke-width="2"><line x1="50" x2="${sx(left)}" y1="${sy(top)}" y2="${sy(top)}" stroke-dasharray="5 5"/><line x1="${sx(left)}" x2="${sx(left)}" y1="45" y2="${sy(top)}" stroke-dasharray="5 5"/><circle cx="${sx(left)}" cy="${sy(top)}" r="5" fill="#eea079"/></g><text class="coordinate-ruler" x="${sx(left) + 9}" y="${sy(top) - 12}" fill="#f0b08b">Posición</text></g></svg>`;
  document.querySelector("#coordenadas-caja").textContent =
    `Centro (${Math.round((left + right) / 2)}, ${Math.round((top + bottom) / 2)}) · Ancho ${Math.round(w)} · Alto ${Math.round(h)} px`;
}

function buildMatrix() {
  const matrix = window.DATOS.clasificador.matrix;
  const labels = window.DATOS.clasificador.labels;
  const short = [
    "Piel<br>sana",
    "Piel con<br>LSD",
    "Imagen<br>no válida",
    "Ojo<br>rosado",
    "Ojo<br>sano",
  ];
  const table = document.createElement("table");
  table.className = "confusion-table";
  const thead = document.createElement("thead");
  thead.innerHTML =
    '<tr><th scope="col">Referencia ↓</th>' +
    short.map((label) => `<th scope="col">${label}</th>`).join("") +
    "</tr>";
  table.append(thead);
  const tbody = document.createElement("tbody");
  matrix.forEach((row, i) => {
    const tr = document.createElement("tr");
    const label = document.createElement("th");
    label.scope = "row";
    label.innerHTML = short[i];
    tr.append(label);
    const total = row.reduce((sum, value) => sum + value, 0);
    row.forEach((value, j) => {
      const td = document.createElement("td");
      const button = document.createElement("button");
      button.className = "matrix-cell";
      button.dataset.row = i;
      button.dataset.col = j;
      button.textContent = matrixPercent
        ? `${((100 * value) / total).toLocaleString("es-ES", { maximumFractionDigits: 1 })} %`
        : value;
      const ratio = value / 100;
      button.style.setProperty("--cell-bg", `hsl(142 24% ${18 + ratio * 57}%)`);
      button.style.setProperty(
        "--cell-text",
        value > 38 ? "#122d25" : "#f0ecdd",
      );
      button.setAttribute(
        "aria-label",
        `${labels[i]} clasificada como ${labels[j]}: ${value} fotografías`,
      );
      button.setAttribute(
        "aria-pressed",
        String(chosenCell?.[0] === i && chosenCell?.[1] === j),
      );
      button.addEventListener("click", () => selectMatrixCell(i, j));
      td.append(button);
      tr.append(td);
    });
    tbody.append(tr);
  });
  table.append(tbody);
  document.querySelector("#matriz-interactiva").replaceChildren(table);
  document
    .querySelector("#matriz-conteos")
    .setAttribute("aria-pressed", String(!matrixPercent));
  document
    .querySelector("#matriz-porcentajes")
    .setAttribute("aria-pressed", String(matrixPercent));
}

function selectMatrixCell(row, column) {
  chosenCell = [row, column];
  const { matrix, labels } = window.DATOS.clasificador;
  const count = matrix[row][column];
  const total = matrix[row].reduce((sum, value) => sum + value, 0);
  document.querySelector("#detalle-matriz").textContent =
    `${labels[row]} → ${labels[column]}: ${count} de ${total} fotografías (${((100 * count) / total).toLocaleString("es-ES", { maximumFractionDigits: 1 })} % de esa clase).`;
  document
    .querySelectorAll(".matrix-cell")
    .forEach((button) =>
      button.setAttribute(
        "aria-pressed",
        String(
          Number(button.dataset.row) === row &&
            Number(button.dataset.col) === column,
        ),
      ),
    );
}

function buildInteractiveCurve() {
  const rows = window.DATOS.historial;
  const x = (epoch) => 62 + ((epoch - 1) / 20) * 550;
  const y = (value) => 285 - (value / 0.55) * 235;
  const points = rows
    .map((row) => `${x(row.epoch)},${y(row.val_loss)}`)
    .join(" ");
  const grid = [0.1, 0.2, 0.3, 0.4, 0.5]
    .map(
      (value) =>
        `<line x1="62" x2="612" y1="${y(value)}" y2="${y(value)}" stroke="#d4ddd1"/><text x="48" y="${y(value) + 5}" text-anchor="end">${String(value).replace(".", ",")}</text>`,
    )
    .join("");
  const ticks = [1, 5, 10, 13, 17, 21]
    .map(
      (value) =>
        `<text x="${x(value)}" y="310" text-anchor="middle">${value}</text>`,
    )
    .join("");
  const hits = rows
    .map(
      (row) =>
        `<circle class="epoch-hit" tabindex="0" role="button" data-epoch="${row.epoch}" aria-label="Época ${row.epoch}, pérdida ${row.val_loss.toFixed(4)}" cx="${x(row.epoch)}" cy="${y(row.val_loss)}" r="9" fill="transparent"/>`,
    )
    .join("");
  document.querySelector("#curva-validacion").innerHTML =
    `<svg viewBox="0 0 640 340" role="img" aria-labelledby="titulo-curva"><title id="titulo-curva">Pérdida de validación real durante 21 épocas. Selecciona una época para explorarla.</title><g font-family="Manrope,sans-serif" font-size="15" fill="#485b48">${grid}${ticks}<text x="62" y="24">Pérdida de validación</text><text x="337" y="335" text-anchor="middle">Época</text><line x1="${x(13)}" x2="${x(13)}" y1="40" y2="285" stroke="#a36e3e" stroke-dasharray="5 5"/><text x="${x(13) + 8}" y="49" fill="#946239">Mejor: 13</text><polyline class="chart-line" points="${points}" fill="none" stroke="#175c60" stroke-width="4"/><line id="cursor-epoca" x1="${x(13)}" x2="${x(13)}" y1="60" y2="285" stroke="#175c60" opacity=".3"/><circle id="punto-epoca" cx="${x(13)}" cy="${y(rows[12].val_loss)}" r="6" fill="#a36e3e"/>${hits}</g></svg>`;
  document.querySelectorAll("[data-epoch]").forEach((point) => {
    const select = () => showEpoch(Number(point.dataset.epoch));
    point.addEventListener("mouseenter", select);
    point.addEventListener("focus", select);
    point.addEventListener("click", select);
    point.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        event.stopPropagation();
        select();
      }
    });
  });
  showEpoch(13);
}

function showEpoch(epoch) {
  const row = window.DATOS.historial[epoch - 1];
  document.querySelector("#epoca-curva").value = epoch;
  const x = 62 + ((epoch - 1) / 20) * 550,
    y = 285 - (row.val_loss / 0.55) * 235;
  const dot = document.querySelector("#punto-epoca");
  dot.setAttribute("cx", x);
  dot.setAttribute("cy", y);
  const line = document.querySelector("#cursor-epoca");
  line.setAttribute("x1", x);
  line.setAttribute("x2", x);
  document.querySelector("#detalle-curva").textContent =
    `Época ${epoch} · Pérdida ${row.val_loss.toLocaleString("es-ES", { minimumFractionDigits: 4, maximumFractionDigits: 4 })} · Exactitud de validación ${(100 * row.val_accuracy).toLocaleString("es-ES", { maximumFractionDigits: 2 })} %`;
}

function buildDetectorMetrics() {
  const m = window.DATOS.detector;
  const values = [
    ["mAP@0,50", m.map50],
    ["mAP@0,50:0,95", m.map50_95],
    ["Precisión", m.precision],
    ["Recall", m.recall],
  ];
  const x = (value) => 160 + value * 405;
  const ticks = [0, 0.25, 0.5, 0.75, 1]
    .map(
      (value) =>
        `<line x1="${x(value)}" x2="${x(value)}" y1="30" y2="295" stroke="#436052"/><text x="${x(value)}" y="322" text-anchor="middle">${100 * value}</text>`,
    )
    .join("");
  const rows = values
    .map(([label, value], index) => {
      const y = 65 + index * 62;
      return `<text x="142" y="${y + 5}" text-anchor="end">${label}</text><line x1="160" x2="${x(value)}" y1="${y}" y2="${y}" stroke="${index < 2 ? "#e3a580" : "#baca9d"}" stroke-width="8"/><circle cx="${x(value)}" cy="${y}" r="6" fill="${index < 2 ? "#e3a580" : "#baca9d"}"/><text x="${x(value) + 14}" y="${y + 5}" fill="#f3efdf">${(100 * value).toLocaleString("es-ES", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} %</text>`;
    })
    .join("");
  document.querySelector("#grafico-metricas-detector").innerHTML =
    `<svg viewBox="0 0 660 360" role="img" aria-labelledby="titulo-metricas"><title id="titulo-metricas">Métricas reales del detector en prueba. Eje de 0 a 100 por ciento.</title><g font-family="Manrope,sans-serif" font-size="16" fill="#afc0b1">${ticks}${rows}<text x="365" y="351" text-anchor="middle" font-size="13">Escala porcentual (0-100)</text></g></svg>`;
}

document
  .querySelectorAll("[data-app-step]")
  .forEach((button) =>
    button.addEventListener("click", () =>
      setAppStage(Number(button.dataset.appStep), true),
    ),
  );
document
  .querySelectorAll("[data-class-step]")
  .forEach((button) =>
    button.addEventListener("click", () =>
      setClassStage(Number(button.dataset.classStep), true),
    ),
  );
document
  .querySelectorAll("[data-detect-step]")
  .forEach((button) =>
    button.addEventListener("click", () =>
      setDetectionStage(Number(button.dataset.detectStep)),
    ),
  );
document.querySelector("#profundidad").addEventListener("input", (event) => {
  document
    .querySelector("#capas-red")
    .style.setProperty("--depth", event.target.value + "px");
});
document.querySelector("#repetir-app").addEventListener("click", () => {
  setAppStage(0);
  appPlaying = true;
});
document
  .querySelector("#repetir-clasificacion")
  .addEventListener("click", () => {
    setClassStage(0);
    classPlaying = true;
  });
document.querySelector("#matriz-conteos").addEventListener("click", () => {
  matrixPercent = false;
  buildMatrix();
});
document.querySelector("#matriz-porcentajes").addEventListener("click", () => {
  matrixPercent = true;
  buildMatrix();
});
document
  .querySelector("#epoca-curva")
  .addEventListener("input", (event) => showEpoch(Number(event.target.value)));
document
  .querySelector("#mejor-epoca")
  .addEventListener("click", () => showEpoch(13));

function syncVisuals() {
  const active = document.querySelector(".slide.is-active")?.id;
  const still = motionPreference.matches || staticCapture;
  if (active === "recorrido") {
    setAppStage(still ? 3 : 0);
    appPlaying = !still;
  }
  if (active === "red-clasificadora") {
    setClassStage(still ? 3 : 0);
    classPlaying = !still;
  }
}
document.addEventListener("slidechange", syncVisuals);
setInterval(() => {
  if (motionPreference.matches || staticCapture || document.hidden) return;
  const active = document.querySelector(".slide.is-active")?.id;
  if (active === "recorrido" && appPlaying) {
    setAppStage(Math.min(3, appStage + 1));
    if (appStage === 3) appPlaying = false;
  }
  if (active === "red-clasificadora" && classPlaying) {
    setClassStage(Math.min(3, classStage + 1));
    if (classStage === 3) classPlaying = false;
  }
}, 2400);

buildClassScores();
buildCoordinateDiagram();
buildMatrix();
buildInteractiveCurve();
buildDetectorMetrics();
setAppStage(3);
setClassStage(3);
setDetectionStage(1);
syncVisuals();
