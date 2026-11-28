package bo.edu.miradabovina

import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

val MODEL_LABELS = listOf("PielSana", "PielConLSD", "NoValido", "OjoRosado", "OjoSano")
enum class Mode { EYE, SKIN }
data class Thresholds(val classification: Float = .7f, val margin: Float = .15f,
                      val detection: Float = .25f, val iou: Float = .45f, val limit: Int = 100)
data class Box(val left: Float, val top: Float, val right: Float, val bottom: Float, val score: Float)
data class Geometry(val width: Int, val height: Int, val left: Int, val top: Int, val scaleX: Float, val scaleY: Float)
data class PhotoRegion(val left: Int, val top: Int, val width: Int, val height: Int)
data class Decision(val label: String, val runDetector: Boolean)

fun normalizedChannel(argb: Int, channel: Int, mean: Float, std: Float): Float =
    ((((argb shr ((2 - channel) * 8)) and 255) / 255f) - mean) / std

fun letterboxGeometry(width: Int, height: Int, side: Int = 640): Geometry {
    require(width > 0 && height > 0 && side > 0)
    val scale = min(side.toDouble() / width, side.toDouble() / height)
    val w = max(1, (width * scale).roundToInt())
    val h = max(1, (height * scale).roundToInt())
    return Geometry(w, h, (side - w) / 2, (side - h) / 2, w.toFloat() / width, h.toFloat() / height)
}

fun intersectionOverUnion(a: Box, b: Box): Float {
    val overlap = max(0f, min(a.right, b.right) - max(a.left, b.left)) *
        max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
    val union = max(0f, a.right - a.left) * max(0f, a.bottom - a.top) +
        max(0f, b.right - b.left) * max(0f, b.bottom - b.top) - overlap
    return if (union > 0f) overlap / union else 0f
}

fun detectionRegions(width: Int, height: Int): List<PhotoRegion> {
    require(width > 0 && height > 0)
    val regions = mutableListOf(PhotoRegion(0, 0, width, height))
    if (min(width, height) < 320) return regions
    // Foto completa + cuatro zonas solapadas para conservar detalle de bultos pequeños.
    val w = (width * .65f).roundToInt()
    val h = (height * .65f).roundToInt()
    for (top in listOf(0, height - h)) {
        for (left in listOf(0, width - w)) regions.add(PhotoRegion(left, top, w, h))
    }
    return regions
}

fun moveBoxToPhoto(box: Box, region: PhotoRegion): Box = box.copy(
    left = box.left + region.left, top = box.top + region.top,
    right = box.right + region.left, bottom = box.bottom + region.top)

fun mergeDetections(candidates: List<Box>, thresholds: Thresholds): List<Box> {
    val kept = mutableListOf<Box>()
    for (box in candidates.sortedByDescending { it.score }) {
        if (kept.all { intersectionOverUnion(box, it) <= thresholds.iou }) {
            kept.add(box)
            if (kept.size >= thresholds.limit) break
        }
    }
    return kept
}

fun decodeDetections(raw: FloatArray, count: Int, width: Int, height: Int, thresholds: Thresholds): List<Box> {
    require(count > 0 && raw.size == 5 * count)
    val g = letterboxGeometry(width, height)
    val candidates = (0 until count).mapNotNull { index ->
        val x = raw[index]; val y = raw[count + index]
        val w = raw[2 * count + index]; val h = raw[3 * count + index]; val score = raw[4 * count + index]
        if (!listOf(x, y, w, h, score).all { it.isFinite() } || score < thresholds.detection || w <= 0 || h <= 0) null
        else {
            val box = Box(((x - w / 2 - g.left) / g.scaleX).coerceIn(0f, width.toFloat()),
                ((y - h / 2 - g.top) / g.scaleY).coerceIn(0f, height.toFloat()),
                ((x + w / 2 - g.left) / g.scaleX).coerceIn(0f, width.toFloat()),
                ((y + h / 2 - g.top) / g.scaleY).coerceIn(0f, height.toFloat()), score)
            if (box.right > box.left && box.bottom > box.top) box else null
        }
    }
    return mergeDetections(candidates, thresholds)
}

fun decide(scores: List<Float>, mode: Mode): Decision {
    require(scores.size == 5 && scores.all { it.isFinite() && it in 0f..1f })
    val first = scores.indices.maxBy { scores[it] }
    var label = MODEL_LABELS[first]
    if (label == "NoValido" || mode == Mode.EYE && label.startsWith("Piel") ||
        mode == Mode.SKIN && label.startsWith("Ojo")) label = "NoValido"
    // La clase y las cajas son tareas distintas: no inventar ubicaciones
    // ni cambiar la clase porque el detector haya omitido un bulto.
    return Decision(label, mode == Mode.SKIN && label != "NoValido")
}

fun resultTitle(label: String): String = when (label) {
    "PielConLSD" -> "Piel con LSD"
    "PielSana" -> "Piel sana"
    "OjoRosado" -> "Ojo rosado"
    "OjoSano" -> "Ojo sano"
    else -> "Imagen no válida"
}
