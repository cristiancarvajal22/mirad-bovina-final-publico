package bo.edu.miradabovina

import android.content.Context
import android.graphics.Bitmap
import org.json.JSONArray
import org.json.JSONObject
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.exp

data class Analysis(val decision: Decision, val scores: List<Float>, val boxes: List<Box>, val milliseconds: Long)

class ModelEngine(private val context: Context) : Closeable {
    private var classifier: Interpreter? = null
    private var detector: Interpreter? = null
    private val mean: List<Float>
    private val std: List<Float>
    val thresholds: Thresholds
    private val detectionCount: Int

    init {
        try {
            val metadata = JSONObject(context.assets.open("models/metadata.json").bufferedReader().use { it.readText() })
            require(metadata.getInt("schema_version") == 1) { "Versión de modelos incompatible." }
            require(metadata.getJSONArray("labels").strings() == MODEL_LABELS) { "El orden de clases no coincide." }
            val cls = metadata.getJSONObject("classifier")
            val det = metadata.getJSONObject("detector")
            require(cls.getString("resize") == "stretch" && cls.getString("output") == "logits")
            require(det.getString("resize") == "letterbox" && det.getString("output") == "yolo11_xywh_scores")
            mean = cls.getJSONArray("mean").floats()
            std = cls.getJSONArray("std").floats()
            require(mean.size == 3 && std.size == 3 && std.all { it > 0 && it.isFinite() })
            val t = metadata.getJSONObject("thresholds")
            thresholds = Thresholds(t.getDouble("classification_threshold").toFloat(), t.getDouble("classification_margin").toFloat(),
                t.getDouble("detection_threshold").toFloat(), t.getDouble("nms_iou").toFloat(), t.getInt("max_detections"))
            require(listOf(thresholds.classification, thresholds.margin, thresholds.detection, thresholds.iou).all { it in 0f..1f })
            require(thresholds.limit in 1..1000)
            classifier = load(cls, "classifier.tflite")
            detector = load(det, "lsd_detector.tflite")
            require(classifier!!.getInputTensor(0).shape().contentEquals(intArrayOf(1, 3, 224, 224)))
            require(classifier!!.getOutputTensor(0).shape().contentEquals(intArrayOf(1, 5)))
            require(detector!!.getInputTensor(0).shape().contentEquals(intArrayOf(1, 3, 640, 640)))
            val shape = detector!!.getOutputTensor(0).shape()
            require(shape.size == 3 && shape[0] == 1 && shape[1] == 5 && shape[2] > 0)
            detectionCount = shape[2]
        } catch (error: Exception) {
            close()
            throw IllegalStateException("No hay un paquete de modelos compatible. Ejecuta el entrenamiento, importa sus modelos y vuelve a compilar el APK.", error)
        }
    }

    private fun load(spec: JSONObject, expectedName: String): Interpreter {
        require(spec.getString("file") == expectedName)
        val data = context.assets.open("models/$expectedName").use { it.readBytes() }
        val hash = MessageDigest.getInstance("SHA-256").digest(data).joinToString("") { "%02x".format(it) }
        require(hash == spec.getString("sha256")) { "Los pesos no coinciden con sus metadatos." }
        val buffer = ByteBuffer.allocateDirect(data.size).order(ByteOrder.nativeOrder()).put(data)
        buffer.rewind()
        return Interpreter(buffer, Interpreter.Options().setNumThreads(2)).also {
            require(it.getInputTensor(0).dataType() == DataType.FLOAT32 && it.getOutputTensor(0).dataType() == DataType.FLOAT32)
        }
    }

    @Synchronized fun analyze(photo: Bitmap, mode: Mode): Analysis {
        val start = System.nanoTime()
        val logits = Array(1) { FloatArray(5) }
        requireNotNull(classifier).run(tensorInput(photo, 224, false, mean, std), logits)
        require(logits[0].all { it.isFinite() }) { "El modelo produjo valores inválidos." }
        val peak = logits[0].max()
        val exponential = logits[0].map { exp((it - peak).toDouble()).toFloat() }
        val total = exponential.sum()
        val scores = exponential.map { it / total }
        // No saltarse la detección por una predicción de piel sana.
        val decision = decide(scores, mode)
        val boxes = if (decision.runDetector) locateLesions(photo) else emptyList()
        return Analysis(decision, scores, boxes, (System.nanoTime() - start) / 1_000_000)
    }

    private fun locateLesions(photo: Bitmap): List<Box> {
        val candidates = mutableListOf<Box>()
        for (region in detectionRegions(photo.width, photo.height)) {
            val crop = Bitmap.createBitmap(photo, region.left, region.top, region.width, region.height)
            try {
                val output = ByteBuffer.allocateDirect(5 * detectionCount * 4).order(ByteOrder.nativeOrder())
                requireNotNull(detector).run(tensorInput(crop, 640, true), output)
                output.rewind()
                val raw = FloatArray(5 * detectionCount)
                output.asFloatBuffer().get(raw)
                val boxes = decodeDetections(raw, detectionCount, crop.width, crop.height, thresholds)
                candidates.addAll(boxes.map { moveBoxToPhoto(it, region) })
            } finally {
                if (crop !== photo) crop.recycle()
            }
        }
        return mergeDetections(candidates, thresholds)
    }

    @Synchronized override fun close() {
        classifier?.close(); detector?.close()
        classifier = null; detector = null
    }
}

private fun JSONArray.floats() = (0 until length()).map { getDouble(it).toFloat() }
private fun JSONArray.strings() = (0 until length()).map { getString(it) }

