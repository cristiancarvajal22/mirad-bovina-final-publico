package bo.edu.miradabovina

import org.json.JSONArray
import org.junit.Assert.*
import org.junit.Test

class LogicTest {
    @Test fun usesRgbAndImageNetNormalizationExactlyOnce() {
        val red = 0xFFFF0000.toInt()
        assertEquals((1f - .485f) / .229f, normalizedChannel(red, 0, .485f, .229f), .00001f)
        assertEquals(-.456f / .224f, normalizedChannel(red, 1, .456f, .224f), .00001f)
        assertEquals(-.406f / .225f, normalizedChannel(red, 2, .406f, .225f), .00001f)
        assertEquals(1f, normalizedChannel(red, 0, 0f, 1f), .00001f)
    }

    @Test fun sameDecisionsAsTrainingPipeline() {
        val json = javaClass.classLoader!!.getResourceAsStream("decision_cases.json")!!.bufferedReader().use { it.readText() }
        val cases = JSONArray(json)
        for (i in 0 until cases.length()) {
            val item = cases.getJSONObject(i)
            val values = item.getJSONArray("scores")
            val scores = (0 until 5).map { values.getDouble(it).toFloat() }
            val decision = decide(scores, if (item.getString("mode") == "eye") Mode.EYE else Mode.SKIN)
            assertEquals(item.getString("name"), item.getString("label"), decision.label)
            assertEquals(item.getBoolean("run_detector"), decision.runDetector)
        }
    }

    @Test fun landscapeAndPortraitGeometry() {
        assertEquals(Geometry(640, 320, 0, 160, .5f, .5f), letterboxGeometry(1280, 640))
        assertEquals(Geometry(320, 640, 160, 0, .5f, .5f), letterboxGeometry(640, 1280))
        val odd = letterboxGeometry(1001, 667)
        assertEquals(640, odd.width)
        assertEquals(426, odd.height)
        assertEquals(107, odd.top)
    }

    @Test fun mapsBoxesToOriginalPhotoAndRemovesOverlap() {
        val raw = floatArrayOf(320f, 322f, 400f, 320f, 322f, 350f, 100f, 100f, 40f,
            80f, 80f, 40f, .9f, .8f, .1f)
        val boxes = decodeDetections(raw, 3, 1280, 640, Thresholds())
        assertEquals(1, boxes.size)
        assertEquals(540f, boxes[0].left, .001f)
        assertEquals(240f, boxes[0].top, .001f)
        assertEquals(740f, boxes[0].right, .001f)
        assertEquals(400f, boxes[0].bottom, .001f)
    }

    @Test fun rejectsPaddingOnlyBoxes() {
        val boxes = decodeDetections(floatArrayOf(100f, 10f, 20f, 10f, .9f), 1, 1280, 640, Thresholds())
        assertTrue(boxes.isEmpty())
    }

    @Test fun retainsSeparateLesions() {
        val raw = floatArrayOf(100f, 500f, 300f, 300f, 20f, 20f, 20f, 20f, .9f, .8f)
        assertEquals(2, decodeDetections(raw, 2, 640, 640, Thresholds()).size)
    }

    @Test fun croppedDetectionsReturnToPhotoAndDoNotDuplicateLesions() {
        val regions = detectionRegions(1000, 600)
        assertEquals(5, regions.size)
        assertEquals(PhotoRegion(350, 210, 650, 390), regions.last())
        assertEquals(listOf(PhotoRegion(0, 0, 224, 224)), detectionRegions(224, 224))
        val cropped = moveBoxToPhoto(Box(50f, 40f, 80f, 70f, .9f), regions.last())
        assertEquals(Box(400f, 250f, 430f, 280f, .9f), cropped)
        val full = Box(401f, 251f, 431f, 281f, .8f)
        val distinct = Box(100f, 100f, 120f, 120f, .7f)
        assertEquals(listOf(cropped, distinct), mergeDetections(listOf(full, cropped, distinct), Thresholds()))
    }

    @Test(expected = IllegalArgumentException::class) fun rejectsNonFiniteClassification() {
        decide(listOf(Float.NaN, .1f, .1f, .1f, .1f), Mode.EYE)
    }
}

