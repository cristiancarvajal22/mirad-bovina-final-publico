package bo.edu.miradabovina

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import java.nio.ByteBuffer
import java.nio.ByteOrder

fun readPhoto(context: Context, uri: Uri): Bitmap {
    val resolver = context.contentResolver
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    resolver.openInputStream(uri).use { requireNotNull(it) { "No se pudo abrir la fotografía." }; BitmapFactory.decodeStream(it, null, bounds) }
    require(bounds.outWidth > 0 && bounds.outHeight > 0) { "El formato no es compatible. Usa una fotografía JPEG, PNG o WEBP." }
    require(bounds.outWidth >= 224 && bounds.outHeight >= 224) { "Necesitamos una fotografía de al menos 224 × 224 píxeles." }
    require(bounds.outWidth.toLong() * bounds.outHeight <= 24_000_000L) { "La imagen supera 24 megapíxeles. Elige una copia más pequeña." }
    var sample = 1
    while (maxOf(bounds.outWidth, bounds.outHeight) / sample > 2048) sample *= 2
    val options = BitmapFactory.Options().apply { inSampleSize = sample; inPreferredConfig = Bitmap.Config.ARGB_8888 }
    val decoded = resolver.openInputStream(uri).use { BitmapFactory.decodeStream(it, null, options) }
        ?: error("El archivo no es una fotografía compatible.")
    val orientation = resolver.openInputStream(uri).use {
        if (it == null) ExifInterface.ORIENTATION_NORMAL
        else ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
    }
    val matrix = Matrix()
    when (orientation) {
        ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.setScale(-1f, 1f)
        ExifInterface.ORIENTATION_ROTATE_180 -> matrix.setRotate(180f)
        ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.setScale(1f, -1f)
        ExifInterface.ORIENTATION_TRANSPOSE -> { matrix.setRotate(90f); matrix.postScale(-1f, 1f) }
        ExifInterface.ORIENTATION_ROTATE_90 -> matrix.setRotate(90f)
        ExifInterface.ORIENTATION_TRANSVERSE -> { matrix.setRotate(-90f); matrix.postScale(-1f, 1f) }
        ExifInterface.ORIENTATION_ROTATE_270 -> matrix.setRotate(-90f)
    }
    return if (matrix.isIdentity) decoded else {
        Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, matrix, true).also {
            if (it !== decoded) decoded.recycle()
        }
    }
}

fun tensorInput(photo: Bitmap, side: Int, letterbox: Boolean,
                mean: List<Float> = listOf(0f, 0f, 0f), std: List<Float> = listOf(1f, 1f, 1f)): ByteBuffer {
    val prepared: Bitmap
    if (letterbox) {
        val g = letterboxGeometry(photo.width, photo.height, side)
        prepared = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(prepared)
        canvas.drawColor(Color.rgb(114, 114, 114))
        val scaled = Bitmap.createScaledBitmap(photo, g.width, g.height, true)
        canvas.drawBitmap(scaled, g.left.toFloat(), g.top.toFloat(), Paint(Paint.FILTER_BITMAP_FLAG))
        if (scaled !== photo) scaled.recycle()
    } else prepared = Bitmap.createScaledBitmap(photo, side, side, true)
    val pixels = IntArray(side * side)
    prepared.getPixels(pixels, 0, side, 0, 0, side, side)
    val buffer = ByteBuffer.allocateDirect(3 * side * side * 4).order(ByteOrder.nativeOrder())
    // NCHW: recorrer canales completos, no intercalar RGB.
    for (channel in 0..2) {
        for (pixel in pixels) buffer.putFloat(normalizedChannel(pixel, channel, mean[channel], std[channel]))
    }
    if (prepared !== photo) prepared.recycle()
    buffer.rewind()
    return buffer
}

