package bo.edu.miradabovina

import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.relocation.BringIntoViewRequester
import androidx.compose.foundation.relocation.bringIntoViewRequester
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import androidx.lifecycle.viewmodel.compose.viewModel
import java.io.File
import kotlin.math.min

private val Green = Color(0xFF19533D)
private val Cream = Color(0xFFF7F6F0)
private val Ink = Color(0xFF1F3028)
private val Muted = Color(0xFF5C6C62)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = lightColorScheme(primary = Green, background = Cream, surface = Cream,
                onBackground = Ink, onSurface = Ink, secondary = Color(0xFF795B28))) {
                Surface(Modifier.fillMaxSize(), color = Cream) { BovineScreen() }
            }
        }
    }
}

@Composable private fun BovineScreen(model: BovineViewModel = viewModel()) {
    val context = LocalContext.current
    val resultRequester = remember { BringIntoViewRequester() }
    LaunchedEffect(model.analysis) {
        if (model.analysis != null) resultRequester.bringIntoView()
    }
    var pendingCameraUri by rememberSaveable { mutableStateOf<String?>(null) }
    val gallery = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri -> uri?.let(model::load) }
    val camera = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { success ->
        if (success) pendingCameraUri?.let { model.load(Uri.parse(it)) }
        pendingCameraUri = null
    }
    Column(Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.safeDrawing)
        .verticalScroll(rememberScrollState()).padding(horizontal = 24.dp, vertical = 20.dp),
        verticalArrangement = Arrangement.spacedBy(20.dp)) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
            Text("MIRADA BOVINA", color = Green, fontSize = 13.sp, fontWeight = FontWeight.Bold, letterSpacing = 2.sp)
            Surface(color = Color(0xFFE4EDE4), shape = RoundedCornerShape(20.dp)) {
                Text("Sin conexión", Modifier.padding(horizontal = 12.dp, vertical = 6.dp), color = Green, fontSize = 12.sp)
            }
        }
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Una fotografía.\nUna observación.", fontSize = 32.sp, lineHeight = 37.sp, fontWeight = FontWeight.SemiBold)
            Text("Observa la piel o los ojos de tu ganado con apoyo de inteligencia artificial.", color = Muted, lineHeight = 23.sp)
        }
        if (!model.ready && !model.busy) {
            Surface(color = Color(0xFFEEE7D5), shape = RoundedCornerShape(12.dp)) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("Entrenamiento pendiente", fontWeight = FontWeight.SemiBold)
                    Text("Esta instalación aún no incluye los modelos entrenados. El análisis se habilitará al incorporarlos al APK.", fontSize = 14.sp, lineHeight = 21.sp)
                }
            }
        }
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("¿Qué vas a observar?", fontWeight = FontWeight.SemiBold)
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                FilterChip(selected = model.mode == Mode.EYE, onClick = { model.selectMode(Mode.EYE) }, enabled = !model.busy, label = { Text("Ojos") })
                FilterChip(selected = model.mode == Mode.SKIN, onClick = { model.selectMode(Mode.SKIN) }, enabled = !model.busy, label = { Text("Piel") })
            }
            Text(if (model.mode == Mode.EYE) "Acerca la cámara al ojo completo. Evita reflejos y flash directo."
                 else "Fotografía la piel con buena luz y suficiente detalle para distinguir las lesiones.", color = Muted, fontSize = 14.sp, lineHeight = 21.sp)
        }
        if (model.analysis == null) PhotoPanel(model)
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            OutlinedButton(modifier = Modifier.weight(1f), enabled = !model.busy, onClick = {
                try {
                    val folder = File(context.cacheDir, "photos").apply { mkdirs() }
                    // Solo se conserva la captura más reciente de esta app.
                    folder.listFiles()?.filter { it.name.startsWith("capture-") }?.forEach { it.delete() }
                    val photo = File.createTempFile("capture-", ".jpg", folder)
                    val uri = FileProvider.getUriForFile(context, "${context.packageName}.files", photo)
                    pendingCameraUri = uri.toString()
                    camera.launch(uri)
                } catch (_: Exception) { model.showError("No se pudo abrir la cámara. Puedes elegir una foto de la galería.") }
            }) { Text("Tomar foto") }
            OutlinedButton(modifier = Modifier.weight(1f), enabled = !model.busy, onClick = {
                try { gallery.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }
                catch (_: Exception) { model.showError("No se pudo abrir la galería.") }
            }) { Text("Elegir foto") }
        }
        Button(modifier = Modifier.fillMaxWidth().heightIn(min = 52.dp), enabled = model.ready && model.photo != null && !model.busy,
            shape = RoundedCornerShape(12.dp), onClick = model::analyze) { Text("Analizar fotografía", fontSize = 16.sp) }
        if (model.busy) Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
            CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
            Text("Preparando el análisis…", color = Muted)
        }
        model.error?.let { Text(it, color = MaterialTheme.colorScheme.error, lineHeight = 22.sp) }
        model.analysis?.let { result ->
            Column(Modifier.fillMaxWidth().bringIntoViewRequester(resultRequester),
                verticalArrangement = Arrangement.spacedBy(12.dp)) {
                ResultPanel(result)
                PhotoPanel(model)
            }
        }
        HorizontalDivider(color = Color(0xFFD9DFD6))
        Text("Herramienta de apoyo visual. No reemplaza el diagnóstico veterinario. Las fotografías se procesan en este dispositivo.",
            color = Muted, fontSize = 12.sp, lineHeight = 18.sp)
        Spacer(Modifier.height(8.dp))
    }
}

@Composable private fun PhotoPanel(model: BovineViewModel) {
    Surface(shape = RoundedCornerShape(16.dp), color = Color(0xFFE8EBE1)) {
        Box(Modifier.fillMaxWidth().height(if (model.analysis == null) 300.dp else 380.dp), contentAlignment = Alignment.Center) {
            val photo = model.photo
            if (photo == null) Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Tu fotografía aparecerá aquí", fontWeight = FontWeight.Medium, color = Green)
                Text("Una zona por fotografía", fontSize = 13.sp, color = Muted)
            } else {
                Image(photo.asImageBitmap(), contentDescription = "Fotografía seleccionada para observar ${if (model.mode == Mode.EYE) "el ojo" else "la piel"}",
                    modifier = Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
                val boxes = model.analysis?.boxes.orEmpty()
                Canvas(Modifier.fillMaxSize()) {
                    val scale = min(size.width / photo.width, size.height / photo.height)
                    val dx = (size.width - photo.width * scale) / 2
                    val dy = (size.height - photo.height * scale) / 2
                    for (box in boxes) drawRect(Color(0xFFFF5238), Offset(dx + box.left * scale, dy + box.top * scale),
                        Size((box.right-box.left) * scale, (box.bottom-box.top) * scale), style = Stroke(2.dp.toPx()))
                }
            }
        }
    }
}

@Composable private fun ResultPanel(result: Analysis) {
    val background = when (result.decision.label) {
        "PielConLSD", "OjoRosado" -> Color(0xFFF8E5DE)
        "PielSana", "OjoSano" -> Color(0xFFE4EDE4)
        else -> Color(0xFFF0E8D2)
    }
    Surface(color = background, shape = RoundedCornerShape(14.dp)) {
        Text(resultTitle(result.decision.label), Modifier.padding(18.dp), fontSize = 21.sp, fontWeight = FontWeight.SemiBold)
    }
}
