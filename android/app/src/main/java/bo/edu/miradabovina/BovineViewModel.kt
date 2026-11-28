package bo.edu.miradabovina

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class BovineViewModel(application: Application) : AndroidViewModel(application) {
    var photo by mutableStateOf<Bitmap?>(null); private set
    var analysis by mutableStateOf<Analysis?>(null); private set
    var mode by mutableStateOf(Mode.EYE); private set
    var busy by mutableStateOf(true); private set
    var ready by mutableStateOf(false); private set
    var error by mutableStateOf<String?>(null); private set
    private var engine: ModelEngine? = null

    init {
        viewModelScope.launch {
            var pending: ModelEngine? = null
            try {
                withContext(Dispatchers.IO) { pending = ModelEngine(getApplication()) }
                engine = pending
                ready = true
            } catch (exception: Exception) {
                withContext(NonCancellable + Dispatchers.IO) { pending?.close() }
                if (exception is CancellationException) throw exception
                ready = false
            } finally { busy = false }
        }
    }

    fun selectMode(value: Mode) { if (!busy) { mode = value; analysis = null; error = null } }
    fun showError(message: String) { error = message }
    fun load(uri: Uri) {
        if (busy) return
        busy = true; error = null; analysis = null; photo = null
        viewModelScope.launch {
            try { photo = withContext(Dispatchers.IO) { readPhoto(getApplication(), uri) } }
            catch (exception: CancellationException) { throw exception }
            catch (exception: Exception) { error = exception.message ?: "No se pudo leer la fotografía." }
            finally { busy = false }
        }
    }

    fun analyze() {
        val input = photo ?: return
        val selectedEngine = engine ?: return
        if (!ready || busy) return
        busy = true; error = null; analysis = null
        val selectedMode = mode
        viewModelScope.launch {
            try { analysis = withContext(Dispatchers.Default) { selectedEngine.analyze(input, selectedMode) } }
            catch (exception: CancellationException) { throw exception }
            catch (exception: Exception) { error = exception.message ?: "No se pudo analizar la fotografía." }
            finally { busy = false }
        }
    }

    override fun onCleared() {
        val ownedEngine = engine
        engine = null
        // El cierre espera a la inferencia sincronizada; nunca bloquear la UI.
        if (ownedEngine != null) Thread({ ownedEngine.close() }, "bovino-model-close").start()
        super.onCleared()
    }
}

