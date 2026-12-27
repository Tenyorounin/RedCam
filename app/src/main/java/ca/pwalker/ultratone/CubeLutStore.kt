package ca.pwalker.ultratone

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import java.io.File
import java.util.UUID

/** Bundled LUTs are read on demand; imported LUTs remain in private app storage. */
internal class CubeLutStore(private val context: Context) {
    data class Entry(val id: String, val name: String, val builtIn: Boolean = false, val adaptedFromSlay: Boolean = false)
    private val directory = File(context.filesDir, "colour-luts").apply { mkdirs() }

    fun entries(): List<Entry> {
        val builtIns = BuiltInLutCatalog.looks.map {
            Entry(it.id, it.title, builtIn = true, adaptedFromSlay = it.adaptedFromSlay)
        }
        val imported = directory.listFiles().orEmpty()
            .filter { it.isFile && it.extension == "cube" && validId(it.nameWithoutExtension) }
            .map { file ->
                Entry(file.nameWithoutExtension, nameFile(file.nameWithoutExtension).takeIf { it.isFile }
                    ?.let { runCatching { it.readText().trim().take(100) }.getOrNull() }
                    ?.ifBlank { "Imported LUT" } ?: "Imported LUT")
            }.sortedWith(compareBy(String.CASE_INSENSITIVE_ORDER) { entry: Entry -> entry.name })
        return builtIns + imported
    }

    fun load(id: String): CubeLut {
        BuiltInLutCatalog.find(id)?.let { look ->
            return context.assets.open(look.assetPath).use { CubeLut.readPackedBuiltIn(it, look.title) }.also {
                it.prepareLivePreview(previewCacheFile(id), look.packedBytes, look.fingerprint)
            }
        }
        val file = cubeFile(id)
        return file.bufferedReader().use { CubeLut.parse(it) }.also {
            // load/import run on lutExecutor. Warm or restore the preview before
            // posting the original full-resolution cube to the UI.
            it.prepareLivePreview(file, previewCacheFile(id))
        }
    }

    fun importLut(uri: Uri): Pair<Entry, CubeLut> {
        val id = UUID.randomUUID().toString()
        val temporary = File(directory, "$id.tmp")
        val final = cubeFile(id)
        try {
            val displayName = runCatching {
                context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                    ?.use { if (it.moveToFirst()) it.getString(0) else null }
            }.getOrNull()
            val stream = context.contentResolver.openInputStream(uri) ?: error("Could not open LUT")
            stream.use { input ->
                temporary.outputStream().buffered().use { out ->
                    val buffer = ByteArray(32 * 1024)
                    var total = 0L
                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        total += count
                        require(total <= CubeLut.MAX_FILE_BYTES) { "LUT file is larger than 32 MiB" }
                        out.write(buffer, 0, count)
                    }
                }
            }
            val lut = temporary.bufferedReader().use { CubeLut.parse(it) }
            val name = (lut.title ?: displayName?.substringBeforeLast('.') ?: "Imported LUT").trim().take(100)
                .ifBlank { "Imported LUT" }
            check(temporary.renameTo(final)) { "Could not save imported LUT" }
            try {
                rename(id, name)
                lut.prepareLivePreview(final, previewCacheFile(id))
            } catch (e: Exception) {
                final.delete()
                nameFile(id).delete()
                previewCacheFile(id).delete()
                throw e
            }
            return Entry(id, name) to lut
        } finally { temporary.delete() }
    }

    fun rename(id: String, name: String) {
        require(cubeFile(id).isFile) { "LUT no longer exists" }
        val clean = name.trim().replace(Regex("[\\r\\n\\t]"), " ").take(100)
        require(clean.isNotBlank()) { "Enter a LUT name" }
        nameFile(id).writeText(clean)
    }

    fun remove(id: String) {
        val file = cubeFile(id)
        check(!file.exists() || file.delete()) { "Could not remove LUT" }
        nameFile(id).delete()
        val cache = previewCacheFile(id)
        cache.delete()
        File(cache.parentFile, cache.name + ".tmp").delete()
    }

    private fun validId(id: String) = runCatching { UUID.fromString(id).toString() == id }.getOrDefault(false)
    private fun cubeFile(id: String): File { require(validId(id)); return File(directory, "$id.cube") }
    private fun nameFile(id: String): File { require(validId(id)); return File(directory, "$id.name") }
    private fun previewCacheFile(id: String): File {
        require(validId(id) || BuiltInLutCatalog.find(id) != null)
        return File(directory, "$id.preview33")
    }
}
