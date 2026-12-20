package com.offline.faceswap.ai

import android.annotation.SuppressLint
import android.app.AlertDialog
import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.PointF
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.view.MotionEvent
import android.view.View
import android.widget.Toast
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.exifinterface.media.ExifInterface
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import com.offline.faceswap.ai.databinding.ActivityMainBinding
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.max
import kotlin.math.min

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var engine: OnnxFaceSwapEngine
    private val uiScope = CoroutineScope(Dispatchers.Main + Job())

    private var targetBitmap: Bitmap? = null
    private var sourceBitmap: Bitmap? = null
    private var resultBitmap: Bitmap? = null
    private var pendingModelFilename: String? = null

    private val detector by lazy {
        val opts = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .build()
        FaceDetection.getClient(opts)
    }

    private val pickTargetLauncher =
        registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
            if (uri != null) loadPhoto(uri, isTarget = true)
        }

    private val pickSourceLauncher =
        registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
            if (uri != null) loadPhoto(uri, isTarget = false)
        }

    private val importModelLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            val targetName = pendingModelFilename ?: return@registerForActivityResult
            if (uri != null) copyModelIntoAppStorage(uri, targetName)
        }

    @SuppressLint("ClickableViewAccessibility")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        val modelsDir = File(filesDir, "models").apply { mkdirs() }
        engine = OnnxFaceSwapEngine(modelsDir)
        refreshModelStatus()

        binding.btnModels.setOnClickListener { showModelImportDialog() }
        binding.btnPickTarget.setOnClickListener {
            pickTargetLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }
        binding.btnPickSource.setOnClickListener {
            pickSourceLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }
        binding.btnSwap.setOnClickListener { performAiSwap() }
        binding.btnSave.setOnClickListener { saveResultToGallery() }

        binding.btnCompare.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    targetBitmap?.let { binding.ivPreview.setImageBitmap(it) }
                    true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    (resultBitmap ?: targetBitmap)?.let { binding.ivPreview.setImageBitmap(it) }
                    true
                }
                else -> false
            }
        }
    }

    private fun refreshModelStatus() {
        val okColor = ContextCompat.getColor(this, R.color.success)
        val mutedColor = ContextCompat.getColor(this, R.color.text_muted)

        binding.tvModelArcface.setTextColor(if (engine.arcfaceFile.isFile) okColor else mutedColor)
        binding.tvModelArcface.text = (if (engine.arcfaceFile.isFile) "✓ " else "• ") + "w600k_r50"

        binding.tvModelSwapper.setTextColor(if (engine.swapperFile.isFile) okColor else mutedColor)
        binding.tvModelSwapper.text = (if (engine.swapperFile.isFile) "✓ " else "• ") + "inswapper_128"

        binding.tvModelEmap.setTextColor(if (engine.emapFile.isFile) okColor else mutedColor)
        binding.tvModelEmap.text = (if (engine.emapFile.isFile) "✓ " else "• ") + "emap.bin"

        if (engine.hasAllModels()) {
            binding.tvStatus.text = "AI Models Ready (100% Offline CPU)"
            binding.tvStatus.setTextColor(okColor)
        } else {
            binding.tvStatus.text = "Tap 'Models' to import 3 offline files"
            binding.tvStatus.setTextColor(ContextCompat.getColor(this, R.color.warning))
        }
    }

    private fun showModelImportDialog() {
        val items = arrayOf(
            "1. Import w600k_r50.onnx (ArcFace)",
            "2. Import inswapper_128.onnx (Swapper)",
            "3. Import emap.bin (1 MB Matrix)"
        )
        AlertDialog.Builder(this)
            .setTitle("Import Offline AI Models")
            .setItems(items) { _, which ->
                pendingModelFilename = when (which) {
                    0 -> "w600k_r50.onnx"
                    1 -> "inswapper_128.onnx"
                    else -> "emap.bin"
                }
                importModelLauncher.launch(arrayOf("*/*"))
            }
            .setNegativeButton("Close", null)
            .show()
    }

    private fun copyModelIntoAppStorage(uri: Uri, filename: String) {
        setBusy(true, "Importing $filename...")
        uiScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    val dest = File(File(filesDir, "models"), filename)
                    contentResolver.openInputStream(uri)?.use { input ->
                        dest.outputStream().use { output ->
                            input.copyTo(output, bufferSize = 64 * 1024)
                        }
                    } ?: throw IllegalStateException("Cannot read selected file")
                }
                refreshModelStatus()
                setBusy(false, "$filename imported!")
                Toast.makeText(this@MainActivity, "$filename saved offline.", Toast.LENGTH_SHORT).show()
            } catch (e: Exception) {
                setBusy(false, "Import failed")
                Toast.makeText(this@MainActivity, "Error: ${e.localizedMessage}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun loadPhoto(uri: Uri, isTarget: Boolean) {
        setBusy(true, if (isTarget) "Loading target photo..." else "Loading source face...")
        uiScope.launch {
            try {
                val bmp = withContext(Dispatchers.IO) { decodeOrientedBitmap(uri, maxSize = 1440) }
                if (isTarget) {
                    targetBitmap = bmp
                    resultBitmap = null
                    binding.ivPreview.setImageBitmap(bmp)
                    binding.tvPlaceholder.visibility = View.GONE
                    binding.btnSave.isEnabled = false
                    binding.btnCompare.isEnabled = false
                    setBusy(false, "Target loaded (${bmp.width}×${bmp.height})")
                } else {
                    sourceBitmap = bmp
                    setBusy(false, "Source loaded (${bmp.width}×${bmp.height})")
                }
            } catch (e: Exception) {
                setBusy(false, "Image error")
                Toast.makeText(this@MainActivity, "Error: ${e.localizedMessage}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun performAiSwap() {
        if (!engine.hasAllModels()) {
            showModelImportDialog()
            return
        }
        val tgt = targetBitmap
        val src = sourceBitmap
        if (tgt == null || src == null) {
            Toast.makeText(this, "Target aur Source dono photo chunein.", Toast.LENGTH_SHORT).show()
            return
        }

        setBusy(true, "Running offline AI swap (CPU)...")
        uiScope.launch {
            try {
                val tgtFaces = detectFaces(tgt)
                if (tgtFaces.isEmpty()) {
                    setBusy(false, "Target photo me chehra nahi mila")
                    return@launch
                }
                val srcFaces = detectFaces(src)
                if (srcFaces.isEmpty()) {
                    setBusy(false, "Source photo me chehra nahi mila")
                    return@launch
                }

                val tFace = tgtFaces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }!!
                val sFace = srcFaces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }!!

                val tPts = extract5Landmarks(tFace)
                val sPts = extract5Landmarks(sFace)
                if (tPts == null || sPts == null) {
                    setBusy(false, "Need clear front face (5 landmarks)")
                    Toast.makeText(this@MainActivity, "Clear front-facing photo use karein.", Toast.LENGTH_LONG).show()
                    return@launch
                }

                val swapped = withContext(Dispatchers.Default) {
                    engine.swap(src, sPts, tgt, tPts)
                }

                resultBitmap = swapped
                binding.ivPreview.setImageBitmap(swapped)
                binding.btnSave.isEnabled = true
                binding.btnCompare.isEnabled = true
                setBusy(false, "AI Swap complete! Hold 'Original' to compare.")
            } catch (e: Exception) {
                setBusy(false, "AI Swap failed")
                Toast.makeText(this@MainActivity, "Error: ${e.localizedMessage}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun extract5Landmarks(face: Face): Array<PointF>? {
        val le = face.getLandmark(FaceLandmark.LEFT_EYE)?.position ?: return null
        val re = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position ?: return null
        val no = face.getLandmark(FaceLandmark.NOSE_BASE)?.position ?: return null
        val lm = face.getLandmark(FaceLandmark.MOUTH_LEFT)?.position ?: return null
        val rm = face.getLandmark(FaceLandmark.MOUTH_RIGHT)?.position ?: return null
        // Mirror check: ML Kit's LEFT_EYE is the subject's left eye (appears on right side in image)
        return arrayOf(re, le, no, rm, lm)
    }

    private suspend fun detectFaces(bitmap: Bitmap): List<Face> =
        suspendCancellableCoroutine { cont ->
            val input = InputImage.fromBitmap(bitmap, 0)
            detector.process(input)
                .addOnSuccessListener { faces -> cont.resume(faces) }
                .addOnFailureListener { exc -> cont.resumeWithException(exc) }
        }

    private fun saveResultToGallery() {
        val bmp = resultBitmap ?: return
        setBusy(true, "Saving to Gallery...")
        uiScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    val fileName = "FaceSwapAI_${System.currentTimeMillis()}.jpg"
                    val values = ContentValues().apply {
                        put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
                        put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/OfflineFaceSwapAI")
                            put(MediaStore.Images.Media.IS_PENDING, 1)
                        }
                    }
                    val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                        ?: throw IllegalStateException("Could not create MediaStore entry")
                    contentResolver.openOutputStream(uri)?.use { out ->
                        bmp.compress(Bitmap.CompressFormat.JPEG, 95, out)
                    }
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        values.clear()
                        values.put(MediaStore.Images.Media.IS_PENDING, 0)
                        contentResolver.update(uri, values, null, null)
                    }
                }
                setBusy(false, "Saved in Pictures/OfflineFaceSwapAI")
                Toast.makeText(this@MainActivity, "Gallery me save ho gaya!", Toast.LENGTH_SHORT).show()
            } catch (e: Exception) {
                setBusy(false, "Save failed")
                Toast.makeText(this@MainActivity, "Save error: ${e.localizedMessage}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun decodeOrientedBitmap(uri: Uri, maxSize: Int): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }

        var sample = 1
        while (max(bounds.outWidth, bounds.outHeight) / sample > maxSize) sample *= 2
        val raw = contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
        } ?: throw IllegalArgumentException("Unreadable image")

        val rotation = contentResolver.openInputStream(uri)?.use {
            val exif = ExifInterface(it)
            when (exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
                ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                else -> 0f
            }
        } ?: 0f

        val scaled = if (max(raw.width, raw.height) > maxSize) {
            val ratio = min(maxSize.toFloat() / raw.width, maxSize.toFloat() / raw.height)
            Bitmap.createScaledBitmap(raw, (raw.width * ratio).toInt(), (raw.height * ratio).toInt(), true)
        } else {
            raw
        }

        if (rotation == 0f) return scaled
        return Bitmap.createBitmap(scaled, 0, 0, scaled.width, scaled.height, Matrix().apply { postRotate(rotation) }, true)
    }

    private fun setBusy(busy: Boolean, status: String) {
        binding.progressBar.visibility = if (busy) View.VISIBLE else View.GONE
        binding.btnSwap.isEnabled = !busy
        binding.btnPickTarget.isEnabled = !busy
        binding.btnPickSource.isEnabled = !busy
        binding.btnModels.isEnabled = !busy
        binding.tvStatus.text = status
    }

    override fun onDestroy() {
        super.onDestroy()
        detector.close()
        engine.close()
    }
}
