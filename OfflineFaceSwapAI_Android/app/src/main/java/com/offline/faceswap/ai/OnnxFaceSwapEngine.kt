package com.offline.faceswap.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.BlurMaskFilter
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RectF
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Real on-device ONNX Runtime (CPU) inference engine for InsightFace:
 * 1) w600k_r50.onnx (112x112 RGB -> 512-d L2-normalized embedding)
 * 2) emap.bin (512x512 float32 projection matrix extracted from inswapper_128.onnx)
 * 3) inswapper_128.onnx (target 128x128 RGB + latent 512-d -> swapped 128x128 RGB)
 */
class OnnxFaceSwapEngine(private val modelsDir: File) {

    val arcfaceFile get() = File(modelsDir, "w600k_r50.onnx")
    val swapperFile get() = File(modelsDir, "inswapper_128.onnx")
    val emapFile get() = File(modelsDir, "emap.bin")

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var arcfaceSession: OrtSession? = null
    private var swapperSession: OrtSession? = null
    private var emap: FloatArray? = null

    fun hasAllModels(): Boolean =
        arcfaceFile.isFile && swapperFile.isFile && emapFile.isFile

    private fun ensureLoaded() {
        if (!hasAllModels()) {
            throw IllegalStateException("All 3 offline model files are required: w600k_r50.onnx, inswapper_128.onnx, emap.bin")
        }
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(max(1, Runtime.getRuntime().availableProcessors() - 1))
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        if (arcfaceSession == null) {
            arcfaceSession = env.createSession(arcfaceFile.absolutePath, opts)
        }
        if (swapperSession == null) {
            swapperSession = env.createSession(swapperFile.absolutePath, opts)
        }
        if (emap == null) {
            val bytes = emapFile.readBytes()
            val expectedBytes = 512 * 512 * 4
            require(bytes.size == expectedBytes) {
                "Invalid emap.bin size: ${bytes.size} bytes (expected $expectedBytes)"
            }
            val fb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            val arr = FloatArray(512 * 512)
            fb.get(arr)
            emap = arr
        }
    }

    fun swap(
        sourceBitmap: Bitmap,
        sourceLandmarks: Array<PointF>,
        targetBitmap: Bitmap,
        targetLandmarks: Array<PointF>
    ): Bitmap {
        ensureLoaded()

        // 1. Align source face to 112x112 and extract ArcFace embedding
        val srcMat = SimilarityTransform.estimate(sourceLandmarks, SimilarityTransform.ARCFACE_112)
        val alignedSrc112 = warpBitmap(sourceBitmap, srcMat, 112, 112)
        val embedding = runArcFace(alignedSrc112)

        // 2. Project embedding via emap matrix (latent = l2norm(embedding @ emap))
        val latent = projectLatent(embedding, emap!!)

        // 3. Align target face to 128x128 and run inswapper_128.onnx
        val tgtMat = SimilarityTransform.estimate(targetLandmarks, SimilarityTransform.INSWAPPER_128)
        val alignedTgt128 = warpBitmap(targetBitmap, tgtMat, 128, 128)
        val swapped128 = runInSwapper(alignedTgt128, latent)

        // 4. Feathered paste-back onto full-resolution target photo via inverse matrix
        val invMat = Matrix()
        if (!tgtMat.invert(invMat)) {
            throw IllegalStateException("Could not invert face alignment matrix")
        }

        val masked128 = applySoftMask(swapped128)
        val output = targetBitmap.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(output)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(masked128, invMat, paint)
        return output
    }

    private fun runArcFace(bmp112: Bitmap): FloatArray {
        val session = arcfaceSession!!
        val inputName = session.inputNames.iterator().next()
        val chw = bitmapToChwBuffer(bmp112, normalizeArcFace = true)
        val tensor = OnnxTensor.createTensor(env, chw, longArrayOf(1, 3, 112, 112))
        tensor.use {
            session.run(mapOf(inputName to tensor)).use { results ->
                val out = results[0].value as Array<FloatArray>
                return l2Normalize(out[0])
            }
        }
    }

    private fun projectLatent(normEmb: FloatArray, emapMatrix: FloatArray): FloatArray {
        val latent = FloatArray(512)
        for (j in 0 until 512) {
            var sum = 0.0
            for (i in 0 until 512) {
                sum += normEmb[i] * emapMatrix[i * 512 + j]
            }
            latent[j] = sum.toFloat()
        }
        return l2Normalize(latent)
    }

    private fun runInSwapper(tgt128: Bitmap, latent512: FloatArray): Bitmap {
        val session = swapperSession!!
        val inputNames = session.inputNames.toList()
        val targetName = inputNames.find { it.contains("target", ignoreCase = true) } ?: inputNames[0]
        val sourceName = inputNames.find { it.contains("source", ignoreCase = true) } ?: inputNames[1]

        val tgtBuffer = bitmapToChwBuffer(tgt128, normalizeArcFace = false)
        val srcBuffer = FloatBuffer.wrap(latent512)

        val tgtTensor = OnnxTensor.createTensor(env, tgtBuffer, longArrayOf(1, 3, 128, 128))
        val srcTensor = OnnxTensor.createTensor(env, srcBuffer, longArrayOf(1, 512))

        tgtTensor.use { tT ->
            srcTensor.use { sT ->
                session.run(mapOf(targetName to tT, sourceName to sT)).use { results ->
                    @Suppress("UNCHECKED_CAST")
                    val out = results[0].value as Array<Array<Array<FloatArray>>>
                    return chwArrayToBitmap(out[0], 128, 128)
                }
            }
        }
    }

    private fun warpBitmap(src: Bitmap, matrix: Matrix, w: Int, h: Int): Bitmap {
        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(src, matrix, paint)
        return out
    }

    private fun applySoftMask(src: Bitmap): Bitmap {
        val w = src.width
        val h = src.height
        val output = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.BLACK
            maskFilter = BlurMaskFilter(10f, BlurMaskFilter.Blur.NORMAL)
        }
        canvas.drawRoundRect(RectF(10f, 10f, w - 10f, h - 10f), 42f, 48f, maskPaint)
        val srcPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            xfermode = PorterDuffXfermode(PorterDuff.Mode.SRC_IN)
        }
        canvas.drawBitmap(src, 0f, 0f, srcPaint)
        return output
    }

    private fun bitmapToChwBuffer(bmp: Bitmap, normalizeArcFace: Boolean): FloatBuffer {
        val w = bmp.width
        val h = bmp.height
        val pixels = IntArray(w * h)
        bmp.getPixels(pixels, 0, w, 0, 0, w, h)

        val size = w * h
        val buf = FloatBuffer.allocate(3 * size)
        for (i in 0 until size) {
            val c = pixels[i]
            val r = Color.red(c).toFloat()
            val g = Color.green(c).toFloat()
            val b = Color.blue(c).toFloat()
            if (normalizeArcFace) {
                buf.put(i, (r - 127.5f) / 127.5f)
                buf.put(size + i, (g - 127.5f) / 127.5f)
                buf.put(2 * size + i, (b - 127.5f) / 127.5f)
            } else {
                buf.put(i, r / 255f)
                buf.put(size + i, g / 255f)
                buf.put(2 * size + i, b / 255f)
            }
        }
        buf.rewind()
        return buf
    }

    private fun chwArrayToBitmap(chw: Array<Array<FloatArray>>, w: Int, h: Int): Bitmap {
        val pixels = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val r = (chw[0][y][x] * 255f).toInt().coerceIn(0, 255)
                val g = (chw[1][y][x] * 255f).toInt().coerceIn(0, 255)
                val b = (chw[2][y][x] * 255f).toInt().coerceIn(0, 255)
                pixels[y * w + x] = Color.rgb(r, g, b)
            }
        }
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        bmp.setPixels(pixels, 0, w, 0, 0, w, h)
        return bmp
    }

    private fun l2Normalize(vec: FloatArray): FloatArray {
        var sumSq = 0.0
        for (v in vec) sumSq += v * v
        val norm = sqrt(sumSq).toFloat().coerceAtLeast(1e-8f)
        return FloatArray(vec.size) { i -> vec[i] / norm }
    }

    fun close() {
        arcfaceSession?.close()
        swapperSession?.close()
    }
}
