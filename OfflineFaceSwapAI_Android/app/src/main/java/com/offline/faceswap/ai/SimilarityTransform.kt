package com.offline.faceswap.ai

import android.graphics.Matrix
import android.graphics.PointF

/**
 * Pure Kotlin 2D similarity transform (scale + rotation + translation)
 * fitted by least-squares from 5 facial landmarks (left eye, right eye,
 * nose tip, left mouth, right mouth) to InsightFace canonical coordinates.
 */
object SimilarityTransform {

    // Canonical InsightFace ArcFace 112x112 landmarks
    val ARCFACE_112 = arrayOf(
        PointF(38.2946f, 51.6963f),
        PointF(73.5318f, 51.5014f),
        PointF(56.0252f, 71.7366f),
        PointF(41.5493f, 92.3655f),
        PointF(70.7299f, 92.2041f)
    )

    // Canonical InsightFace InSwapper 128x128 landmarks (112 template * 128/112)
    val INSWAPPER_128 = Array(5) { i ->
        val p = ARCFACE_112[i]
        PointF(p.x * (128f / 112f), p.y * (128f / 112f))
    }

    /**
     * Returns Android Matrix mapping src -> dst via least-squares similarity transform.
     */
    fun estimate(src: Array<PointF>, dst: Array<PointF>): Matrix {
        val n = src.size
        var srcMeanX = 0.0
        var srcMeanY = 0.0
        var dstMeanX = 0.0
        var dstMeanY = 0.0
        for (i in 0 until n) {
            srcMeanX += src[i].x
            srcMeanY += src[i].y
            dstMeanX += dst[i].x
            dstMeanY += dst[i].y
        }
        srcMeanX /= n
        srcMeanY /= n
        dstMeanX /= n
        dstMeanY /= n

        var varSrc = 0.0
        var sumA = 0.0
        var sumB = 0.0
        for (i in 0 until n) {
            val sx = src[i].x - srcMeanX
            val sy = src[i].y - srcMeanY
            val dx = dst[i].x - dstMeanX
            val dy = dst[i].y - dstMeanY
            varSrc += sx * sx + sy * sy
            sumA += sx * dx + sy * dy
            sumB += sx * dy - sy * dx
        }

        val denom = if (varSrc > 1e-8) varSrc else 1e-8
        val a = (sumA / denom).toFloat()
        val b = (sumB / denom).toFloat()
        val tx = (dstMeanX - (a * srcMeanX - b * srcMeanY)).toFloat()
        val ty = (dstMeanY - (b * srcMeanX + a * srcMeanY)).toFloat()

        return Matrix().apply {
            setValues(
                floatArrayOf(
                    a, -b, tx,
                    b,  a, ty,
                    0f, 0f, 1f
                )
            )
        }
    }
}
