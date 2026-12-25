package ca.pwalker.ultratone

import kotlin.math.*

/**
 * Experimental robust rotation-graph refinement for Photo Sphere.
 *
 * Every relative observation is expressed as a rotation vector that maps a
 * bearing in camera [from] into camera [to]. The solver uses unit bearings,
 * not image-space pixel offsets. The first camera is held fixed as a gauge.
 *
 * This is deliberately independent of the production stitcher until dataset
 * comparisons establish that it improves geometry.
 */
internal object SphereRotationGraph {
    data class Vec(val x: Double, val y: Double, val z: Double) {
        operator fun plus(b: Vec) = Vec(x + b.x, y + b.y, z + b.z)
        operator fun minus(b: Vec) = Vec(x - b.x, y - b.y, z - b.z)
        operator fun times(s: Double) = Vec(x * s, y * s, z * s)
        fun dot(b: Vec) = x * b.x + y * b.y + z * b.z
        fun cross(b: Vec) = Vec(y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x)
        fun norm() = sqrt(dot(this))
        fun unit() = this * (1.0 / max(1e-12, norm()))
        fun finite() = x.isFinite() && y.isFinite() && z.isFinite()
        fun rotated(axisAngle: Vec): Vec {
            val theta = axisAngle.norm()
            if (theta < 1e-12) return this
            val axis = axisAngle * (1.0 / theta)
            return this * cos(theta) + axis.cross(this) * sin(theta) +
                axis * (axis.dot(this) * (1.0 - cos(theta)))
        }
    }
    data class Match(val from: Int, val to: Int, val fromRay: Vec, val toRay: Vec, val weight: Double = 1.0)
    data class Result(val corrections: List<Vec>, val initialRmsDegrees: Double,
                      val finalRmsDegrees: Double, val accepted: Boolean, val matchCount: Int)

    /**
     * Robustly refine small corrections to sensor rotations.
     * Input rays must already be transformed to a shared world coordinate
     * frame using the recorded sensor rotations. Reject improvements that
     * exceed the per-camera correction budget or worsen held-out residuals.
     */
    fun refine(count: Int, matches: List<Match>, maxCorrectionDegrees: Double = 3.0): Result {
        require(count >= 2)
        require(maxCorrectionDegrees > 0.0 && maxCorrectionDegrees <= 10.0)
        val usable = matches.filter {
            it.from in 0 until count && it.to in 0 until count && it.from != it.to &&
                it.weight.isFinite() && it.weight > 0.0 &&
                it.fromRay.finite() && it.toRay.finite() &&
                it.fromRay.norm() > 1e-8 && it.toRay.norm() > 1e-8
        }
        val zero = Vec(0.0, 0.0, 0.0)
        val unchanged = List(count) { zero }
        fun rms(corrections: List<Vec>, data: List<Match>): Double {
            if (data.isEmpty()) return Double.POSITIVE_INFINITY
            var total = 0.0
            var weight = 0.0
            for (m in data) {
                val a = m.fromRay.unit().rotated(corrections[m.from])
                val b = m.toRay.unit().rotated(corrections[m.to])
                val angle = acos(a.dot(b).coerceIn(-1.0, 1.0))
                total += m.weight * angle * angle
                weight += m.weight
            }
            return sqrt(total / max(1e-12, weight)) * 180.0 / PI
        }
        val initial = rms(unchanged, usable)
        if (usable.size < max(8, count - 1)) return Result(unchanged, initial, initial, false, usable.size)

        // Deterministic held-out evaluation prevents optimizing exclusively to
        // the same matches used for fitting.
        val training = usable.filterIndexed { i, _ -> i % 5 != 0 }
        val validation = usable.filterIndexed { i, _ -> i % 5 == 0 }
        if (training.size < count - 1 || validation.size < 2)
            return Result(unchanged, initial, initial, false, usable.size)
        val corrections = MutableList(count) { zero }
        val cap = maxCorrectionDegrees * PI / 180.0
        repeat(60) {
            val updates = MutableList(count) { zero }
            val weights = DoubleArray(count) { 2.0 } // sensor prior
            for (m in training) {
                val a = m.fromRay.unit().rotated(corrections[m.from])
                val b = m.toRay.unit().rotated(corrections[m.to])
                val angularError = acos(a.dot(b).coerceIn(-1.0, 1.0))
                val robust = min(1.0, (1.5 * PI / 180.0) / max(angularError, 1e-8))
                val w = m.weight * robust
                val gradient = a.cross(b) * w
                updates[m.from] = updates[m.from] + gradient
                updates[m.to] = updates[m.to] - gradient
                weights[m.from] += w
                weights[m.to] += w
            }
            for (camera in 1 until count) {
                val next = corrections[camera] + updates[camera] * (0.15 / weights[camera])
                corrections[camera] = next * min(1.0, cap / max(next.norm(), 1e-12))
            }
        }
        val initialHeldOut = rms(unchanged, validation)
        val finalHeldOut = rms(corrections, validation)
        val finalAll = rms(corrections, usable)
        val accepted = finalHeldOut.isFinite() && finalAll.isFinite() &&
            finalHeldOut < initialHeldOut * 0.98 && finalAll < initial * 0.98
        return Result(if (accepted) corrections else unchanged, initial,
            if (accepted) finalAll else initial, accepted, usable.size)
    }
}
