package ca.pwalker.ultratone

/** Keep the camera's view hierarchy out of orientation changes during an offline stitch. */
internal class StitchLayoutGate {
    private var deferred = false

    /** True only when camera controls may be safely reparented immediately. */
    fun onConfigurationChanged(stitching:Boolean):Boolean {
        if(stitching){
            deferred=true
            return false
        }
        deferred=false
        return true
    }

    /** Restore the latest orientation once, even after several rotations. */
    fun needsLayoutAfterStitch(currentLandscape:Boolean,appliedLandscape:Boolean?):Boolean {
        val needed=deferred||currentLandscape!=appliedLandscape
        deferred=false
        return needed
    }
}

/**
 * Main-thread mailbox for a single application-scoped stitch. Neither a
 * disconnected UI nor a stale Activity can stop a job or discard its result.
 */
internal class StitchJobMailbox<T>(
    private val id:(T)->Long,
    private val completed:(T)->Boolean
) {
    var current:T?=null
        private set
    private var listener:((T)->Unit)?=null

    fun begin(snapshot:T){
        check(current==null){"A stitch is already active"}
        current=snapshot
    }

    fun attach(observer:(T)->Unit){
        listener=observer
        current?.let(observer)
    }

    fun detach(observer:(T)->Unit):Boolean {
        if(listener!==observer)return false
        listener=null
        return true
    }

    /** Retain the current stage/result even if no Activity is attached. */
    fun publish(snapshot:T):Boolean {
        val prior=current?:return false
        if(id(prior)!=id(snapshot)||completed(prior))return false
        current=snapshot
        listener?.invoke(snapshot)
        return true
    }

    /** Only the current observer can acknowledge a completed, displayed result. */
    fun acknowledge(jobId:Long,observer:(T)->Unit):Boolean {
        val snapshot=current?:return false
        if(listener!==observer||id(snapshot)!=jobId||!completed(snapshot))return false
        current=null
        listener=null
        return true
    }
}
