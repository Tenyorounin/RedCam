# UltraTone V1.0.3

Created by Peter Walker.

An Android camera app with an adaptive colour profile and selectable black-and-white finish.

## Features

- Camera controls for flash, front and back cameras, tap to focus, pinch to zoom, and Day, Night, and Bokeh modes.
- A real-time GPU viewfinder effect. Captured photos are processed at up to 16 megapixels and saved to `Pictures/UltraTone`.
- Adaptive tone and colour processing that adjusts contrast, highlight rolloff, shadows, saturation, and selective hues to the scene.
- A black-and-white finish with its own channel mix and tonal curve.
- Bokeh mode uses on-device relative depth and the tapped focus point to control background blur. A person mask helps preserve subject edges; depth estimation also supports non-person subjects.
- Night mode uses the phone's CameraX night extension where supported. Otherwise, the app captures two frames, aligns them, and averages stable pixels to reduce noise and limit ghosting from movement.
- Imported photos can be processed with the same modes and finishes.

## Processing notes

The colour profile applies a scene-aware tone curve, highlight rolloff, shadow shaping, saturation separation, and selective colour changes. It works on the phone's processed camera image; it does not recreate another camera's sensor, lens, or image pipeline. The live viewfinder and saved-photo renderer use matching tone and colour equations so the selected look carries through to the capture.

Bokeh blur estimates relative depth rather than measured distance. Hair, thin objects, reflections, and occlusion boundaries can produce depth errors. Phone movement is not required. Images above 16 megapixels are downsampled for memory safety.

## Build and install

The established GitHub Actions workflow builds a non-debuggable arm64 release APK named `UltraTone-V1.0.3-build-<number>-arm64-v8a.apk`. Android version name is `1.0.3`, version code `67`. The existing signing identity and application ID `ca.pwalker.ultratone` are preserved so this release installs over previous builds. This is a sideloadable APK; it has not been published to Google Play. The workflow downloads and bundles the depth model, so Bokeh blur works offline after installation; the first build needs network access.

Model attribution is listed in [MODEL_NOTICES.md](MODEL_NOTICES.md).

## Photo Sphere branch changes

- After Build 234, joint correction limits localized bending on vertical structures and checks beam alignment directly against both roof views. Turning off joint correction keeps the earlier stitching path.
- Local AI pole-gap fill defaults on with joint correction. The native coverage mask limits generated pixels. Where a repeat passes independent checks, nearby texture guides the ground fill. The completion message reports the fill outcome. Diagnostics include both JPEGs when repair succeeds.
- After Build 235, joint ground registration checks pole scale and alignment against lines continuing across the lower ring. It holds out whole lines, rejects excessive coverage loss and balances pole midtones on separate overlap samples. Coverage no longer adds a bonus to the geometry score. See `jointGroundCorrection.poleLineCheck` in `opencv-projection.json` for the fit, validation errors and coverage changes.


## Colour engine updates

- The original colour, B&W, Sculpt, Glow and Vignette equations are retained. Exact precomputed RGB normalization/luminance values, cached neighbour luminance and vignette coordinates, and two bounded row workers for large photographs reduce repeat work without extra full-image buffers. The frozen original renderer is checked against the updated kernel in JVM regression tests.
- The LUT button beside AF includes 20 built-in display-referred photographic looks (15 original UltraTone looks and five CC BY 4.0 adaptations from slay). They are available offline, loaded on demand from losslessly packed 65-point assets, and shown as one selection per look. A 33-point live preview is generated and cached from each native capture table. External 3D-only .cube LUTs (size 2–65, explicit domains supported) can still be imported; built-ins are read-only and imported LUTs can be renamed or removed. The LUT layer is off by default and has independent intensity. CPU uses floating-point tetrahedral interpolation; AGSL preview uses a raw FP16 slice atlas and the same tetrahedral interpolation. B&W remains neutral. The picker includes source credits and licence. Photo Sphere's independent stitcher is unchanged.
- More → Shadow recovery is an optional fixed user-strength, locally range-weighted illumination lift that retains texture and protects true blacks/highlights. It does not denoise or recreate clipped data. Off leaves the original render unchanged.

## Coherent close-foreground registration

- The normal OpenCV core, progressive assembly, natural features, lines, shared planes, ring/pole corrections and recovery remain in place. For a still-unresolved lower-ring source with opposing supported neighbours, independently rectify and normalize matching channels, match mutual RootSIFT descriptors, validate each overlap, and fit one bounded physical-pixel similarity across the two sides.
- The bundled relative-depth model additionally checks the middle-ring overlap silhouette. Depth is used as an independent contour constraint, not as metric distance and not to warp each mechanical part independently. A validated foreground is rendered with a single mapping; its old pose cannot replace an aligned primary pixel. A suppressed pose sample is retained only as last-resort photographed coverage when no other source is usable. The dilated subject-detection mask excludes blending, not primary samples backed by independently validated coherent geometry; a false positive must not erase a static surface.
- All source gains are estimated after the final geometry. A separately held-out, matched-surface check can increase a severely deficient colour channel beyond the standard gain limit. That extra gain is applied selectively to genuinely cast pixels and protects neutral highlights. Diagnostics record coherent fit evidence and separate ordinary/extra colour gains.
- No new model or runtime download. Both fresh captures and ZIP reprocessing use the same compositor.
- Joint foreground recovery now also checks the two overlapping verified middle-ring views against each other, then uses an independently validated lower-ring bridge and side extensions. A near object is assigned coherent source ownership across the whole join, not separately warped at each seam. The fallback geometry and pre-existing detectors remain available where the new fit does not pass. This is restricted to independently validated unresolved close surfaces; fully verified assemblies do not enter the new fit. After all-source photometric correction, local aligned-overlap residuals and protected seam ownership reduce colour discontinuities without neutralizing scene lighting. Joint foreground diagnostics report upper tracks, held-out errors, lower bridge tracks and accepted side anchors.
