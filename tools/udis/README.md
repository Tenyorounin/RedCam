# UDIS++ Android developer port

Upstream: https://github.com/nie-lang/UDIS2/tree/b4158950ab1411268c67a48169ba732a19d399d0 (Apache-2.0). Checkpoint links are in Warp/readme.md and Composition/readme.md. The source license is bundled in the app; the download pages do not explicitly identify a separate weights license, so the checkpoint/ONNX weights are not committed to this public repository or bundled in the APK.

## Reproduce conversion
Use Python 3.12, torch 2.6.0 CPU, torchvision 0.21.0, onnx 1.17.0, onnxruntime 1.22.0, NumPy and OpenCV. Obtain both original checkpoint files directly from the author's links. The exporter verifies their exact SHA-256 before loading with `weights_only=True`, with strict restoration of all trained tensors.

```
git clone https://github.com/nie-lang/UDIS2.git upstream
git -C upstream checkout b4158950ab1411268c67a48169ba732a19d399d0
python tools/udis/export.py upstream warp.pth composition.pth converted
```

The exporter compares original PyTorch network forward to the exported FP32 graph, including the C++ homography feature sampler through ctypes. It uses the authors' Carpark-DHW sample, not random weights. The reference manifest records actual max absolute errors and graph hashes. The model pack contains the three ONNX files, manifest, original license and attribution. Android accepts only the exact graph hashes used in the reference run, so a re-export with different tool versions may need separately verified hashes.

Install the model pack once through DEV / Install UDIS++ model ZIP. The verified model automatically participates in every Photo Sphere stitch and reprocess, including upgrades from builds where correction was off. If no pack is installed, or inference cannot finish, the existing OpenCV pipeline remains available. The global/local graphs use the original ResNet feature stages and regression weights, normalized 3x3 patch dot-products in place of dynamic convolution, and full learned 13x13 mesh offsets. The C++ port solves DLT and TPS using pivoted linear solves; boundary sampling follows original PyTorch code. The learned composition mask is separately callable for a registered pair. The 360-degree sphere retains its existing independently validated spherical geometry and seam system; pair masks are not globally consistent.

The correction evaluates a bounded number of already verified overlaps. The predicted TPS correspondences must agree with original feature tracks, have a non-folding local Jacobian, and pass image-patch validation before contributing to the existing regional fit. It never replaces source photographs or changes global camera geometry directly. See udis.json in diagnostics for attempted/accepted pairs and point counts. It does not perform UDIS++'s optional test-time gradient-based warp adaptation; that upstream procedure trains the network per pair and is not part of the frozen inference model.

No claim of photo quality, device inference time, or memory footprint is made by the numerical parity test. For an OpenCV-only control, use an installation without a model pack.

## Lite experimental warp pack (20 MB budget)

`train_lite.py` takes the pinned original warp checkpoint, a private directory
of numbered Photo Sphere frames, and an output directory. It keeps the learned
ResNet feature stages, correlations and convolutional regression stages; replaces
the four largest dense matrices with rank-128 trained factorizations initialized
from the original weights; distills the original predictions with real and
synthetic overlapping frames and interpolated feature activations; and performs
quantization-aware head fine-tuning. INT8 initializers are dequantized for FP32
inference, so this is weight compression, not guaranteed INT8 compute speedup.
The two warp graphs alone fit within 20 decimal MB. The separate composition
network is omitted because it is already unused by the sphere pipeline.

```
python tools/udis/train_lite.py upstream warp.pth /private/frames converted-lite
```

The private training images and activation cache should not be committed.
Install the Lite ZIP via the existing DEV import; the selected model participates automatically. Existing FP32 installation remains supported. Both
models use the same native geometry and original overlap/patch rejection gates.
This model is **not numerically equivalent** to the reference: difficult
held-out overlaps can yield large differences. The existing validation gates still reject unsupported predictions;
representative device and visual quality testing are still needed. The saved
manifest lists teacher comparison and independent SIFT/homography residual
checks (the latter are a proxy for, not the complete Android acceptance gate).

## One-install private Lite APK

The app automatically verifies and extracts the embedded Lite ZIP on its first
Photo Sphere processing job, with no manual model install. The existing DEV
model importer remains available for reference and future model test packs.
No asset extraction is done on the camera/UI thread.

For an authorized private build, either put the exact Lite model ZIP at
`app/src/main/assets/udis/UltraTone-UDISpp-Lite-models.zip` before running
Gradle, or use `bundle_apk.py` to package it in a successfully built CI APK.
The latter verifies the model graph SHA-256 checksums, preserves every
non-signature APK entry, realigns using Android SDK build-tools 35 and re-signs
with the existing project key, then verifies the original signing certificate
and final package contents. Its signed output is the one-install APK. The
public CI artifact is the model-free base build, as redistribution permission
for the derived pretrained weights has not been independently confirmed.

```
python tools/udis/bundle_apk.py base.apk UltraTone-UDISpp-Lite-models.zip UltraTone-bundled.apk \
  --build-tools "$ANDROID_HOME/build-tools/35.0.0" --keystore app/ultratone-ci-debug.keystore
```

## Build 331 rollback baseline

This branch starts from Build 331 (6db9bd07040d7e768bd0a16fc9539f382ec975e8), preserving its original composition, regional fit, recovery and photometric logic. Only the later UDIS++ inference/validation, bundled Lite loader, packaging and supporting build changes are applied. The depth range and render call remain identical to Build 331 apart from the UDIS++ callback; the coherent foreground and joint registration changes from Builds 332 and 333 are excluded. Visual equivalence and improvement must be verified against the original sphere tests.
