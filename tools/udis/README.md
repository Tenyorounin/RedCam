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

The optional model pack is installed through DEV / Install UDIS++ model ZIP; then enable the correction in DEV. It stays off by default. The global/local graphs use the original ResNet feature stages and regression weights, normalized 3x3 patch dot-products in place of dynamic convolution, and full learned 13x13 mesh offsets. The C++ port solves DLT and TPS using pivoted linear solves; boundary sampling follows original PyTorch code. The learned composition mask is separately callable for a registered pair. The 360-degree sphere retains its existing independently validated spherical geometry and seam system; pair masks are not globally consistent.

The correction evaluates a bounded number of already verified overlaps. The predicted TPS correspondences must agree with original feature tracks, have a non-folding local Jacobian, and pass image-patch validation before contributing to the existing regional fit. It never replaces source photographs or changes global camera geometry directly. See udis.json in diagnostics for attempted/accepted pairs and point counts. It does not perform UDIS++'s optional test-time gradient-based warp adaptation; that upstream procedure trains the network per pair and is not part of the frozen inference model.

No claim of photo quality, device inference time, or memory footprint is made by the numerical parity test. Use the disabled mode as a control.
