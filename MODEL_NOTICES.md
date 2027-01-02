# Model attribution

Portrait depth estimation uses the 256-pixel, UINT8-exported Depth Anything V2 Small model (`fused_model_uint8_256.onnx`). The build downloads this file from the `model-v2` release of [Depth-Anything-Android](https://github.com/shubham0204/Depth-Anything-Android), which packages an Android ONNX export. The model runs locally on the device.

Depth Anything V2 Small is identified by its authors as Apache-2.0 licensed. The upstream Android inference project is also Apache-2.0 licensed. Consult their full licenses and notices before redistributing the model or this prototype.

The model estimates relative depth ordering, not calibrated distance in metres. It can misorder thin structures, reflections, transparent objects, and overlapping edges.

## UDIS++ (optional experimental model pack)
Nie, Lin, Liao, Liu, Zhao, *Parallax-Tolerant Unsupervised Deep Image Stitching*, ICCV 2023.
Source: https://github.com/nie-lang/UDIS2/tree/b4158950ab1411268c67a48169ba732a19d399d0 (Apache-2.0).
The Android port changes CCL evaluation to mathematically equivalent matrix products, separates the graph at the native homography sampler, and ports DLT and TPS geometry to C++. The original authors' pretrained checkpoints are restored strictly. No retraining or quantization is performed. The checkpoint download pages do not state a separate model distribution license; models are kept out of the public repository/APK and installed separately. The original project's LICENSE is bundled.
