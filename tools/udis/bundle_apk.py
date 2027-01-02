#!/usr/bin/env python3
"""Bundle the private, verified Lite model in a CI-built APK and re-sign locally.

Use the Android SDK build-tools matching CI. This avoids publishing pretrained
derived weights to the public source repository until redistribution is cleared.
"""
import argparse
import hashlib
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

ASSET = "assets/udis/UltraTone-UDISpp-Lite-models.zip"
DIGESTS = {
    "warp-global.onnx": "f7109a00846012046610f65507b5b8608154686d8bbb7c0df2feb593361886a5",
    "warp-local.onnx": "48423c3daed72c3da54d95487ea9d97fde9faa6c007d3f06da46d2bc2bfd111a",
}
SIGNATURE = re.compile(r"^META-INF/(?:MANIFEST\.MF|[^/]+\.(?:SF|RSA|DSA|EC))$", re.I)


def verify_pack(path):
    with zipfile.ZipFile(path) as pack:
        names = pack.namelist()
        assert len(names) == len(set(names))
        assert set(names) == set(DIGESTS) | {"manifest.json", "LICENSE", "NOTICE.txt"}
        assert sum(pack.getinfo(n).file_size for n in DIGESTS) <= 20_000_000
        for name, digest in DIGESTS.items():
            assert hashlib.sha256(pack.read(name)).hexdigest() == digest, name


def run(*command):
    return subprocess.check_output([str(x) for x in command], text=True, stderr=subprocess.STDOUT)


def certs(signer, apk):
    result = run(signer, "verify", "--verbose", "--print-certs", apk)
    fingerprints = re.findall(r"Signer #\d+ certificate SHA-256 digest: ([\da-fA-F]+)", result)
    assert fingerprints, result
    return fingerprints, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_apk", type=Path)
    parser.add_argument("model_zip", type=Path)
    parser.add_argument("output_apk", type=Path)
    parser.add_argument("--build-tools", required=True, type=Path)
    parser.add_argument("--keystore", required=True, type=Path)
    args = parser.parse_args()
    assert args.base_apk.resolve() != args.output_apk.resolve()
    assert not args.output_apk.exists()
    verify_pack(args.model_zip)
    signer = args.build_tools / "apksigner"
    align = args.build_tools / "zipalign"
    original_cert, _ = certs(signer, args.base_apk)
    with tempfile.TemporaryDirectory() as tmp:
        unsigned, aligned = Path(tmp) / "unsigned.apk", Path(tmp) / "aligned.apk"
        with zipfile.ZipFile(args.base_apk) as src, zipfile.ZipFile(unsigned, "w") as dst:
            assert ASSET not in src.namelist()
            # Preserve all original non-signature entry contents and compression
            # methods. zipalign reconstructs required native-library alignment.
            for item in src.infolist():
                if not SIGNATURE.match(item.filename):
                    dst.writestr(item, src.read(item))
            dst.write(args.model_zip, ASSET, compress_type=zipfile.ZIP_STORED)
        run(align, "-P", "16", "-f", "4", unsigned, aligned)
        run(signer, "sign", "--ks", args.keystore, "--ks-key-alias", "ultratone-debug",
            "--ks-pass", "pass:android", "--key-pass", "pass:android",
            "--v4-signing-enabled", "false", "--out", args.output_apk, aligned)
    try:
        final_cert, report = certs(signer, args.output_apk)
        assert original_cert == final_cert, "APK signing identity changed"
        run(align, "-c", "-P", "16", "4", args.output_apk)
        with zipfile.ZipFile(args.base_apk) as src, zipfile.ZipFile(args.output_apk) as dst:
            assert dst.testzip() is None
            assert dst.read(ASSET) == args.model_zip.read_bytes()
            old = {n for n in src.namelist() if not SIGNATURE.match(n)}
            new = {n for n in dst.namelist() if not SIGNATURE.match(n)}
            assert new == old | {ASSET}
            for name in old:
                assert src.read(name) == dst.read(name), name
        print(report)
        print(f"Verified bundled model, identical original APK entries and signing identity ({args.output_apk.stat().st_size:,} bytes)")
    except BaseException:
        args.output_apk.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
