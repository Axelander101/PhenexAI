import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import ssl
import tempfile
import urllib.request

REVISION = "4cc56155249b33c56cf4c00db1cb66c4462cd17a"
SOURCE = "https://huggingface.co/openai/clip-vit-base-patch32/resolve/" + REVISION
CHECKSUM = "99d28a652e6ec46629ab7047a0ac82c69b1fe11e0ce672c43af65d3a9a3fc05d"


def download(url, destination):
    request = urllib.request.Request(url, headers={"User-Agent": "Phenex-Vision-Setup/1.0"})
    context = ssl.create_default_context(cafile="/etc/ssl/cert.pem") if Path("/etc/ssl/cert.pem").exists() else ssl.create_default_context()
    with urllib.request.urlopen(request, timeout=120, context=context) as response, destination.open("wb") as output:
        total = 0
        while block := response.read(1024 * 1024):
            output.write(block)
            total += len(block)
            if total % (32 * 1024 * 1024) == 0:
                print(f"Download: {total // (1024 * 1024)} MiB", flush=True)


def main():
    root = Path(__file__).resolve().parents[1]
    folder = root / "Weights/Vision/clip-vit-base-patch32"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / "vision.safetensors"
    if destination.exists():
        print("Vision-Encoder bereits vorhanden:", destination)
        return
    if shutil.disk_usage(folder).free < 2 * 1024**3:
        raise RuntimeError("Mindestens 2 GiB freier Speicher fuer Download und Konvertierung erforderlich.")
    with tempfile.TemporaryDirectory(prefix="phenex-vision-", dir=folder) as temporary:
        temporary = Path(temporary)
        original = temporary / "original.safetensors"
        download(SOURCE + "/model.safetensors", original)
        with original.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != CHECKSUM:
            raise RuntimeError("Pruefsumme des heruntergeladenen Encoders stimmt nicht.")
        download(SOURCE + "/config.json", temporary / "config.json")
        download(SOURCE + "/preprocessor_config.json", temporary / "preprocessor_config.json")
        config = json.loads((temporary / "config.json").read_text())["vision_config"]
        preprocessing = json.loads((temporary / "preprocessor_config.json").read_text())
        with original.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if length > 16 * 1024 * 1024:
                raise RuntimeError("Ungueltiger Safetensors-Header.")
            header = json.loads(stream.read(length))
        selected = {key: value for key, value in header.items() if key.startswith("vision_model.")}
        if not selected:
            raise RuntimeError("Vision-Gewichte fehlen.")
        metadata = {"format": "PHENEX_VISION_1", "source": SOURCE + "/model.safetensors", "source.sha256": CHECKSUM,
                    "width": str(config["hidden_size"]), "hidden": str(config["intermediate_size"]),
                    "layers": str(config["num_hidden_layers"]), "heads": str(config["num_attention_heads"]),
                    "imageSize": str(config["image_size"]), "patchSize": str(config["patch_size"]),
                    "epsilon": str(config["layer_norm_eps"]), "activation": config["hidden_act"],
                    "mean": json.dumps(preprocessing["image_mean"]), "std": json.dumps(preprocessing["image_std"]),
                    "resampling": "bicubic", "featureLayer": "last", "features": "patches"}
        output_header = {"__metadata__": metadata}
        offset = 0
        for key in sorted(selected):
            value = selected[key]
            size = value["data_offsets"][1] - value["data_offsets"][0]
            output_header[key] = dict(dtype=value["dtype"], shape=value["shape"], data_offsets=[offset, offset + size])
            offset += size
        encoded = json.dumps(output_header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        output = temporary / "vision.safetensors"
        with output.open("wb") as writer, original.open("rb") as reader:
            writer.write(struct.pack("<Q", len(encoded)))
            writer.write(encoded)
            for key in sorted(selected):
                begin, end = selected[key]["data_offsets"]
                reader.seek(8 + length + begin)
                remaining = end - begin
                while remaining:
                    block = reader.read(min(1024 * 1024, remaining))
                    if not block:
                        raise RuntimeError("Unvollstaendige Gewichte.")
                    writer.write(block)
                    remaining -= len(block)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(output, destination)
        download("https://raw.githubusercontent.com/openai/CLIP/main/LICENSE", temporary / "LICENSE")
        for name in ("config.json", "preprocessor_config.json", "LICENSE"):
            shutil.copy2(temporary / name, folder / name)
    (folder / "SOURCE.txt").write_text(SOURCE + "\nOriginal-SHA256: " + CHECKSUM + "\n")
    print("Vision-Encoder bereit:", destination, flush=True)


if __name__ == "__main__":
    main()
