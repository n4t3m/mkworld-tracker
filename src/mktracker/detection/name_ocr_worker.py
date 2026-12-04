"""Persistent PaddleOCR recognizer for result text and rank crops.

The app uses a lightweight environment. Run this worker with a separate Python
environment containing PaddlePaddle and the PaddleOCR source checkout.
Each input line is JSON with base64 PNG crops and an optional input width;
each reply starts with MKW_OCR:.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import tempfile
from pathlib import Path


def _inference_cache_key(checkpoint: Path, source: Path, config: dict, version: str) -> str:
    digest = hashlib.sha256(version.encode())
    digest.update(json.dumps(config, sort_keys=True).encode())
    paths = [checkpoint, Path(__file__), *sorted((source / "ppocr" / "modeling").rglob("*.py"))]
    for path in paths:
        digest.update(path.name.encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _cached_predictor(paddle, model, args, config):
    if config["Architecture"]["algorithm"] != "SVTR_LCNet":
        return None
    key = _inference_cache_key(args.checkpoint, args.paddleocr, config, paddle.__version__)
    root = Path(tempfile.gettempdir()) / "mkworld-tracker" / "ocr-inference"
    root.mkdir(parents=True, exist_ok=True)
    cached = root / key
    if not cached.exists():
        with tempfile.TemporaryDirectory(prefix=".export-", dir=root) as temporary:
            ready = Path(temporary) / "ready"
            ready.mkdir()
            static = paddle.jit.to_static(model, input_spec=[
                paddle.static.InputSpec([None, 3, 48, -1], "float32")], full_graph=True)
            paddle.jit.save(static, str(ready / "model"))
            # Publish both files together. Concurrent workers may export the
            # same checkpoint, but each reader sees a complete directory.
            try:
                ready.rename(cached)
            except OSError:
                if not cached.is_dir():
                    raise
    graph = cached / "model.json"
    if not graph.exists():
        graph = cached / "model.pdmodel"
    inference = paddle.inference.Config(str(graph), str(cached / "model.pdiparams"))
    inference.disable_gpu()
    inference.disable_glog_info()
    inference.set_cpu_math_library_num_threads(4)
    inference.enable_mkldnn()
    return paddle.inference.create_predictor(inference)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--paddleocr", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.paddleocr))

    import numpy as np
    import paddle
    import yaml
    from ppocr.data import create_operators, transform
    from ppocr.modeling.architectures import build_model
    from ppocr.postprocess import build_post_process

    paddle.set_flags({"FLAGS_paddle_num_threads": 4})
    paddle.set_device("cpu")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["Global"].get("character_dict_path") == "./characters.txt":
        dictionary = args.config.resolve().with_name("characters.txt")
        if dictionary.is_file():
            config["Global"]["character_dict_path"] = str(dictionary)
    postprocess = build_post_process(config["PostProcess"], config["Global"])
    config["Architecture"]["Head"]["out_channels"] = len(postprocess.character)
    model = build_model(config["Architecture"])
    model.set_state_dict(paddle.load(str(args.checkpoint)))
    model.eval()
    # Match PaddleOCR's export preparation for reparameterizable backbones.
    # Fuse evaluation branches once instead of executing each branch per crop.
    for layer in model.sublayers():
        if hasattr(layer, "rep") and not getattr(layer, "is_repped", False):
            layer.rep()
    try:
        predictor = _cached_predictor(paddle, model, args, config)
    except Exception as error:
        print(f"Optimized OCR initialization failed: {error}", file=sys.stderr, flush=True)
        predictor = None
    ops_by_width = {
        width: create_operators([
            {"DecodeImage": {"img_mode": "BGR", "channel_first": False}},
            {"RecResizeImg": {"image_shape": [3, 48, width]}},
            {"KeepKeys": {"keep_keys": ["image"]}},
        ], config["Global"])
        for width in (64, 320)
    }
    print("MKW_OCR:" + json.dumps({
        "ready": True, "backend": "static" if predictor is not None else "dynamic",
    }), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("shutdown"):
                print("MKW_OCR:" + json.dumps({"stopped": True}), flush=True)
                break
            width = int(request.get("width", 320))
            if width not in ops_by_width:
                raise ValueError("Unsupported OCR image width")
            images = [transform({"image": base64.b64decode(encoded)}, ops_by_width[width])[0]
                      for encoded in request["crops"]]
            values = None
            if images:
                batch = np.stack(images)
                if predictor is not None:
                    try:
                        predictor.get_input_handle(predictor.get_input_names()[0]).copy_from_cpu(batch)
                        predictor.run()
                        values = predictor.get_output_handle(predictor.get_output_names()[0]).copy_to_cpu()
                    except Exception as error:
                        print(f"Optimized OCR failed: {error}", file=sys.stderr, flush=True)
                        predictor = None
                if values is None:
                    with paddle.no_grad():
                        values = model(paddle.to_tensor(batch))
            decoded = postprocess(values) if images else []
            response = {"results": [[name, float(conf)] for name, conf in decoded]}
        except Exception as error:
            response = {"error": str(error)}
        print("MKW_OCR:" + json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
