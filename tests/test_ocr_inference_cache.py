from mktracker.detection.name_ocr_worker import _inference_cache_key


def test_inference_cache_tracks_weights_config_runtime_and_model_code(tmp_path):
    checkpoint = tmp_path / "weights"
    checkpoint.write_bytes(b"first checkpoint")
    source = tmp_path / "ocr"
    modeling = source / "ppocr" / "modeling"
    modeling.mkdir(parents=True)
    model = modeling / "network.py"
    model.write_text("first implementation", encoding="utf-8")
    config = {"Architecture": {"name": "example", "classes": 12}}
    initial = _inference_cache_key(checkpoint, source, config, "1.0")
    assert initial == _inference_cache_key(checkpoint, source, config, "1.0")
    assert initial != _inference_cache_key(checkpoint, source, config, "2.0")
    assert initial != _inference_cache_key(checkpoint, source, {"classes": 13}, "1.0")
    checkpoint.write_bytes(b"second checkpoint")
    changed = _inference_cache_key(checkpoint, source, config, "1.0")
    assert initial != changed
    model.write_text("second implementation", encoding="utf-8")
    assert changed != _inference_cache_key(checkpoint, source, config, "1.0")
