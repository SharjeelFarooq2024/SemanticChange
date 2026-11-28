"""Pinned, frozen XLM-R target features with content-verified caches."""
from __future__ import annotations

import gc
import json
import os
import struct
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
from sklearn.preprocessing import normalize

from .pipeline import fingerprint, input_identity, sha256, write_json

PACKAGE = Path(__file__).resolve().parent


def feature_identity(frame, config):
    return fingerprint({"rows": input_identity(frame), "encoder": config["encoder"], "features": config["features"],
                        "feature_source_sha256": sha256(__file__)})


def save_npz(path, **arrays):
    """Bound temporary buffers for machines with limited RAM/pagefile."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, value in arrays.items():
            array = np.asarray(value)
            with archive.open(name + ".npy", "w", force_zip64=True) as handle:
                np.lib.format.write_array_header_1_0(handle, {
                    "descr": np.lib.format.dtype_to_descr(array.dtype), "fortran_order": False, "shape": array.shape})
                flat = array.reshape(-1)
                for offset in range(0, flat.size, 16384):
                    handle.write(flat[offset:offset+16384].tobytes())
    os.replace(temporary, path)


def cached_features(path, frame, config):
    path = Path(path)
    meta_path = path.with_suffix(".json")
    if not path.exists() or not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("identity") != feature_identity(frame, config):
        return None
    if meta.get("features_sha256") != sha256(path):
        raise ValueError(f"Feature cache checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as cached:
        matrix = cached["features"]
    if matrix.shape != (len(frame), config["features"]["dimension"]) or not np.isfinite(matrix).all():
        raise ValueError("Feature cache has wrong dimensions or non-finite values")
    return matrix


def resolve_model(config, model_dir=None, allow_download=False):
    encoder = config["encoder"]
    if encoder["name"] != "FacebookAI/xlm-roberta-base":
        raise ValueError("This package supports the pinned XLM-R encoder only")
    revision = encoder["revision"]
    download_dir = Path(model_dir) if model_dir is not None else PACKAGE / "model_cache" / revision
    candidates = [download_dir]
    if model_dir is None:
        hub = Path(os.environ.get("HF_HUB_CACHE", Path.home()/".cache/huggingface/hub"))
        for name in ["models--FacebookAI--xlm-roberta-base", "models--xlm-roberta-base"]:
            candidates.append(hub/name/"snapshots"/revision)
    for candidate in candidates:
        if all((candidate/name).is_file() for name in encoder["files_sha256"]):
            return candidate
    if not allow_download:
        raise FileNotFoundError("Pinned XLM-R files are unavailable. Use --allow-download or --model-dir PATH.")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    from huggingface_hub import snapshot_download
    snapshot_download(encoder["name"], revision=revision, local_dir=str(download_dir),
                      allow_patterns=list(encoder["files_sha256"]), max_workers=1, token=False)
    return download_dir


def load_encoder(folder, config):
    """Read-only exact float32 weights; no fine-tuning or corpus fitting."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    folder = Path(folder)
    for name, expected in config["encoder"]["files_sha256"].items():
        if sha256(folder/name) != expected:
            raise ValueError(f"Pinned encoder file hash mismatch: {folder/name}")
    path = folder/"model.safetensors"
    with path.open("rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
    model_config = AutoConfig.from_pretrained(str(folder), local_files_only=True)
    if model_config.model_type != "xlm-roberta" or model_config.hidden_size != 768:
        raise ValueError("Unexpected encoder architecture")
    with torch.device("meta"):
        model = AutoModel.from_config(model_config, add_pooling_layer=False)
    state = {}
    for name in model.state_dict():
        key = name if name in header else "roberta." + name
        entry = header[key]
        if entry["dtype"] != "F32":
            raise ValueError(f"Expected float32 pretrained weights: {key}")
        array = np.memmap(path, mode="r", dtype=np.float32, shape=tuple(entry["shape"]),
                          offset=8+length+entry["data_offsets"][0])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            state[name] = torch.from_numpy(array)
    model.load_state_dict(state, strict=True, assign=True)
    for name, buffer in model.named_buffers():
        if buffer.is_meta:
            module_name, _, key = name.rpartition(".")
            if key == "position_ids":
                value = torch.arange(buffer.shape[-1], dtype=buffer.dtype).expand(buffer.shape)
            elif key == "token_type_ids":
                value = torch.zeros(buffer.shape, dtype=buffer.dtype)
            else:
                raise ValueError(f"Unknown unmaterialized buffer {name}")
            setattr(model.get_submodule(module_name), key, value)
    tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Offset-based extraction requires the pinned fast tokenizer")
    return tokenizer, model.eval().requires_grad_(False)


def prepare_features(frame, config, path, model_dir=None, allow_download=False, force=False):
    path = Path(path)
    if not force:
        old = cached_features(path, frame, config)
        if old is not None:
            print(f"Validated XLM-R feature cache: {path}", flush=True)
            return old
    import torch
    identity = feature_identity(frame, config)
    settings = config["features"]
    upper = np.full((len(frame), 768), np.nan, dtype=np.float32)
    middle = np.full_like(upper, np.nan)
    context_upper = np.full_like(upper, np.nan)
    context_middle = np.full_like(upper, np.nan)
    partial = path.with_name(path.stem+".partial.npz")
    if not force and partial.exists():
        with np.load(partial, allow_pickle=False) as cached:
            if str(cached["identity"].item()) == identity:
                upper[:], middle[:] = cached["upper"], cached["middle"]
                context_upper[:], context_middle[:] = cached["context_upper"], cached["context_middle"]
    contexts, spans = [], []
    radius = settings["radius_characters"]
    for row in frame.itertuples():
        left, right = max(0, row.start-radius), min(len(row.text), row.end+radius)
        contexts.append(row.text[left:right])
        spans.append((row.start-left, row.end-left))
    remaining = np.flatnonzero(~np.isfinite(upper).all(axis=1) | ~np.isfinite(middle).all(axis=1)
                              | ~np.isfinite(context_upper).all(axis=1) | ~np.isfinite(context_middle).all(axis=1))
    order = sorted(remaining, key=lambda i: len(contexts[i]))
    folder = resolve_model(config, model_dir, allow_download)
    torch.set_num_threads(settings["torch_threads"])
    tokenizer, model = load_encoder(folder, config)
    batch_size = settings["batch_size"]
    started = time.perf_counter()
    for offset in range(0, len(order), batch_size):
        indices = order[offset:offset+batch_size]
        inputs = tokenizer([contexts[i] for i in indices], return_tensors="pt", padding=True,
                           truncation=True, max_length=settings["max_length"], return_offsets_mapping=True)
        offsets = inputs.pop("offset_mapping")
        masks = torch.zeros_like(inputs["attention_mask"], dtype=torch.bool)
        for position, index in enumerate(indices):
            start, end = spans[index]
            masks[position] = ((offsets[position,:,0] < end) & (offsets[position,:,1] > start)
                               & (offsets[position,:,1] > offsets[position,:,0]))
            if not masks[position].any():
                raise ValueError(f"Target lost during tokenization: {frame.iloc[index].sentence_id}")
        with torch.inference_mode():
            states = model(**inputs, output_hidden_states=True).hidden_states
            mask = masks.unsqueeze(-1).to(states[-1].dtype)
            def pool(layers, pooling_mask):
                return torch.stack([(states[layer]*pooling_mask).sum(1)/pooling_mask.sum(1) for layer in layers]).mean(0).numpy()
            upper[indices] = pool(settings["upper_layers"], mask)
            middle[indices] = pool(settings["middle_layers"], mask)
            context_mask = inputs["attention_mask"].unsqueeze(-1).to(states[-1].dtype)
            context_upper[indices] = pool(settings["upper_layers"], context_mask)
            context_middle[indices] = pool(settings["middle_layers"], context_mask)
        if offset == 0 or (offset//batch_size)%32 == 0 or offset+batch_size >= len(order):
            print(f"XLM-R targets: {int(np.isfinite(upper).all(axis=1).sum())}/{len(frame)} ({time.perf_counter()-started:.1f}s)", flush=True)
            save_npz(partial, upper=upper, middle=middle, context_upper=context_upper,
                     context_middle=context_middle, identity=np.array(identity))
    matrix = normalize(np.hstack([upper, middle]).astype(np.float32))
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite encoder features")
    context_matrix = normalize(np.hstack([context_upper, context_middle]).astype(np.float32))
    save_npz(path, features=matrix, upper=upper, middle=middle, context_features=context_matrix)
    write_json(path.with_suffix(".json"), {"identity": identity, "features_sha256": sha256(path),
        "rows": len(frame), "dimension": matrix.shape[1], "encoder": config["encoder"],
        "features": settings, "labels_used": False, "device": "cpu", "elapsed_seconds": time.perf_counter()-started,
        "available_views": ["target_concat", "target_upper", "target_middle", "context_concat"]})
    del model, tokenizer
    gc.collect()
    return matrix
