"""Build offset-window and target-token ablation features without replacing old caches."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import struct
import warnings
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Assignment_3/.deps"))

import numpy as np
import pandas as pd

from src.eda.embedding_analysis import build_usage_context, usage_span


def legacy_context(row):
    text, word = str(row["text"]), str(row["word"])
    position = text.lower().find(word.lower())
    return text[max(0, position - 80):position + len(word) + 80] if position >= 0 else text


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_npz_streaming(path, **arrays):
    """Write small chunks so checkpoints need no whole-array temporary copy."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for key, value in arrays.items():
            array = np.asarray(value)
            with archive.open(key + ".npy", "w", force_zip64=True) as handle:
                np.lib.format.write_array_header_1_0(handle, {
                    "descr": np.lib.format.dtype_to_descr(array.dtype),
                    "fortran_order": False, "shape": array.shape})
                flat = array.reshape(-1)
                for offset in range(0, flat.size, 16384):
                    handle.write(flat[offset:offset + 16384].tobytes())


def load_readonly_encoder(model_path):
    """Map exact float32 weights read-only instead of reserving a writable copy.

    Windows may reject safetensors' copy-on-write mapping under commit pressure.
    These tensors are used exclusively for inference and must never be mutated.
    """
    import torch
    from transformers import AutoConfig, AutoModel

    path = Path(model_path) / "model.safetensors"
    with path.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_size))
    config = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
    with torch.device("meta"):
        model = AutoModel.from_config(config)
    state = {}
    for name in model.state_dict():
        key = name if name in header else "roberta." + name
        entry = header[key]
        if entry["dtype"] != "F32":
            raise ValueError(f"Expected exact float32 weights, got {entry['dtype']} for {key}")
        array = np.memmap(path, mode="r", dtype=np.float32, shape=tuple(entry["shape"]),
                          offset=8 + header_size + entry["data_offsets"][0])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            state[name] = torch.from_numpy(array)
    model.load_state_dict(state, strict=True, assign=True)
    for name, buffer in model.named_buffers():
        if not buffer.is_meta:
            continue
        module_name, _, buffer_name = name.rpartition(".")
        module = model.get_submodule(module_name)
        if buffer_name == "position_ids":
            value = torch.arange(buffer.shape[-1], dtype=buffer.dtype).expand(buffer.shape)
        elif buffer_name == "token_type_ids":
            value = torch.zeros(buffer.shape, dtype=buffer.dtype)
        else:
            raise ValueError(f"Unrecognized meta buffer: {name}")
        setattr(module, buffer_name, value)
    return model.eval().requires_grad_(False)


def prepare(output: Path, batch_size: int = 4):
    import torch
    from transformers import AutoTokenizer
    from Assignment_3.src.runtime import resolve_model

    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "Assignment_3/runs/completed/artifacts/xlmr_base.npz"
    source_meta = source.with_suffix(".json")
    usages = ROOT / "data/raw/dev/SV/usages.jsonl"
    identity = {"version": 1, "source_sha256": sha256(source), "usages_sha256": sha256(usages),
                "radius": 80, "pooling": "last_layer_target_subwords", "max_length": 512}
    partial = output / "offset_features.partial.npz"
    destination = output / "offset_features.npz"
    meta_path = output / "feature_manifest.json"
    if destination.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["identity"] == identity and meta["features_sha256"] == sha256(destination):
            print("Validated completed offset and token feature cache.", flush=True)
            return
    data = pd.read_json(usages, lines=True)
    with np.load(source) as cache:
        payload = {key: cache[key] for key in cache.files}
    if data.sentence_id.astype(str).tolist() != payload["doc_ids"].tolist():
        raise ValueError("Original embedding cache is not aligned to the raw usages")
    contexts, spans = [], []
    for row in data.to_dict("records"):
        span = usage_span(row)
        if span is None:
            raise ValueError(f"No target span: {row['sentence_id']}")
        left = max(0, span[0] - 80)
        contexts.append(build_usage_context(row))
        spans.append((span[0] - left, span[1] - left))
    dimension = payload["documents"].shape[1]
    means = np.full((len(data), dimension), np.nan, dtype=np.float32)
    targets = np.full_like(means, np.nan)
    if partial.exists():
        with np.load(partial) as cached:
            if str(cached["identity"].item()) != json.dumps(identity, sort_keys=True):
                raise ValueError("Partial cache belongs to a different feature configuration")
            means[:], targets[:] = cached["means"], cached["targets"]
    done = np.isfinite(targets).all(axis=1) & np.isfinite(means).all(axis=1)
    order = sorted(np.flatnonzero(~done), key=lambda i: len(contexts[i]))
    profile = json.loads(source_meta.read_text())["identity"]["model"]
    model_path = resolve_model(profile, allow_download=False)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    print(f"Loading pinned XLM-R on CPU; {len(order)}/{len(data)} rows remain.", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, use_fast=True)
    model = load_readonly_encoder(model_path)
    start_time = time.perf_counter()

    def save_partial():
        temporary = output / "offset_features.partial.tmp.npz"
        save_npz_streaming(temporary, means=means, targets=targets,
                           identity=np.array(json.dumps(identity, sort_keys=True)))
        os.replace(temporary, partial)

    for offset in range(0, len(order), batch_size):
        indices = order[offset:offset + batch_size]
        encoded = tokenizer([contexts[i] for i in indices], return_tensors="pt", padding=True,
                            truncation=True, max_length=512, return_offsets_mapping=True)
        offsets = encoded.pop("offset_mapping")
        token_mask = torch.zeros_like(encoded["attention_mask"], dtype=torch.bool)
        for position, index in enumerate(indices):
            left, right = spans[index]
            token_mask[position] = ((offsets[position, :, 0] < right) &
                                    (offsets[position, :, 1] > left) &
                                    (offsets[position, :, 1] > offsets[position, :, 0]))
            if not token_mask[position].any():
                raise ValueError(f"Target lost during tokenization: {data.iloc[index].sentence_id}")
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
            attention = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            target_attention = token_mask.unsqueeze(-1).to(hidden.dtype)
            means[indices] = ((hidden * attention).sum(1) / attention.sum(1)).numpy()
            targets[indices] = ((hidden * target_attention).sum(1) / target_attention.sum(1)).numpy()
        if offset == 0 or (offset // batch_size) % 16 == 0 or offset + batch_size >= len(order):
            completed = int(np.isfinite(targets).all(axis=1).sum())
            print(f"Encoded {completed}/{len(data)} offset windows + target tokens ({time.perf_counter()-start_time:.1f}s)", flush=True)
        if (offset // batch_size) % 32 == 0 or offset + batch_size >= len(order):
            save_partial()
    changed = np.array([legacy_context(row) != context for row, context in zip(data.to_dict("records"), contexts)])
    original_contexts = payload["classifier_contexts"]
    unchanged = ~changed
    cosine = np.sum(original_contexts[unchanged] * means[unchanged], axis=1) / (
        np.linalg.norm(original_contexts[unchanged], axis=1) * np.linalg.norm(means[unchanged], axis=1))
    if len(cosine) and np.min(cosine) < 0.999:
        raise AssertionError("Re-encoded unchanged contexts disagree with the original encoder cache")
    payload["legacy_contexts"] = original_contexts
    payload["classifier_contexts"] = np.where(changed[:, None], means, original_contexts)
    payload["reencoded_contexts"] = means
    payload["target_tokens"] = targets
    payload["context_changed"] = changed
    save_npz_streaming(destination, **payload)
    meta = {"identity": identity, "features_sha256": sha256(destination), "rows": len(data),
            "changed_contexts": int(changed.sum()), "missing_lemma_substrings": int(sum(
                str(r.word).lower() not in str(r.text).lower() for r in data.itertuples())),
            "unchanged_context_min_cosine": float(np.min(cosine)), "model_path": str(model_path),
            "elapsed_seconds": time.perf_counter() - start_time, "device": "cpu", "torch_threads": 2}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/separate_fixes/features")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    prepare(args.output, args.batch_size)
