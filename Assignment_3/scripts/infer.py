"""Predict JSONL usages using a saved fitted checkpoint."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Assignment_3"))


DEFAULT_CHECKPOINT = ROOT / "Assignment_3/best_xlmr/artifacts/model.joblib"


def predict_inputs(inputs, checkpoint=DEFAULT_CHECKPOINT):
    checkpoint = Path(checkpoint)
    meta_path = checkpoint.with_suffix(".json")
    if not checkpoint.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint or metadata ({checkpoint}). "
            "Restore Assignment_3/best_xlmr/artifacts/model.joblib via "
            "'python -B Assignment_3/best_xlmr/run.py reproduce --data-dir data/raw/dev/SV --allow-download' "
            "or pass --checkpoint Assignment_3/runs/advanced_hybrid/checkpoints/seed_42.joblib."
        )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("config", {}).get("model_name") == "xlmr_target_layers_word_poly_svm":
        from best_xlmr.pipeline import sha256
        from best_xlmr.run import predict_frame
        from threadpoolctl import threadpool_limits
        if sha256(checkpoint) != metadata["checkpoint_sha256"]:
            raise ValueError("Checkpoint integrity check failed")
        bundle = joblib.load(checkpoint)
        with threadpool_limits(limits=bundle["config"]["evaluation"]["numerical_threads"]):
            data, predictions, _ = predict_frame(bundle, inputs, checkpoint.parent / "inference_features.npz")
        data["prediction"] = predictions
        return data[["word", "sentence_id", "prediction"]]
    from Assignment_3.src.inference import predict_checkpoint
    from Assignment_3.src.runtime import load_config, sha256
    if "input_kind" in metadata:
        config = load_config()
        return predict_checkpoint(checkpoint, inputs, ROOT / config["output_dir"])
    if sha256(checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError("Checkpoint integrity check failed")
    if not {"word", "text"}.issubset(inputs) or inputs[["word", "text"]].isna().any().any():
        raise ValueError("Inputs require nonmissing word and text")
    data = inputs.copy()
    if "sentence_id" not in data:
        data["sentence_id"] = [f"input_{i+1}" for i in range(len(data))]
    if data.duplicated(["word", "sentence_id"]).any():
        raise ValueError("Duplicate inference identity")
    data["prediction"] = joblib.load(checkpoint).predict(data)
    return data[["word", "sentence_id", "prediction"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = predict_inputs(pd.read_json(args.input, lines=True), args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in result.itertuples():
            handle.write(json.dumps({"word": row.word, "sentence_id": row.sentence_id, "label": int(row.prediction)}, ensure_ascii=False)+"\n")
    print(f"Saved {len(result)} checkpoint predictions to {args.output}")


if __name__ == "__main__":
    main()
