"""Portable ms-swift data conversion and inspectable paper-protocol command plans."""

from pathlib import Path
import shutil
import subprocess

from graph2vision.datasets import image_path, validate
from graph2vision.utils.io import write_json

MODELS = {
    "DeepSeek-VL-1.3B-Chat": ("deepseek_vl", "deepseek-ai/deepseek-vl-1.3b-chat"),
    "InternVL2-1B": ("internvl2", "OpenGVLab/InternVL2-1B"),
    "InternVL2.5-1B": ("internvl2_5", "OpenGVLab/InternVL2_5-1B"),
    "InternVL2.5-1B-MPO": ("internvl2_5", "OpenGVLab/InternVL2_5-1B-MPO"),
    "Janus-1.3B": ("deepseek_janus", "deepseek-ai/Janus-1.3B"),
    "mPLUG-Owl3-1B-241014": ("mplug_owl3", "mPLUG/mPLUG-Owl3-1B-241014"),
}


def swift_data(rows, root, *, inference=False):
    validate(rows, root)
    result = []
    for r in rows:
        if "<image>" in r["question"]:
            raise ValueError("Question already contains reserved image placeholders")
        messages = [{"role": "user", "content": "<image>"*len(r["images"]) + r["question"]}]
        if not inference:
            messages.append({"role": "assistant", "content": r["reference"]})
        result.append({"messages": messages, "images": [str(image_path(root, p)) for p in r["images"]],
                       "sample_id": r["sample_id"]})
    return result


def training_command(name, model_path, train, valid, output, *, seed=42, epochs=1,
                     local_repo=None, swift="swift"):
    if name not in MODELS or seed not in {42, 43, 44}:
        raise ValueError("Use one of the six paper backbones and seeds 42/43/44")
    if epochs != 1 and not (name == "mPLUG-Owl3-1B-241014" and epochs == 3):
        raise ValueError("Paper uses 1 epoch; the extra mPLUG variant uses 3 epochs")
    model_type, _ = MODELS[name]
    options = {
        "model": str(model_path), "model_type": model_type, "train_type": "lora",
        "dataset": str(train), "val_dataset": str(valid), "split_dataset_ratio": 0,
        "torch_dtype": "bfloat16", "num_train_epochs": epochs,
        "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1,
        "learning_rate": 2e-4, "lora_rank": 8, "lora_alpha": 32, "target_modules": "all-linear",
        "gradient_accumulation_steps": 16, "eval_steps": 50, "save_steps": 50,
        "save_total_limit": 2, "logging_steps": 5, "max_length": 16384,
        "output_dir": str(output), "system": "You are a helpful assistant.",
        "warmup_ratio": .05, "seed": seed, "data_seed": seed,
        "dataset_num_proc": 4, "dataloader_num_workers": 4,
    }
    if name in {"DeepSeek-VL-1.3B-Chat", "Janus-1.3B"}:
        if not local_repo:
            raise ValueError("This backbone requires an explicitly supplied upstream local_repo")
        options["local_repo_path"] = str(local_repo)
    if name == "Janus-1.3B":
        options["attn_impl"] = "eager"
    return [swift, "sft", *[part for k, v in options.items() for part in ("--"+k, str(v))]]


def execute_training(command):
    """Called only with the CLI's explicit --execute; never install or patch frameworks."""
    from importlib.metadata import version
    if version("ms-swift") != "3.12.6" or version("torch").split("+")[0] != "2.5.1":
        raise RuntimeError("Use the documented ms-swift 3.12.6 / torch 2.5.1 training environment")
    if not shutil.which(command[0]):
        raise FileNotFoundError("swift executable is unavailable")
    # Avoid checking one environment's package versions then launching another's binary.
    import sys
    if Path(shutil.which(command[0])).parent.resolve() != Path(sys.executable).parent.resolve():
        raise ValueError("Run g2v and swift from the same training environment")
    output = Path(command[command.index("--output_dir")+1])
    if output.exists():
        raise FileExistsError("Training output must be new")
    output.mkdir(parents=True)
    write_json(output / "command.json", command)
    subprocess.run(command, check=True)


def inference_command(name, model_path, dataset, output, *, adapter=None, local_repo=None):
    if name not in MODELS:
        raise ValueError("Unknown paper backbone")
    options = {"model": str(model_path), "model_type": MODELS[name][0],
               "val_dataset": str(dataset), "result_path": str(output), "infer_backend": "pt",
               "max_new_tokens": 1024, "temperature": 0, "max_length": 16384,
               "max_batch_size": 4, "write_batch_size": 20}
    if adapter:
        options["adapters"] = str(adapter)
    if name in {"DeepSeek-VL-1.3B-Chat", "Janus-1.3B"}:
        if not local_repo:
            raise ValueError("Supply the upstream local_repo for this backbone")
        options["local_repo_path"] = str(local_repo)
    if name == "Janus-1.3B":
        options["attn_impl"] = "eager"
    return ["swift", "infer", *[x for k, v in options.items() for x in ("--"+k, str(v))]]


def import_swift(raw, manifest, root, *, model, variant):
    """Join by exact question and ordered images, never by output line order."""
    from graph2vision.utils.io import digest, index_unique
    validate(manifest, root)
    index = {}
    for item in manifest:
        key = ("<image>"*len(item["images"])+item["question"],
               tuple(str(image_path(root, p)) for p in item["images"]))
        if key in index:
            raise ValueError("Ambiguous Swift content join")
        index[key] = item
    out = []
    for record in raw:
        users = [m["content"] for m in record["messages"] if m["role"] == "user"]
        if len(users) != 1:
            raise ValueError("Expected one Swift user message")
        images = [p["path"] if isinstance(p, dict) else p for p in record["images"]]
        key = (users[0], tuple(str(Path(p).resolve()) for p in images))
        if key not in index:
            raise ValueError("Unmatched Swift output; check the exact source data and image order")
        item = index[key]
        answer = record.get("response", "")
        ok = isinstance(answer, str) and bool(answer.strip())
        out.append({"result_id": item["sample_id"], "item": item,
                    "status": "ok" if ok else "error", "prediction": answer if ok else None,
                    "error_type": None if ok else "EmptyPrediction",
                    "actual_model": model, "finish_reason": "imported-unverified",
                    "fingerprint": digest([item, answer, model, variant]),
                    "run_metadata": {"stage": "infer", "round_id": None, "rubric": None,
                                     "provider": {"backend": "ms-swift-3.12.6", "model": model,
                                                  "variant": variant, "temperature": 0}}})
    index_unique(out, "result_id")
    if {r["result_id"] for r in out} != {r["sample_id"] for r in manifest}:
        raise ValueError("Swift output does not cover the complete manifest")
    return out
