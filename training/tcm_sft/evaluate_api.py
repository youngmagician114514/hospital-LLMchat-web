"""Resumable CPA evaluation; secrets are read in memory and never serialized."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from common import SYSTEM_PROMPT, answer_text, messages, parse_output, read_jsonl, write_json, write_jsonl
from metrics import aggregate, score


def config(path):
    try:
        import tomllib
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except ImportError:
        import toml
        data = toml.load(path)
    provider = data["model_providers"][data["model_provider"]]
    key = provider.get("experimental_bearer_token") or os.environ.get(provider.get("env_key", ""))
    if not key:
        raise ValueError("No configured CPA bearer token")
    return provider["base_url"].rstrip("/"), key


def safe_error(text):
    return re.sub(r"(?:sk-|Bearer\s+)[A-Za-z0-9_.-]+", "[redacted]", str(text))[:800]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(Path.home()/".codex/config.toml"))
    ap.add_argument("--base-url", default=os.environ.get("CPA_BASE_URL"))
    ap.add_argument("--api-key-env", default="CPA_API_KEY")
    ap.add_argument("--model", default="ecnu-max")
    ap.add_argument("--thinking", choices=["off", "low"], default="off")
    ap.add_argument("--profiles", nargs="+", choices=["zero", "seven", "clinic"], default=["zero", "seven", "clinic"])
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    decoding = ({"temperature": 0, "max_tokens": 768, "thinking": {"type": "disabled"}}
                if args.thinking == "off" else {"max_tokens": 4096, "thinking": {"type": "enabled"}, "reasoning_effort": "low"})
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.base_url and os.environ.get(args.api_key_env):
        base, key = args.base_url.rstrip("/"), os.environ[args.api_key_env]
    else:
        base, key = config(args.config)
        base = args.base_url.rstrip("/") if args.base_url else base
    train, cases = read_jsonl(data/"train.jsonl"), read_jsonl(data/"test.jsonl")
    formulas = json.loads((data/"formulas.json").read_text(encoding="utf-8"))
    examples, seen = [], set()
    for case in train:
        label = case["gold"]["syndrome_raw"]
        if label not in seen:
            seen.add(label)
            examples.append(case)
    explanation = (
        "\n本项目字段说明：主证、兼证均为中医证型，不能把颈痛、麻木等症状直接填作证型。"
        "仅在病例支持时采用本项目的证型名称，不为套用标签而忽略病例。"
        "训练记录中的主兼证组合为：" + "；".join(sorted(seen)) + "。"
        "其中含顿号的组合，第一项填写主证，其后项填写兼证；只有一项的记录，兼证写无。"
        "西医诊断按具体分型输出，训练记录的标签为：" + "、".join(sorted({c["gold"]["western_diagnosis"] for c in train})) + "。"
        "下列是本项目提供的经验方参考，处方可写方名及个体化加减；原方不自动套用到每名患者。"
        "参考表中的克数仅代表原方，不补写缺失的病例信息。\n"
    )
    reference = "\n".join(name+"："+"；".join(f"{r['herb']}{r['dose']:g}g" for r in items) for name, items in formulas.items())

    def conversation(profile, case):
        system = SYSTEM_PROMPT + (explanation+reference if profile == "clinic" else "")
        chat = [{"role": "system", "content": system}]
        if profile != "zero":
            for example in examples:
                chat.extend([messages(example)[1], {"role": "assistant", "content": answer_text(example)}])
        chat.append(messages(case)[1])
        return chat

    protocol = {"provider": "CPA", "base_url": base, "model": args.model,
        "backend_user_label": "dpsk-v4.1f", "model_version_verification": "Only API returned model names are independently observable",
        "n_test": len(cases), "profiles": args.profiles, "max_concurrent_calls": args.workers,
        "decoding": decoding,
        "few_shot_ids": [r["id"] for r in examples], "few_shot_selection": "First training row per syndrome, source order; same examples as local base comparator",
        "reference_source": "Provided 16-formula Word document; no test answers included in requests",
        "request_content": "Name-removed case introduction; training examples only for seven/clinic; reference and training-derived label definitions only for clinic",
        "test_input_sha256": hashlib.sha256((data/"test.jsonl").read_bytes()).hexdigest(),
        "profile_system_sha256": {p: hashlib.sha256(conversation(p, cases[0])[0]["content"].encode()).hexdigest() for p in args.profiles},
        "repetition_penalty_note": "CPA uses standard temperature=0 decoding; Qwen-specific repetition_penalty is not assumed to be supported",
        "timestamp": time.time()}
    protocol_path = out/"protocol.json"
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text(encoding="utf-8"))
        fixed = ["base_url", "model", "n_test", "profiles", "decoding", "few_shot_ids", "test_input_sha256", "profile_system_sha256"]
        changed = [field for field in fixed if previous.get(field) != protocol.get(field)]
        if changed:
            raise ValueError("Existing results use a different protocol; choose a new output directory. Changed: "+", ".join(changed))
        protocol["timestamp"] = previous["timestamp"]
    write_json(protocol_path, protocol)
    completed, jobs = {}, []
    for profile in args.profiles:
        folder = out/profile
        folder.mkdir(exist_ok=True)
        existing = read_jsonl(folder/"predictions.jsonl") if (folder/"predictions.jsonl").exists() else []
        completed[profile] = {r["id"]: r for r in existing}
        for case in cases:
            if case["id"] not in completed[profile]:
                jobs.append((profile, case))
    started = time.time()
    print(json.dumps({"pending_requests": len(jobs), "total_requests": len(cases)*len(args.profiles)}), flush=True)

    def request(job):
        profile, case = job
        body = {"model": args.model, "messages": conversation(profile, case), **decoding}
        start = time.time()
        error = None
        attempts = 0
        for attempt in range(3):
            attempts += 1
            try:
                req = urllib.request.Request(base+"/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer "+key})
                with urllib.request.urlopen(req, timeout=120) as response:
                    result = json.load(response)
                choice = result["choices"][0]
                message = choice.get("message", {})
                text = message.get("content") or ""
                if not isinstance(text, str):
                    raise TypeError("Expected plain-text completion content")
                pred = parse_output(text)
                return profile, {"id": case["id"], "split_group": case["split_group"], "gold": case["gold"],
                    "text": text, "prediction": pred, "scores": score(case["gold"], pred, formulas),
                    "requested_model": args.model, "returned_model": result.get("model"), "finish_reason": choice.get("finish_reason"),
                    "reasoning_characters": len(message.get("reasoning_content") or message.get("reasoning") or ""),
                    "usage": result.get("usage"), "seconds": time.time()-start, "attempts": attempts, "error": None}
            except urllib.error.HTTPError as exc:
                error = {"type": "http", "status": exc.code, "message": safe_error(exc.read().decode(errors="replace").replace(key, "[redacted]"))}
                if exc.code not in [429, 500, 502, 503, 504] or attempt == 2:
                    break
            except (OSError, ValueError, KeyError, TypeError) as exc:
                error = {"type": type(exc).__name__, "message": safe_error(exc)}
                if attempt == 2:
                    break
            time.sleep(min(5*(attempt+1), 15))
        pred = parse_output("")
        return profile, {"id": case["id"], "split_group": case["split_group"], "gold": case["gold"],
            "text": "", "prediction": pred, "scores": score(case["gold"], pred, formulas), "returned_model": None,
            "seconds": time.time()-start, "attempts": attempts, "error": error}

    # Interleave profiles so each gets progress under the shared three-request limit.
    ordered = []
    for case in cases:
        ordered.extend((profile, case) for profile in args.profiles if case["id"] not in completed[profile])
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(request, job) for job in ordered]
        for future in concurrent.futures.as_completed(futures):
            profile, row = future.result()
            completed[profile][row["id"]] = row
            with (out/profile/"predictions.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False)+"\n")
            counts = {p: len(rows) for p, rows in completed.items()}
            write_json(out/"status.json", {"stage": "running", "counts": counts, "elapsed_seconds": time.time()-started,
                       "errors": {p: sum(bool(r["error"]) for r in rows.values()) for p, rows in completed.items()}})
            if sum(counts.values()) % 12 == 0:
                print(json.dumps({"counts": counts, "elapsed_seconds": time.time()-started}), flush=True)
    for profile, by_id in completed.items():
        rows = [by_id[c["id"]] for c in cases]
        write_jsonl(out/profile/"predictions.jsonl", rows)
        report = aggregate(rows)
        report.update({"profile": profile, "provider": "CPA", "requested_model": args.model,
            "returned_models": sorted({r["returned_model"] for r in rows if r["returned_model"]}),
            "successful_calls": sum(r["error"] is None for r in rows), "failed_calls": sum(r["error"] is not None for r in rows),
            "finish_reason_length_n": sum(r.get("finish_reason") == "length" for r in rows),
            "total_usage": {k: sum((r.get("usage") or {}).get(k, 0) or 0 for r in rows) for k in ["prompt_tokens", "completion_tokens", "total_tokens"]},
            "interpretation": "Agreement with held-out recorded labels. No test answers sent as context; request errors counted as empty outputs in the full denominator."})
        write_json(out/profile/"metrics.json", report)
    write_json(out/"status.json", {"stage": "completed", "counts": {p: len(rows) for p, rows in completed.items()},
                                  "elapsed_seconds": time.time()-started})
    print("API_EVALUATION_COMPLETED", flush=True)


if __name__ == "__main__":
    main()
