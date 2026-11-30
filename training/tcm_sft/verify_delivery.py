"""Load merged weights and verify local ordinary/SSE API and formula lookup."""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORT = 18080


def call(path, body=None):
    data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}"+path, data=data, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(request, timeout=90)


def main():
    global ROOT, PORT
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--model-id", default="qwen3-8b-tcm-v1")
    parser.add_argument("--model-dir")
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()
    ROOT = Path(args.root)
    PORT = args.port
    probe = socket.socket()
    try:
        probe.bind(("127.0.0.1", PORT))
    finally:
        probe.close()
    command = [sys.executable, "-u", str(ROOT/"scripts/serve.py"), "--model", args.model_dir or str(ROOT/"delivery/qwen3-8b-tcm-v1-bf16"),
               "--model-id", args.model_id,
               "--reference", str(ROOT/"delivery/formulas.json"), "--port", str(PORT)]
    with (ROOT/"logs/serve-smoke.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="8"))
        try:
            ready = False
            for _ in range(120):
                if process.poll() is not None:
                    raise RuntimeError("Merged model server exited during startup")
                try:
                    with call("/health") as response:
                        health = json.load(response)
                    ready = True
                    break
                except OSError:
                    time.sleep(1)
            if not ready:
                raise TimeoutError("Merged model service startup exceeded 120 seconds")
            case = "患者男，40岁。\n主诉：颈痛1年，左上肢麻木1周。\n症状：劳累后加重，无发热。\n查体：颈部活动受限，左侧椎间孔挤压试验阳性，霍夫曼征阴性。\n中医四诊信息：舌暗，苔薄，脉弦。"
            request = {"model": args.model_id, "messages": [{"role": "user", "content": "病例：\n"+case}], "max_tokens": 512}
            start = time.time()
            with call("/v1/chat/completions", request) as response:
                ordinary = json.load(response)
            ordinary_seconds = time.time()-start
            answer = ordinary["choices"][0]["message"]["content"]
            assert all(label+"：" in answer for label in ["西医诊断", "主证", "兼证", "方药"])
            start = time.time()
            first_piece, pieces, text, done = None, 0, "", False
            with call("/v1/chat/completions", {**request, "stream": True}) as response:
                for raw in response:
                    line = raw.decode().strip()
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        done = True
                        break
                    obj = json.loads(payload)
                    assert "error" not in obj, obj
                    content = obj["choices"][0]["delta"].get("content", "")
                    if content:
                        if first_piece is None:
                            first_piece = time.time()-start
                        pieces += 1
                        text += content
            assert pieces > 1 and done and text == answer
            with call("/reference/formulas") as response:
                formulas = json.load(response)
            assert len(formulas) == 16
            with call("/reference/lookup", {"prescription": "调身通痹方+鸡血藤15g"}) as response:
                lookup = json.load(response)
            assert lookup["formula"] == "调身通痹方" and len(lookup["base_ingredients"]) == 17
            result = {"status": "passed", "health": health, "ordinary_seconds": ordinary_seconds,
                "ordinary_completion_tokens": ordinary["usage"]["completion_tokens"], "sse_chunks": pieces,
                "sse_first_content_seconds": first_piece, "sse_total_seconds": time.time()-start,
                "ordinary_equals_stream": text == answer, "formula_count": len(formulas),
                "lookup_formula": lookup["formula"], "lookup_ingredients": len(lookup["base_ingredients"]),
                "synthetic_case_output": answer, "test_gpu": "H100 80GB GPU0", "server_kept_running": False}
            (ROOT/"results").mkdir(exist_ok=True)
            (ROOT/"results/deployment_smoke.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(result, ensure_ascii=False), flush=True)
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
