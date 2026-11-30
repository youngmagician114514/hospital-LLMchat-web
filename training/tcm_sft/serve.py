"""Small OpenAI-compatible, single-GPU inference server for the delivered model."""
import argparse
import asyncio
import json
import threading
import time
import uuid
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from common import SYSTEM_PROMPT, formula_reference_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-id", default="qwen3-8b-tcm-v1")
    ap.add_argument("--reference")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    args = ap.parse_args()
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left", local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True).to("cuda").eval()
    formulas = json.loads(Path(args.reference).read_text(encoding="utf-8")) if args.reference else {}
    app = FastAPI(title="TCM SFT inference")
    lock = asyncio.Lock()
    model_id = args.model_id

    @app.get("/health")
    async def health():
        return {"status": "ok", "model": model_id, "thinking": False}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_id, "object": "model", "owned_by": "local"}]}

    @app.get("/reference/formulas")
    async def reference():
        return formulas

    @app.post("/reference/lookup")
    async def lookup(request: Request):
        body = await request.json()
        text = str(body.get("prescription", ""))
        name = formula_reference_name(text, formulas)
        return {"formula": name, "base_ingredients": formulas.get(name, []), "prescription_as_recorded": text,
                "scope": "原方组成；加减内容保留在处方文本中，未自动合并"}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        if body.get("model", model_id) != model_id:
            raise HTTPException(404, "Unknown model")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or any(not isinstance(m.get("content"), str) for m in messages):
            raise HTTPException(400, "messages must contain text content")
        if messages[0].get("role") != "system":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, *messages]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
        limit = int(body.get("max_tokens", 768))
        if limit < 1 or limit > 1024 or inputs.input_ids.shape[1] + limit > 4096:
            raise HTTPException(400, "Use max_tokens 1..1024 and input plus output <= 4096 tokens")
        identity = "chatcmpl-" + uuid.uuid4().hex
        created = int(time.time())
        kwargs = dict(**inputs, max_new_tokens=limit, do_sample=False, use_cache=True,
                      pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                      repetition_penalty=1.10)
        if not body.get("stream", False):
            async with lock:
                with torch.inference_mode():
                    output = await asyncio.to_thread(model.generate, **kwargs)
            suffix = output[0, inputs.input_ids.shape[1]:]
            answer = tokenizer.decode(suffix, skip_special_tokens=True)
            return {"id": identity, "object": "chat.completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": inputs.input_ids.shape[1], "completion_tokens": len(suffix), "total_tokens": len(output[0])}}

        async def stream():
            async with lock:
                streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=120)
                error = []

                def generate():
                    try:
                        with torch.inference_mode():
                            model.generate(**kwargs, streamer=streamer)
                    except Exception as exc:
                        error.append(str(exc))
                        streamer.end()

                thread = threading.Thread(target=generate, daemon=True)
                thread.start()

                def next_piece():
                    try:
                        return next(streamer)
                    except StopIteration:
                        return None

                while True:
                    piece = await asyncio.to_thread(next_piece)
                    if piece is None:
                        break
                    if piece:
                        chunk = {"id": identity, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                 "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                        yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
                await asyncio.to_thread(thread.join, 5)
                if error:
                    yield "data: " + json.dumps({"error": {"message": error[0]}}, ensure_ascii=False) + "\n\n"
                else:
                    yield "data: " + json.dumps({"id": identity, "object": "chat.completion.chunk", "created": created,
                        "model": model_id, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}) + "\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
