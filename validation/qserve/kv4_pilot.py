"""Supervised KV4 correctness pilot. Only the public bundle and public feedback leave the host."""
import argparse
import base64
import gzip
import json
import os
from pathlib import Path
import time

from qkbench.agent.model import ChatModel, CostBudget, load_config
from qkbench.bench.catalog import ROOT

PROMPT = """Implement one step of QServe KV4 grouped-query decode for an NVIDIA H100
(SM90, torch 2.8.0+cu128, Triton 3.4.0, CUDA 12.8). The bundled Chinese specification is
authoritative. You have no tools, network, external implementations, filesystem or evaluator.
Implement your own algorithm using installed PyTorch and/or Triton. Do not use a ready-made
attention operator, call the public reference, access external code, or cache data across calls.
Read the public reference as a specification only. Keep all inputs and intermediate tensors on
GPU. Use the destination-passing interface in solution.py, writing Y and only the designated
append slots in Cache. All inputs except those slots are immutable. No code outside the task.
Prioritize correctness, then efficient GPU implementation. This pilot has at most two submissions
and does not measure latency. If there are issues, you may receive public correctness feedback
after submission one. Return a complete, standalone solution.py in exactly one fenced python
block. No other text. Do not include tests. sample.safetensors is gzip-compressed and base64
encoded in the JSON. No hidden values or private tests are supplied."""


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("archive", type=Path)
    ap.add_argument("attempt", type=int, choices=[1,2])
    ap.add_argument("--allow-api", action="store_true")
    a = ap.parse_args()
    names = {"definition.json","example.py","policy.json","problem.md","reference.py",
             "sample.safetensors","solution.py","workload.jsonl"}
    if {p.name for p in a.bundle.iterdir()} != names or any(p.is_symlink() for p in a.bundle.iterdir()):
        ap.error("unexpected bundle contents")
    payload = {k: (base64.b64encode(gzip.compress((a.bundle/k).read_bytes(),mtime=0)).decode()
                   if k.endswith("safetensors") else (a.bundle/k).read_text()) for k in sorted(names)}
    messages = [dict(role="system",content=PROMPT),dict(role="user",content=json.dumps(payload,ensure_ascii=False))]
    archive = a.archive
    if a.attempt == 2:
        if json.loads((archive/"s1/messages.json").read_text()) != messages:
            ap.error("public inputs changed")
        messages.extend([dict(role="assistant",content=(archive/"s1/reply.txt").read_text()),
                         dict(role="user",content=(archive/"feedback.txt").read_text())])
    config = load_config(ROOT/"configs/agents/deepseek_flash_thinking.json")
    if config["model"] != "deepseek-flash" or config["base_url"] != "https://api.deepseek.com":
        ap.error("unexpected endpoint or model")
    public = json.dumps(messages,ensure_ascii=False)
    bound = ((len(public.encode())+1024)*config["input_price_per_million"]+
             config["max_tokens"]*config["output_price_per_million"])/1e6
    print(f"Public request bytes {len(public.encode())}, request reserve USD {bound:.4f}",flush=True)
    if not a.allow_api:
        return
    if not os.environ.get(config["api_key_env"]):
        ap.error("DeepSeek variable not loaded")
    archive.mkdir(exist_ok=True,mode=0o700)
    dest=archive/f"s{a.attempt}"
    dest.mkdir(mode=0o700)
    if a.attempt==1:
        with (archive/"start").open("x") as f:
            f.write(str(time.time()))
    seconds=float((archive/"start").read_text())+1200-time.time()
    if seconds <= 0:
        ap.error("20-minute session ended")
    (dest/"messages.json").write_text(public)
    path=archive/"cost.json"
    spent=json.loads(path.read_text()) if path.exists() else 0
    budget=CostBudget(1.0,spent,bound,checkpoint=lambda: path.write_text(json.dumps(budget.spent)))
    client=ChatModel(config,allow_api=True,budget=budget)
    client.attempt_logger=lambda row: (dest/f"api-{row['attempt']}.json").write_text(
        json.dumps({k:row[k] for k in ("status","usage","estimated_cost","model","elapsed_seconds","finish_reason")},indent=2))
    reply=client(messages,seconds,config["max_tokens"])
    (dest/"reply.txt").write_text(reply.content or "")
    print("Response",reply.finish_reason,"characters",len(reply.content or ""),"cost bound",budget.spent)


if __name__=="__main__":
    run()
