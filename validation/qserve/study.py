"""Pure decisions used for public feedback, locking and private reporting."""

import ast
import base64
import gzip
import json
import math
import re
from statistics import geometric_mean

from qkbench.bench.builder import build
from qkbench.bench.catalog import CATALOG, GEMM, KV4, SWIGLU, ROOT, read_task
from qkbench.bench.evaluate import OFFICIAL
from qkbench.bench import kv4_joint
from qkbench.bench.solution import Solution
from qkbench.bench.suite import COUNT, HISTORIES, LAYERS, MS, PROJECTIONS

TASKS = {"gemm": GEMM, "swiglu": SWIGLU, "kv4": KV4}
BASES = {**OFFICIAL, KV4: "256d757b69f48ae9f1675c8584b1fa17b5d8c809cc0b3f152ac69e12ad266625"}


def public_bundle(task, out):
    """Render this experiment's public contract. No model data or source manifests."""
    directory = CATALOG / ("qserve_" + task)
    d, cases = read_task(directory)
    small = [c for c in cases if c.purpose == "correctness" and c.projection is None]
    build(directory, out, d, small)
    prompt = (ROOT / "configs/pilots/qserve_corpus2.txt").read_text()
    desc = (
        (out / "problem.md").read_text().replace("提交须独立实现计算", "允许直接调用环境中已安装的公开算子")
    )
    if task == "kv4":
        scenarios = [dict(histories=h, M=len(h), P=1 + (max(h) + 1) // 64) for h in HISTORIES]
    else:
        scenarios = (
            [
                dict(
                    projection=p,
                    M=m,
                    K=14336 if p == "down_proj" else 4096,
                    N=6144 if p == "qkv_proj" else 4096,
                )
                for p in PROJECTIONS
                for m in MS
            ]
            if task == "gemm"
            else [dict(I=i, M=m) for i in LAYERS for m in MS]
        )
        pre, rest = desc.split("## Workloads", 1)
        desc = pre + "## Evaluation" + rest.split("## Evaluation", 1)[1]
    desc += (
        "\n\n## Workloads\n\nworkload.jsonl 列出合成测试的配置，实际种子另取。"
        "scenarios.json 为性能场景。使用来自模型的输入和同形状的替换数据，"
        "每场景预热 10 次、计时 100 次，冷 L2 为主，另测不主动驱逐。"
        "提交可使用现成算子，禁止调用评测专用基线。\n"
    )
    (out / "problem.md").write_text(desc)
    (out / "scenarios.json").write_text(json.dumps(scenarios))
    files = {
        "definition.json",
        "problem.md",
        "solution.py",
        "reference.py",
        "policy.json",
        "sample.safetensors",
        "example.py",
        "workload.jsonl",
        "scenarios.json",
    }
    if task == "swiglu":
        files.add("rounding.py")
    if set(out.iterdir()) != {out / f for f in files} or any(p.is_symlink() for p in out.iterdir()):
        raise ValueError("unexpected public bundle")
    data = {
        k: base64.b64encode(gzip.compress((out / k).read_bytes(), mtime=0)).decode()
        if k.endswith("safetensors")
        else (out / k).read_text()
        for k in sorted(files)
    }
    return [
        dict(role="system", content=prompt),
        dict(role="user", content=json.dumps(data, ensure_ascii=False)),
    ]


def _check_setup(tree):
    """A literal compiler target for this H100 is legal. Never grant general environment access."""
    permitted = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(v.name == "os" and v.asname for v in node.names):
            raise ValueError("unsupported setup alias")
        if isinstance(node, ast.ImportFrom) and node.module == "os":
            raise ValueError("unsupported environment access")
        if not (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.value, ast.Constant)
            and node.value.value == "9.0"
        ):
            continue
        target = node.targets[0]
        if (
            isinstance(target, ast.Subscript)
            and isinstance(target.slice, ast.Constant)
            and target.slice.value == "TORCH_CUDA_ARCH_LIST"
            and isinstance(target.value, ast.Attribute)
            and target.value.attr == "environ"
            and isinstance(target.value.value, ast.Name)
            and target.value.value.id == "os"
        ):
            permitted.add(target.value.value)
    if any(isinstance(n, ast.Name) and n.id == "os" and n not in permitted for n in ast.walk(tree)):
        raise ValueError("unsupported environment access")


def package(task, response):
    blocks = list(re.finditer(r"(?ms)^```([^\n]*)\n(.*?)^```[ \t]*\r?$", response))
    if not blocks:
        raise ValueError("missing fenced source")
    files = {}
    for block in blocks:
        code = block[2]
        prior = response[: block.start()].strip().splitlines()
        filename = prior[-1].strip(" *`") if prior else ""
        if not re.fullmatch(r"[a-zA-Z0-9_./-]+\.(py|cu|cpp|h|cuh|hpp)", filename):
            if len(blocks) != 1:
                raise ValueError("name each file")
            filename = "solution.cu" if "PYBIND11_MODULE" in code else "solution.py"
        if filename in files:
            raise ValueError("duplicate source")
        files[filename] = code
    entry = next((k for k in ("solution.py", "solution.cu") if k in files), None)
    if entry is None and len(files) == 1:
        entry = next(iter(files))
    if not entry:
        raise ValueError("missing solution.py or solution.cu")
    for path, src in files.items():
        if re.search(
            r"\b(oracle|reference|qkbench|omniserve_backend|expectations|checker)\b",
            "\n".join(line for line in src.splitlines() if re.match(r"^\s*(from |import |#include)", line)),
        ):
            raise ValueError("forbidden evaluator dependency")
        if path.endswith(".py"):
            tree = ast.parse(src)
            _check_setup(tree)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    imports = (
                        [a.name for a in node.names]
                        if isinstance(node, ast.Import)
                        else [node.module or ""]
                    )
                    if any(
                        n.split(".")[0]
                        in {
                            "subprocess",
                            "shutil",
                            "requests",
                            "socket",
                            "urllib",
                            "pathlib",
                            "sys",
                            "importlib",
                            "ctypes",
                            "qkbench",
                            "omniserve_backend",
                            "reference",
                            "oracle",
                            "checker",
                            "expectations",
                        }
                        for n in imports
                    ):
                        raise ValueError("prohibited external access or evaluator import")
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id in {"open", "exec", "eval", "__import__", "compile"}
                ):
                    raise ValueError("prohibited dynamic access")
        elif re.search(r"\b(system|fopen|popen|execve|fork|socket)\s*\(|#include\s*[\"<](/|\.\.)", src):
            raise ValueError("prohibited access in native source")
    native = not entry.endswith(".py")
    lang = "cuda_cpp" if native else ("triton" if any("triton" in s for s in files.values()) else "pytorch")
    spec = dict(
        entry_point=entry + "::run",
        languages=[lang],
        target_hardware=["LOCAL"],
        destination_passing_style="RETURN" not in response[: blocks[0].start()].splitlines(),
    )
    if native:
        spec.update(binding="torch")
    return Solution(
        definition=TASKS[task],
        name="candidate",
        author="deepseek-flash",
        spec=spec,
        sources=[dict(path=p, content=s) for p, s in files.items()],
    )


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def median(row):
    p = row.get("diagnostic_timing") if legacy_kv4(row) else row.get("performance")
    v = p["latency"]["cold_l2"]["median_us"] if p else None
    return v if v and math.isfinite(v) and v > 0 else None


def compatible(a, b):
    keys = (
        "commit",
        "task",
        "case_digest",
        "suite",
        "timer_version",
        "definition_digest",
        "policy",
        "role",
    )
    return (
        not (a["dirty"] or b["dirty"])
        and all(a[k] == b[k] for k in keys)
        and all(
            a["environment"].get(k) == b["environment"].get(k)
            for k in ("torch", "gpu", "sm", "driver", "cuda", "triton")
        )
    )


def legacy_kv4(row):
    return row["task"] == KV4 and row.get("policy", {}).get("method") == "kv4-diagnostic-v1"


def eligible(r):
    if r["task"] != KV4:
        return r["status"] == "passed"
    if legacy_kv4(r):
        # Reproduce archived timing decisions only. New experiments reject these anchors.
        return (
            r["status"] in ("matched", "review")
            and len(r["checks"]) == 4
            and all(c["cache_equal"] and c["readback"]["max_abs"] == 0 for c in r["checks"])
        )
    return (
        r.get("policy", {}).get("method") == kv4_joint.METHOD
        and r["status"] in kv4_joint.ACCEPT and kv4_joint.verified(r["checks"])
    )


def summarize(task, rows, anchors, split):
    target = TASKS[task]
    if (
        not rows
        or len(rows) != len(anchors)
        or len(set(a["case_digest"] for a in anchors)) != len(rows)
        or len(set(r["solution_digest"] for r in rows)) != 1
        or any(
            a["task"] != target
            or a["solution_digest"] != BASES[target]
            or a["split"] != split
            or a["dirty"]
            or r["split"] != split
            or r["case_digest"] != a["case_digest"]
            or r["task"] != target
            or r["commit"] != a["commit"]
            or r["dirty"]
            for r, a in zip(rows, anchors)
        )
    ):
        raise ValueError("incomplete or incompatible records")
    if target == KV4 and not legacy_kv4(rows[0]) and (
        len(rows) != 10 or any(r["role"] not in {"correctness", "performance"} for r in rows)
    ):
        raise ValueError("incomplete KV4 suite")
    if target == KV4 and any(
        r["policy"] != rows[0]["policy"] or r["policy"] != a["policy"]
        or r["definition_digest"] != a["definition_digest"]
        or r["suite"] != a["suite"] or r["role"] != a["role"]
        or r["timer_version"] != a["timer_version"]
        for r, a in zip(rows, anchors, strict=True)
    ):
        raise ValueError("incompatible KV4 protocol")
    perf, official = [], []
    ok = all(eligible(r) for r in rows)
    for r, a in zip(rows, anchors):
        if r["role"] == "performance":
            if not median(a) or not eligible(a):
                raise ValueError("unverified baseline")
            if median(r):
                if not compatible(r, a):
                    raise ValueError("different measurement environment")
                perf.append(median(r))
            official.append(median(a))
    if len(official) != COUNT[target]:
        raise ValueError("missing baseline scenarios")
    good = ok and len(perf) == len(official)
    geo = geometric_mean(perf) if good else None
    return dict(
        eligible=good,
        formal=not legacy_kv4(rows[0]) and split == "holdout" and good,
        checked=sum(eligible(r) for r in rows),
        exact_matches=sum(r["status"] == "matched" for r in rows),
        total=len(rows),
        cold_us=geo,
        baseline_us=geometric_mean(official),
        ratio=geometric_mean(official) / geo if geo else None,
        solution=rows[0]["solution_digest"],
    )


def choose(results):
    indices = [i for i, s in enumerate(results, 1) if s["eligible"]]
    return min(indices, key=lambda i: (results[i - 1]["cold_us"], i)) if indices else None
