"""Pure decisions used for public feedback, locking and private reporting."""

import ast
import base64
import gzip
import json
import math
import re
from functools import lru_cache
from statistics import geometric_mean

from qkbench.bench.builder import build
from qkbench.bench.catalog import CATALOG, GEMM, KV4, SWIGLU, ROOT, digest, read_task
from qkbench.bench.checker import Policy
from qkbench.bench.evaluate import OFFICIAL
from qkbench.bench import kv4_joint
from qkbench.bench.solution import Solution
from qkbench.bench.suite import VERSION, timed_scenarios, validate_roles, validate_scenarios
from qkbench.bench.kv4_baseline import DEFAULT_ADAPTER, DIGESTS

TASKS = {"gemm": GEMM, "swiglu": SWIGLU, "kv4": KV4}
BASES = {**OFFICIAL, KV4: DIGESTS[DEFAULT_ADAPTER]}
ARCHIVE_BASES = {**OFFICIAL, KV4: DIGESTS["original"]}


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
    # Layer assignments stay on the evaluator side of the public contract.
    scenarios = [{k: v for k, v in spec.items() if k != "layer"}
                 for spec in timed_scenarios(TASKS[task])]
    if task != "kv4":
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


@lru_cache
def _contract(task):
    directory = CATALOG / ("qserve_" + task)
    definition, _ = read_task(directory)
    policy = Policy.model_validate_json((directory / "policy.json").read_text())
    return digest(definition.model_dump(mode="json")), policy.model_dump(exclude_none=True)


def _verified_outputs(row, policy):
    # Two initial replays and two on changed input. Timed cases also check
    # the outputs captured after cold and warm measurement.
    checks = row.get("checks")
    role = row.get("role")
    count = {"correctness": 4, "performance": 6}.get(role)
    if not isinstance(checks, list) or len(checks) != count:
        return False
    axes = row.get("workload", {}).get("axes", {})
    if any(type(axes.get(k)) is not int or axes[k] <= 0 for k in ("M", "N" if row["task"] == GEMM else "I")):
        return False
    sizes = ({"Y": axes["M"] * axes["N"]} if row["task"] == GEMM
             else {"codes": axes["M"] * axes["I"], "scales": axes["M"]})
    for outputs in checks:
        if not isinstance(outputs, dict) or outputs.keys() != sizes.keys():
            return False
        for name, size in sizes.items():
            score = outputs[name]
            if (not isinstance(score, dict) or score.get("passed") is not True
                    or score.get("elements") != size):
                return False
            if name == "Y":
                ratio, error = score.get("matched_ratio"), score.get("max_abs")
                if (type(ratio) not in (float, int) or not policy["matched_ratio"] <= ratio <= 1
                        or type(error) not in (float, int) or not 0 <= error <= policy["max_error_cap"]):
                    return False
            elif score.get("outside") != 0:
                return False
    return True


def eligible(r):
    if r["task"] != KV4:
        name = {GEMM: "gemm", SWIGLU: "swiglu"}.get(r["task"])
        if name is None or r.get("status") != "passed":
            return False
        _, policy = _contract(name)
        return r.get("policy") == policy and _verified_outputs(r, policy)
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
    """Summarize new measurements against the current baseline only."""
    return _summarize(task, rows, anchors, split, archived=False)


def summarize_archive(task, rows, anchors, split):
    """Reconstruct the original pilot summaries with their historical baseline."""
    return _summarize(task, rows, anchors, split, archived=True)


def _validate_case(row, task, split, first):
    protocol = ("commit", "suite", "definition_digest", "timer_version", "policy")
    if (row.get("version") != 1 or row.get("task") != task or row.get("split") != split
            or row.get("dirty") is not False or not row.get("solution_digest")
            or any(not row.get(k) or row[k] != first[k] for k in protocol)):
        raise ValueError("incompatible evaluation protocol")
    workload = row.get("workload")
    if (not isinstance(workload, dict) or workload.get("purpose") != row["role"]
            or "effective_seed" not in row
            or row.get("case_digest") != digest([workload, row["effective_seed"]])):
        raise ValueError("inconsistent input or scenario identity")


def _summarize(task, rows, anchors, split, *, archived):
    target = TASKS[task]
    validate_roles(target, (r.get("role") for r in rows))
    validate_roles(target, (a.get("role") for a in anchors))
    expected = (ARCHIVE_BASES if archived else BASES)[target]
    version = "original" if archived else DEFAULT_ADAPTER
    if target == KV4 and any(
        a.get("solution_digest") != expected or a.get("baseline_adapter", version) != version
        for a in anchors
    ):
        raise ValueError(f"KV4 requires {version} anchors for both splits")
    definition, policy = _contract(task)
    if archived and legacy_kv4(anchors[0]):
        policy = dict(id="kv4-diagnostic", version=1, method="kv4-diagnostic-v1", atol=0, rtol=0, matched_ratio=1)
    if anchors[0].get("definition_digest") != definition or anchors[0].get("policy") != policy:
        raise ValueError("unrecognized task definition or checker policy")
    if (len({a["case_digest"] for a in anchors}) != len(rows)
            or len({r["solution_digest"] for r in rows}) != 1):
        raise ValueError("duplicate cases or mixed submissions")
    suite = anchors[0].get("suite")
    if (not isinstance(suite, dict) or suite.get("version") != VERSION or suite.get("split") != split
            or not suite.get("corpus") or not suite.get("protocol")):
        raise ValueError("invalid suite metadata")
    for r, a in zip(rows, anchors, strict=True):
        _validate_case(r, target, split, anchors[0])
        _validate_case(a, target, split, anchors[0])
        if a["solution_digest"] != expected or not eligible(a) or r["case_digest"] != a["case_digest"]:
            raise ValueError("incompatible baseline or scenario")
        if target != KV4 and r["status"] == "passed" and not eligible(r):
            raise ValueError("missing or contradictory output checks")
    # Both sides already have the same validated workload digests in the same order.
    validate_scenarios(target, anchors)
    perf, official = [], []
    ok = all(eligible(r) for r in rows)
    for r, a in zip(rows, anchors):
        if r["role"] == "performance":
            if not median(a):
                raise ValueError("unverified baseline")
            if median(r):
                if not compatible(r, a):
                    raise ValueError("different measurement environment")
                perf.append(median(r))
            official.append(median(a))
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
        **({"baseline_adapter": version} if target == KV4 and not archived else {}),
    )


def load_anchors(root, task):
    """Validate both splits before requesting code or scheduling a measurement."""
    dev, holdout = [read(root / "anchors" / f"{task}-official-{s}.jsonl") for s in ("dev", "holdout")]
    for split, records in (("dev", dev), ("holdout", holdout)):
        if not summarize(task, records, records, split)["eligible"]:
            raise ValueError("unverified baseline")
    a, b = dev[0], holdout[0]
    for key in ("commit", "definition_digest", "policy", "timer_version", "solution_digest"):
        if not a.get(key) or a[key] != b.get(key):
            raise ValueError(f"dev/holdout baseline mismatch in {key}")
    for key in ("version", "corpus", "protocol"):
        if not a["suite"].get(key) or a["suite"][key] != b["suite"].get(key):
            raise ValueError(f"dev/holdout suite mismatch in {key}")
    return dev, holdout


def choose(results):
    indices = [i for i, s in enumerate(results, 1) if s["eligible"]]
    return min(indices, key=lambda i: (results[i - 1]["cold_us"], i)) if indices else None
