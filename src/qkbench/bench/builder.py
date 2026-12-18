from pathlib import Path
from safetensors.torch import save_file

from .inputs import Fixtures
from .catalog import KV4, SWIGLU, public_case_json


def build(directory, out, definition, cases):
    if out.exists() and any(out.iterdir()):
        raise ValueError("choose an empty output directory")
    out.mkdir(parents=True, exist_ok=True)
    case = next(c for c in cases if c.projection is None)
    values, _ = Fixtures(Path(".")).make(definition, case, case.seed)
    save_file(dict(zip(definition.inputs, values)), str(out / "sample.safetensors"))
    (out / "definition.json").write_text(definition.model_dump_json(indent=2))
    (out / "workload.jsonl").write_text("".join(public_case_json(c) + "\n" for c in cases))
    (out / "policy.json").write_text((directory / "policy.json").read_text())
    (out / "reference.py").write_text(definition.reference)
    if definition.name == SWIGLU:
        (out / "rounding.py").write_text(Path(__file__).with_name("swiglu.py").read_text())
    args = ", ".join([*definition.inputs, *definition.outputs])
    (out / "solution.py").write_text(
        f'def run({args}):\n    raise NotImplementedError("implement the submitted operator")\n'
    )
    axes = "\n".join(
        f"| `{name}` | {axis.description} |"
        if axis.type != "expr" else f"| `{name} = {axis.expression}` | {axis.description} |"
        for name, axis in definition.axes.items()
    )
    tensors = "\n".join(
        f"| {role} | `{name}` | {spec.dtype.value} | {' × '.join(spec.shape)} | {spec.description} |"
        for role, specs in (("输入", definition.inputs), ("输出", definition.outputs))
        for name, spec in specs.items()
    )
    details = (directory / "problem_body.md").read_text().strip()
    sample_axes = ", ".join(f"{name}={size}" for name, size in case.axes.items())
    access = "输入只读。"
    performance = """性能在 H100 的默认 CUDA 流上测量。调用开始时输入已就绪，返回后该流上的消费者须能读取全部输出。仅对通过正确性检查的 workload 计时。CUDA events 覆盖整次 `run`，包括调用内的数据转换、分配和全部设备计算。编译、输入装载、调用方输出分配及缓存驱逐在计时区间外。

冷 L2 与热缓存分别预热 10 次、采样 100 次，报告 p10、中位数、p90。相同条件下的加速比为官方基线中位延迟除以提交的中位延迟。"""
    if definition.name == KV4:
        access = "仅 Cache 中指定的追加位置可写。"
        performance = "在默认 CUDA 流上返回时，输出与缓存均应可供下一步读取。"
    (out / "problem.md").write_text(f"""# {definition.name}

## Task Objective

{definition.description}

## Input / Output Specification

| 维度 | 定义与合法范围 |
|---|---|
{axes}

| 方向 | 张量 | dtype | shape | 说明 |
|---|---|---|---|---|
{tensors}

张量均在同一设备上，按标准行主序连续存储，基址按 16 字节对齐。{access}

{details}

{performance}

## Submission Requirements

提交完整源码，导出单入口 `run({args})`。按上表顺序写全调用方提供的输出。如果声明 `destination_passing_style=false`，入口只接收输入，并按表中顺序返回输出。仅可跨调用复用编译产物和形状计划。

提交须独立实现计算，运行时不得调用公开 Reference 或评测程序。目标为 `LOCAL`，支持 PyTorch、Triton 或采用 Torch binding 的 CUDA C++。清单入口格式为 `文件名::run`。包内 `solution.py` 提供签名，`reference.py` 供阅读和核对样例。运行 `python example.py` 可在 CPU 上读取 `sample.safetensors`（{sample_axes}）并查看参考输出形状。
""")
    (out / "example.py").write_text(
        "from pathlib import Path\nfrom safetensors.torch import load_file\nfrom reference import run\n"
        + f'x=load_file(str(Path(__file__).with_name("sample.safetensors")))\ny=run(*(x[k] for k in {list(definition.inputs)!r}))\n'
        + "print([tuple(t.shape) for t in (y if isinstance(y,tuple) else (y,))])\n"
    )
