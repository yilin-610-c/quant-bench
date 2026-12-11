# H100 使用

> 共享 GPU 资源与环境要求继续适用。下述 sweep 命令用于 C1/C2；两道当前任务的命令见[运行说明](../benchmark/README.md)。

本机只做开发和正确性测试，所有性能数字在 H100 上测量。共享节点没有 SLURM；每次运行先看 `nvidia-smi`，选无其他计算进程的卡，将下例的 `1` 改成所选编号。不要修改共享 Python 环境或 `verl_env`。

本机仓库根目录同步（远端不能联网；保留两端原始结果）：
```bash
rsync -az --delete --exclude artifacts/ --exclude results/ --exclude '.venv*' --exclude __pycache__/ --exclude private/ --exclude '.env*' ./ h100:~/kernel-agent-bench/
ssh h100
nvidia-smi
tmux new -s c1c2
```
在远端 tmux 内运行，按 `Ctrl-b d` 脱离，之后用 `tmux attach -t c1c2` 返回：
```bash
cd ~/kernel-agent-bench
mkdir -p artifacts
set -o pipefail
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src ~/miniconda3/envs/qkbench/bin/python -m qkbench.baselines.c1c2.benchmark measure --output artifacts/c1c2-h100-full 2>&1 | tee -a artifacts/c1c2-h100-full.log
```
程序先检查独占计算进程及负载前 GPU 无活动（防止进程列表不可见），再检查负载下 P0 和 SM 频率 ≥ 最高频率的 80%，失败会说明原因。代码须已提交；同一命令自动续跑，改 commit/环境后换输出目录。可加 `--baselines triton_w4_tuned --tasks c2 --ms 1 64` 做短测。完整 sweep 为 144 次评测，保留 3 轮独立结果。

完成后在本机仓库根目录回传：
```bash
rsync -az h100:~/kernel-agent-bench/artifacts/c1c2-h100-full/ artifacts/c1c2-h100-full/
rsync -az h100:~/kernel-agent-bench/artifacts/c1c2-h100-full.log artifacts/
```
