# Hopf-Skyrme CPU/GPU Prototype

这是量子潮水理论重构纲领的第一轮仿真项目，用于复现和校准 Faddeev-Skyrme 型 Hopfion 的最小数值链路。项目包含 CPU、GPU/CuPy 与 PyTorch 版本的 Hopf-Skyrme 场构型生成、拓扑荷估计、约束退火、Hessian/Lanczos 诊断与 Hessian-guided perturbation 工具。

> Status: research prototype. The numerical results are exploratory and should be treated as reproducible computational evidence, not as a finished physical proof.

## Highlights

- Implements a minimal Faddeev-Skyrme / Hopfion simulation chain on 3D grids.
- Supports Hopf charge initialization through `(p, q)` ansatz parameters.
- Supports constrained relaxation with a soft Hopf-charge penalty.
- Supports PyTorch CUDA relaxation for long runs.
- Supports Lanczos Hessian-vector-product diagnostics and Ritz-mode perturbation.
- Current best high-charge result: a Q12 finalish low-energy candidate at `N=96, L=12`.

## Charge-series snapshot

The project currently contains a staged numerical chain rather than only a single Q12 endpoint. The lower-charge runs are useful as calibration points for the Q12 experiment.

| Sector | Status | Representative result | Notes |
|---|---|---:|---|
| Q=1 | Stabilized calibration | `E≈434.415`, `Q_fft≈-0.895575` | N=80,L=10 unconstrained long run; N=96,L=12 also cross-checked. |
| Q=2 | Stabilized calibration | `E≈560.940`, `Q_fft≈-1.875251` | N=96,L=12, `p=1,q=2,scale=3.0`; short unconstrained stability check passed. |
| Q=3 | Initial-charge calibration / planned relaxation chain | best N=64 scan point: `scale=5.0`, `Q_fft≈-2.724515`, `E≈1271.76` | Q=3 section documents the N=64 scale scan and the recommended N=96,L=12 GPU relaxation commands. |
| Q=12 | Finalish high-charge candidate | `E=2332.88818359`, `Q_fft=-11.07084962` | N=96,L=12, `p=3,q=4,scale=6.0`; final low-energy candidate with reference Hessian diagnostic. |

Important interpretation note: the Q=3 entry is not claimed as a fully relaxed final Q=3 minimum. It is a documented calibration stage showing how the charge-3 sector is approached and how the N=96 GPU relaxation chain should be launched.

## Current best Q12 finalish result

The current best Q12 candidate was obtained by repeated constrained relaxation, Hessian-guided perturbation, and long-hold smoothing.

```text
N=96
L=12
dtype=float32
p=3, q=4, scale=6.0
relaxation q_penalty=8000
relaxation q_target=-11.075
final E=2332.88818359
final E2=1999.34497070
final E4=333.54312134
final Q_fft=-11.07084962
core_volume=5676.4863
q_guard triggered=false
```

Final field:

```text
outputs/Q12_final_confirm_qpen8000_target11075_relax10000_lr3e7/nfield_q1_torch.npy
```

Previous final Hessian diagnostic, before the last short confirmation descent:

```text
outputs/hessian_Q12_finalish_qpen8000_target110708_iters40_seed1234
```

The last Hessian line scan at `E≈2334.45, Q≈-11.07084` still showed residual negative Ritz values, but the strongest scanned objective decrease was only about `1.8e-2` for `eps=0.05`. Therefore this configuration should be interpreted as a high-value finalish numerical candidate, not as a rigorously Hessian-positive local minimizer.

## Scope boundary: Q12 is not a 12-ratio frequency claim

The Q12 result in this repository refers to a static Hopf-charge sector: the nominal Hopf charge is `Q=p*q=12` for the `p=3,q=4` ansatz. It should not be confused with any separate “12-ratio” dynamical frequency fingerprint.

This repository currently does not claim that a frequency ratio `ω/ω0≈12` has been observed, revived, or validated. The existing Hessian/Lanczos diagnostics are static curvature probes of the energy functional. They are not physical frequency calculations unless a dynamical kinetic metric `K` and a background frequency `ω0` are defined, leading to a generalized mode equation such as:

```text
H u = ω² K u
```

At the current stage, the Q12 field is best understood as a possible future platform for dynamical spectral tests, not as evidence for a 12-ratio frequency law.

## Quick start

Install the basic Python dependencies:

```bash
pip install -r requirements.txt
```

For CUDA PyTorch runs, install a PyTorch build matching your CUDA/runtime environment from the official PyTorch instructions.

Smoke run:

```bash
python src/hopf_skyrme_torch.py --n 32 --length 8 --p 1 --q 1 --scale 2.0 --steps 10 --hopf-every 10 --out outputs/smoke_torch
```

Example Q12-style relaxation command:

```bash
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 3 --q 4 --scale 6.0 --steps 50000 --q-penalty 8000 --q-target -11.075 --q-guard 10.0 --lr 0.0000005 --grad-clip 0.015 --print-every 2000 --hopf-every 2000 --out outputs/Q12_run
```

Example Hessian diagnostic:

```bash
python src/hopf_hessian_torch.py --field outputs/Q12_run/nfield_q1_torch.npy --length 12 --iters 40 --seed 1234 --device cuda --hvp-mode constrained --q-penalty 8000 --q-target -11.0708 --scan-modes 8 --save-modes 8 --out outputs/hessian_Q12_run
```

## Repository layout

```text
src/hopf_skyrme.py          CPU baseline implementation
src/hopf_skyrme_gpu.py      GPU/CuPy implementation
src/hopf_skyrme_torch.py    PyTorch CPU/CUDA implementation
src/hopf_hessian_torch.py   Hessian/Lanczos diagnostic tool
src/perturb_nfield.py       Apply saved Ritz-mode perturbations
metadata.json               dataset metadata for Zenodo-style archival
requirements.txt            Python dependencies
LICENSE                     MIT license
```

Generated data under `outputs/` can become large and is ignored by `.gitignore` for normal GitHub uploads. If a specific result needs to be archived, use GitHub Releases, external object storage, or a small curated artifact bundle.

## Quantum Tide theory outlook and boundaries

In this repository, “量子潮水 / Quantum Tide” is used as a working research metaphor and modeling program: global topological constraints and nonlinear field relaxation are treated as a kind of tide-like redistribution mechanism over a field configuration space. The present code tests one concrete numerical carrier of that idea: Hopf-linked Faddeev-Skyrme configurations.

### Near-term value

The strongest current result is computational, not speculative:

```text
A high-charge Q12 Hopf-Skyrme candidate can be evolved to E≈2332.89 while keeping Q_fft≈-11.07085 without topology leakage under the tested constrained-relaxation workflow.
```

This supports the existence of a robust low-energy valley for high-charge linked field configurations at the tested resolution and parameters.

### Medium-term research direction

The next high-value step is to build a charge series:

```text
Q=1,2,3,4,6,8,10,12
```

and compare:

```text
E(Q), E/Q, E/Q^(3/4), core volume, morphology, Hessian line-scan residuals
```

That would turn a single Q12 result into a scaling-law investigation and would make the theory easier to compare with known Hopfion/Faddeev-Skyrme literature.

### Relation to gravity and cosmology

A cautious possible bridge to gravity is through effective-field or emergent-geometry language: if stable topological field configurations store energy, curvature-like or metric-like responses might be modeled through an effective stress-energy tensor. However, this repository does not yet implement general relativity, curved spacetime dynamics, semiclassical gravity, or a validated coupling to Einstein equations.

Therefore the defensible statement is:

```text
The current work may provide numerical toy models for topological energy localization and nonlinear field relaxation. It does not yet demonstrate a theory of gravity, dark matter, dark energy, or quantum gravity.
```

To make a gravity-facing claim credible, future work would need at least:

1. a well-defined continuum Lagrangian and stress-energy tensor;
2. dimensional units and parameter calibration;
3. coupling to a metric or background geometry;
4. tests against known GR/QFT limits;
5. falsifiable predictions distinct from standard Hopf-Skyrme behavior.

### Relation to quantum information

The topological aspect suggests possible analogies with protected states and robust information encoding. At the current stage this is only an analogy. The code does not demonstrate quantum computation, quantum error correction, or experimentally realizable qubits. A safe framing is “topological soliton numerics and nonlinear field-configuration memory,” not a finished quantum technology.

## License

This project is released under the MIT License. See `LICENSE`.

## 研究进展记录

### Phase 1：Q=1 稳定性验证，已阶段性通过

不要继续在 Q=1 上反复循环。当前 Q=1 的目标已经达到：

```text
强拓扑软约束 → 弱拓扑软约束 → 无约束短跑 → 无约束长跑
```

关键结果：

| 网格/盒子 | 流程 | 结果 |
|---|---|---|
| N=80, L=10 | q_penalty=100→30→10→3→0 | 无约束长跑 3000 步稳定 |
| N=96, L=12 | q_penalty=30→10 | 更大盒子复核成功 |

N=80,L=10 无约束长跑最终结果：

```text
q_penalty = 0
steps = 3000
Q_fft: -0.897046 → -0.895575
E: 438.788 → 434.415
coreV: 4105.54 → 4054.14
```

N=96,L=12 复核结果：

```text
q_penalty = 30:
Q_fft: -0.913008 → -0.909377
E: 539.279 → 497.076

q_penalty = 10:
Q_fft: -0.909377 → -0.906980
E: 497.077 → 477.676
```

阶段性结论：

```text
Q=1 Hopf-Skyrme 扭结构型已经获得初步稳定性和盒子复核。
它不是单纯靠强约束硬撑，也不是 N=80 小盒子偶然。
Phase 1 可以收口，后续不要继续在 Q=1 退火链上消耗时间。
```

### Phase 2：下一步任务，高 Hopf 荷能量序列

下一步不是继续 Q=1，也不是 Hessian，而是做：

```text
Q=2, Q=3 初值校准 → 拓扑保持退火 → 能量序列 E1,E2,E3
```

目标是验证质量公式的下一层数值载体：

```text
m_Q c^2 = min_{Q_H=Q} E[n]
```

当前脚本已支持：

```text
--p
--q
--charge
```

优先测试 Q=2 的实际初值荷数。先跑：

```bash
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 1 --q 2 --scale 1.8 --steps 0 --hopf-every 1 --out outputs/init_Q2_p1q2_N96_L12_s18
```

再对照：

```bash
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 2 --q 1 --scale 1.8 --steps 0 --hopf-every 1 --out outputs/init_Q2_p2q1_N96_L12_s18
```

已知旧的 spinor-ratio ansatz 实测：

```text
p=1,q=2: Q_fft ≈ -0.886333，仍是 Q≈1，不可作为 Q=2 初值
p=2,q=1: Q_fft ≈ -3.270387，更像欠解析的 Q≈4，不可作为 Q=2 初值
```

当前代码已切换到更直接的轴对称形式：

```text
W = [2(x+iy)]^p / [2z + i(r^2-1)]^q
```

直接轴对称 ansatz 已完成重新测试，结果如下。

直接轴对称 ansatz 重新测试结果：

```text
direct p=2,q=1, scale=1.8:
Q_fft ≈ -1.550551，但 E≈6266、coreV≈13136，构型充满盒子，不适合继续。

direct p=1,q=2, scale=1.8:
Q_fft ≈ -1.674235，E≈418.56、coreV≈177.88，是目前最好的 Q=2 候选方向。
```

后续不要再试 `p=2,q=1`。优先对 `p=1,q=2` 扫 scale，把 `Q_fft` 推近 -2。

`p=1,q=2` 直接轴对称初值 scale 扫描结果：

| scale | Q_fft | E | coreV |
|---:|---:|---:|---:|
| 1.2 | -1.343719 | 341.19 | 54.05 |
| 1.4 | -1.491994 | 369.17 | 84.62 |
| 1.6 | -1.597418 | 394.27 | 125.63 |
| 1.8 | -1.674235 | 418.56 | 177.88 |
| 2.0 | -1.731579 | 442.97 | 243.27 |
| 2.2 | -1.775350 | 467.90 | 321.57 |
| 2.4 | -1.809431 | 493.51 | 419.47 |
| 2.6 | -1.836439 | 519.84 | 535.69 |
| 2.8 | -1.858179 | 546.90 | 669.45 |
| 3.0 | -1.875922 | 574.69 | 824.37 |

当前 Q=2 最佳初值选择：

```text
p=1,q=2, scale=3.0
Q_fft≈-1.876
```

不要再继续盲目增大 scale；下一步用 `scale=3.0` 进入 Q=2 拓扑约束退火。

Q=2 第一轮退火结果：

```text
N=96,L=12,p=1,q=2,scale=3.0,q_penalty=100,steps=2000
Q_fft: -1.875922 → -1.875762
E: 574.691 → 565.986
coreV: 824.37 → 874.54
```

Q=2 第二轮退火结果：

```text
continued from qpen100, q_penalty=30, steps=2000
Q_fft: -1.875762 → -1.875460
E: 565.987 → 562.540
coreV: 874.54 → 902.15
```

Q=2 第三轮退火结果：

```text
continued from qpen30, q_penalty=10, steps=2000
Q_fft: -1.875460 → -1.875298
E: 562.540 → 561.256
coreV: 902.15 → 913.76
```

Q=2 无约束短跑结果：

```text
continued from qpen10, q_penalty=0, steps=1000
Q_fft: -1.875298 → -1.875251
E: 561.256 → 560.940
coreV: 913.76 → 916.34
```

Q=2 阶段结论：

```text
Q=2 已完成。拓扑荷在无约束短跑中稳定，能量继续下降，核心体积不爆。
当前可用 Q=2 代表构型：outputs/Q2_p1q2_N96_L12_s30_qpen0_short/nfield_q1_torch.npy
当前 Q=2 记录能量：E≈560.940，Q_fft≈-1.875251
```

阶段判断：

```text
Q=2 已收口：拓扑荷稳定、能量下降、核心体积未爆。
不要期待 Q_fft 被 penalty 强行拉到 -2；同分辨率下 Q=1 也约为 -0.91，Q=2 的 -1.87 已经是合理离散读数。
下一步进入 Q=3 初值校准。
```

Phase 2 的推进规则：

```text
1. 先找 Q_fft 接近 -2 的初值；
2. 若 p=1,q=2 不接近 -2，再扫 scale=1.2,1.4,1.6,2.0,2.2；
3. 找到接近 -2 的初值后，才跑 q_penalty=30 退火；
4. Q=2 成功后再做 Q=3；
5. 不要回头继续 Q=1 循环，除非发现 Phase 2 依赖 Q=1 的具体基准能量。
```

Q=3 初值校准模板：

```bash
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 1 --q 3 --scale 3.0 --steps 0 --hopf-every 1 --out outputs/init_Q3_p1q3_N96_L12_s30
```

Q=3 初值模板：

```bash
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 1 --q 3 --scale 1.8 --steps 0 --hopf-every 1 --out outputs/init_Q3_p1q3_N96_L12_s18
```

## Q=3 GPU 正式实验流程

本地 N=64,L=12 初值扫描显示 `scale=3.0` 只有 `Q_fft≈-2.297`，继续增大 scale 会更接近 -3：

| scale | Q_fft | E | coreV |
|---:|---:|---:|---:|
| 3.0 | -2.297262 | 842.56 | 407.35 |
| 3.4 | -2.436496 | 930.49 | 600.63 |
| 3.8 | -2.539389 | 1016.21 | 837.25 |
| 4.2 | -2.617194 | 1101.16 | 1130.04 |
| 4.6 | -2.677264 | 1186.17 | 1483.43 |
| 5.0 | -2.724515 | 1271.76 | 1905.81 |

GPU 正式 Q=3 建议先用 N=96,L=12,scale=5.0 起跑；若初值仍低于 -2.75，再扫 `scale=5.4,5.8`。不要在 CPU 本地跑 N=96 长扫描。

Q=3 GPU 初值扫描：

```bash
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 1 --q 3 --scale 5.0 --steps 0 --hopf-every 1 --out outputs/init_Q3_p1q3_N96_L12_s50
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 1 --q 3 --scale 5.4 --steps 0 --hopf-every 1 --out outputs/init_Q3_p1q3_N96_L12_s54
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 1 --q 3 --scale 5.8 --steps 0 --hopf-every 1 --out outputs/init_Q3_p1q3_N96_L12_s58
```

选 `Q_fft` 最接近 -3 且 `coreV` 未贴边界的初值，进入退火。若 scale=5.0 最佳，则执行：

```bash
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 1 --q 3 --scale 5.0 --steps 2000 --q-penalty 100 --q-target -3 --q-guard 2.0 --print-every 100 --hopf-every 100 --out outputs/Q3_p1q3_N96_L12_s50_qpen100
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 1 --q 3 --scale 5.0 --init outputs/Q3_p1q3_N96_L12_s50_qpen100/nfield_q1_torch.npy --steps 2000 --q-penalty 30 --q-target -3 --q-guard 2.0 --print-every 100 --hopf-every 100 --out outputs/Q3_p1q3_N96_L12_s50_qpen30
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 1 --q 3 --scale 5.0 --init outputs/Q3_p1q3_N96_L12_s50_qpen30/nfield_q1_torch.npy --steps 2000 --q-penalty 10 --q-target -3 --q-guard 2.0 --print-every 100 --hopf-every 100 --out outputs/Q3_p1q3_N96_L12_s50_qpen10
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 1 --q 3 --scale 5.0 --init outputs/Q3_p1q3_N96_L12_s50_qpen10/nfield_q1_torch.npy --steps 1000 --q-penalty 0 --q-guard 2.0 --print-every 100 --hopf-every 100 --out outputs/Q3_p1q3_N96_L12_s50_qpen0_short
```

Q=3 收口判据：

```text
1. 无约束短跑中 Q_fft 漂移很小；
2. E 继续下降或近平台；
3. coreV 不爆炸、不贴边界；
4. 离散读数允许低于 -3，例如同网格 Q=2 为 -1.875，Q=3 若在 -2.7~-2.85 区间且稳定，可先作为阶段候选。
```

### Phase 3：matrix-free Hessian 数值判决

在 Q=1,2,3 能量序列跑出来之后，进入 matrix-free Hessian。目标不是完整显式 Hessian，而是只实现 Hessian-vector product 和 Krylov/Lanczos 最低模搜索。

判决目标：

```text
若低谱中出现接近 12 个稳定/准零几何模，12 结构获得数值复活证据；
若没有，或只出现普通平移/旋转/尺度伪模，则 12 暂时安息。
```

Hessian 前置条件：

```text
1. Q=1,2,3 都至少完成一次 q_penalty=0 short 或弱约束稳定退火；
2. 记录 E1,E2,E3 和 Q_fft；
3. 不再继续修饰 Q=1 初值，除非影响能量基准。
```

已新增并升级 matrix-free Hessian 探针：

```text
src/hopf_hessian_torch.py
```

它读取已退火的 `nfield_q1_torch.npy`，用 PyTorch autograd 做 Hessian-vector product，再用 Lanczos 三对角 Ritz 值估计最低谱。当前版本支持两种 HVP：

```text
--hvp-mode constrained          # 默认，加入单位矢量约束的局域拉格朗日乘子修正
--hvp-mode normalized-pullback  # 旧版 E[normalize(u)] pullback 探针，用于对照
```

并支持重构/保存 Ritz mode 与能量 line scan：

```text
--save-modes K
--scan-modes K
--scan-eps "-0.05,-0.02,-0.01,0,0.01,0.02,0.05"
```

本地 smoke test 已通过：

```bash
python src/hopf_hessian_torch.py --field outputs/smoke_n16/nfield_q1.npy --length 4 --iters 6 --hvp-mode constrained --scan-modes 2 --save-modes 2 --out outputs/hessian_smoke_n16_constrained
```

Q1 控制组重跑命令：

```bash
python src/hopf_hessian_torch.py --field outputs/q1_torch_N80_L10_s18_qpen0_long/nfield_q1_torch.npy --length 10 --iters 80 --seed 1234 --device cuda --hvp-mode constrained --scan-modes 4 --save-modes 4 --out outputs/hessian_Q1_N80_L10_constrained_iters80_seed1234
```

旧版 HVP 对照命令：

```bash
python src/hopf_hessian_torch.py --field outputs/q1_torch_N80_L10_s18_qpen0_long/nfield_q1_torch.npy --length 10 --iters 80 --seed 1234 --device cuda --hvp-mode normalized-pullback --out outputs/hessian_Q1_N80_L10_pullback_iters80_seed1234
```

低谱诊断当前读法：

```text
1. 当前 Hessian/Lanczos 工具测量的是静态能量曲率方向，不是物理频率；
2. 负模和近零几何模不能被解释为任何频率倍率的证据；
3. 平移、旋转、尺度类和盒子敏感模式需要在物理解释前被识别和剔除；
4. 真正的动力学频率检验需要显式 kinetic metric K、背景频率 ω0，以及跨 seed、电荷扇区、网格和盒子尺寸的稳定性检查；
5. 当前 Q12 结果只是静态高荷候选态；它不复活、不验证 12 倍率频率指纹。
```

### 后续阶段，暂不做

暂时不要进入这些任务：

```text
电子质量对照
大规模 N=128/160 精细收敛
```

这些放到 Q=1,2,3 能量序列和 matrix-free Hessian 初步判决之后。

## 当前目标

Phase 1 已收口。当前目标切换到 Phase 2：

```text
Q=2/Q=3 初值校准 → 拓扑保持退火 → E1,E2,E3 能量序列
```

旧的第一阶段目标是：

```text
Q_H=1 初值 → 能量计算 → 粗 Hopf 荷计算 → CPU 弛豫链路 → 输出诊断
```

当前版本在完成 Q=1,2,3 能量序列之前不做：

```text
动力学频率谱检验
电子/质量谱对照
```

## 运行环境

```bash
pip install numpy
```

## 快速运行

在项目根目录运行：

```bash
python src/hopf_skyrme.py --n 32 --length 6 --steps 300 --print-every 50 --hopf-every 100 --out outputs/q1_n32
```

更小的冒烟测试：

```bash
python src/hopf_skyrme.py --n 24 --length 5 --steps 100 --print-every 20 --hopf-every 50 --out outputs/q1_n24_smoke
```

## GPU 运行

租用 NVIDIA GPU 机器后，先安装匹配 CUDA 的 CuPy。例如 CUDA 12.x：

```bash
pip install cupy-cuda12x
```

CUDA 11.x 则用：

```bash
pip install cupy-cuda11x
```

GPU 冒烟测试：

```bash
python src/hopf_skyrme_gpu.py --n 64 --length 6 --steps 300 --print-every 50 --hopf-every 100 --out outputs/q1_gpu_n64
```

如果 cuFFT 缺失，脚本会默认回退到 CPU/NumPy FFT 计算 Hopf 荷。这个 fallback 在 `N=64/96` 可接受，但会比纯 GPU 慢。若只想测试能量链路，可跳过 Hopf 荷：

```bash
python src/hopf_skyrme_gpu.py --n 64 --length 6 --steps 300 --print-every 50 --no-hopf --out outputs/q1_gpu_n64_nohopf
```

更正式的第一轮 GPU 校准：

```bash
python src/hopf_skyrme_gpu.py --n 96 --length 8 --steps 1000 --print-every 100 --hopf-every 200 --out outputs/q1_gpu_n96_L8
```

如果 GPU 支持双精度且显存充足，可加：

```bash
--float64
```

但第一轮建议先用默认 float32 跑通链路。

## 输出

每次运行会生成：

```text
outputs/.../nfield_q1.npy        # CPU 脚本
outputs/.../nfield_q1_gpu.npy    # GPU 脚本
outputs/.../summary.json
outputs/.../history.json
```

重点看：

```text
E2, E4, E_total
Q_fft
core_volume
max_norm_err
```

## 当前实现状态

当前 `src/hopf_skyrme.py` 是 CPU 原型：

- 已实现 Q=1 Hopf 初值；
- 已实现 Faddeev-Skyrme 能量计算；
- 已实现 FFT/Coulomb gauge 粗 Hopf 荷计算；
- 已实现投影平滑流作为链路测试；
- 尚未实现完整 Skyrme 变分梯度。

因此当前结果只用于链路校准，不作为最终物理数值结果。

## PyTorch autograd 版本

如果当前 CuPy 平滑流导致 Hopf 荷快速掉到 0，优先测试 PyTorch/autograd 版本。它直接对离散 Faddeev-Skyrme 能量自动求梯度，比平滑流更接近真实变分下降。

安装 PyTorch GPU 版请按机器 CUDA 版本选择，常见 CUDA 12.1：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

运行：

```bash
python src/hopf_skyrme_torch.py --n 48 --length 6 --steps 1000 --lr 1e-3 --print-every 50 --hopf-every 100 --out outputs/q1_torch_n48
```

如果显存足够，再试：

```bash
python src/hopf_skyrme_torch.py --n 64 --length 6 --steps 1500 --lr 5e-4 --print-every 50 --hopf-every 100 --out outputs/q1_torch_n64
```

如果 Adam 导致 \(Q_H\) 缓慢流失，优先尝试更保守的 SGD 小步长：

```bash
python src/hopf_skyrme_torch.py --n 48 --length 6 --steps 2000 --optimizer sgd --lr 5e-5 --print-every 100 --hopf-every 100 --out outputs/q1_torch_n48_sgd5e5
```

更聪明的拓扑保护方式是加入 Hopf 荷软约束项。它不是空间锚定，而是惩罚 \(Q_H\) 偏离目标值，适合测试“拓扑扭结是否能被数值守住”：

```bash
python src/hopf_skyrme_torch.py --n 80 --length 10 --scale 1.8 --steps 2000 --lr 1e-5 --q-penalty 100 --q-target -1 --print-every 100 --hopf-every 100 --out outputs/q1_torch_N80_L10_s18_qpen100
```

如果约束太弱，试：

```bash
--q-penalty 300
```

如果约束太强导致能量不降或震荡，降到：

```bash
--q-penalty 30
```

推荐的正式做法是拓扑约束退火：先用 `q_penalty=100` 守住扭结，再从保存的 `.npy` 继续跑较低约束：

```bash
python src/hopf_skyrme_torch.py --n 80 --length 10 --init outputs/q1_torch_N80_L10_s18_qpen100/nfield_q1_torch.npy --steps 2000 --lr 1e-5 --q-penalty 30 --q-target -1 --print-every 100 --hopf-every 100 --out outputs/q1_torch_N80_L10_s18_qpen30_continue
```

再继续降到 10：

```bash
python src/hopf_skyrme_torch.py --n 80 --length 10 --init outputs/q1_torch_N80_L10_s18_qpen30_continue/nfield_q1_torch.npy --steps 2000 --lr 5e-6 --q-penalty 10 --q-target -1 --print-every 100 --hopf-every 100 --out outputs/q1_torch_N80_L10_s18_qpen10_continue
```

如果降到低约束后仍保持 \(|Q|\approx0.9\)，说明扭结不是纯靠强约束维持。

或者进一步降低 Adam 学习率：

```bash
python src/hopf_skyrme_torch.py --n 48 --length 6 --steps 2000 --lr 5e-5 --print-every 100 --hopf-every 100 --out outputs/q1_torch_n48_adam5e5
```

该版本带 `--q-guard 0.5` 默认保护：如果 \(|Q|<0.5\)，会提前停止，避免继续抹掉拓扑。脚本会优先保存最后一个满足 \(|Q|\ge q_guard\) 的构型。

### Phase 2：高 Hopf 荷能量序列

PyTorch 版本支持 `--p k --q l` 构造简单高荷轴对称初值，脚本会把名义荷数记为 `charge=p*q`。如果不显式传入 `--q-target`，脚本会自动使用 `q_target=-(p*q)`。`--charge k` 仍保留为兼容快捷写法，等价于 `--p k --q 1`。

先测试 Q=2 初值：

```bash
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 1 --q 2 --scale 1.8 --steps 0 --hopf-every 1 --out outputs/init_Q2_p1q2_N96_L12_s18
```

如果初始 `Q_fft` 接近 -2，再做第一轮退火：

```bash
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 1 --q 2 --scale 1.8 --steps 2000 --lr 1e-5 --q-penalty 30 --print-every 100 --hopf-every 100 --out outputs/Q2_p1q2_N96_L12_s18_qpen30
```

然后继续：

```bash
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 1 --q 2 --init outputs/Q2_p1q2_N96_L12_s18_qpen30/nfield_q1_torch.npy --steps 2000 --lr 5e-6 --q-penalty 10 --print-every 100 --hopf-every 100 --out outputs/Q2_p1q2_N96_L12_s18_qpen10
```

Q=3 同理：

```bash
python src/hopf_skyrme_torch.py --n 96 --length 12 --p 1 --q 3 --scale 1.8 --steps 0 --hopf-every 1 --out outputs/init_Q3_p1q3_N96_L12_s18
```

高荷初值可能需要扫 `--scale`。建议先试：

```text
1.4, 1.6, 1.8, 2.0, 2.2
```

Phase 2 的目标不是马上找到精确极小解，而是先检查 `Q=2,3` 是否能保持拓扑荷并形成单调能量序列。

## GPU 租用建议

第一轮不需要特别贵的卡。建议优先级：

```text
最低可用：RTX 3060/4060 12GB，跑 N=64/96
推荐：RTX 3090/4090 24GB，跑 N=128/160 更舒服
小型数据中心卡：A10/A5000/L40S，稳定性更好
暂不需要：A100/H100，除非后面做 Hessian 或大规模 k 扫描
```

显存粗略估计：

```text
N=64：很轻松
N=96：数 GB 级
N=128：建议 12GB+
N=160/192：建议 24GB+
```

当前 GPU 脚本仍是链路原型，重点是更快地校准初值、能量、Hopf 荷和弛豫趋势。

## CPU 时间估计

粗略估计：

| 网格 | 用途 | 普通 CPU 预计耗时 |
|---:|---|---:|
| 24^3 | 冒烟测试 | 数秒到半分钟 |
| 32^3 | 初步链路 | 半分钟到数分钟 |
| 48^3 | 粗验证 | 数分钟到十几分钟 |
| 64^3 | 原型上限 | 十几分钟到一小时级 |
| 96^3+ | 建议换 Numba/Julia/C++ | 小时级或更久 |

完整 Hessian 不建议在 Python 原型中做。

## 下一步

1. 用 `N=24/32` 检查 Q=1 初值的 `Q_fft` 是否接近 1。
2. 替换投影平滑流为完整 projected gradient 或 L-BFGS。
3. 跑 `N=48/64` 的能量和 Hopf 荷收敛。
4. 再进入 `Q=2,3` 和文献能量序列对照。
