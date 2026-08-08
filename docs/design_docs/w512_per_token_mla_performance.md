# W512 per-token E2M1 MLA 最终性能报告

## 1. 目的与结论

本分支实现 Blackwell CuTe DSL MLA decode 的 W512 per-token scale 路径：
latent K/V 使用 packed E2M1，每个 token 的全部 512 个 latent feature 共用一个
E4M3 scale；K-RoPE 独立保留 E4M3。实现不生成反量化 KV 临时张量，也不在
global memory 或 shared memory 中保存一份完整 FP8 KV。

- 分支：`codex/w512-per-token-mla`
- 基线：FlashInfer 原生 CuTe DSL FP8 MLA decode
- GPU：NVIDIA B300 SXM6 AC
- 有效 warm-L2 测试点中，`B <= 32` 的最差比例为 `1.163x`
- cold-L2 长序列有效测试点中，最差比例为 `1.173x`
- `B=64, S=8192` 为约 `1.17x–1.18x`

与优化前在 `S=8192` 的结果相比：

| Batch | 优化前 W512 / FP8 | 最终 W512 / FP8 |
|---:|---:|---:|
| 8 | 1.248x | 1.024x |
| 16 | 1.282x | 1.009x |
| 32 | 1.281x | 1.109x |

## 2. 数据格式与数学路径

每个 KV token 的 cache payload 为：

| 部分 | 格式 | 字节数 |
|---|---|---:|
| latent K/V | packed raw E2M1 | 256 B |
| K-RoPE | E4M3 | 64 B |
| latent scale | E4M3，W512 per-token | 1 B |
| 合计 | mixed | 321 B |

原生 FP8 cache 为 `512 + 64 = 576 B/token`。忽略每个 tensor 一个 FP32 global
scale 的固定开销，W512 payload 是 FP8 的 `55.73%`，节省 `44.27%`。

对 token `t`：

```text
K_latent[t, d] = raw_E2M1_K[t, d] * s[t]
V[t, d]        = raw_E2M1_V[t, d] * s[t]
K_rope[t, d]   = independent_E4M3_rope[t, d]
```

因此 kernel 执行：

```text
score[t] = dot(Q_latent, raw_K[t]) * s[t]
         + dot(Q_rope, K_rope[t])

P[t] = softmax(score)[t]

O = sum_t (P[t] * s[t]) * raw_V[t]
```

QK latent 和 PV 均使用原生 `E4M3 x E2M1` mixed MMA；RoPE 使用原生
`E4M3 x E4M3` MMA。scale 只参与寄存器中的 score 合并和 `P` 生成，不发生
完整 KV 软件反量化。

## 3. 最终实现

### 3.1 Scale loader

K loader warp 对每个 128-token tile 合并加载 E4M3 token scale，将其转换为
FP32 并在 loader 中乘 tensor-global scale `g`，随后写入双缓冲 shared memory。
QK 和 PV 使用同一个完整 reconstruction scale。compute 路径和输出 epilogue
不再单独乘 `g`。

### 3.2 QK 与 PV

- compute warp 用向量 LDS 读取自己负责的连续 scale slice；warp 内相同地址由
  shared-memory broadcast 服务。
- latent score 和独立 RoPE score 分别写入 TMEM，compute warp 使用 packed
  FP32 FMA 完成 `latent_score * scale + rope_score`。
- softmax 后使用 packed FP32 multiply 生成 `P * scale`，一次生成的 P operand
  被两个 256-column PV output slice 复用。
- compute/correction register budget 为 `240/208`，当前 profile 无 local spill。

### 3.3 关键流水优化

早期 W512 循环先执行上一 tile 的 PV，再发下一 tile 的 QK，compute warp 因此
频繁等待 score。最终版本让 QK 始终领先 PV 一个 tile：

```text
QK0 | QK1 | PV0 | QK2 | PV1 | QK3 | PV2 | ... | PV_last
```

这与原生 FP8 kernel 的主流水一致。`B=32, S=8192` 的 NCU long-scoreboard
stall 从约 `64%` 降到 `47.8%`，是本轮最主要的性能收益。

## 4. 正确性与精度边界

### 4.1 Kernel 实现等价性

benchmark 使用可精确表示的非均匀 token scale，将同一份 E2M1 latent 物化为
FP8 后调用原生 FP8 kernel。代表性多 tile 测试结果：

| B | S | cosine | max abs |
|---:|---:|---:|---:|
| 8 | 8192 | 1.00000012 | 0.000000 |
| 32 | 8192 | 1.00000012 | 0.000000 |

该检查验证 scale 索引、page table、QK、RoPE、softmax 和 PV 的实现路径，没有
把 W512 量化误差混入 kernel bug 判断。

### 4.2 W512 格式误差

另一个测试从相同未量化随机输入分别生成 W512 cache 和直接 E4M3 FP8 cache，
比较最终 attention output。`B={1,8}, S=4096`，每个 B 使用三个 seed：

| B | seed | cosine | relative L2 | norm ratio |
|---:|---:|---:|---:|---:|
| 1 | 41 | 0.993150 | 0.117242 | 1.002797 |
| 1 | 42 | 0.993437 | 0.114618 | 1.000825 |
| 1 | 43 | 0.993856 | 0.111844 | 1.009912 |
| 8 | 41 | 0.992700 | 0.121293 | 1.005519 |
| 8 | 42 | 0.992947 | 0.119377 | 1.006871 |
| 8 | 43 | 0.992741 | 0.121212 | 1.007803 |

这是合成输入上的 kernel-output 检查，不等价于真实模型 perplexity 或 token
agreement。W512 比 W16 NVFP4 粗得多，是否可用于生产仍需真实层输入和端到端
模型评估。

## 5. 测试环境与方法

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA B300 SXM6 AC |
| Driver | 590.44.01 |
| GPU memory | 275040 MiB |
| CUDA | 13.0 |
| PyTorch | 2.11.0+cu130 |
| CUTLASS DSL | 4.5.2 |
| Heads | 128 |
| Query length | 1 |
| Latent / RoPE dim | 512 / 64 |
| Page size | 64 |
| Output dtype | BF16 |

计时使用 `bench_gpu_time` 的 CUDA Graph backend：

- `dry_run_iters=5`
- `repeat_iters=30`
- 每个 graph 包含 10 次 kernel 调用
- 报告 30 个 graph replay 的 per-kernel 中位数
- warm-L2 使用相同输入 buffer
- cold-L2 使用 rotating input buffers
- baseline 与 candidate 使用相同计时方法

完整 warm-L2 sweep：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. \
python benchmarks/bench_cute_dsl_mla_nvfp4_kv.py \
  --batch-sizes 1 2 4 8 16 32 \
  --seq-lens 64 128 256 512 1024 2048 4096 8192 16384 32768 \
  --page-size 64 --warm-l2 --skip-correctness
```

格式精度检查：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. \
python benchmarks/check_cute_dsl_mla_w512_accuracy.py \
  --batch-sizes 1 8 --seq-len 4096 --seeds 41 42 43
```

## 6. Warm-L2 完整结果

### 6.1 原生 FP8 绝对耗时（us）

| B / S | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.574 | 9.768 | 9.571 | 9.763 | 10.186 | 10.802 | 12.645 | 13.667 | 15.202 | 17.763 |
| 2 | 9.981 | 9.981 | 9.773 | 9.779 | 10.390 | 11.208 | 13.462 | 14.691 | 15.920 | 18.589 |
| 4 | 10.186 | 10.186 | 9.981 | 10.390 | 11.005 | 12.029 | 13.258 | 14.691 | 17.566 | 23.902 |
| 8 | 10.390 | 10.390 | 10.571 | 11.005 | 12.029 | 13.259 | 14.693 | 17.558 | 23.507 | 39.888 |
| 16 | 11.618 | 11.613 | 11.619 | 12.234 | 13.462 | 14.896 | 17.763 | 25.118 | 41.110 | 66.298 |
| 32 | 13.462 | 13.462 | 13.866 | 15.101 | 16.534 | 19.402 | 27.173 | 43.366 | 68.346 | 1070.891* |

### 6.2 W512 绝对耗时（us）

| B / S | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.776 | 9.974 | 9.776 | 9.776 | 10.186 | 11.210 | 12.643 | 13.858 | 15.306 | 18.374 |
| 2 | 10.186 | 10.186 | 9.787 | 9.981 | 10.394 | 11.414 | 13.478 | 14.691 | 16.125 | 19.627 |
| 4 | 10.390 | 10.194 | 10.186 | 10.390 | 11.006 | 12.445 | 13.667 | 15.306 | 18.179 | 24.718 |
| 8 | 10.595 | 10.595 | 10.595 | 11.210 | 12.029 | 13.253 | 14.701 | 17.971 | 24.307 | 42.749 |
| 16 | 11.619 | 11.619 | 11.824 | 12.435 | 13.480 | 15.101 | 18.378 | 25.342 | 45.821 | 77.077 |
| 32 | 13.667 | 13.667 | 13.872 | 15.101 | 16.736 | 20.016 | 26.570 | 48.074 | 78.797 | 1091.835* |

### 6.3 W512 / FP8

数值越小越好，`1.0x` 表示与原生 FP8 持平。

| B / S | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.021x | 1.021x | 1.021x | 1.001x | 1.000x | 1.038x | 1.000x | 1.014x | 1.007x | 1.034x |
| 2 | 1.021x | 1.021x | 1.001x | 1.021x | 1.000x | 1.018x | 1.001x | 1.000x | 1.013x | 1.056x |
| 4 | 1.020x | 1.001x | 1.021x | 1.000x | 1.000x | 1.035x | 1.031x | 1.042x | 1.035x | 1.034x |
| 8 | 1.020x | 1.020x | 1.002x | 1.019x | 1.000x | 1.000x | 1.001x | 1.024x | 1.034x | 1.072x |
| 16 | 1.000x | 1.001x | 1.018x | 1.016x | 1.001x | 1.014x | 1.035x | 1.009x | 1.115x | 1.163x |
| 32 | 1.015x | 1.015x | 1.000x | 1.000x | 1.012x | 1.032x | 0.978x | 1.109x | 1.153x | 1.020x* |

`B=32, S=32768` 中两条 kernel 都从正常的几十/百微秒异常跳到约 `1.07 ms`，
属于当前 scheduler/benchmark 的病态点；该比例不用于判断 W512 steady-state
性能。

## 7. Cold-L2 长序列结果

| B | S | FP8（us） | W512（us） | W512 / FP8 |
|---:|---:|---:|---:|---:|
| 1 | 8192 | 13.651 | 13.862 | 1.015x |
| 1 | 16384 | 15.494 | 15.501 | 1.000x |
| 1 | 32768 | 18.365 | 20.712 | 1.128x |
| 8 | 8192 | 19.168 | 20.808 | 1.086x |
| 8 | 16384 | 26.758 | 28.406 | 1.062x |
| 8 | 32768 | 40.472 | 43.758 | 1.081x |
| 16 | 8192 | 27.590 | 29.629 | 1.074x |
| 16 | 16384 | 41.486 | 46.827 | 1.129x |
| 16 | 32768 | 66.285 | 77.763 | 1.173x |
| 32 | 8192 | 43.350 | 48.675 | 1.123x |
| 32 | 16384 | 68.330 | 79.602 | 1.165x |
| 32 | 32768 | 1073.544* | 1095.866* | 1.021x* |
| 64 | 4096 | 36.603 | 42.339 | 1.157x |
| 64 | 8192 | 62.194 | 73.070 | 1.175x |

## 8. Profile 与剩余性能差距

`B=64, S=8192` 的代表性 NCU 数据：

| 指标 | FP8 | W512 | W512 / FP8 |
|---|---:|---:|---:|
| NCU kernel time | 99.10 us | 114.27 us | 1.153x |
| executed instructions | 15.919 M | 20.843 M | 1.309x |
| ALU instructions | 3.707 M | 5.656 M | 1.526x |
| FMA instructions | 5.899 M | 8.171 M | 1.385x |
| LSU instructions | 0.322 M | 0.966 M | 2.998x |
| shared-load instructions | 0.037 M | 0.561 M | 15.25x |
| long-scoreboard stall | 48.54% | 51.28% | — |

W512 已经通过 packed FP32 指令和流水重排隐藏了大部分额外工作，但数学语义仍
要求：

1. latent 与独立 RoPE score 分别写入/读取 TMEM，再做逐 token 合并；
2. softmax 后逐 token 计算 `P * scale`；
3. compute warp 从 shared memory 读取 scale。

这些工作解释了大 shape 下剩余约 `10%–18%` 的稳定差距。进一步增加 score、
scale 或 K/V pipeline stage 没有收益；让 scale ring 独立超前还会破坏 tile-phase
配对并导致数值错误。FP16 shared scale、额外 split、loader store 向量化和把
latent 预乘移动到 RoPE 等待窗口也均未产生可复现收益，最终版本未保留这些实验。

## 9. 结论与限制

1. W512 在只保存一份 321 B/token KV payload 的前提下，已把原来大 shape 的
   `1.25x–1.28x` 降到有效测试点的 `1.00x–1.17x`。
2. 小 batch/短序列绝大多数在原生 FP8 的 `1.00x–1.04x`；性能目标基本达到。
3. 剩余差距不是 KV 软件反量化，而是 W512 scale 数学本身带来的 score/P
   逐元素工作和 TMEM 协调。
4. 本 benchmark 不包含上游 Q/K/V 量化成本。
5. W512 是精度与性能折中格式，不应把 kernel 实现等价性测试解释为模型精度
   已通过；生产采用前仍需真实权重、真实激活及端到端评估。
