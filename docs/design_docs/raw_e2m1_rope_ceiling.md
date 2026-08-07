# Raw E2M1 MLA RoPE-correct 性能上限实验

## 1. 实验目的

本实验隔离评估 Blackwell CuTe DSL MLA decode 的 raw E2M1 mixed-MMA
硬件路径上限。它回答的问题是：如果完全不处理 NVFP4 block scale 或逐 token
scale，只让 latent K/V 以 raw E2M1 参与 MMA，性能能否接近原生 FP8 MLA。

该分支是性能上限原型，不是可直接用于模型的量化格式。它不验证无 scale FP4
相对原始 KV 的量化精度。

- 分支：`codex/raw-e2m1-rope-ceiling`
- 基础提交：`f366a04d`（per-token raw E2M1 MLA）
- 原始 raw ceiling 提交：`d75f41b`

## 2. 实现

### 2.1 数据格式和执行路径

每个 KV token 的有效 cache payload 为：

| 部分 | 格式 | 字节数 | 用途 |
|---|---|---:|---|
| latent K/V | packed raw E2M1 | 256 B | QK latent 和 PV mixed MMA |
| K-RoPE | E4M3 | 64 B | 64-d FP8 QK RoPE MMA |
| 合计 | mixed | 320 B | 单份持久化 KV payload |

原生 FP8 cache 为 `512 + 64 = 576 B/token`，因此有效 payload 为原生 FP8 的
`55.56%`，节省 `44.44%`。

当前原型沿用 per-token-scale 分支的 wrapper ABI，额外接收一个 1 B/token 的
E4M3 placeholder 和一个 FP32 scalar placeholder。二者不会被 kernel 加载，亦不
参与任何乘法；因此当前测试张量实际分配为 321 B/token，但有效格式本身只需
320 B/token。后续若把该格式产品化，应移除这两个兼容参数。

kernel 数据流为：

```text
Q latent E4M3 × K latent raw E2M1  -> QK latent
Q RoPE   E4M3 × K RoPE   E4M3      -> QK RoPE
                                      softmax -> P E4M3
P        E4M3 × V         raw E2M1 -> output
```

latent K/V 通过 TMA unpack 后直接由 `E4M3 × E2M1` mixed MMA 消费。kernel
没有 scale load、scale broadcast、反量化、逐元素 scale 乘法或反量化后的
shared-memory store。

### 2.2 RoPE 修复

早期 raw ceiling 原型 `d75f41b` 省略了 K-RoPE load，因此只能用于测量、输出
没有数值意义。原因是 Blackwell 2-CTA K-major raw-F4 operand 要求相应 K extent
满足 128-element 约束，而 MLA RoPE 维度只有 64。

本版本不强行让 RoPE 使用 raw FP4，而是：

1. latent K/V 保持 packed E2M1；
2. K-RoPE 单独存为 E4M3；
3. 恢复 K-RoPE TMA load；
4. 为 RoPE 构造独立的 `E4M3 × E4M3` tiled MMA；
5. latent QK 和 PV 继续使用 `E4M3 × E2M1` mixed MMA。

这使 64-d RoPE 路径合法且数值完整，同时不引入软件反量化。

### 2.3 关键实现位置

| 文件 | 作用 |
|---|---|
| `flashinfer/cute_dsl/attention/collective_builder.py` | 为 latent 和 RoPE 构造不同 dtype/layout/TMA/MMA 描述符 |
| `flashinfer/cute_dsl/attention/roles/mla_loader_fp8.py` | 恢复 E4M3 K-RoPE TMA load |
| `flashinfer/cute_dsl/attention/roles/mla_mma_fp8.py` | RoPE 使用独立 FP8 MMA fragment |
| `flashinfer/cute_dsl/attention/roles/mla_compute.py` | 编译期关闭所有 token-scale load 和乘法 |
| `flashinfer/cute_dsl/attention/wrappers/batch_mla.py` | 切分 256 B packed latent 与 64 B E4M3 RoPE |
| `benchmarks/bench_cute_dsl_mla_nvfp4_kv.py` | raw ceiling 与原生 FP8 的 cold-L2 benchmark |

## 3. 正确性边界

正确性比较使用同一组 raw 数值：candidate 直接读取 E2M1 latent 和 E4M3 RoPE；
baseline 将同一组 raw 值物化为 E4M3，再调用原生 FP8 MLA。这个比较只验证
RoPE、QK、softmax、PV 和 page-table 路径没有遗漏或布局错误。

两个代表性 smoke case 均得到：

| B | S | candidate vs materialized FP8 max abs |
|---:|---:|---:|
| 1 | 128 | 0.000000 |
| 32 | 4096 | 0.000000 |

这不表示无 scale E2M1 能准确表达模型原始 KV。benchmark 构造阶段会先把随机
数据归一化到 E2M1 动态范围，但归一化系数不会写入有效 cache，也不会被 kernel
应用。ABI placeholder 在测试中故意设置为非单位值，以检查 kernel 不依赖它。

## 4. 测试环境和方法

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

计时使用 `bench_gpu_time` 的 CUDA Graph backend，而不是 CUPTI：

- `dry_run_iters=5`
- `repeat_iters=30`
- 每个 graph 包含 10 次 kernel 调用
- 报告 30 个 graph replay 的 per-kernel 中位数
- `cold_l2_cache=True`，通过 rotating input buffers 让 graph 内调用访问不同地址
- FP8 baseline 与 raw candidate 使用同一计时方法

完整 sweep 的等价复现命令：

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=/sgl-workspace/flashinfer-raw-control:$PYTHONPATH \
python benchmarks/bench_cute_dsl_mla_nvfp4_kv.py \
  --batch-sizes 1 2 4 8 16 32 \
  --seq-lens 64 128 256 512 1024 2048 4096 8192 16384 32768 \
  --page-size 64 \
  --skip-correctness
```

正确性 smoke command：

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=/sgl-workspace/flashinfer-raw-control:$PYTHONPATH \
python benchmarks/bench_cute_dsl_mla_nvfp4_kv.py \
  --batch-sizes 1 --seq-lens 128 --page-size 64
```

## 5. 性能结果

### 5.1 原生 FP8 绝对耗时（us）

| B \ S | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10.162 | 10.027 | 10.163 | 9.965 | 10.371 | 11.194 | 13.027 | 14.256 | 16.618 | 19.184 |
| 2 | 10.365 | 10.165 | 9.962 | 10.163 | 10.576 | 11.194 | 13.643 | 16.106 | 17.944 | 21.413 |
| 4 | 10.576 | 10.574 | 10.379 | 10.573 | 11.198 | 12.630 | 14.874 | 16.907 | 20.186 | 28.184 |
| 8 | 10.784 | 10.787 | 10.989 | 11.594 | 12.630 | 14.883 | 16.517 | 19.987 | 27.562 | 41.299 |
| 16 | 11.805 | 11.805 | 12.195 | 13.438 | 15.472 | 17.130 | 20.598 | 28.589 | 42.309 | 69.250 |
| 32 | 14.867 | 15.075 | 15.701 | 16.931 | 18.979 | 22.558 | 30.634 | 44.352 | 70.794 | 126.853 |

### 5.2 Raw E2M1 ceiling 绝对耗时（us）

| B \ S | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.965 | 9.965 | 9.966 | 9.958 | 10.374 | 11.397 | 12.822 | 13.858 | 15.490 | 18.922 |
| 2 | 10.165 | 10.166 | 9.958 | 10.166 | 10.765 | 11.600 | 13.026 | 14.467 | 17.328 | 20.378 |
| 4 | 10.370 | 10.371 | 10.163 | 10.371 | 11.192 | 12.618 | 13.814 | 16.309 | 19.403 | 25.118 |
| 8 | 10.576 | 10.579 | 10.781 | 10.995 | 12.221 | 13.461 | 16.091 | 18.984 | 24.915 | 39.443 |
| 16 | 11.805 | 11.802 | 12.011 | 12.827 | 14.672 | 16.518 | 19.578 | 25.717 | 37.610 | 70.133 |
| 32 | 14.678 | 14.434 | 15.493 | 16.723 | 18.354 | 21.434 | 27.563 | 39.454 | 74.629 | 145.261 |

### 5.3 Raw E2M1 / FP8 比例

数值越小越好，`1.0x` 表示与原生 FP8 持平。

| B \ S | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.981x | 0.994x | 0.981x | 0.999x | 1.000x | 1.018x | 0.984x | 0.972x | 0.932x | 0.986x |
| 2 | 0.981x | 1.000x | 1.000x | 1.000x | 1.018x | 1.036x | 0.955x | 0.898x | 0.966x | 0.952x |
| 4 | 0.980x | 0.981x | 0.979x | 0.981x | 0.999x | 0.999x | 0.929x | 0.965x | 0.961x | 0.891x |
| 8 | 0.981x | 0.981x | 0.981x | 0.948x | 0.968x | 0.904x | 0.974x | 0.950x | 0.904x | 0.955x |
| 16 | 1.000x | 1.000x | 0.985x | 0.955x | 0.948x | 0.964x | 0.950x | 0.900x | 0.889x | 1.013x |
| 32 | 0.987x | 0.957x | 0.987x | 0.988x | 0.967x | 0.950x | 0.900x | 0.890x | 1.054x | 1.145x |

## 6. 结论

1. 去掉所有 scale 工作后，raw mixed-MMA 路径不存在此前全反量化或逐 token
   scale 版本的结构性性能税。绝大多数 shape 为原生 FP8 的 `0.89x–1.04x`。
2. 中等和部分大 shape 已兑现更小 KV payload 的收益，例如 `B=16, S=16384`
   为 `0.889x`，`B=32, S=8192` 为 `0.890x`。
3. `B=32` 的极长序列不是无条件更快：`S=16384/32768` 分别为
   `1.054x/1.145x`。raw mixed MMA、split/occupancy 和流水线本身仍有 shape 相关
   上限，但差距远小于带软件 scale/反量化时的 2x 以上。
4. 结果说明主要问题不是 TMA unpack 或 mixed MMA，而是如何以可接受成本恢复
   实际量化所需的 scale。该分支可作为后续 scale 方案的性能上界和回归基线。

## 7. 不应误用的结论

- `max_abs=0` 仅表示 candidate 与“同一 raw 值物化为 FP8”的执行一致。
- 本实验不证明 raw E2M1 无 scale 的模型精度可接受。
- 本实验不包含上游 Q/K/V 量化或归一化成本。
- placeholder scale 没有被读取；不能据此推断任何真实 scale 布局的开销为零。
