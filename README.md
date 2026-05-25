# MMA K 精度实验

这些脚本不是 NVIDIA Tensor Core RTL 模拟器，只模拟一个简化问题：当一次 GEMM 的 K 方向 reduce 被拆成多个 MMA-like K block 时，每个 block 的结果会先 round 成 fp32，再累加到 C。block 越多，中间结果暴露给 fp32 累加路径的次数越多。

## 实验模型

输入数据：

- `A`、`B` 使用 `np.random.uniform(-1, 1)` 生成。
- 输入矩阵保存为 `float16`。
- baseline 路径把输入转成 `float64`，对整个 K 方向做一次宽精度 reduce，最后 cast 成 `float32`。
- test 路径把输入转成 `float64`，每个 K block 内独立 reduce，block 结果 cast 成 `float32`，再累加到 `float32` 的 C 矩阵。

这里用 `float64` 只是为了在 NumPy 里近似“块内更宽的累加器”，不表示真实硬件内部就是 `float64`。

## 文件说明

| 路径 | 作用 |
|---|---|
| `scripts/k_precision_experiment.py` | 固定 `mma_k=16`，扫描不同总 `K`。 |
| `scripts/bk_precision_experiment.py` | 固定总 `K=3072`，扫描不同 `bK=16,32,64,96`。 |
| `src/mma_k_precision/core.py` | 共享的输入生成、baseline、block-K 累加和统计函数。 |
| `pyproject.toml` | Python 项目元数据。 |

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

依赖只有 NumPy。

## 运行

扫描不同总 `K`：

```bash
python scripts/k_precision_experiment.py
```

固定 `K=3072`，扫描不同 `bK`：

```bash
python scripts/bk_precision_experiment.py
```

自定义容差：

```bash
python scripts/k_precision_experiment.py --atols 1e-5,1e-6
python scripts/bk_precision_experiment.py --atols 1e-5,1e-6
```

自定义随机种子：

```bash
python scripts/k_precision_experiment.py --seed 1
python scripts/bk_precision_experiment.py --seed 1
```

## 当前结果

默认 `seed=0`、`rtol=0`。

### 固定 `mma_k=16`，扫描总 K

| K | C 暴露次数 `K / 16` | 1e-5 total mismatch | 1e-5 total rate | 1e-6 total mismatch | 1e-6 total rate | p99 abs diff | mean abs diff |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 2 | 0 | 0.00% | 0 | 0.00% | 2.3842e-07 | 3.7527e-08 |
| 64 | 4 | 0 | 0.00% | 0 | 0.00% | 4.7684e-07 | 8.0141e-08 |
| 128 | 8 | 0 | 0.00% | 341 | 0.03% | 9.5367e-07 | 1.5561e-07 |
| 256 | 16 | 0 | 0.00% | 15,720 | 1.50% | 1.4305e-06 | 2.9776e-07 |
| 512 | 32 | 0 | 0.00% | 120,010 | 11.45% | 2.8610e-06 | 5.7375e-07 |
| 1024 | 64 | 220 | 0.02% | 362,723 | 34.59% | 5.7220e-06 | 1.1216e-06 |
| 2048 | 128 | 11,660 | 1.11% | 630,837 | 60.16% | 1.1444e-05 | 2.2008e-06 |
| 4192 | 262 | 103,711 | 9.89% | 821,781 | 78.37% | 2.2888e-05 | 4.4558e-06 |

### 固定 `K=3072`，扫描 bK

| bK | C 暴露次数 `3072 / bK` | 1e-5 mismatch | 1e-5 rate | 1e-6 mismatch | 1e-6 rate | p99 abs diff | mean abs diff |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 192 | 47,078 | 4.49% | 751,637 | 71.68% | 1.5259e-05 | 3.2782e-06 |
| 32 | 96 | 16,179 | 1.54% | 652,341 | 62.21% | 1.1444e-05 | 2.3474e-06 |
| 64 | 48 | 3,997 | 0.38% | 538,864 | 51.39% | 7.6294e-06 | 1.6917e-06 |
| 96 | 32 | 1,472 | 0.14% | 468,300 | 44.66% | 7.6294e-06 | 1.4045e-06 |

## 默认配置

- 矩阵大小：`M=N=1024`
- 输入分布：`np.random.uniform(-1, 1)`
- 输入 dtype：`float16`
- 输出 dtype：`float32`
- `k_precision_experiment.py`：`K_VALUES = 32,64,128,256,512,1024,2048,4192`
- `bk_precision_experiment.py`：`K=3072`，`BK_VALUES = 16,32,64,96`

实验默认使用 `1024 x 1024` 矩阵，完整运行会比较耗时。
