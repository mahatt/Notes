# Data Reuse in Compilers: 
In a hardware accelerator compiler (such as MLIR-based pipelines, TVM, Timeloop, Halide, or tile-based dataflow compilers), **data reuse** occurs when a loaded data element, tensor tile, or intermediate result is consumed multiple times before being evicted, overwritten, or written back to slower memory.
Because moving data from off-chip DRAM or shared buffers costs far more energy, latency, and bandwidth than arithmetic or local register/SRAM accesses, the compiler reshapes iteration spaces and schedules—using **loop tiling**, **loop interchange**, **loop hoisting**, **spatial unrolling/mapping**, **halo/line buffering**, **accumulator promotion**, and **operator fusion**—to maximize reuse at fast on-chip storage levels.

---

## Memory Hierarchy and Reuse Flow

```mermaid
flowchart LR
    DRAM["Off-Chip DRAM<br/>(High Latency, High Energy)"]
    GLB["Global / Unified On-Chip Buffer<br/>(Shared SRAM)"]
    WFIFO["Weight FIFO / Local Scratchpad"]
    PE["Compute Array / PEs / MACs"]
    ACC["Accumulators / Vector Unit"]

    DRAM -->|"Tile / Burst Load"| GLB
    GLB -->|"Weight Stream"| WFIFO
    GLB -->|"Input / Tile Stream"| PE
    WFIFO -->|"Stationary / Broadcast Weights"| PE
    PE -->|"Partial Sums / Products"| ACC
    ACC -->|"Fused Activation / Output Tile"| GLB
    ACC -->|"Final Tensor Store (After Reduction/Fusion)"| DRAM

```

In this hierarchy:

* **Off-chip DRAM** holds full tensors and has the highest energy cost per access.
* **Global / Unified SRAM buffers** stage tiles so repeated accesses hit on-chip memory rather than DRAM.
* **Local scratchpads, FIFOs, and accumulator banks** sit closest to compute units to sustain high multiply-accumulate (MAC) throughput.

---

## 1. Temporal Reuse (Same Compute Unit Over Time)

**Temporal reuse** happens when a single processing element (PE), core, or compute unit reads a data element or tile into local storage (register file, scratchpad, or local SRAM) and reuses it across consecutive time steps (sequential loop iterations or tile waves).

### Compiler Mechanisms

* **Loop tiling (blocking):** Partitions large iteration spaces into tiles sized to fit within local SRAM or register capacity without capacity misses.
* **Loop interchange (reordering):** Moves reuse loops inward or outward to align data lifetime with buffer residency.
* **Loop hoisting:** Moves tile loads that are invariant across inner loops outside those loops so they execute once per outer tile.

### Example: Tiled GEMM Temporal Reuse

For `C[i, j] += A[i, k] * B[k, j]`, tiling `i`, `j`, and `k` allows `a_tile` and `b_tile` to be loaded once per tile step and reused across inner loops while `acc_tile` stays resident across `k` tiles.

```python
import numpy as np


def tiled_gemm_temporal_reuse(
    A: np.ndarray,
    B: np.ndarray,
    ti: int = 16,
    tj: int = 16,
    tk: int = 16,
) -> np.ndarray:
    """Illustrates temporal reuse via loop tiling on C = A @ B.

    - a_tile (ti x tk) is reused across tj tile steps.
    - b_tile (tk x tj) is reused across ti tile steps.
    - acc_tile (ti x tj) remains resident across tk reduction tiles.
    """
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    C = np.zeros((M, N), dtype=np.float32)

    for i0 in range(0, M, ti):
        for j0 in range(0, N, tj):
            acc_tile = np.zeros(
                (min(ti, M - i0), min(tj, N - j0)),
                dtype=np.float32,
            )

            for k0 in range(0, K, tk):
                # Loaded once for this (i0, j0, k0) tile step
                a_tile = A[i0 : i0 + ti, k0 : k0 + tk]
                b_tile = B[k0 : k0 + tk, j0 : j0 + tj]

                # Reuses elements of a_tile and b_tile across inner products
                acc_tile += a_tile @ b_tile

            C[i0 : i0 + ti, j0 : j0 + tj] = acc_tile

    return C

```

---

## 2. Spatial Reuse (Across Multiple PEs Simultaneously)

**Spatial reuse** happens when multiple PEs or compute lanes in a spatial array, 2D mesh, or systolic array consume the same data element or tile concurrently during the same execution cycle or wave.

### Compiler Mechanisms

* **Spatial loop mapping / unrolling:** Binds parallel loop dimensions to spatial hardware axes (rows, columns, or PE lanes).
* **Broadcast / multicast / systolic lowering:** Lowers shared reads to hardware broadcast buses, multicast trees, or neighbor-to-neighbor systolic forwarding instead of separate memory reads per PE.

### Spatial Broadcast Diagram

```mermaid
flowchart TB
    W["Shared Weight Tile W[k0, j0]<br/>(Broadcast / Multicast)"]
    PE0["PE 0<br/>Input Tile A_row0"]
    PE1["PE 1<br/>Input Tile A_row1"]
    PE2["PE 2<br/>Input Tile A_row2"]

    W --> PE0
    W --> PE1
    W --> PE2

```

### Example: Weight Broadcast Across Spatial Lanes

```python
import numpy as np


def spatial_weight_reuse_row(
    row_activations: list[np.ndarray],
    shared_weight_tile: np.ndarray,
) -> list[np.ndarray]:
    """Simulates spatial reuse where one weight tile is shared across multiple PEs

    computing in parallel on distinct input activation tiles.
    """
    pe_outputs: list[np.ndarray] = []
    for act_tile in row_activations:
        pe_outputs.append(act_tile @ shared_weight_tile)
    return pe_outputs

```

---

## 3. Convolutional & Sliding-Window Reuse

In 2D/3D convolutions and sliding-window operators, overlapping receptive fields create three classic reuse dimensions:

1. **Input Feature Map (Ifmap) Reuse:** Each input element can participate in multiple sliding filter positions (up to `Kh * Kw` at unit stride) and across multiple output channels (`Co`). Compilers use overlapping tile halos or line buffers so overlapping pixels are not re-read from slower memory.
2. **Weight / Filter Reuse:** Each filter weight is applied across multiple spatial output coordinates (`Ho * Wo`) and across batch items (`N`). Compilers keep filter tiles stationary or resident while streaming activations/outputs.
3. **Output / Partial-Sum (Psum) Reuse:** Each output element accumulates contributions across all input channels (`Ci`) and filter taps (`Kh * Kw`). Compilers keep partial sums in fast local accumulators until the full reduction finishes.

### Sliding-Window and Reduction Flow

```mermaid
flowchart LR
    IFMAP["Input Feature Map<br/>(Overlapping Windows / Line Buffer)"]
    FILTER["Filter Weights<br/>(Reused Across Ho x Wo & Batch N)"]
    MAC["MAC / PE Array"]
    PSUM["Partial Sums (Psum)<br/>(Accumulated Across Ci & Kh x Kw)"]

    IFMAP --> MAC
    FILTER --> MAC
    MAC --> PSUM
    PSUM -->|"Accumulate until complete"| PSUM

```

### Example: 2D Convolution Sliding-Window Reuse

```python
import numpy as np


def conv2d_reuse_reference(
    x: np.ndarray,
    w: np.ndarray,
    stride: int = 1,
) -> np.ndarray:
    """Reference 2D convolution for NCHW input x (N, Ci, H, W) and weights w (Co, Ci, Kh, Kw).

    - Input patches are reused across output channels Co.
    - Filter weights are reused across spatial positions (oh, ow) and batch N.
    - Partial sums accumulate across Ci, Kh, and Kw before writing out[n, oc, oh, ow].
    """
    N, Ci, H, W = x.shape
    Co, Ci_w, Kh, Kw = w.shape
    assert Ci == Ci_w

    Ho = (H - Kh) // stride + 1
    Wo = (W - Kw) // stride + 1
    out = np.zeros((N, Co, Ho, Wo), dtype=np.float32)

    for n in range(N):
        for oh in range(Ho):
            h_start = oh * stride
            for ow in range(Wo):
                w_start = ow * stride
                patch = x[n, :, h_start : h_start + Kh, w_start : w_start + Kw]
                for oc in range(Co):
                    out[n, oc, oh, ow] = np.sum(patch * w[oc])

    return out

```

---

## 4. Inter-Layer / Producer–Consumer Fusion Reuse

**Inter-layer reuse** (achieved via **operator fusion** or **layer fusion**) keeps intermediate tensors on-chip between dependent operations instead of writing full intermediate tensors out to off-chip DRAM and reading them back.

### Compiler Mechanisms

* **Operator / subgraph fusion:** Merges producer and consumer loops or stages (for example, `Conv2D -> BiasAdd -> ReLU` or fused attention/MLP blocks).
* **Tile pipelining:** Streams produced tiles or elements directly into downstream vector/activation units or SRAM buffers.

### Fused Execution Pipeline

```mermaid
flowchart LR
    IN["Input Tile"] --> CONV["Conv2D Tile"]
    CONV -->|"On-Chip Buffer / Stream<br/>(No DRAM Round-Trip)"| BIAS["BiasAdd"]
    BIAS -->|"On-Chip Stream"| ACT["ReLU / Activation"]
    ACT --> OUT["Final Output Tile<br/>(Written to DRAM)"]

```

### Example: Fused Conv2D + Bias + ReLU

```python
import numpy as np


def fused_conv_bias_relu(
    x_patch: np.ndarray,
    weight_oc: np.ndarray,
    bias_oc: float,
) -> float:
    """Computes a single fused output element without materializing

    an intermediate tensor back to off-chip memory.
    """
    psum = float(np.sum(x_patch * weight_oc)) + bias_oc
    return max(0.0, psum)

```

---

## 5. Reduction / Accumulation Reuse

Many accelerator workloads contain reduction loops (such as summing across the `K` reduction dimension in matrix multiplication or reducing across channels/axes) where a running total is updated repeatedly.

### Compiler Mechanisms

* **Accumulator promotion:** Maps the reduction variable or output tile to an accumulator register or dedicated accumulator SRAM bank.
* **In-place accumulation across tiles:** Updates the running sum across reduction tiles and writes the finalized result once at the end.

### Example: Reduction Accumulation Across Tiles

```python
import numpy as np


def reduction_sum_with_accumulator(chunks: list[np.ndarray]) -> np.ndarray:
    """Accumulates partial reduction tiles in-place before writing the final result."""
    acc = np.zeros_like(chunks[0], dtype=np.float32)
    for chunk in chunks:
        acc += chunk
    return acc

```

---

## 6. Batch & Shared-Parameter Reuse

When multiple batch items (`N > 1`), attention heads, or shared parameter/lookup blocks are evaluated together, identical weights or shared context tiles can be reused across samples.

### Compiler Mechanisms

* **Batch tiling / unrolling:** Processes multiple samples concurrently or within a tile wave so each loaded weight or shared parameter block is amortized across `N` items.
* **Arithmetic intensity boost:** Converts low-reuse operations (such as single-batch `GEMV` where `N = 1`) into higher-reuse batched `GEMM` (`N > 1`).

### Example: Amortizing Weight Reads Across Batch Size `N`

```python
import numpy as np


def batched_linear_reuse(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Computes Y = X @ W + b for batch X of shape (N, In) and weights W of shape (In, Out).

    Each weight in W is reused across all N items in the batch.
    """
    return X @ W + b

```

---

## Summary Matrix

| Reuse Case | Primary Compiler Pass | Target Hardware Structure | Typical Workload Example |
| --- | --- | --- | --- |
| **Temporal reuse** | Loop tiling, loop interchange, hoisting | Local SRAM, scratchpad, register file | Reusing `A` or `B` tiles across outer/wave loops |
| **Spatial reuse** | Spatial loop mapping, broadcast/systolic lowering | PE array, broadcast/multicast NoC | Sharing weights or streaming activations across cores |
| **Ifmap / Weight / Psum reuse** | Conv tiling, line/halo buffers, stationary schedules | Scratchpads, shift/line buffers, MACs | Sliding window `Kh x Kw` across `Ci` and `Co` |
| **Inter-layer fusion reuse** | Operator/layer fusion, tile pipelining | On-chip SRAM, accumulators, vector units | `Conv -> Bias -> Activation` without DRAM write-back |
| **Reduction reuse** | Reduction hoisting, accumulator promotion | Accumulator registers / SRAM banks | Accumulating `k` partial products in GEMM |
| **Batch / parameter reuse** | Batch tiling, loop unrolling | Shared buffers, weight caches | Amortizing weights across batch `N` in FC/GEMM |


