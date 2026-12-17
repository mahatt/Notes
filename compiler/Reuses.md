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


# REUSE DISTANCE
**reuse distance** measures how much intervening work or data separates a **reuse source** (first access or producer write) and a **reuse sink** (next access or consumer read) to the same data element, tile, or buffer line. Compilers use two complementary formulations:

* **Stack / Unique Reuse Distance ($RD_{\text{stack}}$):** Number of **distinct** data elements or tiles accessed between two accesses to the same item. If $RD_{\text{stack}} \le \text{Buffer Capacity}$ (in elements or tiles), the item can stay resident in on-chip storage without capacity eviction.
* **Iteration / Access Reuse Distance ($RD_{\text{iter}}$):** Number of loop iterations, MAC steps, or tile waves between reuses, which governs pipeline initiation intervals, FIFO depth, and double-buffering schedules.

Below is how reuse distance is calculated for each reuse case in an accelerator compiler.

---

## 1. Temporal Reuse (Same Compute Unit Over Time)

For a single PE or core executing nested loops, reuse distance depends on which loop index stays fixed while inner loops advance.

### Calculation

Suppose an element or tile $x$ is invariant across an inner loop of trip count $T_{\text{inner}}$:

* **Iteration reuse distance:**

$$RD_{\text{iter}} = T_{\text{inner}}$$


* **Working-set / unique-element reuse distance** across inner loops accessing distinct sets $S_m$:

$$RD_{\text{stack}} = \left\vert{}\bigcup_{m} S_m \setminus \{x\}\right\vert{}$$



### Example: Tiled GEMM (`C[i, j] += A[i, k] * B[k, j]`)

Suppose the compiler tiles into outer tile sizes $(T_i, T_j, T_k)$ and inner micro-tiles $(t_i, t_j, t_k)$:

* For a micro-tile `A_sub` ($t_i \times t_k$) held across the inner `tj` loop (with $N_j = T_j / t_j$ micro-steps):
* **Iteration distance:** $RD_{\text{iter}} \approx N_j$ micro-steps.
* **Unique working-set distance** (if `B_sub` tiles of size $t_k \times t_j$ stream through a shared buffer): $RD_{\text{stack}} \approx N_j \cdot t_k \cdot t_j$ elements (or $N_j$ tiles).


* The compiler chooses $(t_i, t_j, t_k)$ so the active working set fits inside local SRAM/registers ($RD_{\text{stack}} \le C_{\text{local}}$).

---

## 2. Spatial Reuse (Across Multiple PEs Simultaneously)

In a spatial array or 2D PE grid, **spatial reuse** happens across parallel lanes during the same execution wave rather than across sequential time steps.

### Calculation

* **Temporal reuse distance along the spatial dimension:**

$$RD_{\text{spatial}} = 0 \quad (\text{consumed concurrently across } P_{\text{shared}} \text{ lanes in the same wave})$$


* **Effective capacity footprint** across $P_{\text{shared}}$ concurrent consumers:

$$\text{Footprint}_{\text{wave}} = \text{Size}(\text{shared tile}) + \sum_{p=1}^{P_{\text{shared}}} \text{Size}(\text{private tile}_p)$$



### Example: Weight Broadcast Across a Row of $P$ PEs

If a weight tile $W_{\text{tile}}$ is broadcast to $P$ PEs while each PE $p \in \{0, \dots, P-1\}$ reads its own activation tile $A_{\text{tile}, p}$ in the same cycle/wave:

* The weight tile's temporal reuse distance across those $P$ PEs is **$0$ steps** (simultaneous reuse).
* The compiler only needs to retain $W_{\text{tile}}$ in the broadcast/FIFO buffer for the duration of that wave, while total PE scratchpad pressure depends on $\text{Size}(W_{\text{tile}}) + P \cdot \text{Size}(A_{\text{tile}})$.

---

## 3. Convolutional & Sliding-Window Reuse

In 2D/3D convolutions with input $(N, C_i, H, W)$, weights $(C_o, C_i, K_h, K_w)$, and stride $s$, reuse distance differs across **Ifmap**, **Weight**, and **Psum**.

### A. Input Feature Map (Ifmap) Reuse Distance

* **Within a single output channel** (sliding across width $W_o$ with stride $s$ and kernel width $K_w$):
An input column is reused across $\lceil K_w / s \rceil$ horizontal steps. The **unique element reuse distance** between overlapping window reads is roughly the number of distinct pixels touched in the intervening horizontal/line steps:

$$RD_{\text{Ifmap, unique}} \approx (s \cdot C_i) \quad \text{(adjacent window)} \quad \text{to} \quad (W \cdot C_i \cdot \Delta h) \quad \text{(next row)}$$


* **Across output channels $C_o$** (when `oc` is the innermost loop over a fixed spatial patch):

$$RD_{\text{Ifmap, iter}} = C_o, \qquad RD_{\text{Ifmap, unique}} \approx C_o \cdot (C_i K_h K_w) \text{ (weight elements touched)}$$



### B. Weight / Filter Reuse Distance

When a filter $W[o_c, :, :, :]$ is reused across all spatial output positions $(o_h, o_w)$ of size $H_o \times W_o$:

* **Iteration distance** (with `oh` outer and `ow` inner):

$$RD_{\text{Weight, iter}} = W_o \quad \text{(next row)} \quad \text{or} \quad H_o \cdot W_o \quad \text{(next full feature map)}$$


* **Unique activation reuse distance** over $W_o$ steps:

$$RD_{\text{Weight, unique}} \approx W_o \cdot s \cdot C_i \cdot K_h \text{ elements}$$



### C. Partial-Sum (Psum) Reuse Distance

When accumulating partial sums for a single output element across input channels $C_i$ and filter taps $K_h \times K_w$:

* If `ci` is the innermost reduction loop and other MACs run before returning to the same output accumulator:

$$RD_{\text{Psum, iter}} \approx 1 \text{ (direct MAC-to-accumulator feedback)} \quad \text{or} \quad T_{\text{tile}} \text{ (across tiled reduction steps)}$$


* Keeping $RD_{\text{Psum, unique}}$ within the accumulator SRAM size avoids spilling partial sums back to global SRAM or DRAM.

---

## 4. Inter-Layer / Producer–Consumer Fusion Reuse

When producer operator $P$ feeds consumer operator $C$ via fusion, reuse distance is measured in **elements or tiles produced between writing and reading an intermediate tensor**.

### Calculation

* **Without fusion (materialized tensor of size $M_{\text{inter}}$):**

$$RD_{\text{inter, unfused}} \approx M_{\text{inter}} \quad (\text{often exceeds on-chip SRAM, forcing DRAM write/read})$$


* **With tile/element fusion (tile size $B_{\text{tile}}$):**

$$RD_{\text{inter, fused}} \approx B_{\text{tile}} \quad (\text{or } 1 \text{ element for streamed scalar/vector pipelines})$$



### Example: `Conv2D -> BiasAdd -> ReLU`

* **Unfused:** If Conv2D computes an entire $(C_o, H_o, W_o)$ tensor before BiasAdd/ReLU runs, an intermediate element sits dormant across $C_o \cdot H_o \cdot W_o$ elements—typically spilling to DRAM.
* **Fused:** If BiasAdd and ReLU consume each output tile (or element) right after accumulation, $RD_{\text{inter}} \approx \text{Size}(\text{output tile})$, keeping the intermediate data inside on-chip buffers/accumulators.

---

## 5. Reduction / Accumulation Reuse

For a reduction along dimension $K$ (split into $N_k = \lceil K / T_k \rceil$ tiles), each partial reduction tile updates the same running accumulator state.

### Calculation

* **Reuse distance between updates to the same accumulator tile:**

$$RD_{\text{red, iter}} = \text{number of other independent tiles/MAC steps between updates to that accumulator}$$


* **Total accumulator residency requirement:**

$$\text{Acc\_Footprint} = \text{Size}(\text{active accumulator tiles})$$



### Example: Tiled K-Reduction in GEMM

If a core updates an $t_i \times t_j$ accumulator tile once per $k$-tile step, the reuse distance in terms of $k$-steps is **$1$ step** (consecutive $k_0$ iterations), while the total working set of active accumulators across outer $(i_0, j_0)$ tiles is $N_{i,\text{active}} \cdot N_{j,\text{active}} \cdot (t_i \cdot t_j)$. The compiler sizes $(t_i, t_j)$ so this accumulator bank does not overflow or stall write-back.

---

## 6. Batch & Shared-Parameter Reuse

When batch size $N > 1$ (or multiple heads/requests share weights or KV/parameter blocks), reuse distance depends on loop order between the **batch loop** and **parameter/channel loops**.

### Calculation

Suppose weights $W$ are reused across batch dimension $N$:

* **If `batch` is the inner loop** (for each weight tile, loop over $n = 0 \dots N-1$):

$$RD_{\text{weight, iter}} = 1 \text{ batch item}, \qquad RD_{\text{weight, unique}} \approx N \cdot \text{Size}(\text{activation slice})$$


* **If `batch` is an outer loop** (for each sample $n$, sweep all weight tiles of total size $M_W$):

$$RD_{\text{weight, iter}} \approx \text{total inner steps across } W, \qquad RD_{\text{weight, unique}} \approx M_W$$



### Example: Batched Linear Layer (`Y = X @ W + b`, where `X` is $(N, D_{\text{in}})$ and `W` is $(D_{\text{in}}, D_{\text{out}})$)

* At **$N = 1$**, each weight element is read once and has no subsequent reuse within that inference call.
* At **$N = 32$** with `n` scheduled inside a weight-tile loop, each weight element is reused **$32$ times** with a short reuse distance bounded by the $32$ input activations in the current tile.

---

## Summary Comparison

| Reuse Case | Typical $RD_{\text{iter}}$ Formula | Typical $RD_{\text{stack}}$ / Footprint Formula | What the Compiler Optimizes |
| --- | --- | --- | --- |
| **Temporal reuse** | Inner loop trip count(s) | Distinct elements/tiles accessed in window | Tile sizes so $RD_{\text{stack}} \le \text{SRAM}$ |
| **Spatial reuse** | $0$ (concurrent across PEs) | $\text{Shared} + P_{\text{shared}} \cdot \text{Private}$ | Broadcast/multicast routing & wave sizing |
| **Ifmap reuse** | $C_o$ (across channels) or $s$ (across width) | $\sim s \cdot C_i$ to $W \cdot C_i \cdot \Delta h$ | Line buffers & overlapping tile halos |
| **Weight reuse** | $W_o$ or $H_o W_o$ (across spatial map) | $\sim W_o \cdot s \cdot C_i \cdot K_h$ | Weight residency & loop ordering |
| **Psum reuse** | $1$ to $T_{\text{tile}}$ reduction steps | Active accumulator tile size | Accumulator bank sizing & stationary order |
| **Inter-layer fusion** | Tile/pipeline latency | $\sim \text{Size}(\text{fused tile})$ vs. full tensor | Loop fusion & producer–consumer buffering |
| **Reduction reuse** | Intervening tile/MAC steps | Active accumulator working set | Accumulator promotion & in-place updates |
| **Batch / shared param** | $1$ (batch-inner) vs. full sweep (batch-outer) | $N \cdot \text{Act}$ vs. full weight size $M_W$ | Loop interchange between batch and weights |
