# MiniMind → PLE TinyLM 迁移方案 A 进度报告

> 生成日期：2026-08-03（重写）
> 目标架构：ESP32-S3（双核 240 MHz, 8 MB PSRAM, 16 MB Flash）
> 方案 A：MiniMind2-Small 预训练权重 → PLE 架构张量映射初始化 → 中文语料继续训练 → 导出烧录
> 运行环境：Windows + PowerShell，Python 解释器为 `conda env:stm32`（**不是 uv**）

---

## 一、方案总览与技术栈

| 组件 | MiniMind2-Small（源） | PLE TinyLM（目标, 中文） | 备注 |
|------|------|------|------|
| 架构 | 标准 Transformer（Llama2 型） | PLE（Per-Layer Embedding）TinyLM | 目标固件的原生架构 |
| d_model | 512 | 512 | ✓ 直接匹配 |
| n_layers | 8（取前 6） | 6 | 取前 6 层（8 层装不下 14 MB） |
| n_heads（Q） | 8 | 8 | ✓ 直接匹配 |
| n_heads（KV） | 2（GQA） | 8（MHA） | ⚠️ 需要展开（每 KV 头重复 4 次） |
| head_dim | 64 | 64 | ✓ 直接匹配 |
| FFN（SwiGLU） | 1408（gate+up, down=512） | 1408（gate+up, down=512） | ✓ 直接匹配 |
| PLE 模块 | 无 | ple_dim=32 | ❌ 随机初始化（ple_norm=0 使其初始为 no-op） |
| rope_theta | 1,000,000 | 训练时须设 1e6 | ⚠️ 默认 1e4，迁移训练必须显式传 `--rope-theta 1000000` |
| 词表 | 6400（MiniMind 原生） | 8192（中文 BPE，含红楼梦+网文语料） | ❌ tok_emb / head 重新初始化后训练 |
| Flash 分区上限 | — | 14.00 MB（硬上限） | 估算 12.51 MB ✓ |

关键不匹配点共 3 处：**GQA→MHA 的 KV 维度**、**RoPE 基础频率**、**词表尺寸**，以下各节分别解决。

---

## 二、权重迁移（transfer_minimind.py）

文件：`src/transfer_minimind.py`

### 2.1 核心思想

逐张张量形状比对 → 形状匹配直接复制 → 形状不匹配（GQA KV）按语义等价变换后写入 PLE 初始化 checkpoint。词表层因 V 不同（6400 vs 8192）保留 PLE 随机初始化，留给后续中文语料训练学习。

### 2.2 GQA → MHA KV 展开

MiniMind 每 4 个 Q 头共享 1 组 KV（GQA group=4）。PLE 为标准 MHA，每组 KV 沿输出维重复 4 次：

```python
def expand_gqa_kv(w, kv_heads, n_heads, head_dim):
    # (kv_heads*head_dim, hidden) -> (n_heads*head_dim, hidden)
    # 重复顺序 [h0,h0,h0,h0, h1,h1,h1,h1, ...] 与 torch.repeat_kv 一致
    n_rep = n_heads // kv_heads
    w = w.view(kv_heads, head_dim, hidden).repeat(n_rep, 1, 1)
    return w.reshape(n_heads * head_dim, hidden).contiguous()
```

每层 qkv 拼接：`[q_proj (512×512), expand(k_proj), expand(v_proj)]` → `qkv.weight (1536×512)`，与 PLE 的 fused qkv 布局完全对齐。

### 2.3 完整张量映射表

| PLE 目标张量 | MiniMind 源张量 | 处理 | 形状 (row×col) |
|---|---|---|---|
| `blocks.{l}.attn.qkv.weight` | `layers.{l}.self_attn.q/k/v_proj.weight` | q 直接取 / kv 展开后 concat | 1536×512 |
| `blocks.{l}.attn.proj.weight` | `layers.{l}.self_attn.o_proj.weight` | 直接复制 | 512×512 |
| `blocks.{l}.ffn.gate.weight` | `layers.{l}.mlp.gate_proj.weight` | 直接复制 | 1408×512 |
| `blocks.{l}.ffn.up.weight` | `layers.{l}.mlp.up_proj.weight` | 直接复制 | 1408×512 |
| `blocks.{l}.ffn.down.weight` | `layers.{l}.mlp.down_proj.weight` | 直接复制 | 512×1408 |
| `blocks.{l}.attn_norm.weight` | `layers.{l}.input_layernorm.weight` | 直接复制 | 512 |
| `blocks.{l}.ffn_norm.weight` | `layers.{l}.post_attention_layernorm.weight` | 直接复制 | 512 |
| `out_norm.weight` | `model.norm.weight` | 直接复制 | 512 |
| `blocks.{l}.ple_gate / ple_proj / ple_norm` | — | 保持随机初始化 | — |
| `tok_emb.weight / head.weight` | — | 按 V=8192 重新初始化（词表不同） | 8192×512 |
| `ple_model_proj / ple_proj_norm / ple_table` | — | 保持随机初始化 | — |

迁移后 checkpoint：`runs/zh/ple-minimind-init-s0.pt`（已生成，96.69 MB，2026-08-02 22:42）。PLE 专属层中 `ple_norm.weight` 被初始化为 0，使 PLE 分支在 step 0 是精确 no-op —— 模型从"纯 MiniMind 身体"出发，PLE 分支随训练逐步学到东西。

### 2.4 尺寸预算

| 模块 | 参数量 | int4 估算 (MB) |
|---|---|---|
| 核心（6 层 Transformer） | 19,572,256 | ~9.8 |
| tok_emb / head（V=8192, 权重共享） | 4,194,304 | ~2.1 |
| PLE 表 / proj / gate（6 层） | 1,572,864 | ~0.8 |
| Norms（fp32, 不量化） | ~ | ~0.1 |
| **合计** | **25,339,424** | **~12.51** |

< 14.00 MB 硬上限 ✓，预留约 1.5 MB 余量。

---

## 三、语料准备与训练

### 3.1 语料现状（已就绪，无需重跑 prepare_zh.py）

`data/zh/` 下当前已具备完整训练素材，**重新训练前不需要再跑 prepare_zh.py**：

| 文件 | 大小 | 说明 |
|---|---|---|
| `bpe_zh8192.json` | 0.59 MB | BPE 词表（8192）✓ |
| `train_zh8192.bin` | 691.18 MB | 训练 tokens（uint16 memmap）✓ |
| `val_zh8192.bin` | 6.98 MB | 验证 tokens ✓ |
| `honglou.txt` | 2.50 MB | 红楼梦全文（干净古典中文） |
| `lindaiyu.txt` | 0.16 MB | 林黛玉同人对话 |
| `local_corpus_zh.txt` | 1373.58 MB | 本地抓取语料（来自 aaaa.json 前 1 GB） |
| `corpus_zh.txt` | 1375.33 MB | 合并后语料（红楼梦 + 同人 + 网文） |

语料构成（训练数据占比）：

| 来源 | 大小 | 占比 | 说明 |
|---|---|---|---|
| `honglou.txt`（红楼梦全文） | 2.50 MB | 0.18 % | 干净古典中文 |
| `LinDaiyu.jsonl` → `lindaiyu.txt` | 2.23 MB | 0.16 % | 林黛玉同人对话 |
| `aaaa.json` 17 GB 网络抓取（取前 1 GB） | ~1373 MB | **99.66 %** | 综合网文 / 论坛 / 小说 |
| **合计** | **~1375 MB** | 100 % | |

> ⚠️ **已知数据质量问题**：干净红楼梦语料仅占 0.3%，被网文淹没。BPE 词表在 1 GB 网文语料上训练，分词对古典中文（"道：""冷笑道"）不够友好。这导致模型输出偏向现代网文风格。**本次重训练接受此现状**；如需改善，见 §3.5 优化建议。

### 3.2 train_zh.py 关键参数：`--rope-theta`

MiniMind rope_theta=1e6，而 PLE 默认 1e4（差 100 倍）。如果不修正，迁移后注意力模式完全错位。`src/train_zh.py` 已支持该参数：

```
--rope-theta FLOAT    RoPE 基础频率（default: 10000.0，MiniMind 迁移应设 1000000.0）
```

构造 `Config(rope_theta=args.rope_theta)`，并写入 checkpoint `cfg` 字段，导出时自动透传。

### 3.3 ★ 完整训练命令（本次重训练用此命令）

> **环境**：Windows PowerShell + `conda env:stm32`（uv 未安装）
> **起点**：`runs/zh/ple-minimind-init-s0.pt`（MiniMind 迁移初始化，已存在）
> **产出**：`runs/zh/ple-minimind-s0.pt`（命名规则 `{arm}-{tag}-s{seed}` = `ple-minimind-s0`）

单行写法（推荐，避免续行符问题）：

```powershell
conda run -n stm32 python src/train_zh.py --arm ple --vocab 8192 --tag minimind --d-model 512 --n-layers 6 --n-heads 8 --ple-dim 32 --fixed-ffn 1408 --rope-theta 1000000 --seq-len 128 --batch-size 16 --steps 5000 --resume ple-minimind-init-s0
```

多行写法（PowerShell 续行符是反引号 `` ` ``，**不是 bash 的 `\`**）：

```powershell
conda run -n stm32 python src/train_zh.py `
    --arm ple --vocab 8192 --tag minimind `
    --d-model 512 --n-layers 6 --n-heads 8 --ple-dim 32 --fixed-ffn 1408 `
    --rope-theta 1000000 --seq-len 128 --batch-size 16 --steps 5000 `
    --resume ple-minimind-init-s0
```

参数说明：

| 参数 | 值 | 含义 |
|---|---|---|
| `--arm ple` | ple | 使用 PLE 架构（目标固件原生架构） |
| `--vocab 8192` | 8192 | 与 `bpe_zh8192.json` / `train_zh8192.bin` 匹配 |
| `--tag minimind` | minimind | checkpoint 命名为 `ple-minimind-s0` |
| `--d-model 512` | 512 | 与 MiniMind 匹配（默认 128，必须显式设） |
| `--n-layers 6` | 6 | 取 MiniMind 前 6 层（默认 6） |
| `--n-heads 8` | 8 | 与 MiniMind 匹配（默认 4，必须显式设） |
| `--ple-dim 32` | 32 | PLE 嵌入维度（默认 64，显式设 32 以省空间） |
| `--fixed-ffn 1408` | 1408 | 与 MiniMind FFN 匹配（默认 None→自动算，必须显式设） |
| `--rope-theta 1000000` | 1e6 | **关键**：匹配 MiniMind RoPE（默认 1e4，不设则注意力错位） |
| `--seq-len 128` | 128 | 上下文长度 |
| `--batch-size 16` | 16 | 批大小 |
| `--steps 5000` | 5000 | 训练步数（~10M tokens） |
| `--resume ple-minimind-init-s0` | init ckpt | 从 MiniMind 迁移初始化出发 |

> ⚠️ **注意**：`--corpus-dir` / `--corpus-max-mb` 是 `prepare_zh.py` 的参数，**不能传给 train_zh.py**（train_zh.py 的 argparse 没有这两个参数，会报 `unrecognized arguments`）。train_zh.py 自动从 `data/zh/train_zh{V}.bin` 读取数据。

### 3.4 上次训练曲线（参考）

上次训练（2026-08-02，5000 步）的 val loss 曲线，供本次重训练对比参考：

| step | tok (M) | train loss | val loss | ppl | 耗时 (min) |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.0 | 9.2929 | 9.2935 | 10867 | — |
| 500 | 1.0 | 6.5277 | 6.4576 | 637 | 0.75 |
| 1000 | 2.1 | 6.0243 | 5.8721 | 355 | 1.5 |
| 2000 | 4.1 | 5.3991 | 5.3659 | 214 | 2.9 |
| 3000 | 6.1 | 4.9807 | 5.1269 | 168 | 4.3 |
| 4000 | 8.2 | 4.8592 | 4.9740 | 145 | 5.8 |
| **4999** | **10.2** | **4.9764** | **4.9070** | **135.23** | **7.2** |

最终 checkpoint：`runs/zh/ple-minimind-s0.pt`（96.69 MB）。训练耗时约 7 分钟（GPU）。

### 3.5 数据质量优化建议（本次不执行，备查）

若后续想改善红楼梦风格纯度：

1. 重新准备语料，降低网文占比：
   ```powershell
   conda run -n stm32 python data/zh/prepare_zh.py --vocab 8192 --corpus-dir E:\train\aaaa --corpus-max-mb 100
   ```
   （仅取 100 MB 网文 → 干净语料占比从 0.3% 升至 ~4.5%）
2. 手动将 `honglou.txt` 重复 20~50 次放入 `data/zh/`（过采样），使古典中文占比 ≥ 10%
3. 在 `prepare_zh.py` 的 `_heavy_clean` 阶段新增成人内容关键词过滤

---

## 四、模型导出（export_zh.py）

训练完成后，导出为 ESP32 可加载的 `model.bin`：

```powershell
conda run -n stm32 python src/export_zh.py ple-minimind-s0
```

上次导出结果（参考）：

```
loaded runs/zh/ple-minimind-s0.pt  (vocab=8192 D=512 L=6 PLE=32)
wrote firmware/model/zh/model.bin  (13.11 / 14.00 MB)  65 tensors
golden prompt text:  '黛玉道：'
golden prompt ids:   [4831, 768, 362, 172, 121, 249, 1, 0]
golden: last-pos top5 ids = [263='我', 318='小', 768='玉', 864='第', 3263='第一']
```

- `model.bin` = **13.11 MB**（14 MB 硬上限内，余量 890 KB）✓
- 量化方案：int4 group-wise（group=128）+ fp16 per-group scale + fp32 norms，与 C loader `firmware/common/llm.h` 完全兼容
- Golden logit 范围 `[-11.95, 4.12]`，分布正常
- "玉"在 next-token top-3，说明模型学到了红楼梦的语用关联

产出文件：
- `firmware/model/zh/model.bin` — 固件直接 mmap 加载
- `firmware/model/zh/golden.npz` / `golden.txt` — PC↔ESP32 logit 一致性参考

> ⚠️ **当前 model.bin 状态**：因之前验证其他方案，`firmware/model/zh/model.bin` 已被覆盖为非方案 A 的版本（11.88 MB，2026-08-03 06:53）。**本次重训练后必须重新运行 export_zh.py 覆盖它**。

---

## 五、固件 d=512 兼容性修复（已完成）

> 原固件为 D=96/128 的英文模型设计，直接加载 D=512 会静默错误或崩溃。
> 文件：`firmware/esp32_llm_zh/esp32_llm_zh.ino`

### 5.1 head_actq 缓冲区溢出

```c
// 旧代码 (D<=128 时够用)
static int8_t head_actq[128];      // ← 写满 512 字节直接越界
// 修复：
static int8_t head_actq[1024];     // 支持到 D=1024，带余量
```

`head_actq` 在 `quantize_act()` 中写入，随后双核同时只读，扩容不会引入竞争问题。

### 5.2 int8 head 多组 scale 支持

D=128, group=128 → n_groups=1；D=512, group=128 → **n_groups=4**。旧代码只读第 1 组 scale，后 384 列权重的量化校正丢失 → 输出偏差极大。

修复：

```c
// 旧：float *head_scale8;     // [rows] — 每 row 一个 scale
// 新：float *head_scale8;     // [rows * n_groups] — 每 row × 每组一个 scale
static int head_ng, head_group; // 新增全局

static void head_rows_range(float *y, int r0, int r1) {
  for (int r = r0; r < r1; r++) {
    const int8_t *wr = head_w8 + (size_t)r * head_cols;
    const float *sc = head_scale8 + (size_t)r * head_ng; // 每 row 的 n_groups 个
    float acc = 0.f;
    for (int gi = 0; gi < head_ng; gi++) {                 // 全部组累加
      int begin = gi * head_group;
      int end   = (begin + head_group > head_cols) ? head_cols : begin + head_group;
      acc += (float)dot_i8(head_actq + begin, wr + begin, end - begin) * sc[gi];
    }
    y[r] = acc * head_acts;
  }
}
```

`stage_head_int8()` 同步修改：`head_ng = t->n_groups = ceil(cols/group)`，从 `t->scales` 按 row×n_groups 加载 fp16→float。

### 5.3 PSRAM 容量修复（8 MB 极限）

D=512 + S=128 时 PSRAM 分配预算：

| 项目 | 大小 |
|---|---|
| int8 head（V×D = 8192×512） | 4.19 MB |
| head_scale8（V×4×4） | 0.13 MB |
| kcache（6×128×512×4） | 1.57 MB |
| vcache（6×128×512×4） | 1.57 MB |
| 其他 scratch（x,h,qkv,att,g1,g2,ple...） | 0.21 MB |
| **合计** | **7.47 MB** |
| 可用 PSRAM（8 MB - 系统/WiFi 1 MB） | ~7 MB |

预算超出，`heap_caps_malloc(MALLOC_CAP_SPIRAM)` 失败 → `ps()` 进入 `while(1) delay(1000)` 挂死（输出只到 I2C init）。

修复：

```c
// PSRAM 预算上限：D=512 → 限制 seq_len ≤ 96
#define MAX_SEQ_LEN 96   // KV cache 合计 6×96×512×4×2 = 2.25 MB

// setup() 中 llm_load() 之后：
if (c->seq_len > MAX_SEQ_LEN) {
  Serial.printf("seq_len capped: %d -> %d (PSRAM budget for D=%d)\n",
                c->seq_len, MAX_SEQ_LEN, c->dim);
  c->seq_len = MAX_SEQ_LEN;  // RoPE 位置 0..95 都在 S=128 训练范围内，安全
}
```

同时增加 3 处诊断 `heap_caps_get_free_size()` 日志。修复后总 PSRAM 需求：**~6.4 MB**，剩余 ~600 KB 给 WiFi/系统，稳定。

---

## 六、编译与烧录

### 6.1 编译配置（arduino-cli FQBN）

```
FQBN: esp32:esp32:esp32s3:
  UploadSpeed = 921600
  USBMode     = hwcdc           ← Serial = 原生 USB CDC（非 UART0/CH340）
  CDCOnBoot   = cdc
  CPUFreq     = 240
  FlashMode   = qio
  FlashSize   = 16M
  PartitionScheme = custom      ← 见 partitions.csv
  PSRAM       = opi             ← ESP32-S3 8MB PSRAM (Octal SPI)
  DebugLevel  = info
```

完整 FQBN 字符串（复制即用）：

```
esp32:esp32:esp32s3:UploadSpeed=921600,USBMode=hwcdc,CDCOnBoot=cdc,CPUFreq=240,FlashMode=qio,FlashSize=16M,PartitionScheme=custom,PSRAM=opi,DebugLevel=info
```

编译产物（build_zh/）：
- `esp32_llm_zh.ino.bin` = 1.12 MB（program storage 6% / 16 MB）
- 全局变量 57 KB / 320 KB（17%）

### 6.2 分区表（partitions.csv）

```
# Name      Type SubType  Offset    Size       Flags
nvs         data nvs      0x9000    0x5000
factory     app  factory  0x10000   0x180000   ← 1.5 MB 固件（含 WiFi+Display）
model       data 0x40     0x190000  0xE60000   ← 14.375 MB 模型分区
coredump    data coredump 0xFF0000  0x10000
```

- **模型分区实际地址：0x190000**（`esp32_llm_zh.ino` 注释中旧的 `0x110000` 是错误残留，以 `partitions.csv` 为准）
- 固件使用 `esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "model")` 按名查找，不硬编码地址

### 6.3 串口连接注意事项（硬件约束）

ESP32-S3 开发板有 **两路独立 USB 串口**：

| 端口 | 物理通道 | 可见内容 | 波特率 |
|---|---|---|---|
| COM3（CH340 USB-UART 桥） | UART0（GPIO43/44） | ROM 启动信息、I2C init、下载模式提示 | 115200 |
| 另一个 Type-C 接口（Native USB） | USBMode=hwcdc → TinyUSB CDC | **所有 Serial.print() 应用层输出** | 115200 |

调试模型加载和生成输出时必须插 **Native USB CDC 的 Type-C 口**（与烧录固件/模型用的 COM3/CH340 口不是同一个）。烧录完成后按板上 RST 启动。

---

## 七、★ 完整再训练流程（本次操作清单）

> 按顺序执行。命令均在 `d:\DEV\repo\esp32-ai` 目录下、PowerShell 中运行。

### 步骤 1：训练（~7 分钟）

```powershell
conda run -n stm32 python src/train_zh.py --arm ple --vocab 8192 --tag minimind --d-model 512 --n-layers 6 --n-heads 8 --ple-dim 32 --fixed-ffn 1408 --rope-theta 1000000 --seq-len 128 --batch-size 16 --steps 5000 --resume ple-minimind-init-s0
```

产出：`runs/zh/ple-minimind-s0.pt`

### 步骤 2：导出 model.bin（~30 秒）

```powershell
conda run -n stm32 python src/export_zh.py ple-minimind-s0
```

产出：`firmware/model/zh/model.bin`（~13.11 MB，头 V=8192 D=512 L=6）+ `golden.npz` / `golden.txt`

### ★ 步骤 2.5：重新生成固件端词表资产（~10 秒，**之前若用过 --minimind 必须执行！**）

> ❗ **这是之前漏掉的关键一步，也是导致"模型还是B方案残留"的根因：**
> 之前如果执行过 `gen_assets.py --minimind`，`firmware/esp32_llm_zh/zh/vocab.h` 的 `VOCAB_N` 仍是 **6400**（方案 B MiniMind 原生词表），
> 而新的 model.bin 头里 `V=8192` → setup() 会 WARNING `flash model vocab V=8192 != vocab.h VOCAB_N=6400`，
> 且 decode/encode 全部错位 → 输出乱码。**必须重新用 --zh 生成覆盖**。

```powershell
conda run -n stm32 python src/gen_assets.py --zh --vocab 8192
```

执行后验证：
```
firmware/esp32_llm_zh/zh/vocab.h:  #define VOCAB_N 8192   ← 必须是 8192，不是 6400
firmware/esp32_llm_zh/zh/vocab_encode.h:   (encoder 表内容更新为 V=8192)
```

同时脚本会输出 PROMPT_IDS（"黛玉道："在 V=8192 BPE 词表下的编码），确认与 `.ino` 文件中 `static const int PROMPT_IDS[]` 一致，均为 `{4831, 768, 362, 172, 121, 249}`。

### 步骤 3：重新编译固件（~3 分钟）

> 必须重编 2 个理由：
> 1. `vocab.h` / `vocab_encode.h` 刚被步骤 2.5 覆盖（V=6400 → 8192），旧的 build_zh 编译结果仍引用 V=6400 常量
> 2. `build_zh/*.bin` 可能还是旧代码（head_actq[128] 溢出 + PSRAM 挂死修复未编入）

```powershell
arduino-cli compile --fqbn esp32:esp32:esp32s3:UploadSpeed=921600,USBMode=hwcdc,CDCOnBoot=cdc,CPUFreq=240,FlashMode=qio,FlashSize=16M,PartitionScheme=custom,PSRAM=opi,DebugLevel=info --build-path build_zh firmware/esp32_llm_zh
```

### 步骤 4：烧录固件（~30 秒）

```powershell
arduino-cli upload -p COM3 --fqbn esp32:esp32:esp32s3:UploadSpeed=921600,USBMode=hwcdc,CDCOnBoot=cdc,CPUFreq=240,FlashMode=qio,FlashSize=16M,PartitionScheme=custom,PSRAM=opi,DebugLevel=info --build-path build_zh firmware/esp32_llm_zh
```

### 步骤 5：烧录模型（~2.5 分钟）

```powershell
esptool --chip esp32s3 --port COM3 --baud 921600 write_flash 0x190000 firmware/model/zh/model.bin
```

> 模型分区地址是 **0x190000**（不是 0x110000）。

### 步骤 6：验证

1. 切换 Type-C 线到 **Native USB CDC 口**（非 COM3/CH340 口）
2. 打开串口监视器，波特率 115200
3. 按板上 RST
4. 应看到：
   - `model: V=8192 D=512 L=6 ...`（VOCAB_N 检查 PASS，无 WARNING）
   - `seq_len capped: 128 -> 96`（PSRAM 预算限制，正常）
   - `head staged int8: 4.32 MB (ng=4, group=128)`（int8 head 已分配）
   - prompt "黛玉道：" 后开始生成文本
5. 输入 "黛玉道："、"宝玉笑道：" 测试生成风格

---

## 八、文件索引

| 文件 | 类型 | 说明 |
|---|---|---|
| `src/transfer_minimind.py` | 源码 | MiniMind2-Small → PLE 张量映射 / GQA 展开 / 初始化 ckpt |
| `src/sample_minimind.py` | 源码 | 迁移后模型定性抽样（与固件采样参数一致） |
| `src/train_zh.py` | 源码 | 中文训练脚本，支持 `--rope-theta`（迁移训练设 1e6） |
| `src/export_zh.py` | 源码 | 导出 model.bin + golden 参考 |
| `src/gen_assets.py` | 源码 | 生成固件端 vocab.h / vocab_encode.h |
| `data/zh/prepare_zh.py` | 源码 | 中文语料准备（tokenize + BPE 训练） |
| `firmware/esp32_llm_zh/esp32_llm_zh.ino` | 源码 | 固件主程序（含 d=512 修复：head_actq[1024] / n_groups / MAX_SEQ_LEN=96 / PSRAM 诊断） |
| `firmware/esp32_llm_zh/partitions.csv` | 配置 | 模型分区在 **0x190000**（非 0x110000） |
| `firmware/esp32_llm_zh/zh/vocab.h` | 产出（易被覆盖！） | V=8192 中文 BPE 解码表。**重新训练前必须跑 `gen_assets.py --zh --vocab 8192` 覆盖（否则可能是方案 B 遗留的 VOCAB_N=6400）** |
| `firmware/esp32_llm_zh/zh/vocab_encode.h` | 产出（易被覆盖！） | V=8192 中文 BPE 编码表（greedy longest-match）。**同上，重新编译固件前必须重新生成** |
| `runs/zh/ple-minimind-init-s0.pt` | 产出 | MiniMind 迁移初始化 checkpoint（96.69 MB，训练起点） |
| `runs/zh/ple-minimind-s0.pt` | 产出 | 训练后 checkpoint（96.69 MB，本次重训练会覆盖） |
| `firmware/model/zh/model.bin` | 产出 | 最终量化模型（~13.11 MB，本次重导出会覆盖） |
| `firmware/model/zh/golden.npz` / `golden.txt` | 产出 | PC↔ESP32 logit 一致性基准 |
| `build_zh/esp32_llm_zh.ino.bin` | 待重编译 | 当前固件可能是旧代码，本次必须重新编译 |
| `runs/zh/ple-minimind-direct-s0.pt` | 残留 | 之前验证其他方案的产物（91.87 MB），可删除 |

---

## 附：MiniMind 源模型信息

- 路径：`D:\DEV\repo\minimind\checkpoints\pretrain_512.pth`
- 架构：d=512, L=8, GQA(kv=2), V=6400, rope_theta=1e6, SwiGLU(1408), 无 q/k-norm
- 权重精度：float16
- 迁移时取前 6 层（L=0..5），第 6/7 层丢弃（装不下 14 MB）
