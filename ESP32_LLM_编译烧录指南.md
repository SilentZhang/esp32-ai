# ESP32-S3 LLM 编译与烧录完整指南 (Windows 11)

本文档指导你在 Windows 11 上从零开始将 ESP32-S3 项目（28.9M 参数 LLM）编译并烧录到硬件板子上，并覆盖两条独立管线：

- **英文管线**（原版）：TinyStories 语料，英文交互式故事续写
- **中文管线**（红楼梦风格）：红楼梦 + LinDaiyu 语料，中文交互式续写

两条管线的训练数据、模型权重、词表、固件 sketch **完全隔离**，互不污染。

---

## 📋 目录

- [一、环境准备](#一环境准备)
  - [1.1 工具链安装](#11-工具链安装)
  - [1.2 PyTorch GPU 版安装（CUDA 13.0）](#12-pytorch-gpu-版安装cuda-130)
- [二、构建模型](#二构建模型)
  - [2.1 英文管线（TinyStories）](#21-英文管线tinystories)
  - [2.2 中文管线（红楼梦风格）](#22-中文管线红楼梦风格)
- [三、编译与烧录](#三编译与烧录)
  - [3.1 编译固件](#31-编译固件)
  - [3.2 烧录固件与模型](#32-烧录固件与模型)
  - [3.3 串口连接](#33-串口连接)
  - [3.4 中英文切换](#34-中英文切换)
  - [3.5 预期启动输出](#35-预期启动输出)
- [四、功能与使用](#四功能与使用)
  - [4.1 交互输入](#41-交互输入)
  - [4.2 生成采样配置](#42-生成采样配置)
  - [4.3 WiFi 服务器](#43-wifi-服务器)
  - [4.4 LCD 屏幕自动检测](#44-lcd-屏幕自动检测)
- [五、维护与排障](#五维护与排障)
  - [5.1 Flash 清除指南](#51-flash-清除指南卸载清空模型或固件)
  - [5.2 模型残留 FAQ](#52-模型残留-faq)
  - [5.3 常见问题](#53-常见问题)

---

# 一、环境准备

项目初始状态不含预构建产物。你需要以下文件之一才能烧录运行：

| 管线 | 必要文件 | 生成方式 |
|------|---------|---------|
| 英文 | `firmware/model/model.bin` + `firmware/esp32_llm/vocab.h` | 走 [2.1 英文管线](#21-英文管线tinystories) |
| 中文 | `firmware/model/zh/model.bin` + `firmware/esp32_llm_zh/zh/vocab.h` | 走 [2.2 中文管线](#22-中文管线红楼梦风格) |

如果只想快速跑起来，可从 Release 页面获取预构建的 `model.bin` 和 `vocab.h`，跳过训练直接到 [三、编译与烧录](#三编译与烧录)。

## 1.1 工具链安装

```powershell
# 1. Python 3.12+（建议 3.13）
winget install Python.Python.3.13
python --version

# 2. uv（Python 包管理器）
pip install uv

# 3. Arduino CLI
winget install ArduinoSA.CLI

# 4. ESP32 Arduino 核心（3.3.10+）
arduino-cli core install esp32:esp32@3.3.10

# 5. esptool（烧录模型分区用）
pip install esptool

# 6. （可选）LCD 屏幕驱动库
arduino-cli lib install "Adafruit GFX Library"
arduino-cli lib install "Adafruit SH110X"
```

准备 Python 环境：

```powershell
cd d:\DEV\repo\esp32-ai
uv sync
```

## 1.2 PyTorch GPU 版安装（CUDA 13.0）

训练模型强烈建议使用 GPU（如 RTX 3060+），CPU 上可能需要数天。如果你已有 `torch-2.13.0+cu130-cp313-cp313-win_amd64.whl`（`cp313` = Python 3.13，`cu130` = CUDA 13.0），按以下步骤安装：

```powershell
cd d:\DEV\repo\esp32-ai
python -m venv .venv
.venv\Scripts\activate

pip install d:\DEV\repo\esp32-ai\torch-2.13.0+cu130-cp313-cp313-win_amd64.whl
```

验证：

```powershell
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

预期输出：
```
PyTorch: 2.13.0+cu130
CUDA: True
GPU: NVIDIA GeForce RTX ...
```

如果 CUDA 为 False，检查 NVIDIA 驱动版本（需 ≥ 580.x），可用 `nvidia-smi` 查看。

> **CUDA Toolkit / nvcc 路径**：如果训练脚本需要 JIT 编译 CUDA kernel（如 `prepare_zh.py --use-gpu`），确保 `nvcc.exe` 在 PATH 中。默认安装路径通常为 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin\nvcc.exe`，`prepare_zh.py` 会自动探测常见路径并设置 `CUDA_HOME`。

---

# 二、构建模型

## 2.1 英文管线（TinyStories）

### 步骤 1：下载数据 + 训练 BPE 词表 + 生成 token bin

```powershell
uv run python data/prepare.py --vocab 32768
```

产物：`data/bpe32768.json`、`data/train.bin`、`data/val.bin`

### 步骤 2：生成设备端词表头文件

```powershell
uv run python src/gen_assets.py
```

产物：`firmware/esp32_llm/vocab.h`、`firmware/esp32_llm/vocab_encode.h`

控制台会打印 `Once upon a time` 的 token ids，英文版 ino 里已硬编码好，无需手动替换。

### 步骤 3：训练模型

⚠️ **强烈建议使用 GPU**（如 RTX 3060+），CPU 上可能需要数天。

```powershell
uv run python src/train.py --arm ple --vocab 32768 --d-model 96 --n-layers 6 --ple-dim 128 --target-core 560000 --batch-size 16 --seq-len 256 --steps 5000 --seed 0 --tag cleandeploy
```

产物：`runs/ple-cleandeploy-s0.pt`

### 步骤 4：导出模型

```powershell
uv run python src/export.py ple-cleandeploy-s0
```

产物：`firmware/model/model.bin`（14.9MB）、`firmware/model/golden.txt`

---

## 2.2 中文管线（红楼梦风格）

中文管线是独立于英文管线的完整流程，所有产物落在 `data/zh/`、`runs/zh/`、`firmware/model/zh/`、`firmware/esp32_llm_zh/` 下，**不修改任何英文文件**。

### 设计思路

用《红楼梦》前 80 回（3.2MB / 54 万字）训 BPE 词表 + 预训练，再用 LinDaiyu 语料精调，得到一个"宝黛口吻模仿器"。28.9M 参数刚好够记住风格，又不会大到训不动。

> **本地 2GB 通用中文语料（推荐）**：如果你本地有 scraped 的 `*.json` 文件（数组格式 `[{"text": "..."}, ...]`），可以用 `--corpus-dir DIR` 把它们一并喂进来。prepare_zh.py 会自动递归扫描、清洗、跨源去重（精确 MD5 + 13-shingle 近重复检测），然后和 红楼梦 + LinDaiyu 合并训 BPE。这比只用一本小说训出来的 BPE 词表泛化能力强得多。

### 模型体积硬限制（14 MB）

最终导出的 `firmware/model/zh/model.bin` **不能超过 14 MB**（分区表实际给了 14.91 MB，留 0.9 MB 给其他固件功能）。超过 14 MB 时，`train_zh.py` 会在**启动训练前**精确估算并报错，`export_zh.py` 会**删除超限的 .bin 并报错**，避免训完半天结果装不上。

推荐安全配置（单卡 3060 可训）：

| 场景 | vocab | d_model | n_layers | ple_dim | 估算 model.bin |
|------|------:|--------:|---------:|--------:|---------------:|
| 红楼梦单本（原方案） | 4096 | 128 | 6 | 64 | ~3.3 MB |
| + 2GB 本地语料（推荐） | 8192 | 128 | 6 | 64 | ~6.5 MB |
| + 语料 + 想上点容量 + 凑满预算 | 16384 | 128 | 6 | 128 | ~13.1 MB ✅ |
| ❌ 超预算（不要用） | 32768 | 128 | 6 | 64 | ~25.8 MB ❌ |

> 估算值来自 `src/train_zh.py:model_bin_bytes()`。跑训练前它会打印 `[size-check]`，以这个精确数字为准。

### 步骤 1：下载语料 + jsonl 转文本 + 训练中文 BPE + 生成 token bin

**最小方案（红楼梦 + LinDaiyu 仅 ~57 万字）：**
```powershell
uv run python data/zh/prepare_zh.py --vocab 4096
```

**推荐方案（加上你本地 2GB 爬取的 json 语料目录）：**
```powershell
uv run python data/zh/prepare_zh.py --vocab 8192 --corpus-dir D:\corpus_zh --use-gpu
```

本地语料的 json 文件必须是数组格式：
```json
[
  {"text": "文章内容文章内容..."},
  {"text": "另一篇文章..."}
]
```
`.jsonl`（每行一个 JSON 对象）也会被自动识别。`prepare_zh.py` 会：
- 递归扫描 `--corpus-dir` 下所有 `*.json / *.jsonl`，跳过隐藏目录
- 对每份文档做**强清洗**：去 HTML/MD 标记、去 URL/邮箱/手机号/微信号、去乱码 ASCII 行、去极短无中文行
- 清洗中文语气词堆叠（嘿/啊/嗯/呦/～/…）及论坛分隔线
- **两阶段去重**（pass 1 = 全文 MD5 精确去重；pass 2 = 13-byte shingle MinHash + LSH Band 近重复检测，Jaccard≥75% 判为重复）
- 去重后和 红楼梦 chapters + LinDaiyu docs **合并再做一次跨源 dedup**（相同章节在两处出现时，保留 红楼梦那份）

**完整 flags 说明：**

| Flag | 作用 | 默认值 |
|------|------|--------|
| `--vocab N` | BPE 词表大小 | 4096 |
| `--corpus-dir DIR` | 本地 json/jsonl 语料目录（递归扫描） | 无 |
| `--use-gpu` | GPU 加速 pass2 近重复检测（需 torch+cuda） | 关 |
| `--from-merged` | 跳过下载/清洗/去重，直接从已有的 `corpus_zh.txt` 恢复 BPE 训练 | 关 |
| `--bpe-train-mb N` | BPE 训练子采样上限（MB 中文字符） | 50 |
| `--skip-download` | 已有 honglou.txt / LinDaiyu.jsonl 时跳过下载 | 关 |
| `--skip-dedup` | 上游已去重时跳过去重步骤（2GB 强烈不建议） | 关 |
| `--min-doc-chars N` | 清洗后少于 N 字的文档丢弃 | 40 |
| `--val-fraction F` | 验证集占比 | 0.01 |

> **BPE 训练内存控制**：BPE 词表训练是统计性的，50 MB 中文子样本就足以训练高质量 8192 词表（merge 优先级在 50 MB 时已收敛）。如果 OOM 或 "Compute merges" 阶段太慢，用 `--bpe-train-mb 30` 进一步降低。如果训练中途崩溃但 `corpus_zh.txt` 已写入磁盘，用 `--from-merged` 直接恢复，无需重跑去重。

> **GPU 加速**：`--use-gpu` 在 pass2 近重复检测阶段使用 CUDA 加速（纯 PyTorch 张量实现，无需 nvcc 编译），53K 文档的 pass2 从 ~45 分钟（CPU 16 进程）降到 ~20 秒（GPU）。GPU 不可用时自动降级到 CPU 多进程。

示例：
```powershell
uv run python data/zh/prepare_zh.py --vocab 8192 --corpus-dir D:\corpus_zh --use-gpu --skip-download --min-doc-chars 80 --val-fraction 0.01
```

中间产物（方便排查/复用）：
- `data/zh/local_corpus_zh.txt`：本地目录清洗去重后的纯文本，可直接 head -20 看质量
- `data/zh/corpus_zh.txt`：和 红楼梦 + LinDaiyu 合并后的最终语料
- `data/zh/bpe_zh8192.json`：BPE 词表
- `data/zh/train_zh8192.bin`、`data/zh/val_zh8192.bin`：uint16 token bin

### 步骤 2：训练中文模型

```powershell
uv run python src/train_zh.py --arm ple --vocab 8192 --tag honglou-plus --steps 6000
```

启动时**第一行就会打印 size-check**，确保不花冤枉时间：
```
[size-check] arm=ple V=8192 D=128 L=6 PLE=64 FFN=256
  -> est. model.bin = 6.47 MB (hard cap 14.00 MB)
```
超过 14 MB 会报错退出，并给出缩小 `--vocab / --d-model / --n-layers / --ple-dim` 的建议。

默认超参数：`--batch-size 16 --seq-len 128 --steps 3000 --lr 1e-3 --warmup 200 --d-model 128 --n-layers 6 --ple-dim 64`

> ⚠️ **训练步数与生成质量**：`--steps 3000` × `--batch-size 16` × `--seq-len 128` = 仅 6M tokens 训练量。对于中文模型这偏少，生成可能不够连贯。建议至少 `--steps 6000`（12M tokens），GPU 充足时可加到 `--steps 30000`（60M tokens）显著提升生成质量。

产物：`runs/zh/ple-honglou-plus-s0.pt`

> **两阶段训练**（先用红楼梦+通用语料预训练，再 LinDaiyu 风格精调）：
> ```powershell
> uv run python src/train_zh.py --arm ple --vocab 8192 --tag honglou-plus-pre --steps 4000
> uv run python src/train_zh.py --arm ple --vocab 8192 --tag honglou-plus --steps 2000 --resume ple-honglou-plus-pre-s0
> ```

### 步骤 3：导出中文模型

```powershell
uv run python src/export_zh.py ple-honglou-s0
```

产物：`firmware/model/zh/model.bin`、`firmware/model/zh/golden.txt`

> 不会覆盖英文的 `firmware/model/model.bin`。

### 步骤 4：生成中文词表头文件

```powershell
uv run python src/gen_assets.py --zh --vocab 4096
```

产物：`firmware/esp32_llm_zh/zh/vocab.h`、`firmware/esp32_llm_zh/zh/vocab_encode.h`

控制台会打印类似输出：
```
prompt "黛玉道：" -> 4 ids: [1561, 172, 121, 249]

Paste into the zh sketch PROMPT_IDS[]:
static const int PROMPT_IDS[] = {1561, 172, 121, 249};
```

### 步骤 5：替换 PROMPT_IDS

把上一步打印的 `PROMPT_IDS[]` 那行复制到 [firmware/esp32_llm_zh/esp32_llm_zh.ino](file:///d:/DEV/repo/esp32-ai/firmware/esp32_llm_zh/esp32_llm_zh.ino) 第 54 行：

```cpp
static const int PROMPT_IDS[] = {1561, 172, 121, 249};  // 黛玉道：
```

---

# 三、编译与烧录

> ⚠️ **从旧版（factory 1MB）升级必看**：加了 WiFi 服务器后固件涨到 ~1.38MB，原来的 1MB factory 分区装不下，启动会报 `Image length 1381952 doesn't fit in partition length 1048576` 然后 boot 循环。[partitions.csv](file:///d:/DEV/repo/esp32-ai/firmware/esp32_llm/partitions.csv) 已把 factory 扩到 **1.5MB (0x180000)**、model 移到 **0x190000**（原 0x110000）。已刷过旧分区的板子要按这个顺序恢复：
> 1. 重新 `compile`（让 build 目录里生成新的 partitions.bin）。
> 2. `arduino-cli upload` 烧固件——这一步会**一并刷新分区表**到 0x8000。
> 3. 把模型重新烧到**新偏移** `0x190000`（旧偏移 0x110000 现在落在 factory 区里，已失效）：
>    `esptool --chip esp32s3 --port COM3 --baud 921600 write_flash 0x190000 firmware\model\model.bin`

## 3.1 编译固件

**英文固件：**
```powershell
& "C:\Program Files\Arduino CLI\arduino-cli.exe" compile --fqbn "esp32:esp32:esp32s3:UploadSpeed=921600,USBMode=hwcdc,CDCOnBoot=cdc,UploadMode=default,CPUFreq=240,FlashMode=qio,FlashSize=16M,PartitionScheme=custom,PSRAM=opi,DebugLevel=info" --build-path "d:\DEV\repo\esp32-ai\build" "d:\DEV\repo\esp32-ai\firmware\esp32_llm"
```

**中文固件：**
```powershell
& "C:\Program Files\Arduino CLI\arduino-cli.exe" compile --fqbn "esp32:esp32:esp32s3:UploadSpeed=921600,USBMode=hwcdc,CDCOnBoot=cdc,UploadMode=default,CPUFreq=240,FlashMode=qio,FlashSize=16M,PartitionScheme=custom,PSRAM=opi,DebugLevel=info" --build-path "d:\DEV\repo\esp32-ai\build_zh" "d:\DEV\repo\esp32-ai\firmware\esp32_llm_zh"
```

## 3.2 烧录固件与模型

**英文固件 + 模型：**
```powershell
# 烧录固件（到 factory 分区 0x10000，连带刷新分区表）
& "C:\Program Files\Arduino CLI\arduino-cli.exe" upload -p COM3 --fqbn "esp32:esp32:esp32s3:UploadSpeed=921600,USBMode=hwcdc,CDCOnBoot=cdc,UploadMode=default,CPUFreq=240,FlashMode=qio,FlashSize=16M,PartitionScheme=custom,PSRAM=opi,DebugLevel=info" --input-dir "d:\DEV\repo\esp32-ai\build" "d:\DEV\repo\esp32-ai\firmware\esp32_llm"

# 烧录英文模型（到 model 分区 0x190000）
esptool --chip esp32s3 --port COM3 --baud 921600 write_flash 0x190000 firmware\model\model.bin
```

**中文固件 + 模型：**
```powershell
# 烧录固件
& "C:\Program Files\Arduino CLI\arduino-cli.exe" upload -p COM3 --fqbn "esp32:esp32:esp32s3:UploadSpeed=921600,USBMode=hwcdc,CDCOnBoot=cdc,UploadMode=default,CPUFreq=240,FlashMode=qio,FlashSize=16M,PartitionScheme=custom,PSRAM=opi,DebugLevel=info" --input-dir "d:\DEV\repo\esp32-ai\build_zh" "d:\DEV\repo\esp32-ai\firmware\esp32_llm_zh"

# 烧录中文模型（注意路径是 model\zh\model.bin）
esptool --chip esp32s3 --port COM3 --baud 921600 write_flash 0x190000 firmware\model\zh\model.bin
```

## 3.3 串口连接

ESP32-S3 有两个 USB 接口，固件配置为 `USBMode=hwcdc`（使用 USB_OTG 外设）：

- **用 OTG 端口**（推荐）：连板子上标有 OTG 的 USB 口，串口可正常输出
- **用 UART 端口**：只能看到 ESP-ROM 启动信息，看不到应用层输出

```powershell
# 查看串口
arduino-cli board list

# 打开串口监视器
arduino-cli monitor -p COM3 --config baudrate=115200
```

如果串口只输出 `ESP-ROM:esp32s3-20210327 ...` 后就没反应，说明你连的是 UART 端口，换到 OTG 端口即可。

## 3.4 中英文切换

中英文模型**共用同一个 model 分区**（0x190000），切换时只需重新烧录对应的 .bin 和固件：

| 切换到 | 烧录固件 | 烧录模型 |
|--------|---------|---------|
| 英文 | `--input-dir build` + `firmware\esp32_llm` | `firmware\model\model.bin` |
| 中文 | `--input-dir build_zh` + `firmware\esp32_llm_zh` | `firmware\model\zh\model.bin` |

**固件和模型必须配套**：英文固件的词表（VOCAB_N=32768）和中文模型（V=4096）不匹配，烧错会触发 setup 里的 vocab 守护警告。

## 3.5 预期启动输出

英文：
```
=== ESP32-S3 PLE TinyLM (interactive) ===
type a story prompt and press Enter to generate.
model: V=32768 D=96 L=6 H=4 F=66 P=128  (mapped 15.6 MB)
head staged int8: 2.53 MB
PSRAM free after alloc: 5100 KB

>>> Once upon a time, there was...
--- 200 tokens in 21.05 s ---
throughput: 9.50 tok/s   (102.9 ms/token)
```

中文：
```
=== ESP32-S3 PLE TinyLM (zh / 红楼梦风格, interactive) ===
type a Chinese story prompt and press Enter to generate.
model: V=4096 D=96 L=6 H=4 F=66 P=128  (mapped 15.6 MB)
head staged int8: 0.32 MB
PSRAM free after alloc: 5100 KB

>>> 黛玉道：...
--- 200 tokens in 21.05 s ---
throughput: 9.50 tok/s   (102.9 ms/token)
```

> 如果看到 `WARNING: flash model vocab V=... != vocab.h VOCAB_N=...`，说明烧错了模型 .bin（英文模型烧到了中文固件，或反之）。按 [3.4 中英文切换](#34-中英文切换) 重新烧录对应文件。

---

# 四、功能与使用

## 4.1 交互输入

固件启动后会先跑一次内置 demo prompt，然后进入交互模式：串口出现 `? ` 提示符，你输入一行文本按 Enter，模型会以该文本为开头续写 200 个 token。

```
? Once upon a time there was a little dog

>>> Once upon a time there was a little dog who lived in a big house...

? 黛玉道

>>> 黛玉道：你且去罢，我也要歇息了...
```

- **输入**：UTF-8 文本，一行一个 prompt，Enter 触发生成
- **退格**：支持（`\b` 或 `DEL`）
- **空行**：直接重新提示
- **行缓冲区大小**：英文 256 字节，中文 512 字节（CJK UTF-8 约 3 字节/字）
- **编码**：片上 `encode_text()` 用贪心最长匹配 BPE，和训练时 tokenizer 行为一致

## 4.2 生成采样配置

固件使用**温度采样 + Top-k + 重复惩罚**策略生成文本（非贪心解码），避免小模型陷入 "我我我相信相信..." 的重复循环。参数定义在固件 sketch 开头：

**英文固件**：[firmware/esp32_llm/esp32_llm.ino](file:///d:/DEV/repo/esp32-ai/firmware/esp32_llm/esp32_llm.ino)
**中文固件**：[firmware/esp32_llm_zh/esp32_llm_zh.ino](file:///d:/DEV/repo/esp32-ai/firmware/esp32_llm_zh/esp32_llm_zh.ino)

```cpp
static const float SAMPLING_TEMP   = 0.8f;   // 0.0=贪心, 0.7-0.9=适合中文, 1.0=原始分布
static const int   SAMPLING_TOP_K  = 40;      // 只从概率最高的 k 个 token 中采样
static const float REP_PENALTY     = 1.3f;    // 1.0=关闭, 1.2-1.5=温和, >1.5=激进
static const int   REP_HISTORY_SZ  = 64;      // 追踪最近 N 个 token 用于惩罚
```

调参建议：
- 输出太随机/不可读 → 降低 `SAMPLING_TEMP`（如 0.6）
- 仍然有重复 → 提高 `REP_PENALTY`（如 1.5）
- 输出太保守/单调 → 提高 `SAMPLING_TEMP`（如 1.0）或增大 `SAMPLING_TOP_K`（如 80）
- 想要确定性输出（调试用）→ 设 `SAMPLING_TEMP = 0.0f`（回退到贪心解码）

修改后需重新编译烧录固件。

## 4.3 WiFi 服务器

固件内置一个极简 WiFi HTTP 服务器（[firmware/common/wifi_server.h](file:///d:/DEV/repo/esp32-ai/firmware/common/wifi_server.h)），用浏览器或 curl 发 prompt，设备跑片上 LLM 后把续写文本返回。中英文固件都支持，串口交互不受影响（HTTP 触发的生成也会同步打印到串口和屏幕）。

> 生成 200 个 token 约需 **20 秒**（~9.5 tok/s）。HTTP 请求是同步阻塞的，浏览器/curl 会等到生成结束才收到响应体——这是预期行为。

### 连接模式（自适应）

| 模式 | 触发条件 | 设备地址 | 说明 |
|------|---------|---------|------|
| **AP 热点**（零配置） | 没放 `secrets.h`，或 `WIFI_SSID` 留空，或 STA 连不上 | `192.168.4.1` | 设备自开热点 `ESP32-TinyLM`，手机/电脑直连后访问。带 captive portal，手机连上会自动弹页面 |
| **STA 连家里 WiFi** | sketch 目录有 `secrets.h` 且填了 `WIFI_SSID` | 路由器分配的 IP（串口会打印） | 设备加入你的局域网，同一 WiFi 下任何机器都能访问 |

### 配置 STA 模式（可选）

把模板拷到对应 sketch 目录并填密码（两个 sketch 各一份）：

```powershell
Copy-Item "d:\DEV\repo\esp32-ai\firmware\common\secrets.h.example" "d:\DEV\repo\esp32-ai\firmware\esp32_llm\secrets.h"
# 中文固件：Copy-Item "d:\DEV\repo\esp32-ai\firmware\common\secrets.h.example" "d:\DEV\repo\esp32-ai\firmware\esp32_llm_zh\secrets.h"
```

编辑 [secrets.h](file:///d:/DEV/repo/esp32-ai/firmware/esp32_llm/secrets.h)：

```cpp
#define WIFI_SSID "你的WiFi名"
#define WIFI_PASS "你的WiFi密码"
```

`secrets.h` 已加进 `.gitignore`，不会被提交。不配也能用（自动走 AP 模式）。

### 端点

| 方法 | 路径 | 作用 |
|------|------|------|
| GET | `/` | 返回一个 HTML 表单，浏览器直接用 |
| GET | `/generate?prompt=...` | 跑生成，返回 `text/plain`（prompt + 续写） |
| POST | `/generate` | 表单字段 `prompt`，或 raw body；同上 |

响应体 = prompt 回显 + 续写文本（和串口里 `>>> ` 之后那段一致）。

### 启动信号

烧录后串口会打印（AP 模式）：

```
WiFi: AP "ESP32-TinyLM" up. connect to it, open http://192.168.4.1/
WiFi: HTTP server started
```

或（STA 模式）：

```
WiFi: STA connecting to "你的WiFi名"..... ok. IP 192.168.1.42
WiFi: HTTP server started
```

### 用法示例

**浏览器**：手机/电脑连到 `ESP32-TinyLM` 热点（AP 模式）或同一局域网（STA 模式），开 `http://192.168.4.1/` 或 `http://<串口打印的IP>/`，在 textarea 里输入 prompt 点 Generate。

**curl**：

```powershell
# AP 模式
curl "http://192.168.4.1/generate?prompt=Once%20upon%20a%20time"
curl -d "prompt=Once upon a time" http://192.168.4.1/generate

# 中文固件（注意 URL 编码）
curl --data-urlencode "prompt=黛玉道：" http://192.168.4.1/generate
```

### 注意

- 生成期间 `loop()` 被阻塞，串口输入会暂时无响应，约 20s 后恢复——正常现象。
- 两个请求不会并发：第二个请求会在 `handleClient()` 排队，生成结束后立即处理。
- HTTP 和串口共用同一个推理路径（`run_generation`），所以 HTTP 触发时串口/屏幕也会看到 `>>> ...` 输出。
- `WiFi.h` / `WebServer.h` / `DNSServer.h` 全部 ESP32 Arduino 核心 3.3.10 自带，无需 `arduino-cli lib install`。

## 4.4 LCD 屏幕自动检测

**无需修改任何宏定义。** [display.h](file:///d:/DEV/repo/esp32-ai/firmware/esp32_llm/display.h) 在 `display_begin()` 时会自动探测 I2C/SPI 面板是否物理连接：

- **有屏幕**：正常显示，文本同时输出到串口和屏幕
- **无屏幕**：`display_ok` 标志为 false，所有 `display_*()` 调用变成空操作，固件通过串口正常运行

启动时串口会打印检测结果：
```
display: panel detected (I2C OLED)
```
或
```
display: no panel found (I2C OLED)
```

`USE_DISPLAY` 宏保持为 1 即可。只有当你想把显示驱动从二进制中完全剥离（省约 50KB flash）时才设为 0。

---

# 五、维护与排障

## 5.1 Flash 清除指南（卸载/清空模型或固件）

本项目使用的分区布局（16MB Flash）：

| 分区名 | 起始地址 | 大小 | 内容 |
|--------|---------|------|------|
| nvs | `0x9000` | 20 KB | WiFi/蓝牙 NVS 设置 |
| factory（固件） | `0x10000` | 1.5 MB (0x180000) | Arduino 编译产物 (bootloader + app) |
| model（模型） | `0x190000` | 14.375 MB (0xE60000) | model.bin（英文或中文） |
| coredump | `0xFF0000` | 64 KB | 崩溃核心转储 |

> 分区表定义见 [partitions.csv](file:///d:/DEV/repo/esp32-ai/firmware/esp32_llm/partitions.csv)。

### 清除方案选择

| 方案 | 命令 | 适用场景 | 影响 | 擦完后串口看到 |
|------|------|---------|------|---------------|
| **A. 只清模型**（最常用） | `erase_region 0x190000 0xE60000` | 换模型、想把模型区空出来给别的项目 | 固件可照常启动，只是找不到模型（setup 提前返回） | `bad model magic` / `model partition not found` 后进入交互循环 |
| **B. 只清固件** | `erase_region 0x10000 0x180000` | 想彻底移除本项目，但保留模型下次复用 | 模型分区完好，bootloader 仍然存在，只是无有效 app | 只有 ROM 打印 → 不断循环重启 |
| **C. 整块 Flash 全擦** | `erase_flash` | 要把板子彻底还给别的项目、或出现分区损坏 | 包括 bootloader/分区表/NVS 全部没了，相当于新板子 | 只有 ROM 打印 → 之后完全无输出 |

#### A. 只清除模型（留固件，下次直接重烧 model.bin）

```powershell
esptool --chip esp32s3 --port COM3 --baud 921600 erase_region 0x190000 0xE60000
```

#### B. 只清除固件（留模型）

```powershell
esptool --chip esp32s3 --port COM3 --baud 921600 erase_region 0x10000 0x180000
```

#### C. 整块 Flash 全擦除（最彻底）

```powershell
esptool --chip esp32s3 --port COM3 --baud 921600 erase_flash
```

> 如果 `esptool` 不在 PATH，用 `py -3 -m esptool` 代替 `esptool`。

### 擦除后恢复需要重新烧什么

| 你选了 | 恢复只需要重新跑 |
|--------|-----------------|
| A 只清模型 | `esptool ... write_flash 0x190000 firmware\model\zh\model.bin`（或英文路径） |
| B 只清固件 | `arduino-cli upload ...`（会连带烧 bootloader + 分区表 + app） |
| C 全擦 | 先 `arduino-cli upload ...` 重建分区和固件，再 `write_flash` 模型 |

## 5.2 模型残留 FAQ

### Q：放着模型在 Flash 里不管，去烧录别的项目固件，会崩或影响新固件吗？

**99% 的情况完全不影响。** 按新项目的分区表分三类：

| 新固件情况 | 对残留模型的影响 | 新固件运行安全？ |
|-----------|----------------|-----------------|
| 另一个 esp32-ai 固件（中英文互换） | model 分区原样保留，只是 magic/vocab 对不上 | ✅ 完全安全（setup 打印 warning 后 return） |
| 用自定义分区表且 SubType 不冲突的项目 | 模型分区在新项目里根本不存在，新代码**不会去读** 0x190000 | ✅ 完全安全（就像 D 盘存了电影，C 盘换系统没事） |
| 用默认分区表（Default / Huge APP / OTA 方案） | **0x190000 落在 ota_0 / ota_1 / SPIFFS 分区范围内**，新固件烧写时会直接覆盖掉模型 | ✅ 仍安全（覆盖时发生在烧录阶段，不是运行阶段；新固件运行完全正常，只是模型区被写脏下次要重烧） |

**运行时 100% 安全，最多就是烧写时顺手把模型覆盖掉。**

如果你想"干净地切换"，推荐在烧新项目前跑一次方案 A（只清 model 分区，30秒），省得那 15MB 里的模型二进制被新项目误读（不过默认分区表下，OTA 烧新固件时也会顺手把它覆盖了，所以不擦也行）。

## 5.3 常见问题

### 1. 串口只输出 ESP-ROM 信息就没了

连的是 UART 端口。ESP32-S3 有两个 USB 口，固件用 `USBMode=hwcdc`（USB_OTG 外设），必须连 **OTG 端口**才能看到应用层输出。详见 [3.3 串口连接](#33-串口连接)。

### 2. 找不到 COM 端口

确保 ESP32-S3 已通过 USB 连接，安装 CH340 或 CP210x 驱动。用 `arduino-cli board list` 查看。

### 3. WARNING: flash model vocab V=... != vocab.h VOCAB_N=...

烧错了模型。英文固件配英文模型，中文固件配中文模型，按 [3.4 中英文切换](#34-中英文切换) 重新烧录。

### 4. 编译报 cannot convert 'float' to 'void (*)(...'

中文固件 [esp32_llm_zh.ino](file:///d:/DEV/repo/esp32-ai/firmware/esp32_llm_zh/esp32_llm_zh.ino) 的函数签名和 [llm.h](file:///d:/DEV/repo/esp32-ai/firmware/common/llm.h) 不匹配。确保 zh ino 是英文 ino 的精确拷贝（只改 include 路径、PROMPT_IDS、LINE_BUF_CHARS），不要手写函数体。

### 5. 'uv' 命令未找到

uv 不在 PATH 里。可用 `py -3` 代替：
```powershell
py -3 data/zh/prepare_zh.py --vocab 4096
py -3 src/train_zh.py --arm ple --vocab 4096 --tag honglou --steps 3000
```

### 6. PowerShell 不支持 &&

PowerShell 5 不支持 `&&`。用 `;` 分隔命令，或用 `$LASTEXITCODE -eq 0` 判断前一条是否成功。

### 7. CUDA 不可用

确认 NVIDIA 驱动版本 ≥ 580.x，用 `nvidia-smi` 查看。CUDA 13.0 需要较新的驱动。详见 [1.2 PyTorch GPU 版安装](#12-pytorch-gpu-版安装cuda-130)。

### 8. PSRAM alloc failed

模型太大或 PSRAM 未启用。检查 FQBN 里 `PSRAM=opi` 和 `FlashSize=16M` 是否正确，以及中文模型 `firmware/model/zh/model.bin` 是否超过分区大小（14.375MB）。

### 9. BPE 训练 OOM（memory allocation of N bytes failed）

HuggingFace tokenizers 的 Rust 后端会一次性收集所有训练序列到内存。用 `--bpe-train-mb 30` 降低子采样上限（默认 50MB），或用 `--from-merged` 从已有 `corpus_zh.txt` 恢复。详见 [2.2 中文管线 → 步骤 1](#步骤-1下载语料--jsonl-转文本--训练中文-bpe--生成-token-bin)。

### 10. 生成输出全是重复（"我我我相信相信..."）

这是贪心解码 + 训练不足导致的重复退化。固件已内置温度采样 + Top-k + 重复惩罚（详见 [4.2 生成采样配置](#42-生成采样配置)）。如果仍有重复，提高 `REP_PENALTY` 到 1.5。根本解决需增加训练步数（建议 `--steps 30000`）。
