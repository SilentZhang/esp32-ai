# ESP32-S3 LLM 编译与烧录完整指南 (Windows 11)

本文档旨在指导用户如何在 Windows 11 系统上，从零开始将 ESP32-S3 项目（28.9M 参数 LLM）编译并烧录到硬件板子上。

---

## 🚨 核心前提

在开始之前，请确保你拥有以下文件。项目初始状态通常是不包含预构建产物的：

**必要文件**（如果缺失，请按后文步骤生成）：
- `runs/ple-cleandeploy-s0.pt`：训练好的模型权重
- `firmware/model/model.bin`：导出的 ESP32 模型二进制文件
- `firmware/esp32_llm/vocab.h`：词表头文件（Token ID 到 UTF-8 映射）

如果没有这些文件，你需要走“完整训练流程”。

---

## 路径选择

### 路径 A：获取预构建产物（最快）
从项目作者或 Release 页面获取 `model.bin` 和 `vocab.h`，直接跳到“第九步：编译固件”。

### 路径 B：从头训练（完整流程）
适用于需要自定义模型或学习完整流程的用户。

---

## 详细步骤 (Windows 11)

### 第一步：安装基础工具链

```powershell
# 1. 安装 Python 3.12+ (建议 3.13)
# 从 https://www.python.org/downloads/ 下载，或使用 winget
winget install Python.Python.3.13
python --version  # 验证

# 2. 安装 uv (Python 包管理器，比 pip 更快)
pip install uv

# 3. 安装 Arduino CLI
# 从 https://github.com/arduino/arduino-cli/releases 下载 Windows 版本
# 或使用 winget
winget install ArduinoSA.CLI

# 4. 安装 ESP32 Arduino 核心
arduino-cli core install esp32:esp32@3.3.10

# 5. 安装 esptool (用于烧录模型分区)
pip install esptool
```

### 第二步：准备 Python 环境

```powershell
cd d:\DEV\repo\esp32-ai
uv sync
```

### 第三步：下载数据并训练词表

```powershell
# 下载 TinyStories 数据集并训练 BPE 词表
uv run python data/prepare.py --vocab 32768
```
这将生成：
- `data/bpe32768.json`
- `data/train.bin`, `data/val.bin`

### 第四步：生成设备端词表头文件

```powershell
uv run python src/gen_assets.py
```
生成 `firmware/esp32_llm/vocab.h`

### 第五步：训练模型

⚠️ **此步骤强烈建议使用 GPU (如 RTX 3060+)，CPU 上可能需要数天**

```powershell
# 训练 PLE 模型 (Deploy 配置)
uv run python src/train.py --arm ple --vocab 32768 --d-model 96 --n-layers 6 --ple-dim 128 --target-core 560000 --batch-size 16 --seq-len 256 --steps 5000 --seed 0 --tag cleandeploy
```
训练完成后生成 `runs/ple-cleandeploy-s0.pt`

### 第六步：导出模型

```powershell
uv run python src/export.py ple-cleandeploy-s0
```
生成：
- `firmware/model/model.bin` (14.9MB)
- `firmware/model/golden.txt`

### 第七步：主机端验证（可选）

验证 C 推理代码与 PyTorch 结果一致，**可跳过**。

### 第八步：修改固件配置

在 `firmware/esp32_llm/esp32_llm.ino` 中，根据你的硬件修改：

- **如果你没有 OLED 屏幕**，将 `USE_DISPLAY` 改为 0：
  ```c
  #define USE_DISPLAY 0
  ```

- **如果你有屏幕**，需安装 Adafruit 库：
  ```powershell
  arduino-cli lib install "Adafruit GFX Library"
  arduino-cli lib install "Adafruit SH110X"
  ```

### 第九步：编译固件

```powershell
arduino-cli compile `
  --fqbn "esp32:esp32:esp32s3:UploadSpeed=921600,USBMode=hwcdc,CDCOnBoot=cdc,UploadMode=default,CPUFreq=240,FlashMode=qio,FlashSize=16M,PartitionScheme=custom,PSRAM=opi,DebugLevel=info" `
  --build-property compiler.optimization_flags=-O3 `
  --build-path "%TEMP%\esp32-llm-build" `
  firmware\esp32_llm
```

### 第十步：烧录到 ESP32-S3

```powershell
# 1. 查找 COM 端口 (假设为 COM3)
arduino-cli board list

# 2. 烧录固件
arduino-cli upload `
  -p COM3 `
  --fqbn "esp32:esp32:esp32s3:UploadSpeed=921600,USBMode=hwcdc,CDCOnBoot=cdc,UploadMode=default,CPUFreq=240,FlashMode=qio,FlashSize=16M,PartitionScheme=custom,PSRAM=opi,DebugLevel=info" `
  --input-dir "%TEMP%\esp32-llm-build" `
  firmware\esp32_llm

# 3. 烧录模型到模型分区
esptool.py --chip esp32s3 --port COM3 --baud 921600 write_flash 0x110000 firmware\model\model.bin

# 4. 打开串口监视器查看输出
arduino-cli monitor -p COM3 --config baudrate=115200
```

### 预期启动输出

```
=== ESP32-S3 PLE TinyLM ===
model: V=32768 D=96 L=6 H=4 F=66 P=128  (mapped 15.6 MB)
head staged int8: 2.53 MB
PSRAM free after alloc: 5100 KB

>>> Once upon a time, there was...
--- 200 tokens in 21.05 s ---
throughput: 9.50 tok/s   (102.9 ms/token)
```

---

## PyTorch GPU 版 (CUDA 13.0) 安装

如果你已经下载了 `torch-2.13.0+cu130-cp313-cp313-win_amd64.whl`，按以下步骤安装：

### 1. 确认文件信息
文件名 `cp313` 表示需要 **Python 3.13**，`cu130` 表示 **CUDA 13.0**。

### 2. 创建虚拟环境

```powershell
cd d:\DEV\repo\esp32-ai
python -m venv .venv
.venv\Scripts\activate
```

### 3. 安装本地 wheel

```powershell
pip install d:\DEV\repo\esp32-ai\torch-2.13.0+cu130-cp313-cp313-win_amd64.whl
```

### 4. 验证安装

```powershell
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

### 预期输出
```
PyTorch: 2.13.0+cu130
CUDA: True
GPU: NVIDIA GeForce RTX ...
```

如果 CUDA 为 False，请检查 NVIDIA 驱动是否为最新版本（需 ≥ 580.x）。

---

## 常见问题

1. **找不到 COM 端口**：确保 ESP32-S3 已通过 USB 连接，安装 CH340 或 CP210x 驱动。
2. **编译失败**：检查 `PARTITIONS.CSV` 路径是否正确，PSRAM 模式是否启用。
3. **CUDA 不可用**：确认驱动版本，可使用 `nvidia-smi` 检查。
