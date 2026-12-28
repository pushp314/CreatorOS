# M0 Environment Report — CreatorOS Media Engine

**Assessment Date:** 2026-12-28  
**Milestone:** M0 — Environment Assessment (read-only inspection)  
**Machine:** MacBook Air (Apple M4, 16 GB Unified Memory, 512 GB class SSD)  
**Workspace:** `/Users/pushp/Desktop/CreatorOS`  
**Specification Reference:** [Memo.md](file:///Users/pushp/Desktop/CreatorOS/Memo.md)

---

## 1. Executive Summary

| Check | Status | Actual Finding |
|---|---|---|
| Hardware & SoC | Confirmed | MacBook Air (`Mac16,13`, `MW1K3HN/A`), Apple M4, 10 CPU cores (4P + 6E), 10-core GPU |
| Operating System | Confirmed | macOS `27.2.1` (Build `26B131`), Darwin `27.2.0` (`arm64`) |
| GPU / Metal Support | Hardware Confirmed / PyTorch Untested | Built-in Apple M4 GPU with `Metal Support: Metal 4`; **PyTorch is NOT installed** |
| Unified Memory | Tight (Under Desktop Load) | 16 GB total (`17,179,869,184` bytes); `15G used` (`6720M wired`, `4029M compressor`), `302M unused`, swap `2502.44M / 4096.00M` used |
| Disk Space | Healthy | APFS container `460Gi`, `213Gi` used on Data volume, **`220Gi` (`235.8 GB` decimal) free** |
| Python 3.11+ | Available (via `uv`) | Clean `cpython-3.11.16` installed via `uv`; system is `3.9.6` (EOL); Homebrew default is `3.14.6` (268 packages, incompatible with Kokoro) |
| FFmpeg / ffprobe | **Missing** | Neither `ffmpeg` nor `ffprobe` is installed |
| Audio System Libs | Partially Missing | `portaudio 19.7.0` installed; `sox`, `espeak`, `espeak-ng` are **NOT installed** |
| PyTorch / MPS | **Missing** | `torch` and `torchaudio` are **NOT installed** in any Python environment |
| MLX (Apple Native) | Installed (in Python 3.14 only) | `mlx==0.32.0` reports `default_device: Device(gpu, 0)`, `metal_is_available: True` |
| Docker | CLI Installed / Daemon Stopped | Docker CLI `29.10.1` present; daemon is not running |

> **Key M0 Finding:** Nothing in the workspace or system was modified, installed, or downloaded. Before M1 can begin, FFmpeg, `sox` / `espeak-ng`, and an isolated Python 3.11 virtual environment with PyTorch (arm64) must be approved and installed.

---

## 2. Mac Hardware & Operating System

Command executed: `sw_vers`, `uname -a`, `system_profiler SPHardwareDataType`, `system_profiler SPDisplaysDataType`, `sysctl`, `pmset -g batt`.

### OS & Kernel
```text
ProductName:    macOS
ProductVersion: 27.2.1
BuildVersion:   26B131
Darwin Pushps-MacBook-Air.local 27.2.0 Darwin Kernel Version 27.2.0: Wed Oct 14 23:47:07 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T8132 arm64
```

### Hardware & CPU
```text
Model Name: MacBook Air
Model Identifier: Mac16,13
Model Number: MW1K3HN/A
Chip: Apple M4
Total Number of Cores: 10 (4 Performance and 6 Efficiency)
Memory: 16 GB
```
```text
hw.memsize: 17179869184
hw.ncpu: 10
hw.physicalcpu: 10
hw.logicalcpu: 10
hw.perflevel0.physicalcpu: 4
hw.perflevel1.physicalcpu: 6
machdep.cpu.brand_string: Apple M4
```

### Built-in GPU / Metal
```text
Apple M4:
  Chipset Model: Apple M4
  Type: GPU
  Bus: Built-In
  Total Number of Cores: 10
  Vendor: Apple (0x106b)
  Metal Support: Metal 4
```
*Note:* MacBook Air has a **fanless chassis**, meaning sustained heavy GPU/CPU inference (multi-minute renders or autoregressive TTS batches) may experience thermal throttling, especially on battery power.

### Power State at Inspection
```text
Now drawing from 'Battery Power'
 -InternalBattery-0 (id=22413411)  75%; discharging; 8:31 remaining present: true
```
*Note:* Benchmark measurements in M1–M4 should be collected while plugged into AC power for repeatable timing results.

---

## 3. Memory Pressure & Disk Space

### Memory Snapshot (Actual Output)
Command executed: `vm_stat`, `sysctl vm.swapusage`, `memory_pressure -Q`, `top -l 1 -n 0 -s 0`.

```text
PhysMem: 15G used (6720M wired, 4029M compressor), 302M unused.
vm.swapusage: total = 4096.00M  used = 2502.44M  free = 1593.56M  (encrypted)
The system has 17179869184 (1048576 pages with a page size of 16384).
System-wide memory free percentage: 31%
Load Avg: 1.66, 1.81, 1.80
CPU usage: 5.23% user, 11.1% sys, 83.74% idle
```

**Engineering Interpretation:**
- Under normal desktop usage at inspection time, **6.7 GB is wired**, **4.0 GB is occupied by the compressor**, and **2.5 GB is already swapped to SSD**.
- Effective free/reclaimable headroom for local ML models *without closing heavy desktop apps* is roughly **4–6 GB** before swap thrashing escalates.
- Even after closing background applications, macOS typically reserves 2.5–4 GB, leaving roughly **10–12 GB** usable for unified CPU+GPU memory.
- This directly validates `Memo.md` Section 4: **never load multiple large models simultaneously on this 16 GB Mac.**

### Disk Space Snapshot (Actual Output)
Command executed: `df -h /`, `df -h`, `diskutil info /`.

```text
Filesystem        Size    Used   Avail Capacity iused ifree %iused  Mounted on
/dev/disk3s3s1   460Gi    13Gi   220Gi     6%    487k  2.3G    0%   /
/dev/disk3s1     460Gi   213Gi   220Gi    50%    2.4M  2.3G    0%   /System/Volumes/Data
```
```text
Volume Name:               Macintosh HD
File System Personality:   APFS
Container Free Space:      235.8 GB (235848486912 Bytes) (exactly 460641576 512-Byte-Units)
Solid State:               Yes
```

### Existing Cache Footprint (Read-Only Inspection)
```text
  0B   /Users/pushp/.cache/antigravity
166M   /Users/pushp/.cache/chroma
4.0K   /Users/pushp/.cache/chrome-devtools-mcp
  0B   /Users/pushp/.cache/claude
964K   /Users/pushp/.cache/devin
971M   /Users/pushp/.cache/huggingface
 10M   /Users/pushp/.cache/opencode
 98M   /Users/pushp/.cache/prisma
3.8G   /Users/pushp/.cache/uv
```
Existing Hugging Face hub cache (`~/.cache/huggingface/hub/`):
```text
4.0K   CACHEDIR.TAG
 74M   models--Systran--faster-whisper-tiny.en
896M   models--sentence-transformers--all-MiniLM-L6-v2
```

---

## 4. Python Versions, Environments & Package Inventory

### Installed Python Interpreters
| Interpreter Path | Version | Arch | Manager | Installed Packages | Assessment |
|---|---|---|---|---|---|
| `/usr/bin/python3` | `3.9.6` | `arm64` | Apple CLT | 7 | **Unsuitable** (EOL, below `Memo.md` 3.11+ requirement) |
| `/opt/homebrew/bin/python3` (`python3.14`) | `3.14.6` | `arm64` | Homebrew | **268** | **Unsuitable as project env** (polluted global env, `numpy==2.5.2`, excluded by `kokoro` `<3.14`) |
| `/Users/pushp/.local/bin/python3.11` | `3.11.16` | `arm64` | `uv` | 2 (clean) | **Recommended base interpreter** for project `.venv` |

### Environment & Developer Tools
| Tool | Status | Version / Path |
|---|---|---|
| `uv` | Installed | `0.12.5` (`/opt/homebrew/bin/uv`) |
| `pip` / `pip3` | Installed (bound to Python 3.14!) | `26.1.2` (`/opt/homebrew/bin/pip3`) |
| `poetry`, `conda`, `mamba`, `pyenv`, `mise`, `asdf`, `rye`, `hatch`, `pipx` | Not installed | — |
| `git` | Installed | `2.55.0` (`/opt/homebrew/bin/git`) |
| `brew` | Installed | `7.0.21` (`/opt/homebrew/bin/brew`) |
| `docker` | CLI installed, daemon stopped | `29.10.1` (`/usr/local/bin/docker`) |
| `node` / `npm` / `bun` | Installed | `node v26.6.0`, `npm 11.18.0`, `bun 1.3.14` |
| Xcode CLT / `clang` | Installed | `Apple clang 21.0.0`, CLT `27.2.0.0.1792721180` |
| `rustc` / `cargo` | Not installed | — |

*Warning:* Running plain `pip` or `pip3` in this shell targets Homebrew Python `3.14.6` directly. All M1+ installs **must** run inside an isolated `uv`-managed Python `3.11` virtual environment (not yet created).

### Existing Virtual Environments
- Workspace `/Users/pushp/Desktop/CreatorOS`: contains only `Memo.md` (no `.venv`, no source code, no `pyproject.toml`).
- `~/.virtualenvs`, `~/venvs`: do not exist.
- Shallow search under `/Users/pushp/Desktop` (`-maxdepth 3`): no `.venv` or `venv` found.

---

## 5. PyTorch, MLX & Acceleration Backend Availability

Actual probe run across all three Python interpreters:

| Package | Python `3.9.6` | Python `3.14.6` (Homebrew) | Python `3.11.16` (`uv`) |
|---|---|---|---|
| `torch` | NOT INSTALLED | NOT INSTALLED | NOT INSTALLED |
| `torchaudio` | NOT INSTALLED | NOT INSTALLED | NOT INSTALLED |
| `transformers` | NOT INSTALLED | NOT INSTALLED | NOT INSTALLED |
| `accelerate` | NOT INSTALLED | NOT INSTALLED | NOT INSTALLED |
| `qwen_tts` | NOT INSTALLED | NOT INSTALLED | NOT INSTALLED |
| `kokoro` | NOT INSTALLED | NOT INSTALLED | NOT INSTALLED |
| `whisper` (openai) | NOT INSTALLED | NOT INSTALLED | NOT INSTALLED |
| `faster_whisper` | NOT INSTALLED | `1.2.1` | NOT INSTALLED |
| `ctranslate2` | NOT INSTALLED | `4.8.1` | NOT INSTALLED |
| `onnxruntime` | NOT INSTALLED | `1.29.0` | NOT INSTALLED |
| `mlx` | NOT INSTALLED | `0.32.0` (`metal_is_available: True`) | NOT INSTALLED |
| `numpy` | NOT INSTALLED | `2.5.2` | NOT INSTALLED |
| `PIL` (Pillow) | NOT INSTALLED | NOT INSTALLED | NOT INSTALLED |
| `soundfile` | NOT INSTALLED | NOT INSTALLED | NOT INSTALLED |
| `scipy` | NOT INSTALLED | NOT INSTALLED | NOT INSTALLED |
| `fastapi` | NOT INSTALLED | `0.141.1` | NOT INSTALLED |
| `PyYAML` | NOT INSTALLED | `6.0.3` | NOT INSTALLED |

Additional relevant versions found in Homebrew Python `3.14.6`: `av==18.1.0`, `huggingface-hub==1.29.0`, `tokenizers==0.23.1`, `pydantic==2.13.5`.

**PyTorch MPS Verification Status:**
- Hardware supports Apple Metal (`Metal 4`, 10-core Apple M4 GPU).
- Native Apple `mlx==0.32.0` confirms Metal GPU is accessible (`default_device: Device(gpu, 0)`, `metal_is_available: True`).
- **PyTorch MPS (`torch.backends.mps.is_built()` / `is_available()`) has NOT been runtime-verified** because PyTorch is not installed yet. Verification is required as the first check in M1 after environment creation.
- **CUDA** is unavailable on macOS / Apple Silicon.

---

## 6. FFmpeg & Multimedia System Tooling

| Tool / Library | Status | Actual Output / Version |
|---|---|---|
| `ffmpeg` | **NOT INSTALLED** | — |
| `ffprobe` | **NOT INSTALLED** | — |
| `sox` | **NOT INSTALLED** | — |
| `espeak` / `espeak-ng` | **NOT INSTALLED** | — |
| `portaudio` | Installed (Homebrew) | `19.7.0` |
| `freetype` | Installed (Homebrew dep) | `2.14.3` |
| `harfbuzz` | Installed (Homebrew dep) | `14.3.0` |
| `fontconfig` | Installed (Homebrew dep) | `2.18.2` |
| `webp` | Installed (Homebrew dep) | `1.6.0` |
| `cairo`, `jpeg-turbo`, `libpng`, `libtiff`, `little-cms2` | Installed (Homebrew deps) | Present in `/opt/homebrew/opt/` |
| `ollama` | Installed (Homebrew leaf) | Present in `/opt/homebrew/opt/` |
| `mlx`, `mlx-c` | Installed (Homebrew deps) | Present in `/opt/homebrew/opt/` |

**Important Homebrew Note for M1/M3:** On recent Homebrew versions, the default `ffmpeg` formula is streamlined and omits `libass` / `freetype` / `fontconfig` (meaning `drawtext`, `subtitles`, and `ass` filters are absent). For CreatorOS Media Engine (which requires burned-in ASS/SRT subtitles and typography per `Memo.md` Stages 4 & 6), **`ffmpeg-full`** (keg-only at `/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg`) should be evaluated and installed instead of minimal `ffmpeg`. Verify exact encoder/filter availability (`libx264`, `h264_videotoolbox`, `aac`, `subtitles`, `ass`, `drawtext`, `zoompan`, `sidechaincompress`, `loudnorm`) immediately after installation.

---

## 7. Production VPS Notes (Reference Only — Not Inspected)

Per `Memo.md` Section 4, production target is an Ubuntu 24.04 VPS (Hostinger KVM-8, Docker support, no assumed dedicated GPU). This machine was **not** accessible or inspected in M0. Docker CLI `29.10.1` is available locally to build/test container images once the daemon is started in M6.

---

## 8. Deliverable Cross-Reference

`Memo.md` Section 10 names three M0 deliverables (`environment_report.md`, `dependency_plan.md`, `architecture.md`). This assessment delivers the four reports explicitly requested for M0:
- [environment_report.md](file:///Users/pushp/Desktop/CreatorOS/reports/environment_report.md) *(this document)*
- [dependency_plan.md](file:///Users/pushp/Desktop/CreatorOS/reports/dependency_plan.md)
- [model_compatibility.md](file:///Users/pushp/Desktop/CreatorOS/reports/model_compatibility.md)
- [architecture_recommendation.md](file:///Users/pushp/Desktop/CreatorOS/reports/architecture_recommendation.md)
