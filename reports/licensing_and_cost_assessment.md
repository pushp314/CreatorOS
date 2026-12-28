# Licensing, Commercial-Use & Operational Cost Assessment

**Assessment Date:** 2026-12-28  
**Disclaimer:** Engineering review of public licenses/pricing — **not formal legal advice**. Verify final terms before monetizing high-volume commercial SaaS.

> **Core Rule:** Free/open-source software ≠ free video generation. Compute, APIs, stock attribution, and bundled asset rights each carry distinct legal and cost obligations.

---

## 1. Software & Model License Matrix

| Component | License | Commercial Use | Copyleft / Key Restriction | Risk Rating |
|---|---|---|---|---|
| **MoneyPrinterTurbo** (code) | **MIT** | Yes | Preserve copyright notice | **Low** |
| **MoneyPrinterTurbo `resource/songs/`** | **UNCLEAR / RISK** | **NO — Do not use** | `README-en.md:662` explicitly warns: *"includes some default music from YouTube videos. If there are copyright issues, please delete them."* | **CRITICAL** |
| **MoneyPrinterTurbo `resource/fonts/`** | **MIXED / UNCLEAR** | Only `NotoSansDevanagari` (`OFL`) verified | Contains `MicrosoftYaHei*.ttc`, `STHeiti*.ttc` (system/proprietary names), `UTM Kabel KT.ttf`, `BeVietnamPro`, `Charm` **with no accompanying license files** in repo (only `NotoSansDevanagari-OFL.txt` exists) | **HIGH** |
| **MoviePy v2** | **MIT** | Yes | Preserve notice | **Low** |
| **ComfyUI** | **GPL-3.0** | Yes | If you modify & distribute ComfyUI itself, modifications must be GPL-3.0. Calling unmodified ComfyUI via HTTP API keeps client separate | **Medium** (managed via API boundary) |
| **Remotion** | **Remotion License** | Yes | **Free** for individuals & teams `<=3` people; **`$100/mo` minimum** (`$25/seat` or `$0.01/render`) for companies with `4+` people | **Low** now / **Medium** at scale |
| **n8n** | **Sustainable Use License (SUL)** | Internal / backend / agency OK | **Cannot** let external end-users build/edit workflows or resell hosted n8n | **Medium** (safe for internal CreatorOS ops) |
| **Qwen3-TTS (0.6B / 1.7B)** | **Apache 2.0** | Yes | Preserve Apache notice; do not clone real voices without consent | **Low** |
| **Kokoro-82M** | **Apache 2.0** | Yes | Preserve notice | **Low** |
| **faster-whisper / CTranslate2 / Whisper** | **MIT** | Yes | Preserve notice | **Low** |
| **Wan 2.2 TI2V-5B** | **Apache 2.0** | Yes | Preserve notice | **Low** |
| **`edge-tts` (MPT default!)** | GPLv3 (wrapper code) + **Microsoft Consumer ToS** | **HIGH RISK / UNAUTHORIZED** | Unofficial reverse-engineered wrapper for Edge Read Aloud; **no SLA, no commercial license**, subject to breakage or IP blocking. Paid **Azure AI Speech** is Microsoft's authorized commercial path | **CRITICAL** — **disable as default!** |

---

## 2. Stock Media & Third-Party API Terms

| Provider | Free Tier / Cost | Rate Limits | Attribution | Commercial Restrictions |
|---|---|---|---|---|
| **Pexels API** | **Free** (no paid tier) | `200 req/hr`, `20,000 req/mo` | **Strictly required** in API-driven apps (credit Pexels & photographer) | Allowed; cannot build competing stock/wallpaper app or resell unaltered standalone |
| **Pixabay API** | **Free** (no paid tier) | `~100 req/min` | Optional (appreciated) | Allowed; must cache locally (no hotlinking spam); no standalone resale |
| **LLM Scripts (Ollama local vs API)** | Local Ollama: `$0` API cost (RAM contention on 16 GB Mac); Cloud APIs: metered | Hardware or plan dependent | None | Note: CreatorOS scripts can also be passed in directly without paying for LLM calls |
| **MPT Sponsor AI Video APIs** (`metaso`, `ofox`, `wavespeed`, `useapi`, etc.) | **Paid per-clip/credit** | Plan dependent | Varies | **Avoid by default** per Memo ("no mandatory paid AI APIs") |

---

## 3. Infrastructure & GPU Operational Cost Estimates

*Note: Indicative 2026 published on-demand/serverless rates — actual spend depends on region, retries, cold starts, and scene acceptance rate.*

### A. Fixed Baseline (Already Planned / Owned)
| Tier | Hardware | Incremental Monthly Cost | What Runs Here |
|---|---|---|---|
| Dev / Prototype | MacBook Air M4 (16 GB) | **$0** (owned) | Kokoro-82M, Qwen3-TTS 0.6B (test), `faster-whisper`, FFmpeg, Pillow |
| Prod VPS | Hostinger KVM-8 (`8 vCPU / 32 GB RAM / 400 GB NVMe`) | Existing VPS plan | CreatorOS API, `video_project.py` FFmpeg, Kokoro-82M, `faster-whisper` `small.en`, n8n |

### B. Optional On-Demand Cloud GPU Costs (M5 Wan 2.2 or Qwen3-TTS 1.7B Burst)

| Provider | GPU (VRAM) | Hourly / Effective Rate | Best Use Case |
|---|---|---|---|
| **RunPod** | RTX 4090 (24 GB) | `~$0.34/hr` (Community) – `$0.89/hr` (Secure) | Wan 2.2 TI2V-5B (offload), Qwen3-TTS 1.7B batch |
| **RunPod** | L4 (24 GB) | `~$0.44/hr` – `$0.79/hr` | Qwen3-TTS 1.7B serverless, light inference |
| **RunPod** | A100 (80 GB) | `~$1.19/hr` (PCIe Community) – `$1.79/hr` (Secure) | Wan 2.2 TI2V-5B without offload (fast) |
| **Modal** | L4 (24 GB) | `~$0.74–$0.80/hr` effective (per-second billing) | Scale-to-zero Qwen3-TTS 1.7B endpoint |
| **Modal** | A100 (80 GB) | `~$2.50–$2.69/hr` effective (per-second billing) | Scale-to-zero Wan 2.2 bursts |
| **Vast.ai** | RTX 4090 (24 GB) | `~$0.45–$0.48/hr` median (spot as low as `$0.07–$0.35`) | Lowest-cost M5 benchmarks (variable host reliability) |

### C. Cost-Per-Video Sanity Check (30-Second Vertical Short)
- **Programmatic Mode (Kokoro-82M + Pillow/Stock + FFmpeg on KVM-8):** **`~$0.00` incremental AI/API cost** (pure electricity/existing VPS amortized cost).
- **Upgraded Voice Mode (Qwen3-TTS 1.7B on Modal L4, ~15–45s active compute incl. cold overhead amortized):** **pennies per video** (exact figure to be benchmarked before committing).
- **AI Video Mode (Wan 2.2 TI2V-5B, e.g., 5–6 clips × ~1–3 min + retries on RTX 4090/A100):** **roughly `$0.10–$0.80+` per *accepted* 30s video**, heavily sensitive to retry rate and idle pod time. This is why `Memo.md` rightly excludes Wan 2.2 from the initial production pipeline!

---

## 4. Mandatory Compliance Rules for CreatorOS
1. **Disable `edge-tts` (`azure-tts-v1`)** in CreatorOS configs — never publish monetized videos using it.
2. **Never use `MoneyPrinterTurbo/resource/songs/`** — maintain a separate CreatorOS `assets/audio/` folder containing only verified royalty-free / original tracks with saved license receipts.
3. **Replace MPT fonts with verified SIL OFL / Apache 2.0 fonts** (e.g., Inter, JetBrains Mono, Noto Sans, Montserrat) and store license files alongside them.
4. **Preserve Pexels attribution** if Pexels API is used (or prefer Pixabay / original / user-owned visuals).
5. **Keep ComfyUI unmodified** behind its HTTP API boundary if CreatorOS ever ships closed-source.
6. **Track headcount against Remotion's 3-person threshold** before adopting Remotion.
