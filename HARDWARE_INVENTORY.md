# Hardware and local inference verification

Inventory captured 2026-11-30 on the workstation running this checkout. Windows CIM and `systeminfo` access were unavailable, so values were collected from Windows registry, Win32 memory APIs, PnP device enumeration, and volume information.

## Workstation

| Component | Detected value |
|---|---|
| Manufacturer and model | Lenovo ThinkPad E580, machine type 20KTS2H000 |
| Mainboard | Lenovo 20KTS2H000, version SDK0J40697 WIN |
| Processor | Intel Core i3-8130U @ 2.20 GHz, 2 cores / 4 logical processors |
| Installed memory | 8 GiB (7.86 GiB visible to Windows) |
| Available memory during capture | 1.54 GiB (80% memory load) |
| Graphics | Intel UHD Graphics 620 integrated graphics; no discrete GPU detected |
| Internal storage | Samsung MZ7LN256HAJQ-000L7 SSD, nominal 256 GB |
| C: volume | NTFS, 237.4 GiB total, 67.8 GiB free during capture |
| Operating system | Windows 10 Pro reported by registry, version 26H2, build 26300.10075, x64 |
| BIOS | Lenovo R0PET63W (1.40), dated 2020-01-03 |

The USB disk devices reported by PnP were disconnected and are not included as available storage. Graphics memory is shared with system RAM.

## Ollama verification

- Ollama version endpoint: `0.40.19` at `http://127.0.0.1:11434/api/version`.
- Model found by `/api/tags`: `qwen3-trading:latest`, Qwen3 4B Instruct 2507, GGUF `Q4_K_M`, 2,497,281,138 bytes in Ollama storage.
- Inference endpoint: `/api/generate`, non-streaming; prompt `Reply with the single word READY.`; `num_ctx=256`, `num_predict=12`, temperature `0`, unload after request.
- Result: `READY`, completed successfully in 26.54 seconds; model load took 23.27 seconds.
- The existing local model uses a 4,096-token context in `Modelfile`. The successful smoke check used 256 tokens to reduce memory pressure. Only 1.54 GiB was free before inference, so memory pressure and CPU latency are practical limits on this 8 GiB integrated-graphics machine.

This is a connectivity/smoke check, not a performance benchmark. No trading data was sent to the model.

### Recheck on 2026-12-01

- Rebuilt `qwen3-trading:latest` from the repository `Modelfile`; Ollama reused the existing GGUF layer with SHA-256 `2fde00ce69dd4899c70d020845e2638353015bba0fdf161b3eb965f2bca4464e`.
- `http://127.0.0.1:11434/api/version` responded with Ollama `0.40.19`. `/api/tags` confirmed `qwen3-trading:latest`, Qwen3, 4.0B parameters, and Q4_K_M quantization.
- The project Python verifier passed both service/model health checks and a synthetic `NO_TRADE` explanation request. It returned a non-empty explanation; no market data was sent.
- The model's purpose is unchanged: it explains an already computed decision and cannot change the action or bypass risk controls.
