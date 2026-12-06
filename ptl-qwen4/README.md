# Qwen4-35B-A3B on Panther Lake (Arc B390, SYCL): 62 tok/s with the DFlash2 drafter

This branch runs Qwen4-35B-A3B at about 62 tokens/s decode on a Panther Lake laptop GPU with the Agents4PLC accuracy of the original model kept. It is a test branch for colleagues, not an upstream submission.

## Result (IMU-LAB1-PTL96GB, Core Ultra X7 358H, 64 GB LPDDR5X-7200, 6 Dec 2026)

Agents4PLC, 117 tasks, prompt v3, thinking off, temperature 0, up to 3 repair rounds.

| Setup | Strict pass | Compiled first / final | Decode tok/s | Prefill tok/s | s / task |
|---|---|---|---|---|---|
| Original UD-Q4_K_M, MTP drafter (two runs) | 91, 91 | 103 / 117 | 40.2 | 407 | 13.8 |
| Q6_K variant, MTP drafter | 95 | 100 / 117 | 44.6 | 414 | 12.3 |
| **Q6_K variant, DFlash2 drafter (this setup)** | **95 (81.2 %)** | 101 / 117 | **62.3** | 425 | 9.1 |
| For comparison: Qwen3.8 Flash-Next Q2_0, MTP | 85 | 110 / 114 | 57.6 | 169 | 13.1 |

Decode and prefill are server totals over the whole run. Each row is one run unless noted; the run-to-run spread is a few tasks. The DFlash2 run fails 1 of the 89 tasks that both original runs passed and passes 4 of the 24 both failed. Draft acceptance was 0.89.

## What is in the branch

- Upstream llama.cpp master of 5 Dec 2026 (`fac2b1567`).
- Upstream PR #33695 (DFlash2 support for Qwen4-35B-A3B, open at the time of writing), merged in.
- Our SYCL changes for Panther Lake, all behind environment switches that default to off: one-token expert path for the 2-8 verify rows (`GGML_SYCL_MMID_SMALL_BATCH`), XMX mat-vec for verify rows on Xe3 (`GGML_SYCL_XMX_PTL`), direct-IO model load through a bounce buffer (`LLAMA_DIO_BOUNCE`), bf16 math for oneDNN prefill (`GGML_SYCL_DNNL_FPMATH`), and the Q2_0 expert kernels used by Flash-Next (not used by Qwen4).
- Diagnostics, off by default: `GGML_SYCL_OP_TIME=1` (wall time per graph node, dump with `touch /dev/shm/ggml_optime_dump`), `GGML_SYCL_DUMP_IDS=<file>`.
- `ptl-qwen4/`: `build.sh`, `make_model.sh` + `requant_dense.py`, `run_server.sh`.

## Files to download

| File | Source | Size |
|---|---|---|
| `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, `-00002-of-00002.gguf` | `unsloth/Qwen4-35B-A3B-GGUF` | 23.7 + 11.5 GB |
| `dflash2-Qwen4-35B-A3B-BF16.gguf` | `linsonkurian/Qwen4-35B-A3B-Dflash2-GGUF` (RadixArk DFlash2 drafter) | 0.8 GB |

sha256 of the drafter file we used: `33a8191b14f7c9160c94246b6c59203a2974bfc91dd64c3eb282af656e614603`.

## Steps

```bash
# 1. build (oneAPI 2026.1, compute runtime 26.31)
ptl-qwen4/build.sh

# 2. make the Q6_K variant (about 23 GB, 10-15 minutes; the original files are not changed)
ptl-qwen4/make_model.sh /path/to/Qwen4-35B-A3B /path/to/Qwen4-35B-A3B_dQ6_Ko

# 3. run (OpenAI-compatible endpoint on 127.0.0.1:8617)
MODEL_DIR=/path/to/Qwen4-35B-A3B_dQ6_Ko DRAFT=/path/to/dflash2-Qwen4-35B-A3B-BF16.gguf ptl-qwen4/run_server.sh
```

`make_model.sh` re-stores the 410 8-bit block matrices and the output layer as Q6_K (2.2 GB of tensors); experts, embeddings and the n-gram table are copied unchanged. On this machine those 8-bit matrices were 37-49 % of the decode time.

## Settings that matter

- Drafter: `--spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-p-min 0.6`. Short check: thresholds 0.4-0.6 gave 60-61 tok/s, 0.2 gave 57, draft length 5 gave 55, 3 gave 49.
- The server is pinned to the P-cores (`taskset -c 0-3`); unpinned launches were much slower and less repeatable.
- Wait 30 s between stopping one server and starting the next.
- Use the performance power profile and mains power.

## What did not work

- The same 8-bit matrices at Q5_K: faster still (+13 %) but 85/117, a real loss (6 of 89 stable passes lost).
- The MTP drafter beyond 3 drafted tokens: acceptance falls too fast (0.75 at 5).
- OpenVINO int4 build of the same model (GenAI nightly 2027.0.0): 82/117 at 46.7 tok/s.

## Limits of this result

- One Agents4PLC run with DFlash2, Structured Text only; Ladder and HMI tasks are not measured.
- Reports in PR #33695 say DFlash2 is weaker than MTP on prose and on very long contexts (50-100k tokens); only short PLC prompts were measured here.
- Measured on one machine. PR #33695 is not merged upstream and may still change.

## Thinking on (agents such as opencode)

Start with `THINK=1`. Qwen4's chat template accepts the reasoning levels `xhigh`, `high`, `low` and `off`; clients that send
`medium` got an HTTP 500 ("Unexpected reasoning effort medium"). `run_server.sh` therefore loads `chat_template_medium.jinja`,
a copy of the model's template that treats `medium` as `low`.

Measured on 6 Dec with opencode (mcpbench, guidance quickstart-lean, 3 repeats, temperature 1.0):

| Reasoning level | Checks | Attempts fully passed | Decode tok/s | Draft acceptance |
|---|---|---|---|---|
| low (sent as medium) | 91 / 99 | 10 / 15 | 33.3 | 0.69 |
| high | 94 / 99 | 12 / 15 | 33.2 | 0.70 |

With thinking on the speed is about 33 tok/s, not the 62 tok/s of the thinking-off benchmark: the drafter predicts reasoning
text poorly, and attention cost grows with the context (36 tok/s below 10k tokens, 30 above 30k). Other drafter settings,
the MTP drafter and the n-gram lookup drafters (`SPEC_TYPE=draft-dflash2,ngram-mod` etc.) did not improve this.
