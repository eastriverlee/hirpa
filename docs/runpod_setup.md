# RunPod Serverless Setup via Flash

Flash (Runpod's Python SDK) is the elegant path — Modal-like
decorator pattern, no Docker on the dev machine, no Dockerfile
maintenance. This replaces the older Docker-build workflow.

Flash serverless is currently restricted to **EU-RO-1** datacenter,
so any Network Volume we create must be in EU-RO-1 as well.

## 1. Account prerequisites

1. RunPod account at https://runpod.io.
2. Settings → Billing → **Spending cap = $20/month**.
3. Top up $15–20.

## 2. Authenticate Flash

```bash
pixi run -e train flash login
```

Opens your browser; signs in and drops the API key at
`~/.runpod/...`. You can alternatively keep the key in macOS Keychain
and export it per-session:

```bash
export RUNPOD_API_KEY=$(security find-generic-password \
    -a "$USER" -s "runpod-api-key" -w)
```

## 3. Network Volume (EU-RO-1)

Storage → Network Volumes → **+ New**.
- Name: `hirpa-checkpoints`
- Size: **50 GB**
- **Datacenter: EU-RO-1** (must match where Flash deploys)
- Grab the **volume ID** after creation.

Set it in the shell so `scripts/flash/worker.py` picks it up:

```bash
export RUNPOD_VOLUME_ID=vol_xxxxxxxxxxxxx
```

Or add it to a project-root `.env` (Flash reads that automatically).

## 4. Deploy the endpoints

```bash
# One-off: package + upload + register endpoints in the console
pixi run -e train flash build --exclude torch,torchvision,torchaudio
pixi run -e train flash deploy
```

`flash deploy` registers one endpoint per `@Endpoint(...)` in
`scripts/flash/worker.py`:
- `hirpa-train` — GPU training loop
- `hirpa-eval` — compute PPL on a checkpoint
- `hirpa-sample` — generate text from a checkpoint
- `hirpa-warm-start` — CPU-only; copy one snapshot to another
- `hirpa-d-sanity` — Phase 2 discriminator sanity check

All GPU endpoints default to RTX 3090 ($0.68/hr flex) via
`GpuType.NVIDIA_GEFORCE_RTX_3090`. Change in `worker.py` when we
want to bump to 5090/A6000 for Phase 2.

`--exclude torch,torchvision,torchaudio` keeps the deploy package
under Flash's 500 MB limit since the RunPod base images already
include them.

## 5. Seed the volume with the corpus

The quickest path: add a one-shot endpoint that downloads the corpus
on the worker via `scripts/download_real_corpora.py` +
`scripts/build_openrouter_corpus.py`. Or use a temporary RunPod Pod
(not Flash) attached to the same volume and `rsync` from the Mac.

Either way, the result is `/runpod-volume/corpus/phase1_v2.txt`
accessible from every endpoint.

## 6. First smoke test

```bash
pixi run -e train python scripts/flash/client.py eval \
    --checkpoint-subdir phase1_fractal_fix3/scratch/final \
    --corpus-in-volume corpus/phase1_v2.txt
```

Expected: JSON result with `"ppl": ~3.69` (matches what Modal
showed before migration).

## 7. Subsequent workflows

Train, sample, d-sanity — all the same pattern:

```bash
# Training, fresh start
python scripts/flash/client.py train \
    --corpus-in-volume corpus/phase1_v2.txt \
    --run-subdir phase2_smoke \
    --max-steps 10000 --learning-rate 3e-5 \
    --separate-outer-inner --fresh-start

# Sample
python scripts/flash/client.py sample \
    --checkpoint-subdir phase1_fractal_fix3/scratch/final \
    --prompt "Once upon a time" --temperature 0.7 --top-k 30

# D-only sanity
python scripts/flash/client.py d_sanity \
    --checkpoint-subdir phase1_fractal_fix3/scratch/final \
    --corpus-in-volume corpus/phase1_v2.txt
```

## 8. When you want to stop

```bash
flash undeploy
```

Removes the endpoints from the RunPod console. The Network Volume
stays (and keeps costing ~$2.50/month per 50 GB) — delete that
separately in Storage if you want zero charges.

## 9. Budget

| Item | Cost |
|---|---|
| RTX 3090 Flex | $0.68/hr |
| RTX 5090 Flex | $1.58/hr |
| A6000 Flex | $1.22/hr |
| Network volume | $0.05/GB/mo × 50 GB = **$2.50/mo** |
| Idle workers | $0 (endpoints scale to zero) |

Spending cap keeps accidents bounded.

## 10. Fallback: custom Docker image

If Flash ever falls short (private deps, lower cold start), the
`Dockerfile` + `scripts/runpod/build_and_push.sh` in this repo still
work. Point a manually-created serverless endpoint at the built
image (`eastriverlee/hirpa-runpod:latest`).
