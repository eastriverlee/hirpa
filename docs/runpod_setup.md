# RunPod Serverless Setup — Raw Docker (US region)

We used Flash first. Flash is elegant but **forces EU-RO-1**, which
has chronic 3090/A5000 inventory pressure. 32 min queue waits were
the norm. Pivoted to raw Docker + a US datacenter where the same
GPUs are plentiful.

The pre-built image is already on Docker Hub:
`eastriverlee/hirpa-runpod:latest`.

## 1. Account prerequisites

Same as before. API key in Keychain:

```bash
security add-generic-password -a "$USER" -s "runpod-api-key" -w
# paste token at prompt

echo 'export RUNPOD_API_KEY=$(security find-generic-password \
    -a "$USER" -s "runpod-api-key" -w 2>/dev/null)' >> ~/.zshrc
```

Spending cap $20/mo in RunPod Billing settings.

## 2. Network Volume (pick a US region)

Storage → **+ New Network Volume**:
- Name: `hirpa-checkpoints`
- Size: **50 GB**
- **Datacenter: US-OR-1** (or US-CA-1 / US-TX-1 — whichever has
  RTX 3090 listed under "Available GPUs")
- Note the **Volume ID**. Save in `~/.zshrc`:
  ```bash
  export RUNPOD_VOLUME_ID=<volume_id>
  ```

## 3. Create the Serverless endpoint

Serverless → **Deploy** → **Custom endpoint** (not Flash).

| Field | Value |
|---|---|
| Endpoint name | `hirpa` |
| **Docker image** | `eastriverlee/hirpa-runpod:latest` |
| Container start command | (leave blank — image's `CMD` runs `handler.py`) |
| Worker count (max) | 1 |
| Idle timeout | 60 s |
| Execution timeout | 21600 s (6 h — covers 10K-step training) |
| FlashBoot | On |
| **GPU type selection** | Check: RTX 3090, A5000, L4, RTX 5090 |
| Container disk | 20 GB |
| **Network Volume** | Attach `hirpa-checkpoints` |
| Region filter | pick US region matching the volume |

Deploy. Note the **Endpoint ID**.

## 4. Save endpoint ID

```bash
echo 'export RUNPOD_ENDPOINT_ID=<endpoint_id>' >> ~/.zshrc
```

## 5. Seed the volume with corpus

The Docker image contains our `scripts/runpod/handler.py` which
supports actions train / eval / sample / warm_start / d_sanity.
**It does not yet have a seed action** — but we can trigger corpus
generation via a first training launch with `fresh_start=True`
(the training script calls `download_real_corpora.py` itself on
first run when corpus is missing).

Alternative: launch a temporary RunPod Pod (not Serverless) with the
same volume attached, `docker exec` or SSH in, run
`scripts/build_openrouter_corpus.py` from inside. Stop the Pod
immediately after.

## 6. First smoke — eval dummy

```bash
python scripts/runpod/run.py eval \
    --checkpoint-subdir phase1_fractal_fix3/scratch/final \
    --corpus-in-volume corpus/phase1_v2.txt
```

`scripts/runpod/run.py` POSTs to the endpoint's `/runsync` with a
payload matching `handler.py`'s action dispatch.

## 7. Training

```bash
python scripts/runpod/run.py train --detach \
    --corpus-in-volume corpus/phase1_v2.txt \
    --run-subdir phase2_smoke \
    --max-steps 10000 --learning-rate 3e-5 \
    --separate-outer-inner --fresh-start

# Returns a job id. Poll:
python scripts/runpod/run.py status <job_id>
```

## 8. Budget

US-region flex pricing (approximate):
- RTX 3090: $0.30-0.44/hr (community, preemption risk) or
            $0.50-0.68/hr (secure)
- A5000 / L4: similar
- RTX 5090: $1.10-1.58/hr
- A6000 (48 GB): $0.88-1.22/hr
- A100 80 GB: $1.80-2.74/hr

10K-step training ≈ 1.5 h: ~$1.00 with 3090 community, ~$1.65
secure. Volume: $2.50/mo.

## 9. Rebuilding the image when we change code

The image has our code baked in (not pulled at runtime). Whenever
you change anything under `src/` or `scripts/`, rebuild:

```bash
export DOCKER_USER=eastriverlee
bash scripts/runpod/build_and_push.sh
```

The existing endpoint picks up the new `:latest` on the next cold
start (or force reload via dashboard).

## 10. Teardown

To stop billing entirely:
- Endpoint: delete from Serverless dashboard.
- Volume: delete from Storage (loses checkpoints).
- Image on Docker Hub: keep (free).

To pause without losing state: set endpoint Max Workers to 0 (no
new jobs get served); volume keeps charging $2.50/mo.

## 11. Why we dropped Flash

Flash = nice decorator-based Python SDK but:
- Hard-codes EU-RO-1 datacenter
- 30-45 min queue waits observed for 3090 in EU-RO-1
- Auto-scan of all project .py files chokes on non-Flash scripts

We kept Flash wiring (`flash_app/` directory, `.flash/` build
artifacts) in the repo for reference but undeployed the endpoints
and switched to this setup.
