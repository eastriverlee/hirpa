# RunPod Serverless Setup

Migration target from Modal. Same pay-per-second model, ~60% of the
price on our GPU tier.

## 1. RunPod account

1. Create account at https://runpod.io.
2. Settings → Billing → **Spending cap = $20/month** (safety).
3. Settings → API keys → **create key**, copy value.
4. Save locally:
   ```bash
   echo 'export RUNPOD_API_KEY=rpa-...' >> ~/.zshrc
   source ~/.zshrc
   ```

## 2. Network Volume (shared checkpoint storage)

1. Storage → Network Volumes → **Create**.
2. Size: **50 GB**. Region: pick the closest to the GPU datacenter
   you plan to use (e.g. EU-RO-1 or US-CA-1).
3. Cost: ~$0.05/GB/month ≈ $2.50/month just to hold the volume (this
   persists even when endpoints are stopped).
4. Note the **Volume ID**. You will attach it to each endpoint.

## 3. No Docker build needed (recommended path)

The **simpler** approach: use RunPod's pre-built PyTorch image +
override the container start command to fetch our code at runtime.
No local Docker install, no Docker Hub, no cross-arch build — just
git-clone-on-startup.

When you create an endpoint in step 5, set:
- **Docker Image**:
  `runpod/pytorch:2.4.0-py3.11-cuda12.1.1-devel-ubuntu22.04`
- **Container Start Command**:
  ```
  bash -c "curl -sfL https://gitlab.com/eastriver/hirpa/-/raw/main/scripts/runpod/container_init.sh | bash"
  ```

That init script clones this repo, pip-installs the small deps the
base image is missing (`runpod`, `safetensors`), and exec's the
handler. Cold-start overhead: ~20 s extra (git clone + pip install),
one-time per worker. Warm workers reuse the clone.

### Why this is elegant vs a custom image
- Zero local Docker dependency
- Always pulls the current `main` commit → no "image is stale"
- No Docker Hub account / ARM-vs-x86 headache
- 5-line init script vs a Dockerfile + build/push pipeline

### If you ever need a custom image (optional)
`Dockerfile` + `scripts/runpod/build_and_push.sh` are kept in the
repo for the case where (a) the init-script cold-start hurts or
(b) you want private deps baked in. Ignore them unless needed.

## 5. Create endpoints (one per GPU tier)

RunPod dashboard → Serverless → **New Endpoint**.

Settings for **small** endpoint (Phase 1 continuation, smoke tests):
- Name: `hirpa-small`
- Docker image: `runpod/pytorch:2.4.0-py3.11-cuda12.1.1-devel-ubuntu22.04`
- Container Start Command: see §3 (the curl | bash one-liner)
- GPU: RTX 3090 ($0.68/hr flex)
- Container disk: 20 GB
- **Attach network volume** at `/runpod-volume`
- Max workers: 1 (we only run one job at a time)
- Idle timeout: 5 seconds
- Execution timeout: 3600 s (increase to 21600 for long training)
- Note the **Endpoint ID**, save in `~/.zshrc`:
  ```bash
  export RUNPOD_ENDPOINT_SMALL=...
  ```

Settings for **large** endpoint (Phase 2 GAN, bigger models):
- Name: `hirpa-large`
- Same image
- GPU: RTX 5090 ($1.58/hr flex) — or A6000 if 48 GB needed
- Rest same as small
- Save as `RUNPOD_ENDPOINT_LARGE`.

## 6. Seed the volume with corpus + checkpoints

RunPod UI doesn't let you upload large files easily. Options:

**a) Pod-based transfer (recommended).** Launch a temporary GPU Pod
(not Serverless) with the same network volume attached, SSH in, use
`scp` / `rsync` from local:

```bash
# From your Mac:
rsync -avz data/mixed/phase1_v2.txt \
    runpod:/runpod-volume/corpus/phase1_v2.txt
rsync -avz /local/modal-downloaded/phase1_fractal_fix3 \
    runpod:/runpod-volume/phase1_fractal_fix3
```

Stop the Pod as soon as transfer is done.

**b) Re-download TinyStories inside an endpoint call.** If we don't
need the old Modal checkpoints, a simple train job with `fresh_start`
will recreate the corpus via the downloader script on first run.

## 7. Run your first job

```bash
export RUNPOD_ENDPOINT_ID=$RUNPOD_ENDPOINT_SMALL

# Smoke test: eval a known checkpoint (after step 6a transfer)
python scripts/runpod/run.py eval \
    --checkpoint-subdir phase1_fractal_fix3/scratch/final \
    --corpus-in-volume corpus/phase1_v2.txt

# Fire-and-forget training run
python scripts/runpod/run.py train --detach \
    --corpus-in-volume corpus/phase1_v2.txt \
    --run-subdir phase2_smoke \
    --max-steps 1000 --learning-rate 3e-5 \
    --separate-outer-inner --fresh-start
# Returns a job ID; poll with:
python scripts/runpod/run.py status <job_id>
```

## 8. Budget and cap arithmetic

Per-hour (Flex, as of 2026-04):
- RTX 3090: $0.68
- RTX 5090: $1.58
- A6000:    $1.22
- A100 80G: $2.74

Plus ~$2.50/month for the 50 GB Network Volume (persistent).

Typical Phase 2 project arc:
- 20-30 h on 3090 for Phase 1 continuation + smokes: $14-20
- 50-75 h on 5090 for Phase 2 main training:        $79-119
- Volume: $5-10 over 2-3 months
- **Total: ~$100-150** vs ~$280-330 on Modal for the same time.

Top up in tranches of $20-30 at a time; the spending cap stops
accidental overruns.

## 9. Observability

- RunPod dashboard shows: queue depth, active workers, recent jobs,
  per-job logs, GPU utilization.
- `scripts/runpod/run.py status <job_id>` returns the handler's
  return value (train/eval output) once the job completes.
- For mid-job log streaming: RunPod doesn't expose that over HTTP
  yet; use the dashboard's log viewer, or add print-to-volume
  statements to your script.

## 10. Teardown / pause

- Endpoints don't bill when no jobs are running (idle timeout 5 s
  drains workers).
- To fully stop billing on the network volume, you must delete it —
  which deletes checkpoints too. Keep it unless you're taking a
  month+ break.
- Image in Docker Hub costs $0 (public repo).
