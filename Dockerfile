# RunPod Serverless image for HIRPA training / eval / sample.
#
# Same workload that runs under Modal — we just package the deps +
# scripts into an image RunPod can spin up on demand. One image
# serves multiple actions; the handler in scripts/runpod/handler.py
# dispatches based on the job payload's "action" field.
#
# Build + push:
#   export DOCKER_USER=<your-dockerhub-username>
#   docker build -t $DOCKER_USER/hirpa-runpod:latest .
#   docker push $DOCKER_USER/hirpa-runpod:latest
#
# Then point a RunPod Serverless endpoint at that image tag.

FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

WORKDIR /app

RUN pip install --no-cache-dir \
    runpod==1.7.12 \
    safetensors==0.4.5 \
    numpy==1.26.4 \
    packaging==24.2

COPY . /app

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Default entry point = the dispatcher. RunPod Serverless launches
# one worker process that repeatedly calls handler(job) via the
# runpod.serverless.start loop inside this script.
CMD ["python", "/app/scripts/runpod/handler.py"]
