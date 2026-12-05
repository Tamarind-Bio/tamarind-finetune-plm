# Public base image. torch 2.4.1 + cu121 matches the built-in tool's pinned stack.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

# Dependency pins mirror the built-in plm-finetune image (cluster-infra Dockerfiles/plm-finetune.Dockerfile): the code uses
# Trainer(processing_class=...) (transformers 4.46+) and Accelerate 1.x, which move together with torch 2.4.
# The SDK is a pinned commit of the public repo: PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter.
RUN pip install --no-cache-dir \
    "numpy<2" \
    transformers==4.46.2 \
    tokenizers==0.20.3 \
    huggingface-hub==0.26.2 \
    peft==0.13.2 \
    accelerate==1.1.1 \
    datasets==3.1.0 \
    pyarrow==18.1.0 \
    sentencepiece==0.2.0 \
    scipy "scikit-learn==1.5.2" pandas tqdm \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz

# The runtime has no network, and uploaded source replaces /app: bake the base models OUTSIDE /app, then go offline.
ENV HF_HOME=/opt/hf
COPY bake_models.py /opt/bake_models.py
RUN python /opt/bake_models.py
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

WORKDIR /app
COPY . /app
