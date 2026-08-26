FROM --platform=linux/amd64 pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime AS bite2text_algorithm_amd64

ENV PYTHONUNBUFFERED=1
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
LABEL gc_upload_version="2026-08-06-b2t-mid-pipeline"

RUN groupadd -r user && useradd -m --no-log-init -r -g user user
USER user
WORKDIR /opt/app

COPY --chown=user:user requirements.txt /opt/app/
RUN python -m pip install --user --no-cache-dir --no-color --requirement /opt/app/requirements.txt

COPY --chown=user:user baselines.json /opt/app/
COPY --chown=user:user report_bank.json /opt/app/
COPY --chown=user:user report_bank_full.json /opt/app/
COPY --chown=user:user train_img_embeds_full.npz /opt/app/
COPY --chown=user:user train_geom_full.json /opt/app/
COPY --chown=user:user train_img_embeds.npz /opt/app/
COPY --chown=user:user train_geom.json /opt/app/
COPY --chown=user:user geom_stats.json /opt/app/
COPY --chown=user:user dinov2 /opt/app/dinov2
COPY --chown=user:user inference.py /opt/app/

ENTRYPOINT ["python", "inference.py"]


