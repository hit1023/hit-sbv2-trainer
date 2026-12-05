# SBV2 が入っているイメージを土台にする（FastAPI と uvicorn は SBV2 の依存に含まれる）
ARG SBV2_IMAGE=sbv2:latest
FROM ${SBV2_IMAGE}
# 文字起こしを GPU で動かすための版。古い ctranslate2 は cuDNN 8 を要求し、
# cuDNN 9 のイメージでは "libcudnn_ops_infer.so.8" が無くて落ちる
ARG WHISPER_PACKAGES="ctranslate2==4.5.0 faster-whisper==1.1.1"
RUN pip install --no-cache-dir ${WHISPER_PACKAGES}
COPY main.py runner.py /opt/train-api/
WORKDIR /opt/train-api
ENTRYPOINT []
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
