# NVIDIA TensorFlow container from the NGC catalog, pulled at build time under NVIDIA's license terms
# https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tensorflow
FROM nvcr.io/nvidia/tensorflow:25.02-tf2-py3

RUN pip install --no-cache-dir \
        aeon==1.3.0 \
        keras==3.8.0 \
        numpy==1.26.4 \
        python-dotenv \
        pyarrow \
        matplotlib \
        seaborn \
        "pycatch22>=0.4.0,<0.5" \
        xgboost==2.1.3 \
    && pip cache purge

RUN pip install --no-cache-dir scikit-learn==1.8.0 numpy==1.26.4

WORKDIR /workspace/rsw-mtsc

ENV PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2
