FROM apache/airflow:slim-2.10.5-python3.11

# libgomp1 нужен lightgbm; /mlflow создаём заранее, чтобы именованный volume
# унаследовал владельца airflow, иначе mlflow server не сможет писать в него
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /mlflow && chown airflow:root /mlflow
USER airflow

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# в контейнере нет git, и mlflow пишет длинное предупреждение на каждый run
ENV GIT_PYTHON_REFRESH=quiet
