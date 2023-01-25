# Dockerfile to create python environment
FROM nvidia/cuda:11.7.1-cudnn8-runtime-ubuntu22.04

# Specifies container timezone for tzdata
ENV TZ=Europe/London
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

# Installs system packages
RUN apt update && apt install -y \
	pandoc \
	texlive-xetex \
	texlive-fonts-recommended \
	texlive-plain-generic \
	python3 \
	pip \
	liblapack-dev \
	libblas-dev \
	gfortran \
	r-base

# Sets up the /app/ directory with the correct scripts
RUN mkdir -p /app
RUN mkdir -p /data
COPY pyproject.toml /app/
COPY poetry.lock /app/

# Sets up the environment
WORKDIR /app
ENV PYTHONPATH=${PYTHONPATH}:${PWD}
RUN ln -s /bin/python3 /bin/python
RUN export PIP_DEFAULT_TIMEOUT=300

# Installs the packages
RUN pip install poetry
RUN poetry config virtualenvs.create false
RUN poetry lock --no-update
RUN poetry install --no-interaction

# Runs the a script in poetry
CMD ["python", "$@"]
