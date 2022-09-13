# Dockerfile to create environment from nvidia cuda 11.6.0
FROM nvidia/cuda:11.6.0-runtime-ubuntu20.04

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
	pip

# Sets up the /app/ directory with the correct scripts
RUN mkdir -p /app
RUN mkdir -p /data
COPY pyproject.toml /app/
COPY poetry.lock /app/

# Sets up the environment
WORKDIR /app
ENV PYTHONPATH=${PYTHONPATH}:${PWD}
RUN export PIP_DEFAULT_TIMEOUT=300

# Installs the packages
RUN python3 -m pip install poetry
RUN poetry config virtualenvs.create false
RUN poetry install --no-interaction
RUN pip install torch --extra-index-url https://download.pytorch.org/whl/cu113

# Runs the a script in poetry
CMD ["python", "$@"]
