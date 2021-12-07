# Dockerfile to create python environment
FROM python:3.8.11

# Sets up the /app/ directory with the correct scripts
RUN mkdir -p /app/src
RUN mkdir -p /app/data
RUN mkdir -p /data
COPY pyproject.toml /app/
COPY poetry.lock /app/

# Sets up the environment
WORKDIR /app
ENV PYTHONPATH=${PYTHONPATH}:${PWD}

# Installs the packages
RUN python -m pip install poetry
RUN poetry config virtualenvs.create false
RUN poetry install --no-interaction

# Runs the a script in poetry
CMD ["cd", "/app;", "poetry", "run", "$@"]
