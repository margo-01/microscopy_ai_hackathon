# CPU image that writes the JARVIS-Leaderboard AtomGen files for the c2db STEM test split.
#   docker build -t symmetrystem .
#   docker run --rm -v "$PWD/submissions:/app/submissions" symmetrystem
# Needs network access to Hugging Face to stream the test split. The trained
# classifiers and structural library in artifacts/ must exist before building
# (see run.sh).
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -e . \
    && pip install --no-cache-dir --no-deps atomvision==2023.5.6 jarvis-tools==2026.6.12
COPY scripts ./scripts
COPY artifacts ./artifacts
COPY reports/splits ./reports/splits
COPY run.sh ./
CMD ["bash", "run.sh"]
