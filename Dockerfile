# Placeholder - finalize during Feb 2-6 (software package week).
FROM pytorch/pytorch:latest
WORKDIR /app
COPY requirements.txt pyproject.toml ./
COPY src ./src
COPY app ./app
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .
EXPOSE 7860
CMD ["python", "app/app.py"]
