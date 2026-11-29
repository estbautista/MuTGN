FROM python:3.15.2-slim-trixie

WORKDIR /app

COPY requirements-reconstructed.txt .

RUN python -m pip install --no-cache-dir -r requirements-reconstructed.txt

COPY . .

RUN python -m pip check

CMD ["bash"]
