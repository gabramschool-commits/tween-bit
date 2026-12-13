# Container for the Tween-Bit web app, used by Hugging Face Spaces (Docker SDK).
# Works with any Docker host too:
#   docker build -t tween-bit . && docker run -p 8501:8501 tween-bit   ->  http://localhost:8501
FROM python:3.12-slim

# Hugging Face runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR $HOME/app

# dependencies first (cached between rebuilds)
COPY --chown=user app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r app/requirements.txt

# code, demo sprites and model weights
COPY --chown=user tweenbit tweenbit
COPY --chown=user app app
COPY --chown=user models models
COPY --chown=user .streamlit .streamlit

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
# XSRF protection must be off inside the Hugging Face iframe or file uploads fail with a 403
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--server.enableXsrfProtection=false"]
