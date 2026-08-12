# Financial take-home answer service
# Reads BOOK_PATH and MARKET_PATH from the environment (mounted as volumes in
# the grading compose; do NOT COPY data into the image).
# The only network route out is the LLM gateway at LLM_BASE_URL.
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY finance_agent/ ./finance_agent/

ENV PORT=8080
EXPOSE 8080

# OpenAIChat must be pointed at LLM_BASE_URL, not at any provider directly.
# The grading network has no other route out.
CMD ["python", "-m", "finance_agent"]
