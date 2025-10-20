# Use official Python image
FROM python:3.10-slim

# Set work directory
WORKDIR /app

# Copy requirements and install
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Download spaCy English model
RUN python -m spacy download en_core_web_sm

# Download NLTK data
RUN python -m nltk.downloader wordnet punkt averaged_perceptron_tagger omw-1.4 punkt_tab averaged_perceptron_tagger_eng

# Download TextBlob corpora
RUN python -m textblob.download_corpora


RUN python -c "from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline; AutoTokenizer.from_pretrained('prithivida/grammar_error_correcter_v1'); AutoModelForSeq2SeqLM.from_pretrained('prithivida/grammar_error_correcter_v1'); pipeline('ner', model='dbmdz/bert-large-cased-finetuned-conll03-english')"

# Copy app code
COPY . .

# Expose port for Uvicorn
EXPOSE 8000

# Start FastAPI app with Uvicorn
CMD ["uvicorn", "app:humaniser_optiso", "--host", "0.0.0.0", "--port", "8000"]
