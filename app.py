import os
from dotenv import load_dotenv
import random, re, threading
import nltk, spacy, torch
from nltk.corpus import wordnet as wn
from nltk.wsd import lesk
from transformers import MarianMTModel, MarianTokenizer, GPT2LMHeadModel, GPT2TokenizerFast, AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from textblob import TextBlob
from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel

load_dotenv()
nltk.download('wordnet')
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('omw-1.4')
nlp = spacy.load("en_core_web_sm")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

en_fr_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-fr")
en_fr_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-fr").to(device)
fr_en_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-fr-en")
fr_en_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-fr-en").to(device)

gpt2_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
gpt2_tokenizer.pad_token = gpt2_tokenizer.eos_token
gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)

gc_tokenizer = AutoTokenizer.from_pretrained("prithivida/grammar_error_correcter_v1")
gc_model = AutoModelForSeq2SeqLM.from_pretrained("prithivida/grammar_error_correcter_v1").to(device)

ner_pipeline = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english")

FILLERS = ["you know", "like", "actually", "I mean", "sort of"]
CONTRACTIONS = {
    "do not": "don't", "cannot": "can't", "will not": "won't",
    "I am": "I'm", "you are": "you're", "they are": "they're",
    "we are": "we're", "is not": "isn't", "are not": "aren't",
    "it is": "it's"
}

def get_wordnet_pos(spacy_pos):
    if spacy_pos.startswith('N'): return wn.NOUN
    elif spacy_pos.startswith('V'): return wn.VERB
    elif spacy_pos.startswith('J'): return wn.ADJ
    elif spacy_pos.startswith('R'): return wn.ADV
    else: return None

def extract_entities(text: str):
    entities = ner_pipeline(text)
    return {e['word']: e['entity'] for e in entities}

def back_translate(text: str) -> str:
    batch = en_fr_tokenizer([text], return_tensors="pt", padding=True).to(device)
    translated = en_fr_model.generate(**batch)
    fr_text = en_fr_tokenizer.decode(translated[0], skip_special_tokens=True)
    batch_back = fr_en_tokenizer([fr_text], return_tensors="pt", padding=True).to(device)
    translated_back = fr_en_model.generate(**batch_back)
    return fr_en_tokenizer.decode(translated_back[0], skip_special_tokens=True)

def synonym_replace(text: str, n=0.3) -> str:
    doc = nlp(text)
    new_tokens = []
    for token in doc:
        if token.pos_ in ['NOUN','ADJ','VERB'] and random.random() < n and not token.like_num:
            sense = lesk(text, token.text, pos=get_wordnet_pos(token.pos_))
            if sense:
                synonyms = [l.name().replace("_"," ") for l in sense.lemmas() if l.name().lower()!=token.text.lower()]
                if synonyms: new_tokens.append(random.choice(synonyms)); continue
        new_tokens.append(token.text)
    return " ".join(new_tokens)

def apply_contractions(text: str) -> str:
    for phrase, c in CONTRACTIONS.items(): text = text.replace(phrase,c)
    return text

def insert_fillers(text: str) -> str:
    sentences = nltk.sent_tokenize(text)
    new_sents = []
    for s in sentences:
        if random.random()<0.1: s = f"{random.choice(FILLERS)}, {s}"
        new_sents.append(s)
    return " ".join(new_sents)

def grammar_check_hf(text: str) -> str:
    inputs = gc_tokenizer([text], return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        outputs = gc_model.generate(**inputs, max_length=512)
    return gc_tokenizer.decode(outputs[0], skip_special_tokens=True)

def compute_perplexity_batch(texts):
    encodings = gpt2_tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(device)
    input_ids, attention_mask = encodings.input_ids, encodings.attention_mask
    seq_len = input_ids.shape[1]; nlls=[]; stride=512
    for i in range(0, seq_len, stride):
        end_loc = min(i+stride, seq_len)
        trg_len = end_loc-i
        input_slice = input_ids[:,i:end_loc]
        mask_slice = attention_mask[:,i:end_loc]
        target_ids = input_slice.clone()
        target_ids[:,:-trg_len] = -100
        with torch.no_grad():
            outputs = gpt2_model(input_slice, attention_mask=mask_slice, labels=target_ids)
            nlls.append(outputs.loss*trg_len)
    ppl = torch.exp(torch.stack(nlls).sum()/seq_len)
    return [ppl.item()] if ppl.numel()==1 else ppl.tolist()

def chunk_text(text): return nltk.sent_tokenize(text)

def humanize_text_long_gpu(text:str, n_variants:int=3) -> str:
    chunks = chunk_text(text); humanized_chunks=[]
    for c in chunks:
        candidates=[]
        for _ in range(n_variants):
            t = back_translate(c)
            t = synonym_replace(t)
            t = apply_contractions(t)
            t = insert_fillers(t)
            candidates.append(t)
        candidates = [grammar_check_hf(c) for c in candidates]
        ppl_scores = compute_perplexity_batch(candidates)
        best_idx = min(range(len(ppl_scores)), key=lambda i:ppl_scores[i])
        humanized_chunks.append(candidates[best_idx])
    return " ".join(humanized_chunks)

def grammar_check_textblob(text: str) -> str:
    return str(TextBlob(text).correct())
humaniser_optiso = FastAPI(title="Humaniser Optiso API")

from fastapi.security.api_key import APIKeyHeader
from fastapi import Security
from fastapi.middleware.cors import CORSMiddleware

humaniser_optiso = FastAPI(
    title="Humaniser Optiso API",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
humaniser_optiso.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
API_KEY = os.environ.get("API_KEY", "humaniser_optsio")
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


class InputText(BaseModel):
    text: str

# Health check endpoint
@humaniser_optiso.get("/health")
async def health_check():
    """Health check endpoint for monitoring and load balancers."""
    return {"status": "ok"}

# Root welcome endpoint
@humaniser_optiso.get("/")
async def root():
    """Root endpoint with a welcome message."""
    return {"message": "Welcome to the Humaniser Optiso API!"}



@humaniser_optiso.post("/humanise")
async def humanise_endpoint(
    input: InputText,
    api_key: str = Security(api_key_header)
):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")
    result = humanize_text_long_gpu(input.text)
    final_text = grammar_check_textblob(result)
    return {"humanised_text": final_text}
