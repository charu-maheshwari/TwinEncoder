from transformers import RobertaModel, RobertaTokenizer, RobertaConfig
import torch
import torch.nn as nn
import openai
import numpy as np
import pandas as pd
import random
import os
from openai import AsyncOpenAI
import tiktoken
import asyncio
import nest_asyncio
import numpy as np # Make sure numpy is imported
from tqdm.asyncio import tqdm # Import tqdm.asyncio
from sklearn.metrics.pairwise import cosine_similarity
OPENAI_API_KEY = os.get('OPENAI_API_KEY')




# Loading and making datasets
from datasets import load_dataset
train_dataset_sst2 = load_dataset('glue', 'sst2', split="train")     # 66.978 k distinct values
test_dataset_sst2 = load_dataset('glue', 'sst2', split="validation") # 872 distinct values
train_dataset_agnews = load_dataset('SetFit/ag_news', split="train") # 120 k distinct values
test_dataset_agnews = load_dataset("SetFit/ag_news", split="test")   # 7.6 k distinct values
train_dataset_trec = load_dataset("SetFit/TREC-QC", split="train")   # 5.45 k distinct values
test_dataset_trec = load_dataset("SetFit/TREC-QC", split = "test")   # 500 distinct values
train_dataset_DBPedia_Classes = load_dataset("DeveloperOats/DBPedia_Classes", split="train")    # 241 k distinct values
test_dataset_DBPedia_Classes = load_dataset("DeveloperOats/DBPedia_Classes", split="test")      # 60.8 k distinct values

class OpenAIEmbedding:
  def __init__(self, model_name: str = "text-embedding-3-small", dimension=1536, device="cpu", max_concurrency= 7):
    self.model_name = model_name
    self.dimension = dimension
    self.device = device
    # Pass the API key when initializing the OpenAI client
    self.client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    self.tokenizer = tiktoken.get_encoding("cl100k_base")
    self.semaphore = asyncio.Semaphore(max_concurrency)


  def chunk_text(self, text: str, chunk_size: int = 8191):
    """
    Tokenizes text and splits it into chunks of a maximum token size.
    Converts token chunks back to text strings.
    """
    tokens = self.tokenizer.encode(text)
    if len(tokens) <= chunk_size:
      return [text]
    else:
      text_chunks = []
      for i in range(0, len(tokens), chunk_size):
          chunk_tokens = tokens[i:i + chunk_size]
          chunk_text = self.tokenizer.decode(chunk_tokens)
          text_chunks.append(chunk_text)
      return text_chunks

  async def aencode(self, texts: str|list[str]):
    """
    Asynchronously encodes a list of texts using the specified OpenAI embedding model,
    handling chunking for long text and making parallel API calls with progress bar.
    """
    if isinstance(texts, str):
      texts = [texts]

    async def get_embedding(text):
      async with self.semaphore:
        text_chunks = self.chunk_text(text, chunk_size=8191)
        chunk_embeddings = []
        for chunk in text_chunks:
          if chunk != '':
            # Use await for the asynchronous API call
            response = await self.client.embeddings.create(input=[chunk], model=self.model_name, dimensions=self.dimension)
            chunk_embeddings.append(response.data[0].embedding)

        if len(chunk_embeddings) > 1:
            embedding = np.mean(chunk_embeddings, axis=0)
        elif len(chunk_embeddings) == 1:
            embedding = chunk_embeddings[0]
        else:
            embedding = np.zeros(self.dimension)
            print("Warning, empty string encountered.")
        return embedding

    # Create a list of coroutines
    tasks = [get_embedding(text) for text in texts]

    # Run coroutines in parallel with tqdm progress bar
    all_embeddings = await tqdm.gather(*tasks, desc="Generating Embeddings")

    return all_embeddings

  def encode(self, texts: str|list[str]):
    """
    Synchronous wrapper for the asynchronous encoding method.
    """
    try:
      return asyncio.run(self.aencode(texts))
    except RuntimeError as e:
      if "asyncio.run() cannot be called from a running event loop" in str(e):
       
        nest_asyncio.apply()
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(self.aencode(texts))
      raise



class Standard_Dataset_Creation:
  
  OpenAI_embedding_model = OpenAIEmbedding()

  def to_sst2(to_dataset, n_checks: int = 5):
    sst2_df = to_dataset.to_pandas()[["sentence", "label"]].rename(columns={"sentence": "text"})
    sst2_df["label"] = sst2_df["label"].map({0: "negative", 1: "positive"})
    topics = ["positive", "negative"]
    sst2_df["topics"] = [topics]*len(sst2_df)


    # also append one hot encoding here
    cats = pd.Categorical(sst2_df["label"], categories=topics, ordered=True)
    oh = pd.get_dummies(cats, dtype= int)
    sst2_df["one_hot"] = oh.apply(lambda x: x.values.tolist(), axis=1)
    sst2_df['external_embedding'] = Standard_Dataset_Creation.OpenAI_embedding_model.encode(sst2_df['text'].tolist())


    # Sanity Check

    n_checks = min(n_checks, len(sst2_df))
    sample_indices = random.sample(range(len(sst2_df)), n_checks)

    for i in sample_indices:
        re_emb = Standard_Dataset_Creation.OpenAI_embedding_model.encode([sst2_df.loc[i, "text"]])[0]
        stored_emb = sst2_df.loc[i, "external_embedding"]
        # Calculate cosine similarity
        cos_sim = cosine_similarity([re_emb], [stored_emb])[0][0]
        try:
            assert cos_sim > 0.99, f"Cosine similarity mismatch at row {i}: {cos_sim}"
        except AssertionError as e:
            print(f"AssertionError: {e}")
            print(f"Re-calculated embedding: {re_emb}")
            print(f"Stored embedding: {stored_emb}")
            raise e


    print(f" Sanity check passed: embeddings match for {n_checks} random rows.")

    return sst2_df


  def to_ag_news(to_dataset, n_checks:int = 5):
    ag_df = to_dataset.to_pandas()[["text", "label_text"]].rename(columns={"label_text": "label"})
    ag_df["label"] = ag_df["label"].replace({"Sci/Tech": "Science"})
    topics = ["World", "Sports", "Business", "Science"]
    ag_df["topics"] = [topics]*len(ag_df)

    # also append one hot encoding here
    cats = pd.Categorical(ag_df["label"], categories=topics, ordered=True)
    oh = pd.get_dummies(cats, dtype= int)
    ag_df["one_hot"] = oh.apply(lambda x: x.values.tolist(), axis=1)
    ag_df['external_embedding'] = Standard_Dataset_Creation.OpenAI_embedding_model.encode(ag_df['text'].tolist())
    ag_df.head()

    n_checks = min(n_checks, len(ag_df))
    sample_indices = random.sample(range(len(ag_df)), n_checks)

    for i in sample_indices:
        re_emb = Standard_Dataset_Creation.OpenAI_embedding_model.encode([ag_df.loc[i, "text"]])[0]
        stored_emb = ag_df.loc[i, "external_embedding"]
        # Calculate cosine similarity
        cos_sim = cosine_similarity([re_emb], [stored_emb])[0][0]
        try:
            assert cos_sim > 0.99, f"Cosine similarity mismatch at row {i}: {cos_sim}"
        except AssertionError as e:
            print(f"AssertionError: {e}")
            print(f"Re-calculated embedding: {re_emb}")
            print(f"Stored embedding: {stored_emb}")
            raise e


    print(f" Sanity check passed: embeddings match for {n_checks} random rows.")


    return ag_df

  def to_trec_qc_df(to_dataset, n_checks:int = 5):
    trec_qc_df = to_dataset.to_pandas()[["text", "label_coarse_text"]].rename(columns={"label_coarse_text": "label"})
    mapping = {
        "abbreviation": "acronym",
        "description and abstract concepts": "description",
        "entities": "entities",
        "human beings": "human",
        "locations": "locations",
        "numeric values": "numerical"
    }
    trec_qc_df["label"] = trec_qc_df["label"].map(mapping)
    topics = ["acronym", "description", "entities", "human", "locations", "numerical"]
    trec_qc_df["topics"] = [topics]*len(trec_qc_df)


    # also append one hot encoding here
    cats = pd.Categorical(trec_qc_df["label"], categories=topics, ordered=True)
    oh = pd.get_dummies(cats, dtype=int)
    trec_qc_df["one_hot"] = oh.apply(lambda x: x.values.tolist(), axis=1)
    trec_qc_df['external_embedding'] = Standard_Dataset_Creation.OpenAI_embedding_model.encode(trec_qc_df['text'].tolist())

    # Sanity check

    n_checks = min(n_checks, len(trec_qc_df))
    sample_indices = random.sample(range(len(trec_qc_df)), n_checks)

    for i in sample_indices:
        re_emb = Standard_Dataset_Creation.OpenAI_embedding_model.encode([trec_qc_df.loc[i, "text"]])[0]
        stored_emb = trec_qc_df.loc[i, "external_embedding"]
        # Calculate cosine similarity
        cos_sim = cosine_similarity([re_emb], [stored_emb])[0][0]
        try:
            assert cos_sim > 0.99, f"Cosine similarity mismatch at row {i}: {cos_sim}"
        except AssertionError as e:
            print(f"AssertionError: {e}")
            print(f"Re-calculated embedding: {re_emb}")
            print(f"Stored embedding: {stored_emb}")
            raise e


    print(f" Sanity check passed: embeddings match for {n_checks} random rows.")

    trec_qc_df.head()
    return trec_qc_df


  def to_dbpedia_df(to_dataset, n_checks: int = 5):
    dbpedia_df = to_dataset.to_pandas()[["text", "l1"]].rename(columns={"l1": "label"})
    l1_map = {
        "Agent": "Agent",
        "Device": "Device",
        "Event": "Event",
        "Place": "Place",
        "Species": "Species",
        "SportsSeason": "Sports",
        "TopicalConcept": "Music",
        "Work": "Work",
        "UnitOfWork": "Legal"

    }
    dbpedia_df["label"] = dbpedia_df["label"].map(l1_map)
    topics = ["Agent", "Device", "Event", "Place", "Species", "Sports", "Music", "Legal", "Work"]
    dbpedia_df["topics"] = [topics]*len(dbpedia_df)


    # also append one hot encoding here
    cats = pd.Categorical(dbpedia_df["label"], categories=topics, ordered=True)
    oh = pd.get_dummies(cats, dtype=int)
    dbpedia_df["one_hot"] = oh.apply(lambda x: x.values.tolist(), axis=1)
    dbpedia_df['external_embedding'] = Standard_Dataset_Creation.OpenAI_embedding_model.encode(dbpedia_df['text'].tolist())


      # Sanity check

    n_checks = min(n_checks, len(dbpedia_df))
    sample_indices = random.sample(range(len(dbpedia_df)), n_checks)

    for i in sample_indices:
        re_emb = Standard_Dataset_Creation.OpenAI_embedding_model.encode([dbpedia_df.loc[i, "text"]])[0]
        stored_emb = dbpedia_df.loc[i, "external_embedding"]
        # Calculate cosine similarity
        cos_sim = cosine_similarity([re_emb], [stored_emb])[0][0]
        try:
            assert cos_sim > 0.99, f"Cosine similarity mismatch at row {i}: {cos_sim}"
        except AssertionError as e:
            print(f"AssertionError: {e}")
            print(f"Re-calculated embedding: {re_emb}")
            print(f"Stored embedding: {stored_emb}")
            raise e


    print(f" Sanity check passed: embeddings match for {n_checks} random rows.")


    return dbpedia_df