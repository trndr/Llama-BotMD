# Requires transformers>=4.51.0
# Requires sentence-transformers>=2.7.0

import torch
from datasets import load_dataset
import pandas

from sentence_transformers import SentenceTransformer

# Load the model
model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
if True:
    ds = load_dataset("dmedhi/wiki-medical-terms")
    train_frame=pandas.DataFrame(ds['train']).drop_duplicates()
    def extract_sections(sentance):
        return sentance.split("\n\n")
    tf=train_frame.assign(section=train_frame['wiki_description'].apply(extract_sections)).explode('section').reset_index()
    tf.rename(columns={'index':'original_index'},inplace=True)
    tf['model']=tf['section'].apply(lambda x:model.encode(x))
    tf.to_parquet('sections.parquet')

