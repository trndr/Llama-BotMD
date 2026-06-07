from datasets import load_from_disk
import torch
reloaded_dataset = load_from_disk("filtered_dataset").train_test_split(test_size=0.1,shuffle=False)['test']
def save_org(example):
    return {'query':example['text'][0]['content']
            ,'response':example['text'][1]['content']}
reloaded_dataset=reloaded_dataset.map(save_org)
import pandas

tf=pandas.read_parquet('sections.parquet')[['original_index', 'medical_term', 'section',
       'model']]


from sentence_transformers import SentenceTransformer
sentance_model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
import numpy
sentance_vectors=numpy.array(tf['model'].to_list())
def extend_query(example):
    queries=[example["text"][0]["content"]]
    query_embeddings = sentance_model.encode(queries, prompt_name="query")
    similarity = sentance_model.similarity(query_embeddings, sentance_vectors)
    best,bestI=torch.topk(similarity,5)
    columns=bestI.size()[1]
    directions=["Answer the question only with the following information:"]
    sources=set()
    texts=[]
    for c in range(columns):
        i=(bestI[0,c])
        directions.append(f"From wikipedia article {tf.loc[int(i),'medical_term']}:\n{tf.loc[int(i),'section']}")
        sources.add(tf.loc[int(i),'medical_term'])
        texts.append(tf.loc[int(i),'section'])
    example["text"][0]["content"]="\n".join([example["text"][0]["content"]]+directions)
    example['sources']=sources
    example['source_texts']=texts
    return(example)
reloaded_dataset=reloaded_dataset.map(extend_query)

reloaded_dataset.save_to_disk("test_set")
