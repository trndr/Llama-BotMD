from datasets import load_from_disk
import string
def context_utilization(example):
    answer_words=set(map(lambda x:x.translate(str.maketrans('', '', string.punctuation)).lower(),example['response'].split()))
    words=" ".join(example['source_texts'])
    retrieved_words=set(map(lambda x:x.translate(str.maketrans('', '', string.punctuation)).lower(),words.split()))
    return {'context_utilization':len(answer_words&retrieved_words)/len(answer_words)}
reloaded_dataset = load_from_disk("Bot1result")

reloaded_dataset=reloaded_dataset.map(context_utilization)
import numpy
score=[]

score.append(numpy.mean(numpy.array(reloaded_dataset['context_utilization'])))
print(f"context_utilization:{numpy.mean(numpy.array(reloaded_dataset['context_utilization']))}")
#from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
scorer = rouge_scorer.RougeScorer(
    ['rouge1', 'rouge2', 'rougeL','rouge1'],
    use_stemmer=True
)

def get_rouge(example):
    rouge_scores = scorer.score(example['response'], example['model_answer'])
    rouge_dict={}
    for key, value in rouge_scores.items():
        rouge_dict[key]={'Precision':value.precision,'Recall':value.recall,'F1score':value.fmeasure}
    return {"rouge":rouge_dict}
reloaded_dataset=reloaded_dataset.map(get_rouge)
print(numpy.mean(numpy.array(reloaded_dataset['rouge']['rouge1']['F1score'])))
print(numpy.mean(numpy.array(reloaded_dataset['rouge']['rouge2']['F1score'])))
print(numpy.mean(numpy.array(reloaded_dataset['rouge']['rougeL']['F1score'])))
score.append(numpy.mean(numpy.array(reloaded_dataset['rouge']['rouge1']['F1score'])))
score.append(numpy.mean(numpy.array(reloaded_dataset['rouge']['rouge2']['F1score'])))
score.append(numpy.mean(numpy.array(reloaded_dataset['rouge']['rougeL']['F1score'])))
print(" & ".join(map(lambda x:f"{x:.2f}",score))+"\\\\")
