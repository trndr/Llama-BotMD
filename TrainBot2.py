from unsloth import FastLanguageModel
import torch
from sentence_transformers import SentenceTransformer
max_seq_length = 2048
dtype = None
load_in_4bit = True

# 4bit pre quantized models we support for 4x faster downloading + no OOMs.
fourbit_models = [
    "unsloth/Llama-3.1-8B-bnb-4bit",      # Llama-3.1 2x faster
    "unsloth/Llama-3.1-8B-Instruct-bnb-4bit",
    "unsloth/Llama-3.1-70B-bnb-4bit",
    "unsloth/Llama-3.1-405B-bnb-4bit",    # 4bit for 405b!
    "unsloth/Mistral-Small-Instruct-2409",     # Mistral 22b 2x faster!
    "unsloth/mistral-7b-instruct-v0.3-bnb-4bit",
    "unsloth/Phi-3.5-mini-instruct",           # Phi-3.5 2x faster!
    "unsloth/Phi-3-medium-4k-instruct",
    "unsloth/gemma-2-9b-bnb-4bit",
    "unsloth/gemma-2-27b-bnb-4bit",            # Gemma 2x faster!

    "unsloth/Llama-3.2-1B-bnb-4bit",           # NEW! Llama 3.2 models
    "unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
    "unsloth/Llama-3.2-3B-bnb-4bit",
    "unsloth/Llama-3.2-3B-Instruct-bnb-4bit",

    "unsloth/Llama-3.3-70B-Instruct-bnb-4bit" # NEW! Llama 3.3 70B!
] 

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Llama-3.2-1B-Instruct",
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 16,
    lora_dropout = 0, # Supports any, but = 0 is optimized
    bias = "none",    # Supports any, but = "none" is optimized
    # [NEW] "unsloth" uses 30% less VRAM, fits 2x larger batch sizes!
    use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
    random_state = 3407,
    use_rslora = False,  # We support rank stabilized LoRA
    loftq_config = None, # And LoftQ
)

from unsloth.chat_templates import get_chat_template

tokenizer = get_chat_template(
    tokenizer,
    chat_template = "llama-3.1",
)

def formatting_prompts_func(examples):
    convos = examples["text"]
    texts = [tokenizer.apply_chat_template(convo, tokenize = False, add_generation_prompt = False) for convo in convos]
    return { "text" : texts, }
pass

from datasets import load_from_disk
dataset = load_from_disk("filtered_dataset").train_test_split(test_size=0.1,shuffle=False)['train']

import pandas

tf=pandas.read_parquet('sections.parquet')[['original_index', 'medical_term', 'section',
       'model']]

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
    for c in range(columns):
        i=(bestI[0,c])
        directions.append(f"From wikipedia article {tf.loc[int(i),'medical_term']}:\n{tf.loc[int(i),'section']}")
    example["text"][0]["content"]="\n".join([example["text"][0]["content"]]+directions)
    return(example)
dataset=dataset.map(extend_query)
print(dataset[0])

dataset.save_to_disk("filtered_dataset_extended")

dataset = dataset.map(formatting_prompts_func,batched=True)



from trl import SFTConfig, SFTTrainer
from transformers import DataCollatorForSeq2Seq
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    data_collator = DataCollatorForSeq2Seq(tokenizer = tokenizer),
    packing = False, # Can make training 5x faster for short sequences.
    args = SFTConfig(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        num_train_epochs = 1, # Set this for 1 full training run.
        #max_steps = 60,
        learning_rate = 2e-4,
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.001,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
        #report_to = "none", # Use TrackIO/WandB etc
        report_to = "tensorboard", # Use TrackIO/WandB etc
        logging_dir = "./log",
        #logger_type="tensorboard", 
    ),
)




from unsloth.chat_templates import train_on_responses_only
trainer = train_on_responses_only(
    trainer,
    instruction_part = "<|start_header_id|>user<|end_header_id|>\n\n",
    response_part = "<|start_header_id|>assistant<|end_header_id|>\n\n",
)



trainer_stats = trainer.train()


model.save_pretrained("Llama-BotMD2")  # Local saving
tokenizer.save_pretrained("Llama-BotMD2")
