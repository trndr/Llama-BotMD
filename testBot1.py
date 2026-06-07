from unsloth import FastLanguageModel
import torch
max_seq_length = 2048
dtype = None
load_in_4bit = True

from datasets import load_from_disk
reloaded_dataset = load_from_disk("test_set")


model, tokenizer = FastLanguageModel.from_pretrained(
                        model_name = "Llama-BotMD1", # YOUR MODEL YOU USED FOR TRAINING
                        max_seq_length = max_seq_length,
                        dtype = dtype,
                        load_in_4bit = load_in_4bit,
                    )
FastLanguageModel.for_inference(model) # Enable native 2x faster inference

def limit_input(example):
    example['text'][0]['content']=example['text'][0]['content'][:8000]
    return example
reloaded_dataset=reloaded_dataset.map(limit_input)
def answer(example):

    messages = [example['text'][0]
                ]
    
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize = True,
        add_generation_prompt = True, # Must add for generation
        return_tensors = "pt",
        truncate=2048-128,
    ).to("cuda")

    outputs = model.generate(input_ids = inputs,max_new_tokens=128, use_cache = True,
            max_length=None,
                             temperature = 1.5, min_p = 0.8)
    return {"model_answer":tokenizer.decode(outputs[0]).split("<|eot_id|>")[2].replace('<|start_header_id|>assistant<|end_header_id|>','')}
reloaded_dataset=reloaded_dataset.map(answer)

reloaded_dataset.save_to_disk("Bot1result")
