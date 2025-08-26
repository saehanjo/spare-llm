import numpy as np
import openai
from openai import error
import time
import tiktoken


model2pricing = {
    'gpt-4-turbo': { # gpt-4-turbo-2024-04-09
        'prompt': 0.01,
        'completion': 0.03,
    },
    'gpt-3.5-turbo-instruct': {
        'prompt': 0.0015,
        'completion': 0.002,
    },
    'gpt-3.5-turbo-1106': {
        'prompt': 0.001,
        'completion': 0.002,
    },
    'davinci-002': {
        'prompt': 0.002,
        'completion': 0.002,
    },
    'babbage-002': {
        'prompt': 0.0004,
        'completion': 0.0004,
    },
}

model2pricing_llama = {
    '405B': {
        'prompt': 3.5 / 1000,
        'completion': 3.5 / 1000,
    },
    '70B': {
        'prompt': 0.88 / 1000,
        'completion': 0.88 / 1000,
    },
    '8B': {
        'prompt': 0.18 / 1000,
        'completion': 0.18 / 1000,
    },
    '3B': {
        'prompt': 0.06 / 1000,
        'completion': 0.06 / 1000,
    }
}


def is_chat_model(gpt_model):
    return gpt_model not in ['gpt-3.5-turbo-instruct', 'davinci-002', 'babbage-002']


def get_nr_tokens(text, model):
    enc = tiktoken.encoding_for_model(model)
    return len(enc.encode(text))


def calculate_cost(nr_prompt_tokens, nr_completion_tokens, gpt_model):
    if gpt_model not in model2pricing:
        raise ValueError("Invalid model specified")

    pricing = model2pricing[gpt_model]
    prompt_cost = nr_prompt_tokens * pricing["prompt"] / 1000
    completion_cost = nr_completion_tokens * pricing["completion"] / 1000
    total_cost = prompt_cost + completion_cost
    return total_cost

def is_identical(predicted, label):
    return predicted.lower().strip() == label.lower().strip()
