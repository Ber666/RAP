import json
import re
import os
from decimal import Decimal, InvalidOperation


def normalize_numeric_answer(value):
    """Return an exact, finite numeric vote key, or None for invalid answers."""
    try:
        number = Decimal(value)
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    if number.is_zero():
        return '0'
    # normalize() can round to the current Decimal context precision.
    result = format(number, 'f')
    if '.' in result:
        result = result.rstrip('0').rstrip('.')
    return result


def judge_answer_gsm8k(output, answer):
    output = re.findall('The answer is .*?([$ .0-9,\\-]+).*\\.', output)
    if len(output) == 0:
        output = ''
    else:
        output = output[-1].replace(',', '').replace('$', '').replace(' ', '')
    normalized_output = normalize_numeric_answer(output)
    normalized_answer = normalize_numeric_answer(answer)
    return (output if normalized_output is None else normalized_output,
            normalized_output is not None and normalized_output == normalized_answer)


def get_gsm8k_dataset(split):
    with open(f'data/gsm8k/{split}.jsonl') as f:
        examples = [json.loads(l) for l in f]

    for ex in examples:
        ex.update(question=ex["question"] + "\n")
        ex.update(answer=ex["answer"] + "<|endoftext|>")

    print(f"{len(examples)} {split} examples")
    return examples
