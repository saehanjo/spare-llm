import json
import pandas as pd

import utils_llm


def load_datasets(datasets, model2info, is_llama=False):
    dataset2df = {}
    for dataset in datasets:
        dir_path = f"log/llm_outputs/{dataset}"

        # Create a dataframe with all the results.
        gpt2results = {}
        for gpt_model in model2info.keys():
            with open(f"{dir_path}{'_llama' if is_llama else ''}/{gpt_model}.json", "r") as f:
                results = json.load(f)
                # print(f"{gpt_model}: {len(results)}")
                gpt2results[gpt_model] = results

        # Check cases where the answer is not valid.
        for gpt_model, results in gpt2results.items():
            cnt = 0
            for result in results:
                if dataset == 'sms_spam':
                    if result['predicted'][0].lower().strip() not in ['legitimate', 'spam']:
                        cnt += 1
                        # if gpt_model.startswith('gpt-4'):
                            # print(result['predicted'][0])
                elif dataset == 'ag_news':
                    if result['predicted'][0].lower().strip() not in ['world', 'sports', 'business', 'sci/tech']:
                        cnt += 1
                        # if gpt_model.startswith('gpt-4'):
                            # print(result['predicted'][0])
                elif dataset == 'imdb':
                    if result['predicted'][0].lower().strip() not in ['positive', 'negative']:
                        cnt += 1
                        # if gpt_model.startswith('gpt-4'):
                            # print(result['predicted'][0])
                elif dataset == 'mmlu':
                    if result['predicted'][0].lower().strip() not in ['a', 'b', 'c', 'd']:
                        cnt += 1
                        # if gpt_model.startswith('gpt-4'):
                            # print(result['predicted'][0])
                elif dataset == 'hellaswag':
                    if result['predicted'][0].lower().strip() not in ['a', 'b', 'c', 'd']:
                        cnt += 1
                        # if gpt_model.startswith('gpt-4'):
                            # print(result['predicted'][0])
                else:
                    raise ValueError(f"Invalid dataset: {dataset}")
            # print(f"{gpt_model}: {cnt} / {len(results)}")

        rows = []
        best_model = max(model2info, key=lambda k: model2info[k].prompt_cost)
        for idx in range(len(gpt2results[best_model])):
            row = {}
            predicted_best = gpt2results[best_model][idx]['predicted'][0]
            text_best = gpt2results[best_model][idx]['text']
            for gpt_model in model2info.keys():
                # Make sure it is the same example.
                assert text_best == gpt2results[gpt_model][idx]['text']
                row[gpt_model] = 1 if utils_llm.is_identical(gpt2results[gpt_model][idx]['predicted'][0], predicted_best) else 0
                row[f'{gpt_model}_predicted'] = gpt2results[gpt_model][idx]['predicted']
            row['nr_prompt_tokens'] = {gpt_model: gpt2results[gpt_model][idx]['prompt_tokens'] for gpt_model in model2info.keys()}
            row['nr_completion_tokens'] = {gpt_model: gpt2results[gpt_model][idx]['completion_tokens'] / len(gpt2results[gpt_model][idx]['predicted']) for gpt_model in model2info.keys()}
            row['correct'] = {gpt_model: 1 if utils_llm.is_identical(gpt2results[gpt_model][idx]['predicted'][0], gpt2results[gpt_model][idx]['label']) else 0 for gpt_model in model2info.keys()}
            row['label'] = gpt2results[best_model][idx]['label']
            rows.append(row)
            
        df = pd.DataFrame(rows)
        dataset2df[dataset] = df

    return dataset2df