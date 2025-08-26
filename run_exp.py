import pandas as pd
import time

from data_loader import load_datasets
from model_info import get_model2info
from processor import Processor
import utils_llm


def run_experiment(nr_trials=10):
    # SpareLLM configuration.
    methods = [
        'baseline',
        'naive',
        'exhaustive',
        'efficient',
        'multi-model',
    ]
    datasets = ['imdb', 'sms_spam', 'ag_news', 'mmlu', 'hellaswag']
    def get_acc_diffs(dataset):
        if dataset == 'mmlu':
            return [0.04, 0.08, 0.12, 0.16, 0.2, 0.24, 0.28, 0.32, 0.36, 0.4]
        else:
            return [0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2]
    # LLMCascade configuration.
    thresholds = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99]

    # Load model info.
    model2info = get_model2info()
    # Load all datasets.
    dataset2df = load_datasets(datasets, model2info)
    # Run experiments.
    rows_method = []
    for dataset, df in dataset2df.items():
        print(f"Dataset: {dataset}")
        for idx_acc, acc_diff in enumerate(get_acc_diffs(dataset)):
            print(f'Acc diff: {acc_diff}')
            for seed in range(nr_trials):
                df_sim = df.sample(frac=1, random_state=seed).reset_index(drop=True)

                for method in methods:
                    if method == 'baseline' and (idx_acc > 0 or seed > 0):
                        continue
                    print(f"Method: {method}")
                    temp_thresholds = thresholds if method == 'baseline' else [None]
                    for threshold in temp_thresholds:
                        print(f"Threshold: {threshold}")
                        processor = Processor(method=method, model2info=model2info)
                        start_time = time.time()
                        cost, model2result = processor.process(
                            df_sim, acc_diff=acc_diff, confidence=0.95, threshold=threshold
                        )
                        runtime = time.time() - start_time
                        print(f"Total cost: {cost}")
                        print(f"Runtime: {runtime}")
                        # Conformity.
                        best_model = processor.best_model
                        conform = 0
                        for idx in range(len(df_sim)):
                            if idx in model2result[best_model].idx2out:
                                conform += 1
                            else:
                                # Check if only one of the models has the idx.
                                assert sum(1 for result in model2result.values() if idx in result.idx2out) == 1
                                for model, result in model2result.items():
                                    if idx in result.idx2out:
                                        # If 1 then conform else 0 then non-conform.
                                        conform += result.idx2out[idx]
                                        break
                        final_conformity = conform / len(df_sim)
                        print(f"Final conformity: {final_conformity}")
                        # Accuracy.
                        correct = 0
                        for idx in range(len(df_sim)):
                            if idx in model2result[best_model].idx2out:
                                if df_sim.iloc[idx]['correct'][best_model] == 1:
                                    correct += 1
                            else:
                                # Check if only one of the models has the idx.
                                assert sum(1 for result in model2result.values() if idx in result.idx2out) == 1
                                for model, result in model2result.items():
                                    if idx in result.idx2out:
                                        if method == 'baseline':
                                            # Find most frequent answer.
                                            predictions = df_sim.iloc[idx][f'{model}_predicted']
                                            predicted = max(set(predictions), key=predictions.count)
                                            correct += (1 if utils_llm.is_identical(predicted, df_sim.iloc[idx]['label']) else 0)
                                        else:
                                            # If 1 then correct else 0 then incorrect.
                                            correct += df_sim.iloc[idx]['correct'][model]
                                        break
                        final_accuracy = correct / len(df_sim)
                        print(f"Final accuracy: {final_accuracy}")
                        acc_satisfy = 1 - acc_diff <= final_conformity
                        rows_method.append(
                            [
                                dataset,
                                method,
                                acc_diff if method != 'baseline' else None,
                                threshold,
                                acc_satisfy,
                                final_conformity,
                                final_accuracy,
                                cost,
                                runtime,
                                processor.time_opt_ci,
                                processor.time_opt_expected,
                                processor.time_opt_program,
                                seed,
                            ]
                        )
                        # Cost per model.
                        rows_model = []
                        for model, result in model2result.items():
                            rows_model.append(
                                [
                                    model,
                                    len(result.idx2out),
                                    model2info[model].calculate_cost(
                                        result.nr_prompt_tokens, result.nr_completion_tokens
                                    ),
                                ]
                            )
                        df_model = pd.DataFrame(
                            rows_model, columns=['model', 'nr_processed', 'cost']
                        )
                        print(df_model)

    df_method = pd.DataFrame(
        rows_method,
        columns=[
            'dataset',
            'method',
            'acc_diff',
            'threshold',
            'acc_satisfy',
            'final_conformity',
            'final_accuracy',
            'cost',
            'runtime',
            'time_opt_ci',
            'time_opt_expected',
            'time_opt_program',
            'seed',
        ],
    )
    print(df_method)
    df_method.to_csv(f'results_{time.strftime("%Y%m%d%H%M%S")}.csv', index=False)


if __name__ == "__main__":
    run_experiment()
