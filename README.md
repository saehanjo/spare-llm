# SpareLLM: Automatically Selecting Task-Specific Minimum-Cost Large Language Models under Equivalence Constraint

[GitHub Repository](https://github.com/saehanjo/spare-llm) | [SIGMOD 2025 Research Paper](https://dl.acm.org/doi/10.1145/3725356)

> We introduce SpareLLM, Selecting Passable And Resource-Efficient LLMs, a novel LLM framework designed to minimize the inference costs (i.e., resource-efficient) of large-scale NLP tasks while ensuring sufficient result quality (i.e., passable). It enables users to specify an equivalence constraint in terms of the equivalence of outputs to those of the most powerful LLM. SpareLLM then generates results that deviate from the outputs of this LLM only with a probability below a user-defined threshold. SpareLLM employs a profiling phase that evaluates the performance of multiple LLMs to identify those that meet the user-defined equivalence level. It optimizes the tradeoff between profiling overheads and the anticipated cost savings resulting from profiling. Moreover, SpareLLM further reduces inference costs by strategically leveraging a mix of LLMs. Our experiments on five real-world datasets show that SpareLLM achieves significant cost savings, up to 8.6x, while generating equivalent outputs in 90% of cases compared to GPT-4-Turbo. Compared to recent LLM cascading baselines, SpareLLM demonstrates a superior tradeoff between cost and accuracy, accounting for 91.1% and 83.8% of the points on the Pareto curve for OpenAI and Llama models.


## Quick Start

```bash
# Python 3.10.
python -m venv .venv
source .venv/bin/activate

# Install requirements.
pip install -r requirements.txt

# Download pre-computed LLM outputs (~3 GB).
sudo pip install gdown
gdown 1HPk6V75ovyXPDkkq1it4tBd0Zwn8oqTE
unzip log.zip

# Run experiments. Results are saved in the CSV file: ./results_{time}.csv.
python run_exp.py
```


## Citation

```bibtex
@article{jo2025sparellm,
  title={SpareLLM: Automatically Selecting Task-Specific Minimum-Cost Large Language Models under Equivalence Constraint},
  author={Jo, Saehan and Trummer, Immanuel},
  journal={Proceedings of the ACM on Management of Data},
  volume={3},
  number={3},
  pages={1--26},
  year={2025},
  publisher={ACM New York, NY, USA}
}
```
