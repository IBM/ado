# AutoConf

This package contains ado custom experiments for use in automated configuration
of workload resources requirements for GenAI workloads.

## throughput_recommender

**throughput_recommender** recommends the feasible fine-tuning configuration
with the highest predicted dataset throughput (tokens per second). It uses the
existing AutoConf OOM classifier to screen candidates, then an AutoGluon
regressor trained on the same Hugging Face measurements to rank them.

The required ADO entity properties are `model_name`, `method`, `gpu_model`, and
`tokens_per_sample`. Node count and GPUs per node can also be constrained. The
experiment returns `can_recommend`; when a feasible configuration exists it
also returns `workers` (nodes), `gpus` (per node), `effective_batch_size`,
`per_device_batch_size`, and `estimated_throughput` in dataset tokens per second.
When no candidate is feasible, it returns only `can_recommend: false`.

The search is over the following candidates, tied to throughput model version
4.1.0 and selected after post-processing the
[`ado-sfttrainer.csv`](https://huggingface.co/datasets/ibm-research/LLMFineTuningBench/blob/main/ado-sfttrainer.csv)
training dataset:

- Per-device batch sizes: `[1, 2, 4, 8, 16, 32, 64, 128, 256]`
- Total GPU counts: `[1, 2, 4, 8, 16]`
- Effective batch sizes: powers of two from 1 up to 4096, limited by the
  requested node capacity.

The regressor trains automatically on first use from the same downloaded CSV as
the classifier and is then loaded from its saved model directory. If the
classifier is absent, its existing on-demand builder trains it. Neither model
binary is shipped with the plugin.

`model_name` is open categorical. If the name is absent from training data,
AutoConf warns that the throughput estimate is unvalidated and still attempts
prediction. Use a model represented in the dataset, or add measurements and
retrain, before relying on a recommendation for a new model. The model names
represented in the regressor's training data are recorded in
`known_model_names.json` in the saved model directory when training completes.

Run the [single-point example](examples/throughput.yaml) from the repository
root in the `local` ADO context:

```bash
uv run run_experiment plugins/custom_experiments/autoconf/examples/throughput.yaml
```

This uses ADO entity properties; it does not edit trace CSVs or metadata
columns.

## min_gpu_recommender

**min_gpu_recommender** is a predictive model that recommends the minimum number
of GPUs per worker and the number of workers required to run a tuning job
without triggering a GPU Out Of Memory exception.

This model combines rule-based logic with an
[AutoGluon](https://auto.gluon.ai/stable/index.html) tabular classifier.

### Model Details

The model operates on the following features:

- `model_name`
- `method` (e.g., `lora`, `full`)
- `gpu_model`
- `tokens_per_sample`
- `batch_size`
- `is_valid`

and outputs 3 parameters:

- `can_recommend` with values [0,1]
- `workers` with an integer value
- `gpus` with an integer value

The min_gpu_recommender is exposed via an [`ado`](https://ibm.github.io/ado/latest/)
[custom experiment](https://ibm.github.io/ado/latest/developer-guide/creating-custom-experiments/)
This enables validation of parameters provided for invocation against the domain
accepted by the recommender model. This ensures that, as expected, the model
returns `can_recommend==0` for configuration domain values (e.g. model names)
that were absent in its training set.

The training measurements are published in the Hugging Face dataset
[`ibm-research/LLMFineTuningBench`](https://huggingface.co/datasets/ibm-research/LLMFineTuningBench)
— specifically the file
[`ado-sfttrainer.csv`](https://huggingface.co/datasets/ibm-research/LLMFineTuningBench/blob/main/ado-sfttrainer.csv).
AutoConf does not distribute trained models. Generate the model in the
same Python environment that will use the recommender so its AutoGluon and Python
versions match.

### Installation and Usage

Install the package e.g. from the root of the ado repository, run:

```bash
pip install plugins/custom_experiments/autoconf
```

AutoGluon only accepts a narrow range of Ray versions by default. Importing
`autoconf` sets `AG_LOOSE_RAY_VERSION=True` unless it is already set, so any
compatible Ray version is accepted. Set `AG_LOOSE_RAY_VERSION=False` to restore
AutoGluon's strict check. On a remote Ray cluster, add
`AG_LOOSE_RAY_VERSION: "True"` to the `envVars` of your remote execution context
so that every Ray worker receives it.

The recommender requires a trained AutoGluon model. There are two ways to
provide it:

#### Automatic (default)

On the first inference call, if no model is present, AutoConf automatically:

1. Emits a warning that training is starting.
2. Downloads the training dataset from
   [`ibm-research/LLMFineTuningBench`](https://huggingface.co/datasets/ibm-research/LLMFineTuningBench/blob/main/ado-sfttrainer.csv)
   via `huggingface_hub`.
3. Trains an AutoGluon classifier (~2 minutes on `medium_quality`).
4. Saves the model to `autoconf/models/v4-0-0/`.

Subsequent calls load the cached model with no delay.

#### Manual pre-training (optional, avoids the first-call delay)

```bash
uv run autoconf_build_model
```

By default this trains both models: the OOM classifier (`v4-0-0`) and the
throughput regressor (`v4-1-0-regressor`). Use `--model classifier` or
`--model regressor` to train only one. Both downloaded data and generated
models are ignored by Git.

See the [model training guide](autoconf/utils/autoconf_build/README.md) for
configuration options: `--model`, custom dataset, preset quality, training fraction.

The min_gpu_recommender model can be invoked in multiple ways:

#### 1. CLI

Via ado's `run_experiment` CLI command. Here's an example YAML file (which you
can find under [examples/simple.yaml](examples/simple.yaml).

```yaml
entity:
  model_name: llama-7b
  method: lora
  gpu_model: NVIDIA-A100-80GB-PCIe
  tokens_per_sample: 8192
  batch_size: 16
  model_version: 4.0.0

experiments:
  - actuatorIdentifier: custom_experiments
    experimentIdentifier: min_gpu_recommender
```

To use it, from the root directory of ado repository, run

```bash
run_experiment plugins/custom_experiments/autoconf/examples/simple.yaml
```

After a few seconds you should see:

<!-- markdownlint-disable line-length -->

```bash
Point: {'model_name': 'llama-7b', 'method': 'lora', 'gpu_model': 'NVIDIA-A100-80GB-PCIe', 'tokens_per_sample': 8192, 'batch_size': 16, 'model_version': '4.0.0'}
2025-11-13 13:26:24,925 INFO worker.py:2003 -- Started a local Ray instance. View the dashboard at http://127.0.0.1:8265
/Users/username/projects/orchestrator/autoconf/.venv/lib/python3.12/site-packages/ray/_private/worker.py:2051: FutureWarning: Tip: In future versions of Ray, Ray will no longer override accelerator visible devices env var if num_gpus=0 or num_gpus=None (default). To enable this behavior and turn off this error message, set RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  warnings.warn(
{}
Validating entity ...
Executing: custom_experiments.min_gpu_recommender
(CustomExperiments pid=55466) Found 1 mismatches between original and current metadata:
(CustomExperiments pid=55466)   INFO: AutoGluon Python micro version mismatch (original=3.12.7, current=3.12.11)
Result:
[request_id                                                      2df09f
request_index                                                        0
entity_index                                                         0
result_index                                                         0
batch_size                                                          16
generatorid                                                        unk
gpu_model                                        NVIDIA-A100-80GB-PCIe
method                                                            lora
model_name                                                    llama-7b
model_version                                                    4.0.0
tokens_per_sample                                                 8192
identifier           model_name.llama-7b-method.lora-gpu_model.NVID...
experiment_id                   custom_experiments.min_gpu_recommender
valid                                                             True
can_recommend                                                        1
gpus                                                                 2
workers                                                              1
```

<!-- markdownlint-enable line-length -->

The output of the experiment are the lines:

```bash
gpus                                                                 2
workers                                                              1
can_recommend                                                        1
```

It reports that the recommender can make a suggestion (`can_recommend=1`). The
suggestion comes in the form of number of workers and GPUs per worker. In the
above example, you should use 1 worker with 2 GPUs.

#### 2. Example programmatic usage with validation

Calling decorated `min_gpu_recommender` custom experiment directly.

<!-- markdownlint-disable line-length -->

```python
from ado.schema.reference import (
    ExperimentReference,
)
from ado.schema.point import SpacePoint
from ado.modules.actuators.registry import ActuatorRegistry
from autoconf.min_gpu_recommender import (
    min_gpu_recommender,
)

configuration = {
    "model_name": "llama-7b",
    "method": "lora",
    "gpu_model": "NVIDIA-A100-80GB-PCIe",
    "tokens_per_sample": 8192,
    "batch_size": 16,
    "model_version": "4.0.0",
}

measured_properties = min_gpu_recommender(**configuration)
print(measured_properties)
```

<!-- markdownlint-enable line-length -->

This will print a similar text to:

<!-- markdownlint-disable line-length -->

```bash
Found 1 mismatches between original and current metadata:
 WARNING: AutoGluon Python version mismatch (original=3.12, current=3.11)
 {'can_recommend': True, 'gpus': 4, 'workers': 1}
```

Note: This warning can be safely ignored for now.

<!-- markdownlint-enable line-length -->

#### 3. Calling `min_gpu_recommender` custom experiment via `ado`

This will use ray, the `custom_experiment` actuator and return results in `ado`
format (MeasurementRequest)

<!-- markdownlint-disable line-length -->

```python
from ado.schema.reference import (
    ExperimentReference,
)
from ado.schema.point import SpacePoint
from ado.modules.actuators.registry import ActuatorRegistry
from ado.utilities.run_experiment import local_execution_closure

configuration = {
    "model_name": "llama-7b",
    "method": "lora",
    "gpu_model": "NVIDIA-A100-80GB-PCIe",
    "tokens_per_sample": 8192,
    "batch_size": 16,
    "model_version": "4.0.0",
}

entity = SpacePoint.model_validate({"entity": configuration}).to_entity()
experiment = ActuatorRegistry().experimentForReference(
    ExperimentReference(
        actuatorIdentifier="custom_experiments",
        experimentIdentifier="min_gpu_recommender",
    )
)

request = local_execution_closure(registry=ActuatorRegistry())(
    reference=experiment.reference, entity=entity
)
print(request.measurements[0].series_representation(output_format="target"))
```

### Downstream Example: Parameter Sweep over a configuration space

<!-- markdownlint-enable line-length -->

This example demonstrates the use case where `ado` is used to obtain predictions
for points in a large configuration space. This avoids the time and resource
overheads of having to benchmark each point to determine if: a) the
configuration represented by the point is feasible; and b) the minimum number of
GPUs required for this configuration.

This example uses the space in
[sweep/examples/space.yaml](sweep/examples/space.yaml) which applies the
`min_gpu_recommender` experiment on 3960 configurations.

The space looks like this:

```yaml
experiments:
  - experimentIdentifier: min_gpu_recommender
    actuatorIdentifier: custom_experiments

entitySpace:
  - identifier: "model_name"
    propertyDomain:
      values:
        [
          "granite-3.1-2b",
          "granite-20b-v2",
          "granite-13b-v2",
          "granite-3-8b",
          "granite-3.1-3b-a800m-instruct",
          "granite-3.1-8b-instruct",
          "granite-34b-code-base",
          "granite-3b-code-base-128k",
          "granite-7b-base",
          "granite-8b-code-base",
          "granite-8b-japanese",
          "llama-13b",
          "llama-7b",
          "llama2-70b",
          "llama3-70b",
          "llama3-8b",
          "llama3.1-405b",
          "llama3.1-70b",
          "llama3.1-8b",
          "mistral-123b-v2",
          "mistral-7b-v0.1",
          "mixtral-8x7b-instruct-v0.1",
        ]
  - identifier: "tokens_per_sample"
    propertyDomain:
      values: [512, 1024, 2048, 4096, 8192]
  - identifier: "batch_size"
    propertyDomain:
      values: [1, 2, 4, 8, 32, 64]
  - identifier: "gpu_model"
    propertyDomain:
      values: ["NVIDIA-A100-SXM4-80GB", "NVIDIA-A100-80GB-PCIe", "L40S"]
  - identifier: method
    propertyDomain:
      values: ["full", "lora"]
  - identifier: model_version
    propertyDomain:
      values:
        - "4.0.0"
```

To execute this run:

<!-- markdownlint-disable line-length -->

```bash
ado create space -f examples/sweep/space.yaml
ado create operation -f examples/sweep/operation.yaml --use-latest space
: The above step will take a few minutes to sweep over the points
: This command will generate a CSV file with the results
ado show measurements --use-latest space -o csv --output-file space-entities.csv
open space-entities.csv
```

<!-- markdownlint-enable line-length -->

Look for the `can_recommend`, `gpus`, and `workers` columns in the CSV file.

Learn more about exploring spaces in the ado documentation for taking a
[RandomWalk on a space](https://ibm.github.io/ado/latest/user-guide/examples/tutorials/random-walk/).
