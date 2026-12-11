# The `vllm_performance` actuator

> [!TIP] Overview
>
> The `vllm_performance` actuator **can automatically create and benchmark
> [vLLM](https://github.com/vllm-project/vllm) inference deployments on
> Kubernetes and OpenShift clusters**.
>
> It is designed for robust, repeatable, and configurable experiment execution.
> It is suitable for both simple one-off benchmarks and large parameter sweeps.
> This actuator supports benchmarking vLLM deployments via
> [vLLM's built-in benchmarking tool](https://docs.vllm.ai/en/stable/cli/bench/serve/)
> and [GuideLLM](https://github.com/vllm-project/guidellm).

<!-- markdownlint-disable-next-line MD028 -->

> [!NOTE] Installing
>
> Run:
>
> ```commandline
> pip install ado-vllm-performance
> ```
>
> By default, vLLM and GuideLLM are optional dependencies of the actuator. The
> default installation is useful for users to describe and create spaces, and
> inspect the available experiments, but it would not allow for experiments to
> be executed. When submitting an experiment, the actuator will automatically
> install vLLM or GuideLLM in the Ray task python environment if they are not
> present.

## Key Capabilities

- **Automated LLM benchmarking:** Deploys vLLM serving endpoints on NVIDIA
  GPU-enabled OpenShift/Kubernetes clusters and runs standardized serving
  benchmarks.
- **Cluster integration:** Handles deployments and clean-up of vLLM inference
  pods on OpenShift/Kubernetes, with configurable resource selection via
  namespace, node selector, and PVC/service templates.
- **Scenario configurability:** Supports customizing models, NVIDIA GPU types,
  node selection, retry behavior, concurrent deployments, and more
- **Efficient sampling:** Supports grouped sampling which maximises reuse of
  vLLM deployments, hence minimising time spent creating such deployments
- **Endpoint benchmarking:** Can also be used to benchmark existing OpenAI
  compatible endpoints

### Available experiments

The `vllm_performance` actuator implements twelve experiments:

**Standard LLM Benchmarking:**

- `vllm-bench-deployment`: This experiment can test the full vLLM workload
  configuration, including resource requests and server deployment
  configuration. It deploys servers with given configuration on kubernetes and
  runs vLLM's built-in benchmarking tool (`vllm bench serve`) on them with the
  given parameters.
- `vllm-bench-endpoint`: This experiment is equivalent to running
  `vllm bench serve` against an endpoint.
- `guidellm-bench-deployment`: Similar to `vllm-bench-deployment`, but uses
  GuideLLM (`guidellm benchmark run`) for benchmarking instead of vLLM's
  built-in benchmarking tool.
- `guidellm-bench-endpoint`: Similar to `vllm-bench-endpoint`, but uses GuideLLM
  (`guidellm benchmark run`) for benchmarking instead of vLLM's built-in
  benchmarking tool.

**Geospatial Model Benchmarking:**

- `geospatial-vllm-bench-deployment`: Deploy and benchmark geospatial models
  (IBM-NASA Prithvi) using pre-packaged datasets for flood detection tasks with
  vLLM's built-in benchmarking tool.
- `geospatial-vllm-bench-endpoint`: Benchmark existing geospatial model endpoints
  using pre-packaged datasets with vLLM's built-in benchmarking tool.
- `geospatial-guidellm-bench-deployment`: Deploy and benchmark geospatial
  models using pre-packaged datasets with GuideLLM.
- `geospatial-guidellm-bench-endpoint`: Benchmark existing geospatial model
  endpoints using pre-packaged datasets with GuideLLM.
- `geospatial-vllm-bench-deployment-custom-dataset`: Deploy and benchmark
  geospatial models with custom datasets using vLLM's built-in benchmarking
  tool.
- `geospatial-vllm-bench-endpoint-custom-dataset`: Benchmark existing geospatial
  model endpoints with custom datasets using vLLM's built-in benchmarking tool.
- `geospatial-guidellm-bench-deployment-custom-dataset`: Deploy and benchmark
  geospatial models with custom datasets using GuideLLM.
- `geospatial-guidellm-bench-endpoint-custom-dataset`: Benchmark existing
  geospatial model endpoints with custom datasets using GuideLLM.

> [!NOTE] Deprecated experiment names
>
> Earlier versions of the actuator used different names for the same experiments.
> The behaviour and output are identical — only the names changed. If you have
> existing discoveryspace or operation YAML files that reference the old names,
> update them to the current names shown above.
>
> **Standard LLM experiments:**
>
> | Deprecated name | Current name |
> | --- | --- |
> | `test-deployment-v1` | `vllm-bench-deployment` |
> | `test-endpoint-v1` | `vllm-bench-endpoint` |
> | `test-deployment-guidellm-v1` | `guidellm-bench-deployment` |
> | `test-endpoint-guidellm-v1` | `guidellm-bench-endpoint` |
>
> **Geospatial experiments:**
>
> | Deprecated name | Current name |
> | --- | --- |
> | `test-geospatial-deployment-v1` | `geospatial-vllm-bench-deployment` |
> | `test-geospatial-endpoint-v1` | `geospatial-vllm-bench-endpoint` |
> | `test-geospatial-deployment-guidellm-v1` | `geospatial-guidellm-bench-deployment` |
> | `test-geospatial-endpoint-guidellm-v1` | `geospatial-guidellm-bench-endpoint` |
> | `test-geospatial-deployment-custom-dataset-v1` | `geospatial-vllm-bench-deployment-custom-dataset` |
> | `test-geospatial-endpoint-custom-dataset-v1` | `geospatial-vllm-bench-endpoint-custom-dataset` |
> | `test-geospatial-deployment-guidellm-custom-dataset-v1` | `geospatial-guidellm-bench-deployment-custom-dataset` |
> | `test-geospatial-endpoint-guidellm-custom-dataset-v1` | `geospatial-guidellm-bench-endpoint-custom-dataset` |

<!-- markdownlint-disable-next-line MD028 -->

> [!NOTE] Threadpool Support for Geospatial Models
>
> Geospatial experiments support threadpool pre/post processing for improved
> performance when processing satellite imagery. The `renderer_num_workers`
> parameter controls this feature:
>
> - **renderer_num_workers**: Controls threadpool-based rendering:
>   - Set to `0` to disable threadpool (compatible with all vLLM versions)
>   - Set to a positive value (e.g., `64`) to enable threadpool with that many workers
>   - If not specified, threadpool is disabled
>
> **Version Requirements:** Threadpool support requires vLLM version 0.20.0 or
> later. The actuator automatically validates version compatibility when you
> specify an `image` parameter. If you request threadpool
> (renderer_num_workers > 0) with an incompatible vLLM version, the experiment
> will fail with an `UnsupportedThreadpoolConfigurationError`.
>
> **Example:**
>
> ```yaml
> # Test v0.18.0 without threadpool
> - image: ["quay.io/mgazzetti/vllm-performance/vllm:v0.18.0-tt.v1.2.5", "0.18.0"]
>   renderer_num_workers: 0  # Explicitly disable threadpool
>
> # Test v0.31.0 with threadpool
> - image:
>     - "quay.io/mgazzetti/vllm-performance/vllm:vllm-0-31-terratorch-1-2-13"
>     - "0.31.0"
>   renderer_num_workers: 64  # Enable threadpool with 64 workers
> ```
>
> **Image Format:** To enable version validation, specify the image as a list
> with the image name and version:
>
> ```yaml
> image:
>   - ["your-registry/vllm:v0.20.1-custom", "0.20.1"]
> ```
>
> Alternatively, if using standard vLLM image naming (e.g.,
> `vllm/vllm-openai:v0.20.1`), the actuator will automatically extract the
> version from the image tag.

---

## Running single experiments: Quick endpoint and deployment tests

For rapid testing and debugging, you can use the
[`run_experiment`](../advanced/run-experiment.md) tool to execute individual
experiments on a single point (entity). This is ideal when you want to:

- Quickly check if your actuator installation and configuration works
- Debug a deployment scenario or endpoint using the vllm_performance actuator

### Running an endpoint test

To test the throughput or limits of an existing vLLM-compatible endpoint, create
a `point.yaml`file like this:

```yaml
entity:
  model: openai/gpt-oss-20b
  endpoint: http://localhost:8000
  request_rate: 50
experiments:
  - actuatorIdentifier: vllm_performance
    experimentIdentifier: vllm-bench-endpoint
```

Then run:

```shell
run_experiment point.yaml
```

This will assess how many requests per second the endpoint can handle for the
given model and configuration.

> [!TIP] Inference endpoint testing example
>
> See [the detailed endpoint scenario](../examples/vllm-performance-endpoint.md)
> for a production-style workflow exploring inference endpoint throughput.

### Running a deployment test

To launch and benchmark a temporary vLLM deployment (including provisioning on
Kubernetes/OpenShift), you must provide both:

<!-- markdownlint-disable MD007 -->

- An entity definition (as before)
- The identifier of a valid `actuatorconfiguration` resource - This contains
information necessary for accessing and creating deployments on the
Kubernetes/OpenShift cluster - See
[configuring the vllm_performance actuator](#configuring-the-vllm_performance-actuator)
for details.
<!-- markdownlint-enable MD007 -->

Example `point.yaml`:

```yaml
entity:
  model: ibm-granite/granite-3.3-2b-instruct
  n_cpus: 8
  memory: 128Gi
  gpu_type: NVIDIA-A100-80GB-PCIe
  max_batch_tokens: 8192
  max_num_seq: 32
  n_gpus: 1
  request_rate: 10
experiments:
  - actuatorIdentifier: vllm_performance
    experimentIdentifier: vllm-bench-deployment
```

Then run:

```shell
run_experiment point.yaml  --actuator-config-id my-vllm-performance-config
```

Here `my-vllm-performance-config` is the ID of an `actuatorconfiguration`
resource containing the details for accessing and running on your target
cluster. See
[configuring the vllm_performance actuator](#configuring-the-vllm_performance-actuator)
for more.

This command will provision the deployment for the specified entity, using your
indicated actuator configuration, run the benchmark, and print results.

> [!TIP] vLLM deployment example
>
> See
> [the vLLM deployment exploration example](../examples/vllm-performance-full.md)
> for details on how to explore many deployment configurations.

---

## Configuring the vllm_performance actuator

You can configure how the `vllm_performance` actuator creates, manage, and
monitor vLLM deployments on a Kubernetes/OpenShift cluster. This configuration
covers several needs:

- **Cluster targeting and permissions**: Specify the OpenShift/Kubernetes
  namespace and optionally node selectors, secrets, and templates to match your
  cluster resources.
- **Secure access**: Pass required HuggingFace tokens, set up image pull
  secrets, control in-cluster or remote execution, and toggle SSL verification.
- **Experiment protocol and retries**: Configure retry logic and YAML templates
  for deployments and services used by the actuator.
- **Deployment resource management**: Limit the number of concurrent deployments
  and control automated clean-up.

You supply this configuration information as an `ado`
[`actuatorconfiguration` resource](../../resources/actuatorconfig.md),
which is a YAML file with the configuration options. An example is:

<!-- markdownlint-disable line-length -->

```yaml
actuatorIdentifier: vllm_performance #The actuator the configuration is for
metadata:
  description: "Actuator config for vLLM LLM benchmarking"
  name: demo-vllm-perf
parameters:
  benchmark_retries: 3                  # Number of benchmark attempts (see Failure Handling)
  developer_mode: false                 # Set to true to skip automatic dependency installation (see Developer Mode)
  free_environment_ttl: 300             # Seconds before idle Kubernetes deployments are garbage-collected (0 = delete immediately)
  gc_force_delete: false                # Set to true to force-delete stuck environments after gc_force_delete_threshold GC cycles
  gc_force_delete_threshold: 3          # GC cycles before force-delete is triggered (only used when gc_force_delete: true)
  hf_token: "<YOUR_HUGGINGFACE_TOKEN>"  # Required for pulling some models
  image_pull_secret_name: ""            # Optional image pull secret
  in_cluster: false                     # Set to true if running from within the cluster
  max_environments: 1                   # Max concurrent vLLM deployments
  namespace: "mynamespace"              # OpenShift/K8s namespace to deploy into
  node_selector:                        # A dictionary of Kubernetes node_selector key:value pairs
    "kubernetes.io/hostname":"gpunode01"
  pvc_name: null                        # Name of existing PVC to use. If null/omitted a temporary PVC is created
  retries_timeout: 5                    # Seconds between retries (exponential backoff)
  verify_ssl: false                     # Whether to verify HTTPS endpoints
```

<!-- markdownlint-enable line-length -->

If the above YAML was saved to a file called `vllm_config.yaml` you would create
the configuration using

```commandline
ado create actuatorconfiguration -f vllm_config.yaml
```

> [!WARNING] namespace
>
> The critical parameter you must set in the configuration is `namespace`

<!-- markdownlint-disable-next-line MD028 -->

> [!WARNING] GPU type
>
> The GPU type to use in an experiment is set via the experiment itself
> (`vllm-bench-deployment`). **Do not** set this via the `node_selector`
> parameter of the configuration.

<!-- markdownlint-disable-next-line MD028 -->

> [!TIP] Further details
>
> For further details on specific options and advanced behavior see:
>
> - [Maximum number of deployments](#maximum-number-of-deployments) (details on
>   `max_environments`)
> - [Kubernetes environment free pool and garbage collection](#environment-free-pool-and-garbage-collection)
>   (details on `free_environment_ttl`)
> - [Handling benchmark failures](#handling-benchmark-failures) and
>   [Deployment Clean-Up](#deployment-clean-up)
> - [Grouped sampling for efficient deployment usage](#grouped-sampling-for-efficient-deployment-usage)

### OpenTelemetry Observability

The `otlp_traces_endpoint` parameter enables distributed tracing for vLLM
deployments, allowing you to monitor and analyze request lifecycles through
OpenTelemetry-compatible observability platforms.

**Configuration:**

Add the `otlp_traces_endpoint` parameter to your actuatorconfiguration:

### Multiple configurations

You can create multiple `actuatorconfiguration`s for the `vllm_performance`
actuator. Each configuration captures the cluster-specific, security-sensitive,
and experiment-relevant settings necessary for the actuator to operate in a
given environment. Each configuration will have a different id and you can
choose the one to use when submitting an operation or single experiment that
uses the `vllm_performance` actuator.

> [!TIP] Getting a default configuration
>
> You can generate a default configuration via the ado CLI:
>
> ```shell
> ado template actuatorconfiguration --actuator-identifier vllm_performance \
>                                    --output-file actuatorconfiguration.yaml
> ```

### Developer Mode

The `developer_mode` configuration option controls whether the actuator
automatically installs vLLM and GuideLLM dependencies in the Ray task
environment when executing benchmark experiments.

**Default behavior (`developer_mode: false`):**

By default, when submitting an experiment, the actuator automatically installs
the required benchmarking dependencies (vLLM or GuideLLM) in the Ray worker's
Python environment where the benchmark will run. This ensures that benchmark
experiments can execute even if these packages are not pre-installed in your Ray
cluster or local environment. The actuator intelligently selects which tool to
install based on the experiment type:

- For experiments using vLLM's built-in benchmarking (`vllm-bench-deployment`,
  `vllm-bench-endpoint`), it installs `ado-vllm-performance[vllm]`
- For experiments using GuideLLM (`guidellm-bench-deployment`,
  `guidellm-bench-endpoint`), it installs `ado-vllm-performance[guidellm]`

> [!NOTE] Deployment vs. Benchmark environment
>
> The `developer_mode` flag only affects the Ray task environment where
> benchmarks are executed. It does **not** affect vLLM deployments created on
> Kubernetes/OpenShift, which use their own Docker images with vLLM
> pre-installed.

**Developer mode (`developer_mode: true`):**

When enabled, the actuator skips automatic dependency installation in the Ray
task environment. This is useful during development when:

- Benchmarking dependencies are already installed in your Ray environment
- You want to avoid the overhead of repeated installations during iterative
  testing
- You're working with custom or modified versions of vLLM or GuideLLM for
  benchmarking

> [!WARNING] Requirements for developer mode
>
> When using `developer_mode: true`, you must ensure that:
>
> - The required benchmarking tools (vLLM's `vllm bench serve` and/or GuideLLM)
>   are already installed in the Python environment where Ray tasks execute
> - The installed versions are compatible with the actuator
>
> If dependencies are missing, benchmark experiments will fail with import
> errors.

**Example configuration with developer mode:**

```yaml
actuatorIdentifier: vllm_performance
metadata:
  name: dev-vllm-config
parameters:
  developer_mode: true # Skip automatic dependency installation
  namespace: "mynamespace"
  # ... other parameters
```

> [!NOTE] Backward compatibility
>
> Existing actuator configurations that don't specify `developer_mode` will
> automatically default to `false`, maintaining the current behavior of
> automatic dependency installation.

---

## vLLM deployment management

### The `in_cluster` configuration option

The `in_cluster` option in your `actuatorconfiguration` tells the
`vllm_performance` actuator how to communicate with the target Kubernetes or
OpenShift cluster when running `vllm-bench-deployment`.

If running `ado` from outside the Kubernetes/OpenShift cluster where the
deployments will be created, leave `in_cluster: false` (the default).

Set `in_cluster: true` if your `ado` operation will be run on a **remote Ray
cluster that is in the same Kubernetes/OpenShift cluster** as your vLLM
deployments. This configuration maximizes efficiency for large-scale,
distributed benchmarking. For a detailed guide on running `ado` remotely on a
Ray cluster, including environment and package setup, see
[Running ado remotely](../advanced/remote-execution.md).

> [!IMPORTANT] RayCluster permissions
>
> If running with `in_cluster=True`, your RayCluster **must** be configured so
> that jobs launched by `ado` have permissions to create and manage Kubernetes
> deployments, pods, and services. For configuring the necessary ServiceAccount,
> roles, and permissions, see our
> [documentation on deploying RayClusters for `ado`](../advanced/backend-services.md).

<!-- markdownlint-disable-next-line MD028 -->

> [!TIP] Installing the `vllm_performance` actuator on a remote RayCluster
>
> If the `ado-vllm-performance` actuator is not installed in the image used by
> the RayCluster you can have
> [ray install it following this guide](../advanced/remote-execution.md).
>
> In particular, if a compatible version of vLLM and GuideLLM is not installed
> in the image this step will require installing vLLM (so `vllm bench serve` is
> available) and GuideLLM on each RayCluster node. This can take some time so
> you may see the `ado` `operation` output "hang" while this is happening.

### Maximum number of deployments

The actuator configuration parameter `max_environments` controls how many
concurrent vLLM deployments will be created. The default is 1.

When experiments are requested, if an existing deployment cannot be used a new
environment is created as long as `max_environments` has not been reached. If it
has been reached, then the actuator waits for an existing environment to become
idle, at which point it is deleted and the new environment is created.

Some notes:

<!-- markdownlint-disable MD007 -->

- `max_environments` deployments are always created before any are deleted
  - Idle environments are returned to a free pool and reused for compatible
    subsequent experiments, minimising the cost of redeploying
  - Idle environments in the free pool are eventually garbage-collected (see
    [Environment free pool and garbage collection](#environment-free-pool-and-garbage-collection))
- Environment creation is serialized - If `max_environments` is reached and all
are active, the first experiment that requires a new environment will block.
Subsequent experiment requests will queue behind it in FIFO order until it can
proceed (i.e. delete an existing environment and create the one it needs)
<!-- markdownlint-enable MD007 -->

### Environment free pool and garbage collection

When a deployment finishes being used by an experiment it is not deleted
immediately. Instead it is returned to a **free pool** so it can be
reused by a later experiment that requires the same configuration, saving the
cost of redeploying the same model.

The `free_environment_ttl` parameter controls how long (in seconds) an idle
deployment may stay in the free pool before it is garbage-collected:

| `free_environment_ttl` value | Behaviour |
| --- | --- |
| `300` (default) | Idle deployments are kept for up to 5 minutes, then deleted automatically |
| Any positive integer | Idle deployments are kept for that many seconds, then deleted |
| `0` | No free pool — deployments are deleted immediately when they finish |

**How garbage collection works (`free_environment_ttl > 0`):**

A background task runs periodically (at most every 60 seconds, or every
`free_environment_ttl` seconds if smaller) and deletes any free environment
that has been idle for longer than `free_environment_ttl`. If a K8s API call
fails for a given environment, it is kept in the pool and retried on the next
GC cycle.

After a normal delete is issued, the GC continues to check whether the
Kubernetes Deployment object has disappeared. If it is still present on the
next GC cycle a warning is logged and the check is repeated — indefinitely by
default. This covers the common case where a stuck pod or finalizer delays
termination but eventually resolves on its own.

**Force-delete for stuck environments (`gc_force_delete: true`):**

If an environment remains present in Kubernetes for longer than expected you
can opt in to automatic force-deletion. When `gc_force_delete: true` is set,
after `gc_force_delete_threshold` GC cycles (default `3`) the GC will:

1. Delete the **Service**.
2. Clear finalizers and delete each **Pod** with `grace_period_seconds=0`.
3. Clear finalizers and delete the **Deployment** with `grace_period_seconds=0`.

The environment is then removed from the watch list regardless of whether the
force-delete succeeded.

> [!CAUTION] Force-delete is destructive
>
> Force-deleting a pod bypasses graceful shutdown. Use this option only when
> environments are routinely getting stuck in Terminating and you are confident
> the workload can tolerate abrupt termination.

**Immediate deletion (`free_environment_ttl: 0`):**

Setting `free_environment_ttl: 0` disables the free pool entirely. Every
deployment is deleted as soon as the experiment using it completes. Use this
when you want to release cluster resources as quickly as possible and
deployment reuse is not a priority.

**Example — disable the free pool:**

```yaml
actuatorIdentifier: vllm_performance
metadata:
  name: no-pool-config
parameters:
  namespace: "mynamespace"
  max_environments: 2
  free_environment_ttl: 0   # delete deployments immediately on completion
```

**Example — enable force-delete for stuck environments:**

```yaml
actuatorIdentifier: vllm_performance
metadata:
  name: force-delete-config
parameters:
  namespace: "mynamespace"
  max_environments: 2
  free_environment_ttl: 300
  gc_force_delete: true       # force-delete stuck environments
  gc_force_delete_threshold: 3  # after 3 GC cycles (~3 min with default TTL)
```

> [!NOTE] free pool and `max_environments`
>
> Free pool environments count toward the `max_environments` limit.
> When the limit is reached and a new environment is needed, the actuator
> evicts the oldest free environment to make room.

### Deployment parameter validation

The deployment parameters of an entity are validated before a vLLM deployment is
requested. If any value is invalid, no deployment is created and the entity gets
an error measurement describing the invalid values. Examples of invalid values
include an empty `image`, a negative `renderer_num_workers`, a `dtype` that vLLM
does not support, and a non-numeric `n_gpus`.

The on/off parameters `enforce_eager`, `skip_tokenizer_init`,
`language_model_only`, `enable_auto_tool_choice` and `enable_prefix_caching`
must be boolean-like: `0`/`1`, `true`/`false` or their string forms. In earlier
versions only the value `1` turned a parameter on and any other value, including
`None` and `2`, turned it off. These parameters now behave as follows:

- `None`, numbers other than `0` and `1` (for example `2`), and strings that are
  not boolean-like cause an error measurement instead of a deployment with the
  parameter turned off
- String values such as `"1"` and `"true"` turn the parameter on

Values within the declared domains of the experiments (`0` and `1`) are
unaffected.

### Handling benchmark failures

Once deployments are created and the vLLM health endpoint is responding to
requests (pod running, container ready), or 20 mins has elapsed, the actuator
runs `vllm bench serve` or GuideLLM against it. The 20min timeout is so the wait
won't pend forever in a case where something goes wrong in K8s that means the
health check will never pass.

When running the benchmark the actuator will try `benchmark_retries` times
backing off exponentially based on `retries_timeout` to run the benchmark
successfully. The retries may be required as it can happen for large models that
20 minutes is not sufficient for model download and load for serving. Since vLLM
bench itself waits 10 minutes for the endpoint to come up this means with
`benchmark_retries=3` (the default) there is roughly 50mins-1hr timeout for the
endpoint to become available.

### PVCs

#### `pvc_name` not given

If no `pvc_name` is set in the `actuatorconfiguration`, when an actuator
instance is created with this configuration, e.g., via `create operation` or
`run_experiment`, it creates a PVC called `vllm-support-$UUID` that is shared by
all deployments it creates. The `$UUID` is a randomly generated string that will
vary each time the actuator is created. When the `operation` or `run_experiment`
exits this PVC will be deleted.

#### `pvc_name` given

If a `pvc_name` is set in the `actuatorconfiguration`, when an actuator instance
is created with this configuration, e.g., via `create operation` or
`run_experiment`, it will look for an existing PVC with the given name. If the
PVC exists it will be used for all deployments the actuator instance creates.
When the `operation` or `run_experiment` exits this PVC will NOT be deleted. If
the PVC does not exist the actuator will exit with an error.

### Deployment Clean-Up

The `vllm_performance` actuator will automatically clean up all Kubernetes
resources associated with the vLLM deployments as it proceeds leaving at most
`max_environments` active at a time. On a graceful shutdown of the `ado` process
running the operation (CTRL-C, SIGTERM, SIGINT) active deployments will be
deleted before exit. On an uncontrolled shutdown (SIGKILL) you will need to
manually clean up any K8s deployments that were running at the time.

> [!IMPORTANT] PVC Deletion
>
> If the actuator created a PVC (i.e. `vllm-support-$UUID`) it will be deleted.
>
> If the actuator used an existing PVC it will not be deleted.

### Kubernetes resource templates

The `vllm_performance` actuator creates Kubernetes resources based on a set of
template YAML files that are distributed with the actuator. The templates are
for:

- vLLM deployment
- PVC used by deployment pod
- vLLM service

You can use your own templates, by creating a vllm_performance
`actuatorconfiguration` resource with the following fields set to the path to
your templates.

```yaml
deployment_template: $PATH_RELATIVE_TO_WORKING_DIR
service_template: $PATH_RELATIVE_TO_WORKING_DIR
pvc_template: $PATH_RELATIVE_TO_WORKING_DIR
```

Then use this `actuatorconfiguration` resource when running operations with the
actuator.

The paths given are always interpreted relative to the working directory of
process using the actuator (where `ado create operation` or `run_experiment` is
executed).

> [!IMPORTANT] Custom templates and executing on remote RayClusters
>
> The template path must be accessible where the actuator is running. This is
> important to consider when running operation using `vllm_performance` on a
> remote RayCluster. To handle this we recommend:
>
> - Add the paths to the templates to
>   [the `additionalFiles` of the execution context YAML](../advanced/remote-execution.md#sending-additional-files)
> - Create an `actuatorconfiguration` with the relative paths to the templates
>   from this working directory

### Grouped sampling for efficient deployment usage

Creating and deleting vLLM deployments takes time. If you have limited number of
vLLM deployments that can be created concurrently, say one, then this can add
significant overhead if consecutive points being sampled require different
deployments. The
[grouped sampling](../operators/random-walk.md#enabling-grouping) feature of the
`random_walk` operator can be useful in this case. This allows configuring the
sampling so points that require a given vLLM deployment are submitted in a
batch.
