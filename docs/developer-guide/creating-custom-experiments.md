<!-- markdownlint-disable first-line-h1 -->

> [!NOTE]
>
> For a fully working example, see
> [search a space with an optimizer](../user-guide/examples/best-configuration-search.md)

`ado` enables you to use Python functions as experiments by registering them as
custom experiments using a decorator.

## The structure of a custom experiment package

Your custom experiment should be in a standard Python package e.g.

```text
$YOUR_REPO_NAME/
  pyproject.toml
  my_custom_experiment/ # Change to whatever name you like
    __init__.py
    # Python file with your decorated function(s) - can have any name
    experiments.py
```

In addition, you must register an entry-point to the group
`ado.custom_experiments` in your `pyproject.toml` so `ado` can find your
custom_experiment automatically:

```toml
[project.entry-points."ado.custom_experiments"]
#This should be python file with your decorated function(s).
my_experiment = "my_custom_package.experiments"
```

> [!NOTE]
>
> 1. You can have more than one decorated function in a module.
> 2. If you want to have functions in different modules you need to register
>    each module as an entrypoint.

## Decorating your custom experiment function

**To define a custom experiment, decorate your function with
`@custom_experiment`.**

In the simplest case:

- type your parameters using python `typing`
- return the output in a dictionary of key value pairs
- define the set of output property keys in the `output_property_identifiers`
  parameter of the decorator

<!-- prettier-ignore-start -->

```python
{%
   include "../../examples/density_example/density/density.py"
%}
```

<!-- prettier-ignore-end -->

**Experiment Naming:**

The experiment will be registered with the name of the decorated Python function
(e.g., `calculate_density`).

**Required Properties:**

Each positional parameter in the signature will become a required property.

**Return Value:**

The function must return a dictionary whose keys include at least one of the
output names you listed in `output_property_identifiers` (e.g., "density"
above), and the values are the measured results. If no keys in the dictionary
match the names in `output_property_identifiers`
the experiment result will be marked as invalid.

> [!NOTE]
>
> Only keys listed in `output_property_identifiers` are extracted from the
> returned dictionary, any extra keys are ignored.

**Property Domains:**

`ado` will infer the domains of your positional (non-keyword) inputs as follows:

- floats -> continuous domain over the real numbers
- ints -> discrete domain over the integers
- literal -> categorical domain whose values are the literal values

> [!IMPORTANT]
>
> If a positional parameter has a different type to above e.g.string `ado`
> cannot automatically determine a domain and you will get an exception on
> trying to use the function. In this case see
> [define the domain of input parameters](#defining-the-domains-of-required-properties)

### Keyword parameters and optional properties

Keyword parameters in your function signature will be converted to optional
properties of the custom experiment. The `parameterization` for the optional
properties is the value of keyword in the signature.

The domain inference rules are the same as given above with one addition, types
other than float,int and literal, are assigned an open categorical domain with a
single "known" value, the keyword parameters default.

---

## Using your custom experiment

### Adding your custom experiment to `ado`

To add your experiments to `ado`:

1. Install your package (e.g. `pip install -e .` in your package’s root).
2. Run:

   ```shell
   ado get experiments
   ```

All custom experiments are made available in `ado` through the special actuator
called `custom_experiments`. Your experiment will be listed under the
`custom_experiments` actuator using the function's name.

### Testing your custom experiment

You can test your custom experiment using the
[`run_experiment`](../user-guide/advanced/run-experiment.md) command line
tool. Save the following YAML to a file `point.yaml`

<!-- prettier-ignore-start -->

```yaml
{%
   include "../../examples/density_example/point.yaml"
%}
```

<!-- prettier-ignore-end -->

then execute:

```commandline
run_experiment point.yaml
```

### Using your custom experiment in a `discoveryspace`

To use a custom experiment in `discoveryspace` you specify it in its
`measurementspace` - exactly like other experiments.

Here is a toy example using the `calculate_density` custom experiment defined
above:

```yaml
entitySpace:
  - identifier: mass
    propertyDomain:
      domainRange: [1, 10]
      interval: 1
  - identifier: volume
    propertyDomain:
      domainRange: [1, 10]
experiments:
  - actuatorIdentifier: custom_experiments
    experimentIdentifier: calculate_density
```

---

## Advanced configuration of custom experiments

The simplest case described in
[decorating you custom experiment function](#decorating-your-custom-experiment-function)
is enough to get started with a custom experiment. However, if your function has
particular types or if you want to refine domain information you need to access
more advanced features of the decorator.

### Defining the domains of required properties

Python functions don't carry any domain information so in many cases the domain
inferred from the type will be too broad. In this case you can define the
domains explicitly in the decorator.

> [!IMPORTANT]
>
> Once you define one required property explicitly you must define them all
> explicitly.

Defining the domain explicitly enables:

- Better input validation when creating `spaces`
- Automated construction of relevant discovery spaces (via `ado template`)
- Control of what are considered required and optional properties
- Finer grained control of the domain (e.g. you can have a float parameter but
  make the domain discrete)

In the following example, we explicitly indicate that the mass and volume
parameters of our `calculate_density` function are positive numbers.

```python
from typing import Dict, Any
from ado.modules.actuators.custom_experiments import custom_experiment
from ado.schema.domain import PropertyDomain, VariableTypeEnum
from ado.schema.property import ConstitutiveProperty

mass = ConstitutiveProperty(
    identifier="mass",
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE,
        domainRange=[1, 100],
    ),
)
volume = ConstitutiveProperty(
    identifier="volume",
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE,
        domainRange=[1, 100],
    ),
)


@custom_experiment(
    required_properties=[mass, volume], output_property_identifiers=["density"]
)
def calculate_density(mass, volume) -> Dict[str, Any]:
    density_value = mass / volume if volume else None
    return {"density": density_value}
```

> [!NOTE]
>
> Every non-keyword parameter in your python function is **required**. However,
> you can make any keyword parameter required by adding it to
> required_properties parameter of the decorator

### Defining the domains of optional properties

Similarly to required properties you can define domains for the **optional
properties** via the `optional_properties` parameter to the decorator. This is
also a list of `ConstitutiveProperty` instances which define the parameters
domains. Default values for the optional properties must be given either in the
function signature i.e. as keyword args, or via the `parameterization` parameter
to the decorator.

> [!IMPORTANT]
>
> Once you define one optional property explicitly you must define them all
> explicitly. Similarly once you define the parameterization of an optional
> property explicitly you must define the all explicitly.

```python
round_result = ConstitutiveProperty(
    identifier="round_result",
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE,
    ),
)


@custom_experiment(
    required_properties=[mass, volume],
    # round_result will get its default value from the keyword arg
    optional_properties=[round_result],
    output_property_identifiers=["density"],
    metadata={"description": "Calculates density from mass and volume"},
)
def calculate_density(mass, volume, round_result: bool = False):
    density_value = mass / volume if volume else None
    if round_result and density_value is not None:
        density_value = round(density_value, 2)
    return {"density": density_value}
```

The above registers `round_result` as an optional properties of the experiment,
with its value in the function signature as the default parameterization.

### Using measurements from other experiments as inputs

A custom experiment can take a value measured by another experiment as an
input. Declare the input as an `ObservedProperty` in `required_properties`,
and name the function parameter after its **target property**. In the
following example, `calculate_buoyancy` uses the `density` measured by
`calculate_density`:

```python
from ado.modules.actuators.custom_experiments import custom_experiment
from ado.schema.observed_property import ObservedProperty
from ado.schema.property import AbstractPropertyDescriptor
from ado.schema.reference import ExperimentReference


@custom_experiment(
    required_properties=[mass, volume],
    output_property_identifiers=["density"],
    version="1.0.0",
)
def calculate_density(mass, volume):
    density_value = mass / volume if volume else None
    return {"density": density_value}


density = ObservedProperty(
    targetProperty=AbstractPropertyDescriptor(identifier="density"),
    experimentReference=ExperimentReference(
        experimentIdentifier="calculate_density",
        actuatorIdentifier="custom_experiments",
        experimentVersion="1.0.0",
    ),
)


@custom_experiment(
    required_properties=[volume, density],
    output_property_identifiers=["buoyancy"],
    version="1.0.0",
)
def calculate_buoyancy(volume, density):
    return {"buoyancy": volume * density * 9.81}
```

The `experimentReference` identifies the experiment that measures the value.
Across `ado`, experiments with the same major version are expected to produce
equivalent measurements of a property (see, for example,
[memoization](../resources/discovery-spaces.md#experiment-versions-and-memoization)
or
[experiment matching](../resources/metastore.md#how-experiments-are-paired-and-evaluated)).
So, in the above example, by setting the version
to `1.0.0`, a measurement from any `1.x` version of `calculate_density` can be
passed to `calculate_buoyancy`.

> [!IMPORTANT]
>
> Observed properties can't be inferred from the function signature, so an
> experiment with an observed input must declare all its required properties
> explicitly.

When `ado` runs the experiment on an entity:

- the entity must have **exactly one** value for each observed input. If it has
  more than one, the measurement of that entity is recorded as invalid.
- if the entity has no value for an observed input from any version of the
  experiment that measures it, the request fails with an error.
- if the entity only has values for an observed input from a different major
  version or parameterization of the experiment that measures it, the
  measurement of that entity is recorded as invalid.

Both experiments must be in the same `discoveryspace`, so that the input is
measured before the experiment that uses it. Two inputs can't map to the same
parameter: for example, two observed inputs with the same target property from
different experiments, or a constitutive property with the same name as an
observed input's target property. Listing the same property twice in
`required_properties` also raises `ValueError`.

### Declaring an experiment version

Use the `version` parameter of `@custom_experiment` to declare the
version of your experiment as a strict `MAJOR.MINOR.PATCH` SemVer string:

```python
@custom_experiment(
    output_property_identifiers=["density"],
    version="1.0.0",
)
def calculate_density(mass: float, volume: float):
    return {"density": mass / volume}
```

**Version bump rules:**

| Change type | Rule | Example |
| --- | --- | --- |
| Bug fix, refactoring, logging | No bump (PATCH is fine) | `1.0.0 → 1.0.1` |
| New output / input, same core behaviour | Minor bump | `1.0.0 → 1.1.0` |
| Mathematical / algorithmic change | **Major bump** | `1.0.0 → 2.0.0` |

<!-- markdownlint-disable no-blanks-blockquote -->

> [!IMPORTANT]
> Only the MAJOR version is encoded into the memoisation key
> (e.g. `calculate_density@v1-mass.5.0-volume.2.0`).  A major version bump
> means ado treats all previously cached results as belonging to a **different**
> experiment — they will not be reused.  Minor and patch bumps are transparent
> to the cache: results from `1.0.0` and `1.2.0` share the same cache key.

> [!NOTE]
> Experiments without a declared version emit a `DeprecationWarning` at
> registration time.  Adding `version` is strongly recommended for any
> experiment whose results will be persisted in a samplestore.

<!-- markdownlint-enable no-blanks-blockquote -->

#### Mixed-version sampleStores

When a sampleStore accumulates results from **both** `v1` and `v2` of the same
experiment (e.g. after a major bump), the observed property identifiers differ:

- `calculate_density@v1` results are stored under `calculate_density@v1-density`
- `calculate_density@v2` results are stored under `calculate_density@v2-density`

In CSV exports produced by `ado show samplestore`, these appear as **separate
columns**.  Entities measured under only one version will have `NaN` in the
other version's column.  This is intentional and correct — the two versions
represent different scientific definitions and their results are not
interchangeable.

---

### Supplying metadata

You can also supply a `metadata` dictionary to the "metadata" parameter of the
decorator. Use this to record experiment-level documentation, categories, etc.
This is illustrated in the above example.

---

### Configuring execution

The `custom_experiment` decorator exposes two parameters for controlling how a
custom experiment is executed by `ado`:

#### `use_ray`

If `True` (the default), the custom experiment will be run as a Ray remote
function. This allows multiple instances to execute in parallel across a Ray
cluster.

If `False`, only one instance of the custom experiment can execute at a time. In
addition, once an instance of the custom experiment is started no _other_ custom
experiments can run until it is finished

#### `ray_options`

> [!NOTE]
>
> If `use_ray` is False, the value of this parameter is ignored

<!-- markdownlint-disable-next-line MD028 -->

> [!WARNING]
>
> If the values given via `ray_options` don't match the expected types, or
> additional keys are specified, the decorator will raise an exception.

This optional parameter allows controlling how Ray schedules your custom
experiment and its execution environment. Its value is a dict with one or more
of the following keys:

- `num_cpus` (float): Number of CPUs to allocate to this experiment.
- `num_gpus` (float): Number of GPUs to allocate.
- `resources` (dict): Custom Ray resource assignments.
- `runtime_env` (dict): Ray runtime environment configuration.

For example,

```python
@custom_experiment(
    output_property_identifiers=["loss"],
    use_ray=True,
    ray_options={
        "num_cpus": 2,
        "num_gpus": 0.5,
        "runtime_env": {"env_vars": {"OMP_NUM_THREADS": "2"}},
    },
)
def my_heavy_exp(x, y):
    # ...
    pass
```

See the
[ray remote docs](https://docs.ray.io/en/latest/ray-core/api/doc/ray.remote.html)
for more information on these parameters.

## Using your decorated function in code

The decorated function can be called directly in Python as normal e.g.,

```python
result = calculate_density(8, 4)  # {'density': 2}
```

The `custom_experiment` decorator attaches the ado `Experiment` object generated
from the decoration as an attribute e.g.

```python
from ado.schema.experiment import Experiment

exp_obj: Experiment = calculate_density._experiment
print(exp_obj.identifier)  # e.g., 'calculate_density'
print(exp_obj.requiredProperties)
print(exp_obj.optionalProperties)
print(exp_obj.targetProperties)
```

When you call the decorated function, its arguments are automatically validated
against the required and optional inputs specified in the decorator, including
domain constraints. If you call it with missing, extra, or out-of-domain
arguments, the function will raise a `ValueError` describing what was invalid
and why. For example:

```python
# Value outside domain - an error will be raised
result = calculate_density(mass=0, volume=10)
```

## Next Steps

See
[search a space with an optimizer](../user-guide/examples/best-configuration-search.md)
for a complete practical workflow using custom experiments.
