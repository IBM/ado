# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import logging
import typing

import pydantic

from ado.modules.actuators.catalog import (
    ExperimentCatalog,
)
from ado.modules.actuators.errors import ExperimentVersionMismatchError
from ado.schema.constraint import PropertyConstraint, constraints_as_rich_table
from ado.schema.entity import (
    CheckRequiredObservedPropertyValuesPresent,
    Entity,
)
from ado.schema.entityspace import (
    EntitySpaceRepresentation,
)
from ado.schema.experiment import (
    Experiment,
    ExperimentType,
    ParameterizedExperiment,
)
from ado.schema.observed_property import ObservedProperty
from ado.schema.property import AbstractPropertyDescriptor, ConstitutiveProperty
from ado.schema.reference import (
    ExperimentReference,
    identifier_for_parameterized_experiment,
    reference_string_from_fields,
)
from ado.schema.request import MeasurementRequest
from ado.schema.virtual_property import VirtualObservedProperty
from ado.utilities.logging import configure_logging
from ado.utilities.rich import render_to_string

if typing.TYPE_CHECKING:
    from rich.console import RenderableType

configure_logging()

moduleLogger = logging.getLogger("SpaceModule")


class MeasurementSpaceConfiguration(pydantic.BaseModel):
    """A standalone representation of a measurement space.

    This configuration does not require external actuators to provide experiment details.
    """  # noqa: DOC601, DOC603

    experiments: list[ExperimentType]

    @property
    def observedProperties(self) -> list[ObservedProperty]:

        import itertools

        return list(itertools.chain(*[e.observedProperties for e in self.experiments]))


class MeasurementSpace:
    """Describes the experiments and observed properties that can be measured.

    Args:
        configuration: A MeasurementSpaceConfiguration object describing the space.
    """

    @classmethod
    def measurementSpaceFromSelection(
        cls,
        selectedExperiments: list[ExperimentReference],
        experimentCatalogs: list[ExperimentCatalog] | None = None,
    ) -> "MeasurementSpace":
        """A class method to create a MeasurementSpace that uses the actuator registry to find the selected experiments.

        This is useful as it is easier to let user specify experiments in an abbreviated form and then
        leverage the registry.

        Note: programmatically it is easier to create a MeasurementSpace directly using a MeasurementSpaceConfiguration
        as it removes dependencies on the actuators.

        Args:
            selectedExperiments: References to the experiments to include;
                all properties of each referenced experiment are used.
            experimentCatalogs: Supplementary catalogs searched after the registered actuator
                catalog for each reference. Each reference must name a registered actuator;
                use this for replay-backed external catalogs (experiments stored under the
                ``replay`` actuator with no executing actuator plugin).

        Returns:
            A new MeasurementSpace configured with the selected experiments.

        Raises:
            ExperimentVersionMismatchError: If the requested experiment version does not match.
            ado.modules.actuators.errors.UnexpectedCatalogRetrievalError: If retrieving the catalog fails.
            ado.modules.actuators.errors.UnknownActuatorError: If the actuator is not registered.
            ado.modules.actuators.errors.UnknownExperimentError: If the experiment is not found.
        """

        # Validate parameterization for the provided experiment references
        for experiment_reference in selectedExperiments:
            experiment_reference.validate_parameterization()

        log = logging.getLogger("measurement-space-from-selection")
        experiments = []
        log.debug(f"processing {selectedExperiments}")

        import ado.modules.actuators.registry

        log.debug("Getting global registry")
        globalRegistry = (
            ado.modules.actuators.registry.ActuatorRegistry.globalRegistry()
        )
        log.debug(f"Got global registry {globalRegistry}")

        # First get all the experiments
        processedReferences = []  # Keeps track of what references have been examined. Prevents include experiment with multiple properties multiple times
        for ref in selectedExperiments:
            log.debug(f"looking for experiment {ref}")
            try:
                experiment = globalRegistry.experimentForReference(
                    ref,
                    experimentCatalogs,
                    match_on="fully_qualified_version",
                    resolve=True,
                )
            except (
                ado.modules.actuators.errors.UnknownExperimentError,
                ado.modules.actuators.errors.UnknownActuatorError,
                ado.modules.actuators.errors.UnexpectedCatalogRetrievalError,
                ExperimentVersionMismatchError,
            ):
                raise
            else:
                experiments.append(experiment)
                processedReferences.append(ref)

            log.debug(experiments)

        # Validate and apply parameterization to the experiments

        # Now create the measurement space from the properties
        log.debug("Experiments are:")
        for experiment in experiments:
            log.debug(
                f"{experiment}. {[p.identifier for p in experiment.targetProperties]}"
            )

        return MeasurementSpace(
            configuration=MeasurementSpaceConfiguration(experiments=experiments)
        )

    @classmethod
    def measurementSpaceFromExperimentReferences(
        cls,
        experimentReferences: list[ExperimentReference],
    ) -> "MeasurementSpace":
        """Create a MeasurementSpace from a list of ExperimentReference objects.

        Args:
            experimentReferences: List of ExperimentReference objects describing
                the experiments to include in the measurement space.

        Returns:
            A new MeasurementSpace configured for the given experiment references.
        """
        return cls.measurementSpaceFromSelection(
            selectedExperiments=experimentReferences
        )

    def __init__(self, configuration: MeasurementSpaceConfiguration) -> None:
        self.log = logging.getLogger("measurement-space")

        self._observedProperties = configuration.observedProperties
        self._experiments = configuration.experiments
        self._experimentReferences = [e.reference for e in self._experiments]

        self.log.debug(
            f"Observed properties in measurement space are "
            f"{[op.identifier for op in self._observedProperties]}"
        )

    def __rich__(self) -> "RenderableType":
        """Render this measurement space using rich.

        Returns:
            A rich renderable representing the measurement space.
        """
        import pandas as pd
        import rich.box
        from rich.console import Group
        from rich.panel import Panel
        from rich.text import Text

        from ado.utilities.pydantic import semver_major
        from ado.utilities.rich import dataframe_to_rich_table

        content = []

        def parameterization_string(
            e: Experiment | ParameterizedExperiment,
        ) -> str | None:
            """Return the parameterization suffix, or None for a base Experiment.

            Args:
                e: The experiment to describe.

            Returns:
                The parameterization suffix string, or None if not parameterized.
            """
            return (
                identifier_for_parameterized_experiment("", e.parameterization)[1:]
                if isinstance(e, ParameterizedExperiment)
                else None
            )

        # Experiments overview table
        data = [
            [
                reference_string_from_fields(e.actuatorIdentifier, e.identifier),
                f"v{semver_major(e.version)}" if e.version is not None else None,
                parameterization_string(e),
            ]
            for e in self.experiments
        ]
        df = pd.DataFrame(
            data,
            columns=["base identifier", "required major version", "parameterization"],
        )
        content.extend(
            [
                Text("Experiments:", style="bold"),
                Panel(dataframe_to_rich_table(df), box=rich.box.SIMPLE_HEAD),
            ]
        )

        # Detailed experiment info
        for e in self.experiments:
            exp_content = []

            # Inputs table
            data = [
                [p.identifier, "required", None, "na"] for p in e.requiredProperties
            ]
            data += [
                [
                    p.identifier,
                    "optional",
                    e.valueForOptionalProperty(p.identifier).value,
                    (
                        e.valueForOptionalProperty(p.identifier)
                        not in e.defaultParameterization
                    ),
                ]
                for p in e.optionalProperties
            ]
            df = pd.DataFrame(
                data, columns=["parameter", "type", "value", "parameterized"]
            )
            interface_text = Text()
            interface_text.append("Expected Interface", style="bold")

            if e.version:
                interface_text.append(f" (from v{e.version})\n")
            else:
                interface_text.append("\n")

            exp_content.extend(
                [
                    interface_text,
                    Text("Inputs:", style="bold"),
                    Panel(dataframe_to_rich_table(df), box=rich.box.SIMPLE_HEAD),
                ]
            )

            # Outputs table
            data = [[op.targetProperty.identifier] for op in e.observedProperties]
            df = pd.DataFrame(data, columns=["target property"])
            exp_content.extend(
                [
                    Text("Outputs:", style="bold"),
                    Panel(dataframe_to_rich_table(df), box=rich.box.SIMPLE_HEAD),
                ]
            )

            if e.constraints:
                exp_content.extend(
                    [
                        Text("Constraints:", style="bold"),
                        Panel(
                            constraints_as_rich_table(e.constraints),
                            box=rich.box.SIMPLE_HEAD,
                        ),
                    ]
                )

            content.extend(
                [
                    Panel(
                        Group(*exp_content),
                        title=Text(
                            (
                                str(e.major_version_parameterized_identifier)
                                if isinstance(e, ParameterizedExperiment)
                                else e.major_version_identifier
                            ),
                            style="bold green",
                        ),
                        box=rich.box.HORIZONTALS,
                    ),
                    Text(),
                ]
            )

        return Group(*content)

    @property
    def selfContainedConfig(
        self,
    ) -> MeasurementSpaceConfiguration:

        return MeasurementSpaceConfiguration(experiments=self.experiments)

    @property
    def experimentReferences(
        self,
    ) -> list[ExperimentReference]:

        return self._experimentReferences.copy()

    @property
    def experiments(self) -> list[Experiment | ParameterizedExperiment]:

        return self._experiments.copy()

    @property
    def experiment_constraints(
        self,
    ) -> dict[ExperimentReference, tuple[PropertyConstraint, ...]]:
        """Return the constraints of each experiment in the measurement space.

        Returns:
            A dict mapping each experiment's reference to its constraints.
            Experiments without constraints are omitted.
        """

        return {
            experiment.reference: experiment.constraints
            for experiment in self._experiments
            if experiment.constraints
        }

    @property
    def supported_experiments(self) -> list[Experiment]:
        return [e for e in self._experiments if not e.deprecated]

    @property
    def deprecated_experiments(self) -> list[Experiment]:
        return [e for e in self._experiments if e.deprecated]

    @property
    def has_deprecated_experiments(self) -> bool:
        return any(e.deprecated for e in self._experiments)

    @property
    def independentExperiments(self) -> list[Experiment]:
        """Returns experiments in the measurement space that do not depend on others"""

        return [e for e in self._experiments if len(e.requiredObservedProperties) == 0]

    @property
    def dependentExperiments(self) -> list[Experiment]:
        """Returns experiments in the measurement space that depend on others"""

        return [e for e in self._experiments if len(e.requiredObservedProperties) > 0]

    @property
    def isConsistent(self) -> bool:
        """Returns True if the measurement space contains all properties required for all measurements

        That is, for every experiment in the space depending on others, those experiments (or parameterized versions of them) are in the space.

        Important: The presence of an experiment required by another experiment, is determined by matching base experiment identifiers.
        For example, if "experiment_req" is required by another experiment, presence of any parameterization of experiment-req is consistent
        e.g. experiment_req-optionalParam.customValue would match
        """

        missingDependencies = []
        known_base_experiments = [
            r.experimentIdentifier for r in self._experimentReferences
        ]
        for e in self.dependentExperiments:
            missing = [
                d.experimentReference.experimentIdentifier
                for d in e.requiredObservedProperties
                if d.experimentReference.experimentIdentifier
                not in known_base_experiments
            ]
            if len(missing) > 0:
                self.log.warning(
                    f"Experiment {e} depends on {missing} but no parameterizations of these experiments "
                    f"(default or custom) are present in this space"
                )
                missingDependencies.extend(missing)

        return len(missingDependencies) == 0

    def propertyWithIdentifierInSpace(
        self,
        identifier: str,
        format: typing.Literal["any", "target", "observed"] = "any",
    ) -> bool:
        """Returns True if the space contains a property with the given identifier

        Args:
            identifier: The property identifier to check
            format: The format to check - "any", "target", or "observed"
                - "any" (default): Checks both target and observed properties, plus virtual properties
                - "target": Only checks target properties
                - "observed": Only checks observed properties and virtual properties based on observed

        Returns:
            bool: True if the identifier is found in the specified format, False otherwise

        Note:
            Virtual property identifiers (base-aggregation, e.g. foo-mean) are checked for
            all formats: "target" matches when base is a target property, "observed" when
            base is an observed property, and "any" when base is either.
        """
        # Build set of property identifiers to check based on format
        identifiers_to_check: set[str] = set()
        if format in {"target", "any"}:
            identifiers_to_check.update(
                {op.targetProperty.identifier for op in self.observedProperties}
            )

        if format in {"observed", "any"}:
            identifiers_to_check.update(
                {op.identifier for op in self.observedProperties}
            )

        # Check if identifier is in the set
        if identifier in identifiers_to_check:
            return True

        # If not found, check if it's a virtual property (observed-based or target-based)
        # For format "target", identifiers_to_check has target ids only, so virtual
        # target identifiers (e.g. foo-mean) match when base foo is a target property.
        # For format "observed", identifiers_to_check has observed ids, so virtual
        # observed identifiers match. For "any", both are present.
        if format in {"any", "observed", "target"}:
            try:
                prop, _ = VirtualObservedProperty.parseIdentifier(identifier)
            except ValueError:
                return False
            else:
                return prop in identifiers_to_check

        return False

    def dependentExperimentsThatCanBeAppliedToEntity(
        self, entity: Entity, excludeApplied: bool = True
    ) -> list[Experiment]:
        """Returns a list of dependent Experiments which can be applied to entity given its currently known properties.

        Args:
            entity: An Entity instance
            excludeApplied: If True Experiments which have already been applied to entity are not returned

        Returns:
            A list of the dependent Experiment instances that can be applied to the entity.
            If the space has no dependent Experiment this method will always return an empty list.
        """

        experiments = []
        for d in self.dependentExperiments:
            if CheckRequiredObservedPropertyValuesPresent(entity, d, exactMatch=False):
                if len(entity.propertyValuesFromExperiment(d)) == 0:
                    self.log.debug(
                        f"Experiment {d.identifier} "
                        f"can be applied to {entity} and has not been calculated"
                    )
                    experiments.append(d)
                else:
                    self.log.debug(
                        f"Experiment {d.identifier} has already been applied to {entity}"
                    )
                    if excludeApplied is not True:
                        experiments.append(d)
            else:
                self.log.debug(
                    f"Can not apply experiment {d.identifier} to {entity} "
                    f"as required input data missing"
                )

        return experiments

    def dependentExperimentsThatCanBeAppliedAfterMeasurementRequest(
        self, measurementRequest: MeasurementRequest
    ) -> dict[Experiment, list[Entity]]:
        """Returns information about which experiments can be applied to which entities based on the results of a measurementRequest.

        Which Experiments can be applied depends on if an Entity has values for the required properties.
        Note, this does not consider if a result for this experiment for an entity already exists.

        Args:
            measurementRequest: An MeasurementRequest instance

        Returns:
            A dictionary whose keys are Experiment instances and whose values are lists of entities that experiment can be applied to.
        """

        inputExperimentReference = measurementRequest.experimentReference
        self.log.debug(f"Input Experiment Reference {inputExperimentReference}.")

        inputExperiment = self.experimentForReference(inputExperimentReference)

        entities = measurementRequest.entities
        experimentsMap = {}
        for d in self.dependentExperiments:
            # Check if the inputExperiment measures the required properties of this experiment
            if d.experimentProvidesRequirements(inputExperiment, exactMatch=False):
                for entity in entities:
                    if CheckRequiredObservedPropertyValuesPresent(
                        entity, d, exactMatch=False
                    ):
                        if len(entity.propertyValuesFromExperiment(d)) == 0:
                            self.log.info(
                                f"Experiment {d.identifier} "
                                f"can be applied based on {measurementRequest} to {entity}. No results exist for this experiment"
                            )
                        else:
                            self.log.debug(
                                f"Experiment {d.identifier} "
                                f"can be applied to {entity} based on {measurementRequest}. A result already exists for this experiment "
                                f"has already completed"
                            )

                        if experimentsMap.get(d) is None:
                            experimentsMap[d] = []

                        experimentsMap[d].append(entity)

                    else:
                        self.log.info(
                            f"Can not calculate Experiment {d.identifier} for {entity} "
                            f"as required input property values are not present in entity"
                        )
                        for p in d.requiredObservedProperties:
                            if entity.valueForProperty(p) is None:
                                self.log.debug(f"Value for property {p} is not present")
            else:
                if len(d.requiredObservedProperties) > 0:
                    self.log.info(
                        f"Can not calculate Experiment {d.identifier} "
                        f"based on {measurementRequest} as the experiment {measurementRequest.experimentReference} does not provide all required data"
                    )

        return experimentsMap

    def compatibleEntitySpace(self) -> EntitySpaceRepresentation:
        """Return an entity space compatible with the experiments.

        The dimensions are the constitutive properties required by any experiment,
        in order of first appearance, with the metadata of the first definition.
        The domain of each dimension is the intersection of its domains across
        every experiment that declares the property as required or optional.

        Returns:
            An entity space representation compatible with the experiments in the measurement space.

        Raises:
            ValueError: If an experiment has a custom parameterization for a property
                required by an experiment in the space, or if the domains of a
                property across experiments have no point in common.
        """

        # Note: the constitutive properties are not hashable due to ProbabilityFunction
        dimensions: dict[str, ConstitutiveProperty] = {}
        for experiment in self.experiments:
            for constitutive_property in experiment.requiredConstitutiveProperties:
                dimensions.setdefault(
                    constitutive_property.identifier, constitutive_property
                )

        for experiment in self.experiments:
            if not isinstance(experiment, ParameterizedExperiment):
                continue
            for value in experiment.parameterization:
                if value.property.identifier in dimensions:
                    raise ValueError(
                        f"The property {value.property.identifier} is required by an experiment "
                        f"in the measurement space but also has a custom parameterization. "
                        f"It is inconsistent for a property to have a custom parameterization in the measurement space "
                        f"and also be a dimension of the entityspace.\n"
                        f"The experiment with the custom parameterization is:\n{render_to_string(experiment)}"
                    )

        domains = {
            identifier: constitutive_property.propertyDomain
            for identifier, constitutive_property in dimensions.items()
        }
        for experiment in self.experiments:
            for constitutive_property in (
                *experiment.requiredConstitutiveProperties,
                *experiment.optionalProperties,
            ):
                if constitutive_property.identifier not in domains:
                    continue
                current_domain = domains[constitutive_property.identifier]
                shared_domain = current_domain.intersection(
                    constitutive_property.propertyDomain
                )
                if shared_domain is None:
                    raise ValueError(
                        f"Cannot create an entity space for property {constitutive_property.identifier} as its domains "
                        f"in the measurement space's experiments are incompatible: the "
                        f"{current_domain.variableType} domain {current_domain.compact_representation()} and the "
                        f"{constitutive_property.propertyDomain.variableType} domain "
                        f"{constitutive_property.propertyDomain.compact_representation()} have no values in common"
                    )
                domains[constitutive_property.identifier] = shared_domain

        return EntitySpaceRepresentation(
            constitutiveProperties=[
                constitutive_property.model_copy(
                    update={"propertyDomain": domains[identifier]}
                )
                for identifier, constitutive_property in dimensions.items()
            ]
        )

    def checkEntitySpaceCompatible(
        self, entitySpace: "EntitySpaceRepresentation", strict: bool = True
    ) -> bool:
        """Checks if all required experiment inputs are in the entity space.

        If strict is True also checks that all entitySpace dimensions are required for at least one experiment
        i.e. there are no redundant dimensions.

        Args:
            entitySpace: The entity space to check against the experiments' requirements.
            strict: If True, also require that every entity space dimension is required by at least one experiment.

        Returns:
            True if the entity space is compatible with the measurement space.

        Raises:
            ValueError: On first identified incompatibility between entity space and measurement space.
            Exception: If an unexpected error occurs during subdomain checks.
        """

        retval = True
        for e in self.experiments:
            for cp in e.requiredConstitutiveProperties:
                # Using normal equivalence (in, ==) ConstitutiveProperty will compare the domains
                # Here we just want to check the identifiers
                if cp.identifier not in [
                    p.identifier for p in entitySpace.constitutiveProperties
                ]:
                    raise ValueError(
                        f"Identified that a required constitutive property for an experiment, {cp.identifier}, is not in the entity space. "
                        f"The entity space given was:\n{render_to_string(entitySpace)}"
                    )
                if cp.propertyDomain:
                    # Check the entity spaces domain for the CP is compatible with the experiments
                    entitySpaceCP = entitySpace.propertyWithIdentifier(cp.identifier)
                    try:
                        if not entitySpaceCP.propertyDomain.isSubDomain(
                            cp.propertyDomain
                        ):
                            raise ValueError(
                                "Identified an entity space dimension not compatible with the measurement space requirements."
                                f"\nMeasurement Space Property: {render_to_string(cp)}"
                                f"\nEntity Space Dimension: {render_to_string(entitySpaceCP)}"
                            )
                    except Exception as error:
                        print(error)
                        print(f"The experiment property was: {render_to_string(cp)}")
                        print(
                            f"The entity space property was: {render_to_string(entitySpaceCP)}"
                        )
                        raise

            # Check if any of the optional properties are in the entity space
            for cp in e.optionalProperties:
                if cp.propertyDomain:
                    entitySpaceCP = entitySpace.propertyWithIdentifier(cp.identifier)
                    if entitySpaceCP is not None:
                        # Check the entity spaces domain for the CP is compatible with the experiments
                        if not entitySpaceCP.propertyDomain.isSubDomain(
                            cp.propertyDomain
                        ):
                            raise ValueError(
                                "Identified an entity space dimension not compatible with the measurement space requirements."
                                f"\nMeasurement Space Property: {render_to_string(cp)}"
                                f"\nEntity Space Dimension: {render_to_string(entitySpaceCP)}"
                            )

                        # Check that this property does not also have a custom parameterization
                        if isinstance(
                            e, ParameterizedExperiment
                        ) and entitySpaceCP.identifier in [
                            v.property.identifier for v in e.parameterization
                        ]:
                            raise ValueError(
                                f"Identified an entity space dimension, {entitySpaceCP}, that also has a custom parameterization in the measurement space. "
                                f"It is inconsistent for a property to have a custom parameterization in the measurement space and also be a dimension of the entityspace.\n"
                                f"The experiment with the custom parameterization is:\n{render_to_string(e)} "
                            )

        if strict:
            required_input_properties = [
                prop.identifier
                for e in self.experiments
                for prop in e.requiredConstitutiveProperties
            ]
            optional_input_properties = [
                prop.identifier
                for e in self.experiments
                for prop in e.optionalProperties
            ]
            all_props = required_input_properties + optional_input_properties
            for cp in entitySpace.constitutiveProperties:
                if cp.identifier not in all_props:
                    raise ValueError(
                        f"Identified an entity space dimension, {cp}, that is not required for any experiment in the measurement space and is hence redundant {all_props}"
                    )

        return retval

    def observedPropertiesForExperimentReference(
        self,
        experimentReference: ExperimentReference,
    ) -> list[ObservedProperty]:
        """Return observed properties associated with the reference.

        Args:
            experimentReference: The reference of the experiment.

        Returns:
            A list of observed properties associated with the experiment reference.
        """
        return [
            op
            for op in self._observedProperties
            if op.experimentReference == experimentReference
        ]

    def observedPropertiesForExperiment(
        self, experiment: Experiment
    ) -> list[ObservedProperty]:
        """Return observed properties measured by the experiment.

        IMPORTANT: This may be a subset of the properties of experiment.

        Args:
            experiment: The experiment whose observed properties are returned.

        Returns:
            A list of observed properties measured by the experiment.
        """

        return self.observedPropertiesForExperimentReference(experiment.reference)

    @property
    def targetProperties(
        self,
    ) -> list[AbstractPropertyDescriptor]:
        """Returns a list of AbstractProperties in the measurement space"""

        # If more that one observed property measures same target we just need to
        # keep one of them
        mapping = {
            ap.identifier: ap for exp in self.experiments for ap in exp.targetProperties
        }
        target_ids = list(set(mapping.keys()))

        return [mapping[i] for i in target_ids]

    @property
    def observedProperties(
        self,
    ) -> list[ObservedProperty]:
        """Returns a list of ObservedProperties in the measurement space"""

        return self._observedProperties.copy()

    def experimentForReference(self, reference: ExperimentReference) -> Experiment:

        s = [e for e in self._experiments if e.reference == reference]
        return s[0] if len(s) > 0 else None

    def numberExperimentsApplied(self, entity: Entity) -> int:
        """Return the number of experiments in the measurement space applied to an entity.

        Args:
            entity: The entity to check.

        Returns:
            The number of experiments that have been applied to the entity.
        """

        count = 0
        for experiment in self.experiments:
            # If the entity has at least one measured value from this experiment then it has been applied to it
            measuredValues = entity.propertyValuesFromExperimentReference(
                experiment.reference
            )
            if len(measuredValues) > 0:
                count += 1

        return count

    def __str__(self) -> str:

        return (
            f"Measurement space consisting of {len(self._observedProperties)} properties "
            f"from {len(self._experiments)} experiments"
        )
