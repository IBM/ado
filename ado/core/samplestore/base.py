# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import abc
import typing
import warnings
from abc import ABC
from typing import Annotated, Literal

import pydantic
from pydantic import ConfigDict

import ado.core.samplestore.config
import ado.metastore.sqlstore
import ado.utilities.location
from ado.modules.actuators.catalog import ExperimentCatalog
from ado.schema.entity import Entity
from ado.schema.experiment import Experiment
from ado.schema.property import (
    ConstitutivePropertyDescriptor,
)
from ado.schema.property_value import ConstitutivePropertyValue
from ado.schema.reference import ExperimentReference
from ado.schema.request import MeasurementRequest

if typing.TYPE_CHECKING:
    from ado.core.operation.stats import OperationMeasurementStatistics
    from ado.core.samplestore.config import (
        SampleStoreConfiguration,
        SampleStoreReference,
        SampleStoreSpecification,
    )
    from ado.core.samplestore.resource import SampleStoreResource
    from ado.schema.observed_property import ObservedProperty


class SampleStore(abc.ABC):
    """Subclasses provide access to entities and may provide storage capability"""

    @classmethod
    @abc.abstractmethod
    def experimentCatalogFromReference(
        cls,
        reference: ado.core.samplestore.config.SampleStoreReference | None,
    ) -> ado.modules.actuators.catalog.ExperimentCatalog:  # pragma: nocover
        """
        Returns a catalog of the external experiments defined by a SampleStore.

        A reference is required as the class method may need identifier/parameters/storageLocation
        to access the information.

        Args:
            reference: An SampleStoreReference defining the SampleStore to access.

        Returns:
            A catalog of the external experiments defined by the SampleStore.
        """

    @abc.abstractmethod
    def experimentCatalog(
        self,
    ) -> ado.modules.actuators.catalog.ExperimentCatalog | None:  # pragma: nocover
        pass

    @property
    @abc.abstractmethod
    def entities(self) -> list[Entity]:  # pragma: nocover
        """Return all entities with their measurement results.

        Deprecated:
            This property emits a ``DeprecationWarning`` on all concrete
            implementations. Prefer ``get_entities()`` for new code.
        """

    @property
    @abc.abstractmethod
    def numberOfEntities(self) -> int:  # pragma: nocover
        pass

    @abc.abstractmethod
    def get_entities(
        self,
        identifiers: str | set[str] | None = None,
        *,
        require_measurements: bool,
        refresh: bool = False,
    ) -> list[Entity]:  # pragma: nocover
        """Retrieve entities from the store.

        Args:
            identifiers: Which entities to return.
                - ``None`` (default): all entities.
                - ``str``: a single entity identifier.
                - ``set[str]``: an explicit subset of entity identifiers.
            require_measurements: When ``True``, measurement results are
                fetched and attached to every returned entity.
                Must be supplied explicitly by the caller.
            refresh: When ``True``, cached data is evicted before fetching.
                Defaults to ``False``.

        Returns:
            List of ``Entity`` objects.
        """

    @abc.abstractmethod
    def containsEntityWithIdentifier(self, entity_id: str) -> bool:  # pragma: nocover
        pass

    def entitiesWithConstitutivePropertyValues(
        self, values: list[ConstitutivePropertyValue]
    ) -> list[Entity]:
        """Return entities whose constitutive property values match all of the given values.

        Note: This is a non-optimized base method provided for convenience.
        It fetches all entities then filters in Python.

        Args:
            values: A list of ``ConstitutivePropertyValue`` instances.  Every
                item must have a ``ConstitutivePropertyDescriptor`` as its
                ``property`` field; a ``ValueError`` is raised otherwise.

        Returns:
            A list of entities whose constitutive property values include every
            value in *values*.  Returns an empty list when there are no matches.

        Raises:
            ValueError: If any item in *values* is not a
                ``ConstitutivePropertyValue`` (i.e. its ``property`` field is not
                a ``ConstitutivePropertyDescriptor``).
        """
        from ado.schema.property import ConstitutivePropertyDescriptor

        non_constitutive_values = [
            val
            for val in values
            if not isinstance(val.property, ConstitutivePropertyDescriptor)
        ]
        if non_constitutive_values:
            invalid_properties = ", ".join(
                repr(v.property) for v in non_constitutive_values
            )
            raise ValueError(
                f"entitiesWithConstitutivePropertyValues received non-constitutive "
                f"property values: {invalid_properties}"
            )

        def _same(
            entity: Entity, search_values: list[ConstitutivePropertyValue]
        ) -> bool:
            unmatched_props = [
                val
                for val in search_values
                if entity.valueForProperty(val.property) is None
            ]
            if unmatched_props:
                return False
            return all(
                entity.valueForProperty(val.property).value == val.value
                for val in search_values
            )

        return [
            e for e in self.get_entities(require_measurements=True) if _same(e, values)
        ]

    @property
    @abc.abstractmethod
    def identifier(self) -> str:  # pragma: nocover
        """Return a unique identifier for this configuration of the sample store"""

    @property
    @abc.abstractmethod
    def config(self) -> typing.Any:  # noqa: ANN401 # pragma: nocover
        """Returns the parameter object used to initialise the receiver"""

    @property
    @abc.abstractmethod
    def location(
        self,
    ) -> ado.utilities.location.ResourceLocation:  # pragma: nocover
        """Returns the location the sample store is stored in"""

    @staticmethod
    @abc.abstractmethod
    def validate_parameters(
        parameters: dict,
    ) -> typing.Any:  # noqa: ANN401 # pragma: nocover
        """Validates the parameters to be passed to the class
        according to the concrete class's logic.

        The concrete class should return the parameters in the form their init should receive them

        Args:
            parameters: The parameters to validate.

        Returns:
            Validated parameters in the format expected by the class constructor.

        Raises:
            NotImplementedError: If not implemented by the concrete subclass.
        """
        raise NotImplementedError(
            "Sample Stores must implement the validate_parameters method"
        )

    @staticmethod
    @abc.abstractmethod
    def storage_location_class() -> typing.Callable:  # pragma: nocover
        """Returns the ResourceLocation subclass to be used to instantiate the storageLocation parameter
        of the sample store's init method.

        Returns:
            The ResourceLocation subclass for the storage location.

        Raises:
            NotImplementedError: If not implemented by the concrete subclass.
        """
        raise NotImplementedError(
            "Sample Stores must implement the storage_location_class method"
        )

    @classmethod
    def from_specification(
        cls,
        identifier: str | None,
        specification: "SampleStoreSpecification",
    ) -> "SampleStore":
        """Load an existing SampleStore or create a new one from specification.

        Args:
            identifier: The identifier of the SampleStore to initialize.
                       If None, a new SampleStore will be created.
            specification: The specification of the SampleStore. Defines where it is stored,
                  how to access it, and what class to use.

        Returns:
            A SampleStore instance of the appropriate subclass.

        Example:
            >>> specification = SampleStoreSpecification(...)
            >>> store = SampleStore.from_specification(identifier="my-store", specification=specification)
        """
        import logging

        import ado.modules.module

        logger = logging.getLogger("SampleStore.from_specification")

        source_class = ado.modules.module.load_module_class_or_function(
            specification.module
        )
        logger.debug(f"Class: {source_class}, Params: {specification.parameters}")

        # Convert dict parameters back to model object if needed
        if isinstance(specification.parameters, dict):
            parameters = source_class.validate_parameters(
                parameters=specification.parameters
            )
        else:
            parameters = specification.parameters

        return source_class(
            identifier=identifier,
            storageLocation=specification.storageLocation,
            parameters=parameters,
        )

    @classmethod
    def from_reference(
        cls,
        reference: "SampleStoreReference",
    ) -> "SampleStore":
        """Load an existing SampleStore using a reference.

        Args:
            reference: A reference to the SampleStore. Defines where it is stored,
                      how to access it, and what class to use.

        Returns:
            A SampleStore instance of the appropriate subclass.

        Example:
            >>> ref = SampleStoreReference(...)
            >>> store = SampleStore.from_reference(ref)
        """
        import logging

        import ado.modules.module

        logger = logging.getLogger("SampleStore.from_reference")

        source_class = ado.modules.module.load_module_class_or_function(
            reference.module
        )
        logger.debug(f"Class: {source_class}, Params: {reference.parameters}")

        # Convert dict parameters back to model object if needed
        if isinstance(reference.parameters, dict):
            parameters = source_class.validate_parameters(
                parameters=reference.parameters
            )
        else:
            parameters = reference.parameters

        if reference.identifier is not None:
            # For sample stores that require a separate identifier
            # because their storageLocation is a container for possibly many sample stores
            return source_class(
                identifier=reference.identifier,
                storageLocation=reference.storageLocation,
                parameters=parameters,
            )
        # For sample stores where identifier is part of storageLocation
        return source_class(
            storageLocation=reference.storageLocation,
            parameters=parameters,
        )

    @classmethod
    def from_resource(
        cls,
        sample_store_resource: "SampleStoreResource",
    ) -> "SampleStore":
        """Create a SampleStore instance from a SampleStoreResource.

        Args:
            sample_store_resource: A SampleStoreResource describing an existing SampleStore.

        Returns:
            A SampleStore instance of the appropriate subclass.

        Example:
            >>> resource = metastore.getResource(...)
            >>> store = SampleStore.from_resource(resource)
        """
        return cls.from_specification(
            identifier=sample_store_resource.identifier,
            specification=sample_store_resource.config.specification,
        )

    @classmethod
    def from_configuration(
        cls,
        configuration: "SampleStoreConfiguration",
    ) -> "ActiveSampleStore":
        """Create a new ActiveSampleStore from configuration.

        This method creates a new SampleStore and optionally copies data from
        other sample stores specified in the configuration's copyFrom field.

        Args:
            configuration: Configuration specifying the SampleStore to create and
                          optional data sources to copy from.

        Returns:
            An ActiveSampleStore instance with data copied from sources if specified.

        Raises:
            ValueError: If the configuration does not contain a specification field.

        Example:
            >>> config = SampleStoreConfiguration(...)
            >>> store = SampleStore.from_configuration(config)
        """
        import logging

        logger = logging.getLogger("SampleStore.from_configuration")

        if configuration.specification is None:
            raise ValueError(
                "Your sample store does not contain the specification field"
            )

        sample_store = cls.from_specification(
            identifier=None, specification=configuration.specification
        )

        # Copy in data from additional sample stores
        additional_sample_stores = []
        if configuration.copyFrom is not None:
            additional_sample_stores = [
                cls.from_reference(reference) for reference in configuration.copyFrom
            ]

        for sample_store_source in additional_sample_stores:
            logger.debug(
                f"Copying {sample_store_source.numberOfEntities} entities from "
                f"{sample_store_source.identifier} to {sample_store.identifier}"
            )
            sample_store.add_external_entities(
                sample_store_source.get_entities(require_measurements=True)
            )

        return sample_store

    @classmethod
    def from_identifier(
        cls,
        identifier: str,
        metastore: "ado.metastore.sqlstore.SQLResourceStore",
    ) -> "SampleStore":
        """Load a SampleStore by its identifier from the metastore.

        Args:
            identifier: The unique identifier of the SampleStore.
            metastore: The SQLResourceStore containing the SampleStore resource.

        Returns:
            A SampleStore instance.

        Example:
            >>> store = SampleStore.from_identifier("abc123", metastore)
        """
        from ado.core.resources import CoreResourceKinds

        resource = metastore.getResource(
            kind=CoreResourceKinds.SAMPLESTORE,
            identifier=identifier,
            raise_error_if_no_resource=True,
        )
        return cls.from_resource(resource)

    @classmethod
    def from_space_identifier(
        cls,
        space_id: str,
        metastore: "ado.metastore.sqlstore.SQLResourceStore",
    ) -> "SampleStore":
        """Load the SampleStore associated with a discoveryspace.

        Args:
            space_id: The identifier of the discoveryspace.
            metastore: The SQLResourceStore containing the space and SampleStore resources.

        Returns:
            A SampleStore instance associated with the space.

        Example:
            >>> store = SampleStore.from_space_identifier("space-123", metastore)
        """
        from ado.core.resources import CoreResourceKinds

        _, samplestore_resource = metastore.get_resource_and_producers(
            identifier=space_id,
            kind=CoreResourceKinds.DISCOVERYSPACE,
            chain=[
                ("$.config.sampleStoreIdentifier", CoreResourceKinds.SAMPLESTORE),
            ],
            raise_error_if_no_resource=True,
        )
        return cls.from_resource(samplestore_resource)

    @classmethod
    def from_operation_identifier(
        cls,
        operation_id: str,
        metastore: "ado.metastore.sqlstore.SQLResourceStore",
    ) -> "SampleStore":
        """Load the SampleStore associated with an operation.

        Args:
            operation_id: The identifier of the operation.
            metastore: The SQLResourceStore containing the operation and SampleStore resources.

        Returns:
            A SampleStore instance associated with the operation's space.

        Example:
            >>> store = SampleStore.from_operation_identifier("op-456", metastore)
        """
        from ado.core.resources import CoreResourceKinds

        _, _, samplestore_resource = metastore.get_resource_and_producers(
            identifier=operation_id,
            kind=CoreResourceKinds.OPERATION,
            chain=[
                ("$.config.spaces[0]", CoreResourceKinds.DISCOVERYSPACE),
                ("$.config.sampleStoreIdentifier", CoreResourceKinds.SAMPLESTORE),
            ],
            raise_error_if_no_resource=True,
        )
        return cls.from_resource(samplestore_resource)


class PassiveSampleStore(SampleStore, ABC):
    """Subclasses provide access to entities but do not provide updates or store new entities"""

    @property
    def isPassive(self) -> bool:
        return True


class ActiveSampleStore(SampleStore, ABC):
    """Subclasses provide access to entities but do not provide updates or store new entities"""

    @property
    def isPassive(self) -> bool:
        return False

    @abc.abstractmethod
    def add_external_entities(
        self, entities: list[Entity]
    ) -> None: ...  # pragma: nocover

    @abc.abstractmethod
    def addEntities(self, entities: list[Entity]) -> None:  # pragma: nocover
        """Add the entities to the sample store

        Check implementation for details on behaviour e.g. add v upsert.

        Args:
            entities: The entities to add.
        """

    @abc.abstractmethod
    def addMeasurement(
        self, measurementRequest: MeasurementRequest
    ) -> None:  # pragma: nocover
        """Adds the results of a measurement to a set of entities

        Implementations of this method can require that the results have been already added to the
        Entities OR that measurementRequest.results is required instead.
        Check implementer for details.

        Parameters:
            measurementRequest: A MeasurementRequest instance

        """

    @abc.abstractmethod
    def entityWithIdentifier(
        self, entityIdentifier: str
    ) -> Entity | None:  # pragma: nocover
        """Deprecated: use :meth:`get_entities` instead.

        Args:
            entityIdentifier: The identifier of the entity to retrieve.

        Returns:
            Entity if it is in the store, otherwise None.
        """

    @abc.abstractmethod
    def entities_with_identifiers(
        self, entity_identifiers: set[str] | list[str]
    ) -> list[Entity]:
        """Deprecated: use :meth:`get_entities` instead.

        Args:
            entity_identifiers: Set or list of entity identifiers to fetch

        Returns:
            List of Entity objects matching the provided identifiers
        """

    @property
    @abc.abstractmethod
    def uri(self) -> str:  # pragma: nocover
        """Returns a URI for the Active Source"""

    @abc.abstractmethod
    def commit(self) -> None:  # pragma: nocover
        """Commits all the changes to the source"""

    @abc.abstractmethod
    def entities_in_operations(self, operation_ids: str | set[str]) -> list[Entity]:
        """Returns list of entities in the given operation(s).

        Args:
            operation_ids: A single operation identifier or a set of operation
                identifiers to fetch entities for.

        Returns:
            List of Entity objects that were sampled in the specified operation(s).
        """

    @abc.abstractmethod
    def entity_identifiers_in_operations(
        self,
        operation_ids: str | set[str],
        group_by_operation: bool = False,
    ) -> "set[str] | dict[str, set[str]]":
        """Get the set of entity identifiers sampled in one or more operations.

        Args:
            operation_ids: A single operation identifier or a set of operation
                identifiers to look up entity identifiers for.
            group_by_operation: When True, return a dict mapping each operation
                ID to its set of entity identifiers. When False (default),
                return a flat set of entity identifiers across all operations.

        Returns:
            A flat set of entity identifier strings when group_by_operation is
            False, or a dict mapping operation ID to set of entity identifiers
            when group_by_operation is True.
        """

    def entities_in_operation(self, operation_ids: str | set[str]) -> list[Entity]:
        """Deprecated: use entities_in_operations instead.

        Args:
            operation_ids: The identifier, or set of identifiers, of the operation(s) whose entities to return.

        Returns:
            List of Entity objects sampled in the specified operation(s).
        """
        warnings.warn(
            "entities_in_operation is deprecated, use entities_in_operations instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.entities_in_operations(operation_ids)

    @abc.abstractmethod
    def operation_entity_statistics(self, operation_id: str) -> dict[str, int]:
        """Compute entity-level statistics for an operation.

        Args:
            operation_id: The identifier of the operation to compute statistics for.

        Returns:
            Dictionary mapping statistic names to their integer counts.
        """

    @abc.abstractmethod
    def operation_measurement_statistics(
        self, operation_ids: set[str] | None = None
    ) -> "list[OperationMeasurementStatistics]":
        """Compute aggregated measurement statistics for one or more operations.

        Args:
            operation_ids: Set of operation identifiers to aggregate. Pass
                ``None`` to aggregate across all operations in the store.
                Passing an empty set raises ``ValueError``.

        Returns:
            A list of OperationMeasurementStatistics instances, one per
            operation found in the store.
        """

    @abc.abstractmethod
    def entities_with_valid_measurements(
        self, entity_identifiers: set[str]
    ) -> set[str]:
        """Return the subset of entity_identifiers that has at least one valid measurement.

        Args:
            entity_identifiers: Set of entity identifier strings to check.  An empty
                set returns an empty set without issuing any query.

        Returns:
            Subset of *entity_identifiers* (possibly equal) for which at least one
            valid measurement result exists.  Always a subset of the input.
        """

    @abc.abstractmethod
    def experiment_references_by_entity(
        self, entity_identifiers: set[str]
    ) -> "dict[str, ExperimentReferencesByMeasurementValidity]":
        """Return the experiment references per entity, split by measurement validity.

        Args:
            entity_identifiers: Set of entity identifier strings to query.  An empty
                set returns an empty dict without issuing any query.

        Returns:
            ``dict`` mapping each entity identifier to an
            :class:`ExperimentReferencesByMeasurementValidity` instance containing
            the experiment references for which the entity has at least one valid
            measurement (:attr:`with_valid_measurements`) or at least one invalid
            measurement (:attr:`with_invalid_measurements`).
            Entity identifiers with no measurement results at all are omitted from
            the returned dict.
        """


class ExperimentReferencesByMeasurementValidity(pydantic.BaseModel):
    """Experiment references of one entity, split by measurement validity.

    Attributes:
        with_valid_measurements: References for which the entity has >= 1 valid
            measurement.
        with_invalid_measurements: References for which the entity has >= 1
            invalid measurement.
    """

    with_valid_measurements: Annotated[
        set[ExperimentReference],
        pydantic.Field(
            default_factory=set,
            description="References for which the entity has >= 1 valid measurement.",
        ),
    ]
    with_invalid_measurements: Annotated[
        set[ExperimentReference],
        pydantic.Field(
            default_factory=set,
            description="References for which the entity has >= 1 invalid measurement.",
        ),
    ]


class MockParams(pydantic.BaseModel):
    numberOfEntities: Annotated[int, pydantic.Field()] = 100
    model_config = ConfigDict(extra="forbid")


class ExperimentDescription(pydantic.BaseModel):
    """Base class for experiment descriptions in sample stores

    Attributes:
        experimentIdentifier: The name of the experiment.
        actuatorIdentifier: The actuator that provides this experiment.
        observedPropertyMap: Mapping of property names from the experiment to
            column names in the sample store. Use a dictionary (e.g.,
            ``{'experiment_prop': 'store_column'}``) when names differ, or a
            simple list (e.g., ``['prop1', 'prop2']``) when names are identical
            in both places.
        constitutivePropertyMap: Mapping of property names from the experiment
            to column names in the sample store, in the same formats as
            ``observedPropertyMap``.
    """

    experimentIdentifier: Annotated[
        str, pydantic.Field(description="The name of the experiment")
    ]
    actuatorIdentifier: Annotated[
        str,
        pydantic.Field(description="The actuator that provides this experiment"),
    ]
    observedPropertyMap: Annotated[
        dict[str, str] | list[str],
        pydantic.Field(
            description="Mapping of property names from the experiment to column names in the sample store. "
            "Use a dictionary (e.g., {'experiment_prop': 'store_column'}) when names differ, "
            "or a simple list (e.g., ['prop1', 'prop2']) when names are identical in both places."
        ),
    ]
    constitutivePropertyMap: Annotated[
        dict[str, str] | list[str],
        pydantic.Field(
            description="Mapping of property names from the experiment to column names in the sample store. "
            "Use a dictionary (e.g., {'experiment_prop': 'store_column'}) when names differ, "
            "or a simple list (e.g., ['prop1', 'prop2']) when names are identical in both places."
        ),
    ]

    @pydantic.field_validator(
        "observedPropertyMap", "constitutivePropertyMap", mode="before"
    )
    @classmethod
    def convert_list_to_dict(cls, value: dict[str, str] | list[str]) -> dict[str, str]:
        """Convert list format to dict format where keys equal values.

        Args:
            value: The property map, given either as a dictionary or as a list of names.

        Returns:
            Dictionary mapping each item to itself if given a list, or the original dictionary.
        """
        if isinstance(value, list):
            return {item: item for item in value}
        return value

    @pydantic.field_serializer("observedPropertyMap", "constitutivePropertyMap")
    def serialize_property_map_as_list_if_identical(
        self, value: dict[str, str]
    ) -> dict[str, str] | list[str]:
        """Serialize property map as list if keys and values are identical.

        Args:
            value: The property map to serialize.

        Returns:
            List of keys if all keys equal their values, otherwise the original dictionary.
        """
        if isinstance(value, dict) and all(key == val for key, val in value.items()):
            # Return as list preserving insertion order
            return list(value.keys())
        return value

    @property
    def source_observed_property_identifiers(self) -> list[str]:
        """Returns the sample store column names for the observed properties."""
        return list(self.observedPropertyMap.values())

    @property
    def source_constitutive_property_identifiers(self) -> list[str]:
        """Returns the sample store column names for the constitutive properties."""
        return list(self.constitutivePropertyMap.values())

    @property
    def experiment(self) -> Experiment:
        """Returns an Experiment object configured with this description's properties.

        The experiment uses the property names (keys from the property maps) as its
        target observed properties and required constitutive properties.
        """
        return Experiment.experimentWithAbstractPropertyIdentifiers(
            identifier=self.experimentIdentifier,
            actuatorIdentifier=self.actuatorIdentifier,
            targetProperties=self.observedPropertyMap.keys(),
            requiredConstitutiveProperties=self.constitutivePropertyMap.keys(),
        )


class ExternalExperimentDescription(ExperimentDescription):
    """Experiment description for external (replay) experiments

    Attributes:
        actuatorIdentifier: External experiments always use the 'replay'
            actuator.
    """  # noqa: DOC601, DOC603

    model_config = pydantic.ConfigDict(extra="forbid")

    actuatorIdentifier: Annotated[
        Literal["replay"],
        pydantic.Field(
            description="External experiments always use the 'replay' actuator",
        ),
    ] = "replay"


class InternalExperimentDescription(ExperimentDescription):
    """Experiment description for internal experiments with auto-inference

    Attributes:
        observedPropertyMap: Mapping of property names from the experiment to
            column names in the sample store. Use a dictionary (e.g.,
            ``{'experiment_prop': 'store_column'}``) when names differ, or a
            simple list (e.g., ``['prop1', 'prop2']``) when names are identical
            in both places.
        constitutivePropertyMap: Mapping of property names from the experiment
            to column names in the sample store, in the same formats as
            ``observedPropertyMap``.
        propertyFormat: Whether source names for observed properties map to the
            experiment target property (default) or observed property
            identifiers.
    """  # noqa: DOC601, DOC603

    model_config = pydantic.ConfigDict(extra="forbid")

    observedPropertyMap: Annotated[
        dict[str, str] | list[str] | None,
        pydantic.Field(
            description="Mapping of property names from the experiment to column names in the sample store. "
            "Use a dictionary (e.g., {'experiment_prop': 'store_column'}) when names differ, "
            "or a simple list (e.g., ['prop1', 'prop2']) when names are identical in both places.",
        ),
    ] = None
    constitutivePropertyMap: Annotated[
        dict[str, str] | list[str] | None,
        pydantic.Field(
            description="Mapping of property names from the experiment to column names in the sample store. "
            "Use a dictionary (e.g., {'experiment_prop': 'store_column'}) when names differ, "
            "or a simple list (e.g., ['prop1', 'prop2']) when names are identical in both places.",
        ),
    ] = None
    propertyFormat: Annotated[
        Literal["target", "observed"],
        pydantic.Field(
            description="Whether source names for observed properties map to experiment target property (default) or observed property identifiers.",
        ),
    ] = "target"

    @pydantic.model_validator(mode="after")
    def infer_and_validate_property_maps(self) -> "InternalExperimentDescription":
        """Infer property maps from experiment definition and validate.

        Returns:
            The validated and updated instance.

        Raises:
            ValueError: If observedPropertyMap or constitutivePropertyMap contains invalid
                or missing property identifiers.
        """
        from ado.modules.actuators.registry import ActuatorRegistry
        from ado.schema.reference import ExperimentReference

        registry = ActuatorRegistry.globalRegistry()

        # Get the experiment definition (will raise exception if not found)
        exp_ref = ExperimentReference(
            experimentIdentifier=self.experimentIdentifier,
            actuatorIdentifier=self.actuatorIdentifier,
        )
        experiment = registry.experimentForReference(exp_ref)

        # Infer observedPropertyMap if not provided
        # Keys are always target property identifiers
        # Values depend on propertyFormat
        if not self.observedPropertyMap:
            if self.propertyFormat == "target":
                # Map target property identifiers to themselves (column names match target identifiers)
                self.observedPropertyMap = {
                    prop.identifier: prop.identifier
                    for prop in experiment.targetProperties
                }
            else:  # "observed"
                # Map target property identifiers to observed property identifiers (column names match observed identifiers)
                self.observedPropertyMap = {
                    obs_prop.targetProperty.identifier: obs_prop.identifier
                    for obs_prop in experiment.observedProperties
                }

        # Validate observedPropertyMap keys (always target property identifiers)
        valid_target_identifiers = {
            prop.identifier for prop in experiment.targetProperties
        }
        provided_keys = set(self.observedPropertyMap.keys())

        # Check for invalid keys (we don't require all target properties to be present)
        invalid_keys = provided_keys - valid_target_identifiers
        if invalid_keys:
            raise ValueError(
                f"observedPropertyMap contains invalid target property identifiers: "
                f"{sorted(invalid_keys)}. Valid identifiers: {sorted(valid_target_identifiers)}"
            )

        # Infer constitutivePropertyMap if not provided
        if not self.constitutivePropertyMap:
            # Map constitutive property identifiers to themselves
            self.constitutivePropertyMap = {
                prop.identifier: prop.identifier
                for prop in experiment.requiredConstitutiveProperties
            }

        # Validate constitutivePropertyMap keys
        valid_constitutive_identifiers = {
            prop.identifier for prop in experiment.requiredConstitutiveProperties
        }
        provided_const_keys = set(self.constitutivePropertyMap.keys())

        # Check for invalid keys
        invalid_const_keys = provided_const_keys - valid_constitutive_identifiers
        if invalid_const_keys:
            raise ValueError(
                f"constitutivePropertyMap contains invalid constitutive property identifiers: "
                f"{sorted(invalid_const_keys)}. Valid identifiers: {sorted(valid_constitutive_identifiers)}"
            )

        # Check that all required keys are present
        missing_const_keys = valid_constitutive_identifiers - provided_const_keys
        if missing_const_keys:
            raise ValueError(
                f"constitutivePropertyMap is missing required constitutive property identifiers: "
                f"{sorted(missing_const_keys)}"
            )

        return self

    @property
    def experiment(self) -> Experiment:
        """Returns the experiment from the actuator registry"""
        from ado.modules.actuators.registry import ActuatorRegistry
        from ado.schema.reference import ExperimentReference

        registry = ActuatorRegistry.globalRegistry()
        exp_ref = ExperimentReference(
            experimentIdentifier=self.experimentIdentifier,
            actuatorIdentifier=self.actuatorIdentifier,
        )
        return registry.experimentForReference(exp_ref)


def source_experiment_description_discriminator(
    desc: dict | ExternalExperimentDescription | InternalExperimentDescription,
) -> str:
    """Discriminator function for SourceExperimentDescription union.

    Args:
        desc: The experiment description, either as a dictionary or as a description instance.

    Returns:
        The tag string ("External" or "Internal") corresponding to the description type.

    Raises:
        ValueError: If the type of desc cannot be determined.
    """
    if isinstance(desc, ExternalExperimentDescription):
        return "External"
    if isinstance(desc, InternalExperimentDescription):
        return "Internal"
    if isinstance(desc, dict):
        actuator_id = desc.get("actuatorIdentifier", "replay")
        return "External" if actuator_id == "replay" else "Internal"

    raise ValueError(
        f"Unable to determine source experiment description type for desc: {desc}"
    )


SourceExperimentDescription = Annotated[
    Annotated[ExternalExperimentDescription, pydantic.Tag("External")]
    | Annotated[InternalExperimentDescription, pydantic.Tag("Internal")],
    pydantic.Discriminator(source_experiment_description_discriminator),
]


class SampleStoreDescription(pydantic.BaseModel):
    experiments: Annotated[
        list[SourceExperimentDescription],
        pydantic.Field(
            default_factory=list,
            description="A list describing the experiments in the source",
        ),
    ]
    generatorIdentifier: Annotated[
        str | None,
        pydantic.Field(description="The id of the entity generator"),
    ] = None

    @property
    def catalog(self) -> ExperimentCatalog:
        experiments = {}
        for desc in self.experiments:
            # Use the experiment property from ExperimentDescription
            experiment = desc.experiment
            experiments[experiment.identifier] = experiment

        return ExperimentCatalog(
            experiments=experiments, catalogIdentifier=self.generatorIdentifier
        )

    @property
    def experimentDescriptionMap(self) -> dict[str, SourceExperimentDescription]:
        return {e.experimentIdentifier: e for e in self.experiments}

    @property
    def observedProperties(self) -> list["ObservedProperty"]:
        """Return all observed properties defined by the receiver"""

        observedProperties: list[ObservedProperty] = []
        for e in self.catalog.experiments:
            observedProperties.extend(e.observedProperties)

        return observedProperties

    @property
    def constitutiveProperties(self) -> list[ConstitutivePropertyDescriptor]:
        """Return constitutive property descriptors from all experiment descriptions"""
        from ado.schema.property import ConstitutivePropertyDescriptor

        # Collect all unique constitutive property identifiers from experiment descriptions
        property_identifiers = set()
        for exp_desc in self.experiments:
            property_identifiers.update(exp_desc.constitutivePropertyMap.keys())

        return [
            ConstitutivePropertyDescriptor(identifier=prop_id)
            for prop_id in sorted(property_identifiers)
        ]

    @property
    def source_observed_property_identifiers(self) -> list[str]:
        """Returns all source column names for observed properties from all experiment descriptions"""
        identifiers = []
        for exp_desc in self.experiments:
            identifiers.extend(exp_desc.source_observed_property_identifiers)
        return identifiers

    @property
    def source_constitutive_property_identifiers(self) -> list[str]:
        """Returns all source column names for constitutive properties from all experiment descriptions"""
        identifiers = set()
        for exp_desc in self.experiments:
            identifiers.update(exp_desc.source_constitutive_property_identifiers)
        return sorted(identifiers)


class FailedToDecodeStoredEntityError(Exception):
    def __init__(
        self, entity_identifier: str, entity_representation: dict, cause: Exception
    ) -> None:
        self.entity_identifier = entity_identifier
        self.entity_representation = entity_representation
        self.cause = cause
        super().__init__(
            f"Unable to decode representation for entity {entity_identifier}.\n\n"
            f"Representation was: {entity_representation}.\n\n"
            f"Error was: {cause}"
        )


class FailedToDecodeStoredMeasurementResultForEntityError(Exception):
    def __init__(
        self, entity_identifier: str, result_representation: dict, cause: Exception
    ) -> None:
        self.entity_identifier = entity_identifier
        self.result_representation = result_representation
        self.cause = cause
        super().__init__(
            f"Unable to decode a measurement result for entity {entity_identifier}.\n\n"
            f"Result representation was: {result_representation}.\n\n"
            f"Error was: {cause}"
        )
