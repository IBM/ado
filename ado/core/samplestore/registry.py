# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Registry of SampleStore classes available to ado.

Built-in sample stores and sample stores provided by installed plugins are
registered by class name. Entry points in the ``ado.samplestores`` group may
reference either a SampleStore class (``module:Class``) or a module, which is
scanned for concrete SampleStore subclasses.
"""

import importlib
import importlib.metadata
import inspect
import logging
import types
import typing

SAMPLE_STORE_ENTRY_POINT_GROUP = "ado.samplestores"


class UnknownSampleStoreError(ValueError):
    """Raised when no SampleStore is registered under a requested name."""


class AmbiguousSampleStoreError(ValueError):
    """Raised when two SampleStore classes register the same name."""


class SampleStoreRegistry:
    """Provides access to SampleStore classes by their registered class name.

    Initialisation imports the built-in sample store modules and loads sample
    store plugins from the ``ado.samplestores`` entry-point group. Built-in
    class names are reserved: a plugin class whose ``__name__`` matches a
    built-in is rejected. If two plugin classes register the same ``__name__``,
    an error is logged, neither class is kept under that name, and looking it
    up raises :class:`AmbiguousSampleStoreError`.

    The process-wide registry is available from :meth:`global_registry`.
    """

    _global_registry: typing.ClassVar["SampleStoreRegistry | None"] = None

    def __init__(self) -> None:
        self._sample_store_classes: dict[str, type] = {}
        self._ambiguous_sample_store_classes: dict[str, list[type]] = {}
        self._builtin_names: set[str] = set()
        self.log = logging.getLogger("samplestore.registry")
        self.load()

    @classmethod
    def global_registry(cls) -> "SampleStoreRegistry":
        """Return the process-wide registry, creating it on first use.

        Returns:
            The global SampleStoreRegistry instance.
        """
        if cls._global_registry is None:
            cls._global_registry = cls()
        return cls._global_registry

    def load(self) -> None:
        """Register built-in sample stores and load installed plugins."""
        for module_name in (
            "ado.core.samplestore.csv",
            "ado.core.samplestore.sql",
        ):
            self.register_module(importlib.import_module(module_name), is_builtin=True)

        load_sample_store_entry_points(self)

    def register(
        self,
        sample_store_class: type,
        *,
        is_builtin: bool = False,
    ) -> None:
        """Register a concrete SampleStore subclass under its class name.

        Re-registering the same class is a no-op. A plugin class whose name
        matches a built-in is rejected with a warning. If two different plugin
        classes register the same name, an error is logged, neither is kept
        under it, and lookup raises :class:`AmbiguousSampleStoreError`.

        Args:
            sample_store_class: The SampleStore subclass to register.
            is_builtin: Whether the class is a built-in sample store. Built-in
                names are reserved against plugin registrations.

        Raises:
            ValueError: If ``sample_store_class`` is not a concrete SampleStore
                subclass.
        """
        from ado.core.samplestore.base import SampleStore

        if not (
            isinstance(sample_store_class, type)
            and issubclass(sample_store_class, SampleStore)
            and not inspect.isabstract(sample_store_class)
        ):
            raise ValueError(
                f"{sample_store_class!r} is not a concrete SampleStore subclass"
            )

        name = sample_store_class.__name__
        registered_class = self._sample_store_classes.get(name)

        if is_builtin:
            self._builtin_names.add(name)
            if registered_class is sample_store_class:
                return
            # Built-ins are loaded first, so this also makes a built-in win over
            # any plugin class registered earlier under the same name.
            self._ambiguous_sample_store_classes.pop(name, None)
            self._sample_store_classes[name] = sample_store_class
            return

        if registered_class is sample_store_class:
            return

        if name in self._builtin_names:
            self.log.warning(
                "Sample store class %s from %s has the same name as a built-in "
                "sample store. The built-in remains registered.",
                name,
                sample_store_class.__module__,
            )
            return

        if name in self._ambiguous_sample_store_classes:
            if sample_store_class not in self._ambiguous_sample_store_classes[name]:
                self._ambiguous_sample_store_classes[name].append(sample_store_class)
            return

        if registered_class is None:
            self._sample_store_classes[name] = sample_store_class
            return

        del self._sample_store_classes[name]
        self._ambiguous_sample_store_classes[name] = [
            registered_class,
            sample_store_class,
        ]
        self.log.error(
            "Multiple sample store classes named %s were registered: %s. "
            "The name cannot be used and lookup will raise "
            "AmbiguousSampleStoreError.",
            name,
            ", ".join(
                f"{cls.__module__}.{cls.__name__}"
                for cls in self._ambiguous_sample_store_classes[name]
            ),
        )

    def register_module(
        self,
        module: types.ModuleType,
        *,
        is_builtin: bool = False,
    ) -> None:
        """Register concrete SampleStore subclasses defined in a module.

        Only classes whose ``__module__`` is the given module are considered,
        so imported classes are not registered a second time.

        Args:
            module: The module to scan for SampleStore subclasses.
            is_builtin: Whether the classes are built-in sample stores.
        """
        from ado.core.samplestore.base import SampleStore

        for _, member in inspect.getmembers(module, inspect.isclass):
            if member.__module__ != module.__name__:
                continue
            if member is SampleStore or not issubclass(member, SampleStore):
                continue
            if inspect.isabstract(member):
                continue
            self.register(member, is_builtin=is_builtin)

    def sample_store_for_name(self, name: str) -> type:
        """Return the SampleStore class registered under a name.

        Args:
            name: The registered class name of the sample store.

        Returns:
            The SampleStore class registered under ``name``.

        Raises:
            UnknownSampleStoreError: If no sample store is registered under
                ``name``.
            AmbiguousSampleStoreError: If multiple plugin sample store classes
                are registered under ``name``.
        """
        if name in self._ambiguous_sample_store_classes:
            conflicts = ", ".join(
                f"{cls.__module__}.{cls.__name__}"
                for cls in self._ambiguous_sample_store_classes[name]
            )
            raise AmbiguousSampleStoreError(
                f"Two sample store classes registered the name {name!r}: "
                f"{conflicts}. Rename one of the classes or remove one of the "
                "conflicting plugins."
            )

        try:
            return self._sample_store_classes[name]
        except KeyError as error:
            available = ", ".join(self.sample_store_names) or "none"
            raise UnknownSampleStoreError(
                f"No sample store is registered with the name {name!r}. "
                f"Available sample stores: {available}"
            ) from error

    @property
    def sample_store_classes(self) -> dict[str, type]:
        """Return the registered sample store classes keyed by name.

        Names claimed by multiple classes are excluded.

        Returns:
            A copy of the mapping from class name to SampleStore class.
        """
        return dict(self._sample_store_classes)

    @property
    def sample_store_names(self) -> list[str]:
        """Return the registered sample store class names.

        Names claimed by multiple classes are excluded.

        Returns:
            Sorted list of registered class names.
        """
        return sorted(self._sample_store_classes)


def load_sample_store_entry_points(
    registry: SampleStoreRegistry,
    entry_points: typing.Iterable[importlib.metadata.EntryPoint] | None = None,
) -> None:
    """Load sample store plugins from the ``ado.samplestores`` entry points.

    An entry point may reference a SampleStore class (``module:Class``) or a
    module, which is scanned for concrete SampleStore subclasses. Classes are
    registered under their ``__name__``; the entry-point name is only a label
    for logging. Failures are logged and skipped.

    Args:
        registry: The registry to register the loaded classes with.
        entry_points: Entry points to load. Defaults to all entry points in the
            ``ado.samplestores`` group.
    """
    if entry_points is None:
        entry_points = importlib.metadata.entry_points(
            group=SAMPLE_STORE_ENTRY_POINT_GROUP
        )

    for entry_point in entry_points:
        try:
            loaded = entry_point.load()
            if inspect.ismodule(loaded):
                registry.register_module(loaded)
            elif isinstance(loaded, type):
                registry.register(loaded)
            else:
                registry.log.error(
                    "Entry point %s does not reference a SampleStore class or module",
                    entry_point.name,
                )
                continue
            registry.log.debug(
                "Loaded sample store entry point %s: %s",
                entry_point.name,
                entry_point.value,
            )
        except Exception as error:
            registry.log.error(
                "Failed to load sample store entry point %s: %s",
                entry_point.name,
                error,
            )
