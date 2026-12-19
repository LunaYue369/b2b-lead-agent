"""The data source interface. Harvesting is the most fragile layer, so vendors stay swappable behind it."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from models import QuerySpec, RawSignal


@runtime_checkable
class SourceAdapter(Protocol):
    """One data source: runs a query and returns translated signals."""

    name: str

    def fetch(self, spec: QuerySpec, *, max_items: int) -> list[RawSignal]: ...

    def billed_items(self) -> int: ...
