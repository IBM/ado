# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import json


def prepare_query_filters_for_db(query_filters: dict | list[dict]) -> list[dict]:
    """
    Converts query filters to the JSON representation expected by MySQL.

    Args:
        query_filters: Query filters to be prepared.

    Returns:
        Prepared query filters.
    """

    if not isinstance(query_filters, list):
        query_filters = [query_filters]

    result = []
    for current_filter in query_filters:
        for k, v in current_filter.items():
            try:
                v = json.dumps(json.loads(str(v)))
            except json.JSONDecodeError:
                v = json.dumps(v)
            result.append({f"$.{k}": v})

    return result
