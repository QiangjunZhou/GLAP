"""Official LDBC BI parameter reader."""

from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path
from typing import Dict, List


INTEGER_TYPES = {"ID", "INT", "INT32", "INT64"}
INTEGER_ARRAY_TYPES = {"ID[]", "INT[]", "INT32[]", "INT64[]"}


def _date_to_milliseconds(value: str) -> int:
    parsed = dt.datetime.strptime(value, "%Y-%m-%d").replace(
        tzinfo=dt.timezone.utc
    )
    return int(parsed.timestamp() * 1000)


def _datetime_to_milliseconds(value: str) -> int:
    parsed = dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%f+00:00").replace(
        tzinfo=dt.timezone.utc
    )
    return int(parsed.timestamp() * 1000)


def convert_parameter(value: str, parameter_type: str):
    if parameter_type in INTEGER_TYPES:
        return int(value)
    if parameter_type in INTEGER_ARRAY_TYPES:
        return [int(item) for item in value.split(";")]
    if parameter_type == "STRING":
        return value
    if parameter_type == "STRING[]":
        return value.split(";") if value else []
    if parameter_type == "DATE":
        return _date_to_milliseconds(value)
    if parameter_type == "DATETIME":
        return _datetime_to_milliseconds(value)
    raise ValueError(f"unsupported parameter type: {parameter_type}")


class ParameterStore:
    def __init__(self, parameters_root: Path):
        self.parameters_root = parameters_root
        self._cache: Dict[tuple[str, str], List[dict]] = {}

    def rows(self, scale_factor: str, query_variant: str) -> List[dict]:
        key = (str(scale_factor), str(query_variant))
        if key not in self._cache:
            path = (
                self.parameters_root
                / f"parameters-sf{scale_factor}"
                / f"bi-{query_variant}.csv"
            )
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle, delimiter="|")
                values = []
                for row in reader:
                    converted = {}
                    for typed_name, value in row.items():
                        name, parameter_type = typed_name.split(":", 1)
                        converted[name] = convert_parameter(value, parameter_type)
                    values.append(converted)
            self._cache[key] = values
        return self._cache[key]

    def get(self, scale_factor: str, query_variant: str, index: int) -> dict:
        rows = self.rows(scale_factor, query_variant)
        if index < 0 or index >= len(rows):
            raise IndexError(
                f"parameter index {index} outside [0, {len(rows)}) "
                f"for SF{scale_factor} Q{query_variant}"
            )
        return dict(rows[index])
