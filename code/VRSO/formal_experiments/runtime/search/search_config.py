from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - depends on local env
    yaml = None


@dataclass
class SearchConfig:
    candidate_span_starts_per_failure: int = 5
    beam_width: int = 3
    max_span_length_pilot: int = 2
    max_span_length_main: int = 3

    @property
    def candidate_starts_per_failure(self) -> int:
        return self.candidate_span_starts_per_failure

    @candidate_starts_per_failure.setter
    def candidate_starts_per_failure(self, value: int) -> None:
        self.candidate_span_starts_per_failure = int(value)

    @property
    def hmax_pilot(self) -> int:
        return self.max_span_length_pilot

    @hmax_pilot.setter
    def hmax_pilot(self, value: int) -> None:
        self.max_span_length_pilot = int(value)

    @property
    def hmax_main(self) -> int:
        return self.max_span_length_main

    @hmax_main.setter
    def hmax_main(self, value: int) -> None:
        self.max_span_length_main = int(value)

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> 'SearchConfig':
        candidate_span_starts_per_failure = payload.get(
            'candidate_span_starts_per_failure',
            payload.get('candidate_starts_per_failure', 5),
        )
        max_span_length_pilot = payload.get('max_span_length_pilot', payload.get('hmax_pilot', 2))
        max_span_length_main = payload.get('max_span_length_main', payload.get('hmax_main', 3))
        return cls(
            candidate_span_starts_per_failure=int(candidate_span_starts_per_failure),
            beam_width=int(payload.get('beam_width', 3)),
            max_span_length_pilot=int(max_span_length_pilot),
            max_span_length_main=int(max_span_length_main),
        )


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    if yaml is None:
        raise RuntimeError('PyYAML is required to load YAML configs.')
    with Path(path).open('r', encoding='utf-8') as fh:
        return yaml.safe_load(fh) or {}


def load_search_config(path: str | Path) -> SearchConfig:
    return SearchConfig.from_mapping(load_yaml_config(path))
