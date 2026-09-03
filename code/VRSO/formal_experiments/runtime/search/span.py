from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ContiguousSpan:
    start_step: int
    span_length: int

    def __post_init__(self) -> None:
        if self.start_step < 0:
            raise ValueError('start_step must be non-negative')
        if self.span_length <= 0:
            raise ValueError('span_length must be positive')

    @property
    def end_step(self) -> int:
        return self.start_step + self.span_length - 1

    def to_dict(self) -> dict[str, int]:
        return {
            'start_step': self.start_step,
            'end_step': self.end_step,
            'span_length': self.span_length,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> 'ContiguousSpan':
        start_step = payload.get('start_step')
        if start_step is None:
            raise ValueError(f'missing start_step in span payload: {payload}')
        span_length = payload.get('span_length')
        if span_length is None:
            end_step = payload.get('end_step')
            if end_step is None:
                raise ValueError(f'missing span_length/end_step in span payload: {payload}')
            span_length = int(end_step) - int(start_step) + 1
        return cls(start_step=int(start_step), span_length=int(span_length))
