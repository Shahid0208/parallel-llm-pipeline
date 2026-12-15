from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Kind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    KIND_UNSPECIFIED: _ClassVar[Kind]
    PREFILL: _ClassVar[Kind]
    DECODE: _ClassVar[Kind]
    REPLAY: _ClassVar[Kind]
    RELEASE: _ClassVar[Kind]

class Status(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    OK: _ClassVar[Status]
    BUSY: _ClassVar[Status]
    OUT_OF_ORDER: _ClassVar[Status]
    STALE_EPOCH: _ClassVar[Status]
    DUPLICATE: _ClassVar[Status]
    CACHE_MISS: _ClassVar[Status]
    ERROR: _ClassVar[Status]
KIND_UNSPECIFIED: Kind
PREFILL: Kind
DECODE: Kind
REPLAY: Kind
RELEASE: Kind
OK: Status
BUSY: Status
OUT_OF_ORDER: Status
STALE_EPOCH: Status
DUPLICATE: Status
CACHE_MISS: Status
ERROR: Status

class Tensor(_message.Message):
    __slots__ = ("data", "shape", "dtype")
    DATA_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    data: bytes
    shape: _containers.RepeatedScalarFieldContainer[int]
    dtype: str
    def __init__(self, data: _Optional[bytes] = ..., shape: _Optional[_Iterable[int]] = ..., dtype: _Optional[str] = ...) -> None: ...

class StepRequest(_message.Message):
    __slots__ = ("request_id", "step", "epoch", "kind", "token_ids", "activations")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    STEP_FIELD_NUMBER: _ClassVar[int]
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    TOKEN_IDS_FIELD_NUMBER: _ClassVar[int]
    ACTIVATIONS_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    step: int
    epoch: int
    kind: Kind
    token_ids: _containers.RepeatedScalarFieldContainer[int]
    activations: Tensor
    def __init__(self, request_id: _Optional[str] = ..., step: _Optional[int] = ..., epoch: _Optional[int] = ..., kind: _Optional[_Union[Kind, str]] = ..., token_ids: _Optional[_Iterable[int]] = ..., activations: _Optional[_Union[Tensor, _Mapping]] = ...) -> None: ...

class StepReply(_message.Message):
    __slots__ = ("status", "epoch", "step", "activations", "next_token", "expected_step", "detail")
    STATUS_FIELD_NUMBER: _ClassVar[int]
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    STEP_FIELD_NUMBER: _ClassVar[int]
    ACTIVATIONS_FIELD_NUMBER: _ClassVar[int]
    NEXT_TOKEN_FIELD_NUMBER: _ClassVar[int]
    EXPECTED_STEP_FIELD_NUMBER: _ClassVar[int]
    DETAIL_FIELD_NUMBER: _ClassVar[int]
    status: Status
    epoch: int
    step: int
    activations: Tensor
    next_token: int
    expected_step: int
    detail: str
    def __init__(self, status: _Optional[_Union[Status, str]] = ..., epoch: _Optional[int] = ..., step: _Optional[int] = ..., activations: _Optional[_Union[Tensor, _Mapping]] = ..., next_token: _Optional[int] = ..., expected_step: _Optional[int] = ..., detail: _Optional[str] = ...) -> None: ...

class HeartbeatRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class HeartbeatReply(_message.Message):
    __slots__ = ("epoch", "stage", "queue_len", "num_requests", "cache_bytes", "busy_seconds", "steps_done", "uptime_seconds", "batches_done")
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    STAGE_FIELD_NUMBER: _ClassVar[int]
    QUEUE_LEN_FIELD_NUMBER: _ClassVar[int]
    NUM_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    CACHE_BYTES_FIELD_NUMBER: _ClassVar[int]
    BUSY_SECONDS_FIELD_NUMBER: _ClassVar[int]
    STEPS_DONE_FIELD_NUMBER: _ClassVar[int]
    UPTIME_SECONDS_FIELD_NUMBER: _ClassVar[int]
    BATCHES_DONE_FIELD_NUMBER: _ClassVar[int]
    epoch: int
    stage: int
    queue_len: int
    num_requests: int
    cache_bytes: int
    busy_seconds: float
    steps_done: int
    uptime_seconds: float
    batches_done: int
    def __init__(self, epoch: _Optional[int] = ..., stage: _Optional[int] = ..., queue_len: _Optional[int] = ..., num_requests: _Optional[int] = ..., cache_bytes: _Optional[int] = ..., busy_seconds: _Optional[float] = ..., steps_done: _Optional[int] = ..., uptime_seconds: _Optional[float] = ..., batches_done: _Optional[int] = ...) -> None: ...

class GenerateRequest(_message.Message):
    __slots__ = ("prompt_ids", "max_new_tokens")
    PROMPT_IDS_FIELD_NUMBER: _ClassVar[int]
    MAX_NEW_TOKENS_FIELD_NUMBER: _ClassVar[int]
    prompt_ids: _containers.RepeatedScalarFieldContainer[int]
    max_new_tokens: int
    def __init__(self, prompt_ids: _Optional[_Iterable[int]] = ..., max_new_tokens: _Optional[int] = ...) -> None: ...

class GenerateEvent(_message.Message):
    __slots__ = ("request_id", "step", "token_id")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    STEP_FIELD_NUMBER: _ClassVar[int]
    TOKEN_ID_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    step: int
    token_id: int
    def __init__(self, request_id: _Optional[str] = ..., step: _Optional[int] = ..., token_id: _Optional[int] = ...) -> None: ...
