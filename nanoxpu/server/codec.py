"""Role-specific HTTP request/response semantics, independent of admission."""
import json
import time
import uuid
from nanoxpu.server.schema import ChatRequest, PrefillRequest, DecodeRequest, DecodeKV


class RequestCodec:
    def __init__(self, config):
        self.config = config

    def parse(self, body, request_id):
        config = self.config
        schema = {"colocated": ChatRequest, "prefill": PrefillRequest, "decode": DecodeRequest}[config.role]
        request = schema.model_validate_json(body)
        if config.role != "colocated":
            request.bind_request_id(request_id)
            if len(request.kv_transfer_params.model_dump_json().encode()) > 64 * 1024:
                raise ValueError("KV metadata exceeds 64 KiB")
        if config.role == "decode":
            transfer = request.kv_transfer_params
            peers = dict(entry.split("=", 1) for entry in config.prefill_peers)
            if peers.get(transfer.remote_engine_id) != transfer.nano.generation:
                raise ValueError("unknown prefill instance or stale generation")
            if transfer.nano.expires_at <= time.time():
                raise ValueError("KV lease expired")
        return request

    def completion_header(self, kind):
        return {"id": "chatcmpl-" + uuid.uuid4().hex, "object": kind,
                "created": int(time.time()), "model": self.config.served_model_name}

    @staticmethod
    def stream_event(header, delta, finish_reason=None):
        chunk = {**header, "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}
        return "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"

    def response(self, result):
        config = self.config
        response = {
            **self.completion_header("chat.completion"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": result.text},
                         "finish_reason": result.finish_reason}],
            "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
                      "total_tokens": result.prompt_tokens + result.completion_tokens},
        }
        if config.role == "prefill":
            transfer = DecodeKV.model_validate(result.kv_transfer_params)
            if (transfer.remote_engine_id != config.instance_id
                or transfer.nano.generation != config.engine_generation
                or transfer.nano.expires_at <= time.time()):
                raise RuntimeError("prefill returned invalid lease ownership")
            response["kv_transfer_params"] = transfer.model_dump()
        elif result.kv_transfer_params is not None:
            raise RuntimeError("internal metadata must not appear in a final completion")
        return response
