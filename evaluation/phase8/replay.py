"""Single-caller fixed-shape CUDA graph buckets for the local Granite encoder."""

from threading import Lock
from time import perf_counter


class Replay:
    def __init__(self, encoder):
        self.model = encoder.model
        self.tokenizer = encoder.tok
        self.buckets = {}
        self.lock = Lock()

    def __call__(self, query):
        return self.batch([query])[0][0]

    def batch(self, queries):
        import torch

        if not queries or len(queries) > 8:
            raise ValueError("Expected one to eight queries")
        with self.lock, torch.inference_mode():
            start = perf_counter()
            tokens = self.tokenizer(
                queries,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            width = next(n for n in (32, 128, 512) if n >= tokens.input_ids.size(1))
            key = len(queries), width
            t = perf_counter()
            if key not in self.buckets:
                device = torch.device("cuda")
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    static = self.tokenizer(
                        ["warm up"] * len(queries),
                        padding="max_length",
                        max_length=width,
                        return_tensors="pt",
                    ).to(device)

                    def forward():
                        y = self.model(**static).last_hidden_state[:, 0].float()
                        return torch.nn.functional.normalize(y, dim=1)

                    for _ in range(3):
                        forward()
                    stream.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        v = forward()
                torch.cuda.current_stream().wait_stream(stream)
                self.buckets[key] = (
                    graph,
                    static,
                    v,
                    {
                        k: torch.empty_like(a, device="cpu", pin_memory=True)
                        for k, a in static.items()
                    },
                )
            graph, static, v, host = self.buckets[key]
            for k, buf in host.items():
                buf.fill_(self.tokenizer.pad_token_id if k == "input_ids" else 0)
                buf[:, : tokens[k].size(1)].copy_(tokens[k])
                static[k].copy_(buf, non_blocking=True)
            ready = perf_counter()
            graph.replay()
            result = v.cpu().numpy()
            end = perf_counter()
            return result, dict(
                token_ms=1000 * (t - start),
                stage_h2d_ms=1000 * (ready - t),
                replay_d2h_ms=1000 * (end - ready),
            )
