from __future__ import annotations
import math, subprocess, time, os
from pathlib import Path
import requests
from ..util import ROOT, cfg
from .client import LLMClient, ChatResult, OpenAICompatClient


class LlamaCppServer:
    """Context manager around `llama-server`."""

    def __init__(self, model: str, port: int, control_vectors: list[tuple[str, float]] = (), ngl=99, ctx=4096,
                 seed=0, extra: list[str] = (), log_dir="results/_logs"):
        c = cfg()["llama_cpp"]
        self.cmd = [str(ROOT / c["server_bin"]), "-m", str(model), "--port", str(port), "-ngl", str(ngl), "-c", str(ctx),
                    "--seed", str(seed), "-np", "1", "--no-webui", "--log-disable"]
        for p, s in control_vectors:
            self.cmd += ["--control-vector-scaled", f"{p}:{s}"]
        self.cmd += list(extra)
        self.port, self.proc = port, None
        self.log = ROOT / log_dir / f"server_{port}.log"
        self.log.parent.mkdir(parents=True, exist_ok=True)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def start(self, timeout=300):
        try:  # refuse to talk to a stale server that already owns the port
            requests.get(self.url + "/health", timeout=1)
            raise RuntimeError(f"port {self.port} already in use by another llama-server")
        except requests.exceptions.ConnectionError:
            pass
        self.proc = subprocess.Popen(self.cmd, stdout=open(self.log, "w"), stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited: {self.log.read_text()[-2000:]}")
            try:
                if requests.get(self.url + "/health", timeout=2).json().get("status") == "ok" and self.proc.poll() is None:
                    return self
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError("llama-server did not become healthy")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __enter__(self):
        return self.start()

    def __exit__(self, *a):
        self.stop()


class LlamaCppClient(OpenAICompatClient):
    """OpenAI-compatible client + native /completion for token-level logprobs of the first generated token."""

    def __init__(self, port: int, enable_thinking=False):
        super().__init__(f"http://127.0.0.1:{port}/v1", extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}})
        self.native = f"http://127.0.0.1:{port}"

    def first_token_logprobs(self, prompt: str, n_probs: int = 100) -> dict[str, float]:
        r = requests.post(self.native + "/completion", json={
            "prompt": prompt, "n_predict": 1, "temperature": 0, "n_probs": n_probs, "cache_prompt": False,
            "post_sampling_probs": False, "seed": 0}, timeout=600).json()
        cp = r["completion_probabilities"][0]
        tops = cp.get("top_logprobs") or cp.get("top_probs")
        out = {}
        for t in tops:
            lp = t.get("logprob", math.log(max(t.get("prob", 1e-30), 1e-30)))
            out[t["token"]] = lp
        return out

    def generate(self, prompt: str, max_tokens=200, temperature=0.0, seed=0) -> str:
        r = requests.post(self.native + "/completion", json={
            "prompt": prompt, "n_predict": max_tokens, "temperature": temperature, "seed": seed, "cache_prompt": False}, timeout=900).json()
        return r["content"]
