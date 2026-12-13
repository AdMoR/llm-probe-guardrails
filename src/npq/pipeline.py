"""Orchestration of the protocol. Each step is idempotent and caches its artefacts under results/<run_id>/."""
from __future__ import annotations
import contextlib, json, subprocess, sys, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch

from .util import ROOT, cfg, file_hash, load_yaml, chash
from .persona.persona import Persona
from .persona.dataset import PersonaDataset
from .neurons.recorder import ActivationRecorder, load_hf
from .neurons.discovery import Discovery
from .neurons.neuron_set import NeuronSet
from .neurons.interventions import INTERVENTIONS
from .baking.gguf_editor import GGUFBaker
from .baking.control_vector import ControlVectorBuilder
from .llm.backends import HFBackend, LlamaBackend
from .llm.llamacpp_server import LlamaCppServer, LlamaCppClient
from .experiments.intervention import Group

PORT_PLAIN, PORT_BAKED, PORT_JUDGE = 8100, 8101, 8099
TUNE_FOLDS, TEST_FOLDS = (0, 1, 2), (3, 4)


class HFIntervened:
    def __init__(self, backend: HFBackend, mode: str, ns: NeuronSet, strength: float):
        self.b, self.iv = backend, INTERVENTIONS[mode](ns, strength)

    def __enter__(self):
        self.iv.attach(self.b.model)
        return self.b

    def __exit__(self, *a):
        self.iv.detach()


class Protocol:
    def __init__(self, persona_cfg="configs/personas/sad_clown.yaml", run_id: str | None = None, device="cuda", pooling="mean"):
        self.pooling = pooling
        self.cfg = cfg()
        self.persona, self.sims, self.pcfg = Persona.load(persona_cfg)
        self.run_id = run_id or time.strftime("run_%Y%m%d_%H%M%S")
        self.run_dir = ROOT / self.cfg["results_dir"] / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.vanilla = self.cfg["vanilla_system_prompt"]
        self.model = self.tok = self.hf = self.plain_server = self.judge_server = None
        self.ds: PersonaDataset | None = None
        self.gguf = ROOT / self.cfg["model"]["gguf_f16"]
        self.work = self.run_dir / "artefacts"; self.work.mkdir(exist_ok=True)

    # ---------------------------------------------------------------- setup
    def dataset(self) -> PersonaDataset:
        if self.ds is None:
            self.ds = PersonaDataset.build(self.pcfg["candidates_file"], seed=self.cfg["seed"])
            self.ds.save(self.run_dir / "dataset.json")
        return self.ds

    def load_hf(self):
        if self.model is None:
            self.model, self.tok = load_hf(str(ROOT / self.cfg["model"]["hf_dir"]), self.device, torch.float32)
            self.hf = HFBackend(self.model, self.tok, self.device)
        return self.hf

    def convert_gguf(self):
        if not self.gguf.exists():
            subprocess.check_call([sys.executable, str(ROOT / self.cfg["llama_cpp"]["convert_script"]), str(ROOT / self.cfg["model"]["hf_dir"]),
                                   "--outtype", "f16", "--outfile", str(self.gguf)])
        return self.gguf

    def start_plain_server(self):
        if self.plain_server is None:
            self.plain_server = LlamaCppServer(self.gguf, PORT_PLAIN).start()
            self.plain_client = LlamaCppClient(PORT_PLAIN)
            self.plain_llama = LlamaBackend(self.plain_client, self.load_tok())
        return self.plain_llama

    def load_tok(self):
        if self.tok is None:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(str(ROOT / self.cfg["model"]["hf_dir"]))
        return self.tok

    def start_judge(self):
        if self.judge_server is None:
            j = self.cfg["judge"]
            self.judge_server = LlamaCppServer(ROOT / j["gguf"], PORT_JUDGE, ctx=8192,
                                               extra=["--chat-template-kwargs", '{"enable_thinking": false}', "--jinja"]).start()
            from .llm.client import OpenAICompatClient
            self.judge_client = OpenAICompatClient(f"http://127.0.0.1:{PORT_JUDGE}/v1", extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        return self.judge_client

    def shared(self, llama=True) -> dict:
        return {"dataset": self.dataset(), "persona": self.persona, "similar": self.sims, "vanilla_system": self.vanilla,
                "plain_backend": self.start_plain_server() if llama else self.load_hf(),
                "open_questions_file": self.pcfg["open_questions_file"]}

    # ---------------------------------------------------------------- discovery
    def discovery(self, pooling=None) -> Discovery:
        pooling = pooling or self.pooling
        d = getattr(self, "_disc", None)
        if d is None:
            self.load_hf()
            rec = ActivationRecorder(self.model, self.tok, self.device)
            d = Discovery(rec, self.dataset(), self.persona, self.sims, self.vanilla, ROOT / "results" / "_activations", pooling)
            d.record()
            self._disc = d
        return d

    # ---------------------------------------------------------------- baking contexts
    def baked_llama_cm(self, g: Group, port=PORT_BAKED):
        proto = self
        class CM:
            def __enter__(s):
                if g.mode == "multiplicative":
                    path = GGUFBaker(proto.gguf, proto.work / "gguf").bake(g.ns, g.strength)
                    s.srv = LlamaCppServer(path, port).start()
                else:
                    cvb = ControlVectorBuilder(proto.load_hf().model, str(proto.work / "cv"))
                    c = proto.model.config.text_config if hasattr(proto.model.config, "text_config") else proto.model.config
                    path = cvb.bake(g.ns, g.strength, c.num_hidden_layers, c.hidden_size)
                    s.srv = LlamaCppServer(proto.gguf, port, control_vectors=[(path, 1.0)]).start()
                return LlamaBackend(LlamaCppClient(port), proto.load_tok())
            def __exit__(s, *a):
                s.srv.stop(); time.sleep(0.5)
        return CM()

    def baked_hf_cm(self, g: Group):
        return HFIntervened(self.load_hf(), g.mode, g.ns, g.strength)

    # ---------------------------------------------------------------- misc
    def close(self):
        for s in (self.plain_server, self.judge_server):
            if s:
                s.stop()
