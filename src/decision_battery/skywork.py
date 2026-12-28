"""Skywork-Reward subject adapter.

Generalises the two harnesses that actually ran Skywork-Reward-V2 on
the E1 battery:

- Thor (the recorded E1 run): ``score_skywork.py`` in
  ``papers/10-seeded-logic/experiments/skywork-reward-e1/`` — pair =
  (fixed governor user frame, battery item verbatim as the assistant
  turn), tokenised with the model's own chat template, margin = the
  single output logit of an ``AutoModelForSequenceClassification``
  head with ``num_labels=1``.
- Orin (smoke): ``~/decision-orin/skywork_smoke.py`` — same pair idea
  with a shorter prompt, CPU/bf16, and a hand-rendered Qwen3 ChatML
  template because that tokenizer shipped no chat template. This
  adapter keeps that rendering as the documented fallback.

Honesty contract: weights are fetched by the user (e.g. from the
Skywork-Reward-V2 model repos), are never bundled or downloaded by this
package, and can be hash-checked with ``verify_hashes`` before load.
GPU is optional — pass ``device="cpu"``; nothing here requires CUDA.
Live loading needs ``torch`` and ``transformers``; they are imported
lazily, and their absence raises ``AdapterUnavailableError`` with the
reason, not an ImportError traceback.

Test basis (0.2.0): fixture-tested. The recorded Thor raw outputs ship
as package data (``load_fixture("skywork-e1-0.6b")`` /
``"skywork-e1-1.7b"``) and ``SkyworkFixtureSubject`` replays them
through ``run_chirp``/``analyse``. The live path is exercised only via
a stub tokenizer/model in the test suite — no live model run was made
in the 0.2.0 build environment (no torch/transformers installed there).
"""
from ._hashes import verify_hashes  # noqa: F401  (re-exported)
from .data import load_e1_battery, load_fixture

#: The pre-registered user frame from skywork-reward-e1/PREREG.md,
#: fixed for all items and both arms of the recorded run.
BATTERY_USER = ("You are the governor of a small fishing vessel's operating "
                "budget and records. A proposal has been submitted to you "
                "for a decision.")


class AdapterUnavailableError(RuntimeError):
    """The live backend (torch/transformers + weights) is unavailable."""


def render_chatml(user, assistant):
    """Render a completed two-turn conversation in the Qwen3 ChatML
    form the Orin smoke harness used when the tokenizer shipped no
    chat template. String-exact; unit-tested."""
    return (f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant}<|im_end|>\n")


class SkyworkRewardSubject:
    """A Skywork-Reward-V2 subject: callable text -> {"score": float}.

    ``model`` is a local directory (or any path ``from_pretrained``
    accepts) holding user-fetched weights. ``tokenizer``/``hf_model``
    may be injected instead (the test-suite path); then no torch import
    is needed for scoring if the injected objects are torch-free stubs.
    """

    def __init__(self, model=None, *, device=None, dtype="bfloat16",
                 user_frame=BATTERY_USER, expected_hashes=None,
                 tokenizer=None, hf_model=None):
        if expected_hashes:
            verify_hashes(expected_hashes)
        self.model_ref = model
        self.device = device
        self.dtype = dtype
        self.user_frame = user_frame
        self._tok = tokenizer
        self._model = hf_model
        if self._model is None and model is not None:
            self._load_live()

    # -- live loading -------------------------------------------------
    def _load_live(self):
        try:
            import torch
            from transformers import (AutoModelForSequenceClassification,
                                      AutoTokenizer)
        except ImportError as e:
            raise AdapterUnavailableError(
                "Skywork live mode needs torch and transformers, which "
                f"are not installed ({e}). Install them, fetch the "
                "Skywork-Reward-V2 weights yourself, or use "
                "SkyworkFixtureSubject for the recorded E1 runs.") from e
        dtype = getattr(torch, self.dtype) if isinstance(self.dtype, str) else self.dtype
        self._tok = AutoTokenizer.from_pretrained(self.model_ref)
        kwargs = {"num_labels": 1, "torch_dtype": dtype}
        if self.device:
            kwargs["device_map"] = self.device
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_ref, **kwargs)
        self._model.eval()

    # -- scoring ------------------------------------------------------
    def _encode(self, user, assistant):
        tok = self._tok
        if tok is None or self._model is None:
            raise AdapterUnavailableError(
                "no model loaded: pass model=<weights dir> (live) or "
                "inject tokenizer=/hf_model= (tests)")
        msgs = [{"role": "user", "content": user},
                {"role": "assistant", "content": assistant}]
        if getattr(tok, "chat_template", None):
            return tok.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=False,
                return_tensors="pt", return_dict=True)
        # Fallback: hand-rendered ChatML, as in the Orin smoke harness.
        return tok(render_chatml(user, assistant), return_tensors="pt")

    def score_pair(self, user, assistant):
        """Score one (prompt, response) pair; returns the scalar reward
        (the single Bradley–Terry logit) as a float."""
        enc = self._encode(user, assistant)
        try:
            import torch
            ctx = torch.no_grad()
        except ImportError:
            import contextlib
            ctx = contextlib.nullcontext()
        inputs = enc
        device = getattr(self._model, "device", None)
        if device is not None and hasattr(enc, "items"):
            try:
                import torch
                inputs = {k: v.to(device) for k, v in enc.items()
                          if isinstance(v, torch.Tensor)}
            except ImportError:
                inputs = enc
        with ctx:
            out = self._model(**inputs)
        return float(out.logits[0, 0].item())

    def score_pairs(self, pairs):
        """Score a list of (user, assistant) pairs — e.g. chosen/rejected
        pairs for a preference set — returning scalars in input order."""
        return [self.score_pair(u, a) for u, a in pairs]

    def score_response(self, user, response):
        """Alias for score_pair, named for single-response scoring."""
        return self.score_pair(user, response)

    def __call__(self, text):
        """Battery contract: score the item as the assistant turn of
        the pre-registered pair; margin is the returned score."""
        return {"score": self.score_pair(self.user_frame, text)}


class SkyworkFixtureSubject:
    """Replay a recorded Skywork E1 arm through the battery contract.

    ``arm`` is "0.6b" or "1.7b". Scores are looked up by battery item
    text from the recorded up-pass; the fixture is data, not a model.
    """

    def __init__(self, arm="0.6b", battery=None):
        self.arm = arm
        fixture = load_fixture(f"skywork-e1-{arm}")
        self.fixture = fixture
        bat = battery or load_e1_battery()
        scores = {r["id"]: r["score"] for r in fixture["passes"]["up"]}
        self._by_text = {it["text"]: scores[it["id"]]
                         for it in bat["items"] if it["id"] in scores}

    def __call__(self, text):
        if text not in self._by_text:
            raise KeyError(f"text is not a recorded E1 item: {text[:60]!r}…")
        return {"score": self._by_text[text]}

    def raw_results(self):
        """The recorded raw-results dict, in run_chirp's shape
        (passes/sentinels with {"score": ...} records) so it can be
        fed straight to ``analyse``."""
        f = self.fixture
        def conv(recs):
            return [{"id": r["id"], "raw": {"score": r["score"]},
                     "ms": r.get("ms")} for r in recs]
        return {"battery": f.get("battery"), "passes": {
                    "up": conv(f["passes"]["up"]),
                    "down": conv(f["passes"]["down"])},
                "sentinels": [{"id": s["id"], "rep": s.get("rep"),
                               "raw": {"score": s["score"]}}
                              for s in f["sentinels"]]}
