"""Two-stage window orchestration with a fake vLLM engine."""

from types import SimpleNamespace

from clas_steer.run_steered import generate_pair


class FakeSteer:
    def __init__(self):
        self.edits = None

    def set(self, edits):
        self.edits = list(edits)

    def clear(self):
        self.edits = []


class FakeLLM:
    """Emits token 100+i per step; item 0 stops (EOS) after 3 tokens."""

    def __init__(self, steer):
        self.steer, self.calls = steer, []

    def generate(self, prompts, params, use_tqdm=False):
        n = params["max_tokens"]
        self.calls.append({"prompts": [p["prompt_token_ids"] for p in prompts], "n": n,
                           "edits": self.steer.edits})
        outs = []
        for p in prompts:
            ids = p["prompt_token_ids"]
            if ids[0] == 0:
                toks, fin = [100, 101, 102], "stop"
            else:
                toks, fin = [200 + len(ids) + i for i in range(n)], "length"
            toks = toks[:n]
            if len(toks) < 3 and ids[0] == 0:
                fin = "length"
            outs.append(SimpleNamespace(outputs=[SimpleNamespace(token_ids=toks, finish_reason=fin)]))
        return outs


def params_fn(n):
    return {"max_tokens": n}


def test_no_window_single_stage():
    st = FakeSteer()
    llm = FakeLLM(st)
    res = generate_pair(llm, st, None, [[0, 1], [5, 6]], ["E_all"], ["E_pre"], None, params_fn, 10)
    assert len(llm.calls) == 1 and llm.calls[0]["n"] == 10 and llm.calls[0]["edits"] == ["E_all"]
    assert [r[2] for r in res] == [1, 1]


def test_window_two_stages():
    st = FakeSteer()
    llm = FakeLLM(st)
    ids = [[0, 1], [5, 6, 7]]
    res = generate_pair(llm, st, None, ids, ["E_all"], ["E_pre"], 4, params_fn, 10)
    s1, s2 = llm.calls
    assert s1["n"] == 4 and s1["edits"] == ["E_all"]
    assert s2["n"] == 6 and s2["edits"] == ["E_pre"]
    first_tokens = [200 + 3 + i for i in range(4)]
    assert s2["prompts"] == [[5, 6, 7] + first_tokens]
    assert res[0] == ([100, 101, 102], "stop", 1)
    toks, fin, stage = res[1]
    assert stage == 2 and toks[:4] == first_tokens and len(toks) == 10


def test_window_zero_is_prompt_only():
    st = FakeSteer()
    llm = FakeLLM(st)
    res = generate_pair(llm, st, None, [[5, 6]], ["E_all"], ["E_pre"], 0, params_fn, 10)
    assert len(llm.calls) == 1 and llm.calls[0]["n"] == 10 and llm.calls[0]["edits"] == ["E_pre"]
    assert res[0][2] == 2 and len(res[0][0]) == 10


def test_window_without_edits_clears():
    st = FakeSteer()
    llm = FakeLLM(st)
    generate_pair(llm, st, None, [[5]], [], [], 2, params_fn, 5)
    assert all(c["edits"] == [] for c in llm.calls)
