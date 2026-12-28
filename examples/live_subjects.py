#!/usr/bin/env python3
"""Narrated example: constructing the LIVE adapters (not run by tests).

Live mode needs things this package deliberately does not supply:
model weights you fetched yourself (hash-check them), and for
Skywork the torch/transformers stack, or for SenseNova the model's
own infer binary. GPU is optional in both adapters.

This file is a construction recipe. Running it prints the recipe and
exits 0; it does not attempt a model load.
"""

RECIPE = """
Skywork-Reward (Bradley-Terry scalar referee):

    from decision_battery.skywork import SkyworkRewardSubject
    subject = SkyworkRewardSubject(
        model="/path/to/Skywork-Reward-V2-Qwen3-0.6B",   # your download
        device="cuda",            # or "cpu" — GPU is optional
        expected_hashes={"/path/to/model.safetensors": "<sha256>"})
    raw = run_chirp(subject, load_battery())   # {"score": ...} per item
    subject.score_pair(user_text, chosen_text) # single-pair scoring
    subject.score_pairs([(u, chosen), (u, rejected)])

SenseNova-Decision (choice-question decision head):

    from decision_battery.sensenova import SenseNovaDecisionSubject
    subject = SenseNovaDecisionSubject(
        binary="/path/to/sensenova-decision-infer",
        model="/path/to/SenseNova-Decision-4B-Q4_K_M.gguf",
        mmproj="/path/to/mmproj-SenseNova-Decision-4B-F16.gguf")
    decision = subject.decide(item_text)  # choice, probabilities,
                                          # margin, abstain_mass
    raw = run_chirp(subject, load_battery())  # pos/neg battery shape
"""

if __name__ == "__main__":
    print(RECIPE)
