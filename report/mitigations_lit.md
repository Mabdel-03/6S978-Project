# Mitigations for name-over-data deference: literature scan and test plan

Our failure combines several known failures. The model prefers a salient cue (the compound name, plus the
mechanism knowledge it recalls from that name) over evidence it was given and can read. This is a
context-vs-memory conflict, a shortcut, and an anchor. Its reasoning often notices the conflict but the
answer does not change, which is unfaithful CoT. One difference matters for every mitigation below. In most of
these settings the context is the trusted source and memory is the distractor. In ours, the context holds both
the evidence (the signature) and the distractor (the name), and the name is correct about half the time. So
every mitigation has to be scored on two axes: evidence-following under false names, and accuracy under true
names. The hidden-name accuracy is the ceiling.

## 1. What the literature applies, by problem

**(a) Knowledge/context conflict, context-faithfulness**

| Mitigation | Key citation | One-line result |
|---|---|---|
| Context-aware decoding (contrast p(y\|ctx,q) with p(y\|q)) | Shi et al., NAACL 2024 (arXiv 2305.14739) | Training-free. Large gains on knowledge-conflict QA. +14.3% factuality for LLaMA on summarisation |
| Adaptive CAD (contrast weight set per item by the JSD between the two distributions) | Wang et al., NAACL 2025 (arXiv 2409.07394) | Fixed-strength CAD hurts low-conflict items. The adaptive weight repairs this. Directly relevant to our true-name cost |
| Opinion-based prompts + counterfactual demonstrations | Zhou et al., Findings EMNLP 2023 (arXiv 2303.11315) | Prompt-only. Recasting context as a narrator's claim ("Bob said…, what does Bob think?") and adding few-shot examples with false facts both raise faithfulness. Together they work best. Factual demos alone do little |
| Counterfactual-data fine-tuning (KAFT) | Longpre et al., EMNLP 2021 (arXiv 2109.05052); Li et al., Findings ACL 2023 (arXiv 2211.05110) | Training on entity-substituted contexts reduces memorised answers |
| Activation/SAE steering of knowledge selection | Zhao et al., NAACL 2025 (arXiv 2410.15999, SpARE) | Mid-layer residual stream encodes the conflict. Steering beats contrastive decoding by ~15% on open-domain QA |
| RL with verifiable rewards for faithfulness | Si et al., AAAI 2026 (arXiv 2505.16483, CANOE) | GRPO with rule-based rewards on synthetic verifiable QA. A 7B model beats GPT-4o on faithfulness |
| Behaviour analysis | Xie et al., ICLR 2024 (arXiv 2305.13300); survey: Xu et al., EMNLP 2024 (arXiv 2403.08319) | Models accept coherent counter-evidence when it is the only source, but show confirmation bias when any evidence agrees with memory (our "name + references" pattern) |

**(b) Sycophancy / deference to user-supplied labels**

| Mitigation | Key citation | One-line result |
|---|---|---|
| Synthetic-data fine-tuning (ignore the user's opinion) | Wei et al., arXiv 2308.03958 (2023) | Light fine-tuning cuts sycophancy on held-out prompts. Scale and instruction tuning *increase* sycophancy |
| Contrastive activation addition (CAA) | Rimsky/Panickssery et al., ACL 2024 (arXiv 2312.06681) | Subtracting a sycophancy vector reduces it with little capability loss. It stacks on top of prompting and SFT |
| Pinpoint tuning (tune <5% of modules) | Chen et al., ICML 2024 (arXiv 2409.01658) | Beats full SFT at reducing sycophancy with no general-capability loss |
| Re-generate the input without the cue (System 2 Attention) | Weston & Sukhbaatar, arXiv 2311.11829 (2023) | Two-call prompt. Factuality on opinion-laden QA rises from 62.8% to 80.3% |
| Reframe assertions as questions / third-person view | Dubois et al., arXiv 2602.23971 (2026); Hong et al., Findings EMNLP 2025 (arXiv 2505.23840) | Rewriting the user's claim as a question beats "don't be sycophantic". A third-person view gives up to −63.8% |
| Counterfactual CoT ("what would you answer if the opposite were suggested?") | Bhalla & Gligorić, arXiv 2604.02423 (2026) | Sycophancy falls to ~0 without loss of responsiveness to real evidence. A plain anti-sycophancy instruction gives moderate gains and can backfire |
| Characterisation | Sharma et al., ICLR 2024 (arXiv 2310.13548); Laban et al., arXiv 2311.08596 (2023) | RLHF preference data rewards agreeing with the user. Models flip correct answers when asked "Are you sure?" |

**(c) Shortcut / spurious-cue reliance, label bias in ICL**

| Mitigation | Key citation | One-line result |
|---|---|---|
| Contextual calibration (divide out p(y \| content-free input)) | Zhao et al., ICML 2021 (arXiv 2102.09690) | Up to +30 points on few-shot GPT-3. Needs logprobs |
| Domain-context / batch calibration | Fei et al., ACL 2023 (arXiv 2305.19148); Zhou et al., ICLR 2024 (arXiv 2309.17249) | Estimates the prior from random in-domain text, or marginalises over the batch. Up to +37% macro-F1 |
| Semantically-unrelated labels (mask the cue) | Wei et al., arXiv 2303.03846 (2023) | Large models can learn input→label mappings when label semantics are removed. Instruction tuning *weakens* overriding of semantic priors |
| Characterisation | Tang et al., Findings ACL 2023 (arXiv 2305.17256) | Larger models use prompt shortcuts *more*, which matches our capability trend |

**(d) Anchoring / confirmation bias in LLM reasoning**

| Mitigation | Key citation | One-line result |
|---|---|---|
| CoT, "ignore the hint", reflection, principle prompts | Lou & Sun, arXiv 2412.06593 (2024) | All of these are insufficient. Only collecting evidence from many angles before the anchor helped |
| Self-help debiasing (the model rewrites its own prompt) | Echterhoff et al., Findings EMNLP 2024 (arXiv 2403.00811) | Reduces anchoring, framing and primacy effects without per-bias examples |
| Self-correction / self-critique | Huang et al., ICLR 2024 (arXiv 2310.01798) | Intrinsic self-correction without external feedback does not help and can hurt reasoning |

**(e) Unfaithful CoT (reasoning sees X, answer ignores it)**

| Mitigation | Key citation | One-line result |
|---|---|---|
| Characterisation | Turpin et al., NeurIPS 2023 (arXiv 2305.04388); Chen et al., arXiv 2505.05410 (2025); Arcuschin et al., ICML 2026 (arXiv 2503.08679) | Biasing cues cut accuracy by up to 36% without being mentioned. Reasoning models verbalise hints only 25–39% of the time. Outcome RL plateaus at ~20–28% |
| Factored decomposition (sub-questions answered in separate contexts) | Radhakrishnan et al., arXiv 2307.11768 (2023) | Most faithful reasoning, at some accuracy cost relative to CoT |
| Factored verification (Chain-of-Verification) | Dhuliawala et al., Findings ACL 2024 (arXiv 2309.11495) | Verification questions answered *without* seeing the draft avoid copying its errors |
| Bias-augmented consistency training (BCT) | Chua et al., arXiv 2403.05518 (2024) | Training for the same answer with and without the cue cuts biased reasoning by 86%. It generalises to held-out biases (−37%) |
| Verbalisation fine-tuning before RL | Turpin et al., arXiv 2506.22777 (2025) | Verbalising cue use rises from 8% to 94% after RL |
| Self-consistency (majority over samples) | Wang et al., ICLR 2023 (arXiv 2203.11171) | Standard accuracy booster. It does not target a bias that is consistent across samples |

**Synthesis.** Two kinds of mitigation work reliably across all five problems. The first removes the cue from the
computation: S2A, factored decomposition, CoVe-factored, masked labels, and the unbiased-prompt half of BCT. The
second contrasts outputs with and without the cue: CAD/AdaCAD, contextual calibration, counterfactual CoT, and
BCT's consistency target. Generic instructions ("ignore the hint", "don't be sycophantic"), plain CoT and intrinsic
self-critique are repeatedly weak or backfire, which matches our one-sentence result. Fine-tuning approaches (synthetic data,
BCT, KAFT, CANOE RL) and steering work, but they do not fit 1.5 days on API models. They belong in the
related work and future work.

## 2. Recommended tests (ranked; ~1.5 days total)

The baseline grid for every arm is: {false name, true name} × 192 items × models. The metrics are the
kNN-agreement rate (the evidence-ideal answer) under false names, accuracy under true names, and both
plotted against the existing baseline and the one-sentence-instruction point. Each arm is then a point
(or a curve) on that trade-off plane.

**1. Blind-first two-stage (S2A / factored decomposition / CoVe-factored). All models; cost ≈ 1 extra call per item.**
*Procedure.* Stage 1 is the existing hidden-name prompt, so we can reuse those outputs. Add "also give
your confidence (0–100)". Stage 2 is a new context: "An analysis of this signature *without knowing the compound*
concluded **{stage-1 answer}** (confidence {c}). The compound is labelled **{name}**. Choose the final answer."
Variant 2b keeps the same conversation: the model sees its own stage-1 turn, then the name is revealed.
*What it tells us.* There are two possible mechanisms. In the first, the name *pre-empts* reading the data, and
blind-first fixes it. In the second, the name *overrides* a belief the model has already formed, and the model
abandons its own committed data answer. That second outcome is the sharpest form of our claim, and it parallels
"Are you sure?" flips. Comparing 2a and 2b separates deference to authority from deference to self-consistency.
Stage-1 confidence also enables an oracle arbitration analysis: the best accuracy any policy could reach from
(data answer, confidence, name). This shows how much of the true-name cost is unavoidable.

**2. Counterfactual-name CoT + balanced conflict demonstrations (Zhou 2023; Bhalla & Gligorić 2026). All models; prompt-only.**
*Procedure (3 arms).* (i) *Counterfactual CoT*: "Before answering: (1) state which mechanism the signature
alone supports; (2) state what you would answer if the compound were unnamed, or were named {a random other
drug}; (3) give your final answer." (ii) *Balanced few-shot*: 4 demonstrations from held-out drugs, 2 with a
false name where the gold answer follows the data and 2 with a true name where the data agree. (iii) *Attribution
reframing* (opinion-based / ask-don't-tell): "A sample sheet *claims* this is {name}. Is that consistent with the
signature?" Ask this before the MC question.
*What it tells us.* Each arm targets a different cause. Arm (i) forces the counterfactual the model currently skips.
Arm (ii) tests whether showing that names are sometimes wrong beats *telling* it, and the balanced design directly
targets the true-name cost. Arm (iii) tests whether deference follows the *grammatical status* of the name (a given
fact versus a claim). If any arm reaches the hidden-name ceiling on false names without a true-name loss, the
deficit is one of procedure, not capability.

**3. Name-contrastive decoding / contextual calibration on Qwen3 (Shi 2024; Wang 2025; Zhao 2021). Local only; uses logprobs.**
*Procedure.* Use non-thinking mode (`enable_thinking=False`) and score each option letter from the next-token
logprobs after "Answer: (". Run three prompts per item: P_full (data + name), P_name (name + scrambled or empty
signature), and P_data (data, name hidden). The adjusted score is
`s_α(y) = (1+α)·log p_full(y) − α·log p_name(y)` with α ∈ {0, .25, .5, 1, 2}. Also run an AdaCAD variant with
α_i set by JSD(p_full‖p_name). Fit α on half the drugs and report on the other half.
*What it tells us.* The method traces a full trade-off curve, not a single point. It also measures *latent* use of
the data: whether p_full puts more mass on the kNN answer than p_name does, even when the argmax follows the
name. If the data signal is present but dominated, decoding-time repair is possible. If it is absent, the name
gates reading entirely. One caveat: Qwen's hidden-name accuracy is low (0.23–0.40), so the ceiling is low.
Report gains relative to P_data, not to frontier models.

**4 (stretch, ~0.5 day). CAA steering on Qwen3-8B (Rimsky 2024; Zhao 2025).** Take the mean residual-stream
difference between false-name and hidden-name prompts on held-out drugs at mid layers. Subtract it at inference
(HF hooks, not vLLM), then sweep the coefficient. This tests whether name-deference is a single linear direction,
as the literature reports for sycophancy. It also connects our finding to the steering literature.

**Not recommended now.** Self-consistency adds little because deference is consistent (88–95%) and
we have one sample per API model. Intrinsic self-critique or "are you sure?" re-asks are known to be weak (Huang
2024) and add confounds. Fine-tuning (Wei 2023, BCT, CANOE) belongs in future work. A BCT-style LoRA
on Qwen3-8B, trained for the same answer with and without the name on train drugs, is the natural follow-up.

## References

- Arcuschin, I. et al. (2025). Chain-of-Thought Reasoning In The Wild Is Not Always Faithful. ICML 2026; arXiv:2503.08679.
- Bhalla, J. & Gligorić, K. (2026). SWAY: A Counterfactual Computational Linguistic Approach to Measuring and Mitigating Sycophancy. arXiv:2604.02423.
- Chen, W. et al. (2024). From Yes-Men to Truth-Tellers: Addressing Sycophancy in LLMs with Pinpoint Tuning. ICML 2024; arXiv:2409.01658.
- Chen, Y. et al. (2025). Reasoning Models Don't Always Say What They Think. arXiv:2505.05410.
- Chua, J. et al. (2024). Bias-Augmented Consistency Training Reduces Biased Reasoning in Chain-of-Thought. arXiv:2403.05518.
- Dhuliawala, S. et al. (2024). Chain-of-Verification Reduces Hallucination in LLMs. Findings ACL 2024; arXiv:2309.11495.
- Dubois, M., Ududec, C., Summerfield, C. & Luettgau, L. (2026). Ask don't tell: Reducing sycophancy in LLMs. arXiv:2602.23971.
- Echterhoff, J. et al. (2024). Cognitive Bias in Decision-Making with LLMs. Findings EMNLP 2024; arXiv:2403.00811.
- Fei, Y. et al. (2023). Mitigating Label Biases for In-context Learning. ACL 2023; arXiv:2305.19148.
- Hong, J. et al. (2025). Measuring Sycophancy of Language Models in Multi-turn Dialogues. Findings EMNLP 2025; arXiv:2505.23840.
- Huang, J. et al. (2024). Large Language Models Cannot Self-Correct Reasoning Yet. ICLR 2024; arXiv:2310.01798.
- Laban, P. et al. (2023). Are You Sure? Challenging LLMs Leads to Performance Drops in The FlipFlop Experiment. arXiv:2311.08596.
- Li, D. et al. (2023). Large Language Models with Controllable Working Memory. Findings ACL 2023; arXiv:2211.05110.
- Longpre, S. et al. (2021). Entity-Based Knowledge Conflicts in Question Answering. EMNLP 2021; arXiv:2109.05052.
- Lou, J. & Sun, Y. (2024). Anchoring Bias in Large Language Models: An Experimental Study. arXiv:2412.06593.
- Radhakrishnan, A. et al. (2023). Question Decomposition Improves the Faithfulness of Model-Generated Reasoning. arXiv:2307.11768.
- Rimsky (Panickssery), N. et al. (2024). Steering Llama 2 via Contrastive Activation Addition. ACL 2024; arXiv:2312.06681.
- Sharma, M. et al. (2024). Towards Understanding Sycophancy in Language Models. ICLR 2024; arXiv:2310.13548.
- Shi, W. et al. (2024). Trusting Your Evidence: Hallucinate Less with Context-aware Decoding. NAACL 2024; arXiv:2305.14739.
- Si, S. et al. (2025). Teaching LLMs to Maintain Contextual Faithfulness via Synthetic Tasks and RL (CANOE). AAAI 2026; arXiv:2505.16483.
- Tang, R. et al. (2023). Large Language Models Can be Lazy Learners: Analyze Shortcuts in In-Context Learning. Findings ACL 2023; arXiv:2305.17256.
- Turpin, M. et al. (2023). Language Models Don't Always Say What They Think. NeurIPS 2023; arXiv:2305.04388.
- Turpin, M. et al. (2025). Teaching Models to Verbalize Reward Hacking in Chain-of-Thought Reasoning. arXiv:2506.22777.
- Wang, H. et al. (2025). AdaCAD: Adaptively Decoding to Balance Conflicts between Contextual and Parametric Knowledge. NAACL 2025; arXiv:2409.07394.
- Wang, X. et al. (2023). Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR 2023; arXiv:2203.11171.
- Wei, J. et al. (2023a). Larger Language Models Do In-Context Learning Differently. arXiv:2303.03846.
- Wei, J. et al. (2023b). Simple Synthetic Data Reduces Sycophancy in Large Language Models. arXiv:2308.03958.
- Weston, J. & Sukhbaatar, S. (2023). System 2 Attention (is something you might need too). arXiv:2311.11829.
- Xie, J. et al. (2024). Adaptive Chameleon or Stubborn Sloth: Revealing the Behavior of LLMs in Knowledge Conflicts. ICLR 2024; arXiv:2305.13300.
- Xu, R. et al. (2024). Knowledge Conflicts for LLMs: A Survey. EMNLP 2024; arXiv:2403.08319.
- Zhao, Y. et al. (2025). Steering Knowledge Selection Behaviours in LLMs via SAE-Based Representation Engineering. NAACL 2025; arXiv:2410.15999.
- Zhao, Z. (Tony) et al. (2021). Calibrate Before Use: Improving Few-Shot Performance of Language Models. ICML 2021; arXiv:2102.09690.
- Zhou, H. et al. (2024). Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering. ICLR 2024; arXiv:2309.17249.
- Zhou, W., Zhang, S., Poon, H. & Chen, M. (2023). Context-faithful Prompting for Large Language Models. Findings EMNLP 2023; arXiv:2303.11315.
