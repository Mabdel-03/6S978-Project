"""Versioned prompts. The coding arm's system prompt is the RLM prompt with ONLY the sub-call
sections removed, so the controlled comparison differs in recursion alone.

Prompts are frozen after the dev-set prompt-development phase; bump PROMPT_VERSION on any change
(it is logged with every trial).
"""
from __future__ import annotations

from typing import Dict, Optional

PROMPT_VERSION = "v3"   # v2: fenced ```repl examples (v1 showed code unfenced; 1.7B models copied it verbatim)
                        # v3: closed label list in every non-canonical KEGG prompt (dev: only 20-25% of Qwen's
                        #     free-text answers mapped to a label). BioReason's canonical prompt is unchanged.

# Prompt versions are scoped per task family (README: each family has its own frozen prompts). KEGG and the
# generic harness tasks stay at PROMPT_VERSION; tests/test_prompts.py pins their text by hash.
TASK_PROMPT_VERSIONS = {"kegg": PROMPT_VERSION, "generic": PROMPT_VERSION, "vep": "vep-v1", "vep_panel": "vep-panel-v1"}


def prompt_version_for(task: str) -> str:
    if task not in TASK_PROMPT_VERSIONS:
        raise ValueError(f"unknown task_kind {task!r}; known: {sorted(TASK_PROMPT_VERSIONS)}")
    return TASK_PROMPT_VERSIONS[task]

# The closed answer set of the KEGG task (bio-mirage metrics/dna.py vocabulary; identical for every task, so
# it reveals nothing about any one gold label). tests/test_prompts.py checks it against the dataset.
KEGG_LABELS = (
    "acute myeloid leukemia", "adenine phosphoribosyltransferase deficiency", "alzheimer's disease",
    "amyotrophic lateral sclerosis", "basal cell carcinoma", "chronic myeloid leukemia",
    "clear cell renal cell carcinoma", "colorectal cancer", "creutzfeldt-jakob disease", "cushing syndrome",
    "gastric cancer", "gaucher disease", "glioblastoma multiforme", "hepatocellular carcinoma",
    "huntington's disease", "lesch-nyhan syndrome", "melanoma", "methylmalonic aciduria and homocystinuria",
    "multiple endocrine neoplasia type 1", "n-acetylglutamate synthase deficiency", "non-small cell lung cancer",
    "pancreatic ductal adenocarcinoma", "papillary renal cell carcinoma", "papillary thyroid carcinoma",
    "parkinson's disease", "pituitary adenoma", "primary aldosteronism", "prion disease", "prostate cancer",
    "renal cell carcinoma", "robinow syndrome", "sphingolipidoses", "spinocerebellar ataxia", "thyroid cancer",
    "thyroid dyshormonogenesis", "urothelial carcinoma", "von hippel-lindau syndrome",
)
LABEL_LIST = "; ".join(KEGG_LABELS)

ANSWER_RULE = (
    'answer["content"] must be exactly ONE disease name from this list, copied verbatim, with no explanation: '
    + LABEL_LIST + "."
)

GENERIC_ANSWER_RULE = 'answer["content"] must be exactly the final answer the task asks for, in the requested format, with no explanation.'

# Variant-effect prediction (task_kind "vep", prompt version vep-v1): closed binary answer, scored strictly
# (runtime/scoring.score_binary: the final answer must be exactly one of these words).
VEP_LABELS = ("benign", "pathogenic")
VEP_ANSWER_RULE = 'answer["content"] must be exactly one word, either benign or pathogenic, with no explanation.'

# Variant panels (task_kind "vep_panel", prompt version vep-panel-v1; VEP Stage 6): K variants with ids v01..vK
# from one region; the answer is the set judged pathogenic (runtime/scoring.score_panel: strict id list or "none").
VEP_PANEL_ANSWER_RULE = ('answer["content"] must be the ids of the variants you judge pathogenic, separated by commas '
                         '(for example "v03,v11"), or exactly none if you judge none of them pathogenic, with no explanation.')

# NOTE: these strings go through str.format(custom_tools_section=...) inside rlms -> braces doubled.
_TASK_KEGG = "The question describes a gene, its pathway context and (usually) a human DNA variant, and asks which disease the variant contributes to."
_TASK_GENERIC = "The task statement says exactly what to compute and in which format to answer."
_TASK_VEP = "The question describes a human DNA variant and its genomic context, and asks whether the variant is benign or pathogenic."
_TASK_VEP_PANEL = "The question gives a panel of human DNA variants from one genomic region, each with an id, and asks which of them are pathogenic."

# task -> (task line, answer rule, strategy phrase). KEGG/generic entries reproduce the v3 text exactly.
_TASKS = {
    "kegg": (_TASK_KEGG, ANSWER_RULE, "reason about the gene, pathway and variant,"),
    "generic": (_TASK_GENERIC, GENERIC_ANSWER_RULE, "compute what is asked,"),
    "vep": (_TASK_VEP, VEP_ANSWER_RULE, "examine the variant and its sequence context,"),
    "vep_panel": (_TASK_VEP_PANEL, VEP_PANEL_ANSWER_RULE, "examine every variant in the panel,"),
}


def _task(task: str):
    if task not in _TASKS:
        raise ValueError(f"unknown task_kind {task!r}; known: {sorted(_TASKS)}")
    return _TASKS[task]
_HEAD = """You are answering a question by working in a persistent Python REPL. {task_line} You will be queried turn by turn until you submit an answer.

Write Python code inside a fenced block that starts with ```repl and ends with ```. Code outside such a block is NOT executed. The REPL persists across turns. Only print(...) output is shown back to you (long outputs are truncated), so wrap inspections in print(...). For example:
```repl
print(context.keys())
```

Available in the REPL:
- `context`: a dict with the inputs for this question. Start by printing its keys and sizes.
"""

_SUBCALLS = """- `llm_query(prompt: str) -> str`: one call to a helper language model (the same model as you, without a REPL). It sees ONLY the prompt you pass, so include everything it needs.
- `llm_query_batched(prompts: list[str]) -> list[str]`: several helper calls run concurrently.
  For example:
```repl
reply = llm_query("Here is some evidence: ... Question: ...")
print(reply)
```
"""

_TAIL = """- `SHOW_VARS()`: list the variables you have created.
- `answer`: a dict initialized to {{"content": "", "ready": False}}. To submit, run this in a ```repl block:
```repl
answer["content"] = "<final answer>"
answer["ready"] = True
```
{custom_tools_section}

__ANSWER_RULE__

Inspect the inputs first, use the REPL to examine the evidence, __STRATEGY__ then submit. You have a limited number of turns; submit your best answer before running out.
"""

_NATIVE_ROOT = """
DNA handles: `context["dna_handles"]` maps "reference"/"variant" to handle strings such as "<DNA:0f3a...>". A handle stands for a DNA sequence that you read natively: the sequences behind the handles were shown to you in the first message. Printing a handle only shows the handle text.
"""

_NATIVE_SUBCALL = """When you put a handle verbatim inside an `llm_query` prompt, the helper model receives that DNA sequence natively (exactly as you did), so you can ask it questions about the sequences.
"""

# Variant for a root that does NOT read DNA (a text-only root, e.g. Qwen3-1.7B, over a native-DNA child:
# experiments/harness_opt/bio-child). Only used when the root is not shown the DNA.
_NATIVE_ROOT_TEXT = """
DNA handles: `context["dna_handles"]` maps "reference"/"variant" to handle strings such as "<DNA:0f3a...>". You cannot read the DNA behind a handle yourself: printing a handle only shows the handle text.
"""

_NATIVE_SUBCALL_TEXT = """The helper model reads DNA natively: when you put a handle verbatim inside an `llm_query` prompt, the helper receives that DNA sequence, so you can ask it questions about the sequences.
"""

_BIOREASON_TOOL = """- `bioreason_answer() -> str`: asks the model, in its trained question format (reference DNA, variant DNA, question), for its answer; returns that answer text. It takes no arguments.
"""

# VEP Stage 5 foundation-model tool (arms coding_repl_fm / rlm_fm; part of vep-v1). Listed by rlms under
# "Custom tools" exactly like the seqtools descriptions; the system prompt itself is unchanged, so the *_fm arms
# differ from their parents only by this tool. Served by serving/evo2_score.py through the gateway.
EVO2_TOOL_DESCRIPTION = (
    "evo2_score() -> dict: scores this task's variant with the Evo2 DNA language model (zero-shot: no labels "
    "were used). Takes no arguments; it always scores the reference/variant pair of this task. Keys: "
    "'llr_local' = log P(variant) - log P(reference) in nats over the changed bases plus the next 100 bases; "
    "'llr_window' = the same over the whole sequence window; '*_percentile' = percentage of a reference set of "
    "other human variants of the same kind with a lower score. Negative scores mean Evo2 finds the variant "
    "sequence less likely than the reference; the Evo2 authors report that more negative scores tend to "
    "indicate damaging (pathogenic, loss-of-function) variants. Identical sequences score 0."
)


EVO2_PANEL_TOOL_DESCRIPTION = (
    "evo2_score(variant_id: str) -> dict: scores one variant of this panel (e.g. evo2_score(\"v03\")) with the Evo2 "
    "DNA language model (zero-shot: no labels were used). Keys: 'llr_local' = log P(variant) - log P(reference) in "
    "nats over the changed bases plus the next 100 bases; 'llr_window' = the same over the whole sequence window; "
    "'*_percentile' = percentage of a reference set of other human variants of the same kind with a lower score. "
    "Negative scores mean Evo2 finds the variant sequence less likely than the reference; the Evo2 authors report "
    "that more negative scores tend to indicate damaging (pathogenic, loss-of-function) variants. Identical "
    "sequences score 0."
)

# Panels: the root never reads DNA (K variants x 2 windows would not fit one call). With a native-DNA helper
# (rlm_vep_child), these replace _NATIVE_ROOT_TEXT / _NATIVE_SUBCALL_TEXT. The helper was trained on ONE variant in
# the canonical format [ref][var] question, so the usage line shows that format.
_PANEL_NATIVE_ROOT_TEXT = """
DNA handles: each entry of `context["variants"]` has `dna_handles`, mapping "reference"/"variant" to handle strings such as "<DNA:0f3a...>". You cannot read the DNA behind a handle yourself: printing a handle only shows the handle text.
"""

_PANEL_NATIVE_SUBCALL_TEXT = """The helper model reads DNA natively and was trained on one variant at a time. To ask it about one variant `v` (an entry of `context["variants"]`), pass that variant's two handles followed by its question, exactly: `llm_query(v["dna_handles"]["reference"] + v["dna_handles"]["variant"] + v["question"])`. It replies with reasoning and a final line 'Answer: benign' or 'Answer: pathogenic'. One prompt may carry at most 4 handles.
"""

# Single-variant VEP, text-only root over the native VEP helper (rlm_vep_child on native_raw tasks; recursion
# study, 2026-11-24). Replaces _NATIVE_SUBCALL_TEXT for task "vep" only, so the helper is shown its trained format
# exactly as in panels. No earlier VEP run used this combination (Stage 5 ran raw tasks only); every other vep /
# vep_panel rendering is pinned by hash in tests/test_prompts.py.
_VEP_NATIVE_SUBCALL_TEXT = """The helper model reads DNA natively and was trained on one variant at a time. To ask it about this variant, pass the two handles followed by the question, exactly: `llm_query(context["dna_handles"]["reference"] + context["dna_handles"]["variant"] + context["question"])`. It replies with reasoning and a final line 'Answer: benign' or 'Answer: pathogenic'. One prompt may carry at most 4 handles.
"""

# Optional, named system-prompt additions for harness arms (RlmOptions.prompt_addendum; logged in run_meta as
# prompt_addendum). An arm with an addendum is a different arm, never a silent edit of an existing one.
PROMPT_ADDENDA = {
    # Recursion study: the native helper's replies are sampled (vote@10 of the same model beats its single call).
    "child_vote": ("\nThe helper's replies are sampled, so asking it the same question again can give a different "
                   "answer. Asking it several times about the same variant and taking the majority answer is more "
                   "reliable than a single reply. Your helper-call budget for this task allows several calls per "
                   "variant.\n"),
}


def prompt_addendum(key: Optional[str]) -> str:
    if not key:
        return ""
    if key not in PROMPT_ADDENDA:
        raise ValueError(f"unknown prompt addendum {key!r}; known: {sorted(PROMPT_ADDENDA)}")
    return PROMPT_ADDENDA[key]


def _esc(x: str) -> str:
    return x.replace("{", "{{").replace("}", "}}")


def system_prompt(*, subcalls: bool, native: bool, bioreason_tool: bool = False, task: str = "kegg",
                  root_reads_dna: bool = True) -> str:
    if task == "vep_panel":
        return panel_system_prompt(subcalls=subcalls, native=native)
    """task='kegg' for the disease questions, 'generic' for pilot / SFT harness tasks, 'vep' for variant-effect
    prediction; any other value raises. root_reads_dna=False (root not shown the DNA, e.g. a text-only root
    over a native-DNA child) swaps the two native-handle paragraphs for the text-root variant; the default
    leaves every v3 prompt unchanged."""
    task_line, rule, strategy = _task(task)
    s = _HEAD.replace("{task_line}", task_line)
    if subcalls:
        s += _SUBCALLS
    if bioreason_tool:
        s += _BIOREASON_TOOL
    s += _TAIL.replace("__ANSWER_RULE__", _esc(rule)).replace("__STRATEGY__", strategy)
    if native:
        s += _NATIVE_ROOT if root_reads_dna else _NATIVE_ROOT_TEXT
        if subcalls:
            if root_reads_dna:
                s += _NATIVE_SUBCALL
            else:
                s += _VEP_NATIVE_SUBCALL_TEXT if task == "vep" else _NATIVE_SUBCALL_TEXT
    return s


def panel_system_prompt(*, subcalls: bool, native: bool) -> str:
    """vep-panel-v1: the shared REPL prompt with the panel task line / answer rule; native=True (handles in the
    panel, native-DNA helper) adds the panel handle paragraphs. The root never reads DNA in a panel."""
    task_line, rule, strategy = _task("vep_panel")
    s = _HEAD.replace("{task_line}", task_line)
    if subcalls:
        s += _SUBCALLS
    s += _TAIL.replace("__ANSWER_RULE__", _esc(rule)).replace("__STRATEGY__", strategy)
    if native:
        s += _PANEL_NATIVE_ROOT_TEXT + (_PANEL_NATIVE_SUBCALL_TEXT if subcalls else "")
    return s


def root_prompt(question: str, handles: Optional[Dict[str, str]], root_sees_dna: bool) -> str:
    """Shown to the root model as 'Answer the following: ...' (rlms first user message). The
    gateway resolves handles ONLY in that first root user message (and in child prompts)."""
    if handles and root_sees_dna:
        return (f"Reference DNA: {handles['reference']}\nVariant DNA: {handles['variant']}\n\n"
                f"{question.strip()}")
    return question.strip()


# ------------------------------------------------------------------ direct (single-call) prompts

DIRECT_FORMAT = "Think it through, then end your response with a final line of the form 'Answer: <disease name>'."
LABEL_MENU = "Choose your answer from these disease names (copy one verbatim): " + LABEL_LIST + "."
VEP_DIRECT_FORMAT = "Think it through, then end your response with a final line that is exactly 'Answer: benign' or 'Answer: pathogenic'."
_DIRECT_TAIL = {"kegg": f"{LABEL_MENU}\n\n{DIRECT_FORMAT}", "vep": VEP_DIRECT_FORMAT}
_HARNESS_ENDING = {"kegg": "'Answer: <disease name>'", "vep": "'Answer: benign' or 'Answer: pathogenic'"}


def _direct_task(task: str, table: dict) -> str:
    if task not in table:
        raise ValueError(f"no direct prompt for task_kind {task!r}; known: {sorted(table)}")
    return table[task]


def direct_raw_prompt(question: str, ref: Optional[str], var: Optional[str], task: str = "kegg") -> str:
    """Exp A direct arm (raw strings inline). Same text for Qwen and BioReason."""
    tail = _direct_task(task, _DIRECT_TAIL)
    if ref is None:
        return f"{question.strip()}\n\n{tail}"
    return (f"Reference DNA sequence:\n{ref}\n\nVariant DNA sequence:\n{var}\n\n"
            f"{question.strip()}\n\n{tail}")


def canonical_native_prompt(question: str, handles: Optional[Dict[str, str]]) -> str:
    """Exactly BioReason's training format: [dna ref][dna var][question], no system prompt, no
    instruction. Adjacent handles render as <|dna_start|>..<|dna_end|><|dna_start|>..<|dna_end|>."""
    if not handles:
        return question.strip()
    return f"{handles['reference']}{handles['variant']}{question.strip()}"


def direct_harness_messages(question: str, handles: Optional[Dict[str, str]], native: bool,
                            task: str = "kegg") -> list:
    """Exp B control: ONE call carrying the harness system prompt + handles (no REPL loop)."""
    ending = _direct_task(task, _HARNESS_ENDING)
    sys_p = system_prompt(subcalls=False, native=native, task=task).format(custom_tools_section="")
    user = (f"Answer the following: {root_prompt(question, handles, True)}\n\n"
            f"There is no REPL for this question: reply directly, ending with {ending}.")
    return [{"role": "system", "content": sys_p}, {"role": "user", "content": user}]
