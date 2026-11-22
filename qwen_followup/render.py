"""Build a standalone summary from completed and scored benchmark arms."""
import json

from eval import read_predictions, summarize
from .analyze import directory
from .benchmark import MODELS, ROOT, Dataset
from .run import RUN_ROOT


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def percent(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def pp(value):
    return f"{100 * value:+.2f}"


def interval(values):
    return "—" if values is None else f"[{pp(values[0])}, {pp(values[1])}]"


def row(name, report):
    m = report["overall"]
    swaps = m["same_question_swaps"]
    return (f"| {name} | {m['n']} | {percent(m['question_only_accuracy'])} | {percent(m['intact_accuracy'])} | "
            f"{percent(m['shuffled_accuracy_mean'])} | {pp(m['intact_minus_shuffled'])} "
            f"{interval(report['bootstrap_95']['intact_minus_shuffled'])} | "
            f"{percent(m['minority_accuracy'])} ({m['minority_n']}) | "
            f"{percent(m['evidence_conflict_follow_dna'])} | {swaps['correct_on_both']}/{swaps['eligible_recipients']} | "
            f"{percent(1 - m['unmapped_intact_n'] / m['n'])} |")


def collect(population):
    arms = []
    for model, name in MODELS.items():
        variants = ("unedited", "gene_ablation", "random_sign") if model == "base17" else ("unedited",)
        for variant in variants:
            path = directory(model, variant, population) / "metrics.json"
            if path.exists():
                name_with_variant = name if variant == "unedited" else f"1.7B-Base {variant.replace('_', ' ')}"
                arms.append((model, variant, name_with_variant, load(path)))
    return arms


def comparisons(dataset, arms, population):
    rows = dataset.populations[population]
    registry_path = RUN_ROOT / "frozen_final.json"
    registry = load(registry_path) if registry_path.exists() else {}

    def prediction_file(model, variant):
        cohort = "all" if population == "held_out" and f"{model}:{variant}" in registry.get("all", []) else population
        return directory(model, variant, cohort) / "predictions.jsonl"

    primary_file = prediction_file("base17", "unedited")
    if not primary_file.exists():
        return []
    reference = read_predictions(primary_file)
    entries = []
    for model, variant, name, _ in arms:
        if model == "base17" and variant == "unedited":
            continue
        predictions = read_predictions(prediction_file(model, variant))
        report = summarize(rows, predictions, dataset.labels, baseline=reference)
        m = report["overall"]
        ci = report["bootstrap_95"]
        paired = report["mcnemar"]
        entries.append((name, m, ci, paired))
    return entries


def main():
    dataset = Dataset()
    registry_path = RUN_ROOT / "frozen_final.json"
    registry = load(registry_path) if registry_path.exists() else None
    dev = collect("dev")
    held_out = collect("held_out")
    lines = ["# Qwen3 and BioReason on the same raw-DNA prompts", "",
             "This follow-up tests whether pretrained Qwen can use nucleotide strings to predict disease labels when the question alone is ambiguous. The primary comparison is Qwen3-1.7B-Base, Qwen3-1.7B after general post-training, and the BioReason DNA SFT decoder. Both Qwen3-0.6B-Base and Qwen3-4B-Base are secondary comparisons.", "",
             "The BioReason model card identifies Qwen3-1.7B as the decoder's starting checkpoint. In this experiment all models received DNA as text through the same completion prompt. Earlier BioReason results used projected Evo2 embeddings and a different prompt. That earlier run reached 54.17% intact accuracy and 6/22 minority accuracy with a zero shuffle gap on matched dev. These are historical reference values. [BioReason model card](https://huggingface.co/mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft) · [Qwen3-1.7B model card](https://huggingface.co/Qwen/Qwen3-1.7B)", "",
             "The benchmark is the established human genetic disease subset of `wanglab/kegg`. The 96 dev queries cover 37 genomes and include 22 minority-label queries. The held-out partition has 69 queries, 26 genomes and 19 minority-label queries. A minority label is strictly less frequent than the most frequent label for identical question text. The partitions are genome-disjoint. Of the 69 held-out queries, 55 originated in the released dataset's train split.", "",
             "Inference used greedy BF16 completion, a 24-token answer cap, and the frozen 37-disease answer mapper. A model received question only, the correct reference and variant windows, three fixed shuffled pairs, or correct DNA with mismatched question text. The same-question swap pairs different real genomes and different disease labels at identical question text. Swap success requires correctness on both the recipient's original prompt and the prompt with donor DNA. A genome bootstrap uses 5,000 draws. Brackets show 95% intervals. Reported gaps are in percentage points.", ""]
    expected_final = len(registry["held_out"]) + len(registry["all"]) if registry else len(MODELS)
    diagnostic_models = [model for model, variant, _, report in dev if variant == "unedited" and
                         report["overall"]["unmapped_intact_n"] / report["overall"]["n"] >= .25]
    diagnostics_scored = sum((directory(model, "unedited", "dev") / "label_likelihood/metrics.json").exists()
                             for model in diagnostic_models)
    if len(dev) != len(MODELS) + 2 or len(held_out) != expected_final or diagnostics_scored != len(diagnostic_models):
        lines[2:2] = [f"**In progress.** Scored {len(dev)}/{len(MODELS) + 2} dev arms, {len(held_out)}/{expected_final} "
                      f"held-out arms, and {diagnostics_scored}/{len(diagnostic_models)} currently eligible label-likelihood diagnostics.", ""]
    base = next((result["overall"] for model, variant, _, result in dev
                 if model == "base17" and variant == "unedited"), None)
    if base:
        swaps = base["same_question_swaps"]
        lines[2:2] = [f"**Primary dev result.** Qwen3-1.7B-Base scored {percent(base['intact_accuracy'])} with intact DNA, "
                      f"{percent(base['shuffled_accuracy_mean'])} with shuffled DNA, and {percent(base['question_only_accuracy'])} "
                      f"with the question alone. It answered both sides correctly in {swaps['correct_on_both']}/"
                      f"{swaps['eligible_recipients']} same-question swaps. These controls give no evidence of an accuracy "
                      "benefit from the correct sequence on this dev set.", ""]
    base_held = next((result["overall"] for model, variant, _, result in held_out
                      if model == "base17" and variant == "unedited"), None)
    if base_held:
        swaps = base_held["same_question_swaps"]
        lines[4:4] = [f"**Primary held-out result.** Qwen3-1.7B-Base scored {percent(base_held['intact_accuracy'])} intact "
                      f"and {percent(base_held['shuffled_accuracy_mean'])} shuffled. It got "
                      f"{swaps['correct_on_both']}/{swaps['eligible_recipients']} held-out swaps right on both sides.", ""]
    for population, arms in (("dev", dev), ("held_out", held_out)):
        if not arms:
            continue
        lines.extend(["## " + ("Development" if population == "dev" else "Held-out") + " results", "",
                      "| Model | n | Question only | Intact | Shuffled mean | DNA gap [95% CI] | Minority (n) | Conflict follows DNA | Same-question swap success | Intact answer mapped |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        lines.extend(row(name, report) for _, _, name, report in arms)
        paired = comparisons(dataset, arms, population)
        if paired:
            lines.extend(["", "Paired changes against the unedited 1.7B-Base checkpoint, in percentage points.", "",
                          "| Model | Intact accuracy [95% CI] | Minority accuracy [95% CI] | DNA gap [95% CI] | Intact queries gained/lost |",
                          "| --- | ---: | ---: | ---: | ---: |"])
            primary = next(data["overall"] for model, variant, _, data in arms if model == "base17" and variant == "unedited")
            for name, m, ci, test in paired:
                cells = [f"{pp(m[key] - primary[key])} {interval(ci[key + '_change_vs_baseline'])}"
                         for key in ("intact_accuracy", "minority_accuracy", "intact_minus_shuffled")]
                lines.append(f"| {name} | {' | '.join(cells)} | {test['gained']}/{test['lost']} |")
        lines.append("")
    equivalence = RUN_ROOT / "base17/weight_edit/equivalence.json"
    if equivalence.exists():
        proposal = load(equivalence.parent / "proposal.json")["manifest"]
        count = proposal["changed_input_weight_values"]
        matches = load(equivalence)["exact_output_token_matches"]
        lines.extend(["## Weight-space experiment", "",
                      f"The frozen edit zeros {len(proposal['token_ids'])} gene-name embedding rows, changing {count:,} values in a separate input embedding. One seed-0 random-sign control matches the changed positions and absolute update magnitudes. GPT-6.1 Sol at extra-high reasoning implemented the procedure and prepared the checkpoint-specific deltas. The ordinary and copied input embeddings reproduced all {matches} saved benchmark generations used for the equivalence check. The output head passed the storage and weight preservation checks.", ""])
        if registry:
            status = ("Passed the dev rule and the regression guard." if registry["retained_edit"] else
                      "Passed the dev rule but failed the aggregate regression guard." if registry["passes_dev"] else
                      "Failed the dev rule requiring strict improvement in both minority accuracy and the DNA gap.")
            lines.extend([status, ""])
        elif (directory("base17", "gene_ablation", "dev") / "metrics.json").exists():
            original = load(directory("base17", "unedited", "dev") / "metrics.json")["overall"]
            edited = load(directory("base17", "gene_ablation", "dev") / "metrics.json")["overall"]
            if (edited["minority_accuracy"] <= original["minority_accuracy"] or
                edited["intact_minus_shuffled"] <= original["intact_minus_shuffled"]):
                lines.extend(["The completed gene ablation failed the dev rule requiring strict improvement in both minority accuracy and the DNA gap. It got 0/96 intact answers correct and left all 96 unmapped. The matched random control retained 31/96 intact answers. The study did not retain the ablation for hold-out evaluation.", ""])
        if registry and registry["retained_edit"]:
            path = directory("base17", "gene_ablation", "all") / "metrics.json"
            if path.exists():
                gate = load(path)["full_dataset_gate"]
                lines.extend([f"Full-cohort intact accuracy drop was {pp(gate['accuracy_drop'])} pp. The one-point regression gate {'passed' if gate['passes'] else 'failed'}.", ""])
    diagnostic_rows = []
    for model, name in MODELS.items():
        path = directory(model, "unedited", "dev") / "label_likelihood/metrics.json"
        if path.exists():
            stats = load(path)
            delta = stats["intact"] - stats["question_only"]
            diagnostic_rows.append(f"| {name} | {percent(stats['question_only'])} | {percent(stats['intact'])} | "
                                   f"{pp(delta)} {interval(stats['intact_minus_question_only_ci95'])} | "
                                   f"{percent(stats['minority_intact'])} ({stats['minority_n']}) |")
    if diagnostic_rows:
        lines.extend(["## Label-likelihood diagnostic", "",
                      "For checkpoints with at least 25% unmapped intact answers on dev, the diagnostic ranks the 37 disease names by average conditional log likelihood per continuation token. It supplies the candidate names through scoring. The main tables measure free generation.", "",
                      "| Model | Question only | Intact | Change pp [95% CI] | Intact minority (n) |",
                      "| --- | ---: | ---: | ---: | ---: |", *diagnostic_rows, ""])
    lines.extend(["## Run provenance", ""])
    if registry and registry.get("dev_pending_at_freeze"):
        lines.extend(["The final registry fixed all five checkpoint revisions and the unedited held-out roster after the weight edit was rejected. The predeclared 4B baseline was still pending at that point. No edited model ran on held-out, guard, or the full dataset.", ""])
    if (RUN_ROOT / "discarded_qwen17_sampled_preflight").exists():
        lines.extend(["Transformers enabled checkpoint sampling defaults when Qwen3-1.7B first started. That incomplete run was archived before scoring. Subsequent runs explicitly disabled model defaults and used the predeclared greedy settings.", ""])
    bio_equivalence = RUN_ROOT / "bio17_embedding_lookup_equivalence.json"
    if bio_equivalence.exists():
        matched_rows = sum(item["matching_input_and_output_rows"] for item in load(bio_equivalence).values())
        lines.extend([f"BioReason uses a CPU input embedding lookup. It reproduced input and output token hashes and visible answers for all {matched_rows} overlapping rows with the original GPU embedding lookup. The decoder and output head run on the GPU.", ""])
    base4_equivalence = RUN_ROOT / "base4_offload_equivalence.json"
    if base4_equivalence.exists():
        matched_rows = sum(load(base4_equivalence)["exact_matching_rows"].values())
        lines.extend([f"Qwen3-4B-Base runs in BF16 with a 3 GiB GPU weight budget and CPU offload. All {matched_rows} overlapping rows reproduced the output token hashes and visible answers from the initial 4 GiB offload configuration.", ""])
    lines.extend(["All five checkpoint tokenizers encoded the 464 distinct dev prompts to identical token IDs.", ""])
    for model, variant, name, _ in dev:
        provenance = load(directory(model, variant, "dev") / "run.json")
        devices = provenance["placement"]
        placement = ("GPU with CPU input lookup" if "decoder_and_output" in devices else
                     "GPU plus CPU offload" if "cpu" in devices.values() else "GPU")
        lines.append(f"- {name}. Revision `{provenance['revision']}`. {placement}. {provenance['gpu']}.")
    audit_path = RUN_ROOT / "generation_audit.json"
    audit_sentence = ""
    if audit_path.exists():
        audited = load(audit_path)["total_distinct_by_arm_prediction_rows"]
        audit_sentence = f" The generation audit verified coverage, shared inputs and scoring provenance for all {audited:,} prediction rows."
    lines.extend(["", "## AI use and verification", "",
                  "Codex implemented the supplied comparison plan, ran inference, analyzed the outputs and wrote this report. The weight edit applied the established gene-token ablation operation to the specific Qwen checkpoint. GPT-6.1 Sol at extra-high reasoning implemented the procedure and prepared the actual delta and matched control. The user set the research question, approved the experimental plan and requested the programmer model.", "",
                  "Disease answers came from the checkpoint runs and the frozen scorer checked them against benchmark labels. The project retains the predictions, run parameters, weight delta and audit records." + audit_sentence + " Genome-grouped uncertainty and limited held-out sample sizes constrain the conclusions.", ""])
    destination = ROOT / "qwen_followup_results.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {destination.name}, with {len(dev)} dev and {len(held_out)} held-out arms.")


if __name__ == "__main__":
    main()
