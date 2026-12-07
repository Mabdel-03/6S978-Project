#!/usr/bin/env python3
"""Create one analytical LoRA edit and two frozen, unscored controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import torch
import safetensors
from safetensors import safe_open
from safetensors.torch import load_file, save_file


EXPECTED_SHA256 = (
    "d724abb343a644ea3eb824bddcc17e22f12c5980adb26e85e2821ab9c408edb4"
)
BLOCK = 24
MAX_RANK = 4
STRENGTH = 0.5
UNIFORM_SCALE = 0.5
SEED = 0
LORA_SCALE = 128.0 / 64.0
MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "up_proj", "gate_proj", "down_proj",
)
SELECTED_MODULES = ("o_proj", "down_proj")
FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
KEY_PATTERN = re.compile(
    r"^(?P<stem>.+\.layers\.(?P<layer>\d+)\."
    r"(?P<section>self_attn|mlp)\."
    r"(?P<module>q_proj|k_proj|v_proj|o_proj|up_proj|gate_proj|down_proj))"
    r"\.lora_(?P<kind>A|B)(?P<slot>\.[^.]+)?\.weight$"
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def bytes_view(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def identical(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and torch.equal(bytes_view(left), bytes_view(right))
    )


def changed_elements(left: torch.Tensor, right: torch.Tensor) -> int:
    require(left.dtype == right.dtype and left.shape == right.shape,
            "Cannot compare tensors with different layouts.")
    if identical(left, right):
        return 0
    differences = bytes_view(left).ne(bytes_view(right))
    return int(
        differences.reshape(left.numel(), left.element_size())
        .any(dim=1).sum().item()
    )


def check_finite(tensor: torch.Tensor, name: str) -> None:
    require(not tensor.is_complex(), f"Unsupported complex tensor: {name}")
    if tensor.is_floating_point():
        require(bool(torch.isfinite(tensor).all().item()),
                f"Nonfinite tensor: {name}")


def stable_norm(tensor: torch.Tensor) -> float:
    """Scaled FP64 Frobenius norm, avoiding squaring large/small raw values."""
    require(tensor.dtype == torch.float64, "Norm input must be FP64.")
    if tensor.numel() == 0:
        return 0.0
    maximum = float(tensor.abs().max().item())
    require(math.isfinite(maximum), "Nonfinite norm input.")
    if maximum == 0.0:
        return 0.0
    result = maximum * float(torch.linalg.vector_norm(tensor / maximum).item())
    require(math.isfinite(result), "Nonfinite norm result.")
    return result


def thin_qr(matrix: torch.Tensor):
    q, r = torch.linalg.qr(matrix, mode="reduced")
    signs = torch.where(
        torch.diagonal(r) < 0,
        -torch.ones(r.shape[0], dtype=torch.float64),
        torch.ones(r.shape[0], dtype=torch.float64),
    )
    return q * signs.unsqueeze(0), r * signs.unsqueeze(1)


def canonical_columns(matrix: torch.Tensor) -> torch.Tensor:
    """Resolve column signs using the first largest-magnitude coordinate."""
    indices = matrix.abs().argmax(dim=0)
    pivots = matrix[indices, torch.arange(matrix.shape[1])]
    signs = torch.where(pivots < 0, -torch.ones_like(pivots),
                        torch.ones_like(pivots))
    return matrix * signs.unsqueeze(0)


def validate_config(config: dict) -> None:
    require(config.get("peft_type") == "LORA", "Expected PEFT LORA.")
    require(config.get("r") == 64, "Expected LoRA r=64.")
    require(config.get("lora_alpha") == 128, "Expected LoRA alpha=128.")
    for flag in ("use_dora", "use_rslora", "fan_in_fan_out",
                 "lora_bias", "use_qalora"):
        require(config.get(flag, False) in (False, None),
                f"Unsupported config flag: {flag}")
    require(config.get("bias", "none") == "none", "Expected bias='none'.")
    require(not config.get("modules_to_save"),
            "Unexpected modules_to_save in this LoRA-only source.")
    require(not config.get("layer_replication"),
            "Layer replication is unsupported.")
    targets = config.get("target_modules")
    require(isinstance(targets, list) and set(targets) == set(MODULES),
            "target_modules must contain exactly the seven specified modules.")
    for field, expected in (("rank_pattern", 64), ("alpha_pattern", 128)):
        pattern = config.get(field) or {}
        require(isinstance(pattern, dict), f"Invalid {field}.")
        require(all(value == expected for value in pattern.values()),
                f"{field} changes the specified rank or alpha.")
    layers = config.get("layers_to_transform")
    require(
        layers is None
        or (isinstance(layers, list)
            and len(layers) == 28
            and set(layers) == set(range(28))),
        "Unexpected layers_to_transform restriction.",
    )


def inventory(tensors: dict):
    pairs = {}
    kinds = {}
    for name, tensor in tensors.items():
        check_finite(tensor, name)
        match = KEY_PATTERN.fullmatch(name)
        if match is None:
            require(".lora_" not in name,
                    f"Unsupported or unexpected LoRA tensor: {name}")
            kinds[name] = "other"
            continue
        layer = int(match["layer"])
        module = match["module"]
        kind = match["kind"]
        expected_section = "self_attn" if module in MODULES[:4] else "mlp"
        require(match["section"] == expected_section,
                f"Unexpected module section: {name}")
        require(0 <= layer < 28, f"Unexpected decoder layer: {name}")
        require(tensor.dtype in FLOAT_DTYPES and tensor.ndim == 2,
                f"Expected a floating matrix: {name}")
        entry = pairs.setdefault((layer, module), {})
        require(kind not in entry, f"Duplicate adapter slot: {name}")
        entry[kind] = name
        entry[f"{kind}_identity"] = (match["stem"], match["slot"] or "")
        kinds[name] = kind

    expected = {(layer, module) for layer in range(28) for module in MODULES}
    require(set(pairs) == expected, "Missing or unexpected LoRA modules.")
    for (layer, module), entry in pairs.items():
        require("A" in entry and "B" in entry,
                f"Incomplete LoRA pair: layer {layer}, {module}")
        require(entry["A_identity"] == entry["B_identity"],
                "A and B refer to different adapter slots.")
        a, b = tensors[entry["A"]], tensors[entry["B"]]
        require(a.shape[0] == 64 and b.shape[1] == 64,
                f"Incorrect rank: layer {layer}, {module}")
        require(a.dtype == b.dtype, "A/B dtype mismatch.")
        if module in ("q_proj", "k_proj", "v_proj", "up_proj", "gate_proj"):
            require(a.shape[1] == 2048, f"Incorrect input width: {entry['A']}")
        else:
            require(b.shape[0] == 2048, f"Incorrect output width: {entry['B']}")

    def shape(layer, module, kind):
        return tensors[pairs[(layer, module)][kind]].shape

    for layer in range(28):
        require(shape(layer, "q_proj", "B")[0]
                == shape(layer, "o_proj", "A")[1],
                f"Q/O shape mismatch in layer {layer}.")
        require(shape(layer, "k_proj", "B")[0]
                == shape(layer, "v_proj", "B")[0],
                f"K/V shape mismatch in layer {layer}.")
        require(shape(layer, "up_proj", "B")[0]
                == shape(layer, "gate_proj", "B")[0]
                == shape(layer, "down_proj", "A")[1],
                f"MLP shape mismatch in layer {layer}.")
    return pairs, kinds


def effective_norm(delta_b: torch.Tensor, ra: torch.Tensor) -> float:
    # A.T = QA RA, so ||delta_B A||_F = ||delta_B RA.T||_F.
    # The largest temporary has output_width * 64 entries.
    return stable_norm(delta_b @ ra.T)


def stored_metrics(old, new, ideal_delta, ra, declared_rank, input_width):
    actual_delta = new.to(torch.float64) - old.to(torch.float64)
    compact = actual_delta @ ra.T
    _, reduced = thin_qr(compact)
    singulars = torch.linalg.svdvals(reduced)
    raw_norm = stable_norm(compact)
    ideal_norm = effective_norm(ideal_delta, ra)
    error_norm = effective_norm(actual_delta - ideal_delta, ra)

    largest = float(singulars[0].item()) if singulars.numel() else 0.0
    roundoff_floor = (
        64.0 * torch.finfo(torch.float64).eps
        * max(old.shape[0], input_width, old.shape[1])
        * max(largest, ideal_norm)
    )
    # Weyl's inequality bounds every spurious singular value by the
    # effective quantization error's Frobenius norm. Report this explicitly.
    precision_tolerance = max(2.0 * error_norm, roundoff_floor)
    numerical_rank = int((singulars > roundoff_floor).sum().item())
    precision_rank = int((singulars > precision_tolerance).sum().item())
    tail_norm = stable_norm(singulars[declared_rank:])
    dtype_eps = float(torch.finfo(old.dtype).eps)
    error_budget = max(1e-8, 8.0 * dtype_eps)

    require(raw_norm > 0 and ideal_norm > 0, "The selected edit vanished.")
    require(error_norm <= error_budget * ideal_norm + roundoff_floor,
            "Stored precision distorts the edit beyond its declared budget.")
    require(precision_rank == declared_rank,
            "Stored perturbation does not have the requested resolvable rank.")
    require(tail_norm <= error_norm + 4.0 * roundoff_floor,
            "Stored perturbation has unexplained rank beyond rounding error.")

    return {
        "declared_analytical_rank": declared_rank,
        "stored_fp64_numerical_rank": numerical_rank,
        "stored_precision_resolvable_rank": precision_rank,
        "rank_tolerance_unscaled": precision_tolerance,
        "fp64_roundoff_floor_unscaled": roundoff_floor,
        "actual_delta_B_A_frobenius": raw_norm,
        "actual_effective_delta_frobenius": LORA_SCALE * raw_norm,
        "ideal_effective_delta_frobenius": LORA_SCALE * ideal_norm,
        "effective_quantization_error_frobenius": LORA_SCALE * error_norm,
        "quantization_error_relative": error_norm / ideal_norm,
        "allowed_quantization_error_relative": error_budget,
        "effective_spectral_tail_after_declared_rank":
            LORA_SCALE * tail_norm,
        "actual_effective_singular_values":
            [LORA_SCALE * float(value) for value in singulars.tolist()],
        "rank_check_passed": True,
    }


def match_random_norm(old, base_delta, ra, desired_norm):
    """Correct only scalar storage error; no labels or model scoring."""
    old64 = old.to(torch.float64)
    base_norm = effective_norm(base_delta, ra)
    require(base_norm > 0, "Degenerate random perturbation.")
    coefficient = desired_norm / base_norm
    best = None
    dtype_eps = float(torch.finfo(old.dtype).eps)
    early_tolerance = max(1e-11, 0.05 * dtype_eps)
    iterations = 0

    for iteration in range(16):
        iterations = iteration + 1
        candidate = (old64 + coefficient * base_delta).to(old.dtype)
        check_finite(candidate, "random candidate")
        actual_norm = effective_norm(candidate.to(torch.float64) - old64, ra)
        require(actual_norm > 0, "Random perturbation rounded entirely to zero.")
        relative_error = abs(actual_norm - desired_norm) / desired_norm
        if best is None or relative_error < best[0]:
            best = (relative_error, candidate, coefficient)
        if relative_error <= early_tolerance:
            break
        coefficient *= desired_norm / actual_norm
        require(math.isfinite(coefficient) and coefficient > 0,
                "Invalid random storage correction.")

    tolerance = max(1e-7, 2.0 * dtype_eps)
    require(best is not None and best[0] <= tolerance,
            "Could not match the stored target norm within precision tolerance.")
    return best[1], best[2], {
        "iterations": iterations,
        "relative_norm_error": best[0],
        "allowed_relative_norm_error": tolerance,
        "scalar_storage_correction": best[2],
    }


def construct_selected(source, pairs, ra_for, generator):
    target_replacements = {}
    random_replacements = {}
    contexts = {}
    descriptions = []

    for module in SELECTED_MODULES:
        entry = pairs[(BLOCK, module)]
        a_name, b_name = entry["A"], entry["B"]
        a, old = source[a_name], source[b_name]
        b64 = old.to(torch.float64)
        ra = ra_for(b_name)

        qb, rb = thin_qr(b64)
        core = rb @ ra.T
        u_core, singulars, _ = torch.linalg.svd(core, full_matrices=False)
        require(bool(torch.isfinite(singulars).all().item()), "Nonfinite SVD.")
        largest = float(singulars[0].item())
        rank_floor = (
            64.0 * torch.finfo(torch.float64).eps
            * max(a.shape[1], old.shape[0], 64) * largest
        )
        available_rank = int((singulars > rank_floor).sum().item())
        rank = min(MAX_RANK, available_rank)
        require(rank > 0, f"Zero effective update in selected tensor: {b_name}")

        # These are leading LEFT singular directions of B A, obtained
        # without forming the output_width by input_width matrix B A.
        directions = canonical_columns(qb @ u_core[:, :rank])
        coefficients = directions.T @ b64
        ideal_target = -STRENGTH * (directions @ coefficients)
        target = (b64 + ideal_target).to(old.dtype)
        check_finite(target, b_name)
        target_norm = effective_norm(target.to(torch.float64) - b64, ra)
        require(target_norm > 0, f"No stored target change: {b_name}")

        gaussian = torch.randn(
            (old.shape[0], rank), dtype=torch.float64,
            device="cpu", generator=generator,
        )
        random_directions, _ = thin_qr(gaussian)
        # Preserve target input-side coefficients, randomize output directions.
        base_random_delta = -STRENGTH * (random_directions @ coefficients)
        ideal_target_norm = effective_norm(ideal_target, ra)
        ideal_random_norm = effective_norm(base_random_delta, ra)
        require(
            abs(ideal_random_norm - ideal_target_norm)
            <= 1e-10 * ideal_target_norm,
            "Random orthonormal rotation failed the analytical norm check.",
        )

        random_tensor, correction, matching = match_random_norm(
            old, base_random_delta, ra, target_norm
        )
        ideal_random = correction * base_random_delta

        # Validate before creating any output directory.
        stored_metrics(old, target, ideal_target, ra, rank, a.shape[1])
        stored_metrics(old, random_tensor, ideal_random, ra, rank, a.shape[1])

        target_replacements[b_name] = target.contiguous()
        random_replacements[b_name] = random_tensor.contiguous()
        contexts[b_name] = {
            "ra": ra,
            "rank": rank,
            "input_width": a.shape[1],
            "target_ideal": ideal_target,
            "random_ideal": ideal_random,
            "matching": matching,
        }
        descriptions.append({
            "module": module,
            "A_tensor": a_name,
            "B_tensor": b_name,
            "B_shape": list(old.shape),
            "A_shape": list(a.shape),
            "stored_dtype": str(old.dtype),
            "rank": rank,
            "effective_source_rank_fp64": available_rank,
            "source_rank_floor_unscaled": rank_floor,
            "leading_effective_source_singular_values": [
                LORA_SCALE * float(value)
                for value in singulars[:rank].tolist()
            ],
            "fraction_of_source_effective_energy_selected": (
                stable_norm(singulars[:rank]) / stable_norm(singulars)
            ) ** 2,
            "random_storage_matching": matching,
        })
    return target_replacements, random_replacements, contexts, descriptions


def verify_arm(path, expected, source, kinds, contexts, ra_for, arm):
    stored = load_file(str(path), device="cpu")
    require(set(stored) == set(source), f"{arm}: tensor inventory changed.")
    changed_names = []
    changed_by_kind = {"A": 0, "B": 0, "other": 0}
    element_count = 0
    residuals = {}
    selected_checks = {}
    global_effective_norm = 0.0

    for name in sorted(source):
        value, original = stored[name], source[name]
        check_finite(value, f"{arm}:{name}")
        require(identical(value, expected[name]),
                f"{arm}: serialized tensor differs from intended bytes: {name}")
        count = changed_elements(original, value)
        if count:
            changed_names.append(name)
            changed_by_kind[kinds[name]] += 1
            element_count += count
            require(kinds[name] == "B", f"{arm}: changed a non-B tensor.")
            delta = value.to(torch.float64) - original.to(torch.float64)
            norm = LORA_SCALE * effective_norm(delta, ra_for(name))
            global_effective_norm = math.hypot(global_effective_norm, norm)
            residuals[name] = {
                "changed_elements": count,
                "actual_effective_delta_frobenius": norm,
            }

        if arm in ("target", "random") and name in contexts:
            context = contexts[name]
            selected_checks[name] = stored_metrics(
                original, value, context[f"{arm}_ideal"], context["ra"],
                context["rank"], context["input_width"],
            )

    require(changed_by_kind["A"] == 0 and changed_by_kind["other"] == 0,
            f"{arm}: violated preservation constraint.")
    if arm in ("target", "random"):
        require(set(changed_names) == set(contexts),
                f"{arm}: changed B tensors differ from the declared selection.")
    else:
        require(changed_by_kind["B"] > 0, "Uniform arm is unchanged.")
        for name, kind in kinds.items():
            if kind == "B":
                expected_half = (
                    source[name].to(torch.float64) * UNIFORM_SCALE
                ).to(source[name].dtype)
                require(identical(stored[name], expected_half),
                        f"Uniform scaling check failed: {name}")

    return {
        "verified_from_reloaded_safetensors": True,
        "all_tensors_finite": True,
        "all_A_and_unaffected_tensor_bytes_preserved": True,
        "changed_tensor_count": len(changed_names),
        "changed_B_tensor_count": changed_by_kind["B"],
        "changed_A_tensor_count": changed_by_kind["A"],
        "changed_other_tensor_count": changed_by_kind["other"],
        "changed_element_count": element_count,
        "changed_tensor_names": changed_names,
        "global_effective_residual_frobenius":
            global_effective_norm,
        "per_changed_tensor_residuals": residuals,
        "selected_rank_and_norm_checks": selected_checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    adapter = args.adapter.expanduser().resolve()
    out = args.out.expanduser().resolve()
    require(adapter.is_dir(), "--adapter must be a directory.")
    require(not out.exists(), "--out already exists; refusing to overwrite it.")
    config_path = adapter / "adapter_config.json"
    model_path = adapter / "adapter_model.safetensors"
    require(config_path.is_file() and model_path.is_file(),
            "Source must contain both required adapter files.")

    config_bytes = config_path.read_bytes()
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    source_hash = sha256(model_path)
    require(source_hash == EXPECTED_SHA256,
            f"Source SHA-256 mismatch: expected {EXPECTED_SHA256}, "
            f"received {source_hash}")
    config = json.loads(
        config_bytes.decode("utf-8-sig"), object_pairs_hook=unique_object
    )
    require(isinstance(config, dict), "Adapter config must be a JSON object.")
    validate_config(config)

    source = load_file(str(model_path), device="cpu")
    with safe_open(str(model_path), framework="pt", device="cpu") as handle:
        source_metadata = handle.metadata()
    pairs, kinds = inventory(source)
    b_to_a = {entry["B"]: entry["A"] for entry in pairs.values()}
    ra_cache = {}

    def assert_source_unchanged():
        require(config_path.read_bytes() == config_bytes,
                "Source adapter_config.json changed during execution.")
        require(sha256(model_path) == EXPECTED_SHA256,
                "Source adapter_model.safetensors changed during execution.")

    def ra_for(b_name):
        if b_name not in ra_cache:
            a = source[b_to_a[b_name]].to(torch.float64)
            _, ra = thin_qr(a.T)
            ra_cache[b_name] = ra
        return ra_cache[b_name]

    assert_source_unchanged()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)

    with torch.inference_mode():
        target_changes, random_changes, contexts, selection = (
            construct_selected(source, pairs, ra_for, generator)
        )

        uniform_changes = {}
        for name in sorted(b_to_a):
            value = (
                source[name].to(torch.float64) * UNIFORM_SCALE
            ).to(source[name].dtype).contiguous()
            check_finite(value, f"uniform:{name}")
            uniform_changes[name] = value

        assert_source_unchanged()
        # Exclusive creation is the final overwrite guard, including races.
        out.mkdir(parents=True, exist_ok=False)
        arm_reports = {}
        file_hashes = {}
        replacements = {
            "target": target_changes,
            "uniform": uniform_changes,
            "random": random_changes,
        }

        for arm in ("target", "uniform", "random"):
            arm_dir = out / arm
            arm_dir.mkdir(exist_ok=False)
            arm_config = arm_dir / "adapter_config.json"
            arm_model = arm_dir / "adapter_model.safetensors"
            with arm_config.open("xb") as handle:
                handle.write(config_bytes)

            tensors = {
                name: replacements[arm].get(name, source[name])
                for name in sorted(source)
            }
            save_file(tensors, str(arm_model), metadata=source_metadata)
            require(arm_config.read_bytes() == config_bytes,
                    f"{arm}: config bytes changed.")
            with safe_open(str(arm_model), framework="pt", device="cpu") as handle:
                require(handle.metadata() == source_metadata,
                        f"{arm}: safetensors metadata changed.")

            arm_reports[arm] = verify_arm(
                arm_model, tensors, source, kinds, contexts, ra_for, arm
            )
            file_hashes[arm] = {
                "adapter_config.json": sha256(arm_config),
                "adapter_model.safetensors": sha256(arm_model),
            }
            require(
                file_hashes[arm]["adapter_model.safetensors"] != source_hash,
                f"{arm}: serialized model is unchanged.",
            )

        pair_checks = {}
        for name, context in contexts.items():
            target_check = arm_reports["target"][
                "selected_rank_and_norm_checks"
            ][name]
            random_check = arm_reports["random"][
                "selected_rank_and_norm_checks"
            ][name]
            target_norm = target_check["actual_effective_delta_frobenius"]
            random_norm = random_check["actual_effective_delta_frobenius"]
            relative_error = abs(random_norm - target_norm) / target_norm
            tolerance = context["matching"]["allowed_relative_norm_error"]
            require(relative_error <= tolerance,
                    f"Reloaded target/random norms do not match: {name}")
            require(
                target_check["stored_precision_resolvable_rank"]
                == random_check["stored_precision_resolvable_rank"]
                == context["rank"],
                f"Reloaded target/random ranks do not match: {name}",
            )
            pair_checks[name] = {
                "actual_target_effective_frobenius": target_norm,
                "actual_random_effective_frobenius": random_norm,
                "relative_norm_difference": relative_error,
                "allowed_relative_norm_difference": tolerance,
                "matched_resolvable_rank": context["rank"],
                "norm_check_passed": True,
                "rank_check_passed": True,
            }

        assert_source_unchanged()
        recipe = {
            "editor": "gpt-6-astra",
            "reasoning_effort": "high",
            "editor_label_provenance": "User-requested workflow identifier.",
            "source_sha256": source_hash,
            "source_sha256_scope": "adapter_model.safetensors raw file bytes",
            "source_config_sha256": config_hash,
            "selected_block_zero_based": BLOCK,
            "hypothesis": (
                "The block-24 answer-position restoration partially rescues "
                "the final label margin. A restrained hypothesis is that "
                "dominant residual-writing LoRA modes in that block contribute "
                "to the harmful shift. Halve only its four leading effective "
                "output directions in each of o_proj and down_proj. These two "
                "modules write directly to the residual stream. This is one "
                "block-local spectral attenuation recipe; the trace does not "
                "identify either module individually or establish a DNA mechanism."
            ),
            "predicted_failure_mode": (
                "The leading modes may implement the newly learned executable "
                "harness formatting or argument control. Attenuating them may "
                "reduce harness correctness while leaving DNA-dependent label "
                "discrimination largely unrecovered, because the relevant "
                "information loss is upstream, distributed, or in unedited modes."
            ),
            "formula": {
                "effective_update": "W_LoRA = (alpha/r) B A = 2 B A",
                "factorization": (
                    "A^T = Q_A R_A; B = Q_B R_B; "
                    "R_B R_A^T = U S V^T; L = Q_B U[:, :k]"
                ),
                "target": (
                    "B_target = cast_source_dtype(B - 0.5 L (L^T B)); "
                    "A_target = A. In exact arithmetic this subtracts half "
                    "the leading k singular components of B A."
                ),
                "rank": (
                    "k = min(4, FP64 numerical rank of B A), independently "
                    "per selected tensor. The rank floor is "
                    "64*eps64*max(output_width,input_width,64)*sigma_max."
                ),
                "strength": STRENGTH,
                "rank_cap": MAX_RANK,
                "selected_modules_in_rng_order": list(SELECTED_MODULES),
                "uniform": (
                    "Every B_uniform = cast_source_dtype(0.5 * B); all A "
                    "and all other tensors are preserved."
                ),
                "uniform_scale": UNIFORM_SCALE,
                "random": (
                    "Draw G~N(0,1) with shape (output_width,k); obtain "
                    "Q_G by reduced QR with positive diagonal convention. "
                    "D_random = -0.5 Q_G (L^T B). "
                    "B_random = cast_source_dtype(B + c D_random). "
                    "Choose c only by deterministic scalar norm correction "
                    "against the stored target perturbation, at most 16 steps. "
                    "No model outputs or performance measurements are used."
                ),
                "seed": SEED,
                "random_generator": "Local torch.Generator(device='cpu')",
                "sign_convention": (
                    "QR diagonals nonnegative; target singular directions "
                    "have a nonnegative largest-magnitude coordinate."
                ),
            },
            "selection": selection,
            "actual_target_random_norm_and_rank_checks": pair_checks,
            "arm_verification": arm_reports,
            "file_hashes": file_hashes,
            "precision_policy": {
                "computation_dtype": "torch.float64",
                "storage_dtype": "Original dtype, independently per tensor.",
                "effective_norm_definition": "2 * ||(B_stored - B_source) A||_F",
                "norm_computation": (
                    "Scaled FP64 norm of (B_stored-B_source) R_A^T; "
                    "Q_A is orthonormal and no dense B A is materialized."
                ),
                "rank_interpretation": (
                    "Quantizing a low-rank B edit can introduce small extra "
                    "singular values. Full FP64 numerical ranks are reported "
                    "without hiding them. Resolvable ranks use a tolerance "
                    "of max(2*measured effective quantization error norm, "
                    "the documented FP64 roundoff floor), in unscaled units. "
                    "Every spectral tail must be explained by the measured "
                    "rounding error. Verification fails if rounding exceeds "
                    "max(1e-8,8*source_dtype_eps) of the ideal edit norm."
                ),
            },
            "development_diagnostics_used": {
                "purpose": "Localization and hypothesis only; not construction labels.",
                "block_24_local_margins": {
                    "base": -0.00908, "adapter": -0.02887
                },
                "final_margins": {
                    "base": 0.00067,
                    "adapter": -0.03501,
                    "adapter_with_base_block_24_answer_activation": -0.00700,
                },
                "teacher_forced_both_labels_preferred": "0/79 in all three conditions",
                "limitation": (
                    "Partial margin rescue is not proof of a DNA mechanism. "
                    "No per-example vectors, labels, examples, or candidate "
                    "scores are loaded."
                ),
            },
            "evaluation_thresholds_not_used_for_selection": {
                "clinical_correct_at_least": 37,
                "clinical_total": 96,
                "harness_correct_at_least": 103,
                "harness_total": 128,
            },
            "provenance": {
                "python_version": sys.version.split()[0],
                "torch_version": str(torch.__version__),
                "safetensors_version": str(safetensors.__version__),
                "device": "cpu",
                "torch_threads": torch.get_num_threads(),
                "torch_interop_threads": torch.get_num_interop_threads(),
                "deterministic_algorithms": True,
                "reproducibility_scope": (
                    "Fixed source, software versions, and CPU linear algebra "
                    "environment; cross-platform bitwise SVD identity is "
                    "not asserted."
                ),
                "source_files_read": [
                    "adapter_config.json", "adapter_model.safetensors"
                ],
                "source_files_hash_verified_unchanged": True,
                "training_or_backpropagation": False,
                "performance_scored_search": False,
                "candidate_scoring_performed": False,
                "recipe_frozen_before_candidate_scoring": True,
            },
        }

        # This completion artifact is written only after all arms pass checks.
        recipe_path = out / "recipe.json"
        with recipe_path.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(recipe, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        assert_source_unchanged()

    print(f"Created and verified target, uniform, and random adapters in {out}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"ERROR: {exc}\n"
            "Do not score outputs from a failed run. Any newly created output "
            "directory is retained for inspection.",
            file=sys.stderr,
        )
        sys.exit(1)
