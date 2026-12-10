# Copyright 2025 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Load an FP8 (E4M3) Granite checkpoint on Spyre, verify FP8 is active, generate.

Usage::

    python scripts/run_fp8_granite_spyre.py
    python scripts/run_fp8_granite_spyre.py --prompt "Hello" --max-new-tokens 16
    python scripts/run_fp8_granite_spyre.py --prompt-tokens 32768 --max-new-tokens 20

Timing: one ``TIMING`` line per generate call and one for the load, so
``grep TIMING`` gives every number. ``prefill_ms`` is the first token's latency
(prefill plus one sampling step); the first call also compiles every graph, so
``--repeat 2`` adds a warm call whose ``prefill_ms`` is the prefill itself.
``decode_ms`` is the median of the tokens after the second (the second token
compiles the decode graph on the first call).

``--prompt-tokens N`` makes a synthetic prompt of exactly N tokens, built as in
``scripts/profile_e2e_spyre.py``: the chat-formatted prompt followed by its own
tokens repeated, then truncated. For long-context timing only; the output is
not a correctness check.

Exits 0 when FP8 is active and generation completes, 1 otherwise. Output
correctness is not checked here; see tests/spyre/test_e2e_token_compare_spyre.py.
"""

import argparse
import sys
import time

import torch
from transformers import AutoTokenizer

from hf_adapters import AutoSpyreModelForCausalLM
from hf_adapters.fp8_linear import fp8_status
from hf_adapters.hf_common import encode_prompts

DEFAULT_MODEL = "ibm-granite/granite-3.3-8b-instruct-FP8"


def build_inputs(
    tokenizer, prompt: str, prompt_tokens: int | None
) -> dict[str, torch.Tensor]:
    """Chat-formatted ``prompt``, or a synthetic prompt of ``prompt_tokens`` tokens."""
    encoded = encode_prompts(tokenizer, [prompt])
    input_ids: torch.Tensor = encoded["input_ids"]
    if prompt_tokens is None:
        return {"input_ids": input_ids, "attention_mask": encoded["attention_mask"]}
    if input_ids.shape[1] < prompt_tokens:
        seed = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")[
            "input_ids"
        ]
        if seed.numel() == 0:
            seed = input_ids
        missing = prompt_tokens - input_ids.shape[1]
        repeats = (missing + seed.shape[1] - 1) // seed.shape[1]
        input_ids = torch.cat((input_ids, seed.repeat(1, repeats)), dim=1)
    input_ids = input_ids[:, :prompt_tokens]
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}


def timing_line(
    run: int, repeat: int, n_prompt: int, token_s: list[float], generate_s: float
) -> str:
    """One grep-able summary of a generate call; token times in seconds."""
    ms = [t * 1000 for t in token_s]
    steady = sorted(ms[2:])
    fields = [
        f"TIMING run={run}/{repeat}",
        "cold" if run == 1 else "warm",
        f"prompt={n_prompt}",
        f"prefill_ms={ms[0]:.1f}" if ms else "prefill_ms=NA",
        f"second_token_ms={ms[1]:.1f}" if len(ms) > 1 else "second_token_ms=NA",
        f"decode_ms={steady[len(steady) // 2]:.1f}" if steady else "decode_ms=NA",
        f"tokens={len(ms)}",
        f"generate_s={generate_s:.1f}",
    ]
    return " ".join(fields)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument(
        "--min-new-tokens",
        type=int,
        default=None,
        help="Suppress EOS until this many tokens are generated (fixed-length timing).",
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=None,
        help="Synthetic prompt of exactly this many tokens (long-context timing).",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Generate this many times; calls after the first are warm (no compile).",
    )
    args = parser.parse_args()
    if args.prompt_tokens is not None and args.prompt_tokens <= 0:
        parser.error("--prompt-tokens must be positive")
    if args.repeat <= 0:
        parser.error("--repeat must be positive")

    t0 = time.time()
    model = AutoSpyreModelForCausalLM.from_pretrained(args.model)
    load_s = time.time() - t0
    print(f"Load time: {load_s:.1f}s")
    print(f"TIMING load_s={load_s:.1f}")

    status = fp8_status(model)
    print(f"FP8 status: {status}")
    checks = {
        "FP8Linear present (swap ran)": status["n_fp8"] > 0,
        "no unswapped E4M3 nn.Linear": status["n_unswapped_e4m3"] == 0,
        "FP8Linear weights are [in, out]": status["orientation_ok"],
        "prequantized flag matches weight dtype": (
            status["n_prequantized"] == status["n_weight_fp8"]
        ),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        print("FAIL: " + "; ".join(failed))
        return 1

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    encoded = build_inputs(tokenizer, args.prompt, args.prompt_tokens)
    n_prompt = encoded["input_ids"].shape[1]
    print(f"Prompt tokens: {n_prompt}")
    for run in range(1, args.repeat + 1):
        t0 = time.time()
        sequences = model.generate(
            **encoded,
            max_new_tokens=args.max_new_tokens,
            min_new_tokens=args.min_new_tokens,
            do_sample=False,
            timing=True,
        )
        generate_s = time.time() - t0
        print(f"Generate time: {generate_s:.1f}s")
        print(
            timing_line(
                run,
                args.repeat,
                n_prompt,
                getattr(model, "_spyre_token_times", []),
                generate_s,
            )
        )

    new_tokens = sequences[0, encoded["input_ids"].shape[1] :]
    stopped = new_tokens.numel() < args.max_new_tokens
    print(
        f"Generated tokens: {new_tokens.numel()}"
        + (" (stopped at EOS)" if stopped else "")
    )
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    print(f"Output: {text!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
