"""Offline inference worker. Accept a prompt and return one short action, never run tools."""

import json
import os
import sys


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = os.environ["LIGOPT_LOCAL_MODEL"]
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    bf16 = device != "cpu" or os.environ.get("LIGOPT_AGENT_CPU_DTYPE") == "bfloat16"
    model = (
        AutoModelForCausalLM.from_pretrained(
            name, local_files_only=True, dtype=torch.bfloat16 if bf16 else torch.float32
        )
        .to(device)
        .eval()
    )
    print(
        json.dumps(
            {
                "ready": True,
                "device": device,
                "dtype": str(model.dtype),
                "threads": torch.get_num_threads(),
                "revision": getattr(model.config, "_commit_hash", None),
            }
        ),
        flush=True,
    )
    for line in sys.stdin:
        request = json.loads(line)
        prompt = tokenizer.apply_chat_template(
            request["messages"], tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        n = inputs.input_ids.shape[1]
        # All legal continuations remain selectable. At a branch, subtract only
        # the extra learned cost of the child to avoid charging per subword.
        options = {
            tuple(tokenizer.encode(key, add_special_tokens=False)): key
            for key in request["actions"]
        }
        if len(options) != len(request["actions"]):
            raise ValueError("Ambiguous local action")
        prefixes = {}
        penalties = {}
        for key, action in options.items():
            cost = request["cost"].get(action.split()[0], 0.0)
            for i in range(len(key) + 1):
                node = key[:i]
                penalties[node] = min(cost, penalties.get(node, cost))
            for i, token in enumerate(key):
                prefixes.setdefault(key[:i], set()).add(token)

        class Actions:
            done = False

            def __call__(self, ids, scores):
                if self.done:
                    return scores
                prefix = tuple(ids[0, n:].tolist())
                if prefix in options:
                    self.done = True
                    return scores
                allowed = list(prefixes[prefix])
                restricted = torch.full_like(scores, -torch.inf)
                restricted[:, allowed] = scores[:, allowed]
                if len(allowed) > 1 and request["cost"]:
                    for token in allowed:
                        restricted[:, token] -= penalties[prefix + (token,)] - penalties[prefix]
                return restricted

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                logits_processor=[Actions()],
                do_sample=False,
                max_new_tokens=88,
                pad_token_id=tokenizer.eos_token_id,
            )
        n = inputs.input_ids.shape[1]
        text = tokenizer.decode(output[0, n:], skip_special_tokens=True)
        print(
            json.dumps(dict(text=text, input_tokens=n, output_tokens=output.shape[1] - n)),
            flush=True,
        )


if __name__ == "__main__":
    main()
