"""Load a pretrained Qwen3 backbone with a human/AI classification head."""

from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed


MODELS = {
    "1.7B": "Qwen/Qwen3-1.7B",
    "8B": "Qwen/Qwen3-8B",
    "14B": "Qwen/Qwen3-14B",
    "32B": "Qwen/Qwen3-32B",
}
ID2LABEL = {0: "human", 1: "ai"}
LABEL2ID = {label: index for index, label in ID2LABEL.items()}


def load_qwen3(
    size="1.7B", *, revision=None, local_files_only=True, dtype="bfloat16", seed=42,
    use_lora=False, use_dora=False,
):
    """Return (model, tokenizer) for passage classification.

    The pretrained decoder weights are loaded and a new two-class linear
    head is initialized. The seed makes head initialization reproducible
    within the same software environment. Labels are 0=human and 1=AI.

    Loading defaults to the local Hugging Face cache for offline GPU nodes.
    Set local_files_only=False on a network-enabled node to allow downloads;
    revision can pin a Hugging Face commit. BF16 is the default weight dtype;
    dtype="float32" is useful for small CPU checks.

    Set use_lora=True to freeze the backbone and train LoRA adapters plus
    the classification head. This requires the peft package. The model
    initially loads on CPU; the caller handles device placement and training.
    Set use_dora=True as well to train DoRA adapters (weight-decomposed LoRA)
    with the same rank, alpha, and target modules.
    Pass only passage text to the tokenizer, without a chat template.
    """
    if size not in MODELS:
        raise ValueError(f"Unknown Qwen3 size {size!r}; choose from {', '.join(MODELS)}")

    if use_dora and not use_lora:
        raise ValueError("use_dora=True requires use_lora=True")
    if use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

    model_id = MODELS[size]
    load_args = {"revision": revision, "local_files_only": local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, padding_side="right", **load_args
    )
    # Decoder classification pools the last non-padding token of each passage.
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("The tokenizer needs a padding token or an EOS token")
        tokenizer.pad_token = tokenizer.eos_token

    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=2,
        id2label=ID2LABEL.copy(),
        label2id=LABEL2ID.copy(),
        problem_type="single_label_classification",
        pad_token_id=tokenizer.pad_token_id,
        use_cache=False,
        dtype=dtype,
        **load_args,
    )
    if use_lora:
        adapter_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            modules_to_save=["score"],
            use_dora=use_dora,
        )
        model = get_peft_model(model, adapter_config)
    return model, tokenizer
