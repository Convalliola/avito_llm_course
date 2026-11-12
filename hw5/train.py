# RL-обучение Qwen3.5-2B вызову функций на ToolACE, python train.py ИМЯ_ЭКСПЕРИМЕНТА
import json
import random
import shutil
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from common import BASE_MODEL_ID, BASE_REVISION, SEED
from common import TRAIN_MAX_ANSWER_TOKENS as MAX_ANSWER_TOKENS
from common import TRAIN_MAX_PROMPT_TOKENS as MAX_PROMPT_TOKENS
from rewards import ToolCallReward

DEFAULTS = dict(
    difficulty_filter=True,
    reward="exact",
    loss_type="grpo",
    scale_rewards="group",
    epsilon=0.2,
    epsilon_high=None,
    importance_sampling_level="token",
    learning_rate=2e-6,
    warmup_steps=10,
    max_steps=100,
    num_generations=8,
    prompts_per_step=32,
    micro_batch=16,
    steps_per_generation=None,
    num_iterations=1,
    temperature=1.0,
    max_completion_length=384,
    beta=0.0,
    no_call_repeat=1,
    lora_r=0,
    save_every=20,
    eval_every=20,
    eval_prompts=256,
)

EXPERIMENTS = {
    "smoke": dict(max_steps=4, prompts_per_step=8, save_every=2, eval_every=2, eval_prompts=32),
    "speed": dict(max_steps=6, save_every=1000, eval_every=1000, difficulty_filter=False),
    # классический GRPO и бинарная награда за точное совпадение
    "rl1_grpo_exact": dict(),
    # та же постановка, частичная награда за имена и аргументы
    "rl2_grpo_partial": dict(reward="partial"),
    # меняется только loss, усреднение по токенам батча и раздельный clipping как в DAPO
    "rl3_dapo_exact": dict(loss_type="dapo", epsilon_high=0.28),
    # меняются только данные, без фильтра сложности
    "rl4_grpo_exact_nofilter": dict(difficulty_filter=False),
}

PROCESSOR_FILES = ["chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json",
                   "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]


def base_path():
    return snapshot_download(BASE_MODEL_ID, revision=BASE_REVISION)


def save_bf16(model, out_dir: Path):
    """Полный чекпоинт в bf16, который читает evaluate.py."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "merge_adapter"):
        model.merge_adapter()
        inner = model.get_base_model()
        sd = {k.replace(".base_layer", ""): v.detach().to(torch.bfloat16).cpu()
              for k, v in inner.state_dict().items() if "lora_" not in k}
        inner.save_pretrained(out_dir, state_dict=sd)
        model.unmerge_adapter()
    else:
        sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
        model.save_pretrained(out_dir, state_dict=sd)
    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    for c in (cfg, cfg.get("text_config", {}), cfg.get("vision_config", {})):
        if "dtype" in c:
            c["dtype"] = "bfloat16"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    for name in PROCESSOR_FILES:
        src = Path(base_path()) / name
        if src.exists():
            shutil.copy(src, out_dir / name)


class Checkpointer(TrainerCallback):
    def __init__(self, run_dir, every):
        self.run_dir, self.every = run_dir, every

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.every == 0 or state.global_step == state.max_steps:
            save_bf16(model, self.run_dir / "checkpoints" / f"step_{state.global_step}")
        (self.run_dir / "log_history.json").write_text(json.dumps(state.log_history, indent=1))


def length_bucketed(rows, group, rng):
    """Перемешиваем, внутри блоков по 8 шагов сортируем по длине промпта, порядок шагов снова случайный."""
    rows = rows[:]
    rng.shuffle(rows)
    groups = []
    for i in range(0, len(rows), group * 8):
        block = sorted(rows[i:i + group * 8], key=lambda r: r["prompt_tokens"])
        groups += [block[j:j + group] for j in range(0, len(block), group) if len(block[j:j + group]) == group]
    rng.shuffle(groups)
    return [r for g in groups for r in g]


def load_split(name, cfg):
    rows = [json.loads(l) for l in open(f"data/{name}.jsonl")]
    rows = [r for r in rows if r["prompt_tokens"] <= MAX_PROMPT_TOKENS and r["answer_tokens"] <= MAX_ANSWER_TOKENS]
    rng = random.Random(SEED)
    if name == "val":
        rng.shuffle(rows)
        rows = rows[: cfg["eval_prompts"]]
    else:
        if cfg["difficulty_filter"]:
            # оставляем промпты, где исходная модель права не всегда и не никогда, иначе advantage группы равен нулю
            pr = {d["id"]: d["pass_rate"] for d in map(json.loads, open("data/difficulty.jsonl"))}
            rows = [r for r in rows if 0 < pr.get(r["id"], 0) < 1]
        if cfg["no_call_repeat"] > 1:
            rows += [r for r in rows if r["kind"] == "no_call"] * (cfg["no_call_repeat"] - 1)
        rows = length_bucketed(rows, cfg["prompts_per_step"], rng)
    keep = ["id", "prompt", "tools", "ground_truth", "kind", "category"]
    return Dataset.from_list([{k: r[k] for k in keep} for r in rows])


def main():
    name = sys.argv[1]
    cfg = {**DEFAULTS, **EXPERIMENTS[name]}
    run_dir = Path("runs") / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    path = base_path()
    tok = AutoTokenizer.from_pretrained(path)
    peft_config = None
    model = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=torch.float32)
    if cfg["lora_r"]:
        from peft import LoraConfig

        model = model.to(torch.bfloat16)
        peft_config = LoraConfig(
            r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"], lora_dropout=0.0,
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|"
                           r"gate_proj|up_proj|down_proj)",
        )
    else:
        # энкодер картинок в задаче не участвует
        for n, p in model.named_parameters():
            if "visual" in n:
                p.requires_grad_(False)

    completions_per_step = cfg["prompts_per_step"] * cfg["num_generations"]
    args = GRPOConfig(
        output_dir=str(run_dir / "trainer"),
        seed=SEED,
        data_seed=SEED,
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=cfg["warmup_steps"],
        max_steps=cfg["max_steps"],
        per_device_train_batch_size=cfg["micro_batch"],
        gradient_accumulation_steps=completions_per_step // cfg["micro_batch"],
        steps_per_generation=cfg["steps_per_generation"],
        num_iterations=cfg["num_iterations"],
        num_generations=cfg["num_generations"],
        max_completion_length=cfg["max_completion_length"],
        temperature=cfg["temperature"],
        loss_type=cfg["loss_type"],
        scale_rewards=cfg["scale_rewards"],
        epsilon=cfg["epsilon"],
        epsilon_high=cfg["epsilon_high"],
        importance_sampling_level=cfg["importance_sampling_level"],
        beta=cfg["beta"],
        bf16=True,
        gradient_checkpointing=True,
        max_grad_norm=1.0,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.25,
        vllm_max_model_length=MAX_PROMPT_TOKENS + 512,
        shuffle_dataset=False,
        eval_strategy="steps",
        eval_steps=cfg["eval_every"],
        per_device_eval_batch_size=cfg["micro_batch"],
        num_generations_eval=1,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )
    reward = ToolCallReward(tok, cfg["reward"], cfg["max_completion_length"])
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward],
        args=args,
        train_dataset=load_split("train", cfg),
        eval_dataset=load_split("val", cfg),
        processing_class=tok,
        peft_config=peft_config,
        callbacks=[Checkpointer(run_dir, cfg["save_every"])],
    )
    t0 = time.time()
    trainer.train()
    (run_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    (run_dir / "train_time.json").write_text(json.dumps({"seconds": round(time.time() - t0)}) + "\n")


if __name__ == "__main__":
    main()
