import os

import torch
from sklearn.metrics import root_mean_squared_error
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    IntervalStrategy,
    SchedulerType,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_utils import SaveStrategy


def get_model_name(is_kaggle, root_path, base_model="") -> str:
    if is_kaggle:
        return os.path.join(root_path, base_model)
    return base_model


def stringify_input(row, model_name) -> str:
    return (
        f"Road Type: {row['road_type']}\n"
        f"Number of Lanes: {row['num_lanes']}\n"
        f"Curvature: {row['curvature']}\n"
        f"Speed Limit: {row['speed_limit']} km/h\n"
        f"Lighting Conditions: {row['lighting']}\n"
        f"Weather Conditions: {row['weather']}\n"
        f"Road Signs Present: {row['road_signs_present']}\n"
        f"Public Road: {row['public_road']}\n"
        f"Time of Day: {row['time_of_day']}\n"
        f"Holiday: {row['holiday']}\n"
        f"School Season: {row['school_season']}\n"
        f"Number of Reported Accidents in Past Year: {row['num_reported_accidents']}\n"
        f"Question: What is the risk level of a road accident on this road?\n"
    )


def get_tokenizer(model_name: str):
    extra_kwargs = {}
    if "modernbert" in model_name.lower() or "ettin" in model_name.lower():
        extra_kwargs = {
            "reference_compile": False,
        }
    return AutoTokenizer.from_pretrained(model_name, **extra_kwargs)


def get_sequence_classifier(model_name: str, num_labels, q_lora_config={}):
    extra_kwargs = {}
    if "modernbert" in model_name.lower() or "ettin" in model_name.lower():
        extra_kwargs = {
            "reference_compile": False,
        }
    return AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        **extra_kwargs,
        **q_lora_config,
    )


def get_training_arguments(
    learning_rate=5e-5,
    epochs=10,
    train_batch_size=8,
    eval_batch_size=16,
    bf16_support=True,
):
    extra_kwargs = {
        "fp16": True,  # INFER WITH FP16 BECAUSE KAGGLE IS T4 GPU
    }
    if bf16_support:
        # TRAIN WITH BF16 IF LOCAL GPU IS NEWER GPU
        extra_kwargs.pop("fp16")
        extra_kwargs["bf16"] = True

    return TrainingArguments(
        output_dir="./output",
        do_train=True,
        do_eval=True,
        save_strategy=SaveStrategy.STEPS,
        eval_strategy=IntervalStrategy.STEPS,
        num_train_epochs=epochs,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        learning_rate=learning_rate,
        # weight_decay=0.02,
        # warmup_ratio=0.1,
        lr_scheduler_type=SchedulerType.LINEAR,
        # lr_scheduler_type=SchedulerType.COSINE_WITH_MIN_LR,
        # lr_scheduler_kwargs={"min_lr": 1e-6},
        logging_dir="./logs",
        logging_steps=50,
        save_steps=500,
        eval_steps=500,
        save_total_limit=1,
        label_names=["labels"],
        metric_for_best_model="rmse",
        load_best_model_at_end=True,
        greater_is_better=True,
        report_to="none",
        # gradient_accumulation_steps=4,
        # gradient_checkpointing=True,
        # use_mps_device=True,  # Use MPS for Apple Silicon
        **extra_kwargs,
    )


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    rmse = root_mean_squared_error(labels, predictions)
    return {"rmse": rmse}


class CustomTrainer(Trainer):
    def __init__(self, class_weights, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")

        loss_fct = torch.nn.CrossEntropyLoss(
            weight=self.class_weights.to(logits.device)
        )
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def get_trainer(
    model,
    tokenizer,
    training_args,
    train_ds,
    val_ds,
    compute_metrics=compute_metrics,
    early_stopping_patience=5,
    class_weights=None,
):
    callbacks = [EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)]

    return Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        data_collator=DataCollatorWithPadding(tokenizer),
        callbacks=callbacks,
    )
