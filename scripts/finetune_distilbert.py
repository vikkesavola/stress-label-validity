# This script is run in Google Colab, with files fetched from Google Drive.

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import sklearn
import evaluate
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, Trainer, pipeline, DataCollatorWithPadding, AutoModelForSequenceClassification, TrainingArguments, Trainer
from datasets import Dataset

DATA_DIR = "/content/drive/MyDrive/Colab Notebooks/stress-project/data"

tokenizer = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")

def preprocess_rc(examples):
    return tokenizer(examples["Body_Title"], truncation=True)

def preprocess_dr(examples):
    return tokenizer(examples["text"], truncation=True)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"f1": f1_score(labels, preds, average="macro")}

id2label = {0: "NEGATIVE", 1: "POSITIVE"}
label2id = {"NEGATIVE": 0, "POSITIVE": 1}

def load_model():
    return AutoModelForSequenceClassification.from_pretrained(
        "distilbert/distilbert-base-uncased", num_labels=2, id2label=id2label, label2id=label2id
    )

def get_trainer(model, train_dataset, eval_dataset, data_collator, output_dir):

    # Use standard values for training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    return trainer



def main():

    # load the datasets
    rc = pd.read_csv(f"{DATA_DIR}/processed/combi_split.csv")
    rc_train = rc[rc["split"] == "train"]
    rc_val = rc[rc["split"] == "val"]
    rc_test = rc[rc["split"] == "test"]

    dr_train = pd.read_csv(f"{DATA_DIR}/processed/dr_train.csv")
    dr_val = pd.read_csv(f"{DATA_DIR}/processed/dr_val.csv")
    dr_test = pd.read_csv(f"{DATA_DIR}/raw/dreaddit_test.csv")


    # tokenize the datasets
    tokenized_rc_train = Dataset.from_pandas(rc_train, preserve_index=False).map(preprocess_rc, batched=True)
    tokenized_rc_val = Dataset.from_pandas(rc_val, preserve_index=False).map(preprocess_rc, batched=True)
    tokenized_rc_test = Dataset.from_pandas(rc_test, preserve_index=False).map(preprocess_rc, batched=True)

    tokenized_dr_train = Dataset.from_pandas(dr_train, preserve_index=False).map(preprocess_dr, batched=True)
    tokenized_dr_val = Dataset.from_pandas(dr_val, preserve_index=False).map(preprocess_dr, batched=True)
    tokenized_dr_test = Dataset.from_pandas(dr_test, preserve_index=False).map(preprocess_dr, batched=True)


    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


    # train the model on reddit combi
    trainer_rc = get_trainer(load_model(), tokenized_rc_train, tokenized_rc_val, data_collator, output_dir="/content/checkpoints/rc") 
    trainer_rc.train()

    # evaluate the model fine-tuned on reddit combi on reddit combi test set
    out_rc = trainer_rc.predict(tokenized_rc_test)
    preds = np.argmax(out_rc.predictions, axis=1)
    pd.DataFrame({"label": out_rc.label_ids, "pred": preds}).to_csv(f"{DATA_DIR}/results/rc_model_on_rc_test.csv", index=False)

    # evaluate the model fine-tuned on reddit combi on dreaddit test set
    out_rc = trainer_rc.predict(tokenized_dr_test)
    preds = np.argmax(out_rc.predictions, axis=1)
    pd.DataFrame({"label": out_rc.label_ids, "pred": preds}).to_csv(f"{DATA_DIR}/results/rc_model_on_dr_test.csv", index=False)


    # train the model on dreaddit
    trainer_dr = get_trainer(load_model(), tokenized_dr_train, tokenized_dr_val, data_collator, output_dir="/content/checkpoints/dr") 
    trainer_dr.train()

    # evaluate the model fine-tuned on dreaddit on dreaddit test set
    out_dr = trainer_dr.predict(tokenized_dr_test)
    preds = np.argmax(out_dr.predictions, axis=1)
    pd.DataFrame({"label": out_dr.label_ids, "pred": preds}).to_csv(f"{DATA_DIR}/results/dr_model_on_dr_test.csv", index=False)

    # evaluate the model fine-tuned on dreaddit on reddit combi test set
    out_dr = trainer_dr.predict(tokenized_rc_test)
    preds = np.argmax(out_dr.predictions, axis=1)
    pd.DataFrame({"label": out_dr.label_ids, "pred": preds}).to_csv(f"{DATA_DIR}/results/dr_model_on_rc_test.csv", index=False)



if __name__ == "__main__":
    main()