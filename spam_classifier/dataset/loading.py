import pandas as pd 
from .email_message import Email 
import random 
import json
from datasets import load_dataset

def load_email_from_enron (path:str) -> list[Email]: 
    df = pd.read_csv(path)
    df["Spam/Ham"] = df["Spam/Ham"] =="spam"
    df = df.fillna("")
    emails = []
    for row in df.to_dict('records'):
        row_list = list(row.items())
        emails.append(Email(row_list[1][1],row_list[2][1],row_list[3][1]))
    return emails

def load_email_from_ling_spam(path:str) -> list[Email]:
    df = pd.read_csv(path)
    df = df.fillna("")
    df["label"] = df["label"].astype(bool) 
    emails = []
    for row in df.to_dict("records"):
        row_list = list(row.items())
        emails.append(Email(row_list[0][1],row_list[1][1],row_list[2][1]))
    return emails

def flatten_body(body) -> str:
    """Turn a body (a string, or lists of strings inside lists) into one string."""
    if isinstance(body, str):
        return body
    if isinstance(body, list):
        return "\n".join(flatten_body(part) for part in body)
    return ""

def load_email_from_spamassassin() -> list[Email]:
    spamassassin_data = load_dataset("talby/spamassassin", revision="refs/convert/parquet", data_dir="text")
    data = spamassassin_data["train"]
    spam_label = data.features["label"].str2int("spam")    # gives 0

    emails = []
    for row in data:
        body = flatten_body(json.loads(row["text"]))
        emails.append(Email(subject="", message=body, is_spam=(row["label"] == spam_label)))
    return remove_duplicate_emails(emails)

def remove_duplicate_emails(emails: list[Email]) -> list[Email]:
    unique_text = []
    unique_emails = emails.copy()
    for email in emails:
        if email.get_text() in unique_text: 
            unique_emails.remove(email) 
        unique_text.append(email.get_text())
    return unique_emails 

def split_emails(emails:list[Email], test_ratio =0.2, seed= 42) -> tuple[list[Email],list[Email]]:
    suffled = emails.copy()
    rng = random.Random(seed)
    rng.shuffle(suffled)
    n_test = int(len(emails)*0.2)
    test = suffled[:n_test]
    train = suffled[n_test:]
    return (train,test)





