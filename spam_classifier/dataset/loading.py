import pandas as pd 
from .email_message import Email 
import random 

def load_email_from_enron (path:str) -> list[Email]: 
    df = pd.read_csv(path)
    df["Spam/Ham"] = df["Spam/Ham"] =="spam"
    df = df.fillna("")
    emails = []
    for row in df.to_dict('records'):
        row_list = list(row.items())
        emails.append(Email(row_list[1][1],row_list[2][1],row_list[3][1]))
    return emails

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





