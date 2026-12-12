import pandas as pd 
from .email_message import Email 

def load_email_from_enron (path:str) -> list[Email]: 
    df = pd.read_csv(path)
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


