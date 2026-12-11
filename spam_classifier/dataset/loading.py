import pandas as pd 
from .email_message import Email 

def load_email_from_enron (path:str) -> list[Email]: 
    df = pd.read_csv(path)
    emails = []
    for row in df.to_dict('records'):
        row_list = list(row.items())
        emails.append(Email(row_list[1][1],row_list[2][1],row_list[3][1]))
    return emails
