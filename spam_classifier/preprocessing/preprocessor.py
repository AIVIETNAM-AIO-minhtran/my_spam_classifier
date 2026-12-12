import re
from spam_classifier.dataset import Email
class Preprocessor:

    def __init__(self, remove_words: list[str],min_char: int=2):
        self.remove_words = set(remove_words)
        self.min_char = min_char

    def tokenize_emails(self, emails: list[Email]):
        TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)*")
        tokenized_emails  = []
        for email in emails: 
           tokenized_email = TOKEN_RE.findall(email.get_text().lower())
           for index, word in enumerate(tokenized_email):
               if  word.isdigit():
                   tokenized_email[index] = "<num>"
           removed_word_email = [word for word in tokenized_email if word not in self.remove_words]
           tokenized_emails.append(removed_word_email)       
        return tokenized_emails

    