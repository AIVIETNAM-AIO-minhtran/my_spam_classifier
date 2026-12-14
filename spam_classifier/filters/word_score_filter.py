from spam_classifier.dataset import Email
from spam_classifier.preprocessing import Preprocessor
class WordScoreFilter:
    def __init__(self, preprocessor: Preprocessor, min_count: int=2 ):
        self.preprocessor = preprocessor
        self.min_count = min_count
        
    def fit(self,emails:list[Email]):
        """Calculate the dictionary of word freq of spam and ham emails """
        tokenized_emails = self.preprocessor.tokenize_emails(emails)
        spam_dict = dict()
        ham_dict = dict()
        for index,tokenized_email in enumerate(tokenized_emails):
            if emails[index].is_spam:
                for word in tokenized_email:
                    spam_dict[word]= spam_dict.get(word,0)+ 1 if word in spam_dict else 1
            else:
                for word in tokenized_email:
                    ham_dict[word]= ham_dict.get(word,0)+ 1 if word in ham_dict else 1
        self.spam_counts = spam_dict
        self.ham_counts = ham_dict
        self.spam_num_vocab = sum(spam_dict.values())
        self.ham_num_vocab = sum(ham_dict.values())
        return self.spam_counts, self.ham_counts                               

    def predict(self, test_email: Email) -> tuple:
        """Calculate prediction based on average word score"""
        score_list= self.calculate_word_score(test_email)
        score = sum([value[1] for value in score_list])/len(score_list) if len(score_list)>0 else 0.0
        if score >0.5:
            return (True,score-0.5)
        else: 
            if score is 0.0:
                return (False, 0.0)
            return (False,0.5-score)

    def calculate_word_score(self, test_email) -> list[tuple]:
        """Calculate word score by the popular of a word in the spam vs the ham vocabulary. 
           Return a list of tuple (word,score,freq)"""
        score_list= []
        tokenized_email = self.preprocessor.tokenize_emails([test_email])[0]

        for word in tokenized_email:
            if self.spam_counts.get(word,0) + self.ham_counts.get(word,0) >= self.min_count:
                s = self.spam_counts.get(word,0)
                S = self.spam_num_vocab
                h = self.ham_counts.get(word,0)
                H = self.ham_num_vocab
                word_score = (s/S)/((s/S)+(h/H))
                score_list.append((word,round(word_score,4)))
        return score_list 

    def find_top_spammy_words(self, test_email:Email, k:int=3) -> list[tuple]:
        score_list = set(self.calculate_word_score(test_email))
        if k>len(score_list):
            print(f"There are only {len(score_list)} word scores in this email")
            return score_list
        return sorted(score_list, key = lambda x: x[1], reverse=True)[:k]
    
            