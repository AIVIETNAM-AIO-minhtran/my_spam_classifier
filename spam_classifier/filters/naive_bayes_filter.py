from spam_classifier.dataset import Email
from spam_classifier.preprocessing import Preprocessor
import math
class NaiveBayesFilter:
    def __init__(self,preprocessor: Preprocessor, min_count: int=2):
        self.preprocessor = preprocessor 
        self.min_count = min_count

    def fit(self,train_emails:list[Email]):
        tokenized_emails = self.preprocessor.tokenize_emails(train_emails)
        spam_dict = dict()
        ham_dict = dict()
        for index,tokenized_email in enumerate(tokenized_emails):
            if train_emails[index].is_spam:
                for word in tokenized_email:
                    spam_dict[word]= spam_dict.get(word,0)+ 1 if word in spam_dict else 1
            else:
                for word in tokenized_email:
                    ham_dict[word]= ham_dict.get(word,0)+ 1 if word in ham_dict else 1
        self.spam_counts = spam_dict
        self.ham_counts = ham_dict
        self.spam_num_vocab = sum(spam_dict.values())
        self.ham_num_vocab = sum(ham_dict.values())
        self.vocab_num_words = len(self.spam_counts|self.ham_counts)
        spam_prob, ham_prob = self.calculate_prior_prob(train_emails)
        self.log_prior_spam = math.log(spam_prob)
        self.log_prior_ham = math.log(ham_prob)
        
        return self.spam_counts, self.ham_counts

    def predict(self, test_email:Email, threshold = 0.5):
        spam_prob = self.calculate_spam_probability(test_email)
        if spam_prob>threshold:
            return (True,spam_prob-threshold)
        else:
            return (False, threshold-spam_prob)

    def calculate_prior_prob(self, training_emails: list[Email]):
        num_spam = 0
        num_ham = 0
        for email in training_emails:
            if email.is_spam:
                num_spam +=1
            else:
                num_ham +=1
        spam_prob = num_spam/(num_spam+num_ham)
        ham_prob = num_ham/(num_spam+num_ham) 
        return spam_prob, ham_prob

    def calculate_log_odd(self,test_email:Email):
        """Calculate the log score that is proportional to the probability of an email being spam given the testing email.
        And the log score that is proportional to the probability of an email being ham given the testing email. 
        Calculate log odd = log score of spam - log score of ham """
        #calculate prob of the testing email given the email is spam/ham
        log_email_prob_spam = self.log_prior_spam
        log_email_prob_ham = self.log_prior_ham
        log_word_prob_spam_list = []
        tokenized_email = self.preprocessor.tokenize_emails([test_email])[0]
        for word in tokenized_email:
            if self.spam_counts.get(word,0)+self.ham_counts.get(word,0)>=self.min_count: 
                log_word_prob_spam = math.log((self.spam_counts.get(word,0)+1)/(self.spam_num_vocab +self.vocab_num_words))
                log_email_prob_spam += log_word_prob_spam 
                log_word_prob_ham = math.log((self.ham_counts.get(word,0)+1)/(self.ham_num_vocab+self.vocab_num_words))
                log_email_prob_ham += log_word_prob_ham
                log_word_prob_spam_list.append((word,round(log_word_prob_spam-log_word_prob_ham,4)))
        return (log_email_prob_spam - log_email_prob_ham), log_word_prob_spam_list

    def calculate_spam_probability(self,test_email):
        log_score,_ = self.calculate_log_odd(test_email)
        if log_score>0:
            return 1/(1+math.e**(-log_score))
        return math.e**(log_score)/(math.e**(log_score)+1)

    def find_top_spammy_words(self, test_email, k:int=2):
        _, log_word = self.calculate_log_odd(test_email)
        log_word = set(log_word)
        if k > len(log_word):
            print(f"There are only {len(log_word)} words in score list")
            return sorted(log_word, key = lambda x: x[1], reverse=True)[:k]
        return sorted(log_word, key = lambda x: x[1], reverse=True)[:k]

