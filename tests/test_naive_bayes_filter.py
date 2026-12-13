import math
import pytest
from spam_classifier.dataset import Email
from spam_classifier.preprocessing import Preprocessor
from spam_classifier.filters import NaiveBayesFilter

train = [Email(subject="", message="", is_spam=False),
         Email(subject="", message="hi", is_spam=False),
         Email(subject="", message="eat eat", is_spam=False),
         Email(subject="", message="fat fat fat fat", is_spam=False),
         Email(subject="", message="money free free free", is_spam=True),
         Email(subject="", message="win free money", is_spam=True)]
test_email = Email("", "free free meeting today")
def build_filter():
    f = NaiveBayesFilter(preprocessor=Preprocessor([]))   
    f.fit(train)
    return f

def test_fit(train = train):
    f = build_filter()
    spam_counts, ham_counts = f.fit(train)
    assert sum(spam_counts.values()) == 7
    assert sum(ham_counts.values()) == 7
    assert f.vocab_num_words == 6
#fix
def test_calculate_prior_prob(train= train):
    f = build_filter()
    spam_prob,ham_prob = f.calculate_prior_prob(train)
    assert spam_prob == 2/6
    assert ham_prob == 4/6
#fix
def test_calculate_log_score(test_email = test_email):
    f = build_filter()
    log_odd1, _= f.calculate_log_odd(Email("","free free eat today"))
    log_odd2, _ = f.calculate_log_odd(test_email)
    log_odd3, _ = f.calculate_log_odd(Email("","xxx yyy"))
    assert log_odd1 == pytest.approx(math.log(((4+1)/(7+6))*((4+1)/(7+6))*((0+1)/(7+6))*(2/6))-math.log(((0+1)/(7+6))*((0+1)/(7+6))*((2+1)/(7+6))*(4/6)), abs=1e-4)
    assert log_odd2 == pytest.approx(2.5257, abs=1e-4)
    assert log_odd3 == math.log(2/6)-math.log(4/6)
#fix
def test_calculate_spam_probability(test_email= test_email):
    f = build_filter()
    assert f.calculate_spam_probability(test_email) == pytest.approx(0.9259, abs=1e-4)

def test_predict(test_email=test_email):
    f = build_filter()
    label,score = f.predict(test_email)
    assert label == True
    assert score == pytest.approx (0.4259, abs=1e-4)

