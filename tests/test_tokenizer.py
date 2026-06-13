import pytest
from gpt_tokenizer.byte_pair_encoding import BytePairEncoder

with open("./tests/data/input_example.txt", "r", encoding="utf-8") as f:
    validation_text = f.read().strip()


@pytest.fixture
def bpe():
    return BytePairEncoder()


def test_stats(bpe):
    '''Test bytes stats are calculated correctly.'''
    ids = bpe._prepare_tokens(validation_text)
    stats = bpe._get_stats(ids)
    max_pair = max(stats, key=lambda k: stats[k])

    assert max_pair == (101, 32)


def test_train(bpe):
    '''Test training creates right vocabulary size.'''
    bpe.train(text=validation_text, vocab_size=300)
    assert len(bpe.vocab) == 300 


def test_encoding_decoding(bpe):
    '''Test encoding-decoding gets to the original text.'''
    bpe.train(text=validation_text, vocab_size=300)

    enc = bpe.encode(validation_text)
    dec = bpe.decode(enc)

    assert dec == validation_text