from lfd_classifier.utils.text import basic_clean, word_count, split_paragraphs

def test_basic_clean():
    assert basic_clean("Hello   world!") == "Hello world!"

def test_word_count():
    assert word_count("a b c") == 3

def test_split_paragraphs():
    t = "p1\n\n p2\n\n\np3"
    assert split_paragraphs(t) == ["p1", "p2", "p3"]
