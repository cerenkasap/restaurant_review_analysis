from restaurant_sentiment.data import load_reviews, normalise


def test_reviews_are_unique_and_labelled():
    reviews = load_reviews()
    assert len(reviews) == 995
    assert set(reviews["label"]) == {0, 1}
    assert not normalise(reviews["text"]).duplicated().any()


def test_copies_that_differ_in_punctuation_count_as_repeats(tmp_path):
    path = tmp_path / "reviews.tsv"
    path.write_text("Review\tLiked\nWill not be back.\t0\nWill not be back!\t0\nGreat.\t1\n")
    assert load_reviews(path)["text"].tolist() == ["Will not be back.", "Great."]
