from src.eval.run_eval import recall_at_k, mrr


def test_recall_at_k_hit():
    retrieved_pages = [1, 4, 7]
    assert recall_at_k(retrieved_pages, expected=[4], k=3) == 1.0
    assert recall_at_k(retrieved_pages, expected=[99], k=3) == 0.0


def test_mrr_rank_counts():
    retrieved = [1, 2, 5]
    assert mrr(retrieved, expected=[5]) == 1 / 3
    assert mrr(retrieved, expected=[1]) == 1.0
    assert mrr(retrieved, expected=[99]) == 0.0
