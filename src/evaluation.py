import evaluate
from bert_score import score as bert_score


def calc_rouge(pred, ref):

    rouge = evaluate.load("rouge")

    return rouge.compute(
        predictions=[pred],
        references=[ref]
    )


def calc_bertscore(pred, ref):

    P, R, F1 = bert_score([pred], [ref], lang="ja")

    return {
        "precision": float(P[0]),
        "recall": float(R[0]),
        "f1": float(F1[0])
    }