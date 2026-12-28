from ..data.vocabulary import compute_H


class Scorer:
    def __init__(self, bb, mhat, tier):
        self.bb = bb
        self.mhat = mhat
        self.tier = tier
        self.calls = 0

    def s(self, P, T):
        self.calls += len(P)
        return self.bb.s(P, T)

    def H(self, P, T):
        H, _ = compute_H(P, T, self.tier)
        return H

    def st(self, P, T):
        s = self.s(P, T)
        return s - self.mhat.predict(self.H(P, T)), s

    def st_H(self, P, T):
        s = self.s(P, T)
        H = self.H(P, T)
        return s - self.mhat.predict(H), s, H


def with_mhat(scorer, mhat):
    return Scorer(scorer.bb, mhat, scorer.tier)

