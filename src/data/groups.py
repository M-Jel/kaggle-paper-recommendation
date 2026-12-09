# groups.py - CV groups: papers sharing a normalised title OR a Semantic Scholar id
# are put in the same group (union-find), so related papers never cross folds
from src.data.ids import to_s2_id


def make_groups(df):
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    keys = [df["title"].fillna("").str.lower().str.strip().tolist(),
            df["doi"].apply(to_s2_id).tolist()]
    for key in keys:
        first = {}
        for i, k in enumerate(key):
            if not isinstance(k, str) or not k:
                continue
            if k in first:
                parent[find(i)] = find(first[k])
            else:
                first[k] = i
    return [find(i) for i in range(len(df))]
